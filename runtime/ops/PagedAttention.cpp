#include "ops/PagedAttention.hpp"

#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {

namespace {

// The tiles of a verify lane, at most 16 rows (PagedAttention::plan).
constexpr uint32_t kLaneTiles = SPLASH_TARGET_VERIFY_ROWS / kv::kAttentionTileRows;
static_assert(SPLASH_TARGET_VERIFY_ROWS % kv::kAttentionTileRows == 0, "a verify lane is whole tiles");

// The threadgroups a core a dense decode step's splits may fill
// (PagedAttention::stepSlots). Of attention-sweep's steps on a 32-core M5 Max
// the device's picks (addStepSplits) took 0.2% longer under a bound of eight a
// core than under none; under one of four, 17 lanes of two full tiles after
// 16,384 tokens (the 35B) took 18% longer than at each lane's own splits.
constexpr uint32_t kStepThreadgroupsPerCore = 8;

// Whether a layout's attention reads the blocks its index selects, through
// the sparse kernels and block lists.
bool selectsBlocks(kv::Layout layout) { return layout.reads == kv::Reads::SelectedBlocks; }

// The most splits each tile of a sparse plan of verify lanes takes, its lanes
// of `tiles` tiles in all: those that fill the device's threadgroups a GPU
// core (AttentionCalibration::sparseVerifyThreadgroupsPerCore), a threadgroup
// each part of a tile's split of a KV head, and one at least; any on a device
// of unknown cores. The plan gives a tile no more, and a decode step's
// workspace holds what its tiles take at as many (PagedAttention::stepSlots).
uint32_t sparseVerifySplits(const AttentionCalibration &calibration, kv::Layout layout, uint32_t tiles) {
  if (!calibration.cores) return kv::kAttentionMaximumSplits;
  const uint64_t threadgroups = uint64_t{calibration.sparseVerifyThreadgroupsPerCore} * calibration.cores;
  return static_cast<uint32_t>(std::clamp<uint64_t>(
      threadgroups / (uint64_t{layout.kvHeads} * SPLASH_SPARSE_PARTS * tiles), 1, kv::kAttentionMaximumSplits));
}

// The parts a dense tile of a layout's GQA group runs in, each a threadgroup
// of the split (SPLASH_ATTENTION_TILE_PARTS_D: by the group and, past 256, the
// head dimension; every geometry up to 256 as SPLASH_ATTENTION_TILE_PARTS). A
// sparse plan's tiles run in SPLASH_SPARSE_PARTS, planned apart.
uint32_t denseTileParts(uint32_t queryHeads, kv::Layout layout) {
  return SPLASH_ATTENTION_TILE_PARTS_D(queryHeads / layout.kvHeads, layout.headDimension);
}
static_assert([] {
  for (uint32_t group = 1; group <= 64; ++group)
    for (uint32_t headDimension : {64U, 128U, 256U})
      if (SPLASH_ATTENTION_TILE_PARTS_D(group, headDimension) != SPLASH_ATTENTION_TILE_PARTS(group)) return false;
  return SPLASH_ATTENTION_TILE_PARTS_D(8U, 512U) == 2;
}(), "every head dimension up to 256 keeps its group's parts; d512 doubles them");

// The tile splits a dense plan's dispatch takes of a workspace's: as many as it
// lists (SplashAttentionSplits).
uint32_t listedSlots(uint32_t workspaceSlots) { return std::min(workspaceSlots, SPLASH_ATTENTION_DISPATCH_SPLITS); }

// The compiled attention geometries (kernels/shared/attention_qkv.metal,
// sparse_attention.metal, kv_path_commit.metal, and the dense splits and
// reduces of SPLASH_ATTENTION_DENSE_GEOMETRIES): query heads over KV heads of
// a head dimension and how they read the pages, and their kernels' name
// suffix, the path commits' by KV heads, head dimension and the value order
// of the reader. The sparse kernels read selected blocks of token-major
// values (the Qwen4 families'); the dense page loop reads every page of
// dimension-major ones. Each geometry's kernels are compiled for:
// - gated: projection rows that hold each query head's output gate after its
//   queries, by whose sigmoid the reduce multiplies the attention rows it
//   writes (Qwen3.5's), or with gatesAfterQueries every query head's gate
//   after every head's queries (Muse Glimmer's); without, it writes them as
//   they are;
// - sinks: a learned sink per query head, which every reduce adds;
// - rotaryPairs: the pairs its RoPE rotates, and unrotated: a projection
//   without RoPE (NoPE) as well, for an AttentionVariant that is not rotated;
// - windowTokens: a split and reduce over a window of that many keys before
//   each row as well as over the whole history, for an AttentionVariant of
//   that window; 0 without.
// Its q/k norm kernels take the norm types its families store (normKernel):
// F32 and bf16, or F32 alone for the geometries of families whose norms load
// as F32 from GGUFs and MLX images alike (Qwen3.8-Flash-Next's, Flint's:
// model/SafetensorsImage.hpp float32Norms), and the epsilon their q/k norms
// state (normEpsilon): SPLASH_RMS_EPSILON, or for Muse Glimmer's
// (_kv2_g16_d128), whose GGUFs' norms are F32, 1e-5 alone. Its kernels are
// compiled for the page formats `formats` holds: INT8 and BF16 for every
// geometry, NVFP4 for Qwen4-35B-A3B and Q4 for Muse Glimmer's full layers.
struct CompiledAttention final {
  uint32_t queryHeads;
  uint32_t kvHeads;
  uint32_t headDimension;
  kv::Reads reads;
  bool gated;
  bool sinks;
  uint32_t rotaryPairs;
  bool unrotated;
  uint32_t windowTokens;
  std::string_view suffix;
  std::string_view commitSuffix;
  kv::Formats formats = kv::kElementFormats;
  bool gatesAfterQueries = false;
  double normEpsilon = SPLASH_RMS_EPSILON;
  // The pages' geometry where the geometry is a view in them
  // (kv::Layout::baseView), zero for its own; the scores' scale, zero for
  // 1/sqrt(headDimension); whether its values take a weightless RMS norm and,
  // sharedKv, are the k projection's rows (K = V: a packed row of q and k).
  uint32_t pageKvHeads = 0;
  uint32_t pageHeadDimension = 0;
  float scoreScale = 0.0F;
  bool valueNorm = false;
  bool sharedKv = false;
  // Whether a prompt chunk's parts are compiled for it (kernels/prefill/
  // chunk_attention.metal, SPLASH_ATTENTION_DENSE_GEOMETRIES); a geometry
  // without runs its prompt chunks through the split and reduce in tiles.
  bool chunkParts = true;
};
constexpr std::array kCompiledAttention{
    CompiledAttention{24, 4, 256, kv::Reads::EveryPage, true, false, 32, false, 0, "", ""},
    CompiledAttention{16, 2, 256, kv::Reads::EveryPage, true, false, 32, false, 0, "_kv2_g8", "_kv2_g8"},
    CompiledAttention{32, 2, 256, kv::Reads::EveryPage, true, false, 32, false, 0, "_kv2_g16", "_kv2_g8"},
    CompiledAttention{24, 2, 256, kv::Reads::SelectedBlocks, true, false, 32, false, 0, "_kv2_g12_vt", "_kv2_vt"},
    CompiledAttention{16, 2, 256, kv::Reads::SelectedBlocks, true, false, 32, false, 0, "_kv2_g8_vt", "_kv2_vt",
                      kv::kElementFormats | kv::formatBit(kv::Format::Nvfp4)},
    CompiledAttention{32, 4, 128, kv::Reads::EveryPage, false, true, 64, true, 512, "_kv4_g8_d128", "_kv4_d128"},
    CompiledAttention{32, 2, 128, kv::Reads::EveryPage, true, false, 64, true, 2047, "_kv2_g16_d128", "_kv2_d128",
                      kv::kElementFormats | kv::formatBit(kv::Format::Q4), true, SPLASH_RMS_EPSILON_E5},
    // Gemma 4 26B-A4B, scores scaled by 1,
    // values normed, F32 norms alone: its sliding layers' 16 query heads over
    // its pages' 8 KV heads of 256, rotated whole (128 pairs), over the window
    // of the 1023 keys before each row (1,024 with its own: sliding_window
    // 1024); its full layers' 16 over a view of 2 heads of 512 in the same
    // pages, K = V, 64 pairs of its table rotated, the whole history. Their
    // pages commit as 8 heads of 256 (window pages) and as the view (the base
    // page, kv::Layout::pageLayout). Their prompt chunks run in tiles.
    CompiledAttention{16, 8, 256, kv::Reads::EveryPage, false, false, 128, false, 1023, "_kv8_g2", "_kv8",
                      kv::kElementFormats, false, SPLASH_RMS_EPSILON, 0, 0, 1.0F, true, false, false},
    CompiledAttention{16, 2, 512, kv::Reads::EveryPage, false, false, 64, false, 0, "_kv2_g8_d512_view",
                      "_kv2_d512_view", kv::kElementFormats, false, SPLASH_RMS_EPSILON, 8, 256, 1.0F, true, true,
                      false},
    // Its packed base page (kv::Layout::packedBase, pageLayout): both places'
    // heads commit as one view of 4 heads of 512. A commit alone: no query
    // heads, so no layer attends through it.
    CompiledAttention{0, 4, 512, kv::Reads::EveryPage, false, false, 0, false, 0, "", "_kv4_d512_view",
                      kv::kElementFormats, false, SPLASH_RMS_EPSILON, 8, 256, 1.0F, true, true, false},
};

// Whether a compiled geometry's pages are a layout's: its KV heads, head
// dimension and value order, in a format it is compiled for.
// A view's pages are the view's geometry in its pages' (kv::Layout::
// pageKvHeads), which a geometry compiled for them names; a layout's own
// pages are a geometry's of no view.
bool storesLayout(const CompiledAttention &compiled, kv::Layout layout) {
  return compiled.kvHeads == layout.kvHeads && compiled.headDimension == layout.headDimension &&
         kv::valuesTokenMajorFor(compiled.reads) == layout.valuesTokenMajor &&
         (compiled.formats & kv::formatBit(layout.format)) && compiled.pageKvHeads == layout.pageKvHeads &&
         compiled.pageHeadDimension == layout.pageHeadDimension;
}

// The KV path commit kernels' suffix of a layout's KV heads, head dimension
// and value order, whose pages a compiled geometry stores.
std::string_view commitSuffix(kv::Layout layout) {
  if (layout.valid())
    for (const CompiledAttention &compiled : kCompiledAttention)
      if (storesLayout(compiled, layout)) return compiled.commitSuffix;
  throw std::invalid_argument("no KV store kernel for layout");
}

// The compiled geometry of `queryHeads` over a layout's KV heads that reads
// its pages as it does, so the kernels need no geometry branches, which must
// compile a layer's variant.
const CompiledAttention &compiledAttention(uint32_t queryHeads, kv::Layout layout,
                                           AttentionVariant variant = {}) {
  static_cast<void>(commitSuffix(layout));
  for (const CompiledAttention &compiled : kCompiledAttention) {
    if (compiled.queryHeads != queryHeads || compiled.reads != layout.reads || !storesLayout(compiled, layout))
      continue;
    if (variant.windowTokens && kv::formatFacts(layout.format)->windowFormat && !layout.windowedLayers)
      throw std::invalid_argument("no windowed attention for this KV layout");
    if ((!variant.rotated && !compiled.unrotated) ||
        (variant.windowTokens && variant.windowTokens != compiled.windowTokens) ||
        (variant.selectedBlocks && !selectsBlocks(layout)))
      throw std::invalid_argument("no attention kernel for the layer's variant");
    return compiled;
  }
  throw std::invalid_argument(selectsBlocks(layout) ? "no sparse attention kernel for layout"
                                                    : "no paged-attention kernel for layout");
}

// The attention kernel `name` with a suffix.
std::string kernelName(std::string_view name, std::string_view suffix) {
  return "attention_" + std::string(name) + std::string(suffix);
}

// The split and reduce kernels' suffix of a geometry's variant: its window's.
std::string splitSuffix(const CompiledAttention &compiled, AttentionVariant variant) {
  return std::string(compiled.suffix) + (variant.windowTokens ? "_w" + std::to_string(variant.windowTokens) : "");
}

// A layout's KV path commit kernel.
std::string commitKernel(kv::Layout layout) { return kernelName(kernelFormat(layout) + "_commit", commitSuffix(layout)); }

// One dispatch normalizes both the queries and the keys, so their norms must
// share a stored type and an epsilon, the one the geometry's kernels compute.
std::string qkNormKernel(std::string_view name, const CompiledAttention &compiled, const NormWeights &queryNorm,
                         const NormWeights &keyNorm, uint32_t headDimension) {
  if (queryNorm.epsilon != compiled.normEpsilon)
    throw std::invalid_argument("no attention kernel for the q/k norms' epsilon");
  std::string kernel = normKernel(name, queryNorm, headDimension);
  if (normKernel(name, keyNorm, headDimension) != kernel)
    throw std::invalid_argument("query and key norms differ in type or epsilon");
  return kernel;
}

// The parameters of every row of the command's sequences, in layer `layer`.
kv::AttentionParams everyRow(std::span<const kv::ChunkedPrefillParams> sequences, const CommandRows &command,
                             const AttentionRows &rows, SplashKvLayer layer = {}) {
  kv::AttentionParams params{.sequences = static_cast<uint32_t>(sequences.size()),
                             .first_sequence = 0,
                             .rows = rows.rows,
                             .tiles = 0,
                             .trees = rows.tree ? 1U : 0U,
                             .last_rows = 0,
                             .kv = layer,
                             .sequence = {},
                             .tile_sequence = {}};
  for (size_t s = 0; s < sequences.size(); ++s) {
    params.sequence[s] = sequenceRows(sequences[s], command, s, 0);
    params.tiles += kv::attentionTiles(sequences[s].chunk_tokens);
  }
  return params;
}

// The grid of a per-row kernel: `groups` groups of each row of every
// sequence, up to the largest bound.
metal::DispatchSize rowGroups(uint64_t groups, const CommandRows &command, size_t sequences) {
  return {groups, command.mostRows, sequences};
}

// The staged queries of a command's rows its kernels reach, of `reach` rows
// of the last sequence's: a KV head's group of query heads a row.
void requireQueries(const metal::MetalBuffer &queries, const CommandRows &rows, uint32_t group, kv::Layout layout,
                    uint32_t reach) {
  requireBytes(queries, rows.rowBytes(uint64_t{group} * layout.headDimension, reach), "attention query");
}

// A packed projection row: every query head's q and, gated, its gate, then
// the K and V heads. The gates read each row's query heads only.
// K = V (sharedKv): the K heads alone.
uint64_t packedWidth(const CompiledAttention &compiled) {
  return (uint64_t{compiled.queryHeads} * (compiled.gated ? 2 : 1) +
          uint64_t{compiled.kvHeads} * (compiled.sharedKv ? 1 : 2)) *
         compiled.headDimension;
}
uint64_t gateBytes(uint64_t rows, const CompiledAttention &compiled) {
  return rowBytes(rows, packedWidth(compiled), uint64_t{compiled.queryHeads} * 2 * compiled.headDimension, 2);
}

// The q/k projection's bindings: the packed rows and norms, a rotated
// variant's RoPE tables of `rows` rows, then the staging of the queries.
metal::BufferList projectionBindings(const CompiledAttention &compiled, AttentionVariant variant,
                                     uint64_t rows, metal::MetalBuffer packed,
                                     const NormWeights &queryNorm, const NormWeights &keyNorm,
                                     metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                                     metal::MetalBuffer queries) {
  metal::BufferList bindings{std::move(packed), queryNorm.buffer, keyNorm.buffer};
  if (variant.rotated) {
    const uint64_t bytes = rows * compiled.rotaryPairs * sizeof(float);
    requireBytes(ropeCos, bytes, "attention RoPE cosine");
    requireBytes(ropeSin, bytes, "attention RoPE sine");
    bindings.insert(bindings.end(), {std::move(ropeCos), std::move(ropeSin)});
  }
  bindings.push_back(std::move(queries));
  return bindings;
}

// A plan whose reduce adds the geometry's sinks takes the layer's, an F32 per
// query head; another takes none.
void requireSinks(const metal::MetalBuffer &sinks, bool takes, uint32_t queryHeads) {
  if (takes)
    requireBytes(sinks, uint64_t{queryHeads} * sizeof(float), "attention sinks");
  else if (sinks)
    throw std::invalid_argument("the attention kernels take no sinks");
}

// A sequence's parts read `lists` lists from `blocks.list` on, and only a
// sparse plan takes lists.
void requireBlocks(const AttentionBlocks &blocks, bool sparse, uint64_t lists) {
  if (!blocks.stride) return;
  if (!sparse) throw std::invalid_argument("the attention kernels take no block lists");
  const uint64_t end = uint64_t{blocks.list} + lists;
  requireBytes(blocks.lists, end * blocks.stride * sizeof(uint32_t), "attention block lists");
  requireBytes(blocks.counts, end * sizeof(uint32_t), "attention block list counts");
  if (!blocks.locations) return;
  if (!blocks.locationPages) throw std::invalid_argument("attention block locations need their pages");
  requireBytes(blocks.locations, end * blocks.stride * sizeof(uint32_t), "attention block locations");
}

// Whether two sequences' blocks bind as one dispatch's: the same lists,
// counts and locations, or none.
bool sameBindings(const AttentionBlocks &a, const AttentionBlocks &b) {
  return a.lists.sameView(b.lists) && a.counts.sameView(b.counts) && a.locations.sameView(b.locations) &&
         a.locationPages.sameView(b.locationPages) && a.rowMasks.sameView(b.rowMasks);
}

// A reduce threadgroup combines one fused row's splits, a thread per
// dimension; a chunk's split runs a simdgroup per 32 of them.
metal::DispatchSize headThreads(kv::Layout layout) { return {layout.headDimension, 1, 1}; }

// A chunk's parts of `group` query heads a KV head: a part's fused rows, the
// slots its partials and statistics take, where a dense one's slot holds its
// INT8 query codes, and the workspace of `slots` slots.
uint32_t partRowsOf(bool sparse, uint32_t group) {
  return sparse ? kv::kAttentionListRows * group : SPLASH_ATTENTION_CHUNK_PART_ROWS;
}
uint32_t partialsSlots(bool sparse) { return sparse ? 1 : SPLASH_ATTENTION_CHUNK_CODE_SLOTS; }
static_assert(SPLASH_ATTENTION_CHUNK_CODE_SLOTS == sizeof(float), "a partial takes the bytes of its codes");
AttentionWorkspace chunkWorkspace(uint64_t slots, bool sparse, uint32_t group, uint32_t headDimension) {
  const AttentionWorkspace partials = attentionWorkspace(slots * partRowsOf(sparse, group), headDimension);
  return {partials.partialsBytes / partialsSlots(sparse), partials.statisticsBytes / partialsSlots(sparse)};
}

} // namespace

AttentionWorkspace AttentionPlan::workspace() const noexcept {
  uint64_t slots = 0;
  for (const Dispatch &dispatch : dispatches()) slots = std::max<uint64_t>(slots, dispatch.slots);
  return chunk ? chunkWorkspace(slots, sparse, queryHeads / layout.kvHeads, layout.headDimension)
               : attentionWorkspace(slots * slotRows(queryHeads), layout.headDimension);
}

uint32_t AttentionPlan::partRows() const noexcept { return partRowsOf(sparse, queryHeads / layout.kvHeads); }

uint32_t AttentionPlan::chunkParts(const Sequence &sequence) const noexcept {
  return lastRows_ ? 1 : (sequence.rows * (queryHeads / layout.kvHeads) + partRows() - 1) / partRows();
}

AttentionPlan::Dispatch AttentionPlan::chunkShare(const Sequence &sequence) const noexcept {
  const uint32_t places = chunkParts(sequence) * sequence.splits, threadgroups = places * layout.kvHeads;
  const uint32_t partials = partialsSlots(sparse);
  uint32_t slots = threadgroups * partials;
  // A part that leaves no partials holds its codes alone, or sparse nothing;
  // whole partials' slots of them, as the next sequence's partials start at
  // one.
  if (sequence.splits == 1 && sequence.passes == 1)
    slots = sparse ? 0 : (threadgroups + partials - 1) / partials * partials;
  return {.sequences = 1,
          .tiles = places,
          .splits = sequence.splits,
          .slots = slots};
}

AttentionPlan::ChunkPlaces AttentionPlan::chunkPlaces(const Dispatch &dispatch) const noexcept {
  for (uint32_t shift = 0;; ++shift) {
    uint32_t entries = 0, places = 0;
    for (const Sequence &sequence : sequences().subspan(dispatch.first, dispatch.sequences)) {
      places = (entries << shift) + chunkShare(sequence).tiles;
      entries = (places + (1U << shift) - 1) >> shift;
    }
    if (entries <= SPLASH_ATTENTION_CHUNK_ENTRIES) return {.entryShift = shift, .places = places};
  }
}

metal::DispatchSize AttentionPlan::chunkReduceGroups(const Sequence &sequence) const noexcept {
  return {layout.kvHeads, uint64_t{lastRows_ ? 1 : sequence.rows} * (queryHeads / layout.kvHeads), 1};
}

// A sparse sequence's list fills only the first of its splits: the sparse
// split grid is one-dimensional, x the KV head, then the tile's part and then
// the split (sparse_attention.metal). A dense one's is the KV heads of every
// place of its list, of every part of its tiles' splits (SplashAttentionSplits),
// and of a step the device lists the most its list may hold. A chunk's is the KV
// heads of its sequences' places, in one dimension: a grid of the KV heads by
// the places ran up to 38% longer at some counts on a 32-core M5 Max (8 rows of
// the 35B's shape after 64K tokens in 13 splits: 411 us against 254) and up to
// 25% on a 10-core M4.
metal::DispatchSize AttentionPlan::splitGroups(const Dispatch &dispatch) const noexcept {
  if (chunk) return {uint64_t{layout.kvHeads} * chunkPlaces(dispatch).places, 1, 1};
  if (sparse) return {uint64_t{layout.kvHeads} * SPLASH_SPARSE_PARTS * dispatch.splits, dispatch.tiles, 1};
  return {layout.kvHeads, uint64_t{dispatch.slots} * denseTileParts(queryHeads, layout), 1};
}

metal::DispatchSize AttentionPlan::reduceGroups(const Dispatch &dispatch) const noexcept {
  return {layout.kvHeads, kv::kAttentionTileRows * (queryHeads / layout.kvHeads), dispatch.tiles};
}

AttentionPlan PagedAttention::plan(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                   kv::Layout layout, const AttentionCalibration &calibration,
                                   Int8Activations int8Activations, AttentionWorkspace capacity, StepKind step,
                                   AttentionVariant variant) {
  const CompiledAttention &kernel = compiledAttention(queryHeads, layout, variant);
  if (variant.windowTokens) layout = layout.forPage(1);
  static_cast<void>(commandRows(sequences, layout));
  if (step == StepKind::Decode)
    for (const kv::ChunkedPrefillParams &chunk : sequences)
      if (chunk.chunk_tokens != sequences.front().chunk_tokens || chunk.chunk_tokens > SPLASH_TARGET_VERIFY_ROWS)
        throw std::invalid_argument("a decode step's lanes share a lane cap of at most a verify block's rows");
  const bool sparse = selectsBlocks(layout);
  // A part's costs of a prompt chunk, where the device runs it in parts. The parts are compiled for the quads
  // layout alone (chunk_attention_tile.h): a row that gives a family of other lanes their costs is refused.
  const std::optional<ChunkPartCosts> &costs = sparse ? calibration.chunkListPart : calibration.chunkPart;
  const bool inParts = step == StepKind::Prefill && costs && kernel.chunkParts;
  if (inParts && calibration.matmulLanes != MatmulLanes::Quads)
    throw std::invalid_argument("a prompt chunk's parts are not this GPU family's: they need the quads matmul lanes");
  const uint32_t headGroup = queryHeads / layout.kvHeads;
  const AttentionWorkspace slot = inParts ? chunkWorkspace(1, sparse, headGroup, layout.headDimension)
                                          : attentionWorkspace(slotRows(queryHeads), layout.headDimension);
  const uint64_t slots = std::min(capacity.partialsBytes / slot.partialsBytes,
                                  capacity.statisticsBytes / slot.statisticsBytes);
  AttentionPlan plan(layout, queryHeads, sparse, inParts, kernel.sinks,
                     static_cast<uint32_t>(std::min<uint64_t>(slots, std::numeric_limits<uint32_t>::max())));
  if (inParts && !sparse && !variant.windowTokens) {
    // Whole steps of a page a simdgroup (chunk_attention_tile.h).
    const uint32_t step = layout.headDimension / 32;
    plan.passPages_ =
        calibration.chunkPassBytes / (2 * kv::kPageTokens * layout.dataBytesPerTokenHead()) / step * step;
  }
  // The pages of each split of the longest tile at the splits its sequence
  // takes alone, whatever its step's lanes take on the device: no step's lanes
  // move their queries to INT8 (int8Queries below).
  uint64_t splitReads = 0;
  std::array<uint64_t, SPLASH_MAXIMUM_BATCH_WIDTH> sequencePages{};
  for (const kv::ChunkedPrefillParams &chunk : sequences) {
    const uint32_t tiles = kv::attentionTiles(chunk.chunk_tokens);
    // A sparse tile's parts read their lists' blocks, a few thousand tokens
    // whatever its history: a sequence of more than one tile keeps the shared
    // splits (by its history it ran up to 47% slower: Qwen3.8-Flash-Next's
    // 64-row chunk after 64K tokens), and a decode lane's one tile splits by
    // its selected-block budget when known: the most entries a part's list
    // holds, no more than its rows' selected blocks and tails nor a list's
    // stride (kv::attentionListStride); otherwise by its history, which caps
    // how far a long list spreads.
    const uint64_t visible = uint64_t{chunk.committed_tokens} + chunk.chunk_tokens;
    const uint64_t pages = sparse && tiles > 1 ? 0 : readPages(visible, variant.windowTokens);
    uint32_t splits = attentionSplits(tiles, pages, variant.windowTokens, calibration.pagesPerSplit);
    if (sparse && tiles == 1 && variant.selectedBlocks) {
      const uint64_t blocks = listBlocks(visible, chunk.chunk_tokens, variant.selectedBlocks);
      const uint64_t units = (blocks + SPLASH_SPARSE_PARTITION_BLOCKS - 1) / SPLASH_SPARSE_PARTITION_BLOCKS;
      const uint64_t want = std::max<uint64_t>(
          (blocks + SPLASH_SPARSE_SPLIT_BLOCKS - 1) / SPLASH_SPARSE_SPLIT_BLOCKS,
          std::min<uint64_t>(SPLASH_SPARSE_MINIMUM_SPLITS, units));
      splits = std::min(splits, static_cast<uint32_t>(std::clamp<uint64_t>(want, 1, kv::kAttentionMaximumSplits)));
    }
    // The splits a chunk would take in tiles pick its queries' precision, in
    // parts too.
    splitReads = std::max(splitReads, (pages + splits - 1) / splits);
    sequencePages[plan.sequenceCount_] = pages;
    plan.sequences_[plan.sequenceCount_++] = {chunk.chunk_tokens, chunk.committed_tokens, 0, splits};
  }
  if (inParts) {
    const std::span<AttentionPlan::Sequence> chunk = std::span(plan.sequences_).first(plan.sequenceCount_);
    const auto partsOf = [&](uint32_t rows) { return (rows * headGroup + plan.partRows() - 1) / plan.partRows(); };
    // The pages a part of sequence s of at most `rows` rows reads, or of a
    // block list the steps, at the most blocks it may hold.
    const auto pagesOf = [&](size_t s, uint32_t rows) -> uint64_t {
      if (!sparse) return sequencePages[s];
      const uint64_t blocks = listBlocks(uint64_t{chunk[s].historyTokens} + chunk[s].rows,
                                         std::min(rows, kv::kAttentionListRows), variant.selectedBlocks);
      return (blocks + SPLASH_ATTENTION_CHUNK_LIST_STEP - 1) / SPLASH_ATTENTION_CHUNK_LIST_STEP;
    };
    // The pages every part of the chunk reads, and those of its last rows'.
    uint64_t work = 0, lastWork = 0;
    for (size_t s = 0; s < chunk.size(); ++s) {
      work += pagesOf(s, chunk[s].rows) * layout.kvHeads * partsOf(chunk[s].rows);
      lastWork += pagesOf(s, 1) * layout.kvHeads;
    }
    for (size_t s = 0; s < chunk.size(); ++s) {
      const auto partSplits = [&](uint32_t rows, uint64_t chunkWork, uint32_t fewest) {
        // As many as the workspace holds the partials of.
        const uint32_t groups = layout.kvHeads * partsOf(rows);
        const uint32_t most =
            std::clamp(plan.workspaceSlots / (groups * partialsSlots(sparse)), 1U, kv::kAttentionMaximumSplits);
        return chunkSplits(*costs, calibration.cores, layout.headDimension, groups, pagesOf(s, rows), chunkWork, fewest,
                           most);
      };
      const ChunkRuns runs = chunkRuns(*costs, calibration.cores, layout.headDimension,
                                       layout.kvHeads * partsOf(chunk[s].rows), sequencePages[s], plan.passPages_);
      // A sequence that reads its history in passes takes one split of it.
      chunk[s].passes = runs.passes;
      chunk[s].splits = runs.passes > 1 ? 1 : partSplits(chunk[s].rows, work, runs.fewestSplits);
      chunk[s].lastSplits = partSplits(1, lastWork, 1);
    }
  }
  // A sparse plan of verify lanes, each at most kLaneTiles tiles, as every
  // sparse decode step's are, runs its tiles' parts' splits filling the
  // device's threadgroups a GPU core where the device is known, no more
  // (sparseVerifySplits).
  uint32_t tiles = 0;
  bool verify = sparse && !inParts && !sequences.empty();
  for (const AttentionPlan::Sequence &sequence : plan.sequences()) {
    tiles += sequence.tiles();
    verify = verify && sequence.tiles() <= kLaneTiles;
  }
  if (verify)
    for (AttentionPlan::Sequence &sequence : std::span(plan.sequences_).first(plan.sequenceCount_))
      sequence.splits = std::min(sequence.splits, sparseVerifySplits(calibration, layout, tiles));
  const std::string suffix = splitSuffix(kernel, variant);
  const bool int8Queries = !sparse && int8Activations == Int8Activations::On && layout.format == kv::Format::Int8 &&
                           splitReads >= calibration.int8QueriesFromPages;
  // Gemma 4's full layers have a split of one row, a plain step's and an MTP drafter step's.
  const bool oneRow = step == StepKind::Decode && !int8Queries && sequences.size() == 1 &&
                      sequences.front().chunk_tokens == 1 && kernel.headDimension == 512;
  plan.splitPipeline_ = kernelName((int8Queries ? "q8q" : kernelFormat(layout)) +
                                       (sparse ? "_sparse" : inParts ? "" : "_split") + (inParts ? "_chunk" : ""),
                                   suffix + (oneRow ? "_r1" : ""));
  if (sparse)
    plan.locatedSplitPipeline_ = kernelName(kernelFormat(layout) + "_sparse_located", kernel.suffix);
  plan.reducePipeline_ = kernelName(std::string(sparse ? "sparse_" : "") + (inParts ? "chunk_reduce" : "reduce"),
                                    suffix + (kernel.sinks ? "_sinks" : ""));
  if (step == StepKind::Decode && decodeStepSplits(plan.sequenceCount_, layout.reads)) {
    const DecodeTileCosts &tile = calibration.denseDecodeTile;
    if (!calibration.cores || !tile.residentPerFourCores)
      throw std::invalid_argument("a decode step's splits take its tile's costs and a device's cores");
    // One dispatch, of the lanes' tiles at their most splits or at as many as a
    // step of so many lanes takes, whose splits the device lists within it.
    AttentionPlan::Dispatch dispatch{.sequences = plan.sequenceCount_};
    SplashAttentionStepParams params{
        .tile = {.cores = calibration.cores,
                 .resident = std::max(tile.residentPerFourCores * calibration.cores / 4, 1U),
                 .split_ns = tile.splitNs,
                 .page_ns = tile.pageNs,
                 .core_page_ns = tile.corePageNs,
                 .queue_pages = tile.queuePages},
        .lanes = plan.sequenceCount_,
        .lane_cap = sequences.front().chunk_tokens,
        .rows = 0,
        .slots = 0,
        .kv_heads = layout.kvHeads,
        .parts = denseTileParts(queryHeads, layout),
        .pages = {},
        .most_splits = {}};
    for (uint32_t lane = 0; lane < plan.sequenceCount_; ++lane) {
      const AttentionPlan::Sequence &sequence = plan.sequences_[lane];
      params.pages[lane] = static_cast<uint32_t>(sequencePages[lane]);
      params.most_splits[lane] = static_cast<uint8_t>(sequence.splits);
      dispatch.tiles += sequence.tiles();
      dispatch.splits = std::max(dispatch.splits, sequence.splits);
      dispatch.slots += sequence.tiles() * sequence.splits;
    }
    params.slots = dispatch.slots =
        std::min({dispatch.slots, stepSlots(queryHeads, layout, plan.sequenceCount_, calibration),
                  listedSlots(plan.workspaceSlots)});
    if (dispatch.tiles > dispatch.slots)
      throw std::invalid_argument("the attention workspace holds no split of every lane's tiles");
    plan.dispatches_[plan.dispatchCount_++] = dispatch;
    plan.stepSplits_ = params;
    return plan;
  }
  group(plan);
  return plan;
}

AttentionPlan PagedAttention::lastTiles(const AttentionPlan &plan) {
  if (plan.stepSplits()) throw std::invalid_argument("a decode step reads every row of its lanes");
  AttentionPlan tails = plan;
  for (AttentionPlan::Sequence &sequence : std::span(tails.sequences_).first(tails.sequenceCount_)) {
    if (plan.chunk) sequence.splits = sequence.lastSplits, sequence.passes = 1;
    else sequence.firstTile = kv::attentionTiles(sequence.rows) - 1;
  }
  tails.lastRows_ = true;
  group(tails);
  return tails;
}

void PagedAttention::group(AttentionPlan &plan) {
  const std::span<const AttentionPlan::Sequence> sequences = plan.sequences();
  if (!plan.chunk) {
    const uint32_t slots = plan.sparse ? plan.workspaceSlots : listedSlots(plan.workspaceSlots);
    plan.dispatchCount_ = groupDispatches(sequences, slots, plan.dispatches_);
    return;
  }
  plan.dispatchCount_ = 0;
  for (uint32_t s = 0; s < sequences.size(); ++s) {
    const AttentionPlan::Dispatch share = plan.chunkShare(sequences[s]);
    if (share.slots > plan.workspaceSlots)
      throw std::invalid_argument("the attention workspace holds no sequence's splits");
    if (!plan.dispatchCount_ || plan.dispatches_[plan.dispatchCount_ - 1].slots + share.slots > plan.workspaceSlots)
      plan.dispatches_[plan.dispatchCount_++] = {.first = s};
    plan.dispatches_[plan.dispatchCount_ - 1].add(share);
  }
}

uint32_t PagedAttention::stepSlots(uint32_t queryHeads, kv::Layout layout, uint32_t lanes,
                                   const AttentionCalibration &calibration) {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("invalid attention sequences");
  if (selectsBlocks(layout)) {
    // A device of unknown cores bounds no lane's splits.
    if (!calibration.cores) return std::min(lanes, kAttentionLanes) * kv::kAttentionMaximumSplits;
    // The most of the steps of 1 to `lanes` lanes of 1 to kLaneTiles tiles
    // each, every tile at the most splits the plan gives it; and no lane takes
    // more than kAttentionMaximumSplits (attentionSplits).
    uint32_t most = 0;
    for (uint32_t tiles = 1; tiles <= kLaneTiles * lanes; ++tiles)
      most = std::max(most, tiles * sparseVerifySplits(calibration, layout, tiles));
    return std::min(most, lanes * kv::kAttentionMaximumSplits);
  }
  const uint32_t splitGroups = layout.kvHeads * denseTileParts(queryHeads, layout);
  const uint32_t fill = (kStepThreadgroupsPerCore * calibration.cores + splitGroups - 1) / splitGroups;
  return std::min({lanes * kv::kAttentionMaximumSplits, std::max(kv::kAttentionMaximumSplits, fill) + lanes - 1,
                   SPLASH_ATTENTION_DISPATCH_SPLITS});
}

AttentionWorkspace PagedAttention::workspace(uint32_t slots, uint32_t queryHeads, kv::Layout layout) {
  (void)compiledAttention(queryHeads, layout);
  if (!slots) throw std::invalid_argument("invalid attention workspace slots");
  return attentionWorkspace(slots * slotRows(queryHeads), layout.headDimension);
}

bool PagedAttention::compiles(uint32_t queryHeads, kv::Layout layout, bool gated, uint32_t rotaryPairs,
                              AttentionTraits traits) {
  const CompiledAttention &compiled = compiledAttention(queryHeads, layout);
  return compiled.gated == gated && compiled.rotaryPairs == rotaryPairs &&
         compiled.gatesAfterQueries == traits.gatesAfterQueries && compiled.scoreScale == traits.scoreScale &&
         compiled.valueNorm == traits.valueNorm && compiled.sharedKv == traits.sharedKv;
}

bool PagedAttention::compiles(uint32_t queryHeads, kv::Layout layout, bool gated, uint32_t rotaryPairs,
                              bool gatesAfterQueries) {
  return compiles(queryHeads, layout, gated, rotaryPairs, AttentionTraits{.gatesAfterQueries = gatesAfterQueries});
}

std::string PagedAttention::pathCommitKernel(kv::Layout layout) { return commitKernel(layout); }

std::string PagedAttention::projectionKernel(uint32_t queryHeads, kv::Layout layout, AttentionVariant variant,
                                             bool float32Norms) {
  const CompiledAttention &kernel = compiledAttention(queryHeads, layout, variant);
  return kernelName(kernelFormat(layout) + "_qkv", std::string(kernel.suffix) + (variant.rotated ? "" : "_nope")) +
         (float32Norms ? "_f32" : "");
}

uint64_t PagedAttention::packedRowWidth(uint32_t queryHeads, kv::Layout layout) {
  return packedWidth(compiledAttention(queryHeads, layout));
}

kv::ChunkedPrefillParams PagedAttention::chunkParams(uint64_t logicalPosition, uint32_t chunkTokens,
                                                     uint32_t chunkStride, uint32_t pageTableEntries) {
  if (logicalPosition > std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("KV logical position exceeds kernel ABI");
  const kv::ChunkedPrefillParams params{static_cast<uint32_t>(logicalPosition), chunkTokens, chunkStride,
                                        pageTableEntries};
  const std::string_view error = kv::chunkedPrefillValidationError(params);
  if (!error.empty())
    throw std::invalid_argument(std::string(error));
  return params;
}

void PagedAttention::addProjection(metal::CommandGraph &graph, metal::MetalBuffer packed,
                                   const NormWeights &queryNorm, const NormWeights &keyNorm,
                                   metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                                   metal::MetalBuffer queries, SplashKvLayer layer, const LaneTable &pageTables,
                                   std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                                   uint32_t queryHeads, kv::Layout layout, AttentionVariant variant) {
  const CompiledAttention &kernel = compiledAttention(queryHeads, layout, variant);
  if (variant.windowTokens) layout = layout.forPage(1);
  if (layout.format == kv::Format::Q4 && variant.rotated)
    throw std::invalid_argument("Q4 KV requires unrotated full attention");
  const CommandRows command = commandRows(sequences, layout);
  requirePageTables(pageTables, sequences);
  requireRows(rows, command, sequences.size());
  requireBytes(packed, uint64_t{rows.rows} * packedWidth(kernel) * 2, "attention q/k/v");
  requireQueries(queries, command, queryHeads / layout.kvHeads, layout, command.last.chunk_tokens);
  metal::BufferList bindings = projectionBindings(
      kernel, variant, rows.rows, std::move(packed), queryNorm, keyNorm, std::move(ropeCos), std::move(ropeSin),
      std::move(queries));
  bindings.push_back(rows.layout);
  graph.add(qkNormKernel(kernelName(kernelFormat(layout) + "_qkv",
                                    std::string(kernel.suffix) + (variant.rotated ? "" : "_nope")),
                         kernel, queryNorm, keyNorm, layout.headDimension),
            std::move(bindings), everyRow(sequences, command, rows, layer),
            rowGroups(queryHeads + layout.kvHeads, command, sequences.size()), {layout.headDimension, 1, 1});
  graph.addresses(pageTables);
}

void PagedAttention::addStepSplits(metal::CommandGraph &graph, const AttentionPlan &plan, const AttentionRows &rows) {
  if (!plan.stepSplits()) throw std::invalid_argument("the host lists the splits of the attention plan");
  SplashAttentionStepParams params = *plan.stepSplits();
  params.rows = rows.rows;
  if (!rows.rows || rows.rows > uint64_t{params.lanes} * params.lane_cap)
    throw std::invalid_argument("attention rows exceed their sequences' bounds");
  requireBytes(rows.layout, params.lanes * sizeof(SplashLaneRows), "attention layout");
  requireBytes(rows.splits, sizeof(SplashAttentionSplits), "attention splits");
  graph.add("attention_step_splits", {rows.layout, rows.splits}, params, {1, 1, 1},
            {SPLASH_ATTENTION_MAXIMUM_SPLITS, 1, 1});
}

PreparedInput PagedAttention::addAttention(metal::CommandGraph &graph, const AttentionPlan &plan,
                                           metal::MetalBuffer queries, const metal::MetalBuffer &partials,
                                           const metal::MetalBuffer &statistics,
                                           std::span<const kv::ChunkedPrefillParams> sequences,
                                           const LaneTable &pageTables, std::span<const AttentionHistory> histories,
                                           const AttentionRows &rows, const AttentionOutputRows &output,
                                           metal::MetalBuffer sinks, const AttentionJoin *join) {
  if (join && (sequences.size() != 1 || plan.sparse || plan.chunk || plan.sinks || plan.stepSplits() ||
               output.output == AttentionOutput::Last))
    throw std::invalid_argument("an attention join takes every row of one sequence in dense tiles");
  const CommandRows command = commandRows(sequences, plan.layout);
  const std::span<const AttentionPlan::Sequence> planned = plan.sequences();
  if (planned.size() != sequences.size() || histories.size() != sequences.size())
    throw std::invalid_argument("attention sequences do not match the plan");
  for (size_t s = 0; s < sequences.size(); ++s) {
    if (sequences[s].chunk_tokens != planned[s].rows || sequences[s].committed_tokens != planned[s].historyTokens)
      throw std::invalid_argument("attention sequences do not match the plan");
    requireBlocks(histories[s].blocks, plan.sparse, kv::attentionLists(planned[s].rows));
    // A tree's rows are a block's from its anchor, a bit of a row's
    // ancestors each, and through lists their row masks too.
    if (rows.tree && (plan.chunk || planned[s].firstTile || planned[s].rows > 32))
      throw std::invalid_argument("attention tree rows take whole blocks of at most 32 rows");
    if (rows.tree && histories[s].blocks.stride)
      requireBytes(histories[s].blocks.rowMasks, uint64_t{rows.rows} * sizeof(uint32_t), "attention row masks");
  }
  requirePageTables(pageTables, sequences);
  requireRows(rows, command, sequences.size());
  if (plan.stepSplits()) requireBytes(rows.splits, sizeof(SplashAttentionSplits), "attention splits");
  // The tiles read the queries in whole tiles of rows, and a chunk's parts in
  // whole parts of fused rows, the part of its last rows alone a whole one that
  // ends with them or starts with its first; each sequence's stride holds them.
  const uint32_t group = plan.queryHeads / plan.layout.kvHeads;
  uint32_t reach = planned.back().tiles() * kv::kAttentionTileRows;
  if (plan.chunk) {
    // A part reads a whole one's rows: of a block list each of its rows, and
    // dense at least a part's, its last rows' from as many before the last on.
    const uint32_t part = plan.partRows(), rows = planned.back().rows * group;
    const uint32_t fused = plan.lastRows() && !plan.sparse ? std::max(rows, part) : (rows + part - 1) / part * part;
    reach = (fused + group - 1) / group;
  }
  requireQueries(queries, command, group, plan.layout, reach);
  // The reduce writes every row as its packed row, or each sequence's last
  // as row s of a plan of its last tiles, gating it by its packed row's gate
  // where the geometry has one, and the out-projection's table of the rows
  // where the input takes one, but for a chunk's, whose projection prepares its
  // own; without, another buffer of the dispatch takes the packed rows', the
  // table's and the sums' bindings, of which it reads nothing.
  const bool last = output.output == AttentionOutput::Last,
             table = !plan.chunk && output.input != LinearInput::Plain;
  for (const AttentionPlan::Sequence &sequence : planned)
    if (plan.chunk ? last != plan.lastRows() : last && sequence.firstTile + 1 != sequence.tiles())
      throw std::invalid_argument("an attention of each sequence's last row takes the plan of its last tiles");
  const CompiledAttention &kernel = compiledAttention(plan.queryHeads, plan.layout);
  const uint32_t width = plan.queryHeads * plan.layout.headDimension;
  const uint32_t outputRows = last ? static_cast<uint32_t>(sequences.size()) : rows.rows;
  if (kernel.gated) requireBytes(output.packed, gateBytes(rows.rows, kernel), "attention gate");
  requireBytes(output.hidden, uint64_t{outputRows} * width * 2, "attention hidden");
  if (table) requireTableScratch(output.scratch, output.input, width, outputRows);
  const metal::MetalBuffer &gates = kernel.gated ? output.packed : output.hidden;
  const metal::MetalBuffer &tableInput = table ? output.scratch.input : output.hidden;
  const metal::MetalBuffer &tableSums = table ? output.scratch.sums : output.hidden;
  const std::string reducePipeline =
      std::string(plan.reducePipeline()) + (join ? join->suffix : std::string{}) +
      tableSuffix(table ? output.input : LinearInput::Plain);
  const AttentionWorkspace workspace = plan.workspace();
  requireBytes(partials, workspace.partialsBytes, "attention partials");
  requireBytes(statistics, workspace.statisticsBytes, "attention statistics");
  requireSinks(sinks, plan.sinks, plan.queryHeads);
  // The lists a dispatch binds: its listed sequences', which must be one
  // binding.
  const auto dispatchBlocks = [&](const AttentionPlan::Dispatch &dispatch) {
    AttentionBlocks blocks{};
    for (uint32_t s = dispatch.first; s < dispatch.first + dispatch.sequences; ++s) {
      const AttentionBlocks &listed = histories[s].blocks;
      if (!listed.stride) continue;
      if (blocks.stride && !sameBindings(listed, blocks))
        throw std::invalid_argument("an attention dispatch's sequences bind different block lists");
      blocks = listed;
    }
    return blocks;
  };
  // A dispatch's sequences read one layer, which SplashAttentionParams::kv
  // places in their pages' extents: where a planned dispatch's sequences read
  // two placements (a spilled history staged apart from the pool), each run of
  // them that reads one is a dispatch of its own, on the planned dispatch's
  // partial slots. Every split reaches the command's page tables.
  const auto encode = [&](const AttentionPlan::Dispatch &dispatch, SplashKvLayer layer, uint32_t firstSlot) {
    kv::AttentionParams params{.sequences = dispatch.sequences,
                               .first_sequence = dispatch.first,
                               .rows = rows.rows,
                               .tiles = dispatch.tiles,
                               .trees = rows.tree ? 1U : 0U,
                               .last_rows = last ? 1U : 0U,
                               .kv = layer,
                               .sequence = {},
                               .tile_sequence = {}};
    // A located dispatch's sequences all read lists.
    const AttentionBlocks blocks = dispatchBlocks(dispatch);
    uint32_t tile = 0, slot = firstSlot;
    for (uint32_t d = 0; d < dispatch.sequences; ++d) {
      const uint32_t s = dispatch.first + d;
      const AttentionPlan::Sequence &sequence = planned[s];
      const AttentionHistory &history = histories[s];
      if (blocks.locations && !history.blocks.stride)
        throw std::invalid_argument("a located attention dispatch's sequences all read block lists");
      SplashAttentionSequence &entry = params.sequence[d];
      entry = sequenceRows(sequences[s], command, s, sequence.firstTile * kv::kAttentionTileRows);
      entry.split_count = sequence.splits;
      entry.first_slot = slot;
      entry.block_stride = history.blocks.stride;
      entry.block_list = history.blocks.stride ? history.blocks.list + sequence.firstTile * SPLASH_SPARSE_PARTS : 0;
      const uint32_t tiles = kv::attentionTiles(sequence.rows) - sequence.firstTile;
      placeTiles(params, d, tile, tiles);
      tile += tiles;
      slot += tiles * plan.layout.kvHeads * sequence.splits;
    }
    // Without tree rows a split binds another buffer of the dispatch for
    // them, of which it reads nothing.
    metal::BufferList split{queries, partials, statistics, rows.tree ? rows.tree : partials, rows.layout};
    metal::BufferList reduce{partials, statistics, gates, output.hidden, tableInput, tableSums, rows.layout};
    if (plan.sparse) {
      // Without lists, or without tree rows for the row masks, a sparse
      // kernel binds another buffer of the dispatch for them, of which it
      // reads nothing.
      const metal::MetalBuffer &lists = blocks.stride ? blocks.lists : partials;
      const metal::MetalBuffer &counts = blocks.stride ? blocks.counts : partials;
      const metal::MetalBuffer &rowMasks = blocks.stride && rows.tree ? blocks.rowMasks : partials;
      split.insert(split.end(), {lists, counts, rowMasks});
      if (blocks.locations) split.insert(split.end(), {blocks.locations, blocks.locationPages});
      reduce.push_back(counts);
    }
    if (plan.sinks) reduce.push_back(sinks);
    const std::string splitPipeline = plan.splitPipeline(static_cast<bool>(blocks.locations));
    const metal::DispatchSize threads{metal::CommandGraph::kDefaultThreads, 1, 1};
    if (plan.stepSplits()) {
      // The device's list, and its grid.
      graph.add(splitPipeline, std::move(split), params, plan.splitGroups(dispatch),
                metal::IndirectGrid{rows.splits, offsetof(SplashAttentionSplits, threadgroups)}, threads);
      graph.alsoBind(rows.splits);
      graph.addresses(pageTables);
      graph.add(reducePipeline, std::move(reduce), params, plan.reduceGroups(dispatch), headThreads(plan.layout));
      graph.alsoBind(rows.splits);
      return slot;
    }
    const SplashAttentionSplits listed = plan.sparse ? SplashAttentionSplits{}
                                                     : listSplits(params, plan.layout.kvHeads,
                                                                  denseTileParts(plan.queryHeads, plan.layout));
    graph.add(splitPipeline, std::move(split), params, plan.splitGroups(dispatch), threads);
    if (!plan.sparse) graph.alsoBind(listed);
    graph.addresses(pageTables);
    if (join) {
      join->before(graph);
      for (const metal::MetalBuffer &buffer : join->buffers) reduce.push_back(buffer);
    }
    graph.add(reducePipeline, std::move(reduce), params, plan.reduceGroups(dispatch), headThreads(plan.layout));
    if (!plan.sparse) graph.alsoBind(listed);
    if (join) graph.alsoBind(join->params);
    return slot;
  };
  if (plan.stepSplits()) {
    const SplashKvLayer layer = histories.front().kv;
    for (const AttentionHistory &history : histories)
      if (!sameLayer(history.kv, layer)) throw std::invalid_argument("a decode step's lanes read one layer");
    static_cast<void>(encode(plan.dispatches().front(), layer, 0));
    return table ? PreparedInput{output.hidden, output.input} : PreparedInput{};
  }
  // A chunk's split, which writes the rows of its sequences of one split
  // itself, and the reduce of each sequence that left partials.
  const auto encodeChunk = [&](const AttentionPlan::Dispatch &dispatch, SplashKvLayer layer) {
    SplashAttentionChunkParams params{.attention = {.sequences = dispatch.sequences,
                                                    .first_sequence = dispatch.first,
                                                    .rows = rows.rows,
                                                    .tiles = dispatch.tiles,
                                                    .trees = 0,
                                                    .last_rows = last ? 1U : 0U,
                                                    .kv = layer,
                                                    .sequence = {},
                                                    .tile_sequence = {}},
                                      .sequence = 0,
                                      .entry_shift = plan.chunkPlaces(dispatch).entryShift,
                                      .pass = 0,
                                      .pass_pages = plan.passPages(),
                                      .passes = {},
                                      .place_sequence = {}};
    const AttentionBlocks blocks = dispatchBlocks(dispatch);
    if (blocks.locations) throw std::invalid_argument("a prompt chunk reads no located blocks");
    uint32_t place = 0, slot = 0, passes = 1;
    for (uint32_t d = 0; d < dispatch.sequences; ++d) {
      const uint32_t s = dispatch.first + d;
      const AttentionPlan::Dispatch share = plan.chunkShare(planned[s]);
      SplashAttentionSequence &entry = params.attention.sequence[d];
      entry = sequenceRows(sequences[s], command, s, 0);
      entry.split_count = share.splits;
      entry.first_slot = slot;
      entry.block_stride = histories[s].blocks.stride;
      entry.block_list = histories[s].blocks.stride ? histories[s].blocks.list : 0;
      const uint32_t step = 1U << params.entry_shift, end = (place + share.tiles + step - 1) / step * step;
      placeParts(params, d, place, end);
      place = end;
      slot += share.slots;
      passes = std::max(passes, planned[s].passes);
      params.passes[d] = static_cast<uint8_t>(planned[s].passes);
    }
    metal::BufferList split{queries, partials, statistics, gates, output.hidden, rows.layout};
    metal::BufferList reduce{partials, statistics, gates, output.hidden, rows.layout};
    if (plan.sparse) {
      const metal::MetalBuffer &counts = blocks.stride ? blocks.counts : partials;
      split.insert(split.end(), {blocks.stride ? blocks.lists : partials, counts});
      reduce.push_back(counts);
    }
    if (plan.sinks) {
      split.push_back(sinks);
      reduce.push_back(sinks);
    }
    for (; params.pass < passes; ++params.pass) {
      graph.add(std::string(plan.splitPipeline()), split, params, plan.splitGroups(dispatch), headThreads(plan.layout));
      graph.addresses(pageTables);
    }
    params.pass = 0;
    for (; params.sequence < dispatch.sequences; ++params.sequence) {
      const AttentionPlan::Sequence &sequence = planned[dispatch.first + params.sequence];
      if (sequence.splits > 1)
        graph.add(reducePipeline, reduce, params, plan.chunkReduceGroups(sequence), headThreads(plan.layout));
    }
  };
  for (const AttentionPlan::Dispatch &dispatch : plan.dispatches()) {
    const uint32_t end = dispatch.first + dispatch.sequences;
    uint32_t slot = 0;
    for (uint32_t first = dispatch.first, next = first; first < end; first = next) {
      const SplashKvLayer layer = histories[first].kv;
      AttentionPlan::Dispatch run{.first = first};
      if (plan.chunk) {
        for (; next < end && sameLayer(histories[next].kv, layer); ++next)
          run.add(plan.chunkShare(planned[next]));
        encodeChunk(run, layer);
        continue;
      }
      for (; next < end && sameLayer(histories[next].kv, layer); ++next) {
        const AttentionPlan::Sequence &sequence = planned[next];
        const uint32_t tiles = kv::attentionTiles(sequence.rows) - sequence.firstTile;
        ++run.sequences;
        run.tiles += tiles;
        run.splits = std::max(run.splits, sequence.splits);
        run.slots += tiles * sequence.splits;
      }
      slot = encode(run, layer, slot);
    }
  }
  return table ? PreparedInput{output.hidden, output.input} : PreparedInput{};
}

void PagedAttention::addBlockLists(metal::CommandGraph &graph, const metal::MetalBuffer &mask, uint32_t maskWords,
                                   std::span<const BlockListRows> sequences, const AttentionRows &rows,
                                   const AttentionBlocks &blocks) {
  // The sparse kernels read a list's rows as an attention tile's part's, each
  // a bit of an entry.
  static_assert(kv::kAttentionListRows <= SPLASH_ATTENTION_BLOCK_ROW_BITS, "a block list entry holds a bit per row");
  if (sequences.empty() || sequences.size() > SPLASH_MAXIMUM_BATCH_WIDTH || !maskWords || !blocks.stride ||
      !rows.rows)
    throw std::invalid_argument("invalid attention block lists");
  SplashAttentionBlockListParams params{
      .mask_words = maskWords, .stride = blocks.stride,
      .sequences = static_cast<uint32_t>(sequences.size()), .rows = rows.rows, .sequence = {}};
  uint64_t lists = 0;
  uint32_t widest = 0, entries = 0;
  for (size_t index = 0; index < sequences.size(); ++index) {
    const BlockListRows &sequence = sequences[index];
    if (!sequence.rows) throw std::invalid_argument("invalid attention block lists");
    const uint64_t historyBlocks =
        (uint64_t{sequence.firstPosition} + sequence.rows + SPLASH_ATTENTION_BLOCK_TOKENS - 1) /
        SPLASH_ATTENTION_BLOCK_TOKENS;
    if (uint64_t{maskWords} * 32 < historyBlocks)
      throw std::invalid_argument("attention block masks narrower than their rows' history");
    const uint32_t sequenceLists = kv::attentionLists(sequence.rows);
    lists = std::max(lists, uint64_t{blocks.list} + sequence.list + sequenceLists);
    widest = std::max(widest, sequenceLists);
    entries = std::max(entries, sequence.sequence + 1);
    params.sequence[index] = {.sequence = sequence.sequence, .row_bound = sequence.rows,
                              .first_position = sequence.firstPosition, .list = blocks.list + sequence.list};
  }
  requireBytes(rows.layout, uint64_t{entries} * sizeof(SplashLaneRows), "attention layout");
  requireBytes(mask, uint64_t{rows.rows} * maskWords * sizeof(uint32_t), "attention block mask");
  requireBytes(blocks.lists, lists * blocks.stride * sizeof(uint32_t), "attention block lists");
  requireBytes(blocks.counts, lists * sizeof(uint32_t), "attention block list counts");
  graph.add("attention_block_lists", {mask, blocks.lists, blocks.counts, rows.layout}, params,
            {widest, sequences.size(), 1}, {SPLASH_ATTENTION_BLOCK_LIST_THREADS, 1, 1});
}

void PagedAttention::addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                                   const LaneTable &pageTables, std::span<const uint32_t> committed,
                                   uint32_t laneRows, const metal::MetalBuffer &paths) {
  addKvPathCommit(graph, commitKernel, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

void PagedAttention::addStageLayer(metal::CommandGraph &graph, SplashKvLayer poolLayer, metal::MetalBuffer poolTable,
                                   SplashKvLayer stagedLayer, metal::MetalBuffer stagedTable, uint32_t firstPage,
                                   uint32_t pages, kv::Layout layout) {
  if (!layout.valid() || !pages) throw std::invalid_argument("invalid KV stage geometry");
  // Both tables hold the staged pages' entries.
  const uint64_t tableBytes = (uint64_t{firstPage} + pages) * sizeof(SplashKvPage);
  requireBytes(poolTable, tableBytes, "KV stage pool table");
  requireBytes(stagedTable, tableBytes, "KV stage staged table");
  const SplashKvStageParams params{poolLayer, stagedLayer, firstPage,
                                   static_cast<uint32_t>(layout.dataBytesPerLayerPage()),
                                   static_cast<uint32_t>(layout.scaleBytesPerLayerPage())};
  graph.add("paged_kv_stage_layer", {std::move(poolTable), std::move(stagedTable)}, params, {pages, 1, 1});
}

void PagedAttention::addQueries(metal::CommandGraph &graph, metal::MetalBuffer packed, const NormWeights &queryNorm,
                                metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin, metal::MetalBuffer queries,
                                SplashKvLayer layer, const LaneTable &pageTables,
                                std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                                uint32_t queryHeads, kv::Layout layout, AttentionVariant variant) {
  const CompiledAttention &kernel = compiledAttention(queryHeads, layout, variant);
  const CommandRows command = commandRows(sequences, layout);
  requirePageTables(pageTables, sequences);
  requireRows(rows, command, sequences.size());
  requireBytes(packed, uint64_t{rows.rows} * packedWidth(kernel) * 2, "attention queries' packed rows");
  requireQueries(queries, command, queryHeads / layout.kvHeads, layout, command.last.chunk_tokens);
  metal::BufferList bindings = projectionBindings(kernel, variant, rows.rows, std::move(packed), queryNorm, queryNorm,
                                                  std::move(ropeCos), std::move(ropeSin), std::move(queries));
  bindings.push_back(rows.layout);
  // The kernel's threadgroups past the query heads are the K and V heads' stores: none is dispatched.
  graph.add(qkNormKernel(kernelName(kernelFormat(layout) + "_qkv",
                                    std::string(kernel.suffix) + (variant.rotated ? "" : "_nope")),
                         kernel, queryNorm, queryNorm, layout.headDimension),
            std::move(bindings), everyRow(sequences, command, rows, layer),
            rowGroups(queryHeads, command, sequences.size()), {layout.headDimension, 1, 1});
  graph.addresses(pageTables);
}

} // namespace splash::ops
