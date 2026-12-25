#include "ops/PagedAttention.hpp"

#include "ops/AttentionPlanning.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {

namespace {

constexpr uint32_t kLaneTiles = SPLASH_TARGET_VERIFY_ROWS / kv::kAttentionTileRows;
static_assert(SPLASH_TARGET_VERIFY_ROWS % kv::kAttentionTileRows == 0, "a verify lane is whole tiles");

// Threadgroups a GPU core that a dense decode step's splits may fill, twice as many for lanes in a chunk's parts.
constexpr uint32_t kStepThreadgroupsPerCore = 8;

bool selectsBlocks(kv::Layout layout) { return layout.reads == kv::Reads::SelectedBlocks; }

// The splits a tile of a sparse verify plan that fill the device's threadgroups; also sizes the step's workspace.
uint32_t sparseVerifySplits(const AttentionCalibration &calibration, kv::Layout layout, uint32_t tiles) {
  const uint64_t threadgroups = uint64_t{calibration.sparseVerifyThreadgroupsPerCore} * calibration.cores;
  return static_cast<uint32_t>(std::clamp<uint64_t>(
      threadgroups / (uint64_t{layout.kvHeads} * SPLASH_SPARSE_PARTS * tiles), 1, kv::kAttentionMaximumSplits));
}

uint32_t denseTileParts(uint32_t queryHeads, kv::Layout layout) {
  return SPLASH_ATTENTION_TILE_PARTS(queryHeads / layout.kvHeads);
}

SplashAttentionTileCosts stepCosts(const AttentionCalibration &calibration, bool laneParts, uint32_t headDimension) {
  if (laneParts) {
    const ChunkPartCosts &part = *calibration.chunkPart;
    return {.cores = calibration.cores,
            .resident = static_cast<uint32_t>(residentParts(part, calibration.cores, headDimension)),
            .split_ns = part.splitNs,
            .page_ns = part.pageNs,
            .core_page_ns = part.corePageNs * headDimension / 256,
            .queue_pages = 0};
  }
  const DecodeTileCosts &tile = calibration.denseDecodeTile;
  if (!tile.residentPerFourCores) throw std::invalid_argument("a decode step's splits take its tile's costs");
  return {.cores = calibration.cores,
          .resident = std::max(tile.residentPerFourCores * calibration.cores / 4, 1U),
          .split_ns = tile.splitNs,
          .page_ns = tile.pageNs,
          .core_page_ns = tile.corePageNs,
          .queue_pages = tile.queuePages};
}

uint32_t listedSlots(uint32_t workspaceSlots) { return std::min(workspaceSlots, SPLASH_ATTENTION_DISPATCH_SPLITS); }

// Must match the kernels' sources.
struct CompiledAttention final {
  uint32_t queryHeads;
  uint32_t kvHeads;
  uint32_t headDimension;
  kv::Reads reads;
  bool gated;
  bool sinks;
  uint32_t rotaryPairs;
  // Also compiled for a projection without RoPE.
  bool unrotated;
  // Also compiled for a window of this many keys before each row; 0 for none.
  uint32_t windowTokens;
  std::string_view suffix;
  std::string_view commitSuffix;
  kv::Formats formats = kv::kElementFormats | kv::kRotatedFormats;
  // Gates follow all heads' queries, not each its own head's.
  bool gatesAfterQueries = false;
  double normEpsilon = SPLASH_RMS_EPSILON;
  kv::Formats pairFormats = 0;
  [[nodiscard]] constexpr bool laneParts() const noexcept { return queryHeads / kvHeads % 8 == 0; }
};
constexpr std::array kCompiledAttention{
    CompiledAttention{24, 4, 256, kv::Reads::EveryPage, true, false, 32, false, 0, "", ""},
    CompiledAttention{16, 2, 256, kv::Reads::EveryPage, true, false, 32, false, 0, "_kv2_g8", "_kv2_g8"},
    CompiledAttention{32, 2, 256, kv::Reads::EveryPage, true, false, 32, false, 0, "_kv2_g16", "_kv2_g8"},
    CompiledAttention{24, 2, 256, kv::Reads::SelectedBlocks, true, false, 32, false, 0, "_kv2_g12_vt", "_kv2_vt"},
    CompiledAttention{16, 2, 256, kv::Reads::SelectedBlocks, true, false, 32, false, 0, "_kv2_g8_vt", "_kv2_vt",
                      kv::kElementFormats | kv::kRotatedFormats | kv::formatBit(kv::Format::Nvfp4), false,
                      SPLASH_RMS_EPSILON, kv::formatBit(kv::Format::Int8)},
    CompiledAttention{32, 4, 128, kv::Reads::EveryPage, false, true, 64, true, 512, "_kv4_g8_d128", "_kv4_d128"},
    CompiledAttention{32, 2, 128, kv::Reads::EveryPage, true, false, 64, true, 2047, "_kv2_g16_d128", "_kv2_d128",
                      kv::kElementFormats | kv::formatBit(kv::Format::Q4), true, SPLASH_RMS_EPSILON_E5},
};

bool storesLayout(const CompiledAttention &compiled, kv::Layout layout) {
  return compiled.kvHeads == layout.kvHeads && compiled.headDimension == layout.headDimension &&
         kv::valuesTokenMajorFor(compiled.reads) == layout.valuesTokenMajor &&
         (compiled.formats & kv::formatBit(layout.format));
}

std::string_view commitSuffix(kv::Layout layout) {
  if (layout.valid())
    for (const CompiledAttention &compiled : kCompiledAttention)
      if (storesLayout(compiled, layout)) return compiled.commitSuffix;
  throw std::invalid_argument("no KV store kernel for layout");
}

// Throws when no kernel is compiled for this geometry and variant.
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

std::string kernelName(std::string_view name, std::string_view suffix) {
  return "attention_" + std::string(name) + std::string(suffix);
}

std::string splitSuffix(const CompiledAttention &compiled, AttentionVariant variant) {
  return std::string(compiled.suffix) + (variant.windowTokens ? "_w" + std::to_string(variant.windowTokens) : "");
}

std::string commitKernel(kv::Layout layout) { return kernelName(kernelFormat(layout) + "_commit", commitSuffix(layout)); }

// One dispatch normalizes both, so their norms must share a stored type and the epsilon its kernels compute.
std::string qkNormKernel(std::string_view name, const CompiledAttention &compiled, const NormWeights &queryNorm,
                         const NormWeights &keyNorm, uint32_t headDimension) {
  if (queryNorm.epsilon != compiled.normEpsilon)
    throw std::invalid_argument("no attention kernel for the q/k norms' epsilon");
  std::string kernel = normKernel(name, queryNorm, headDimension);
  if (normKernel(name, keyNorm, headDimension) != kernel)
    throw std::invalid_argument("query and key norms differ in type or epsilon");
  return kernel;
}

kv::AttentionParams everyRow(std::span<const kv::ChunkedPrefillParams> sequences, const CommandRows &command,
                             const AttentionRows &rows, SplashKvLayer layer = {}) {
  kv::AttentionParams params{.sequences = static_cast<uint32_t>(sequences.size()),
                             .first_sequence = 0,
                             .rows = rows.rows,
                             .trees = rows.tree ? 1U : 0U,
                             .last_rows = 0,
                             .kv = layer,
                             .sequence = {},
                             .tile_sequence = {}};
  for (size_t s = 0; s < sequences.size(); ++s) params.sequence[s] = sequenceRows(sequences[s], command, s, 0);
  return params;
}

metal::DispatchSize rowGroups(uint64_t groups, const CommandRows &command, size_t sequences) {
  return {groups, command.mostRows, sequences};
}

// `reach`: the rows that the kernels read of the last sequence's.
void requireQueries(const metal::MetalBuffer &queries, const CommandRows &rows, uint32_t group, kv::Layout layout,
                    uint32_t reach) {
  requireBytes(queries, rows.rowBytes(uint64_t{group} * layout.headDimension, reach), "attention query");
}

// Every query head's q and, if gated, its gate, then the K and V heads.
uint64_t packedWidth(const CompiledAttention &compiled) {
  return (uint64_t{compiled.queryHeads} * (compiled.gated ? 2 : 1) + uint64_t{compiled.kvHeads} * 2) *
         compiled.headDimension;
}
uint64_t gateBytes(uint64_t rows, const CompiledAttention &compiled) {
  return rowBytes(rows, packedWidth(compiled), uint64_t{compiled.queryHeads} * 2 * compiled.headDimension, 2);
}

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

void requireSinks(const metal::MetalBuffer &sinks, bool takes, uint32_t queryHeads) {
  if (takes)
    requireBytes(sinks, uint64_t{queryHeads} * sizeof(float), "attention sinks");
  else if (sinks)
    throw std::invalid_argument("the attention kernels take no sinks");
}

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

bool sameBindings(const AttentionBlocks &a, const AttentionBlocks &b) {
  return a.lists.sameView(b.lists) && a.counts.sameView(b.counts) && a.locations.sameView(b.locations) &&
         a.locationPages.sameView(b.locationPages) && a.rowMasks.sameView(b.rowMasks);
}

// A thread for each dimension of one fused row.
metal::DispatchSize headThreads(kv::Layout layout) { return {layout.headDimension, 1, 1}; }

uint32_t partRowsOf(bool sparse, uint32_t group, uint32_t listRows = kv::kAttentionListRows) {
  return sparse ? listRows * group : SPLASH_ATTENTION_CHUNK_PART_ROWS;
}
uint32_t partialsSlots(bool sparse) { return sparse ? 1 : SPLASH_ATTENTION_CHUNK_CODE_SLOTS; }
static_assert(SPLASH_ATTENTION_CHUNK_CODE_SLOTS == sizeof(float), "a partial takes the bytes of its codes");
// The pages of a KV head whose keys and values fill a pass of a chunk's parts, in whole steps of a page a simdgroup.
uint32_t passPagesOf(uint32_t passBytes, uint32_t dataBytesPerTokenHead, uint32_t headDimension) {
  const uint32_t stepPages = headDimension / 32;
  return passBytes / (2 * kv::kPageTokens * dataBytesPerTokenHead) / stepPages * stepPages;
}
// A prompt chunk's parts read INT8 codes of a byte. A rotated format's 4-bit pages are first expanded to them, into a
// stage of as many pages, two passes' as the last pass reads fewer than that. 0 for pages read as they lie.
uint32_t stagePagesOf(kv::Layout layout, const AttentionCalibration &calibration) {
  if (!kv::rotated(layout.format) || !kv::formatFacts(layout.format)->codeGroup || selectsBlocks(layout) ||
      !calibration.chunkPart)
    return 0;
  return 2 * passPagesOf(calibration.chunkPassBytes, layout.headDimension, layout.headDimension);
}
// The stage's page table, an entry a page of the longest history, lies before its pages, which start at a page index's
// alignment.
constexpr uint64_t kStageTableBytes = uint64_t{kv::kMaximumPhysicalTokens} / kv::kPageTokens * sizeof(SplashKvPage);
uint64_t stageBytesOf(uint32_t pages, kv::Layout layout) {
  layout.format = kv::Format::Int8;
  return pages ? kStageTableBytes + (uint64_t{1} << SPLASH_KV_PAGE_INDEX_BITS) + pages * layout.bytesPerLayerPage() : 0;
}
// Whether a chunk repays the expansion of its pages, which costs as much for one row as for all. Its KV heads' `parts`
// must be a few to read each page; and where the history takes passes, whose parts do not split, they must fill the GPU
// too, by three of 256 dimensions for two cores: tiles of many splits read such a history on every core.
bool repaysStage(uint32_t cores, kv::Layout layout, uint32_t parts, uint64_t pages, uint32_t stagePages) {
  return parts >= 8 && (pages <= stagePages ||
                        uint64_t{2} * layout.kvHeads * parts * layout.headDimension >= uint64_t{3} * 256 * cores);
}
AttentionWorkspace chunkWorkspace(uint64_t slots, bool sparse, uint32_t group, uint32_t headDimension) {
  const AttentionWorkspace partials = attentionWorkspace(slots * partRowsOf(sparse, group), headDimension);
  return {partials.partialsBytes / partialsSlots(sparse), partials.statisticsBytes / partialsSlots(sparse)};
}

} // namespace

AttentionWorkspace AttentionPlan::workspace() const noexcept {
  uint64_t slots = 0;
  for (const Dispatch &dispatch : dispatches()) slots = std::max<uint64_t>(slots, dispatch.slots);
  AttentionWorkspace result = chunk ? chunkWorkspace(slots, sparse, queryHeads / layout.kvHeads, layout.headDimension)
                                    : attentionWorkspace(slots * slotRows(queryHeads), layout.headDimension);
  result.partialsBytes += stageBytesOf(stagePages_, layout);
  return result;
}

uint32_t AttentionPlan::partRows(const Sequence &sequence) const noexcept {
  return partRowsOf(sparse, queryHeads / layout.kvHeads, sequence.listRows);
}

uint32_t AttentionPlan::chunkParts(const Sequence &sequence) const noexcept {
  const uint32_t part = partRows(sequence);
  return lastRows_ ? 1 : (sequence.rows * (queryHeads / layout.kvHeads) + part - 1) / part;
}

AttentionPlan::Dispatch AttentionPlan::chunkShare(const Sequence &sequence) const noexcept {
  const uint32_t places = chunkParts(sequence) * sequence.splits, threadgroups = places * layout.kvHeads;
  const uint32_t partials = partialsSlots(sparse);
  // Of parts of kAttentionListRows rows, whatever the sequence's have.
  uint32_t slots = (threadgroups * partials * sequence.listRows + kv::kAttentionListRows - 1) / kv::kAttentionListRows;
  // Without partials a part needs slots only for its codes, in whole partials' slots for the next sequence's sake.
  if (!reduces(sequence) && sequence.passes == 1)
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

// A sparse grid's x is the KV head, then the part, then the split. A chunk's grid has one dimension, as a grid of the
// KV heads by the places is much slower at some counts.
metal::DispatchSize AttentionPlan::splitGroups(const Dispatch &dispatch) const noexcept {
  if (chunk) return {uint64_t{layout.kvHeads} * chunkPlaces(dispatch).places, 1, 1};
  if (sparse) return {uint64_t{layout.kvHeads} * SPLASH_SPARSE_PARTS * dispatch.splits, dispatch.tiles, 1};
  const uint32_t parts = stepSplits_ ? stepSplits_->parts : denseTileParts(queryHeads, layout);
  if (parts == 1 || stepSplits_) return {layout.kvHeads, uint64_t{dispatch.slots} * parts, 1};
  uint64_t places = 0;
  for (const Sequence &sequence : sequences().subspan(dispatch.first, dispatch.sequences))
    places += (denseParts(sequence.rows, parts) - sequence.firstTile * parts) * sequence.splits;
  return {layout.kvHeads, places, 1};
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
  requireCores(calibration);
  if (step == StepKind::Decode)
    for (const kv::ChunkedPrefillParams &chunk : sequences)
      if (chunk.chunk_tokens != sequences.front().chunk_tokens || chunk.chunk_tokens > SPLASH_TARGET_VERIFY_ROWS)
        throw std::invalid_argument("a decode step's lanes share a lane cap of at most a verify block's rows");
  const bool sparse = selectsBlocks(layout);
  // The parts are compiled for the quads layout alone.
  const std::optional<ChunkPartCosts> &costs = sparse ? calibration.chunkListPart : calibration.chunkPart;
  const bool rotated = kv::rotated(layout.format);
  const uint32_t headGroup = queryHeads / layout.kvHeads;
  bool inParts = step == StepKind::Prefill && costs && !(rotated && sparse);
  uint32_t stagePages = 0;
  if (inParts && rotated && kv::formatFacts(layout.format)->codeGroup) {
    stagePages = stagePagesOf(layout, calibration);
    const uint64_t stageBytes = stageBytesOf(stagePages, layout);
    // One chunk that does not repay its expansion keeps its command in tiles.
    inParts = stagePages && capacity.partialsBytes > stageBytes &&
              std::ranges::all_of(sequences, [&](const kv::ChunkedPrefillParams &chunk) {
                return repaysStage(calibration.cores, layout,
                                   SPLASH_ATTENTION_CHUNK_PARTS(chunk.chunk_tokens, headGroup),
                                   readPages(uint64_t{chunk.committed_tokens} + chunk.chunk_tokens, variant.windowTokens),
                                   stagePages);
              });
    if (inParts) capacity.partialsBytes -= stageBytes;
    else stagePages = 0;
  }
  if (inParts && calibration.matmulLanes != MatmulLanes::Quads)
    throw std::invalid_argument("a prompt chunk's parts are not this GPU family's: they need the quads matmul lanes");
  const bool mayPair = inParts && variant.selectedBlocks && (kernel.pairFormats & kv::formatBit(layout.format));
  // A rotated format's keys reach the scores as INT8 codes.
  const bool mayInt8 = int8Activations == Int8Activations::On &&
                       (layout.format == kv::Format::Int8 || rotated);
  const AttentionWorkspace slot = inParts ? chunkWorkspace(1, sparse, headGroup, layout.headDimension)
                                          : attentionWorkspace(slotRows(queryHeads), layout.headDimension);
  const uint64_t slots = std::min(capacity.partialsBytes / slot.partialsBytes,
                                  capacity.statisticsBytes / slot.statisticsBytes);
  AttentionPlan plan(layout, queryHeads, sparse, inParts, kernel.sinks,
                     static_cast<uint32_t>(std::min<uint64_t>(slots, std::numeric_limits<uint32_t>::max())));
  plan.stagePages_ = stagePages;
  plan.windowTokens_ = variant.windowTokens;
  if (inParts && !sparse && !variant.windowTokens)
    plan.passPages_ = passPagesOf(calibration.chunkPassBytes,
                                  stagePages ? layout.headDimension : layout.dataBytesPerTokenHead(), layout.headDimension);
  // The pages of the longest split at the host's splits, whatever the device picks.
  uint64_t splitReads = 0;
  const bool stepSplits = step == StepKind::Decode && !sparse;
  uint64_t lanePages = 0, longestPages = 0;
  std::array<uint64_t, SPLASH_MAXIMUM_BATCH_WIDTH> sequencePages{};
  for (const kv::ChunkedPrefillParams &chunk : sequences) {
    const uint32_t tiles = kv::attentionTiles(chunk.chunk_tokens);
    // Sparse parts read only their lists' blocks, so several tiles keep the shared splits. One tile splits by its
    // selected blocks where their number is known.
    const uint64_t visible = uint64_t{chunk.committed_tokens} + chunk.chunk_tokens;
    const uint64_t pages = sparse && tiles > 1 ? 0 : readPages(visible, variant.windowTokens);
    uint32_t splits = attentionSplits(tiles, pages, variant.windowTokens);
    if (sparse && tiles == 1 && variant.selectedBlocks) {
      const uint64_t blocks = listBlocks(visible, chunk.chunk_tokens, variant.selectedBlocks);
      splits = std::min(splits, std::max(splash_sparse_list_splits(static_cast<uint32_t>(blocks)), 1U));
    }
    // The splits a chunk would take in tiles decide its queries' precision, in parts too.
    splitReads = std::max(splitReads, (pages + splits - 1) / splits);
    // The device picks a dense decode lane's splits, at most one a page.
    if (stepSplits) splits = static_cast<uint32_t>(std::min<uint64_t>(pages, kv::kAttentionMaximumSplits));
    sequencePages[plan.sequenceCount_] = pages;
    longestPages = std::max(longestPages, pages);
    lanePages += pages * tiles * layout.kvHeads * SPLASH_ATTENTION_LANE_PARTS(headGroup);
    // Rows that select no blocks read the same ones, which lists of more rows read fewer times. A product of 8 bits is
    // half as dear, so there pairs are never slower.
    const bool pairs = mayPair && (mayInt8 || BlockIndexer::sparse(chunk.committed_tokens, chunk.chunk_tokens,
                                                                   variant.selectedBlocks));
    plan.sequences_[plan.sequenceCount_++] = {.rows = chunk.chunk_tokens, .historyTokens = chunk.committed_tokens,
                                              .splits = splits,
                                              .listRows = pairs ? kv::kAttentionPairRows : kv::kAttentionListRows};
  }
  if (inParts) {
    const std::span<AttentionPlan::Sequence> chunk = std::span(plan.sequences_).first(plan.sequenceCount_);
    const auto partsOf = [&](size_t s, uint32_t rows) {
      return (rows * headGroup + plan.partRows(chunk[s]) - 1) / plan.partRows(chunk[s]);
    };
    // For a block list its steps.
    const auto pagesOf = [&](size_t s, uint32_t rows) -> uint64_t {
      if (!sparse) return sequencePages[s];
      const uint64_t blocks = listBlocks(uint64_t{chunk[s].historyTokens} + chunk[s].rows,
                                         std::min(rows, chunk[s].listRows), variant.selectedBlocks);
      const uint32_t listStep = chunk[s].listRows != kv::kAttentionPairRows ? SPLASH_ATTENTION_CHUNK_LIST_STEP
                                : mayInt8                                   ? SPLASH_ATTENTION_INT8_LIST_STEP
                                                                            : SPLASH_ATTENTION_PAIR_LIST_STEP;
      return (blocks + listStep - 1) / listStep;
    };
    uint64_t work = 0, lastWork = 0;
    for (size_t s = 0; s < chunk.size(); ++s) {
      work += pagesOf(s, chunk[s].rows) * layout.kvHeads * partsOf(s, chunk[s].rows);
      lastWork += pagesOf(s, 1) * layout.kvHeads;
    }
    for (size_t s = 0; s < chunk.size(); ++s) {
      const auto partSplits = [&](uint32_t rows, uint64_t chunkWork, uint32_t fewest) {
        const uint32_t groups = layout.kvHeads * partsOf(s, rows);
        const uint32_t most =
            std::clamp(plan.workspaceSlots / (groups * partialsSlots(sparse)), 1U, kv::kAttentionMaximumSplits);
        return chunkSplits(*costs, calibration.cores, layout.headDimension, groups, pagesOf(s, rows), chunkWork, fewest,
                           most);
      };
      ChunkRuns runs = chunkRuns(*costs, calibration.cores, layout.headDimension,
                                 layout.kvHeads * partsOf(s, chunk[s].rows), sequencePages[s], plan.passPages_);
      // A history longer than the stage takes passes however few its parts.
      if (stagePages && sequencePages[s] > stagePages)
        runs = {.passes = static_cast<uint32_t>(sequencePages[s] / plan.passPages_)};
      chunk[s].passes = runs.passes;
      chunk[s].splits = runs.passes > 1 ? 1 : partSplits(chunk[s].rows, work, runs.fewestSplits);
      chunk[s].lastSplits = partSplits(1, lastWork, 1);
    }
  }
  // Sparse sequences of a verify lane's tiles at most, a prompt's too, take no more splits together than fill the
  // device's threadgroups.
  uint32_t tiles = 0;
  bool few = sparse && !inParts;
  for (const AttentionPlan::Sequence &sequence : plan.sequences()) {
    tiles += sequence.tiles();
    few = few && sequence.tiles() <= kLaneTiles;
  }
  if (few)
    for (AttentionPlan::Sequence &sequence : std::span(plan.sequences_).first(plan.sequenceCount_))
      sequence.splits = std::min(sequence.splits, sparseVerifySplits(calibration, layout, tiles));
  // Where the lanes' first splits in parts nearly fill the list, a far longer history gets too few. Tiles list more.
  const uint32_t firstPlaces = tiles * SPLASH_ATTENTION_LANE_PARTS(headGroup);
  const bool crowded = 4 * firstPlaces > 3 * SPLASH_ATTENTION_LISTED_SPLITS &&
                       longestPages * firstPlaces * layout.kvHeads > 4 * lanePages;
  const bool mayLaneParts = !rotated && stepSplits && calibration.chunkPart && kernel.laneParts();
  plan.laneParts_ = mayLaneParts && !crowded &&
                    lanePages >= uint64_t{calibration.lanePartPages} * calibration.cores;
  const std::string suffix = splitSuffix(kernel, variant);
  const bool int8Queries = mayInt8 && !sparse && splitReads >= calibration.int8QueriesFromPages;
  const std::string_view form = inParts ? "_chunk" : plan.laneParts_ ? "_lanes" : sparse ? "" : "_split";
  // A chunk's parts read a rotated format's pages as INT8's.
  const std::string pages = inParts && rotated ? "q8" : kernelFormat(layout);
  plan.splitPipeline_ =
      kernelName(pages + (int8Queries ? "q" : "") + (sparse ? "_sparse" : "") + std::string(form), suffix);
  if (sparse)
    plan.locatedSplitPipeline_ = kernelName(kernelFormat(layout) + "_sparse_located", kernel.suffix);
  if (mayLaneParts)
    for (const std::string &queries : mayInt8 ? std::vector<std::string>{kernelFormat(layout), "q8q"}
                                              : std::vector<std::string>{kernelFormat(layout)})
      for (const char *other : {"_split", "_lanes"})
        if (std::string name = kernelName(queries + other, suffix); name != plan.splitPipeline_)
          plan.otherStepSplits_.push_back(std::move(name));
  plan.reducePipeline_ = kernelName(std::string(sparse ? "sparse_" : "") + (rotated ? "rotated_" : "") +
                                        (inParts ? "chunk_reduce" : "reduce"),
                                    suffix + (kernel.sinks ? "_sinks" : ""));
  if (mayPair) {
    plan.pairSplitPipeline_ =
        kernelName((mayInt8 ? "q8q" : kernelFormat(layout)) + "_sparse_chunk_pairs", suffix);
    plan.pairReducePipeline_ = kernelName(mayInt8 ? "sparse_chunk_int8_reduce" : "sparse_chunk_pairs_reduce", suffix);
  }
  if (stepSplits) {
    const uint32_t parts =
        plan.laneParts_ ? SPLASH_ATTENTION_LANE_PARTS(headGroup) : denseTileParts(queryHeads, layout);
    // One dispatch of the lanes' most splits; the device lists the actual ones within it.
    AttentionPlan::Dispatch dispatch{.sequences = plan.sequenceCount_};
    SplashAttentionStepParams params{
        .tile = stepCosts(calibration, plan.laneParts_, layout.headDimension),
        .lanes = plan.sequenceCount_,
        .lane_cap = sequences.front().chunk_tokens,
        .rows = 0,
        .slots = 0,
        .kv_heads = layout.kvHeads,
        .parts = parts,
        .pages = {}};
    for (uint32_t lane = 0; lane < plan.sequenceCount_; ++lane) {
      const AttentionPlan::Sequence &sequence = plan.sequences_[lane];
      params.pages[lane] = static_cast<uint32_t>(sequencePages[lane]);
      dispatch.tiles += sequence.tiles();
      dispatch.splits = std::max(dispatch.splits, sequence.splits);
      dispatch.slots += sequence.tiles() * sequence.splits;
    }
    params.slots = dispatch.slots =
        std::min({dispatch.slots, stepSlots(queryHeads, layout, plan.sequenceCount_, calibration),
                  listedSlots(plan.workspaceSlots), SPLASH_ATTENTION_LISTED_SPLITS / parts});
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
    // A history longer than the stage keeps its passes.
    if (plan.stagePages_ && sequence.passes > 1) continue;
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
    // The stage holds one sequence's pages.
    if (!plan.dispatchCount_ || plan.stagePages_ || sequences[s].listRows != sequences[s - 1].listRows ||
        plan.dispatches_[plan.dispatchCount_ - 1].slots + share.slots > plan.workspaceSlots)
      plan.dispatches_[plan.dispatchCount_++] = {.first = s};
    plan.dispatches_[plan.dispatchCount_ - 1].add(share);
  }
}

uint32_t PagedAttention::stepSlots(uint32_t queryHeads, kv::Layout layout, uint32_t lanes,
                                   const AttentionCalibration &calibration) {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("invalid attention sequences");
  if (selectsBlocks(layout)) {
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

uint64_t PagedAttention::stageBytes(kv::Layout layout, const AttentionCalibration &calibration) {
  return stageBytesOf(stagePagesOf(layout, calibration), layout);
}

AttentionWorkspace PagedAttention::workspace(uint32_t slots, uint32_t queryHeads, kv::Layout layout) {
  (void)compiledAttention(queryHeads, layout);
  if (!slots) throw std::invalid_argument("invalid attention workspace slots");
  return attentionWorkspace(slots * slotRows(queryHeads), layout.headDimension);
}

bool PagedAttention::compiles(uint32_t queryHeads, kv::Layout layout, bool gated, uint32_t rotaryPairs,
                              bool gatesAfterQueries) {
  const CompiledAttention &compiled = compiledAttention(queryHeads, layout);
  return compiled.gated == gated && compiled.rotaryPairs == rotaryPairs &&
         compiled.gatesAfterQueries == gatesAfterQueries;
}

kv::ChunkedPrefillParams PagedAttention::chunkParams(uint64_t logicalPosition, uint32_t chunkTokens,
                                                     uint32_t pageTableEntries) {
  if (logicalPosition > std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("KV logical position exceeds kernel ABI");
  const kv::ChunkedPrefillParams params{static_cast<uint32_t>(logicalPosition), chunkTokens,
                                        kv::pagesOf(chunkTokens) * kv::kPageTokens, pageTableEntries};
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

// Expands the pages that one pass of a sequence's parts reads.
void PagedAttention::addStagePass(metal::CommandGraph &graph, const AttentionPlan &plan,
                                  const AttentionPlan::Sequence &sequence, uint32_t pass, SplashKvLayer layer,
                                  const metal::MetalBuffer &pageTable, const metal::MetalBuffer &stage) {
  const kv::FormatFacts &facts = *kv::formatFacts(plan.layout.format);
  const uint32_t window = plan.windowTokens_, history = sequence.historyTokens;
  const uint32_t first = std::max(window && history > window ? (history - window) / kv::kPageTokens : 0,
                                  pass * plan.passPages()),
                 end = pass + 1 < sequence.passes ? (pass + 1) * plan.passPages() : kv::pagesOf(history + sequence.rows);
  graph.add("attention_rotated_expand", {pageTable, stage},
            SplashKvExpandParams{.pool = layer,
                                 .first_page = first,
                                 .stage_pages = plan.stagePages_,
                                 .table_bytes = static_cast<uint32_t>(kStageTableBytes),
                                 .kv_heads = plan.layout.kvHeads,
                                 .head_dimension = plan.layout.headDimension,
                                 .key_bits = facts.dataBits,
                                 .value_bits = facts.valueBits ? facts.valueBits : facts.dataBits},
            {plan.layout.kvHeads, end - first, 1}, headThreads(plan.layout));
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
                                           metal::MetalBuffer sinks) {
  const CommandRows command = commandRows(sequences, plan.layout);
  const std::span<const AttentionPlan::Sequence> planned = plan.sequences();
  if (planned.size() != sequences.size() || histories.size() != sequences.size())
    throw std::invalid_argument("attention sequences do not match the plan");
  for (size_t s = 0; s < sequences.size(); ++s) {
    if (sequences[s].chunk_tokens != planned[s].rows || sequences[s].committed_tokens != planned[s].historyTokens)
      throw std::invalid_argument("attention sequences do not match the plan");
    requireBlocks(histories[s].blocks, plan.sparse, planned[s].lists());
    if (histories[s].blocks.stride && histories[s].blocks.listRows != planned[s].listRows)
      throw std::invalid_argument("attention block lists have other rows than their plan's");
    // A tree row's ancestors are a bit each, and through lists the rows need their masks too.
    if (rows.tree && (plan.chunk || planned[s].firstTile || planned[s].rows > 32))
      throw std::invalid_argument("attention tree rows take whole blocks of at most 32 rows");
    if (rows.tree && histories[s].blocks.stride)
      requireBytes(histories[s].blocks.rowMasks, uint64_t{rows.rows} * sizeof(uint32_t), "attention row masks");
  }
  requirePageTables(pageTables, sequences);
  requireRows(rows, command, sequences.size());
  if (plan.stepSplits()) requireBytes(rows.splits, sizeof(SplashAttentionSplits), "attention splits");
  // The kernels read whole tiles or parts of rows, which each sequence's stride must hold.
  const uint32_t group = plan.queryHeads / plan.layout.kvHeads;
  uint32_t reach = planned.back().tiles() * kv::kAttentionTileRows;
  if (plan.chunk) {
    // A dense part of a chunk's last rows ends with them, or starts with the first where there are fewer than a part's.
    const uint32_t part = plan.partRows(planned.back()), fused = planned.back().rows * group;
    const uint32_t read = plan.lastRows() && !plan.sparse ? std::max(fused, part) : (fused + part - 1) / part * part;
    reach = (read + group - 1) / group;
  }
  requireQueries(queries, command, group, plan.layout, reach);
  // What a kernel does not read is bound to another buffer of the dispatch.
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
      std::string(plan.reducePipeline()) + tableSuffix(table ? output.input : LinearInput::Plain);
  const AttentionWorkspace workspace = plan.workspace();
  requireBytes(partials, workspace.partialsBytes, "attention partials");
  requireBytes(statistics, workspace.statisticsBytes, "attention statistics");
  requireSinks(sinks, plan.sinks, plan.queryHeads);
  // A dispatch binds one set of lists.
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
  // A dispatch reads one layer placement: each run of its sequences that shares one is encoded apart, on the planned
  // partial slots.
  const auto encode = [&](const AttentionPlan::Dispatch &dispatch, SplashKvLayer layer, uint32_t firstSlot) {
    kv::AttentionParams params{.sequences = dispatch.sequences,
                               .first_sequence = dispatch.first,
                               .rows = rows.rows,
                               .trees = rows.tree ? 1U : 0U,
                               .last_rows = last ? 1U : 0U,
                               .kv = layer,
                               .sequence = {},
                               .tile_sequence = {}};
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
    metal::BufferList split{queries, partials, statistics, rows.tree ? rows.tree : partials, rows.layout};
    metal::BufferList reduce{partials, statistics, gates, output.hidden, tableInput, tableSums, rows.layout};
    if (plan.sparse) {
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
      // The device writes the list and the grid.
      graph.add(splitPipeline, std::move(split), params, plan.splitGroups(dispatch),
                metal::IndirectGrid{rows.splits, offsetof(SplashAttentionSplits, threadgroups)},
                plan.laneParts_ ? headThreads(plan.layout) : threads);
      graph.alsoBind(rows.splits);
      graph.addresses(pageTables);
      for (const std::string &other : plan.otherStepSplits()) graph.alternate(other);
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
    graph.add(reducePipeline, std::move(reduce), params, plan.reduceGroups(dispatch), headThreads(plan.layout));
    if (!plan.sparse) graph.alsoBind(listed);
    return slot;
  };
  if (plan.stepSplits()) {
    const SplashKvLayer layer = histories.front().kv;
    for (const AttentionHistory &history : histories)
      if (!sameLayer(history.kv, layer)) throw std::invalid_argument("a decode step's lanes read one layer");
    static_cast<void>(encode(plan.dispatches().front(), layer, 0));
    return table ? PreparedInput{output.hidden, output.input} : PreparedInput{};
  }
  // The split writes the rows of single-split sequences itself, but for a rotated format's, which the reduce turns back.
  const auto encodeChunk = [&](const AttentionPlan::Dispatch &dispatch, SplashKvLayer layer) {
    SplashAttentionChunkParams params{.attention = {.sequences = dispatch.sequences,
                                                    .first_sequence = dispatch.first,
                                                    .rows = rows.rows,
                                                    .trees = 0,
                                                    .last_rows = last ? 1U : 0U,
                                                    .kv = layer,
                                                    .sequence = {},
                                                    .tile_sequence = {}},
                                      .sequence = 0,
                                      .entry_shift = plan.chunkPlaces(dispatch).entryShift,
                                      .pass = 0,
                                      .pass_pages = plan.passPages(),
                                      .turns = kv::rotated(plan.layout.format) ? 1U : 0U,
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
      entry.first_slot = slot * (kv::kAttentionListRows / planned[s].listRows);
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
    metal::MetalBuffer stage;
    LaneTable tables = pageTables;
    if (plan.stagePages_) {
      stage = partials.from(partials.sizeBytes() - stageBytesOf(plan.stagePages_, plan.layout));
      tables = std::make_shared<const std::vector<metal::MetalBuffer>>(pageTables->size(), stage);
      params.attention.kv = {plan.stagePages_, 0};
    }
    for (; params.pass < passes; ++params.pass) {
      if (stage) addStagePass(graph, plan, planned[dispatch.first], params.pass, layer, (*pageTables)[dispatch.first], stage);
      graph.add(plan.splitPipeline(dispatch), split, params, plan.splitGroups(dispatch), headThreads(plan.layout));
      graph.addresses(tables);
    }
    params.pass = 0;
    for (; params.sequence < dispatch.sequences; ++params.sequence) {
      const AttentionPlan::Sequence &sequence = planned[dispatch.first + params.sequence];
      if (!plan.reduces(sequence)) continue;
      graph.add(plan.reducePipeline(dispatch), reduce, params, plan.chunkReduceGroups(sequence),
                headThreads(plan.layout));
      if (sequence.listRows == kv::kAttentionPairRows) graph.alternate(plan.reducePipeline());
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
  static_assert(kv::kAttentionListRows <= SPLASH_ATTENTION_BLOCK_ROW_BITS, "a block list entry holds a bit per row");
  if (sequences.empty() || sequences.size() > SPLASH_MAXIMUM_BATCH_WIDTH || !maskWords || !blocks.stride ||
      !rows.rows)
    throw std::invalid_argument("invalid attention block lists");
  SplashAttentionBlockListParams params{
      .mask_words = maskWords, .stride = blocks.stride,
      .sequences = static_cast<uint32_t>(sequences.size()), .rows = rows.rows, .list_rows = blocks.listRows,
      .sequence = {}};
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
    const uint32_t sequenceLists = kv::attentionLists(sequence.rows, blocks.listRows);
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
  const uint64_t tableBytes = (uint64_t{firstPage} + pages) * sizeof(SplashKvPage);
  requireBytes(poolTable, tableBytes, "KV stage pool table");
  requireBytes(stagedTable, tableBytes, "KV stage staged table");
  if (layout.valueBytesPerLayerPage() != layout.dataBytesPerLayerPage()) {
    const SplashKvPlanesStageParams params{poolLayer, stagedLayer, firstPage,
                                           static_cast<uint32_t>(layout.dataBytesPerLayerPage()),
                                           static_cast<uint32_t>(layout.valueBytesPerLayerPage()),
                                           static_cast<uint32_t>(layout.scaleBytesPerLayerPage())};
    graph.add("paged_kv_stage_layer_planes", {std::move(poolTable), std::move(stagedTable)}, params, {pages, 1, 1});
    return;
  }
  const SplashKvStageParams params{poolLayer, stagedLayer, firstPage,
                                   static_cast<uint32_t>(layout.dataBytesPerLayerPage()),
                                   static_cast<uint32_t>(layout.scaleBytesPerLayerPage())};
  graph.add("paged_kv_stage_layer", {std::move(poolTable), std::move(stagedTable)}, params, {pages, 1, 1});
}

} // namespace splash::ops
