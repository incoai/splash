#include "ops/ExecutionPlans.hpp"

#include "metal/abi/GDN.h"
#include "metal/abi/Gguf.h"
#include "ops/DraftSelector.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace splash::ops {

ExecutionPlans::ExecutionPlans(const DeviceCapabilities &device, Int8Activations int8Activations)
    : taken_(std::make_shared<Int8PathsTaken>()), linear_(device, int8Activations, StepKind::Prefill, taken_),
      decodeLinear_(device, int8Activations, StepKind::Decode, taken_),
      draftLinear_(device, Int8Activations::Off, StepKind::Prefill),
      draftDecodeLinear_(device, Int8Activations::Off, StepKind::Decode),
      scoreLinear_(device, Int8Activations::Off, StepKind::Prefill, {}, true) {}

std::string ExecutionPlans::activationsDescription(kv::Layout layout, uint32_t queryHeads, uint32_t contextTokens,
                                                   std::span<const AttentionVariant> paged,
                                                   std::span<const RelativeAttentionVariant> relative) const {
  if (linear_.int8Activations() == Int8Activations::Off) return "bf16";
  // Whether a chunk of 8 or 64 rows at the end of the context scores INT8
  // queries in the attention the target runs: the plan names its split
  // kernel q8q then (PagedAttention::plan, RelativeAttention::plan).
  bool queries = false;
  for (const uint32_t rows : {8U, 64U}) {
    if (contextTokens <= rows) continue;
    const uint32_t history = contextTokens - rows;
    const std::array sequence{PagedAttention::chunkParams(history, rows, (rows + kv::kPageTokens - 1) /
                                                                             kv::kPageTokens * kv::kPageTokens,
                                                          (history + rows + kv::kPageTokens - 1) / kv::kPageTokens)};
    const auto q8q = [](const std::string &pipeline) { return pipeline.find("q8q") != std::string::npos; };
    for (const AttentionVariant &variant : paged)
      queries |= q8q(attention(sequence, queryHeads, layout, sequenceAttentionWorkspace(queryHeads, layout),
                               StepKind::Prefill, variant)
                         .splitPipeline());
    for (const RelativeAttentionVariant &variant : relative)
      queries |= q8q(RelativeAttention::plan(sequence, layout, calibration().attention, linear_.int8Activations(),
                                             RelativeAttention::sequenceWorkspace(layout), variant)
                         .pipeline());
  }
  std::vector<std::string> paths;
  if (taken_->prefillTile.load(std::memory_order_relaxed))
    paths.push_back("prefill chunks of more than " + std::to_string(kMaximumDecodeTileRows) + " rows");
  const bool decode = taken_->decodeTiles.load(std::memory_order_relaxed),
             prefill = taken_->prefillDecodeTiles.load(std::memory_order_relaxed);
  const std::string shortChunks = "prefill chunks of up to " + std::to_string(kMaximumInt8Rows) + " rows";
  if (decode || prefill)
    paths.push_back("rotated PQ2_0 projections in " +
                    (decode && prefill ? "decode and " + shortChunks : decode ? std::string("decode") : shortChunks));
  if (queries) paths.push_back("attention queries over long histories");
  if (paths.empty()) return "auto, bf16 throughout for this model on this GPU";
  std::string description = "auto, int8 in ";
  for (size_t index = 0; index < paths.size(); ++index)
    description += (index == 0 ? "" : index + 1 == paths.size() ? " and " : ", ") + paths[index];
  return description;
}

// A chunk's rows pick its projections' tile, and a tile's height names its
// kernels (gguf_decode_<format>_m<rows>, the register tile's _l<tiles>), so
// each tile and height a chunk takes is a class, and the prefill tile one
// more; and a MoE target's expert passes (selectMoe) where neither a class
// before nor warmup's chunk of the most rows runs their pipelines: the 8-, 16-
// or 32-row bf16 passes, staged or on the matrix tile, chained or apart, whose
// down pass compiles the column tiles a threadgroup runs, an oQh target's on
// strips of 16 or 32 columns, or the int8 passes. A hyper-connected target's
// mix norms run a threadgroup per stream of one row, then of two, and past 64
// rows a threadgroup a row (HyperConnection::normGroupRows): the first rows of
// each start a class. Every other kernel a chunk's rows pick today is one of
// two, of which one row takes one and the most rows the other (selectFloatPlan,
// a MoE router's among them, the GDN scan, which runs in blocks from
// gdnPrefill's rows on, a narrow MoE step's in-place gate/up reads, to
// MOE_NARROW_ROWS on Apple9, the staged norm, each of the two kernels of a call
// of Inkling-2-Mini's message gates (MessageGate::plan), its relative attention
// over bf16 or INT8 queries (RelativeAttention::plan) and the Neural Engine
// split, which takes no class's first chunk: AneFfn::kMinimumRows), so a chunk
// of one row and one of the most take both sides. A class no warmup ran created
// its kernels while its request waited: 19 s for the 27B's cold 17-row chunk on
// a 16-core Apple9 plan. The prefill tile's kernels at other rows than its
// chunks' a start's graphs name too (CommandGraph::prepareAlternates).
std::vector<uint32_t> ExecutionPlans::prefillRowClasses(std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                        bool hyperNorms) const {
  std::vector<uint32_t> first;
  // The projections' tiles and heights, a row group's, of the classes so far:
  // Apple9's row groups come back to a height fewer rows ran (stagedRowGroups).
  std::set<std::pair<LinearTile, uint32_t>> heights;
  uint32_t lastNorm = 0;
  // The expert passes by what names their pipelines: those of warmup's chunk
  // of the most rows and of the classes so far.
  const auto expertPasses = [&](uint32_t rows) {
    const MoeConfig c = moe ? selectMoe(calibration(), linear_.int8Activations(), StepKind::Prefill, moe->first,
                                        moe->second, rows)
                            : MoeConfig{};
    // The int8 down pass runs one column tile or several in one pipeline.
    const uint8_t downTiles = c.int8Passes ? 1 : c.downColumnTiles;
    return std::tuple{c.expertTile, c.int8Passes, c.matrixTile, c.chainedPasses, downTiles, c.trellisWide};
  };
  std::set warmedPasses{expertPasses(SPLASH_PREFILL_TOKEN_BUDGET)};
  for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
    const LinearPlan plan = linear_.plan({{GGUF_TILE_COLUMNS, GGUF_TILE_COLUMNS}, rows});
    const LinearTile tile = plan.configuration().tile;
    // Only the staged, register and matrix tiles' kernels are named by their height.
    const bool named =
        tile == LinearTile::GgufStaged || tile == LinearTile::GgufRegister || tile == LinearTile::GgufMatrix;
    const bool height = heights.emplace(tile, named ? plan.storageRows() / plan.rowGroups() : 0).second;
    const uint32_t norm = hyperNorms ? hyperNormGroupRows(rows) : 0u;
    const auto passes = expertPasses(rows);
    if (height || norm != lastNorm || !warmedPasses.contains(passes)) {
      first.push_back(rows);
      warmedPasses.insert(passes);
    }
    lastNorm = norm;
  }
  return first;
}

// A step's rows pick its projections' tile and height as a chunk's do
// (prefillRowClasses), and past the decode tiles' 128 rows each 128 rows of the
// prefill tile start a class, for its time, which grows with every 16 (from 129,
// 257 and 385 rows), on Apple9 after the staged tile's row groups
// (stagedRowGroups: each count of rows those store, up to 192), or where its
// projections take the int8 decode tiles each of their row groups of 32 (from
// 129, 161 and so on), which up to 128 rows start no class the staged tile's
// heights do not; a
// float projection's tile, which a step's rows move at the accelerator tile's
// fewest rows and at the 64-row tile whose grid first holds the
// accelerator's, the sooner the more columns the projection has
// (floatTileRows), so that past the decode tiles' rows each 64-row tile starts
// a class on Apple10 and Apple11 (from 129, 193, 257, 321, 385 and 449 rows);
// and a MoE target's plan (selectMoe): on the staged tile its expert tile
// (32-row tiles once its rows' routes outnumber its experts) and whether the
// step is narrow (MoePlan::narrow), its passes chained up to the decode tiles'
// rows and apart past them, on the matrix tile its down threadgroups of several
// column tiles from the rows that keep the cores busy so (downColumnTiles), and
// its router's float tile and the way that one's grid lies (selectFloatPlan).
// The kernels of a call of its message gates change once along the rows, both
// passes' at one (MessageGate::plan), and its hyper-connection mix norms run a
// threadgroup per stream of one row, of two once the rows outnumber the GPU's
// cores, and past 64 rows a threadgroup a row (HyperConnection::normGroupRows).
// The matrix tile's time steps at every 16 rows past 64 inside these classes,
// which start none for it: a class is priced at its last row, so 80 rows of a
// 27B's 24 lanes at 96's 171 ms, not their 158 (32-core M5 Max), but a row
// group's second fragment costs so much less than its first that a cycle takes
// whole groups either way. Over 240 logged cycles of 8, 16 and 24 lanes,
// classes of 16 rows moved no choice at 8 and 16 lanes and two of 80 at 24, for
// 0.05% more tokens a second (0.04% at a 12-core M6's times), and took a first
// start 6 to 18 s longer; a line between the classes' ends took 0.7% fewer.
std::vector<uint32_t> ExecutionPlans::decodeRowClasses(uint32_t mostRows,
                                                       std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                       DecodeRowKernels kernels) const {
  if (mostRows > SPLASH_MAXIMUM_STEP_ROWS)
    throw std::invalid_argument("a decode step holds at most SPLASH_MAXIMUM_STEP_ROWS rows");
  // The message gates' kernels of a step's rows (the accelerators', and the
  // slices' tiles), by the calls a layer makes of them, its mixer's three
  // gates and its FFN's one, in either format of their weights.
  using GateKernels = std::array<std::pair<bool, bool>, 4>;
  const auto gateKernels = [&](uint32_t rows) {
    GateKernels names;
    size_t index = 0;
    for (const uint32_t format : {QuantizedSegment::kFloat32, uint32_t{GGUF_FMT_BF16}})
      for (const uint32_t gates : {3u, 1u}) {
        const MessageGatePlan plan = messageGate(format, gates, rows);
        names[index++] = {plan.matrix, plan.slices > 1};
      }
    return names;
  };
  // A unit of one rotation block the int8 decode tiles take, whose plan's
  // storage rows name their row groups where it runs them.
  const UnitFormats int8Unit{.registerTakes = false, .decodeInt8Takes = true};
  std::vector<uint32_t> first;
  std::tuple<LinearTile, uint32_t, uint32_t, uint32_t, MoeConfig, bool, GateKernels, uint32_t> last{};
  for (uint32_t rows = 1; rows <= mostRows; ++rows) {
    const LinearPlan plan = decodeLinear_.plan({{GGUF_TILE_COLUMNS, GGUF_TILE_COLUMNS}, rows});
    const LinearTile tile = plan.configuration().tile;
    const bool named =
        tile == LinearTile::GgufStaged || tile == LinearTile::GgufRegister || tile == LinearTile::GgufMatrix;
    // Past the decode tiles' rows an oQh projection computes whole halves of the prefill tile (trellisStorageRows) where
    // the staged tile's row groups hold whole 8 rows or 16: a target of such ones prices a class at a half alone.
    const bool halves = kernels.trellis && tile == LinearTile::GgufStaged && rows > kMaximumDecodeTileRows;
    const uint32_t tileRows = halves                            ? trellisStorageRows(rows, true)
                              : named                           ? plan.storageRows()
                              : tile == LinearTile::GgufPrefill ? (rows + kMaximumStagedRows - 1) / kMaximumStagedRows
                                                                : 0;
    const LinearWorkload rotated{{GGUF_TILE_COLUMNS, GGUF_ROTATION_BLOCK}, rows};
    const LinearConfig int8 = kernels.decodeInt8 ? selectProjection(calibration(), decodeLinear_.int8Activations(),
                                                                    StepKind::Decode, rotated, int8Unit)
                                                 : LinearConfig{};
    MoeConfig config{};
    if (moe)
      config = selectMoe(calibration(), linear_.int8Activations(), StepKind::Decode, moe->first, moe->second, rows);
    const std::tuple key{tile, tileRows,
                         int8.decodeInt8 ? Linear::plan(rotated, int8, FloatOutput::BFloat16).storageRows() : 0,
                         floatTileRows(calibration(), rows), config,
                         moe && MoE::plan(moe->first, rows, config).narrow(),
                         kernels.messageGates ? gateKernels(rows) : GateKernels{},
                         kernels.hyperNorms ? hyperNormGroupRows(rows) : 0u};
    if (first.empty() || key != last) first.push_back(rows);
    last = key;
  }
  return first;
}

std::vector<uint32_t> ExecutionPlans::betweenRowClasses(bool trellis) const {
  std::vector<uint32_t> between;
  if (!calibration().projection.fineStagedRows) return between;
  for (const auto &[first, last] : {std::pair{kMaximumRegisterRows + 1, kMostFineGroupRows},
                                    {kMostFineGroupRows + 1, trellis ? kMaximumDecodeTileRows : kMaximumFineStagedRows}})
    for (uint32_t rows = stagedTileRows(first, true) + 1; stagedTileRows(rows, true) < stagedTileRows(last, true);
         rows = stagedTileRows(rows, true) + 1)
      between.push_back(rows);
  return between;
}

AttentionPlan ExecutionPlans::attention(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                        kv::Layout layout, AttentionWorkspace capacity, StepKind step,
                                        AttentionVariant variant, bool splitFree) const {
  return PagedAttention::plan(sequences, queryHeads, layout, calibration().attention,
                              splitFree ? Int8Activations::Off : linear_.int8Activations(), capacity, step, variant,
                              splitFree);
}

// The draft's ring attention splits each (lane, KV head) four ways, 1.7.4's
// count, until the modeled attention law takes the draft's ring as one of its
// page sources (draft-attention-sweep measures the counts it weighs).
constexpr uint32_t kDraftAttentionSplits = 4;

DraftAttentionPlan ExecutionPlans::draftAttention(DraftAttentionShape shape,
                                                 uint32_t lanes) const {
  return DraftAttention::plan(shape, lanes, kDraftAttentionSplits);
}

uint32_t ExecutionPlans::draftSelectorShards(uint32_t lanes) const {
  return DraftSelector::shards(lanes, calibration().cores, calibration().draft.topThreadgroupsPerFourCores);
}

uint32_t ExecutionPlans::gdnDecodeSimdgroups(const GdnShape &shape, uint32_t lanes) const {
  return GDN::decodeSimdgroups(shape, lanes, calibration().cores, calibration().gdn.ownCoreSimdgroups);
}

GdnPrefillPlan ExecutionPlans::gdnPrefill(bool splitFree) const {
  if (splitFree) return {};
  return {std::max(2 * SPLASH_GDN_BLOCK_ROWS, calibration().gdn.prefillBlockRowsPerCore * calibration().cores),
          calibration().matmulLanes == MatmulLanes::Quads};
}

uint32_t ExecutionPlans::hyperNormGroupRows(uint32_t rows) const {
  return HyperConnection::normGroupRows(rows, calibration().cores, calibration().hyperNorm.rowThreadgroupsPerCore);
}

MessageGatePlan ExecutionPlans::messageGate(uint32_t formatId, uint32_t gates, uint32_t rows, bool splitFree) const {
  return splitFree ? MessageGatePlan{} : MessageGate::plan(calibration(), formatId, gates, rows);
}

MoePlan ExecutionPlans::moe(MoeShape shape, uint32_t routerFormat, uint32_t rows, StepKind step,
                            bool splitFree) const {
  MoeConfig config = selectMoe(calibration(), splitFree ? Int8Activations::Off : linear_.int8Activations(), step,
                               shape, routerFormat, rows);
  config.stagedTiles = splitFree;
  if (config.int8Passes) Int8PathsTaken::mark(taken_->prefillTile);
  return MoE::plan(shape, rows, config);
}

AttentionWorkspace ExecutionPlans::sequenceAttentionWorkspace(uint32_t queryHeads, kv::Layout layout) const {
  return PagedAttention::workspace(kAttentionSequenceSplits, queryHeads, layout);
}

AttentionWorkspace ExecutionPlans::stepAttentionWorkspace(uint32_t queryHeads, kv::Layout layout,
                                                          uint32_t lanes) const {
  return PagedAttention::workspace(
      PagedAttention::stepSlots(queryHeads, layout, lanes, calibration().attention), queryHeads, layout);
}

// The draft workspace is linear in the lanes at a lane's splits, which never
// grow with the lanes: one lane's is every width's share.
DraftAttentionWorkspace ExecutionPlans::draftAttentionWorkspacePerLane(
    DraftAttentionShape shape) const {
  return draftAttention(shape, 1).workspace();
}

MoeWorkspace ExecutionPlans::moeWorkspace(MoeShape shape, uint32_t routerFormat, uint32_t maximumRows,
                                          StepKind step) const {
  // Validate the bound before iterating; every row is included even if a
  // future grouped layout's largest field is not monotone in row count. A
  // score request's chunk plans split-free, without the int8 passes, whose
  // rows its staged passes gather.
  MoeWorkspace bound = moe(shape, routerFormat, maximumRows, step).workspace();
  for (uint32_t rows = 1; rows <= maximumRows; ++rows)
    for (const bool splitFree : {false, true}) {
      const MoeWorkspace required = moe(shape, routerFormat, rows, step, splitFree).workspace();
      for (const auto field : kMoeWorkspaceFields) bound.*field = std::max(bound.*field, required.*field);
    }
  return bound;
}

} // namespace splash::ops
