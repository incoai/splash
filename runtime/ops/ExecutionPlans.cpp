#include "ops/ExecutionPlans.hpp"

#include "metal/abi/Gguf.h"
#include "ops/BlockResidualMix.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/MessageGate.hpp"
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
      draftDecodeLinear_(device, Int8Activations::Off, StepKind::Decode) {}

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
                         .splitPipeline());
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

namespace {

// The kernels the relative attention of a prompt chunk of `rows` rows after
// no history runs over `layout`'s pages, in each of `variants` (a target's
// layout's, model::QwenHybridLayout::relativeAttention): each dispatch's
// direct kernel, or its split and reduce; none without variants.
std::set<std::string> relativeKernels(const ExecutionPlans &plans, std::span<const RelativeAttentionVariant> variants,
                                      kv::Layout layout, uint32_t rows) {
  std::set<std::string> kernels;
  if (variants.empty()) return kernels;
  const uint32_t pages = (rows + kv::kPageTokens - 1) / kv::kPageTokens;
  const std::array sequence{PagedAttention::chunkParams(0, rows, pages * kv::kPageTokens, pages)};
  for (const RelativeAttentionVariant &variant : variants) {
    const RelativeAttentionPlan plan =
        RelativeAttention::plan(sequence, layout, plans.calibration().attention, plans.linear().int8Activations(),
                                RelativeAttention::sequenceWorkspace(layout), variant);
    for (const RelativeAttentionPlan::Dispatch &dispatch : plan.dispatches()) {
      if (plan.direct(dispatch)) {
        kernels.insert(plan.directPipeline());
      } else {
        kernels.insert(plan.splitPipeline());
        kernels.insert(plan.reducePipeline());
      }
    }
  }
  return kernels;
}

} // namespace

// A chunk's rows pick its projections' tile, and a tile's height names its
// kernels (gguf_decode_<format>_m<rows>_*, the register tile's _l<tiles>), so
// each tile and height a chunk takes is a class, and the prefill tile one
// more; and a MoE target's expert passes (selectMoe) where neither a class
// before nor warmup's chunk of the most rows runs their pipelines: the 8-, 32-
// or 64-row bf16 passes, staged or on the matrix tile, whose down pass compiles
// the column tiles a threadgroup runs, or the int8 passes. A relative-attention
// target's chunk picks its attention's kernels by its rows too: after no
// history a split and a reduce up to 128 rows, and from 129 the direct
// kernel, its one split reading the chunk's pages (RelativeAttention::plan),
// over INT8 queries from 225 rows (8 pages) where INT8 pages take them on
// Apple10 and Apple11. A chunk whose relative attention after no history
// runs a kernel neither a class before it nor warmup's chunk of the most
// rows runs starts a class: the direct kernel over bf16 queries, from 129
// rows, which only a chunk after a short history runs (a fresh 159-token
// prompt on the 16-core M5 Pro created relative_attention_q8_direct and its
// _w1023 while it waited, 0.4 ms each from a warm shader cache and 160 ms
// from a cold one). The chunk of the most rows runs it over INT8 queries
// and, without them, over bf16 ones, so no class starts at 225 rows (one
// there took 0.15 s of Inkling-2-Mini's start) nor, where 129 rows' direct
// kernel is the most rows', at 129. A hyper-connected target's mix norms run
// a threadgroup per stream of one row, then of two, and past 64 rows a
// threadgroup a row (HyperConnection::normGroupRows): the first rows of each
// start a class. Every other
// kernel a chunk's rows pick today changes once along them (selectFloatTile,
// a MoE router's among them, a narrow MoE step's in-place gate/up reads, to
// the device's MoeCalibration::narrowRows, the staged norm, the block
// residual mix's, a threadgroup
// a row from BLOCK_RESIDUAL_MIX_QUERY_ROWS + 1 rows (65), Inkling-2-Mini's
// message gates', message_gate_rows from MessageGate::kFusedRows + 1 (129),
// and the Neural Engine split, which takes no class's first chunk:
// AneFfn::kMinimumRows), so a chunk of one row and one of the most take both
// sides. A class no warmup ran created its kernels while its request waited:
// 19 s for the 27B's cold 17-row chunk on a 16-core Apple9 plan.
std::vector<uint32_t> ExecutionPlans::prefillRowClasses(std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                        std::span<const RelativeAttentionVariant> relativeAttention,
                                                        kv::Layout kvLayout, bool hyperNorms) const {
  std::vector<uint32_t> first;
  std::tuple<LinearTile, uint32_t, uint32_t> last{};
  // The relative attention's kernels warmup's chunks run after no history,
  // and the expert passes by what names their pipelines: the most rows' and
  // those of the classes so far.
  std::set<std::string> warmed = relativeKernels(*this, relativeAttention, kvLayout, SPLASH_PREFILL_TOKEN_BUDGET);
  const auto expertPasses = [&](uint32_t rows) {
    const MoeConfig c = moe ? selectMoe(calibration(), linear_.int8Activations(), StepKind::Prefill, moe->first,
                                        moe->second, rows)
                            : MoeConfig{};
    return std::tuple{c.expertTile, c.int8Passes, c.matrixTile, c.downColumnTiles};
  };
  std::set warmedPasses{expertPasses(SPLASH_PREFILL_TOKEN_BUDGET)};
  for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
    const LinearPlan plan = linear_.plan({{GGUF_TILE_COLUMNS, GGUF_TILE_COLUMNS}, rows});
    const LinearTile tile = plan.configuration().tile;
    // Only the staged, register and matrix tiles' kernels are named by their height.
    const bool named =
        tile == LinearTile::GgufStaged || tile == LinearTile::GgufRegister || tile == LinearTile::GgufMatrix;
    const std::tuple key{tile, named ? plan.storageRows() : 0, hyperNorms ? hyperNormGroupRows(rows) : 0u};
    const std::set<std::string> kernels = relativeKernels(*this, relativeAttention, kvLayout, rows);
    const auto passes = expertPasses(rows);
    if (first.empty() || key != last || !std::ranges::includes(warmed, kernels) || !warmedPasses.contains(passes)) {
      first.push_back(rows);
      warmed.insert(kernels.begin(), kernels.end());
      warmedPasses.insert(passes);
    }
    last = key;
  }
  return first;
}

// A step's rows pick its projections' tile and height as a chunk's do
// (prefillRowClasses), and past the decode tiles' 128 rows each tile of the
// prefill tile's GGUF_PREFILL_ROWS starts a class, which reads the weights
// once more (from 129, 257 and 385 rows), on Apple9 after the staged tile's row
// groups (stagedRowGroups: from 129, 145, 161 and 193), or where its
// projections take the int8 decode tiles each of their row groups of 32 (from
// 129, 161 and so on), which up to 128 rows start no class the staged tile's
// heights do not; a
// float projection's tile, which a step's rows move at the accelerator tile's
// fewest rows and at the 64-row tile whose grid first holds the
// accelerator's, the sooner the more columns the projection has
// (floatTileRows), so that past the decode tiles' rows each 64-row tile starts
// a class on Apple10 and Apple11 (from 129, 193, 257, 321, 385 and 449 rows);
// and a MoE target's plan (selectMoe): its expert tile (32-row tiles once its
// rows' routes outnumber its experts), its K partitions, its passes chained up
// to the decode tiles' rows and on the matrix tile past them
// (MoeConfig::matrixTile), its down threadgroups of several column tiles from
// the rows that keep the cores busy so (downColumnTiles), and its router's
// float tile, and whether the step is narrow (MoePlan::narrow). Its message
// gates' kernels compute a group of rows of the least power of two that holds
// a step's (MessageGate::groupRows), past 128 rows tiled with the prefill tile's
// first class, its block residual mixes run a threadgroup a row past 64 rows
// (BlockResidualMix::rowKernels), and its hyper-connection mix norms a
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
                                                       DecodeRowKernels kernels, uint32_t lanes) const {
  if (mostRows > SPLASH_MAXIMUM_STEP_ROWS)
    throw std::invalid_argument("a decode step holds at most SPLASH_MAXIMUM_STEP_ROWS rows");
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("a decode step takes one to the most lanes");
  // A unit of one rotation block the int8 decode tiles take, whose plan's
  // storage rows name their row groups where it runs them.
  const UnitFormats int8Unit{.registerTakes = false, .decodeInt8Takes = true};
  std::vector<uint32_t> first;
  std::tuple<LinearTile, uint32_t, uint32_t, uint32_t, MoeConfig, bool, uint32_t, bool, uint32_t, uint32_t> last{};
  for (uint32_t rows = 1; rows <= mostRows; ++rows) {
    // Past the staged tile's rows a projection of two threadgroups a core, whose tile changes wherever a narrower one's
    // does (bf16Projection).
    const uint32_t columns = rows > kMaximumStagedRows ? 2 * calibration().cores * GGUF_TILE_COLUMNS : GGUF_TILE_COLUMNS;
    const LinearPlan plan = decodeLinear_.plan({{columns, GGUF_TILE_COLUMNS}, rows});
    const LinearTile tile = plan.configuration().tile;
    const bool named = tile == LinearTile::GgufStaged || tile == LinearTile::GgufRegister ||
                       tile == LinearTile::GgufMatrix || tile == LinearTile::GgufPrefill;
    const LinearWorkload rotated{{GGUF_TILE_COLUMNS, GGUF_ROTATION_BLOCK}, rows};
    const LinearConfig int8 = kernels.decodeInt8 ? selectProjection(calibration(), decodeLinear_.int8Activations(),
                                                                    StepKind::Decode, rotated, int8Unit)
                                                 : LinearConfig{};
    MoeConfig config{};
    if (moe)
      config = selectMoe(calibration(), linear_.int8Activations(), StepKind::Decode, moe->first, moe->second, rows);
    const std::tuple key{tile, named ? plan.storageRows() : 0,
                         int8.decodeInt8 ? Linear::plan(rotated, int8, FloatOutput::BFloat16).storageRows() : 0,
                         floatTileRows(calibration().floatTile, rows), config,
                         moe && MoE::plan(moe->first, rows, config).narrow(),
                         kernels.messageGates ? MessageGate::groupRows(rows) : 0u,
                         kernels.blockResidualMixes && BlockResidualMix::rowKernels(rows),
                         kernels.relativeAttention
                             ? RelativeAttention::decodeTileRows(StepRows{lanes, rows, SPLASH_TARGET_VERIFY_ROWS})
                             : 0u,
                         kernels.hyperNorms ? hyperNormGroupRows(rows) : 0u};
    if (first.empty() || key != last) first.push_back(rows);
    last = key;
  }
  return first;
}

AttentionPlan ExecutionPlans::attention(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                        kv::Layout layout, AttentionWorkspace capacity, StepKind step,
                                        AttentionVariant variant) const {
  return PagedAttention::plan(sequences, queryHeads, layout, calibration().attention, linear_.int8Activations(),
                              capacity, step, variant);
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

uint32_t ExecutionPlans::hyperNormGroupRows(uint32_t rows) const {
  return HyperConnection::normGroupRows(rows, calibration().cores, calibration().hyperNorm.rowThreadgroupsPerCore);
}

MoePlan ExecutionPlans::moe(MoeShape shape, uint32_t routerFormat, uint32_t rows, StepKind step) const {
  const MoeConfig config = selectMoe(calibration(), linear_.int8Activations(), step, shape, routerFormat, rows);
  if (config.int8Passes) Int8PathsTaken::mark(taken_->prefillTile);
  return MoE::plan(shape, rows, config);
}

AttentionWorkspace ExecutionPlans::sequenceAttentionWorkspace(uint32_t queryHeads, kv::Layout layout) const {
  return PagedAttention::workspace(kAttentionSequenceSplits, queryHeads, layout);
}

AttentionWorkspace ExecutionPlans::stepAttentionWorkspace(uint32_t queryHeads, kv::Layout layout,
                                                          uint32_t lanes) const {
  return PagedAttention::workspace(
      PagedAttention::stepSlots(queryHeads, layout, lanes, calibration().attention.cores), queryHeads, layout);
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
  // future grouped layout's largest field is not monotone in row count.
  MoeWorkspace bound = moe(shape, routerFormat, maximumRows, step).workspace();
  for (uint32_t rows = 1; rows <= maximumRows; ++rows) {
    const MoeWorkspace required = moe(shape, routerFormat, rows, step).workspace();
    for (const auto field : kMoeWorkspaceFields) bound.*field = std::max(bound.*field, required.*field);
  }
  return bound;
}

} // namespace splash::ops
