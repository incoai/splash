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
  // The kernels' names tell whether the target scores int8 queries at the end of its context.
  bool queries = false, weights = false;
  for (const uint32_t rows : {8U, 64U}) {
    if (contextTokens <= rows) continue;
    const uint32_t history = contextTokens - rows;
    const std::array sequence{PagedAttention::chunkParams(history, rows, kv::pagesOf(history + rows))};
    const auto q8q = [](const std::string &pipeline) { return pipeline.find("q8q") != std::string::npos; };
    for (const AttentionVariant &variant : paged) {
      const AttentionPlan plan = attention(sequence, queryHeads, layout, sequenceAttentionWorkspace(queryHeads, layout),
                                           StepKind::Prefill, variant);
      for (const AttentionPlan::Dispatch &dispatch : plan.dispatches())
        (plan.sparse ? weights : queries) |= q8q(plan.splitPipeline(dispatch));
    }
    for (const RelativeAttentionVariant &variant : relative)
      queries |= q8q(RelativeAttention::plan(sequence, layout, calibration().attention, linear_.int8Activations(),
                                             RelativeAttention::sequenceWorkspace(layout), variant)
                         .pipeline());
  }
  std::vector<std::string> paths;
  if (taken_->everyStep.load(std::memory_order_relaxed))
    paths.push_back("the projections of every step");
  else if (taken_->prefillTile.load(std::memory_order_relaxed))
    paths.push_back("prefill chunks of more than " + std::to_string(kMaximumDecodeTileRows) + " rows");
  const bool decode = taken_->decodeTiles.load(std::memory_order_relaxed),
             prefill = taken_->prefillDecodeTiles.load(std::memory_order_relaxed);
  const std::string shortChunks = "prefill chunks of up to " + std::to_string(kMaximumDecodeTileRows) + " rows";
  if (decode || prefill)
    paths.push_back("rotated PQ2_0 projections in " +
                    (decode && prefill ? "decode and " + shortChunks : decode ? std::string("decode") : shortChunks));
  if (queries) paths.push_back("attention queries over long histories");
  if (weights) paths.push_back("a prompt's attention queries and weights");
  if (paths.empty()) return "auto, bf16 throughout for this model on this GPU";
  std::string description = "auto, int8 in ";
  for (size_t index = 0; index < paths.size(); ++index)
    description += (index == 0 ? "" : index + 1 == paths.size() ? " and " : ", ") + paths[index];
  return description;
}

std::vector<uint32_t> ExecutionPlans::prefillRowClasses(std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                        bool hyperNorms) const {
  std::vector<uint32_t> first;
  // Past its decode tiles' rows a chunk runs the kernels of the chunk of the most rows.
  const uint32_t decodeRows =
      calibration().matmulLanes == MatmulLanes::Quads ? kMaximumDecodeTileRows : kMaximumStagedRows;
  uint32_t lastProjections = 0;
  std::pair<uint32_t, bool> lastNorm{};
  // What names the expert passes' pipelines; warmup also runs a chunk of the most rows.
  const auto expertPasses = [&](uint32_t rows) {
    const MoeConfig c = moe ? selectMoe(calibration(), linear_.int8Activations(), StepKind::Prefill, moe->first,
                                        moe->second, rows)
                            : MoeConfig{};
    return std::tuple{c.expertTile, c.int8Passes, c.matrixTile, c.chainedPasses, c.downColumnTiles, c.partedDown,
                      c.trellisWide};
  };
  std::set warmedPasses{expertPasses(SPLASH_PREFILL_TOKEN_BUDGET)};
  for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
    const uint32_t projections = projectionClassRows(calibration(), std::min(rows, decodeRows + 1));
    const std::pair norm{hyperNorms ? hyperNormGroupRows(rows) : 0u,
                         hyperNorms && HyperConnection::takesCodes(linear_, rows)};
    const auto passes = expertPasses(rows);
    if (projections != lastProjections || norm != lastNorm || !warmedPasses.contains(passes)) {
      first.push_back(rows);
      warmedPasses.insert(passes);
    }
    lastProjections = projections;
    lastNorm = norm;
  }
  return first;
}

std::vector<uint32_t> ExecutionPlans::decodeRowClasses(uint32_t mostRows,
                                                       std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                       DecodeRowKernels kernels) const {
  if (mostRows > SPLASH_MAXIMUM_STEP_ROWS)
    throw std::invalid_argument("a decode step holds at most SPLASH_MAXIMUM_STEP_ROWS rows");
  // For both weight formats, and for the mixer's three gates and the FFN's one.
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
  // A unit that takes the int8 decode tiles, whose storage rows give their row groups.
  const UnitFormats int8Unit{.segments = {.decodeInt8Takes = true}, .rotated = true};
  std::vector<uint32_t> first;
  std::tuple<uint32_t, uint32_t, uint32_t, MoeConfig, bool, GateKernels, uint32_t> last{};
  for (uint32_t rows = 1; rows <= mostRows; ++rows) {
    const LinearWorkload rotated{{GGUF_TILE_COLUMNS, GGUF_ROTATION_BLOCK}, rows};
    const LinearConfig int8 = kernels.decodeInt8 ? selectProjection(calibration(), decodeLinear_.int8Activations(),
                                                                    StepKind::Decode, rotated, int8Unit)
                                                 : LinearConfig{};
    MoeConfig config{};
    if (moe)
      config = selectMoe(calibration(), linear_.int8Activations(), StepKind::Decode, moe->first, moe->second, rows);
    const std::tuple key{projectionClassRows(calibration(), rows, kernels.trellis),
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
  if (calibration().matmulLanes == MatmulLanes::Quads) return between;
  for (const auto &[first, last] : {std::pair{kMaximumRegisterRows + 1, kMaximumDecodeTileRows},
                                    {kMaximumDecodeTileRows + 1, trellis ? kMaximumDecodeTileRows : kMaximumStagedRows}})
    for (uint32_t rows = stagedTileRows(first) + 1; stagedTileRows(rows) < stagedTileRows(last);
         rows = stagedTileRows(rows) + 1)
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

// For each lane and KV head. Fixed, as the attention model that picks other splits does not cover the draft's ring.
constexpr uint32_t kDraftAttentionSplits = 4;

DraftAttentionPlan ExecutionPlans::draftAttention(DraftAttentionShape shape,
                                                 uint32_t lanes) const {
  return DraftAttention::plan(shape, lanes, kDraftAttentionSplits);
}

uint32_t ExecutionPlans::draftSelectorShards(uint32_t lanes, uint32_t positions) const {
  return DraftSelector::shards(lanes, calibration().cores, kDraftTopThreadgroupsPerFourCores, positions);
}

uint32_t ExecutionPlans::gdnDecodeSimdgroups(const GdnShape &shape, uint32_t lanes) const {
  return GDN::decodeSimdgroups(shape, lanes, calibration().cores, calibration().gdn.ownCoreSimdgroups);
}

GdnPrefillPlan ExecutionPlans::gdnPrefill(const GdnShape &shape, bool splitFree) const {
  if (splitFree) return {};
  const uint32_t cores = calibration().cores;
  const bool accelerators = calibration().matmulLanes == MatmulLanes::Quads;
  // Counts products in turn: a core keeps two value heads resident at 28 products a block, or one halved at 16.
  const auto waves = [&](uint32_t headsPerCore) { return (shape.valueHeads - 1) / (headsPerCore * cores) + 1; };
  return {std::max(2 * SPLASH_GDN_BLOCK_ROWS, cores), accelerators, accelerators && waves(1) * 16 < waves(2) * 28};
}

uint32_t ExecutionPlans::hyperNormGroupRows(uint32_t rows) const {
  return HyperConnection::normGroupRows(rows, calibration().cores);
}

MessageGatePlan ExecutionPlans::messageGate(uint32_t formatId, uint32_t gates, uint32_t rows, bool splitFree) const {
  return splitFree ? MessageGatePlan{} : MessageGate::plan(calibration(), formatId, gates, rows);
}

// Coding the keys costs what it saves some 80 rows, its dispatches what it saves a million pairs.
bool ExecutionPlans::indexerCodes(uint32_t rows, uint64_t blocks) const noexcept {
  return calibration().matmulLanes == MatmulLanes::Quads && rows >= 128 && rows * blocks >= 1 << 20;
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

// The splits do not grow with the lanes, so every lane needs the same share.
DraftAttentionWorkspace ExecutionPlans::draftAttentionWorkspacePerLane(
    DraftAttentionShape shape) const {
  return draftAttention(shape, 1).workspace();
}

MoeWorkspace ExecutionPlans::moeWorkspace(MoeShape shape, uint32_t routerFormat, uint32_t maximumRows,
                                          StepKind step) const {
  // The call also validates maximumRows. Every row count is included, as a field need not grow with the rows, and a
  // score request's chunk, whose staged passes gather rows that the int8 passes read in place.
  MoeWorkspace bound = moe(shape, routerFormat, maximumRows, step).workspace();
  for (uint32_t rows = 1; rows <= maximumRows; ++rows)
    for (const bool splitFree : {false, true}) {
      const MoeWorkspace required = moe(shape, routerFormat, rows, step, splitFree).workspace();
      for (const auto field : kMoeWorkspaceFields) bound.*field = std::max(bound.*field, required.*field);
    }
  return bound;
}

} // namespace splash::ops
