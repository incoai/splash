#include "TestChecks.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/LaneRows.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace splash;
using namespace splash::ops;

using splash::test::checkedLanes;
using splash::test::rejects;
using splash::test::require;

struct AttentionShape final {
  uint32_t queryHeads;
  kv::Layout layout;
};
constexpr std::array attentionShapes{
    AttentionShape{24, {1, 4, 256}}, AttentionShape{16, {1, 2, 256}}};
constexpr std::array draftShapes{
    DraftAttentionShape{5120, 1280, 6144, 4096, 32, 8, 128},
    DraftAttentionShape{2048, 512, 6144, 4096, 32, 8, 128}};
constexpr MoeShape routedShape{2048, 256, 8, 512};
constexpr uint32_t kStepRows = model::ExecutionLimits::stepRows(SPLASH_MAXIMUM_BATCH_WIDTH);
constexpr uint32_t kRouterFormat = QuantizedSegment::kFloat32;
constexpr std::array moeShapes{
    routedShape, MoeShape{768, 7, 3, 256}, MoeShape{256, 1, 1, 256}};
constexpr std::array matrices{
    LinearMatrix{17408, 5120}, LinearMatrix{6144, 5120},
    LinearMatrix{6144, 2048}, LinearMatrix{512, 2048},
    LinearMatrix{768, 768}};
constexpr ProjectionShape gateUp(LinearMatrix matrix) { return {matrix.outputSize, matrix.inputSize}; }
constexpr std::array attentionFields{
    &AttentionWorkspace::partialsBytes, &AttentionWorkspace::statisticsBytes};
constexpr std::array draftFields{
    &DraftAttentionWorkspace::convolutionBytes,
    &DraftAttentionWorkspace::qkvBytes,
    &DraftAttentionWorkspace::groupedQueriesBytes,
    &DraftAttentionWorkspace::queryKeysBytes,
    &DraftAttentionWorkspace::queryValuesBytes};

kv::ChunkedPrefillParams sequenceOf(uint32_t history, uint32_t rows) {
  return PagedAttention::chunkParams(history, rows, (history + rows + 31) / 32);
}
std::vector<kv::ChunkedPrefillParams> lanesAfter(std::span<const uint32_t> histories) {
  std::vector<kv::ChunkedPrefillParams> lanes;
  for (const uint32_t history : histories) lanes.push_back(sequenceOf(history, 8));
  return lanes;
}
AttentionWorkspace workspaceOf(AttentionWorkspace stride, uint32_t lanes) {
  return {stride.partialsBytes * lanes, stride.statisticsBytes * lanes};
}

DeviceCapabilities device(uint32_t family = 10, uint32_t cores = 0) {
  DeviceCapabilities value;
  value.appleGpuFamily = family;
  value.gpuCoreCount = cores;
  return value;
}
template <typename Workspace, size_t N>
void covers(const Workspace &stride, const Workspace &needed, uint32_t lanes,
            const std::array<uint64_t Workspace::*, N> &fields) {
  for (auto field : fields)
    require((stride.*field) * lanes >= needed.*field,
            "workspace does not cover an installed plan");
}

void baselinePlans() {
  for (uint32_t family : {9U, 10U, 11U}) {
    const ExecutionPlans plans(device(family), Int8Activations::On);
    const Linear baseline(device(family), Int8Activations::On, StepKind::Prefill);
    for (auto matrix : matrices) {
      uint64_t gateBound = 0;
      for (uint32_t rows = 8; rows <= kMaximumDecodeTileRows; rows += 8) {
        for (auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual,
                              LinearEpilogue::GateUp}) {
          const LinearWorkload w{matrix, rows, epilogue};
          require(plans.linear().plan(w).configuration() ==
                      baseline.plan(w).configuration(),
                  "the plans' decode Linear departed from the device policy");
          if (epilogue == LinearEpilogue::GateUp)
            gateBound = std::max(gateBound, baseline.plan(w).gateScratchBytes());
        }
      }
      require(plans.decodeLinear().gateUpWorkspace(gateUp(matrix), kMaximumDecodeTileRows) == gateBound &&
                  gateBound == uint64_t{kMaximumDecodeTileRows} * matrix.outputSize * 2,
              "gate/up workspace disagrees with the baseline's gate pass");
      for (uint32_t rows : {1U, 17U, 2048U})
        for (auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual,
                              LinearEpilogue::UpWithGate}) {
          const LinearWorkload w{matrix, rows, epilogue};
          require(plans.linear().plan(w).configuration() ==
                      baseline.plan(w).configuration(),
                  "the plans' prefill Linear departed from the device policy");
        }
    }
    for (const auto &[queryHeads, kvLayout] : attentionShapes) {
      const auto chunk = plans.sequenceAttentionWorkspace(queryHeads, kvLayout);
      for (uint32_t rows = 1; rows <= 2048; ++rows)
        for (const uint32_t history : {0U, 32768U, 1'000'000U}) {
          const std::array sequence{sequenceOf(history, rows)};
          covers(chunk, plans.attention(sequence, queryHeads, kvLayout, chunk, StepKind::Prefill).workspace(), 1,
                 attentionFields);
        }
      for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
        const std::array<uint32_t, 4> histories{0, 31, 2048, 8192};
        const auto chunks = lanesAfter(std::span(histories).first(lanes));
        const auto arena = plans.sequenceAttentionWorkspace(queryHeads, kvLayout);
        const auto apart = plans.attention(chunks, queryHeads, kvLayout, arena, StepKind::Prefill);
        require(apart.dispatches().size() == 1, "a chunk's short sequences no longer attend in one dispatch");
        const auto workspace = plans.stepAttentionWorkspace(queryHeads, kvLayout, lanes);
        const auto step = plans.attention(chunks, queryHeads, kvLayout, workspace, StepKind::Decode);
        require(std::ranges::all_of(step.sequences(),
                                    [](const auto &lane) {
                                      return lane.splits == std::min((lane.historyTokens + lane.rows + 31) / 32,
                                                                     kv::kAttentionMaximumSplits);
                                    }) &&
                    step.stepSplits() && step.dispatches().size() == 1,
                "a decode step's lanes do not share the device in one dispatch");
        covers(arena, apart.workspace(), 1, attentionFields);
        covers(workspace, step.workspace(), 1, attentionFields);
      }
    }
    for (auto shape : draftShapes) {
      const auto stride = plans.draftAttentionWorkspacePerLane(shape);
      for (uint32_t lanes = 1; lanes <= 4; ++lanes)
        covers(stride, plans.draftAttention(shape, lanes).workspace(), lanes, draftFields);
    }
    for (auto shape : moeShapes) {
      // A bound holds the plan of every step up to its rows.
      for (const uint32_t most : {kStepRows, 2048U}) {
        const auto bound = plans.moeWorkspace(shape, kRouterFormat, most, StepKind::Prefill);
        for (uint32_t rows = 1; rows <= most; ++rows)
          covers(bound, plans.moe(shape, kRouterFormat, rows, StepKind::Prefill).workspace(), 1, kMoeWorkspaceFields);
      }
      // A step's experts run in place on the matrix tile on Apple10 and Apple11; on Apple9 in place to 8 rows and on
      // 8-row tiles while they route at most once an expert.
      for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
        const uint32_t rows = lanes * 8;
        const auto selected = plans.moe(shape, kRouterFormat, rows, StepKind::Decode);
        const bool matrix = family != 9;
        require(selected.configuration().matrixTile == matrix &&
                    selected.tileRows() == (matrix || rows * shape.expertsPerToken > shape.experts ? 32U : 8U) &&
                    selected.readsInPlace() == (matrix || rows == 8),
                "MoE decode baseline changed");
      }
    }
  }
}

// The setting reaches every selection that reads it and leaves the device's row as measured; Apple9 takes no int8 path.
void int8ActivationsSetting() {
  const Projection af4(5120, 17408,
                       BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 17408, {}, {}, {})}});
  const kv::Layout layout{1, 2, 256};
  const std::array<uint32_t, 1> history{131072};
  const auto int8Queries = [](const std::string &pipeline) { return pipeline.find("q8q") != std::string::npos; };
  for (uint32_t family : {9U, 10U, 11U}) {
    const ExecutionPlans on(device(family), Int8Activations::On), off(device(family), Int8Activations::Off);
    const ProjectionCalibration &row = on.calibration().projection, &offRow = off.calibration().projection;
    require(on.linear().int8Activations() == Int8Activations::On &&
                off.linear().int8Activations() == Int8Activations::Off &&
                (row.prefillInt8Inputs != kNever) == (family >= 10) &&
                offRow.prefillInt8Inputs == row.prefillInt8Inputs &&
                off.calibration().attention.int8QueriesFromPages == on.calibration().attention.int8QueriesFromPages,
            "the int8-activation setting did not reach the plans' Linear, or moved the device's row");
    const bool int8 = family >= 10;
    const auto tile = [&](const ExecutionPlans &plans) {
      return plans.linear().plan(af4, 2048, LinearEpilogue::Residual).configuration().tile;
    };
    require(tile(on) == (int8 ? LinearTile::GgufPrefillInt8 : LinearTile::GgufPrefill) &&
                tile(off) == LinearTile::GgufPrefill,
            "the int8 prefill tile does not follow the int8-activation setting");
    const auto queries = [&](const ExecutionPlans &plans, kv::ChunkedPrefillParams sequence) {
      const std::array sequences{sequence};
      const auto plan = plans.attention(sequences, 16, layout,
                                        plans.sequenceAttentionWorkspace(16, layout), StepKind::Prefill);
      return int8Queries(plan.splitPipeline());
    };
    require(queries(on, sequenceOf(32768, 64)) == int8 && !queries(off, sequenceOf(32768, 64)) &&
                queries(on, sequenceOf(history[0], 8)) == int8 && !queries(off, sequenceOf(history[0], 8)),
            "INT8 attention queries do not follow the int8-activation setting");
  }
}

// In bf16 activations whatever the setting.
void draftPlans() {
  const Projection context(5120, 25600,
                           BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 25600, {}, {}, {})}});
  for (uint32_t family : {9U, 10U, 11U})
    for (const Int8Activations setting : {Int8Activations::On, Int8Activations::Off}) {
      const ExecutionPlans plans(device(family), setting);
      const Linear &draft = plans.draftLinear(), &target = plans.linear();
      require(draft.int8Activations() == Int8Activations::Off, "a draft's plans took int8 activations");
      require(plans.draftBlockRows(16, 1) == (family >= 10 ? 16 : 8) && plans.draftBlockRows(16, 2) == 8,
              "a draft's block is not its longest for a lane alone on neural accelerators and eight rows elsewhere");
      for (uint32_t rows : {1U, 64U, 2048U}) {
        const LinearConfig own = draft.plan(context, rows, LinearEpilogue::None).configuration(),
                           targets = target.plan(context, rows, LinearEpilogue::None).configuration();
        const bool int8 = family >= 10 && setting == Int8Activations::On && rows == 2048;
        require((targets.tile == LinearTile::GgufPrefillInt8) == int8 &&
                    own == (int8 ? LinearConfig{.tile = LinearTile::GgufPrefill} : targets),
                "a draft's prefill chunk took the int8 prefill tile or left the target's bf16 plan");
      }
      for (uint32_t lanes = 1; lanes <= 4; ++lanes)
        require(draft.plan(context, lanes * SPLASH_DRAFT_QUERY_ROWS).configuration() == target.plan(context, lanes * SPLASH_DRAFT_QUERY_ROWS).configuration(),
                "a draft's decode plan departed from the target's");
    }
}

// Whatever its rows, dense or MoE, but for a rotated PQ2_0 unit on Apple10's int8 decode tiles.
void decodeStepsRoundNoActivations() {
  const Projection af4(5120, 17408,
                       BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 17408, {}, {}, {})}});
  MoeShape shape{2048, 128, 8, 768};
  shape.int8Routes = kInt8PassRoutesPerExpert;
  const MoeShape ungated{.hiddenSize = 768, .experts = 512, .expertsPerToken = 10, .expertIntermediateSize = 4096,
                         .router = MoeRouter::SigmoidNormalized, .sharedSlices = 0, .sharedGate = false,
                         .int8Routes = kInt8UngatedRoutesPerExpert, .codedIntermediate = true, .selectionBias = true,
                         .activation = ExpertActivation::ClampedSquare};
  const UnitFormats rotated{.segments = {.decodeInt8Takes = true, .weightBits16 = 34}, .rotated = true};
  for (uint32_t family : {10U, 11U}) {
    const ExecutionPlans plans(device(family), Int8Activations::On), bf16(device(family), Int8Activations::Off);
    for (const uint32_t rows : {65U, 96U, 128U, 192U}) {
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
        require(plans.linear().plan(af4, rows, epilogue).configuration().tile == LinearTile::GgufPrefillInt8 &&
                    plans.decodeLinear().plan(af4, rows, epilogue).configuration() ==
                        bf16.linear().plan(af4, rows, epilogue).configuration(),
                "a decode step's projection took the int8 prefill tile, or a chunk's did not");
      for (const auto &[experts, from] : {std::pair{shape, 96u}, std::pair{ungated, 128u}}) {
        const auto int8 = [&](StepKind step) {
          return plans.moe(experts, kRouterFormat, rows, step).configuration().int8Passes;
        };
        require(int8(StepKind::Prefill) == (rows >= from) && !int8(StepKind::Decode),
                "a decode step's MoE plan took the int8 passes, or a chunk's did not");
      }
      // Codes and a fp32 scale for each 256 of them, not bf16 values.
      const MoePlan coded = plans.moe(ungated, kRouterFormat, rows, StepKind::Prefill);
      const uint64_t values = uint64_t{rows} * 10 * 4096, codes = values + values / MOE_INT8_BLOCK * sizeof(MoeInt8Block);
      require(rows < 128 || coded.workspace().expertIntermediateBytes == codes,
              "a chunk whose experts all take int8 rows holds more than their intermediate's codes");
    }
    MoeShape narrow = ungated;
    narrow.expertIntermediateSize = 1024;
    const MoeConfig busy = plans.moe(narrow, kRouterFormat, 4096, StepKind::Prefill).configuration();
    require(busy.int8Passes && busy.downColumnTiles == 1,
            "the int8 down pass without a gate runs several column tiles in a threadgroup");
    MoeShape wide = narrow;
    wide.hiddenSize = 8192;
    wide.expertsPerToken = 256;
    const MoeConfig parted = plans.moe(wide, kRouterFormat, MOE_PARTED_DOWN_ROWS, StepKind::Decode).configuration();
    require(parted.partedDown && parted.downColumnTiles == 1,
            "a parted down pass runs several column tiles in a threadgroup");
    narrow.expertIntermediateSize = 1024 + 128;
    require(!plans.moe(narrow, kRouterFormat, 4096, StepKind::Prefill).configuration().int8Passes,
            "ungated experts of other than whole int8 blocks took int8 rows");
    bool decodeInt8 = false;
    for (const uint32_t rows : {16U, 32U, 64U}) {
      const LinearWorkload w{{6144, 5120}, rows};
      const LinearConfig step =
          selectProjection(plans.calibration(), Int8Activations::On, StepKind::Decode, w, rotated);
      require(step == selectProjection(plans.calibration(), Int8Activations::On, StepKind::Prefill, w, rotated),
              "a rotated PQ2_0 unit's decode plan departed from a chunk's of its rows");
      decodeInt8 |= step.decodeInt8;
    }
    require(decodeInt8 == (family == 10),
            "a rotated PQ2_0 unit's decode plans took the int8 decode tiles on Apple11, or none on Apple10");
  }
}

// 32 rows on Apple10 and Apple11; on Apple9 8 while a step's routes average at most one an expert, then 32.
void ggufMoePlans() {
  const MoeShape shape = routedShape;
  // A GPU family and the cores its device reports (none: kAssumedGpuCores).
  for (const auto [family, reportedCores] :
       {std::pair{9U, 0U}, {9U, 11U}, {9U, 10U}, {9U, 60U}, {9U, 80U}, {10U, 0U}, {11U, 0U}}) {
    DeviceCapabilities capabilities = device(family);
    capabilities.gpuCoreCount = reportedCores;
    ExecutionPlans plans(capabilities, Int8Activations::On);
    const auto tile = [&](uint32_t rows) { return family == 9 && rows <= 32 ? 8U : 32U; };
    for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
      const MoePlan plan = plans.moe(shape, kRouterFormat, lanes * 8, StepKind::Decode);
      require(plan.tileRows() == tile(lanes * 8) && plan.readsInPlace() == (family != 9 || lanes == 1) &&
                  plan.configuration().router.tile == FloatTile::Simdgroup,
              "GGUF MoE decode plan left its tiles");
      covers(plans.moeWorkspace(shape, kRouterFormat, kStepRows, StepKind::Decode), plan.workspace(), 1, kMoeWorkspaceFields);
    }
    // Prefill chunks take the same tiles; the router's float tile follows its format and the chunk's rows.
    for (const auto [routerFormat, first] :
         {std::pair{uint32_t{GGUF_FMT_BF16}, 321U}, std::pair{QuantizedSegment::kFloat32, 449U},
          std::pair{uint32_t{GGUF_FMT_AF8G64}, 705U}}) {
      const MoeWorkspace bound = plans.moeWorkspace(shape, routerFormat, 2048, StepKind::Prefill);
      for (uint32_t rows : {1U, 8U, 17U, 32U, 33U, 100U, 256U, 257U, 320U, 321U, 448U, 449U, 704U, 705U, 2048U}) {
        const MoePlan plan = plans.moe(shape, routerFormat, rows, StepKind::Prefill);
        const FloatTile router = family != 9 && rows >= first ? FloatTile::NeuralAccelerator : FloatTile::Simdgroup;
        require(plan.tileRows() == tile(rows) && plan.configuration().router.tile == router,
                "GGUF MoE prefill plan left its tiles");
        covers(bound, plan.workspace(), 1, kMoeWorkspaceFields);
      }
    }
    // The prefill bound is the bound of the device's plans.
    MoeWorkspace devicePlans;
    for (uint32_t rows = 1; rows <= 2048; ++rows) {
      const MoeWorkspace workspace = plans.moe(shape, kRouterFormat, rows, StepKind::Prefill).workspace();
      for (const auto field : kMoeWorkspaceFields) devicePlans.*field = std::max(devicePlans.*field, workspace.*field);
    }
    require(plans.moeWorkspace(shape, kRouterFormat, 2048, StepKind::Prefill) == devicePlans,
            "GGUF MoE prefill bound is not the bound of the device's plans");
  }
  // A target of oQh experts keeps the staged passes on 32-row tiles, and the prefill bound holds the plans of each.
  MoeShape oqh = shape, codes = shape;
  oqh.trellisExperts = true;
  codes.experts = 128;
  for (const auto [family, cores] : {std::pair{10U, 16U}, {10U, 19U}, {10U, 20U}, {10U, 31U}, {10U, 10U}, {10U, 32U},
                                     {10U, 40U}, {10U, 64U}, {10U, 80U}, {11U, 20U}, {9U, 20U}, {9U, 80U}}) {
    DeviceCapabilities capabilities = device(family);
    capabilities.gpuCoreCount = cores;
    const ExecutionPlans plans(capabilities, Int8Activations::On);
    for (const MoeShape &block : {oqh, codes}) {
      for (const uint32_t rows : {33U, 1024U, 2047U, 2048U})
        require(plans.moe(block, kRouterFormat, rows, StepKind::Prefill).tileRows() == 32U,
                "GGUF MoE prefill plan of " + std::to_string(block.experts) + " experts on Apple" +
                    std::to_string(family) + ", " + std::to_string(cores) + " cores, at " + std::to_string(rows) +
                    " rows left its tiles");
      const MoePlan widest = plans.moe(block, kRouterFormat, 2048, StepKind::Prefill);
      covers(plans.moeWorkspace(block, kRouterFormat, 2048, StepKind::Prefill), widest.workspace(), 1,
             kMoeWorkspaceFields);
    }
  }
  // Flint's routing has no 16-row passes: a plan of it on them throws.
  MoeShape flint = shape;
  flint.expertsPerToken = 6;
  flint.router = MoeRouter::SigmoidNormalized;
  flint.sharedSlices = 2;
  flint.sharedGate = false;
  MoeShape unshared = flint;
  unshared.sharedSlices = 0;
  for (const MoeShape &block : {flint, unshared})
    rejects([&] { (void)MoE::plan(block, 16, MoeConfig{MoeExpertTile::M16}); },
            "16-row passes run one shared slice alone",
            "a MoE plan of " + std::to_string(block.sharedSlices) + " shared slices on 16-row tiles was accepted");
}

// A device that reports no core count gets the plans of kAssumedGpuCores cores.
void unknownCoreCount() {
  for (uint32_t family : {9U, 10U}) {
    DeviceCapabilities assumed = device(family);
    assumed.gpuCoreCount = DeviceCapabilities::kAssumedGpuCores;
    const ExecutionPlans unknown(device(family), Int8Activations::On), planned(assumed, Int8Activations::On);
    for (auto matrix : matrices)
      for (uint32_t lanes = 1; lanes <= 4; ++lanes)
        for (auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp}) {
          const LinearWorkload w{matrix, lanes * 8, epilogue};
          require(unknown.linear().plan(w).configuration() == planned.linear().plan(w).configuration(),
                  "an unknown core count planned a decode projection for other than the assumed cores");
        }
    for (uint32_t lanes = 1; lanes <= 4; ++lanes)
      require(unknown.moe(routedShape, kRouterFormat, lanes * 8, StepKind::Decode).configuration() ==
                  planned.moe(routedShape, kRouterFormat, lanes * 8, StepKind::Decode).configuration(),
              "an unknown core count planned a MoE decode step for other than the assumed cores");
  }
}

// A core count that its family does not list reads at the rate a core of the nearest listed count below, and no faster
// than the nearest above.
void memoryRates() {
  constexpr uint64_t m4 = 109'553'136'383, m6 = 161'859'877'733, pro = 290'677'085'356, m5Max = 450'935'564'252;
  for (const auto &[gpu, cores, rate] : {std::tuple{GpuClass::Apple9, 10U, m4}, {GpuClass::Apple10, 16U, pro},
                                        {GpuClass::Apple10, 20U, pro}, {GpuClass::Apple10, 32U, m5Max},
                                        {GpuClass::Apple11, 12U, m6}})
    require(DeviceCapabilities::classMemoryBytesPerSecond(gpu, cores) == rate, "a listed GPU's memory rate moved");
  for (const GpuClass gpu : {GpuClass::Apple9, GpuClass::Apple10, GpuClass::Apple11}) {
    require(DeviceCapabilities::classMemoryBytesPerSecond(gpu, 0) == 0, "a device of no core count has a rate");
    uint64_t previous = 0;
    for (uint32_t cores = 1; cores <= 256; ++cores) {
      const uint64_t rate = DeviceCapabilities::classMemoryBytesPerSecond(gpu, cores);
      require(rate && rate >= previous, "a GPU of " + std::to_string(cores) + " cores reads no faster than one of " +
                                            std::to_string(cores - 1) + " or at no rate");
      previous = rate;
    }
  }
  require(DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 64) == 2 * m5Max &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 80) == m5Max * 80 / 32 &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 40) == m5Max * 40 / 32 &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 24) == pro * 24 / 20 &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 18) == pro &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 10) == pro * 10 / 16 &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple9, 80) == m4 * 8 &&
              DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple11, 24) == m6 * 2,
          "an unlisted GPU's memory rate is not its family's scaled per core");
  const auto split = [](uint64_t bytesPerSecond) {
    DeviceCapabilities capabilities = device(10);
    capabilities.gpuCoreCount = 64;
    capabilities.memoryBytesPerSecond = bytesPerSecond;
    return selectProjection(KernelCalibration::of(capabilities), Int8Activations::On, StepKind::Decode,
                            {{2048, 2048}, 8}, {.segments = {.weightBits16 = 72}});
  };
  const LinearConfig unrated = split(0), rated = split(DeviceCapabilities::classMemoryBytesPerSecond(GpuClass::Apple10, 64));
  require(unrated.tile == LinearTile::GgufMatrix && rated.tile == LinearTile::GgufMatrix && unrated.splits == 1 &&
              rated.splits == 2,
          "a 64-core Apple10 GPU's matrix tile does not split by its rate");
}

void workspaceBounds() {
  const ExecutionPlans plans(device(), Int8Activations::On);
  const std::array<uint32_t, 3> histories{31, 32, 32769};
  const auto verify = plans.stepAttentionWorkspace(24, attentionShapes[0].layout, 1);
  // Lanes after 31, 32 and 32,769 tokens read 2, 2 and 1,025 pages.
  const auto exact = plans.attention(lanesAfter(histories), 24, attentionShapes[0].layout,
                                     plans.stepAttentionWorkspace(24, attentionShapes[0].layout, 3), StepKind::Decode);
  require(exact.sequences().size() == 3 && exact.stepSplits() && exact.stepSplits()->pages[0] == 2 &&
              exact.stepSplits()->pages[1] == 2 && exact.stepSplits()->pages[2] == 1025 &&
              exact.sequences()[0].splits == 2 && exact.sequences()[2].splits == kv::kAttentionMaximumSplits,
          "a decode step's plan did not resolve one history per lane");
  require(verify.partialsBytes ==
                  uint64_t{8} * kv::kAttentionMaximumSplits * 24 * 256 * 4 &&
              verify.statisticsBytes ==
                  uint64_t{8} * kv::kAttentionMaximumSplits * 24 * 2 * 4,
          "a decode lane's workspace does not cover the maximum split count");
  // On the matrix tile the step's rows are read in place: the grouped input holds the router's scores alone.
  const auto moe = plans.moeWorkspace(routedShape, kRouterFormat, 4 * SPLASH_TARGET_VERIFY_ROWS, StepKind::Decode);
  require(moe.groupedInputBytes == 64 * 256 * 4 && moe.expertOutputBytes == 576 * 2048 * 2 &&
              moe.expertIntermediateBytes == 607 * 512 * 2 && moe.groupedRoutesBytes == 576 * 4 &&
              moe.tileDescriptorsBytes == 274 * 12 && moe.tileCountBytes == 92 + 274 * 33 * 4 &&
              moe.expertSlotsBytes == 1024,
          "MoE decode workspace changed");
  // The gate pass of the decode tiles' most rows, 64 a gate/up pair runs in two passes.
  require(plans.decodeLinear().gateUpWorkspace(gateUp(matrices[0]), kMaximumDecodeTileRows) == 2228224 &&
              plans.decodeLinear().gateUpWorkspace(gateUp(matrices[1]), kMaximumDecodeTileRows) == 786432,
          "gate/up workspace omitted the gate pass of the decode tiles' 64 rows");
  const auto draft = plans.draftAttentionWorkspacePerLane(draftShapes[0]);
  // Grouped queries per lane plus eight heads x four splits of 32 x 130 fp32 partials behind them.
  require(draft.convolutionBytes == 81920 && draft.qkvBytes == 98304 &&
              draft.groupedQueriesBytes == 65536 + 8 * 4 * 16640 &&
              draft.queryKeysBytes == 16384 && draft.queryValuesBytes == 16384,
          "draft workspace ABI changed");
}

void invalidLookupsAndContextEdges() {
  const ExecutionPlans plans(device(), Int8Activations::On);
  const auto kvLayout = attentionShapes[0].layout;
  const auto workspace = workspaceOf(plans.stepAttentionWorkspace(24, kvLayout, 1), SPLASH_MAXIMUM_BATCH_WIDTH);
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH + 1> histories{};
  for (uint32_t lane = 0; lane < histories.size(); ++lane) histories[lane] = lane;
  for (const StepKind step : {StepKind::Prefill, StepKind::Decode}) {
    for (const size_t lanes : {size_t{0}, histories.size()})
      rejects([&] { (void)plans.attention(lanesAfter(std::span(histories).first(lanes)), 24, kvLayout, workspace, step); },
              "invalid attention sequences", "an attention of no sequences or past a batch was accepted");
    rejects([&] { (void)plans.attention(lanesAfter(std::span(histories).first(1)), 24, {}, workspace, step); },
            "no KV store kernel for layout", "an attention plan of an empty KV layout was accepted");
    rejects([&] { (void)plans.attention(lanesAfter(std::span(histories).first(1)), 24, kvLayout, {}, step); },
            step == StepKind::Decode ? "the attention workspace holds no split of every lane's tiles"
                                     : "the attention workspace holds no sequence's splits",
            "an attention plan without a workspace was accepted");
  }
  rejects([&] { (void)PagedAttention::workspace(0, 24, kvLayout); }, "invalid attention workspace slots",
          "a workspace of no tile splits was accepted");
  for (const uint32_t rows : {UINT32_MAX, 0U})
    rejects([&] { (void)plans.moe(routedShape, kRouterFormat, rows, StepKind::Prefill); }, "invalid MoE rows",
            "a MoE step of no rows or past the budget was accepted");
  rejects([&] { (void)plans.moeWorkspace(routedShape, kRouterFormat, 0, StepKind::Prefill); }, "invalid MoE rows",
          "a MoE workspace of no rows was accepted");
  rejects([&] { (void)plans.decodeLinear().gateUpWorkspace({256, 32}, kMaximumDecodeTileRows); },
          "invalid linear matrix",
          "a gate/up workspace of a partial 64-input span was accepted");
  rejects([&] { (void)plans.draftAttentionWorkspacePerLane({}); },
          "unsupported compiled draft attention shape", "a draft workspace of an empty shape was accepted");
  std::array<uint32_t, 1> edge{kv::kMaximumPhysicalTokens - 8};
  const auto finalVerify = plans.attention(lanesAfter(edge), 24, kvLayout, workspace, StepKind::Decode);
  require(finalVerify.sequences()[0].splits == kv::kAttentionMaximumSplits,
          "valid final physical decode rows were rejected");
  ++edge[0];
  rejects([&] { (void)lanesAfter(edge); }, "context_out_of_range",
          "decode rows past the physical context were accepted");
}

// The gate pass writes the rows its tile stores, 16 at one lane's 8, which the workspace must hold.
void draftGateUpScratch() {
  constexpr std::array pairs{LinearMatrix{6912, 2304}, LinearMatrix{6144, 2048}, LinearMatrix{17408, 5120},
                             LinearMatrix{7680, 2560}, LinearMatrix{9216, 3072}};
  const auto planes = [](LinearMatrix matrix) {
    return Projection(matrix.outputSize, matrix.inputSize,
                      BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, matrix.outputSize, matrix.inputSize, {},
                                                             {}, {})}});
  };
  bool tallerTile = false;
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {8U, 10U, 12U, 14U, 16U, 18U, 20U, 30U, 32U, 40U, 60U, 64U, 80U}) {
      DeviceCapabilities value = device(family);
      value.gpuCoreCount = cores;
      const ExecutionPlans plans(value, Int8Activations::On);
      for (const auto matrix : pairs) {
        const Projection up = planes(matrix);
        for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH)) {
          const uint64_t bound =
              plans.draftLinear().gateUpWorkspace(gateUp(matrix), lanes * SPLASH_DRAFT_QUERY_ROWS);
          // No more than the staged tile of the lanes' rows, or past the matrix tile's row group the prefill tile's.
          const uint32_t most = lanes * SPLASH_DRAFT_QUERY_ROWS;
          require(most > kMaximumDecodeTileRows ||
                      bound == uint64_t{family != 9 && most > kMatrixGroupRows ? prefillStorageRows(most)
                                                                               : int8StorageRows(most)} *
                                   matrix.outputSize * 2,
                  "the gate/up workspace is not its tile's rows of a draft's lanes");
          for (const uint32_t step : checkedLanes(lanes)) {
            const uint32_t rows = step * SPLASH_DRAFT_QUERY_ROWS;
            const bool pairs = rows <= kMaximumDecodeTileRows;
            const LinearPlan pair = plans.draftLinear().plan(
                up, rows, pairs ? LinearEpilogue::GateUp : LinearEpilogue::UpWithGate, pairs ? &up : nullptr);
            require(bound >= pair.gateScratchBytes() &&
                        (pairs || bound >= uint64_t{plans.draftLinear().plan(up, rows).storageRows()} *
                                               matrix.outputSize * 2),
                    "the gate/up workspace is below a draft's pair on its formats' tile");
            tallerTile |= pair.gateScratchBytes() && pair.storageRows() > rows;
          }
        }
      }
    }
  require(tallerTile, "no device ran a draft's two-pass pair on a tile of more rows than its own");
  DeviceCapabilities m5 = device(10);
  m5.gpuCoreCount = 10;
  const ExecutionPlans plans(m5, Int8Activations::On);
  const Projection up = planes(pairs[0]);
  const LinearPlan pair = plans.draftLinear().plan(up, SPLASH_DRAFT_QUERY_ROWS, LinearEpilogue::GateUp, &up);
  require(pair.configuration().tile == LinearTile::GgufMatrix && pair.storageRows() == 16 &&
              !pair.configuration().oneGateUpPass && pair.gateScratchBytes() == 221184 &&
              plans.draftLinear().gateUpWorkspace(gateUp(pairs[0]), SPLASH_DRAFT_QUERY_ROWS) == 221184,
          "Inkling-2-Mini's draft at one lane on an M5 of 10 cores left its gate scratch's 16 rows");
}

// The precision line names, for every family and GPU, only the int8 paths its plans took, and INT8 queries only where
// its own attention scores them.
void precisionLineNamesWhatThePlansSelect() {
  constexpr uint32_t context = 131072;
  const auto names = [](const std::string &line, const char *clause) {
    return line.find(clause) != std::string::npos;
  };
  for (const auto &[family, cores] : std::array<std::pair<uint32_t, uint32_t>, 9>{
           {{9, 40}, {9, 80}, {10, 10}, {10, 16}, {10, 32}, {10, 80}, {11, 12}, {11, 20}, {10, 20}}}) {
    DeviceCapabilities gpu = device(family);
    gpu.gpuCoreCount = cores;
    model::forEachFamily([&](const auto &model) {
      const std::string where = std::string(model.family) + " on " + std::to_string(family) + "," +
                                std::to_string(cores) + ": ";
      const auto variants = model.relativeAttention();
      const std::vector<RelativeAttentionVariant> relative(variants.begin(), variants.end());
      std::vector<AttentionVariant> paged;
      for (uint32_t a = 0; test::attendsPages(model) && a < model.kvLayout().attentionLayers; ++a) {
        const AttentionVariant v{.rotated = a >= 64 || !(model.unrotatedLayers >> a & 1),
                                 .windowTokens = model.kvLayout().windowed(a) ? model.kvLayout().windowTokens : 0,
                                 .selectedBlocks = model.indexerTopBlocks};
        if (std::find(paged.begin(), paged.end(), v) == paged.end()) paged.push_back(v);
      }
      for (const kv::FormatFacts &facts : kv::kFormatFacts) {
        if (!(model.kvFormats & kv::formatBit(facts.format))) continue;
        const kv::Format format = facts.format;
        kv::Layout layout = model.kvLayout();
        layout.format = format;
        const ExecutionPlans plans(gpu, model.int8EveryStep ? Int8Activations::EveryStep : Int8Activations::On),
            off(gpu, Int8Activations::Off);
        // At the context's end; a layout no kernel attends over in this format is no target's.
        bool queries = false;
        try {
        for (const uint32_t rows : {8U, 64U}) {
          const std::array sequence{sequenceOf(context - rows, rows)};
          for (const AttentionVariant &variant : paged)
            queries |= plans.attention(sequence, model.attentionQueryHeads, layout,
                                       plans.sequenceAttentionWorkspace(model.attentionQueryHeads, layout),
                                       StepKind::Prefill, variant)
                           .splitPipeline()
                           .find("q8q") != std::string::npos;
          for (const RelativeAttentionVariant &variant : relative)
            queries |= RelativeAttention::plan(sequence, layout, plans.calibration().attention,
                                               Int8Activations::On, RelativeAttention::sequenceWorkspace(layout),
                                               variant)
                           .pipeline()
                           .find("q8q") != std::string::npos;
        }
        } catch (const std::exception &error) {
          std::cerr << where << facts.name << " pages: " << error.what() << '\n';
          continue;
        }
        require(!queries || (family >= 10 && format == kv::Format::Int8 && model.kvLayout().reads != kv::Reads::SelectedBlocks),
                where + "a plan scored INT8 queries where none may");
        const bool pairs = family >= 10 && format == kv::Format::Int8 && where.starts_with("Qwen4-35B-A3B");
        const std::string before = plans.activationsDescription(layout, model.attentionQueryHeads, context, paged, relative);
        require(!names(before, "prefill chunks") && !names(before, "PQ2_0") &&
                    names(before, "attention queries over long histories") == queries &&
                    names(before, "a prompt's attention queries and weights") == pairs &&
                    (queries || pairs || before == "auto, bf16 throughout for this model on this GPU") &&
                    off.activationsDescription(layout, model.attentionQueryHeads, context, paged, relative) == "bf16",
                where + "the precision line named what no plan selected: " + before);
        const Projection af4(model.packedFullWidth, model.hiddenSize,
                             BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, model.packedFullWidth,
                                                                    model.hiddenSize, {}, {}, {})}});
        const bool tile =
            plans.linear().plan(af4, 2048, LinearEpilogue::None).configuration().tile == LinearTile::GgufPrefillInt8;
        static_cast<void>(off.linear().plan(af4, 2048, LinearEpilogue::None));
        const std::string after = plans.activationsDescription(layout, model.attentionQueryHeads, context, paged, relative);
        require(tile == (family >= 10) && names(after, "prefill chunks of more than 64 rows") == tile &&
                    !names(after, "PQ2_0") && off.activationsDescription(layout, model.attentionQueryHeads, context, paged, relative) == "bf16",
                where + "the precision line's prefill clause is not the 2048-row plan's tile: " + after);
      }
    });
  }
}

// A step whose lanes are one part a KV head stores its K/V in the attention's dispatch, so no threadgroup may read a
// page that another writes: only a GPU of two dies would show it.
void relativeStepsStoreOnPagesOfTheirOwn() {
  std::mt19937 rng(7);
  const auto pick = [&](uint32_t count) { return uint32_t(rng() % count); };
  const kv::Layout layout{.attentionLayers = 1, .kvHeads = RelativeAttention::kKvHeads,
                          .headDimension = RelativeAttention::kHeadDimension, .format = kv::Format::Int8};
  uint32_t apart = 0;
  for (const uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores = 1; cores <= 80; ++cores) {
      DeviceCapabilities capabilities = device(family);
      capabilities.gpuCoreCount = cores;
      const AttentionCalibration calibration = KernelCalibration::of(capabilities).attention;
      for (uint32_t forced = 0; forced <= SPLASH_RELATIVE_ATTENTION_SPLITS; ++forced) {
        const uint32_t lanes = 1 + pick(4), bound = 1 + pick(kNarrowLaneRows);
        const uint32_t window = pick(2) ? RelativeAttention::kWindowTokens : 0;
        std::vector<uint32_t> rows;
        std::vector<kv::ChunkedPrefillParams> sequences;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          rows.push_back(1 + pick(bound));
          sequences.push_back(sequenceOf(pick(pick(2) ? 1200 : 40'000), bound));
        }
        const RelativeAttentionPlan plan = RelativeAttention::plan(
            sequences, layout, calibration, Int8Activations::On, RelativeAttention::stepWorkspace(layout, lanes),
            {.windowTokens = window}, StepKind::Decode,
            forced ? std::optional(forced) : std::nullopt);
        require(!plan.storesApart(), "a decode step of one part a KV head stores its K/V in a dispatch of its own");
        const std::string end = std::string(family == 9 ? "_pairs" : "") + "_lanes" + (window ? "_w1023" : "");
        require(std::set{plan.pipeline(), plan.alternate()} ==
                    std::set{"relative_attention_q8" + end, family == 9 ? "" : "relative_attention_q8q" + end},
                "a decode step picks a kernel that a start after another history does not create");
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          const RelativeAttentionPlan::Sequence &sequence = plan.sequences()[lane];
          const uint32_t history = sequence.historyTokens, pages = (history + rows[lane] + 31) / 32;
          const uint32_t first = (window && history > window ? history - window : 0) / 32;
          // By KV head and page who stores rows there and who reads it, and by KV head and row the times it is stored.
          std::map<std::pair<uint32_t, uint32_t>, std::set<uint32_t>> writers, readers;
          std::map<std::pair<uint32_t, uint32_t>, uint32_t> stored;
          for (uint32_t group = 0; group < plan.threadgroups(sequence); ++group) {
            const auto place = splash_relative_attention_place(group, plan.parts(sequence), sequence.splits);
            const auto run = splash_relative_attention_run(first, pages, sequence.splits, place.split, 0, 0, 1);
            for (uint32_t page = std::max(run.begin, history / 32); page < run.end; ++page)
              readers[{place.kv_head, page}].insert(group);
            for (uint32_t row = 0; row < rows[lane]; ++row)
              if (const uint32_t page = (history + row) / 32; splash_relative_attention_stores(run, page)) {
                writers[{place.kv_head, page}].insert(group);
                ++stored[{place.kv_head, row}];
              }
          }
          require(stored.size() == size_t{layout.kvHeads} * rows[lane] &&
                      std::ranges::all_of(stored, [](const auto &row) { return row.second == 1; }),
                  "a decode step's row is stored other than once");
          for (const auto &[page, groups] : writers)
            require(groups.size() == 1 && readers[page] == groups,
                    "a decode step's threadgroup reads a page that another one writes");
          apart += writers.size() == 2 * size_t{layout.kvHeads} &&
                   writers.begin()->second != std::next(writers.begin())->second;
        }
      }
    }
  require(apart > 100, "no decode step's rows lie on two splits' pages");
}

// A chunk's parts and relative attention's INT8 queries are compiled for quads alone (MatmulLanes).
void quadsKernelsRefuseOtherLanes() {
  const AttentionCalibration apple9 = KernelCalibration::of(device(9)).attention;
  require(apple9.matmulLanes == MatmulLanes::Pairs &&
              KernelCalibration::of(device(10)).attention.matmulLanes == MatmulLanes::Quads &&
              KernelCalibration::of(device(11)).matmulLanes == MatmulLanes::Quads,
          "the families' matmul lanes are not Apple9's pairs and Apple10's and Apple11's quads");
  const AttentionShape &shape = attentionShapes[0];
  const std::array chunk{sequenceOf(5000, 300)};
  const AttentionWorkspace workspace{uint64_t{1} << 30, uint64_t{1} << 30};
  AttentionCalibration parts = apple9;
  parts.chunkPart = kApple10Attention.chunkPart;
  AttentionCalibration quads = parts;
  quads.matmulLanes = MatmulLanes::Quads;
  require(PagedAttention::plan(chunk, shape.queryHeads, shape.layout, quads, Int8Activations::Off, workspace,
                               StepKind::Prefill)
              .chunk,
          "a row of quads given the parts' costs plans no prompt chunk in parts");
  rejects([&] { (void)PagedAttention::plan(chunk, shape.queryHeads, shape.layout, parts, Int8Activations::Off,
                                           workspace, StepKind::Prefill); },
          "a prompt chunk's parts are not this GPU family's",
          "a row of pairs given the parts' costs planned a prompt chunk in parts");
  const kv::Layout relative{.attentionLayers = 1, .kvHeads = RelativeAttention::kKvHeads,
                            .headDimension = RelativeAttention::kHeadDimension, .format = kv::Format::Int8};
  const RelativeAttentionVariant sliding{.windowTokens = RelativeAttention::kWindowTokens};
  AttentionCalibration int8 = apple9;
  int8.int8QueriesFromPages = 1;
  rejects([&] { (void)RelativeAttention::plan(chunk, relative, int8, Int8Activations::On, workspace, sliding); },
          "no relative attention kernel scores INT8 queries",
          "a row of pairs planned relative attention's INT8 queries");
  require(RelativeAttention::plan(chunk, relative, int8, Int8Activations::Off, workspace, sliding).pipeline() ==
              "relative_attention_q8_pairs_w1023",
          "a row of pairs does not plan bf16 queries in its kernels");
  int8.matmulLanes = MatmulLanes::Quads;
  require(RelativeAttention::plan(chunk, relative, int8, Int8Activations::On, workspace, sliding).pipeline() ==
              "relative_attention_q8q_w1023",
          "a row of quads does not plan INT8 queries");
}

// Two-wave wide GDN decode (_r16, 26,048-byte / 25.4375 KiB TG SRAM = 1 TG/core) takes 16 simdgroups on Apple10/11
// when cores < valueHeads * lanes <= 2 * cores, while narrow _r8 (<= 8 rows) and deeper multi-wave grids keep 8.
void gdnTwoWaveWideSimdgroups() {
  const GdnShape vh32{16, 32, 128, 8192, 12544};
  const GdnShape vh48{16, 48, 128, 10240, 16640};
  const GdnShape vh64{16, 64, 128, 12288, 20736};

  for (const uint32_t family : {10U, 11U}) {
    // 40-core M5 Max class: vh=32 B=1 (32 <= 40) -> {16, 16}; vh=48 B=1 (48 in (40, 80]) -> {8, 16};
    // vh=32 B=2 (64 in (40, 80]) -> {8, 16}; vh=64 B=1 (64 in (40, 80]) -> {8, 16};
    // vh=48 B=2 (96 > 80) -> {8, 8}; vh=32 B=3 (96 > 80) -> {8, 8}.
    const ExecutionPlans cores40(device(family, 40), Int8Activations::On);
    require(cores40.gdnDecodeSimdgroups(vh32, 1) == GdnDecodeSimdgroups(16, 16),
            "single-wave GDN decode did not keep 16 simdgroups for both narrow and wide");
    require(cores40.gdnDecodeSimdgroups(vh48, 1) == GdnDecodeSimdgroups(8, 16),
            "two-wave vh=48 B=1 did not select 8 narrow / 16 wide simdgroups");
    require(cores40.gdnDecodeSimdgroups(vh32, 2) == GdnDecodeSimdgroups(8, 16),
            "two-wave vh=32 B=2 did not select 8 narrow / 16 wide simdgroups");
    require(cores40.gdnDecodeSimdgroups(vh64, 1) == GdnDecodeSimdgroups(8, 16),
            "two-wave vh=64 B=1 did not select 8 narrow / 16 wide simdgroups");
    require(cores40.gdnDecodeSimdgroups(vh48, 2) == GdnDecodeSimdgroups(8, 8),
            "three-wave vh=48 B=2 did not fall back to 8 simdgroups");
    require(cores40.gdnDecodeSimdgroups(vh32, 3) == GdnDecodeSimdgroups(8, 8),
            "three-wave vh=32 B=3 did not fall back to 8 simdgroups");

    // Exact boundary: threadgroups == 2 * cores (64 on 32 cores) takes {8, 16};
    // threadgroups > 2 * cores (64 on 31 cores, and 96 on 32 cores) takes {8, 8}.
    const ExecutionPlans cores32(device(family, 32), Int8Activations::On);
    const ExecutionPlans cores31(device(family, 31), Int8Activations::On);
    require(cores32.gdnDecodeSimdgroups(vh32, 1) == GdnDecodeSimdgroups(16, 16) &&
                cores32.gdnDecodeSimdgroups(vh32, 2) == GdnDecodeSimdgroups(8, 16) &&
                cores32.gdnDecodeSimdgroups(vh64, 1) == GdnDecodeSimdgroups(8, 16) &&
                cores31.gdnDecodeSimdgroups(vh32, 2) == GdnDecodeSimdgroups(8, 8) &&
                cores31.gdnDecodeSimdgroups(vh64, 1) == GdnDecodeSimdgroups(8, 8) &&
                cores32.gdnDecodeSimdgroups(vh32, 3) == GdnDecodeSimdgroups(8, 8),
            "32/31-core two-wave boundary did not match");
    // 20-core Apple10/11: vh=48 B=1 (48 > 40) -> {8, 8}; vh=32 B=1 (32 in (20, 40]) -> {8, 16}.
    const ExecutionPlans cores20(device(family, 20), Int8Activations::On);
    require(cores20.gdnDecodeSimdgroups(vh32, 1) == GdnDecodeSimdgroups(8, 16) &&
                cores20.gdnDecodeSimdgroups(vh48, 1) == GdnDecodeSimdgroups(8, 8),
            "20-core two-wave boundary did not match");
  }

  // Apple9 stays at 8 simdgroups across single-, two-, and multi-wave grids.
  const ExecutionPlans apple9(device(9, 40), Int8Activations::On);
  require(apple9.gdnDecodeSimdgroups(vh32, 1) == GdnDecodeSimdgroups(8, 8) &&
              apple9.gdnDecodeSimdgroups(vh48, 1) == GdnDecodeSimdgroups(8, 8) &&
              apple9.gdnDecodeSimdgroups(vh32, 2) == GdnDecodeSimdgroups(8, 8) &&
              apple9.gdnDecodeSimdgroups(vh48, 2) == GdnDecodeSimdgroups(8, 8),
          "Apple9 did not stay at 8 simdgroups");

  // GDN::decodeMostRows takes max(laneCap, popcount(pendingPaths)) and drives narrow vs wide selection.
  const std::array<uint32_t, 2> narrowPaths{0x0FFU, 0x001U};
  const std::array<uint32_t, 2> widePaths{0x1FFU, 0x001U};
  require(GDN::decodeMostRows(8, narrowPaths) == 8 && GDN::decodeMostRows(8, widePaths) == 9 &&
              GDN::decodeMostRows(16, narrowPaths) == 16,
          "GDN::decodeMostRows did not combine laneCap and pendingPaths popcount");
  const GdnDecodeSimdgroups split{8, 16};
  require(split.valid() && split.forMostRows(8) == 8 && split.forMostRows(9) == 16 && split.forMostRows(16) == 16,
          "GdnDecodeSimdgroups did not route narrow vs wide rows");
  require(!GdnDecodeSimdgroups(4, 16).valid() && !GdnDecodeSimdgroups(8, 12).valid(),
          "invalid GdnDecodeSimdgroups passed validation");
}

} // namespace

int main() {
  try {
    baselinePlans();
    int8ActivationsSetting();
    precisionLineNamesWhatThePlansSelect();
    draftPlans();
    ggufMoePlans();
    decodeStepsRoundNoActivations();
    unknownCoreCount();
    memoryRates();
    workspaceBounds();
    draftGateUpScratch();
    invalidLookupsAndContextEdges();
    relativeStepsStoreOnPagesOfTheirOwn();
    quadsKernelsRefuseOtherLanes();
    gdnTwoWaveWideSimdgroups();
    std::cout << "PASS execution plans: device policies, int8 activations on and off, the draft's bf16 prefill, "
                 "device MoE tiles, memory rates, B1-B4 and prefill workspace bounds (CPU only)\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL execution plans: " << error.what() << '\n';
    return 1;
  }
}
