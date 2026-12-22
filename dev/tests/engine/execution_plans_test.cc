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

// The target attention shapes: query heads over a KV layout.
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
// A decode step's most rows: the most lanes', a verify block a lane up to a
// step's most.
constexpr uint32_t kStepRows = model::ExecutionLimits::stepRows(SPLASH_MAXIMUM_BATCH_WIDTH);
// A MoE target of F32 routers.
constexpr uint32_t kRouterFormat = QuantizedSegment::kFloat32;
constexpr std::array moeShapes{
    routedShape, MoeShape{768, 7, 3, 256}, MoeShape{256, 1, 1, 256}};
constexpr std::array matrices{
    LinearMatrix{17408, 5120}, LinearMatrix{6144, 5120},
    LinearMatrix{6144, 2048}, LinearMatrix{512, 2048},
    LinearMatrix{768, 768}};
// The gate/up projection of `matrix`, which Linear::gateUpWorkspace sizes.
constexpr ProjectionShape gateUp(LinearMatrix matrix) { return {matrix.outputSize, matrix.inputSize}; }
constexpr std::array attentionFields{
    &AttentionWorkspace::partialsBytes, &AttentionWorkspace::statisticsBytes};
constexpr std::array draftFields{
    &DraftAttentionWorkspace::convolutionBytes,
    &DraftAttentionWorkspace::qkvBytes,
    &DraftAttentionWorkspace::groupedQueriesBytes,
    &DraftAttentionWorkspace::queryKeysBytes,
    &DraftAttentionWorkspace::queryValuesBytes};

// A sequence of `rows` rows after `history` tokens, staged in whole KV
// blocks, and decode lanes of 8 rows after each of `histories`.
kv::ChunkedPrefillParams sequenceOf(uint32_t history, uint32_t rows) {
  return PagedAttention::chunkParams(history, rows, (rows + 31) / 32 * 32, (history + rows + 31) / 32);
}
std::vector<kv::ChunkedPrefillParams> lanesAfter(std::span<const uint32_t> histories) {
  std::vector<kv::ChunkedPrefillParams> lanes;
  for (const uint32_t history : histories) lanes.push_back(sequenceOf(history, 8));
  return lanes;
}
// The workspace of `lanes` lanes of `stride`'s each.
AttentionWorkspace workspaceOf(AttentionWorkspace stride, uint32_t lanes) {
  return {stride.partialsBytes * lanes, stride.statisticsBytes * lanes};
}

DeviceCapabilities device(uint32_t family = 10) {
  DeviceCapabilities value;
  value.appleGpuFamily = family;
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
      const auto stride = plans.stepAttentionWorkspace(queryHeads, kvLayout, 1);
      for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
        const std::array<uint32_t, 4> histories{0, 31, 2048, 8192};
        const auto chunks = lanesAfter(std::span(histories).first(lanes));
        // A prompt chunk's sequences attend in one dispatch, as do a decode
        // step's dense lanes, which plan the splits each takes alone and which
        // the device then splits by the rows they hold (checkListedSplits of
        // paged-attention-plan).
        const auto arena = plans.sequenceAttentionWorkspace(queryHeads, kvLayout);
        const auto apart = plans.attention(chunks, queryHeads, kvLayout, arena, StepKind::Prefill);
        require(apart.dispatches().size() == 1, "a chunk's short sequences no longer attend in one dispatch");
        const auto workspace = plans.stepAttentionWorkspace(queryHeads, kvLayout, lanes);
        const auto step = plans.attention(chunks, queryHeads, kvLayout, workspace, StepKind::Decode);
        require(std::ranges::all_of(step.sequences(), [](const auto &lane) { return lane.splits == 32; }) &&
                    step.stepSplits().has_value() == (lanes > 1) && step.dispatches().size() == 1,
                "a decode step's lanes do not share the device in one dispatch");
        covers(arena, apart.workspace(), 1, attentionFields);
        covers(workspace, step.workspace(), 1, attentionFields);
      }
      {
        const std::array<uint32_t, 1> deep{131072};
        const auto scaled = plans.attention(lanesAfter(deep), queryHeads, kvLayout, stride, StepKind::Decode);
        require(scaled.sequences()[0].splits == kv::kAttentionMaximumSplits,
                "a decode lane's splits did not scale with history");
        covers(stride, scaled.workspace(), 1, attentionFields);
      }
    }
    for (auto shape : draftShapes) {
      const auto stride = plans.draftAttentionWorkspacePerLane(shape);
      for (uint32_t lanes = 1; lanes <= 4; ++lanes)
        covers(stride, plans.draftAttention(shape, lanes).workspace(), lanes, draftFields);
    }
    for (auto shape : moeShapes) {
      // A bound holds the plan of every step up to its rows: a decode step's
      // and a prompt chunk's.
      for (const uint32_t most : {kStepRows, 2048U}) {
        const auto bound = plans.moeWorkspace(shape, kRouterFormat, most, StepKind::Prefill);
        for (uint32_t rows = 1; rows <= most; ++rows)
          covers(bound, plans.moe(shape, kRouterFormat, rows, StepKind::Prefill).workspace(), 1, kMoeWorkspaceFields);
      }
      // A decode step's plan is its rows': in place on the matrix tile on
      // Apple10 and Apple11; on Apple9 in place up to 8 rows, and on 8-row
      // tiles while they route at most once per expert, as the routed shape's
      // 32 rows do and the tiny shapes' 8 do not.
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

// The int8-activation setting reaches every selection that reads it and
// leaves the device's row as measured: on, Apple10 and Apple11 run an af4g64
// projection's 2048-row chunk on the int8 prefill tile and score INT8 queries
// in a 64-row chunk after 32K tokens (33 pages a split) and in a verify after
// 128K; off, no family does. kernel-selection checks every plan.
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
                off.linear().int8Activations() == Int8Activations::Off && row.prefillInt8 == (family >= 10) &&
                offRow.prefillInt8 == row.prefillInt8 && offRow.decodeInt8FromRows == row.decodeInt8FromRows &&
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

// Muse Glimmer 1.5's walks (Projection::enableGlimmerFormats): Q8_0 alone, affine groups of 64 alone and the K-quant
// walk's formats alone take them,
// reserved and live plans pick the same scratch sizes without reading weight bytes, compact reads and leading inputs
// keep them, and bf16 activations, decode and every other format or mix keep the stock plans.
void glimmerFormatPlans() {
  const auto weights = [](uint32_t k, std::initializer_list<std::pair<uint32_t, uint32_t>> parts) {
    BlockWeights blocks;
    uint32_t n = 0;
    for (auto [f, cols] : parts) {
      auto segment = QuantizedSegment::planes(f, cols, k, {}, {}, {});
      segment.columnOffset = n;
      blocks.segments.push_back(segment);
      n += cols;
    }
    return Projection(n, k, std::move(blocks));
  };
  const auto check = [&](Projection p, uint32_t walk, bool stockInt8) {
    const auto stock = p;
    p.enableGlimmerFormats();
    require(p.glimmerFormats() == walk && p.packedInt8() == (walk == GlimmerQ80) && p.shape().prefillInt8Formats &&
                !stock.glimmerFormats() && stock.shape().prefillInt8Formats == stockInt8,
            "wrong Glimmer walk or stock eligibility");
    // The K-quant walk's values are not the stock plans': its shape names it for the persistent caches' namespace.
    require(p.shape().int8Walk() == (walk == GlimmerKQuant) && !stock.shape().int8Walk(),
            "a Glimmer K-quant walk shared the stock plans' cache namespace");
    for (uint32_t family : {9u, 10u, 11u}) {
      const Linear on(device(family), Int8Activations::On, StepKind::Prefill);
      const Linear off(device(family), Int8Activations::Off, StepKind::Prefill);
      const Linear decode(device(family), Int8Activations::On, StepKind::Decode);
      const auto bound = on.scratchSize(p.shape(), 2048);
      for (uint32_t rows : {1u, 64u, 65u, 224u, 512u, 2048u}) {
        const auto plan = on.plan(p, rows);
        const bool runs = family >= 10 && rows > kMaximumDecodeTileRows;
        require((plan.configuration().tile == LinearTile::GgufPrefillInt8) == runs &&
                    on.plan(p, 1, LinearEpilogue::None, nullptr, rows).configuration() == plan.configuration() &&
                    off.plan(p, rows).configuration() == off.plan(stock, rows).configuration() &&
                    (!stockInt8 || plan.configuration() == on.plan(stock, rows).configuration()),
                "wrong Glimmer plan, compact view or bf16 fallback");
        const auto need = plan.scratchSize();
        require(need.input <= bound.input && need.sums <= bound.sums, "Glimmer input exceeds reserved arena");
        if (rows <= 512)
          require(decode.plan(p, rows).configuration() == decode.plan(stock, rows).configuration(),
                  "Glimmer walk changed decode");
      }
    }
  };
  for (uint32_t f : {GGUF_FMT_Q80, GGUF_FMT_AF4G64, GGUF_FMT_AF5G64}) {
    for (auto [n, k] : {LinearMatrix{8704, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}})
      check(weights(k, {{f, n}}), f == GGUF_FMT_Q80 ? GlimmerQ80 : GlimmerAffine, true);
    auto down = weights(19968, {{f, 6656}});
    down.enableGlimmerFormats();
    require(down.leadingInputs(17408).glimmerFormats() == down.glimmerFormats(), "lost leading input layout");
  }
  check(weights(6656, {{GGUF_FMT_AF5G64, 4096}, {GGUF_FMT_AF4G64, 4096}, {GGUF_FMT_AF5G64, 256},
                       {GGUF_FMT_AF5G64, 256}}),
        GlimmerAffine, true);
  // The K-quant walk: each of its formats alone and mixed, as UD-Q2_K_XL's QKV mixes Q4_K and IQ3_XXS.
  for (uint32_t f : {GGUF_FMT_Q4K, GGUF_FMT_IQ3S, GGUF_FMT_IQ3XXS, GGUF_FMT_Q3K, GGUF_FMT_Q2K, GGUF_FMT_Q40,
                     GGUF_FMT_Q41, GGUF_FMT_Q50, GGUF_FMT_IQ2XXS})
    for (auto [n, k] : {LinearMatrix{8704, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}})
      check(weights(k, {{f, n}}), GlimmerKQuant, false);
  check(weights(6656, {{GGUF_FMT_Q4K, 4096}, {GGUF_FMT_IQ3XXS, 4096}, {GGUF_FMT_Q4K, 256}, {GGUF_FMT_Q4K, 256}}),
        GlimmerKQuant, false);
  // Q2_K's plans take 16-input code sums, a second span of scales, in the reserved arena too.
  {
    auto q2k = weights(6656, {{GGUF_FMT_Q2K, 19968}});
    const auto stock = q2k.shape();
    q2k.enableGlimmerFormats();
    const Linear on(device(10), Int8Activations::On, StepKind::Prefill);
    const auto plan = on.plan(q2k, 2048);
    require(plan.configuration().int8Sixteens && q2k.shape().prefillInt8Sixteens && !stock.prefillInt8Sixteens &&
                plan.scratchSize().sums == 2 * gguf_prefill_int8_scale_bytes(6656, 2048) &&
                on.scratchSize(q2k.shape(), 2048).sums >= plan.scratchSize().sums,
            "Glimmer's Q2_K plans no 16-input code sums");
  }
  for (auto parts : {std::initializer_list<std::pair<uint32_t, uint32_t>>{{GGUF_FMT_Q6K, 6656}},
                     {{GGUF_FMT_Q5K, 6656}},
                     {{GGUF_FMT_AF4G64, 8192}, {GGUF_FMT_AF5G64, 256}, {GGUF_FMT_AF6G64, 256}},
                     {{GGUF_FMT_Q80, 4096}, {GGUF_FMT_Q6K, 4096}, {GGUF_FMT_Q80, 256}, {GGUF_FMT_Q80, 256}},
                     {{GGUF_FMT_Q80, 4096}, {GGUF_FMT_AF4G64, 4096}},
                     {{GGUF_FMT_Q4K, 4096}, {GGUF_FMT_Q6K, 4096}},
                     {{GGUF_FMT_IQ3S, 4096}, {GGUF_FMT_Q80, 4096}},
                     {{GGUF_FMT_IQ2XS, 6656}},
                     {{GGUF_FMT_IQ4XS, 6656}}}) {
    auto other = weights(6656, parts);
    const bool stock = other.shape().prefillInt8Formats;
    other.enableGlimmerFormats();
    require(!other.glimmerFormats() && other.shape().prefillInt8Formats == stock, "a Glimmer walk on other formats");
  }
}

// Muse Glimmer 1.5's lossy formats (GlimmerLossy): each alone and in UD-Q6_K_XL's (Q8_0 + Q6_K) and UD-Q3_K_XL's
// (Q4_K + IQ3_XXS + Q6_K) QKV mixes run the int8 tile with the decode scratch from glimmerLossyFromRowTiles row tiles,
// else exactly the plan of bf16 activations, on the live and the reserved plans alike; enabled without `lossy` they
// keep the stock plans.
void glimmerLossyPlans() {
  const auto weights = [](uint32_t k, std::initializer_list<std::pair<uint32_t, uint32_t>> parts) {
    BlockWeights blocks;
    uint32_t n = 0;
    for (auto [f, cols] : parts) {
      auto segment = QuantizedSegment::planes(f, cols, k, {}, {}, {});
      segment.columnOffset = n;
      blocks.segments.push_back(segment);
      n += cols;
    }
    return Projection(n, k, std::move(blocks));
  };
  const auto check = [&](const Projection &stock, uint32_t walk) {
    Projection exact = stock, lossy = stock;
    exact.enableGlimmerFormats(false);
    lossy.enableGlimmerFormats(true);
    require(lossy.glimmerFormats() == walk && lossy.glimmerLossySegments() && lossy.shape().prefillInt8Lossy &&
                lossy.shape().prefillInt8Formats && !exact.glimmerFormats() && !exact.shape().prefillInt8Lossy &&
                exact.shape() == stock.shape(),
            "wrong Glimmer lossy walk, or the exact walks took one");
    const std::array lossyShapes{lossy.shape()}, exactShapes{exact.shape()};
    require(int8PrefillValues(true, lossyShapes, false) == "q4k-int8 lossy" &&
                int8PrefillValues(true, lossyShapes, true) == "q4k-int8 lossy" &&
                int8PrefillValues(false, lossyShapes, true).empty() &&
                int8PrefillValues(true, exactShapes, true) == "q4k-int8" &&
                int8PrefillValues(true, exactShapes, false) == (exact.shape().int8Walk() ? "q4k-int8" : ""),
            "lossy int8 prefill shared the exact or the stock plans' cache namespace");
    const uint32_t n = stock.outputSize, k = stock.inputSize;
    for (uint32_t family : {9u, 10u, 11u})
      for (uint32_t cores : {10u, 16u, 40u, 64u, 80u}) {
        auto gpu = device(family);
        gpu.gpuCoreCount = cores;
        const Linear on(gpu, Int8Activations::On, StepKind::Prefill), off(gpu, Int8Activations::Off, StepKind::Prefill),
            decode(gpu, Int8Activations::On, StepKind::Decode);
        const auto bound = on.scratchSize(lossy.shape(), SPLASH_PREFILL_TOKEN_BUDGET);
        for (uint32_t rows : {1u, 64u, 65u, 96u, 128u, 160u, 224u, 256u, 384u, 512u, 1024u, 2048u}) {
          const auto plan = on.plan(lossy, rows);
          const bool runs = family >= 10 && rows > kMaximumDecodeTileRows &&
                            glimmerLossyFills(on.calibration(), {{n, k}, rows});
          require(runs ? plan.configuration().tile == LinearTile::GgufPrefillInt8 && plan.configuration().int8Lossy
                       : plan.configuration() == on.plan(stock, rows).configuration(),
                  "a Glimmer lossy chunk left the int8 tile or the plan of bf16 activations at its rows");
          require(on.plan(exact, rows).configuration() == on.plan(stock, rows).configuration() &&
                      off.plan(lossy, rows).configuration() == off.plan(stock, rows).configuration() &&
                      on.plan(lossy, 1, LinearEpilogue::None, nullptr, rows).configuration() == plan.configuration(),
                  "wrong Glimmer lossy compact view, bf16 fallback or opt-out");
          const auto need = plan.scratchSize();
          require(!runs || need.partials == glimmerLossyBytes(n, k), "a Glimmer lossy plan lost its decode scratch");
          require(need.input <= bound.input && need.sums <= bound.sums && need.partials <= bound.partials &&
                      need.counters <= bound.counters,
                  "a Glimmer lossy chunk's plan outgrew the reserved arena");
          if (rows <= 512)
            require(decode.plan(lossy, rows).configuration() == decode.plan(stock, rows).configuration(),
                    "Glimmer lossy walk changed decode");
        }
      }
  };
  for (uint32_t f : {GGUF_FMT_Q6K, GGUF_FMT_NVFP4, GGUF_FMT_IQ2XS, GGUF_FMT_IQ2S, GGUF_FMT_IQ1M, GGUF_FMT_Q5K,
                     GGUF_FMT_Q51, GGUF_FMT_IQ4NL, GGUF_FMT_IQ4XS, GGUF_FMT_MXFP4, GGUF_FMT_IQ1S})
    for (auto [n, k] : {LinearMatrix{8704, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}})
      check(weights(k, {{f, n}}), GlimmerLossy);
  check(weights(6656, {{GGUF_FMT_Q80, 4096}, {GGUF_FMT_Q6K, 4096}, {GGUF_FMT_Q80, 256}, {GGUF_FMT_Q80, 256}}),
        GlimmerLossy | GlimmerQ80);
  check(weights(6656, {{GGUF_FMT_Q4K, 4096}, {GGUF_FMT_IQ3XXS, 4096}, {GGUF_FMT_Q6K, 256}, {GGUF_FMT_Q6K, 256}}),
        GlimmerLossy | GlimmerKQuant);
  check(weights(6656, {{GGUF_FMT_Q80, 4096}, {GGUF_FMT_IQ3XXS, 4096}, {GGUF_FMT_Q5K, 256}, {GGUF_FMT_NVFP4, 256}}),
        GlimmerLossy | GlimmerQ80 | GlimmerKQuant);
  // No lossy format: a mix keeps the stock plans as without `lossy`; affine groups, float rows and a superblock
  // short of 256 inputs keep them too; the exact walks keep theirs.
  for (auto parts : {std::initializer_list<std::pair<uint32_t, uint32_t>>{{GGUF_FMT_Q80, 4096}, {GGUF_FMT_Q4K, 4096}},
                     {{GGUF_FMT_AF4G64, 4096}, {GGUF_FMT_Q6K, 4096}},
                     {{GGUF_FMT_Q6K, 4096}, {GGUF_FMT_FP8, 4096}}}) {
    auto other = weights(6656, parts);
    other.enableGlimmerFormats(true);
    require(!other.glimmerFormats(), "a Glimmer lossy walk on a mix it does not take");
  }
  {
    auto odd = weights(6656 - 64, {{GGUF_FMT_NVFP4, 4096}});
    odd.enableGlimmerFormats(true);
    require(!odd.glimmerFormats(), "a Glimmer lossy walk past whole 256-input superblocks");
  }
  for (uint32_t f : {GGUF_FMT_Q80, GGUF_FMT_Q4K, GGUF_FMT_IQ3XXS, GGUF_FMT_AF4G64}) {
    auto exact = weights(6656, {{f, 4096}}), lossy = exact;
    exact.enableGlimmerFormats(false);
    lossy.enableGlimmerFormats(true);
    require(lossy.glimmerFormats() == exact.glimmerFormats() && lossy.shape() == exact.shape(),
            "`lossy` changed an exact Glimmer walk");
  }
}

// Qwen3.8-27B's projections on the same walks (enableGlimmerFormats with `mixed`): its GDN input projection holds a
// narrow Q8_0 alpha and beta beside K-quants, which Glimmer's rule keeps on the stock plans; `mixed` changes no other
// projection's walk.
void qwenInt8Plans() {
  const auto weights = [](uint32_t k, std::initializer_list<std::pair<uint32_t, uint32_t>> parts) {
    BlockWeights blocks;
    uint32_t n = 0;
    for (auto [f, cols] : parts) {
      auto segment = QuantizedSegment::planes(f, cols, k, {}, {}, {});
      segment.columnOffset = n;
      blocks.segments.push_back(segment);
      n += cols;
    }
    return Projection(n, k, std::move(blocks));
  };
  using Parts = std::initializer_list<std::pair<uint32_t, uint32_t>>;
  const Linear on(device(10), Int8Activations::On, StepKind::Prefill);
  const auto check = [&](uint32_t k, Parts parts, bool lossy, uint32_t walk) {
    const Projection stock = weights(k, parts);
    Projection p = stock;
    p.enableGlimmerFormats(lossy, true);
    require(p.glimmerFormats() == walk, "a Qwen projection took another walk");
    const auto bound = on.scratchSize(p.shape(), 2048);
    for (uint32_t rows : {65u, 512u, 1024u, 2048u}) {
      const auto plan = on.plan(p, rows);
      if (walk && rows >= 512)
        require(plan.configuration().tile == LinearTile::GgufPrefillInt8, "a Qwen chunk left the int8 tile");
      if (!walk)
        require(plan.configuration() == on.plan(stock, rows).configuration(), "a refused Qwen mix changed its plan");
      const auto need = plan.scratchSize();
      require(need.input <= bound.input && need.sums <= bound.sums && need.partials <= bound.partials,
              "a Qwen chunk outgrew the reserved arena");
    }
  };
  check(5120, {{GGUF_FMT_Q4K, 10240}, {GGUF_FMT_Q4K, 6144}, {GGUF_FMT_Q80, 128}}, false, GlimmerKQuant | GlimmerQ80);
  check(5120, {{GGUF_FMT_Q5K, 10240}, {GGUF_FMT_IQ4XS, 6144}, {GGUF_FMT_Q80, 128}}, true, GlimmerLossy | GlimmerQ80);
  check(5120, {{GGUF_FMT_Q5K, 10240}, {GGUF_FMT_Q4K, 6144}, {GGUF_FMT_Q80, 128}}, true,
        GlimmerLossy | GlimmerKQuant | GlimmerQ80);
  check(5120, {{GGUF_FMT_Q5K, 10240}, {GGUF_FMT_Q4K, 6144}, {GGUF_FMT_Q80, 128}}, false, 0);
  for (auto [n, k] : {LinearMatrix{17408, 5120}, {5120, 17408}, {5120, 6144}}) {
    check(k, {{GGUF_FMT_Q4K, n}}, true, GlimmerKQuant);
    check(k, {{GGUF_FMT_IQ4XS, n}}, true, GlimmerLossy);
    check(k, {{GGUF_FMT_IQ4XS, n}}, false, 0);
    check(k, {{GGUF_FMT_Q80, n}}, true, GlimmerQ80);
  }
  check(5120, {{GGUF_FMT_Q80, 4096}, {GGUF_FMT_AF4G64, 4096}}, true, 0);
}

// Exercise all 4096 pairs, including corrupt high bits in the second block.
void q4kPrefillPlans() {
  std::array<uint8_t, 32> headers{};
  require(!uniformQ4KHeaders({}) && !uniformQ4KHeaders(std::span(headers).first(31)),
          "missing or incomplete Q4_K headers passed verification");
  for (uint32_t s = 0; s < 64; ++s)
    for (uint32_t m = 0; m < 64; ++m) {
      for (size_t j = 0; j < 4; ++j) {
        headers[20 + j] = s | ((s >> 4) << 6);
        headers[24 + j] = m | ((m >> 4) << 6);
        headers[28 + j] = (m << 4) | (s & 15);
      }
      require(uniformQ4KHeaders(headers), "repeated Q4_K pair refused");
      for (size_t bit = 0; bit < 96; ++bit) {
        auto changed = headers;
        changed[20 + bit / 8] ^= 1u << (bit % 8);
        require(!uniformQ4KHeaders(changed), "a changed Q4_K subblock passed verification");
      }
    }
  constexpr uint32_t n = 6656, k = 19968;
  const auto planes = [](uint32_t format) { return QuantizedSegment::planes(format, n, k, {}, {}, {}); };
  Projection down(n, k, BlockWeights{{planes(GGUF_FMT_Q4K)}});
  const Projection plain = down;
  down.enableQ4KPrefill();
  auto other = planes(GGUF_FMT_Q80);
  other.columnOffset = n;
  Projection mixed(2 * n, k, BlockWeights{{planes(GGUF_FMT_Q4K), other}});
  mixed.enableQ4KPrefill();
  require(!mixed.shape().q4kCandidate && !plain.shape().q4kCandidate && !down.q4kPrefill() &&
              down.leadingInputs(4096).shape().q4kCandidate && down.shape().int8Walk() && !plain.shape().int8Walk(),
          "Q4_K reservation lost on a view or enabled for unverified weights");
  // Muse Glimmer's shapes (packed QKV, attention output, gate/up and down, and
  // the GPU's part of the last two beside the Neural Engine) on a 64-core
  // Apple10: the int8 tile from 16 of its tiles a core, below that exactly the
  // plan of bf16 activations, and so for down's tail band (209 to 288 rows);
  // every chunk past the decode tiles on 16 cores, and on any core count for the
  // other formats the tile takes.
  for (const uint32_t cores : {16u, 64u}) {
    auto gpu = device(10);
    gpu.gpuCoreCount = cores;
    const auto calibration = KernelCalibration::of(gpu);
    const ExecutionPlans plans(gpu, Int8Activations::On);
    const auto unit = unitFormats(down.shape());
    auto af4g64 = unit;
    af4g64.q4kPrefill = false;
    require(unit.q4kPrefill && unit.prefillInt8Takes, "a Q4_K candidate shape lost its unit flag");
    struct GlimmerShape {
      LinearMatrix matrix;
      uint32_t from, tailFrom = 0, tailTo = 0;
    };
    for (const auto [matrix, from, tailFrom, tailTo] :
         {GlimmerShape{{8704, 6656}, 97}, {{6656, 4096}, 129}, {{19968, 6656}, 65}, {{17408, 6656}, 65},
          {{6656, 19968}, 129, 209, 288}, {{6656, 17408}, 129, 209, 288}}) {
      ProjectionShape shape = down.shape();
      shape.outputSize = matrix.outputSize, shape.inputSize = matrix.inputSize;
      const auto bound = plans.linear().scratchSize(shape, 2048);
      for (uint32_t rows = 1; rows <= 2048; ++rows) {
        const LinearWorkload w{matrix, rows};
        const auto selected = selectProjection(calibration, Int8Activations::On, StepKind::Prefill, w, unit);
        const auto stock = selectProjection(calibration, Int8Activations::Off, StepKind::Prefill, w, unit);
        const bool int8 = rows > kMaximumDecodeTileRows &&
                          (cores == 16 || (rows >= from && (rows < tailFrom || rows > tailTo)));
        require(int8 ? selected.tile == LinearTile::GgufPrefillInt8 : selected == stock,
                "a Glimmer Q4_K chunk left the int8 tile or the plan of bf16 activations at its rows");
        require((rows > kMaximumDecodeTileRows) ==
                    (selectProjection(calibration, Int8Activations::On, StepKind::Prefill, w, af4g64).tile ==
                     LinearTile::GgufPrefillInt8),
                "the Q4_K bound reached another format's int8 tile");
        const auto needed = Linear::plan(w, selected, FloatOutput::BFloat16).scratchSize();
        require(needed.input <= bound.input && needed.sums <= bound.sums && needed.partials <= bound.partials &&
                    needed.counters <= bound.counters,
                "a Glimmer Q4_K chunk's plan outgrew the arena of its shape");
      }
    }
  }
  for (uint32_t family : {9u, 10u, 11u}) {
    const ExecutionPlans on(device(family), Int8Activations::On), off(device(family), Int8Activations::Off);
    for (uint32_t rows : {1u, 32u, 64u, 65u, 512u, 2048u}) {
      const LinearWorkload w{{n, k}, rows};
      const auto tile = [&](const Linear &linear, StepKind step) {
        return selectProjection(linear.calibration(), linear.int8Activations(), step, w, unitFormats(down.shape())).tile;
      };
      const bool take = family >= 10 && rows > 64;
      require((tile(on.linear(), StepKind::Prefill) == LinearTile::GgufPrefillInt8) == take &&
                  tile(off.linear(), StepKind::Prefill) != LinearTile::GgufPrefillInt8 &&
                  tile(on.draftLinear(), StepKind::Prefill) != LinearTile::GgufPrefillInt8 &&
                  tile(on.decodeLinear(), StepKind::Decode) != LinearTile::GgufPrefillInt8 &&
                  on.linear().plan(down, rows).configuration() == on.linear().plan(plain, rows).configuration(),
              "Q4_K prefill did not honor verification, device, step or activation policy");
      if (!take) continue;
      const auto bound = on.linear().scratchSize(down.shape(), rows);
      require(bound.input >= gguf_prefill_int8_table_bytes(k, prefillStorageRows(rows)) &&
                  bound.sums >= gguf_prefill_int8_scale_bytes(k, prefillStorageRows(rows)),
              "Q4_K codes or scales outside the arena");
    }
  }
}

// A DFlash2 draft's plans (draftLinear) keep bf16 activations, int8
// activations on or off: the 27B draft's context projection, prepared af4g64,
// prefills a full chunk on the bf16 prefill tile where the target's plans
// would take the int8 one, its shorter chunks and its decode steps on the
// target's plans.
void draftPlans() {
  const Projection context(5120, 25600,
                           BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 25600, {}, {}, {})}});
  for (uint32_t family : {9U, 10U, 11U})
    for (const Int8Activations setting : {Int8Activations::On, Int8Activations::Off}) {
      const ExecutionPlans plans(device(family), setting);
      const Linear &draft = plans.draftLinear(), &target = plans.linear();
      require(draft.int8Activations() == Int8Activations::Off, "a draft's plans took int8 activations");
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

// A decode step's plans take no int8 prefill path whatever its rows
// (StepKind): at 65, 96, 128 and 192 rows, five lanes or more, a 27B-shaped
// af4g64 projection runs in each epilogue the plan a prefill chunk of those
// rows takes with int8 activations off, where the chunk with them on runs the
// int8 prefill tile on Apple10 and Apple11, and a
// block of top 8 of 128 experts, six routes an expert from 96 rows, the
// staged passes where a chunk runs the int8 passes. A rotated PQ2_0 unit's
// decode plans take the int8 decode tiles as a chunk's of their rows do.
void decodeStepsRoundNoActivations() {
  const Projection af4(5120, 17408,
                       BlockWeights{{QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 17408, {}, {}, {})}});
  MoeShape shape{2048, 128, 8, 768};
  shape.int8Experts = true;
  const UnitFormats rotated{.registerTakes = false, .weightBits16 = 34, .decodeInt8Takes = true};
  for (uint32_t family : {10U, 11U}) {
    const ExecutionPlans plans(device(family), Int8Activations::On), bf16(device(family), Int8Activations::Off);
    for (const uint32_t rows : {65U, 96U, 128U, 192U}) {
      for (const auto epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
        require(plans.linear().plan(af4, rows, epilogue).configuration().tile == LinearTile::GgufPrefillInt8 &&
                    plans.decodeLinear().plan(af4, rows, epilogue).configuration() ==
                        bf16.linear().plan(af4, rows, epilogue).configuration(),
                "a decode step's projection took the int8 prefill tile, or a chunk's did not");
      require(plans.moe(shape, kRouterFormat, rows, StepKind::Prefill).configuration().int8Passes == (rows >= 96) &&
                  !plans.moe(shape, kRouterFormat, rows, StepKind::Decode).configuration().int8Passes,
              "a decode step's MoE plan took the int8 passes, or a chunk's did not");
    }
    bool decodeInt8 = false;
    for (const uint32_t rows : {16U, 32U}) {
      const LinearWorkload w{{6144, 5120}, rows};
      const LinearConfig step =
          selectProjection(plans.calibration(), Int8Activations::On, StepKind::Decode, w, rotated);
      require(step == selectProjection(plans.calibration(), Int8Activations::On, StepKind::Prefill, w, rotated),
              "a rotated PQ2_0 unit's decode plan departed from a chunk's of its rows");
      decodeInt8 |= step.decodeInt8;
    }
    require(decodeInt8, "a rotated PQ2_0 unit's decode plans took no int8 decode tile");
  }
}

// MoE plans' expert tiles on every GPU: 32-row ones, the matrix tile's, on
// Apple10 and Apple11; on Apple9 8-row tiles while a step's routes average at
// most one row per expert, as a decode step's of up to four lanes do, and
// 32-row tiles past that.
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
    // Prefill chunks take the same tiles. The router's float tile follows
    // selectFloatPlan and the router's format (32 assumed cores: the neural
    // accelerator from 321 rows of BF16 values, 449 of F32 values and 705 of
    // a quantized format's rows, never on Apple9).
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
  // Every GPU runs a prefill chunk's expert passes on 32-row tiles, those of a
  // target of oQh experts (MoeShape::trellisExperts), which keep the staged
  // passes, too, and the prefill bound holds the plans of each.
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
  // Flint's routing (a sigmoid router's top 6 of 256 experts and two ungated
  // shared slices) has no 16-row passes, and a plan of it on them throws, as
  // one of any routing but one shared slice's.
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

// A dense decode lane of two tiles takes a history split per the device's
// pages per split (KernelCalibration.hpp): one per 64 pages on Apple9 GPUs of
// 10 cores or fewer, one per 32 elsewhere, 16 to 32 a tile. Qwen3.6-35B-A3B's
// attention: a 16-row lane after 24K tokens (769 pages) and 32K (1025).
void laneSplitsFollowTheDeviceRow() {
  const kv::Layout layout{1, 2, 256};
  struct Expected final {
    uint32_t rows, history, small, other;
  };
  for (const auto [rows, history, small, other] : {Expected{16, 24576, 16, 24}, Expected{16, 32768, 16, 32}})
    for (const auto [family, cores] : {std::pair{9U, 10U}, {9U, 1U}, {9U, 11U}, {9U, 40U}, {9U, 60U}, {9U, 80U},
                                       {10U, 12U}, {10U, 32U}, {10U, 64U}, {10U, 80U}}) {
      DeviceCapabilities capabilities = device(family);
      capabilities.gpuCoreCount = cores;
      const ExecutionPlans plans(capabilities, Int8Activations::On);
      const std::array sequence{sequenceOf(history, rows)};
      const uint32_t splits =
          plans.attention(sequence, 16, layout, plans.sequenceAttentionWorkspace(16, layout), StepKind::Decode)
              .sequences()[0]
              .splits;
      require(splits == (family == 9 && cores <= 10 ? small : other),
              "a 16-row lane's attention plan of family " + std::to_string(family) + ", " + std::to_string(cores) +
                  " cores took " + std::to_string(splits) + " splits");
    }
}

// A device that reports no core count gets the plans of kAssumedGpuCores
// cores, Linear and MoE alike.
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

// A GPU core count its family does not list reads at the rate a core of the
// count listed nearest below it times its cores, no faster than the count
// listed nearest above (DeviceCapabilities::classMemoryBytesPerSecond): the
// listed counts keep their rates, every other count of each family has a
// rate, never less than a smaller count's, and a device that reports no
// count has none. A 64-core M5 Ultra reads twice the 32-core M5 Max, so the
// matrix tile splits a 2048 x 2048 Q4_K projection of 8 rows, whose 64
// threadgroups keep 295 KB in flight against the 541 KB of 600 ns of that
// rate, in two, where without a rate it ran unsplit.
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
                            {{2048, 2048}, 8}, {.formatClass = FormatClass::FourBitsOrMore, .weightBits16 = 72});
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
  // Lanes after 31, 32 and 32,769 tokens read 2, 2 and 1,025 pages, the last
  // at up to 65 splits.
  const auto exact = plans.attention(lanesAfter(histories), 24, attentionShapes[0].layout,
                                     plans.stepAttentionWorkspace(24, attentionShapes[0].layout, 3), StepKind::Decode);
  require(exact.sequences().size() == 3 && exact.stepSplits() && exact.stepSplits()->pages[0] == 2 &&
              exact.stepSplits()->pages[1] == 2 && exact.stepSplits()->pages[2] == 1025 &&
              exact.stepSplits()->most_splits[0] == 32 && exact.stepSplits()->most_splits[2] == 65,
          "a decode step's plan did not resolve one history per lane");
  require(verify.partialsBytes ==
                  uint64_t{8} * kv::kAttentionMaximumSplits * 24 * 256 * 4 &&
              verify.statisticsBytes ==
                  uint64_t{8} * kv::kAttentionMaximumSplits * 24 * 2 * 4,
          "a decode lane's workspace does not cover the maximum split count");
  // A four-lane decode step's, of up to 64 rows, on the matrix tile: 274 tiles
  // at 64 rows (16 full tiles' routes, a partial tile for each of 256 experts,
  // and two of the shared expert's). Its passes read the step's rows in place,
  // so the grouped input holds the router's fp32 scores alone; the intermediate
  // holds the 576 routes' rows and the 31 more a staged tile's last matmul may
  // read. Its tile count holds the chained passes' counters of those 274 tiles,
  // 33 words each (a word for a tile's gate/up arrivals and one a down column
  // tile).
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
  // Grouped queries per lane plus eight heads x four splits of 32 x 130 fp32
  // attention partials behind them.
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
            "the attention workspace holds no sequence's splits", "an attention plan without a workspace was accepted");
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

// A draft's gate and up, af4g64 planes (DraftCheckpoint), run as one pair
// over its block's rows, 8 a lane, on the tile their format takes, which the
// shape gateUpWorkspace sizes by does not name. Where the pair runs two
// passes, its gate pass writes the rows its tile stores: 16 at one lane's 8 on
// the matrix tile's 16-row fragment, which Inkling-2-Mini's draft takes on an
// M5 of 10 GPU cores (on the staged tile's 16-row lane a start at one lane
// threw "projection gate scratch buffer holds 114688 bytes, needs 221184").
void draftGateUpScratch() {
  // Inkling-2-Mini's, Qwen3.6-35B-A3B's and Flint's, Qwen3.8-27B's,
  // Qwen3.8-Flash-Next's and Ornith's.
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
          // No more than the staged tile of the lanes' rows, 16 at the fewest, where they pair (past one row group
          // a pair runs two plans of the device's tiles), or past the matrix tile's row group the prefill tile's.
          const uint32_t most = lanes * SPLASH_DRAFT_QUERY_ROWS;
          require(most > kMaximumDecodeTileRows ||
                      bound == uint64_t{family != 9 && most > kMatrixGroupRows ? prefillStorageRows(most)
                                                                               : stagedStorageRows(most, true)} *
                                   matrix.outputSize * 2,
                  "the gate/up workspace is not its tile's rows of a draft's lanes");
          for (const uint32_t step : checkedLanes(lanes)) {
            const uint32_t rows = step * SPLASH_DRAFT_QUERY_ROWS;
            // A pair on the decode tiles, past them the gate pass, which writes the gate scratch's rows, and the
            // up-with-gate pass, which reads them (Linear::addGateUp).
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

// The start's precision line (activationsDescription) names, of each family
// the goldens know on Apple9, Apple10 and Apple11 rows, only what its plans
// select: no projection path before a plan took one; the prefill clause once
// its attention input's 2048-row chunk took the int8 prefill tile in af4g64,
// as Apple10 and Apple11 do; INT8 queries where its own attention, paged or
// relative over its pages, scores them in a chunk of 8 or 64 rows after
// 128K tokens: never for a block-sparse target, nor over BF16 pages, nor on
// Apple9. Off, it is bf16. A rotated PQ2_0 unit's decode tiles need its sign
// buffer: linear-plan's rotatedPrecisionClause checks theirs.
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
      // Each attention layer's variant, where they attend through paged
      // attention (QwenTargetGeometry::attentionVariant).
      std::vector<AttentionVariant> paged;
      for (uint32_t a = 0; relative.empty() && a < model.kvLayout().attentionLayers; ++a) {
        const AttentionVariant v{.rotated = a >= 64 || !(model.unrotatedLayers >> a & 1),
                                 .windowTokens = model.kvLayout().windowed(a) ? model.kvLayout().windowTokens : 0};
        if (std::find(paged.begin(), paged.end(), v) == paged.end()) paged.push_back(v);
      }
      for (const kv::FormatFacts &facts : kv::kFormatFacts) {
        if (!(model.kvFormats & kv::formatBit(facts.format))) continue;
        const kv::Format format = facts.format;
        kv::Layout layout = model.kvLayout();
        layout.format = format;
        const ExecutionPlans plans(gpu, Int8Activations::On), off(gpu, Int8Activations::Off);
        // What the target's own attention plans select at the context's end;
        // a layout no kernel attends over in this format is no target's.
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
        const std::string before = plans.activationsDescription(layout, model.attentionQueryHeads, context, paged, relative);
        require(!names(before, "prefill chunks") && !names(before, "PQ2_0") &&
                    names(before, "attention queries") == queries &&
                    names(before, "PV8") == (queries && PagedAttention::glimmerInt8PV(layout)) &&
                    (queries || before == "auto, bf16 throughout for this model on this GPU") &&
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

// A decode step whose lanes are one part a KV head stores their K/V in the
// attention's own dispatch, plainly, and reads it there, which is right only
// while no threadgroup reads a page that another one writes: a GPU of two dies
// may hand it the page as it was, and no GPU of one die shows that. By the
// kernel's own functions (metal/abi/RelativeAttention.h), over lanes of uneven
// rows whose histories end anywhere in a page, at the splits every device's law
// takes and at each count forced: every row is stored once, on a page that the
// threadgroup storing it alone reads. And whatever its histories, a step runs
// one of the two kernels that a start creates of any (CommandGraph::alternate).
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
          // By KV head and page the threadgroups that store rows there and
          // those that read it, and by KV head and row the times it is stored.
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

// A prompt chunk's parts and relative attention's INT8 queries are compiled for
// the quads layout alone (MatmulLanes): a row of Apple9's pairs given the parts'
// costs, or asking for INT8 queries, is refused rather than planned, which would
// permute their products' rows and columns; the same rows of quads plan them.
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

} // namespace

int main() {
  try {
    baselinePlans();
    int8ActivationsSetting();
    q4kPrefillPlans();
    glimmerFormatPlans();
    glimmerLossyPlans();
    qwenInt8Plans();
    precisionLineNamesWhatThePlansSelect();
    draftPlans();
    ggufMoePlans();
    decodeStepsRoundNoActivations();
    unknownCoreCount();
    memoryRates();
    laneSplitsFollowTheDeviceRow();
    workspaceBounds();
    draftGateUpScratch();
    invalidLookupsAndContextEdges();
    relativeStepsStoreOnPagesOfTheirOwn();
    quadsKernelsRefuseOtherLanes();
    std::cout << "PASS execution plans: device policies, int8 activations on and off, the draft's bf16 prefill, "
                 "device MoE tiles, memory rates, B1-B4 and prefill workspace bounds (CPU only)\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL execution plans: " << error.what() << '\n';
    return 1;
  }
}
