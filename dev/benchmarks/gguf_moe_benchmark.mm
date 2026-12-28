// GPU time of one sparse MoE layer through ops::MoE, medians a layer; main prints the modes and shapes. A command's
// layers share one set of weights larger than the system cache.
#include "../tests/engine/MoeStep.hpp"
#include "../tests/engine/MoeFixture.hpp"
#include "DispatchReplay.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/GgufRepack.h"
#include "metal/abi/MoE.h"
#include "model/ExpertStore.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::BlockMoeWeights;
using splash::ops::MoE;
using splash::ops::MoeBuffers;
using splash::ops::MoeScratchField;
using splash::ops::kMoeScratchFields;
using splash::ops::MoePlan;
using splash::ops::MoeShape;
using splash::ops::QuantizedSegment;
using namespace gguf_reference;
using moe_fixture::bf16;
using moe_fixture::bfloatBuffer;
using moe_fixture::floatSegment;
using moe_fixture::planeSegment;
using moe_fixture::upload;
using moe_fixture::zeros;

constexpr uint32_t kDecodeLayers = 16, kPrefillLayers = 2, kLaneRows = 8, kPoolTopK = 3;
constexpr uint32_t kPrefillRows[] = {64, 128, 256, 512, 1024, 2048};

void allocate(MetalBackend &backend, MoeBuffers &m, const MoePlan &plan) {
  const auto &w = plan.workspace();
  for (const MoeScratchField &field : kMoeScratchFields)
    m.scratch.*field.buffer = zeros(backend, w.*field.bytes, "moe-scratch");
}

// The median GPU seconds of a command, after a run that warms its pipelines.
double medianSeconds(MetalBackend &backend, std::span<const splash::metal::ComputeDispatch> dispatches,
                     uint32_t rounds) {
  const auto run = [&] { return backend.submitCommandAsync(dispatches).wait().gpuSeconds; };
  static_cast<void>(run());
  std::vector<double> samples;
  do samples.push_back(run());
  while (samples.size() < rounds);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

// The distinct routed experts of a layer's rows, whose ids hold every shared slice too.
uint32_t distinctExperts(const MoeBuffers &b, const MoeShape &shape, uint32_t rows) {
  const auto *ids = static_cast<const uint32_t *>(b.scratch.selectedExperts.contents());
  return uint32_t(std::set<uint32_t>(ids, ids + uint64_t{rows} * shape.routesPerToken()).size()) - shape.sharedSlices;
}

enum class Routing { Random, Pooled };

int timing(MetalBackend &backend, MoeShape shape, uint32_t rounds, bool int8, Fmt gateUpFormat, Fmt downFormat,
           Fmt sharedFormat, bool tiles, bool chained) {
  const uint32_t H = shape.hiddenSize, I = shape.expertIntermediateSize, E = shape.experts,
                 topK = shape.expertsPerToken;
  std::mt19937 local(9);
  // Weights at a model's magnitudes, as the tests draw them: eight tensors' in turn.
  const auto planes = [&](Fmt f, uint32_t tensors, uint32_t rows, uint32_t k) {
    if (!tensors) return QuantizedSegment{};
    const uint32_t drawn = std::min(tensors, 8u);
    Packed packed = repack(f, makeNative(f, drawn * rows, k, local), drawn * rows, k, nullptr);
    for (std::vector<uint8_t> *plane : {&packed.w0, &packed.w1, &packed.meta}) {
      const uint64_t bytes = plane->size() / drawn;
      plane->resize(bytes * tensors);
      for (uint64_t at = bytes * drawn; at < plane->size(); at += bytes)
        std::memcpy(plane->data() + at, plane->data() + at - bytes * drawn, bytes);
    }
    return planeSegment(backend, f, packed, tensors * rows, k);
  };
  const uint32_t R = shape.routerInputs();
  std::vector<float> router(uint64_t{E} * R, 0.0f), sharedGate(H, 0.0f);
  for (uint32_t e = 0; e < E; ++e) router[uint64_t{e} * R + e] = 4.0f;
  // Wide routers load as BF16, whose bits these values have too.
  const std::vector<__bf16> halves(router.begin(), router.end());
  const QuantizedSegment routerSegment =
      R == H ? floatSegment(backend, router, E, R)
             : QuantizedSegment::rows(GGUF_FMT_BF16, E, R, upload(backend, halves.data(), halves.size() * 2, "router"));
  // An ungated block has no scalar gate.
  const QuantizedSegment sharedGateSegment =
      shape.sharedGate ? floatSegment(backend, sharedGate, 1, H) : QuantizedSegment{};
  const std::vector<float> scales(3 * E, 1.0f);
  BlockMoeWeights gguf{routerSegment, sharedGateSegment,
                       {},
                       {planes(gateUpFormat, E, I, H), planes(sharedFormat, shape.sharedSlices, I, H)},
                       {planes(downFormat, E, H, I), planes(sharedFormat, shape.sharedSlices, H, I)},
                       upload(backend, scales.data(), scales.size() * sizeof(float), "moe-expert-scales"),
                       splash::model::residentExpertSlots(backend, E), E};
  if (shape.gated())
    gguf.gate = {planes(gateUpFormat, E, I, H), planes(sharedFormat, shape.sharedSlices, I, H)};
  if (shape.selectionBias) gguf.selectionBias = zeros(backend, uint64_t{E} * sizeof(float), "moe-selection-bias");
  gguf.chunks = splash::ops::residentExpertChunks(gguf);
  const std::array<const BlockMoeWeights *, 1> blocks{&gguf};
  const uint32_t routerFormat = splash::ops::moeRouterFormat(blocks);
  // As a target's (QwenTargetGeometry::finish), but the int8 mode alone runs int8 passes.
  shape.gridLookupExperts = splash::ops::moeGridLookupExperts(blocks);
  // Expert e scores 4 x[e]: a row's routes lie at 1 - 0.05 rank, the others below 0.05.
  const auto input = [&](uint32_t rows, Routing routing, uint32_t laneRows) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(uint64_t{rows} * R);
    std::vector<uint32_t> experts(E);
    std::iota(experts.begin(), experts.end(), 0u);
    const uint32_t pool = routing == Routing::Pooled ? std::min(kPoolTopK * topK, E) : E;
    for (uint32_t r = 0; r < rows; ++r) {
      if (routing == Routing::Random || r % laneRows == 0) std::shuffle(experts.begin(), experts.end(), local);
      std::vector<uint32_t> candidates(experts.begin(), experts.begin() + pool);
      std::shuffle(candidates.begin(), candidates.end(), local);
      for (uint32_t k = 0; k < R; ++k) x[uint64_t{r} * R + k] = bf16(k < E ? 0.05f * unit(local) : unit(local));
      for (uint32_t rank = 0; rank < topK; ++rank) x[uint64_t{r} * R + candidates[rank]] = bf16(1.0f - 0.05f * rank);
    }
    return x;
  };
  // Layers of one plan in one command, each of its own routes.
  struct Layers {
    std::vector<MoeBuffers> buffers;
    CommandGraph graph;
  };
  const auto layers = [&](const MoePlan &plan, Routing routing, uint32_t laneRows = kLaneRows) {
    Layers l;
    l.buffers.resize(plan.rows() <= (tiles || chained ? 8 : 4) * kLaneRows ? kDecodeLayers : kPrefillLayers);
    for (MoeBuffers &b : l.buffers) {
      // A narrow step's passes read past its rows (MoePlan::inputRows).
      b.input = bfloatBuffer(backend, input(plan.inputRows(), routing, laneRows), "input");
      if (R != H) {
        b.routerInput = b.input;
        b.input = bfloatBuffer(backend, moe_fixture::activations(uint64_t{plan.rows()} * H, local), "input");
      }
      b.residual = zeros(backend, uint64_t{plan.rows()} * H * 2, "residual");
      b.output = zeros(backend, uint64_t{plan.rows()} * H * 2, "output");
      allocate(backend, b, plan);
      splash::test::addMoeStep(l.graph, b, gguf, plan);
    }
    return l;
  };
  const auto time = [&](const Layers &l) {
    return medianSeconds(backend, l.graph.dispatches(), rounds) * 1e3 / l.buffers.size();
  };
  const auto columnShare = [&](const Layers &l) {
    uint64_t tiles = 0, column = 0;
    for (const MoeBuffers &b : l.buffers) {
      const uint32_t count = *static_cast<const uint32_t *>(b.scratch.tileCount.contents());
      const auto *descriptors = static_cast<const MoeTileDescriptor *>(b.scratch.tileDescriptors.contents());
      tiles += count;
      for (uint32_t t = 0; t < count; ++t)
        column += moe_column_tile(descriptors, t);
    }
    return 100.0 * column / tiles;
  };
  const splash::ops::ExecutionPlans plans(backend.capabilities(), splash::ops::Int8Activations::On);
  printf("%s, GPU family %u, %u cores: MoE %ux%u, %u experts, top %u, %s router, %u shared slice(s)%s, %s/%s/%s, "
         "median GPU ms per layer of %u rounds\n",
         backend.capabilities().deviceName.c_str(), backend.capabilities().appleGpuFamily,
         backend.capabilities().gpuCoreCount, H, I, E, topK,
         shape.router == splash::ops::MoeRouter::Softmax ? "softmax" : "sigmoid", shape.sharedSlices,
         shape.sharedGate ? " gated" : "", fmtName(gateUpFormat), fmtName(downFormat), fmtName(sharedFormat), rounds);
  if (chained) {
    // The device's passes apart, and chained; an ungated block's down pass whole, and parted.
    const auto planOf = [&](uint32_t rows, bool chain) {
      splash::ops::MoeConfig config =
          plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode).configuration();
      (shape.gated() ? config.chainedPasses : config.partedDown) = chain;
      return MoE::plan(shape, rows, config);
    };
    static_cast<void>(time(layers(plans.moe(shape, routerFormat, 2048, splash::ops::StepKind::Prefill), Routing::Random)));
    printf("  rows | routing | tiles | apart us | chained us | chained - apart us a layer | x40 ms | plan\n");
    for (const uint32_t rows : {1u, 2u, 3u, 5u, 8u, 12u, 16u, 24u, 32u, 48u, 64u})
      for (const Routing routing : {Routing::Pooled, Routing::Random}) {
        if (!shape.gated() && rows > MOE_PARTED_DOWN_ROWS) return 0;
        // Both plans take the same rows and routes, or each round would repeat a fixed difference in work.
        const auto seed = local;
        const Layers apart = layers(planOf(rows, false), routing, 16);
        local = seed;
        const Layers chain = layers(planOf(rows, true), routing, 16);
        std::array<std::vector<double>, 2> us;
        std::vector<double> differences;
        for (uint32_t round = 0; round < rounds + 1; ++round) {
          std::array<double, 2> sample{};
          for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t v = (round + k) % 2;
            sample[v] = backend.submitCommandAsync((v ? chain : apart).graph.dispatches()).wait().gpuSeconds * 1e6 /
                        apart.buffers.size();
          }
          if (!round) continue;   // the first round warms the pipelines
          us[0].push_back(sample[0]);
          us[1].push_back(sample[1]);
          differences.push_back(sample[1] - sample[0]);
        }
        for (std::vector<double> &v : us) std::sort(v.begin(), v.end());
        // The live tiles the layers' groupings wrote.
        double live = 0.0;
        for (const MoeBuffers &b : apart.buffers)
          live += *static_cast<const uint32_t *>(b.scratch.tileCount.contents());
        live /= apart.buffers.size();
        double mean = 0.0, variance = 0.0;
        for (const double d : differences) mean += d / differences.size();
        for (const double d : differences) variance += (d - mean) * (d - mean) / (differences.size() - 1);
        const double se = std::sqrt(variance / differences.size());
        printf("  %4u | %s | %5.1f | %7.2f | %7.2f | %+6.2f +- %4.2f | %+6.3f +- %5.3f | %s\n", rows,
               routing == Routing::Random ? "random" : "pooled", live, us[0][us[0].size() / 2],
               us[1][us[1].size() / 2], mean, se, mean * 40 / 1e3, se * 40 / 1e3,
               plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode).configuration().chainedPasses
                   ? "chained"
                   : "apart");
      }
    return 0;
  }
  // A step's routes over its distinct experts.
  const auto rowsPerExpert = [&](const Layers &l, uint32_t rows) {
    double sum = 0.0;
    for (const MoeBuffers &b : l.buffers) sum += double(rows) * topK / distinctExperts(b, shape, rows);
    return sum / l.buffers.size();
  };
  if (tiles) {
    const auto tiled = [&](uint32_t rows, splash::ops::MoeExpertTile tile, bool matrix = false,
                           uint8_t downColumnTiles = 1) {
      splash::ops::MoeConfig config = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration();
      config.expertTile = tile;
      config.matrixTile = matrix;
      config.chainedPasses = false;
      config.downColumnTiles = downColumnTiles;
      return MoE::plan(shape, rows, config);
    };
    // Warms the clocks.
    static_cast<void>(time(layers(plans.moe(shape, routerFormat, 2048, splash::ops::StepKind::Prefill), Routing::Random)));
    printf("  rows | routing | rows per routed expert | M8 ms | M32 ms | M32/M8 | plan's tile\n");
    for (const uint32_t rows : {8u, 16u, 24u, 32u, 40u, 48u, 56u, 64u, 96u, 128u, 192u, 256u, 512u})
      for (const Routing routing : {Routing::Random, Routing::Pooled}) {
        const Layers m8 = layers(tiled(rows, splash::ops::MoeExpertTile::M8), routing, 16);
        const Layers m32 = layers(tiled(rows, splash::ops::MoeExpertTile::M32), routing, 16);
        const double eight = time(m8), thirtyTwo = time(m32);
        printf("  %4u | %s | %5.2f | %.4f | %.4f | %.3f | M%u\n", rows,
               routing == Routing::Random ? "random" : "pooled", rowsPerExpert(m8, rows), eight, thirtyTwo,
               thirtyTwo / eight, uint32_t(plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration().expertTile));
      }
    // Apple9 has no matrix tile.
    const bool matrixTile =
        splash::ops::KernelCalibration::of(backend.capabilities()).matmulLanes == splash::ops::MatmulLanes::Quads;
    printf("  rows | routes per expert | M32 ms%s | plan's tile\n",
           matrixTile ? " | matrix ms | matrix/M32 | matrix, wide down ms | /M32" : "");
    for (const uint32_t rows : {64u, 128u, 256u, 512u, 768u, 1024u, 1536u, 2048u}) {
      std::vector<Layers> runs;
      runs.push_back(layers(tiled(rows, splash::ops::MoeExpertTile::M32), Routing::Random));
      if (matrixTile)
        for (const uint8_t down : {uint8_t{1}, splash::ops::kMoeDownColumnTiles})
          runs.push_back(layers(tiled(rows, splash::ops::MoeExpertTile::M32, true, down), Routing::Random));
      std::vector<double> ms(runs.size());
      for (size_t i = 0; i < runs.size(); ++i) ms[i] = time(runs[i]);
      for (size_t i = runs.size(); i-- > 0;) ms[i] = (ms[i] + time(runs[i])) / 2;
      printf("  %4u | %6.2f | %.4f", rows, double(rows) * topK / E, ms[0]);
      for (size_t i = 1; i < runs.size(); ++i) printf(" | %.4f | %.3f", ms[i], ms[i] / ms[0]);
      const splash::ops::MoeConfig plan =
          plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration();
      printf(" | M%u%s%s\n", uint32_t(plan.expertTile), plan.matrixTile ? " matrix" : "",
             plan.downColumnTiles > 1 ? ", wide down" : "");
    }
    return 0;
  }
  // Every dispatch replayed as its own command.
  const auto replayed = [&](const char *label, const MoePlan &plan) {
    const Layers l = layers(plan, Routing::Random);
    std::map<std::string, double> spent;
    for (uint32_t i = 0; i < rounds; ++i)
      for (const auto &[name, seconds] : splash::benchmark::replayDispatches(backend, l.graph.dispatches()))
        spent[name] += seconds * 1e3 / (rounds * l.buffers.size());
    printf("  %s:", label);
    for (const auto &[name, ms] : spent) printf(" %s %.4f", name.c_str(), ms);
    printf("\n");
  };
  if (int8) {
    const auto passes = [&](uint32_t rows, bool on) {
      splash::ops::MoeConfig config = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration();
      config.int8Passes = on;
      if (on) config.chainedPasses = false;
      return MoE::plan(shape, rows, config);
    };
    MoeShape int8Shape = shape;
    int8Shape.int8Routes = splash::ops::moeInt8Routes(blocks);
    static_cast<void>(time(layers(passes(2048, false), Routing::Random)));
    printf("  rows | routes per expert | rows per routed expert | bf16 ms | int8 ms | int8/bf16 | bf16 tile | plan\n");
    for (const uint32_t rows : {64u, 96u, 128u, 160u, 192u, 256u, 320u, 384u, 512u, 768u, 1024u, 2048u, 4096u}) {
      const Layers staged = layers(passes(rows, false), Routing::Random);
      const Layers quantized = layers(passes(rows, true), Routing::Random);
      const double a = time(staged), b = time(quantized), a2 = time(staged), b2 = time(quantized);
      const double before = (a + a2) / 2, after = (b + b2) / 2;
      const splash::ops::MoeConfig bf16 = passes(rows, false).configuration();
      printf("  %4u | %5.2f | %6.2f | %.4f | %.4f | %.3f | M%u%s | %s\n", rows, double(rows) * topK / E,
             rowsPerExpert(staged, rows), before, after, after / before, uint32_t(bf16.expertTile), bf16.matrixTile ? " matrix" : "",
             plans.moe(int8Shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration().int8Passes ? "int8" : "bf16");
    }
    for (const bool on : {false, true}) replayed(on ? "int8 2048" : "bf16 2048", passes(2048, on));
    return 0;
  }
  // The operations of the routed and shared products a second, in percent of the bf16 peak.
  const double firstMatrices = shape.gated() ? 2.0 : 1.0,
               peak = double(plans.calibration().projection.operationsPerSecond) * backend.capabilities().gpuCoreCount;
  const auto utilization = [&](uint32_t rows, double ms) {
    return 2e2 * rows * shape.routesPerToken() * (firstMatrices + 1) * I * H / (ms * 1e-3) / peak;
  };
  // Prefill first: it also brings the GPU clocks up for the short decode layers.
  for (const uint32_t rows : kPrefillRows) {
    const double ms =
        time(layers(plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill), Routing::Random));
    printf("  prefill chunk of %4u rows: %.4f, %2.0f%% of the bf16 peak\n", rows, ms, utilization(rows, ms));
  }
  // Each distinct routed expert's matrices and the shared slices.
  const auto expertBytesOf = [&](Fmt first, Fmt down) {
    return firstMatrices * I * rowBytes(first, H) + double(H) * rowBytes(down, I);
  };
  const double expertBytes = expertBytesOf(gateUpFormat, downFormat),
               sharedBytes = shape.sharedSlices * expertBytesOf(sharedFormat, sharedFormat);
  const auto streamedBytes = [&](const Layers &l, uint32_t rows) {
    double sum = 0.0;
    for (const MoeBuffers &b : l.buffers) sum += distinctExperts(b, shape, rows) * expertBytes + sharedBytes;
    return sum / l.buffers.size();
  };
  // After the layers ran whole, which left their tiles grouped.
  const auto passesTime = [&](const Layers &l) {
    std::vector<splash::metal::ComputeDispatch> passes;
    for (const splash::metal::ComputeDispatch &dispatch : l.graph.dispatches())
      if (dispatch.pipelineName.rfind("moe_expert_", 0) == 0) passes.push_back(dispatch);
    return medianSeconds(backend, passes, rounds) * 1e3 / l.buffers.size();
  };
  for (const uint32_t rows : {1u, 2u, 4u, 8u, 16u, 24u, 32u}) {
    printf("  decode %2u rows:", rows);
    for (const Routing routing : {Routing::Random, Routing::Pooled}) {
      const Layers l = layers(plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode), routing);
      const double ms = time(l), passes = passesTime(l), bytes = streamedBytes(l, rows);
      printf(" | %s %.4f (%2.0f%% column, %3.0f GB/s; passes %.4f, %3.0f GB/s)",
             routing == Routing::Random ? "random" : "pooled", ms, columnShare(l), bytes / (ms * 1e6), passes,
             bytes / (passes * 1e6));
    }
    printf("\n");
  }
  replayed("prefill 2048", plans.moe(shape, routerFormat, 2048, splash::ops::StepKind::Prefill));
  for (const uint32_t rows : {1u, 2u, kLaneRows, 4 * kLaneRows})
    replayed(("decode " + std::to_string(rows)).c_str(),
             plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode));
  return 0;
}

// moe_expert_load into slot planes and gguf_repack into an image.
int repackTiming(MetalBackend &backend, uint32_t rounds) {
  struct Case {
    const char *shape;
    Fmt gateUp, down;
    uint32_t hidden, intermediate;
  };
  std::vector<Case> cases;
  for (const char *name : {"q4k", "q5k", "q6k", "q80", "q20", "iq2xxs", "iq1s", "iq1m", "af4g64"})
    cases.push_back({"35b", fmtNamed(name), fmtNamed(name), 2048, 512});
  cases.push_back({"35b", Q4K, Q5K, 2048, 512});
  cases.push_back({"flash-next", Q20, Q20, 2560, 640});
  cases.push_back({"ungated", IQ3S, IQ3XXS, 768, 4096});
  cases.push_back({"ungated", IQ2S, IQ2XS, 768, 4096});
  constexpr uint32_t kNativeExperts = 8, kJobs[] = {1, 2, 4, 8, 32};
  constexpr uint64_t kPlace = 16384;
  const auto pad = [&](uint64_t bytes) { return (bytes + 2 * kPlace - 1) / kPlace * kPlace; };
  printf("%s, GPU family %u, %u cores: expert repack, median GPU ms per dispatch of %u rounds, native GB/s\n",
         backend.capabilities().deviceName.c_str(), backend.capabilities().appleGpuFamily,
         backend.capabilities().gpuCoreCount, rounds);
  std::mt19937 local(11);
  bool same = true;
  for (const Case &c : cases) {
    const std::array<Fmt, 3> formats{c.gateUp, c.gateUp, c.down};
    const std::array<uint32_t, 3> rows{c.intermediate, c.intermediate, c.hidden},
        columns{c.hidden, c.hidden, c.intermediate};
    std::array<std::vector<std::vector<uint8_t>>, 3> native;
    std::array<std::vector<Packed>, 3> planes;
    // One staged plane a projection, its native rows.
    MoeExpertLoadParams params{};
    params.source_planes = 1;
    uint64_t expertBytes = 0;
    for (uint32_t z = 0; z < 3; ++z) {
      const QuantFormat &f = kQuantFormats[formats[z]];
      const uint32_t G = columns[z] / 32;
      for (uint32_t e = 0; e < kNativeExperts; ++e) {
        native[z].push_back(makeNative(formats[z], rows[z], columns[z], local));
        planes[z].push_back(repack(formats[z], native[z].back(), rows[z], columns[z], nullptr));
      }
      // Without stored planes (MoeExpertLoadProjection::stored_bytes).
      params.projections[z] = {uint32_t(formats[z]),
                               rows[z],
                               columns[z],
                               rowBytes(formats[z], columns[z]),
                               {0, 0, 0},
                               0,
                               {uint64_t{rows[z]} * G * f.plane0_bytes, uint64_t{rows[z]} * G * f.plane1_bytes,
                                uint64_t{rows[z]} * (G / f.meta_groups) * f.meta_bytes}};
      expertBytes += native[z][0].size();
    }
    printf("%s %s/%s/%s, %.2f MB an expert\n", c.shape, fmtName(formats[0]), fmtName(formats[1]),
           fmtName(formats[2]), expertBytes / 1e6);
    for (const uint32_t jobs : kJobs) {
      const uint32_t layers = std::max(2u, 32 / jobs), slots = layers * jobs;
      // Staging places of a page past their rows, and the slots of one chunk.
      std::array<uint64_t, 3> place{};
      uint64_t stagingBytes = 0;
      for (uint32_t z = 0; z < 3; ++z) stagingBytes += uint64_t{slots} * (place[z] = pad(native[z][0].size()));
      MetalBuffer staging = backend.allocateBuffer(stagingBytes, BufferStorage::Shared, "repack-staging");
      auto chunk = std::make_shared<std::vector<MetalBuffer>>();
      std::array<MetalBuffer, 3> w0, w1, meta;
      for (uint32_t z = 0; z < 3; ++z) {
        w0[z] = zeros(backend, slots * params.projections[z].slot_bytes[0], "repack-plane0");
        if (params.projections[z].slot_bytes[1])
          w1[z] = zeros(backend, slots * params.projections[z].slot_bytes[1], "repack-plane1");
        meta[z] = zeros(backend, slots * params.projections[z].slot_bytes[2], "repack-meta");
        chunk->insert(chunk->end(), {w0[z], w1[z] ? w1[z] : meta[z], meta[z]});
      }
      MoeExpertLoadParams load = params;
      load.floor_slots = load.chunk_slots = slots;
      // Layer l's job j takes slot l * jobs + j and native expert (l * jobs + j) % kNativeExperts.
      uint64_t at = 0;
      std::vector<uint64_t> sources(uint64_t{slots} * 3);
      for (uint32_t z = 0; z < 3; ++z)
        for (uint32_t s = 0; s < slots; ++s, at += place[z]) {
          const std::vector<uint8_t> &rowsOf = native[z][s % kNativeExperts];
          std::memcpy(static_cast<uint8_t *>(staging.contents()) + at, rowsOf.data(), rowsOf.size());
          sources[uint64_t{s} * 3 + z] = at;
        }
      CommandGraph graph;
      for (uint32_t l = 0; l < layers; ++l) {
        std::vector<uint32_t> ids(jobs);
        std::iota(ids.begin(), ids.end(), l * jobs);
        graph.add("moe_expert_load",
                  {staging, upload(backend, ids.data(), ids.size() * 4, "repack-slots"),
                   upload(backend, sources.data() + uint64_t{l} * jobs * 3, jobs * 3 * 8, "repack-sources")},
                  load, {MoE::expertLoadGroups(params), jobs, 3}, {MOE_EXPERT_LOAD_THREADS, 1, 1});
        graph.addresses(chunk, true);
      }
      // Every slot's planes against the reference repack.
      for (uint32_t z = 0; z < 3; ++z)
        for (const MetalBuffer *buffer : {&w0[z], &w1[z], &meta[z]})
          if (*buffer) std::memset(buffer->contents(), 0xA5, buffer->sizeBytes());
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const bool ok = [&] {
        for (uint32_t z = 0; z < 3; ++z)
          for (uint32_t s = 0; s < slots; ++s) {
            const Packed &want = planes[z][s % kNativeExperts];
            const auto &bytes = params.projections[z].slot_bytes;
            if (std::memcmp(static_cast<const uint8_t *>(w0[z].contents()) + s * bytes[0], want.w0.data(),
                            bytes[0]) ||
                (bytes[1] && std::memcmp(static_cast<const uint8_t *>(w1[z].contents()) + s * bytes[1],
                                         want.w1.data(), bytes[1])) ||
                std::memcmp(static_cast<const uint8_t *>(meta[z].contents()) + s * bytes[2], want.meta.data(),
                            bytes[2]))
              return false;
          }
        return true;
      }();
      same = same && ok;
      const double ms = medianSeconds(backend, graph.dispatches(), rounds) * 1e3 / layers;
      printf("  moe_expert_load %2u jobs: %.4f ms %.1f GB/s%s\n", jobs, ms, jobs * expertBytes / (ms * 1e6),
             ok ? "" : " PLANES DIFFER");
    }
    // Model preparation: 32 experts' gate rows, then 8 experts' down rows.
    for (const uint32_t z : {0u, 2u}) {
      const uint32_t experts = z ? 8 : 32, n = experts * rows[z], K = columns[z];
      const QuantFormat &f = kQuantFormats[formats[z]];
      std::vector<uint8_t> rowsOf;
      for (uint32_t e = 0; e < experts; ++e)
        rowsOf.insert(rowsOf.end(), native[z][e % kNativeExperts].begin(), native[z][e % kNativeExperts].end());
      const Packed want = repack(formats[z], rowsOf, n, K, nullptr);
      const uint64_t bytes0 = uint64_t{n} * (K / 32) * f.plane0_bytes, bytes1 = uint64_t{n} * (K / 32) * f.plane1_bytes,
                     bytesMeta = want.meta.size();
      MetalBuffer src = upload(backend, rowsOf.data(), rowsOf.size(), "repack-rows");
      MetalBuffer dst = zeros(backend, bytes0 + bytes1 + bytesMeta, "repack-image");
      GgufRepackParams p{};
      p.rows = n;
      p.input_size = K;
      p.fmt = formats[z];
      p.src_row_bytes = rowBytes(formats[z], K);
      p.dst_plane1 = bytes1 ? static_cast<uint32_t>(bytes0) : 0;
      p.dst_meta = static_cast<uint32_t>(bytes0 + bytes1);
      CommandGraph graph;
      graph.add("gguf_repack", {src, dst}, p, {(uint64_t{n} * (K / 32) + 255) / 256, 1, 1}, {256, 1, 1});
      std::memset(dst.contents(), 0xA5, dst.sizeBytes());
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const uint8_t *image = static_cast<const uint8_t *>(dst.contents());
      const bool ok = !std::memcmp(image, want.w0.data(), bytes0) &&
                      (!bytes1 || !std::memcmp(image + bytes0, want.w1.data(), bytes1)) &&
                      !std::memcmp(image + bytes0 + bytes1, want.meta.data(), bytesMeta);
      same = same && ok;
      const double ms = medianSeconds(backend, graph.dispatches(), rounds) * 1e3;
      printf("  gguf_repack %5u x %4u: %.4f ms %.1f GB/s%s\n", n, K, ms, rowsOf.size() / (ms * 1e6),
             ok ? "" : " PLANES DIFFER");
    }
  }
  printf("planes %s\n", same ? "bytewise the reference repack's" : "DIFFER");
  return same ? 0 : 1;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc > 2 && std::string(argv[2]) == "repack") {
      if (argc > 4) {
        std::cerr << "usage: gguf-moe-benchmark <metallib> repack [rounds]\n";
        return 2;
      }
      try {
        MetalBackend backend(argv[1]);
        return repackTiming(backend, argc > 3 ? std::stoul(argv[3]) : 20);
      } catch (const std::exception &error) {
        std::cerr << "gguf-moe-benchmark: " << error.what() << '\n';
        return 1;
      }
    }
    std::vector<const char *> args(argv, argv + argc);
    const bool tiles = args.size() > 2 && std::string(args[2]) == "tiles";
    const bool int8 = args.size() > 2 && std::string(args[2]) == "int8";
    const bool chained = args.size() > 2 && std::string(args[2]) == "chained";
    if (tiles || int8 || chained) args.erase(args.begin() + 2);
    const size_t count = args.size();
    const std::string shapeName = count > 2 ? args[2] : "35b";
    const Fmt mlx = Fmt(GGUF_FMT_AF4G64);
    const Fmt gateUp = count > 4 ? fmtNamed(args[4]) : int8 ? mlx : Q4K,
              down = count > 5 ? fmtNamed(args[5]) : int8 ? mlx : Q5K,
              shared = count > 6 ? fmtNamed(args[6]) : int8 ? mlx : Q80;
    uint32_t custom[4] = {};
    const bool sized = std::sscanf(shapeName.c_str(), "%ux%ux%ux%u", &custom[0], &custom[1], &custom[2], &custom[3]) == 4;
    const bool ungated = shapeName == "ungated", hy4 = shapeName == "hy4";
    const bool named = shapeName == "35b" || shapeName == "flash-next" || shapeName == "flint" || ungated || hy4;
    if (count < 2 || count > 7 || (!named && !sized) ||
        gateUp == FMT_COUNT || down == FMT_COUNT || shared == FMT_COUNT) {
      std::cerr << "usage: gguf-moe-benchmark <metallib> [tiles|int8|chained] "
                   "[35b|flash-next|flint|ungated|hy4|HxIxExK] "
                   "[rounds] [gate/up format] [down format] [shared format]\n";
      return 2;
    }
    const bool flashNext = shapeName == "flash-next", flint = shapeName == "flint";
    const uint32_t H = sized ? custom[0] : flashNext ? 2560 : 2048, I = sized ? custom[1] : flashNext ? 640 : 512;
    MoeShape shape{H, sized ? custom[2] : flashNext ? 512u : 256u, sized ? custom[3] : flashNext ? 10u : flint ? 6u : 8u, I};
    if (flint) {
      shape.router = splash::ops::MoeRouter::SigmoidNormalized;
      shape.sharedSlices = 2;
      shape.sharedGate = false;
    }
    // Experts of two matrices beside a router of wider rows.
    if (ungated)
      shape = {.hiddenSize = 768, .experts = 512, .expertsPerToken = 10, .expertIntermediateSize = 4096,
               .router = splash::ops::MoeRouter::SigmoidNormalized, .sharedSlices = 0, .sharedGate = false,
               .selectionBias = true, .routedScale = 3.16f, .routerInputSize = 3072,
               .activation = splash::ops::ExpertActivation::ClampedSquare};
    // The routed experts alone, in latent space.
    if (hy4)
      shape = {.hiddenSize = 1536, .experts = 512, .expertsPerToken = 16, .expertIntermediateSize = 1536,
               .router = splash::ops::MoeRouter::SigmoidNormalized, .sharedSlices = 0, .sharedGate = false,
               .selectionBias = true, .routedScale = 3.998f, .swigluLimit = 10, .flooredRouting = true,
               .routerInputSize = 3072};
    // Fixtures draw whole blocks, so a K of part of one would be read past its rows.
    const auto blocksTile = [](Fmt f, uint32_t K) { return K % kQuantFormats[f].block_elements == 0; };
    const uint32_t hidden = shape.hiddenSize, wide = shape.expertIntermediateSize;
    if (!blocksTile(gateUp, hidden) || !blocksTile(down, wide) || !blocksTile(shared, hidden) ||
        !blocksTile(shared, wide)) {
      std::cerr << "gguf-moe-benchmark: " << fmtName(gateUp) << "/" << fmtName(down) << "/" << fmtName(shared)
                << " do not tile " << hidden << "x" << wide << ": gate/up's blocks divide H, down's I and the shared "
                << "format's both (e.g. 2304x1152x128x8 q4k iq4nl q80)\n";
      return 2;
    }
    try {
      const unsigned long rounds = count > 3 ? std::stoul(args[3]) : 20;
      // Paired differences need two rounds for a standard error; every timing adds one for warmup.
      if (rounds < (chained ? 2u : 1u) || rounds >= UINT32_MAX)
        throw std::invalid_argument(chained ? "chained needs at least two timing rounds below UINT32_MAX"
                                            : "expected a positive round count below UINT32_MAX");
      MetalBackend backend(args[1]);
      return timing(backend, shape, rounds, int8, gateUp, down, shared, tiles, chained);
    } catch (const std::exception &error) {
      std::cerr << "gguf-moe-benchmark: " << error.what() << '\n';
      return 1;
    }
  }
}
