// GPU time of one sparse MoE layer in GGUF formats through ops::MoE, the numbers behind the MoE plans of ops/MoE.cpp,
// at the 35B's shape (hidden 2048, 256 experts, top 8, intermediate 512), Qwen3.8-Flash-Next's (hidden 2560, 512
// experts, top 10, intermediate 640), Flint's (hidden 2048, 256 experts, top 6 by a sigmoid router, intermediate
// 512, an ungated shared expert of two 512-wide slices) or HxIxExK's (hidden H, intermediate I, E experts, top K,
// routed as the 35B's), by default in the 35B UD-Q4_K_M's formats (Q4_K gate/up and Q5_K down experts, a Q8_0
// shared expert) with an F32 router:
//   gguf-moe-benchmark <metallib> [35b|flash-next|flint|HxIxExK] [rounds] [gate/up format] [down format]
//                      [shared format]
// - decode steps of one lane of 1, 2 and 4 rows and of one to four lanes of 8 rows on the device's plan, each row
//   routed to top-k experts drawn at random from all of them (random) or, per lane of 8 rows, from a pool of three
//   times top-k (pooled: the rows of a verify sharing their experts), with the share of the plan's expert tiles that
//   run the column tile (an expert's only tile of GGUF_COLUMN_ROWS live rows or fewer) and the GB/s at which the
//   layer and its expert passes alone (replayed after it, its tiles grouped) stream its distinct experts' and shared
//   slices' weights;
// - prefill chunks of 64 to 2048 rows routed at random;
// - every dispatch of the 2048-row chunk and of the 1-, 2-, 8- and 32-row steps replayed as its own command.
//   gguf-moe-benchmark <metallib> tiles [35b|flash-next|flint] [rounds] [gate/up format] [down format] [shared format]
// - steps of 8 to 512 rows on staged 8- and 32-row expert tiles (MoeExpertTile, selectMoe's choice), routed at random
//   or, per lane of 16 rows, from a pool of three times top-k, with the rows each routed expert takes on average;
// - prefill chunks of 64 to 2048 rows routed at random on staged 32- and 64-row expert tiles and, on a GPU whose family
//   has it, on the matrix tile (MoeCalibration::matrixTile), whether or not the plan takes it for the formats, with
//   down threadgroups of one column tile and of several (MoeConfig::downColumnTiles), each timed twice, in that order
//   and back, with the chunk's routes per expert and the plan's tile (no 64-row tiles for Flint, whose routing has no
//   64-row passes).
// Each command runs layers of their own routes and buffers over one set of weights larger than the system cache, so a
// layer streams its experts from DRAM: kDecodeLayers per decode step, kPrefillLayers per prefill chunk. Printed are
// medians of GPU ms per layer over `rounds` (20) commands.
//   gguf-moe-benchmark <metallib> partitions [35b|flash-next|flint|HxIxExK] [rounds] [gate/up format] [down format]
//                      [shared format]
// - decode steps of 1, 2, 3, 4, 8 and 16 rows routed at random and pooled, on the 8-row expert tiles of one K
//   partition, of two in the gate/up pass, in the down pass and in both (MoeConfig::gateUpPartitions,
//   downPartitions), timed in the order 1/1, 2/1, 1/2, 2/2, 2/2, 1/2, 2/1, 1/1, with the threadgroups a core each
//   pass launches on one partition (its column tiles times the tiles the step fills, over the cores), the share of
//   tiles on the column tile and the plan's partitions: the numbers behind MoeCalibration's law.
//   gguf-moe-benchmark <metallib> chained [35b|flash-next|flint|HxIxExK] [rounds] [gate/up format] [down format]
//                      [shared format]
// - decode steps of 1, 2, 3, 8, 12, 16, 24, 32, 48 and 64 rows in lanes of up to 16, pooled and random, on the
//   device's partition law's plan with its passes apart, each in its own K partitions, and chained in one dispatch
//   (MoeConfig::chainedPasses) in the down pass's, each round timing both in turn: the median of each and the mean
//   and SE of their paired difference over the rounds, per layer and per 40 layers (a 35B decode cycle), and the
//   passes the plan picks.
//   gguf-moe-benchmark <metallib> int8 [35b|flash-next|flint] [rounds] [gate/up format] [down format] [shared format]
// - prefill chunks of 64 to 2048 rows routed at random, on the bf16 expert passes the device's plans take and on the
//   int8 passes (MoeConfig::int8Passes, MLX affine 4- and 5-bit formats, af4g64 throughout by default), with the
//   routes per expert, the rows each routed expert takes on average and the passes the plan picks.
//   gguf-moe-benchmark <metallib> repack [rounds]
// - the repack of streamed experts into their slots (moe_expert_load) at 1, 2, 4, 8 and 32 jobs, and of a tensor of
//   32 experts' rows at model preparation (gguf_repack), in each of Q4_K, Q5_K, Q6_K, Q8_0, Q2_0, IQ2_XXS and af4g64
//   at the 35B's expert shape, the 35B's Q4_K/Q5_K pair and Flash-Next's Q2_0 shape: median GPU ms per dispatch over
//   `rounds` commands of dispatches of their own staging and slots (over 50 MB), native GB/s, and every plane
//   compared bytewise with the reference repack.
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

enum class Routing { Random, Pooled };

int timing(MetalBackend &backend, MoeShape shape, uint32_t rounds, bool int8, Fmt gateUpFormat, Fmt downFormat,
           Fmt sharedFormat, bool tiles, bool partitions, bool chained) {
  const uint32_t H = shape.hiddenSize, I = shape.expertIntermediateSize, E = shape.experts,
                 topK = shape.expertsPerToken;
  std::mt19937 local(9);
  // The routing fixture's F32 router, and weights at a model's magnitudes in
  // every format as the tests draw them (scaleRange; an MLX affine format
  // takes bf16 scales and a bias).
  const auto planes = [&](Fmt f, uint32_t rows, uint32_t k) {
    const std::vector<uint8_t> native = makeNative(f, rows, k, local);
    return planeSegment(backend, f, repack(f, native, rows, k, nullptr), rows, k);
  };
  std::vector<float> router(uint64_t{E} * H, 0.0f), sharedGate(H, 0.0f);
  for (uint32_t e = 0; e < E; ++e) router[uint64_t{e} * H + e] = 4.0f;
  const QuantizedSegment routerSegment = floatSegment(backend, router, E, H);
  // An ungated block's weights carry no scalar gate.
  const QuantizedSegment sharedGateSegment =
      shape.sharedGate ? floatSegment(backend, sharedGate, 1, H) : QuantizedSegment{};
  const std::vector<float> scales(3 * E, 1.0f);
  BlockMoeWeights gguf{routerSegment, sharedGateSegment,
                       {planes(gateUpFormat, E * I, H), planes(sharedFormat, shape.sharedSlices * I, H)},
                       {planes(gateUpFormat, E * I, H), planes(sharedFormat, shape.sharedSlices * I, H)},
                       {planes(downFormat, E * H, I), planes(sharedFormat, shape.sharedSlices * H, I)},
                       upload(backend, scales.data(), scales.size() * sizeof(float), "moe-expert-scales"),
                       splash::model::residentExpertSlots(backend, E), E};
  gguf.chunks = splash::ops::residentExpertChunks(gguf);
  const std::array<const BlockMoeWeights *, 1> blocks{&gguf};
  const uint32_t routerFormat = splash::ops::moeRouterFormat(blocks);
  // Rows whose expert e scores 4 x[e]: the first E inputs rank the experts, the row's routes at 1 - 0.05 rank and the
  // others below 0.05.
  const auto input = [&](uint32_t rows, Routing routing, uint32_t laneRows) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(uint64_t{rows} * H);
    std::vector<uint32_t> experts(E);
    std::iota(experts.begin(), experts.end(), 0u);
    const uint32_t pool = routing == Routing::Pooled ? kPoolTopK * topK : E;
    for (uint32_t r = 0; r < rows; ++r) {
      if (routing == Routing::Random || r % laneRows == 0) std::shuffle(experts.begin(), experts.end(), local);
      std::vector<uint32_t> candidates(experts.begin(), experts.begin() + pool);
      std::shuffle(candidates.begin(), candidates.end(), local);
      for (uint32_t k = 0; k < H; ++k) x[uint64_t{r} * H + k] = bf16(k < E ? 0.05f * unit(local) : unit(local));
      for (uint32_t rank = 0; rank < topK; ++rank) x[uint64_t{r} * H + candidates[rank]] = bf16(1.0f - 0.05f * rank);
    }
    return x;
  };
  // Layers of one plan in one command, each of its own routes; the share of expert tiles on the column tile.
  struct Layers {
    std::vector<MoeBuffers> buffers;
    CommandGraph graph;
  };
  const auto layers = [&](const MoePlan &plan, Routing routing, uint32_t laneRows = kLaneRows) {
    Layers l;
    l.buffers.resize(plan.rows() <= (tiles || chained ? 8 : 4) * kLaneRows ? kDecodeLayers : kPrefillLayers);
    for (MoeBuffers &b : l.buffers) {
      // The rows a narrow step's passes read in place (MoePlan::inputRows), past its own unrouted.
      b.input = bfloatBuffer(backend, input(plan.inputRows(), routing, laneRows), "input");
      b.residual = zeros(backend, uint64_t{plan.rows()} * H * 2, "residual");
      b.output = zeros(backend, uint64_t{plan.rows()} * H * 2, "output");
      allocate(backend, b, plan);
      splash::test::addMoeStep(l.graph, b, gguf, plan);
    }
    return l;
  };
  const auto time = [&](const Layers &l) {
    std::vector<double> samples;
    for (uint32_t i = 0; i < rounds + 1; ++i) {
      const double seconds = backend.submitCommandAsync(l.graph.dispatches()).wait().gpuSeconds;
      if (i) samples.push_back(seconds * 1e3 / l.buffers.size());   // the first round warms the pipelines
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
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
    // The law's passes apart in their own partitions (no chaining), and chained in the down pass's.
    const splash::ops::KernelCalibration law = splash::ops::KernelCalibration::of(backend.capabilities());
    const auto planOf = [&](uint32_t rows, bool chain) {
      splash::ops::MoeConfig config =
          splash::ops::selectMoe(law, splash::ops::Int8Activations::On, splash::ops::StepKind::Decode, shape,
                                 routerFormat, rows, splash::ops::MoeChaining::Off);
      if (chain) config.gateUpPartitions = config.downPartitions;
      config.chainedPasses = chain;
      return MoE::plan(shape, rows, config);
    };
    static_cast<void>(time(layers(plans.moe(shape, routerFormat, 2048, splash::ops::StepKind::Prefill), Routing::Random)));
    printf("  rows | routing | tiles | partitions | apart us | chained us | chained - apart us a layer | x40 ms | plan\n");
    for (const uint32_t rows : {1u, 2u, 3u, 8u, 12u, 16u, 24u, 32u, 48u, 64u})
      for (const Routing routing : {Routing::Pooled, Routing::Random}) {
        const splash::ops::MoeConfig plan = planOf(rows, false).configuration();
        // Pair each layer with the same rows and expert routes. Otherwise
        // both plans repeat a fixed difference in work on every round.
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
        printf("  %4u | %s | %5.1f | %u/%u | %7.2f | %7.2f | %+6.2f +- %4.2f | %+6.3f +- %5.3f | %s\n", rows,
               routing == Routing::Random ? "random" : "pooled", live, unsigned(plan.gateUpPartitions),
               unsigned(plan.downPartitions), us[0][us[0].size() / 2], us[1][us[1].size() / 2], mean, se,
               mean * 40 / 1e3, se * 40 / 1e3,
               plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode).configuration().chainedPasses
                   ? "chained"
                   : "apart");
      }
    return 0;
  }
  if (partitions) {
    const auto partitioned = [&](uint32_t rows, uint8_t gateUp, uint8_t down) {
      splash::ops::MoeConfig config = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode).configuration();
      config.gateUpPartitions = gateUp;
      config.downPartitions = down;
      return MoE::plan(shape, rows, config);
    };
    // The live tiles of a command's layers, on average.
    const auto liveTiles = [&](const Layers &l) {
      double sum = 0.0;
      for (const MoeBuffers &b : l.buffers) sum += *static_cast<const uint32_t *>(b.scratch.tileCount.contents());
      return sum / l.buffers.size();
    };
    static_cast<void>(time(layers(plans.moe(shape, routerFormat, 2048, splash::ops::StepKind::Prefill), Routing::Random)));
    const uint32_t cores = backend.capabilities().gpuCoreCount;
    printf("  rows | routing | tiles | threadgroups a core gate/up, down | column tiles | ms 1/1 | 2/1 | 1/2 | 2/2 | "
           "2/1, 1/2, 2/2 over 1/1 | plan\n");
    for (const uint32_t rows : {1u, 2u, 3u, 4u, 8u, 16u})
      for (const Routing routing : {Routing::Random, Routing::Pooled}) {
        const Layers one = layers(partitioned(rows, 1, 1), routing, 16), gateUp = layers(partitioned(rows, 2, 1), routing, 16),
                     down = layers(partitioned(rows, 1, 2), routing, 16), both = layers(partitioned(rows, 2, 2), routing, 16);
        double ms[4] = {time(one), time(gateUp), time(down), time(both)};
        ms[3] = (ms[3] + time(both)) / 2;
        ms[2] = (ms[2] + time(down)) / 2;
        ms[1] = (ms[1] + time(gateUp)) / 2;
        ms[0] = (ms[0] + time(one)) / 2;
        const double live = liveTiles(one);
        const splash::ops::MoeConfig plan = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Decode).configuration();
        printf("  %4u | %s | %5.1f | %5.1f, %5.1f | %3.0f%% | %.4f | %.4f | %.4f | %.4f | %.3f, %.3f, %.3f | %u/%u\n", rows,
               routing == Routing::Random ? "random" : "pooled", live, I / GGUF_STAGED_COLUMNS * live / cores,
               H / GGUF_TILE_COLUMNS * live / cores, columnShare(one), ms[0], ms[1], ms[2], ms[3], ms[1] / ms[0],
               ms[2] / ms[0], ms[3] / ms[0], unsigned(plan.gateUpPartitions), unsigned(plan.downPartitions));
      }
    return 0;
  }
  if (tiles) {
    // The rows each expert a step's layers routed takes on average: its routes over its distinct experts.
    const auto rowsPerExpert = [&](const Layers &l, uint32_t rows) {
      double sum = 0.0;
      for (const MoeBuffers &b : l.buffers) {
        const auto *selected = static_cast<const uint32_t *>(b.scratch.selectedExperts.contents());
        std::vector<uint8_t> seen(E, 0);
        uint32_t distinct = 0;
        for (uint64_t route = 0; route < uint64_t{rows} * topK; ++route)
          if (selected[route] < E && !seen[selected[route]]++) ++distinct;
        sum += double(rows) * topK / std::max(distinct, 1u);
      }
      return sum / l.buffers.size();
    };
    const auto tiled = [&](uint32_t rows, splash::ops::MoeExpertTile tile, bool matrix = false,
                           uint8_t downColumnTiles = 1) {
      splash::ops::MoeConfig config = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration();
      config.expertTile = tile;
      config.matrixTile = matrix;
      config.downColumnTiles = downColumnTiles;
      return MoE::plan(shape, rows, config);
    };
    // Warm the clocks as the default mode's prefill chunks do.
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
    // A routing of one shared slice alone has 64-row passes (MoePlan; not Flint's), and Apple9 no matrix tile.
    const bool sixtyFourRows = shape.sharedSlices == 1,
               matrixTile = splash::ops::KernelCalibration::of(backend.capabilities()).moe.matrixTile;
    printf("  rows | routes per expert | M32 ms%s%s | plan's tile\n", sixtyFourRows ? " | M64 ms | M64/M32" : "",
           matrixTile ? " | matrix ms | matrix/M32 | matrix, wide down ms | /M32" : "");
    for (const uint32_t rows : {64u, 128u, 256u, 512u, 768u, 1024u, 1536u, 2048u}) {
      std::vector<Layers> runs;
      runs.push_back(layers(tiled(rows, splash::ops::MoeExpertTile::M32), Routing::Random));
      if (sixtyFourRows) runs.push_back(layers(tiled(rows, splash::ops::MoeExpertTile::M64), Routing::Random));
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
  if (int8) {
    const auto passes = [&](uint32_t rows, bool on) {
      splash::ops::MoeConfig config = plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration();
      config.int8Passes = on;
      if (on) {
        config.matrixTile = false;
        config.downColumnTiles = 1;
      }
      return MoE::plan(shape, rows, config);
    };
    // The plan's passes where every block's experts take them (MoeShape::int8Experts).
    MoeShape int8Shape = shape;
    int8Shape.int8Experts = true;
    static_cast<void>(time(layers(passes(2048, false), Routing::Random)));
    printf("  rows | routes per expert | rows per routed expert | bf16 ms | int8 ms | int8/bf16 | bf16 tile | plan\n");
    for (const uint32_t rows : {64u, 96u, 128u, 160u, 192u, 256u, 320u, 384u, 512u, 768u, 1024u, 2048u}) {
      const Layers staged = layers(passes(rows, false), Routing::Random);
      const Layers quantized = layers(passes(rows, true), Routing::Random);
      const double a = time(staged), b = time(quantized), a2 = time(staged), b2 = time(quantized);
      const double before = (a + a2) / 2, after = (b + b2) / 2;
      double perExpert = 0.0;
      for (const MoeBuffers &buffers : staged.buffers) {
        const auto *selected = static_cast<const uint32_t *>(buffers.scratch.selectedExperts.contents());
        std::vector<uint8_t> seen(E, 0);
        uint32_t distinct = 0;
        for (uint64_t route = 0; route < uint64_t{rows} * topK; ++route)
          if (selected[route] < E && !seen[selected[route]]++) ++distinct;
        perExpert += double(rows) * topK / std::max(distinct, 1u) / staged.buffers.size();
      }
      const splash::ops::MoeConfig bf16 = passes(rows, false).configuration();
      printf("  %4u | %5.2f | %6.2f | %.4f | %.4f | %.3f | M%u%s | %s\n", rows, double(rows) * topK / E, perExpert,
             before, after, after / before, uint32_t(bf16.expertTile), bf16.matrixTile ? " matrix" : "",
             plans.moe(int8Shape, routerFormat, rows, splash::ops::StepKind::Prefill).configuration().int8Passes ? "int8" : "bf16");
    }
    return 0;
  }
  // Prefill chunks first: they also bring the GPU clocks up for the short decode layers.
  for (const uint32_t rows : kPrefillRows)
    printf("  prefill chunk of %4u rows: %.4f\n", rows,
           time(layers(plans.moe(shape, routerFormat, rows, splash::ops::StepKind::Prefill), Routing::Random)));
  // The weights a layer streams: each distinct routed expert's three projections and the shared slices.
  const double expertBytes = 2.0 * I * rowBytes(gateUpFormat, H) + double(H) * rowBytes(downFormat, I),
               sharedBytes = shape.sharedSlices * (2.0 * I * rowBytes(sharedFormat, H) + double(H) * rowBytes(sharedFormat, I));
  const auto streamedBytes = [&](const Layers &l, uint32_t rows) {
    double sum = 0.0;
    for (const MoeBuffers &b : l.buffers) {
      const auto *selected = static_cast<const uint32_t *>(b.scratch.selectedExperts.contents());
      std::vector<uint8_t> seen(E, 0);
      uint32_t distinct = 0;
      for (uint64_t route = 0; route < uint64_t{rows} * topK; ++route)
        if (selected[route] < E && !seen[selected[route]]++) ++distinct;
      sum += distinct * expertBytes + sharedBytes;
    }
    return sum / l.buffers.size();
  };
  // The expert passes of a command's layers alone, after the layers ran whole, which left their tiles grouped.
  const auto passesTime = [&](const Layers &l) {
    std::vector<splash::metal::ComputeDispatch> passes;
    for (const splash::metal::ComputeDispatch &dispatch : l.graph.dispatches())
      if (dispatch.pipelineName.rfind("moe_expert_", 0) == 0) passes.push_back(dispatch);
    std::vector<double> samples;
    for (uint32_t i = 0; i < rounds; ++i)
      samples.push_back(backend.submitCommandAsync(passes).wait().gpuSeconds * 1e3 / l.buffers.size());
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };
  // Steps of one lane of 1, 2 and 4 rows, and of one to four lanes of 8 rows, each case with the GB/s its distinct
  // experts and shared slices stream at, the whole layer's and its expert passes' alone.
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
  // Where the time goes: every dispatch replayed as its own command.
  for (const auto &[label, plan] : {std::pair{"prefill 2048", plans.moe(shape, routerFormat, 2048, splash::ops::StepKind::Prefill)},
                                    std::pair{"decode 1", plans.moe(shape, routerFormat, 1, splash::ops::StepKind::Decode)},
                                    std::pair{"decode 2", plans.moe(shape, routerFormat, 2, splash::ops::StepKind::Decode)},
                                    std::pair{"decode 8", plans.moe(shape, routerFormat, kLaneRows, splash::ops::StepKind::Decode)},
                                    std::pair{"decode 32", plans.moe(shape, routerFormat, 4 * kLaneRows, splash::ops::StepKind::Decode)}}) {
    const Layers l = layers(plan, Routing::Random);
    std::map<std::string, double> spent;
    for (uint32_t i = 0; i < rounds; ++i)
      for (const auto &[name, seconds] : splash::benchmark::replayDispatches(backend, l.graph.dispatches()))
        spent[name] += seconds * 1e3 / (rounds * l.buffers.size());
    printf("  %s:", label);
    for (const auto &[name, ms] : spent) printf(" %s %.4f", name.c_str(), ms);
    printf("\n");
  }
  return 0;
}

// The repack of native expert rows into slot planes (moe_expert_load) and into an image (gguf_repack).
int repackTiming(MetalBackend &backend, uint32_t rounds) {
  struct Case {
    const char *shape;
    Fmt gateUp, down;
    uint32_t hidden, intermediate;
  };
  std::vector<Case> cases;
  for (const char *name : {"q4k", "q5k", "q6k", "q80", "q20", "iq2xxs", "af4g64"})
    cases.push_back({"35b", fmtNamed(name), fmtNamed(name), 2048, 512});
  cases.push_back({"35b", Q4K, Q5K, 2048, 512});
  cases.push_back({"flash-next", Q20, Q20, 2560, 640});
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
    // A job's sources: one staged plane a projection, its native rows.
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
      // Native rows staged, no stored planes (MoeExpertLoadProjection::stored_bytes).
      params.projections[z] = {formats[z],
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
      // Every slot's planes against the reference repack, after filling them with 0xA5.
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
      std::vector<double> samples;
      for (uint32_t i = 0; i < rounds + 1; ++i) {
        const double seconds = backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds;
        if (i) samples.push_back(seconds / layers);
      }
      std::sort(samples.begin(), samples.end());
      const double ms = samples[samples.size() / 2] * 1e3;
      printf("  moe_expert_load %2u jobs: %.4f ms %.1f GB/s%s\n", jobs, ms, jobs * expertBytes / (ms * 1e6),
             ok ? "" : " PLANES DIFFER");
    }
    // Model preparation: 32 experts' gate rows, then 8 experts' down rows, each a tensor of its own.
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
      std::vector<double> samples;
      for (uint32_t i = 0; i < rounds + 1; ++i) {
        const double seconds = backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds;
        if (i) samples.push_back(seconds);
      }
      std::sort(samples.begin(), samples.end());
      const double ms = samples[samples.size() / 2] * 1e3;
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
    // `tiles`, `int8` or `partitions` before the shape picks the expert tiles', passes' or K partitions' comparison.
    std::vector<const char *> args(argv, argv + argc);
    const bool tiles = args.size() > 2 && std::string(args[2]) == "tiles";
    const bool int8 = args.size() > 2 && std::string(args[2]) == "int8";
    const bool partitions = args.size() > 2 && std::string(args[2]) == "partitions";
    const bool chained = args.size() > 2 && std::string(args[2]) == "chained";
    if (tiles || int8 || partitions || chained) args.erase(args.begin() + 2);
    const size_t count = args.size();
    const std::string shapeName = count > 2 ? args[2] : "35b";
    // The int8 passes take MLX affine 4- and 5-bit experts alone (quant_moe_int8_format): int8 runs af4g64
    // throughout by default.
    const Fmt mlx = Fmt(GGUF_FMT_AF4G64);
    const Fmt gateUp = count > 4 ? fmtNamed(args[4]) : int8 ? mlx : Q4K,
              down = count > 5 ? fmtNamed(args[5]) : int8 ? mlx : Q5K,
              shared = count > 6 ? fmtNamed(args[6]) : int8 ? mlx : Q80;
    // Or HxIxExK: hidden H, intermediate I, E experts, top K, routed as the 35B's (softmax, a gated shared slice).
    uint32_t custom[4] = {};
    const bool sized = std::sscanf(shapeName.c_str(), "%ux%ux%ux%u", &custom[0], &custom[1], &custom[2], &custom[3]) == 4;
    if (count < 2 || count > 7 || (shapeName != "35b" && shapeName != "flash-next" && shapeName != "flint" && !sized) ||
        gateUp == FMT_COUNT || down == FMT_COUNT || shared == FMT_COUNT) {
      std::cerr << "usage: gguf-moe-benchmark <metallib> [tiles|int8|partitions|chained] [35b|flash-next|flint|HxIxExK] [rounds] "
                   "[gate/up format] [down format] [shared format]\n";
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
    // A format's native blocks tile the K it multiplies, gate/up's H and down's I (the shared slices' both): the
    // fixtures draw whole blocks, and a 1,152-wide down in Q5_K (256-element blocks) read past them.
    const auto blocksTile = [](Fmt f, uint32_t K) { return K % kQuantFormats[f].block_elements == 0; };
    if (!blocksTile(gateUp, H) || !blocksTile(down, I) || !blocksTile(shared, H) || !blocksTile(shared, I)) {
      std::cerr << "gguf-moe-benchmark: " << fmtName(gateUp) << "/" << fmtName(down) << "/" << fmtName(shared)
                << " do not tile " << H << "x" << I << ": gate/up's blocks divide H, down's I and the shared "
                << "format's both (e.g. 2304x1152x128x8 q4k iq4nl q80)\n";
      return 2;
    }
    try {
      const unsigned long rounds = count > 3 ? std::stoul(args[3]) : 20;
      // Chained reports the standard error of paired differences. Every
      // timing includes an extra round for warmup.
      if (rounds < (chained ? 2u : 1u) || rounds >= UINT32_MAX)
        throw std::invalid_argument(chained ? "chained needs at least two timing rounds below UINT32_MAX"
                                            : "expected a positive round count below UINT32_MAX");
      MetalBackend backend(args[1]);
      return timing(backend, shape, rounds, int8, gateUp, down, shared, tiles, partitions, chained);
    } catch (const std::exception &error) {
      std::cerr << "gguf-moe-benchmark: " << error.what() << '\n';
      return 1;
    }
  }
}
