// ops::MoE and the fp32 projection of GGUF float tensors, against fp64 over GGML's dequantized weights.
// `chained-stress N` and `float-stress N` repeat a race's check, for runs under shader validation beside a GPU load, and
// `repeat-stress N` every step of the expert passes, a wrong sum of which came once in some hundred runs.
#include "MoeStep.hpp"
#include "../../../runtime/metal/BackendInstrumentation.hpp"
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/KernelSelection.hpp"
#include "../../../runtime/ops/Linear.hpp"
#include "../../../runtime/ops/MoE.hpp"
#include "GgufFormatReference.hpp"
#include "MoeExtents.hpp"
#include "MoeFixture.hpp"
#include "TestLanes.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "ops/LaneRows.hpp"
#include "ops/Lora.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using splash::DeviceCapabilities;
using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::ComputeDispatch;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::FloatOutput;
using splash::ops::FloatProjection;
using splash::ops::FloatTile;
using splash::ops::BlockExpertProjection;
using splash::ops::BlockMoeWeights;
using splash::ops::ExpertChunks;
using splash::ops::QuantizedSegment;
using splash::ops::MoE;
using splash::ops::MoeConfig;
using splash::ops::MoeScratch;
using splash::ops::MoeExpertTile;
using splash::ops::MoePlan;
using splash::ops::MoeShape;
using splash::ops::LinearEpilogue;
using splash::ops::LinearMatrix;
using splash::ops::LinearPlan;
using splash::ops::LinearScratch;
using splash::ops::LinearScratchSize;
using splash::ops::Linear;
using splash::ops::PreparedInput;
using splash::ops::Projection;
using namespace gguf_reference;
using namespace moe_fixture;
using splash::test::checkedLanes;

// The builds' shapes: dev/native.mk.
#ifndef GGUF_MOE_HIDDEN
#define GGUF_MOE_HIDDEN 1024
#define GGUF_MOE_INTERMEDIATE 512
#define GGUF_MOE_EXPERTS 16
#define GGUF_MOE_TOP_K 4
#endif
#ifndef GGUF_MOE_ROUTER
#define GGUF_MOE_ROUTER Softmax
#define GGUF_MOE_SHARED_SLICES 1
#define GGUF_MOE_SHARED_GATE true
#endif
#ifndef GGUF_MOE_SELECTION_BIAS
#define GGUF_MOE_SELECTION_BIAS false
#define GGUF_MOE_ROUTED_SCALE 1.0f
#endif
#ifndef GGUF_MOE_GATE_SOFTCAP
#define GGUF_MOE_GATE_SOFTCAP 0
#define GGUF_MOE_UP_SOFTCAP 0
#endif
#ifndef GGUF_MOE_ACTIVATION
#define GGUF_MOE_ACTIVATION SwiGlu
#endif
constexpr uint32_t kHidden = GGUF_MOE_HIDDEN;
constexpr uint32_t kIntermediate = GGUF_MOE_INTERMEDIATE;
constexpr uint32_t kExperts = GGUF_MOE_EXPERTS;
constexpr uint32_t kTopK = GGUF_MOE_TOP_K;
constexpr uint32_t kSharedSlices = GGUF_MOE_SHARED_SLICES;
constexpr uint32_t kRoutes = kTopK + kSharedSlices;
constexpr MoeShape kShape{.hiddenSize = kHidden,
                          .experts = kExperts,
                          .expertsPerToken = kTopK,
                          .expertIntermediateSize = kIntermediate,
                          .router = splash::ops::MoeRouter::GGUF_MOE_ROUTER,
                          .sharedSlices = kSharedSlices,
                          .sharedGate = GGUF_MOE_SHARED_GATE,
                          .selectionBias = GGUF_MOE_SELECTION_BIAS,
                          .routedScale = GGUF_MOE_ROUTED_SCALE,
                          .gateSoftcap = GGUF_MOE_GATE_SOFTCAP,
                          .upSoftcap = GGUF_MOE_UP_SOFTCAP,
                          .activation = splash::ops::ExpertActivation::GGUF_MOE_ACTIVATION};
static_assert(kShape.valid(), "the test's routing is compiled");
// ops::MoePlan refuses 16-row passes of other routings.
constexpr bool kOqhTiles = kSharedSlices == 1;
// Neither a power of two, the floor of other slots than an elastic chunk, and the last chunk holds fewer.
constexpr uint32_t kMultiChunkFloorSlots = kExperts / 3 + 1;
constexpr uint32_t kMultiChunkSlots = kExperts / 6 + 1;
static_assert(kMultiChunkFloorSlots != kMultiChunkSlots && (kExperts - kMultiChunkFloorSlots) % kMultiChunkSlots &&
                  (kExperts - kMultiChunkFloorSlots) / kMultiChunkSlots >= 2,
              "the floor differs from an elastic chunk, and the elastic chunks end in a partial one");

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAIL: " << message << '\n';
  std::exit(1);
}

void require(bool condition, const std::string &message) {
  if (!condition) fail(message);
}

double silu(double value) { return value / (1.0 + std::exp(-value)); }
// Where silu' = 0.
constexpr double kSiluArgmin = -1.2784645427610738;
// The up factor u or c tanh(u / c), times the gate factor silu(g) or c tanh(g / c) sigmoid(g), least at kGateArgmin.
// Without a gate relu(16 tanh(u / 16))^2 alone.
double upFactor(double u) {
  if (!kShape.gated()) return std::pow(16 * std::tanh(std::max(u, 0.0) / 16), 2);
  return kShape.upSoftcap ? kShape.upSoftcap * std::tanh(u / kShape.upSoftcap) : u;
}
// An up's sum as its factor takes it: rounded beside a gate alone.
double activated(double u) { return kShape.gated() ? bf16(u) : u; }
double gateFactor(double g) {
  if (!kShape.gated()) return 1;
  return kShape.gateSoftcap ? kShape.gateSoftcap * std::tanh(g / kShape.gateSoftcap) / (1.0 + std::exp(-g)) : silu(g);
}
// At a gate softcap of 4.
constexpr double kGateArgmin = GGUF_MOE_GATE_SOFTCAP == 4 ? -1.218755728162627 : kSiluArgmin;
static_assert(GGUF_MOE_GATE_SOFTCAP == 0 || GGUF_MOE_GATE_SOFTCAP == 4, "the gate factor's minimum is known");

// n exact products add at most n u sum |x w|, u = 2^-24; the neural accelerator adds three for each weight.
double floatBound(const Dot &d, uint32_t K, FloatTile tile = FloatTile::Simdgroup) {
  return std::ldexp(d.magnitude * K * (tile == FloatTile::NeuralAccelerator ? 3 : 1), -24) + 1e-30;
}

bool inside(float got, double exact, double bound) {
  return got >= bf16(exact - bound) && got <= bf16(exact + bound);
}

// The input holds the dispatch's rows alone, so that shader validation sees a tile that reads past them.
// K = 96 and 2080 end in part of the simdgroup tile's 64-input step.
int floatProjection(MetalBackend &backend) {
  std::mt19937 rng(101);
  int failures = 0;
  for (const uint32_t K : {96u, 512u, 2048u, 2080u})
    for (const uint32_t N : {16u, 64u, 256u}) {
      const Tensor w = floating(backend, N, K, 0.05f, rng);
      for (const FloatTile tile : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator}) {
        const bool accelerator = tile == FloatTile::NeuralAccelerator;
        double worst = 0, sum = 0;
        size_t outputs = 0;
        int tileFailures = 0;
        for (const uint32_t rows : {1u, 7u, 8u, 16u, 24u, 32u, 33u, 80u, 263u, 2048u}) {
          if (rows == 2048 && (K != 2048 || N != 256)) continue;   // the router's prefill width
          if (accelerator && rows < 16) continue;
          const std::vector<float> x = activations(uint64_t{rows} * K, rng);
          const MetalBuffer input = bfloatBuffer(backend, x, "float-input");
          for (const FloatOutput type : {FloatOutput::BFloat16, FloatOutput::Float32}) {
            // Of a wider destination and one row more, whose sentinel must survive.
            const uint32_t stride = N + 96, offset = 32;
            const uint64_t element = type == FloatOutput::Float32 ? 4 : 2;
            MetalBuffer output = backend.allocateBuffer(uint64_t{rows + 1} * stride * element, BufferStorage::Shared,
                                                        "float-output");
            std::memset(output.contents(), 0x7F, output.sizeBytes());
            CommandGraph graph;
            splash::ops::addGgufFloat(graph, input, w.segment, output, rows, stride, offset, type, {tile});
            static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
            size_t outside = 0, touched = 0;
            // FloatPlan::rowsFirst writes the same bytes.
            MetalBuffer transposed = backend.allocateBuffer(output.sizeBytes(), BufferStorage::Shared, "float-rows-first");
            std::memset(transposed.contents(), 0x7F, transposed.sizeBytes());
            CommandGraph rowsFirst;
            splash::ops::addGgufFloat(rowsFirst, input, w.segment, transposed, rows, stride, offset, type, {tile, true});
            static_cast<void>(backend.submitCommandAsync(rowsFirst.dispatches()).wait());
            if (std::memcmp(output.contents(), transposed.contents(), output.sizeBytes())) {
              printf("  float %s K=%u N=%u rows=%u: the grid with the rows on x writes other bytes FAIL\n",
                     accelerator ? "accelerator" : "simdgroup", K, N, rows);
              ++tileFailures;
            }
            for (uint32_t r = 0; r <= rows; ++r)
              for (uint32_t c = 0; c < stride; ++c) {
                const uint64_t at = uint64_t{r} * stride + c;
                const bool live = r < rows && c >= offset && c < offset + N;
                const uint8_t *bytes = static_cast<const uint8_t *>(output.contents()) + at * element;
                if (!live) {
                  for (uint64_t b = 0; b < element; ++b) touched += bytes[b] != 0x7F;
                  continue;
                }
                const Dot d = dot(x.data() + uint64_t{r} * K, w.row(c - offset), K);
                const double bound = floatBound(d, K, tile);
                float got;
                if (type == FloatOutput::Float32) {
                  std::memcpy(&got, bytes, 4);
                  outside += !(std::fabs(got - d.value) <= bound);
                  const double error = std::fabs(got - d.value) / (d.magnitude + 1e-30);
                  worst = std::max(worst, error);
                  sum += error;
                  ++outputs;
                } else {
                  __bf16 half;
                  std::memcpy(&half, bytes, 2);
                  got = float(half);
                  outside += !inside(got, d.value, bound);
                }
              }
            if (outside || touched) {
              printf("  float %s K=%u N=%u rows=%u %s: %zu outputs outside the fp32 bound, %zu bytes written outside "
                     "FAIL\n", accelerator ? "accelerator" : "simdgroup", K, N, rows,
                     type == FloatOutput::Float32 ? "f32" : "bf16", outside, touched);
              ++tileFailures;
            }
          }
        }
        printf("float %-11s K=%u N=%3u: rows %u-2048, bf16/f32 at a column offset: |error| / sum|x w| mean %.2e "
               "worst %.2e %s\n", accelerator ? "accelerator" : "simdgroup", K, N, accelerator ? 16u : 1u,
               sum / outputs, worst, tileFailures ? "FAIL" : "ok");
        failures += tileFailures;
      }
    }
  return failures;
}

bool matrixTile(const MetalBackend &backend) {
  return splash::ops::KernelCalibration::of(backend.capabilities()).matmulLanes == splash::ops::MatmulLanes::Quads;
}

// A BF16 tensor gives the outputs of the F32 tensor of its values bit for bit.
int bfloat16Weights(MetalBackend &backend) {
  std::mt19937 rng(103);
  int failures = 0;
  for (const uint32_t K : {512u, 2048u})
    for (const uint32_t N : {16u, 256u}) {
      std::normal_distribution<float> normal(0.0f, 0.05f);
      std::vector<float> values(uint64_t{N} * K);
      for (float &v : values) v = bf16(normal(rng));
      const std::vector<__bf16> bits(values.begin(), values.end());
      const QuantizedSegment f32 = floatSegment(backend, values, N, K);
      const QuantizedSegment b16 = QuantizedSegment::rows(
          GGUF_FMT_BF16, N, K, upload(backend, bits.data(), bits.size() * 2, "gguf-bf16"));
      for (const FloatTile tile : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator}) {
        const bool accelerator = tile == FloatTile::NeuralAccelerator;
        int tileFailures = 0;
        for (const uint32_t rows : {1u, 7u, 16u, 33u, 263u, 2048u}) {
          if (rows == 2048 && (K != 2048 || N != 256)) continue;
          if (accelerator && (rows < 16 || !matrixTile(backend))) continue;
          const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{rows} * K, rng), "float-input");
          for (const FloatOutput type : {FloatOutput::BFloat16, FloatOutput::Float32}) {
            const uint32_t stride = N + 96, offset = 32;
            const uint64_t bytes = uint64_t{rows + 1} * stride * (type == FloatOutput::Float32 ? 4 : 2);
            const auto run = [&](const QuantizedSegment &weights) {
              MetalBuffer output = backend.allocateBuffer(bytes, BufferStorage::Shared, "float-output");
              std::memset(output.contents(), 0x7F, bytes);
              CommandGraph graph;
              splash::ops::addGgufFloat(graph, input, weights, output, rows, stride, offset, type, {tile});
              static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
              return output;
            };
            const MetalBuffer want = run(f32), got = run(b16);
            if (std::memcmp(want.contents(), got.contents(), bytes)) {
              printf("  float %s K=%u N=%u rows=%u %s: BF16 weights' outputs differ from the F32 tensor's FAIL\n",
                     accelerator ? "accelerator" : "simdgroup", K, N, rows,
                     type == FloatOutput::Float32 ? "f32" : "bf16");
              ++tileFailures;
            }
          }
        }
        printf("float %-11s K=%u N=%3u: BF16 weights give the F32 tensor's outputs bit for bit, bf16/f32 %s\n",
               accelerator ? "accelerator" : "simdgroup", K, N, tileFailures ? "FAIL" : "ok");
        failures += tileFailures;
      }
    }
  return failures;
}

// The F32 values the token gather decodes from rows of format f.
QuantizedSegment gatheredValues(MetalBackend &backend, Fmt f, uint32_t N, uint32_t K, const MetalBuffer &rows) {
  std::vector<uint32_t> ids(N);
  std::iota(ids.begin(), ids.end(), 0u);
  const MetalBuffer idBuffer = upload(backend, ids.data(), ids.size() * 4, "gguf-native-ids");
  const MetalBuffer values = backend.allocateBuffer(uint64_t{N} * K * 4, BufferStorage::Shared, "gguf-floats");
  CommandGraph graph;
  graph.add(std::string("gguf_embed_f32_") + kQuantFormats[f].name, {idBuffer, rows, values},
            GgufEmbedParams{N, N, K}, {(N * K + 255) / 256, 1, 1}, {256, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return QuantizedSegment::floats(N, K, values);
}

// Native rows of every quantized format give the outputs of the F32 values the gather decodes from them, bit for bit;
// a bf16 destination is refused. `draw` picks the weights and rows.
int nativeRowWeights(MetalBackend &backend, uint32_t draw) {
  std::mt19937 rng(107 + draw);
  int failures = 0;
  for (uint32_t f = 0; f < GGUF_FMT_COUNT; ++f) {
    if (float16(Fmt(f)) || !testedFormat(f)) continue;
    int formatFailures = 0;
    std::string ks;
    for (const uint32_t K : {96u, 160u, 512u, 2048u}) {
      if (K % kQuantFormats[f].block_elements) continue;
      ks += (ks.empty() ? "" : ",") + std::to_string(K);
      for (const uint32_t N : {16u, 256u}) {
        const std::vector<uint8_t> native = makeNative(Fmt(f), N, K, rng);
        const MetalBuffer rows = upload(backend, native.data(), native.size(), "gguf-native-rows");
        const QuantizedSegment f32 = gatheredValues(backend, Fmt(f), N, K, rows);
        const QuantizedSegment quantized = QuantizedSegment::rows(f, N, K, rows);
        for (const FloatTile tile : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator}) {
          const bool accelerator = tile == FloatTile::NeuralAccelerator;
          for (const uint32_t count : {1u, 7u, 16u, 33u, 263u, 2048u}) {
            if (count == 2048 && (K != 2048 || N != 256)) continue;
            if (accelerator && count < 16) continue;
            const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{count} * K, rng), "float-input");
            const uint32_t stride = N + 96, offset = 32;
            const uint64_t bytes = uint64_t{count + 1} * stride * 4;
            const auto run = [&](const QuantizedSegment &weights) {
              MetalBuffer output = backend.allocateBuffer(bytes, BufferStorage::Shared, "float-output");
              std::memset(output.contents(), 0x7F, bytes);
              CommandGraph graph;
              splash::ops::addGgufFloat(graph, input, weights, output, count, stride, offset, FloatOutput::Float32,
                                        {tile});
              static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
              return output;
            };
            const MetalBuffer want = run(f32), got = run(quantized);
            if (std::memcmp(want.contents(), got.contents(), bytes)) {
              printf("  float %s %s K=%u N=%u rows=%u: native rows' outputs differ from the F32 values' FAIL\n",
                     accelerator ? "accelerator" : "simdgroup", kQuantFormats[f].name, K, N, count);
              ++formatFailures;
            }
          }
          bool refused = false;
          try {
            CommandGraph graph;
            splash::ops::addGgufFloat(graph, bfloatBuffer(backend, activations(uint64_t{16} * K, rng), "float-input"),
                                      quantized, f32.plane0, 16, N, 0, FloatOutput::BFloat16, {tile});
          } catch (const std::invalid_argument &) {
            refused = true;
          }
          if (!refused) {
            printf("  float %s %s: a bf16 destination of native rows was accepted FAIL\n",
                   accelerator ? "accelerator" : "simdgroup", kQuantFormats[f].name);
            ++formatFailures;
          }
        }
      }
    }
    printf("float native %-7s K=%s N=16,256: the F32 values' outputs bit for bit, both tiles %s\n",
           kQuantFormats[f].name, ks.c_str(), formatFailures ? "FAIL" : "ok");
    failures += formatFailures;
  }
  return failures;
}

// Two projections of one input, native rows of one format or one beside F32 values, each write what they write alone.
int nativePairs(MetalBackend &backend) {
  std::mt19937 rng(109);
  constexpr uint32_t kQueryStride = 96, kKeyStride = 40;
  constexpr std::array<FloatTile, 2> kTiles{FloatTile::Simdgroup, FloatTile::NeuralAccelerator};
  int failures = 0;
  for (const auto &[f, K] : {std::pair{Fmt(GGUF_FMT_AF4G32), 160u}, std::pair{Fmt(GGUF_FMT_AF8G64), 2048u},
                             std::pair{Q80, 160u}}) {
    const std::vector<uint8_t> queryRows = makeNative(f, 64, K, rng), keyRows = makeNative(f, 24, K, rng);
    const QuantizedSegment query =
        QuantizedSegment::rows(f, 64, K, upload(backend, queryRows.data(), queryRows.size(), "pair-query"));
    const QuantizedSegment key =
        QuantizedSegment::rows(f, 24, K, upload(backend, keyRows.data(), keyRows.size(), "pair-key"));
    const QuantizedSegment floatKey = gatheredValues(backend, f, 24, K, key.plane0);
    for (const uint32_t rows : {1u, 16u, 33u, 263u}) {
      const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{rows} * K, rng), "pair-input");
      for (const FloatTile tile : kTiles) {
        if (rows < 16 && tile != FloatTile::Simdgroup) continue;
        for (const QuantizedSegment *second : {&key, &floatKey}) {
          const auto destination = [&](uint32_t stride) {
            MetalBuffer output =
                backend.allocateBuffer(uint64_t{rows + 1} * stride * 4, BufferStorage::Shared, "pair-output");
            std::memset(output.contents(), 0x7F, output.sizeBytes());
            return output;
          };
          const std::array<MetalBuffer, 4> outputs{destination(kQueryStride), destination(kKeyStride),
                                                   destination(kQueryStride), destination(kKeyStride)};
          const std::array<FloatProjection, 2> pair{FloatProjection{&query, outputs[0], kQueryStride, 32, {tile}},
                                                    FloatProjection{second, outputs[1], kKeyStride, 8, {tile}}};
          CommandGraph together, apart;
          splash::ops::addGgufFloat(together, input, pair, rows, FloatOutput::Float32);
          splash::ops::addGgufFloat(apart, input, query, outputs[2], rows, kQueryStride, 32, FloatOutput::Float32,
                                    {tile});
          splash::ops::addGgufFloat(apart, input, *second, outputs[3], rows, kKeyStride, 8, FloatOutput::Float32,
                                    {tile});
          const size_t dispatches = together.dispatches().size();
          for (const CommandGraph *graph : {&together, &apart})
            static_cast<void>(backend.submitCommandAsync(graph->dispatches()).wait());
          if (dispatches != (second == &key ? 1u : 2u) ||
              std::memcmp(outputs[0].contents(), outputs[2].contents(), outputs[0].sizeBytes()) ||
              std::memcmp(outputs[1].contents(), outputs[3].contents(), outputs[1].sizeBytes())) {
            printf("  native pair %s K=%u rows=%u %s, %s key: %zu dispatches, outputs differ from each projection's "
                   "own dispatch FAIL\n",
                   kQuantFormats[f].name, K, rows, tile == FloatTile::NeuralAccelerator ? "accelerator" : "simdgroup",
                   second == &key ? "native" : "F32", dispatches);
            ++failures;
          }
        }
      }
    }
  }
  printf("native pairs: one dispatch of one format and tile, two beside F32, each projection's outputs as alone %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// Two float projections of one input share a dispatch where they share a value type and a tile, and each writes what
// it writes alone.
int floatPairs(MetalBackend &backend) {
  std::mt19937 rng(113);
  constexpr uint32_t K = 512, kQueryStride = 96, kKeyStride = 40;
  constexpr std::array<FloatTile, 2> kTiles{FloatTile::Simdgroup, FloatTile::NeuralAccelerator};
  const auto name = [](FloatTile tile) { return tile == FloatTile::NeuralAccelerator ? "accelerator" : "simdgroup"; };
  const Tensor query = floating(backend, 64, K, 0.05f, rng), key = floating(backend, 24, K, 0.05f, rng);
  const std::vector<__bf16> bits(key.values.begin(), key.values.end());
  const QuantizedSegment bfloatKey = QuantizedSegment::rows(
      GGUF_FMT_BF16, 24, K, upload(backend, bits.data(), bits.size() * 2, "gguf-bf16"));
  int failures = 0;
  for (const uint32_t rows : {1u, 16u, 33u, 263u}) {
    const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{rows} * K, rng), "pair-input");
    for (const FloatTile queryTile : kTiles)
      for (const FloatTile keyTile : kTiles) {
        if (rows < 16 && (queryTile != FloatTile::Simdgroup || keyTile != FloatTile::Simdgroup)) continue;
        for (const FloatOutput type : {FloatOutput::BFloat16, FloatOutput::Float32})
          for (const QuantizedSegment *second : {&key.segment, &bfloatKey}) {
            // One row more than the dispatch writes, whose sentinel must survive.
            const auto destination = [&](uint32_t stride) {
              MetalBuffer output = backend.allocateBuffer(
                  uint64_t{rows + 1} * stride * (type == FloatOutput::Float32 ? 4 : 2), BufferStorage::Shared,
                  "pair-output");
              std::memset(output.contents(), 0x7F, output.sizeBytes());
              return output;
            };
            const std::array<MetalBuffer, 4> outputs{destination(kQueryStride), destination(kKeyStride),
                                                     destination(kQueryStride), destination(kKeyStride)};
            const std::array<FloatProjection, 2> pair{
                FloatProjection{&query.segment, outputs[0], kQueryStride, 32, {queryTile}},
                FloatProjection{second, outputs[1], kKeyStride, 8, {keyTile}}};
            CommandGraph together, apart;
            splash::ops::addGgufFloat(together, input, pair, rows, type);
            splash::ops::addGgufFloat(apart, input, query.segment, outputs[2], rows, kQueryStride, 32, type,
                                      {queryTile});
            splash::ops::addGgufFloat(apart, input, *second, outputs[3], rows, kKeyStride, 8, type, {keyTile});
            const size_t dispatches = together.dispatches().size();
            for (const CommandGraph *graph : {&together, &apart})
              static_cast<void>(backend.submitCommandAsync(graph->dispatches()).wait());
            if (dispatches != (second == &key.segment && queryTile == keyTile ? 1u : 2u) ||
                std::memcmp(outputs[0].contents(), outputs[2].contents(), outputs[0].sizeBytes()) ||
                std::memcmp(outputs[1].contents(), outputs[3].contents(), outputs[1].sizeBytes())) {
              printf("  float pair rows=%u %s, query %s, %s key %s: %zu dispatches, outputs %s FAIL\n", rows,
                     type == FloatOutput::Float32 ? "f32" : "bf16", name(queryTile),
                     second == &key.segment ? "F32" : "BF16", name(keyTile), dispatches,
                     "differ from each projection's own dispatch");
              ++failures;
            }
          }
      }
  }
  printf("float pairs: one dispatch of one value type and tile, two otherwise, each projection's outputs as alone %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// A float segment changes nothing the quantized segments of its projection write, nor the padding past the last one.
int floatSegments(MetalBackend &backend, uint32_t floatColumns) {
  std::mt19937 rng(127 + floatColumns);
  constexpr uint32_t K = 1024, N = 768, kFloatColumn = 512;
  const uint32_t covered = kFloatColumn + floatColumns;
  const Tensor q80 = quantized(backend, Q80, 256, K, rng), q4k = quantized(backend, Q4K, 256, K, rng);
  const Tensor gates = floating(backend, floatColumns, K, 0.05f, rng);
  const auto at = [](QuantizedSegment s, uint32_t offset) { s.columnOffset = offset; return s; };
  Projection full(N, K, splash::ops::BlockWeights{{at(q80.segment, 0),
      at(q4k.segment, 256), at(gates.segment, kFloatColumn)}});
  Projection quantizedOnly(N, K, splash::ops::BlockWeights{{at(q80.segment, 0), at(q4k.segment, 256)}});
  int failures = 0;
  for (const auto [family, cores] : {std::pair{9u, 0u}, std::pair{10u, 0u}, std::pair{10u, 1u}}) {
    DeviceCapabilities device = backend.capabilities();
    device.appleGpuFamily = family;
    if (cores) device.gpuCoreCount = cores;
    const Linear linear(device, splash::ops::Int8Activations::On, splash::ops::StepKind::Prefill);
    const auto check = [&](uint32_t rows, uint32_t storage, const std::string &label,
                           const std::function<void(CommandGraph &, MetalBuffer, const Projection &, MetalBuffer)> &add) {
      const std::vector<float> x = activations(uint64_t{storage} * K, rng);
      const MetalBuffer input = bfloatBuffer(backend, x, "segments-input");
      MetalBuffer y = zeros(backend, uint64_t{storage} * N * 2, "segments-output"),
                  reference = zeros(backend, uint64_t{storage} * N * 2, "segments-reference");
      std::memset(y.contents(), 0x7F, y.sizeBytes());
      std::memset(reference.contents(), 0x7F, reference.sizeBytes());
      CommandGraph graph;
      add(graph, input, full, y);
      add(graph, input, quantizedOnly, reference);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *got = static_cast<const uint16_t *>(y.contents()), *want = static_cast<const uint16_t *>(reference.contents());
      size_t differ = 0, outside = 0, written = 0;
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < N; ++c) {
          const uint64_t i = uint64_t{r} * N + c;
          if (c < kFloatColumn) differ += got[i] != want[i];
          else if (c >= covered) written += got[i] != 0x7F7F;
          else {
            const Dot d = dot(x.data() + uint64_t{r} * K, gates.row(c - kFloatColumn), K);
            __bf16 value;
            std::memcpy(&value, got + i, 2);
            const FloatTile tile = linear.floatPlan(rows, QuantizedSegment::floats(floatColumns, K, {})).tile;
            outside += !inside(float(value), d.value, floatBound(d, K, tile));
          }
        }
      if (differ || outside || written) {
        printf("  float segment %s family %u, %u cores, %u float columns: %zu quantized outputs differ, %zu float "
               "outputs outside the fp32 bound, %zu padding outputs written FAIL\n", label.c_str(), family,
               device.gpuCoreCount, floatColumns, differ, outside, written);
        ++failures;
      }
    };
    // The plan's staged tiles may split K and hold more rows than the step.
    const auto scratchFor = [&](const LinearPlan &plan) {
      const LinearScratchSize size = plan.scratchSize();
      return LinearScratch{zeros(backend, std::max<uint64_t>(size.input, 16), "scratch-input"),
                           zeros(backend, std::max<uint64_t>(size.sums, 16), "scratch-sums"),
                           zeros(backend, std::max<uint64_t>(size.partials, 16), "scratch-partials"),
                           zeros(backend, std::max<uint64_t>(size.counters, 16), "scratch-counters")};
    };
    const LinearMatrix matrix{N, K};
    for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH)) {
      const LinearPlan plan = linear.plan({matrix, lanes * 8, LinearEpilogue::None}, full);
      const LinearScratch scratch = scratchFor(plan);
      check(lanes * 8, plan.storageRows(), "decode B" + std::to_string(lanes),
            [&](CommandGraph &graph, MetalBuffer input, const Projection &p, MetalBuffer output) {
              static_cast<void>(linear.add(graph, {.input = input, .output = output, .scratch = scratch}, p,
                                           linear.plan(p, lanes * SPLASH_DRAFT_QUERY_ROWS)));
            });
    }
    for (const uint32_t rows : {1u, 24u, 33u, 263u}) {
      const LinearPlan plan = linear.plan({matrix, rows, LinearEpilogue::None}, full);
      const LinearScratch scratch = scratchFor(plan);
      check(rows, plan.storageRows(), "prefill rows=" + std::to_string(rows),
            [&](CommandGraph &graph, MetalBuffer input, const Projection &p, MetalBuffer output) {
              linear.addProjection(graph, input, p, output, rows, scratch);
            });
    }
  }
  printf("float segment: fused Q8_0|Q4_K|F32 (%u float columns) decode at the checked lanes of B1-%u (register, "
         "staged) and prefill 1/24/33/263 rows, both float tiles %s\n",
         floatColumns, SPLASH_MAXIMUM_BATCH_WIDTH, failures ? "FAIL" : "ok");
  return failures;
}

// A projection of float segments alone leaves the scratch table as it was, so a register plan chained after it
// prepares its own.
int floatOnlyChain(MetalBackend &backend) {
  std::mt19937 rng(131);
  constexpr uint32_t K = 1024, N = 256;
  const Tensor gates = floating(backend, N, K, 0.05f, rng), q4k = quantized(backend, Q4K, N, K, rng);
  const Projection floats(N, K, splash::ops::BlockWeights{{gates.segment}});
  const Projection blocks(N, K, splash::ops::BlockWeights{{q4k.segment}});
  DeviceCapabilities device = backend.capabilities();
  device.appleGpuFamily = 9;
  const Linear linear(device, splash::ops::Int8Activations::On, splash::ops::StepKind::Prefill);
  int failures = 0;
  for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH)) {
    const uint64_t rows = lanes * 8, bytes = rows * N * 2;
    const LinearPlan plan = linear.plan(blocks, lanes * SPLASH_DRAFT_QUERY_ROWS);
    const LinearScratchSize size = plan.scratchSize();
    const LinearScratch scratch{zeros(backend, size.input, "chain-table"), zeros(backend, size.sums, "chain-sums"),
                                zeros(backend, size.partials, "chain-partials"),
                                zeros(backend, size.counters, "chain-counters")};
    const LinearPlan floatPlan = linear.plan(floats, lanes * SPLASH_DRAFT_QUERY_ROWS);
    const uint64_t storage = std::max(plan.storageRows(), floatPlan.storageRows()), storageBytes = storage * N * 2;
    const MetalBuffer input = bfloatBuffer(backend, activations(storage * K, rng), "chain-input");
    const MetalBuffer scores = zeros(backend, storageBytes, "chain-scores"),
                      chained = zeros(backend, storageBytes, "chain-output"),
                      alone = zeros(backend, storageBytes, "chain-reference");
    CommandGraph graph, reference;
    const PreparedInput prepared =
        linear.add(graph, {.input = input, .output = scores, .scratch = scratch}, floats, floatPlan);
    static_cast<void>(
        linear.add(graph, {.input = input, .output = chained, .scratch = scratch, .prepared = prepared}, blocks, plan));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    static_cast<void>(linear.add(reference, {.input = input, .output = alone, .scratch = scratch}, blocks, plan));
    static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
    if (std::memcmp(chained.contents(), alone.contents(), bytes)) {
      printf("  float-only projection B%u: a register plan chained after it read another table FAIL\n", lanes);
      ++failures;
    }
  }
  printf("float-only projection: a register plan chained after it prepares its own table, at the checked lanes of "
         "B1-%u %s\n",
         SPLASH_MAXIMUM_BATCH_WIDTH, failures ? "FAIL" : "ok");
  return failures;
}

// The fp64 gate and up products of (row, expert), shared by every plan.
struct GateUp {
  std::vector<Dot> gate, up;
};

struct Stats {
  size_t outputs = 0, gateUpFlips = 0, downFlips = 0;
  // The worst |error| over sum |x w|.
  double gateUpWorst = 0, downWorst = 0;
};

// Without the slices suffix of the test's routing (ops::CompiledMoeRouting).
std::string_view withoutSlices(std::string_view name) {
  for (const std::string_view suffix :
       {kShape.compiledRouting()->activationSuffix, kShape.compiledRouting()->slicesSuffix})
    if (name.ends_with(suffix)) name = name.substr(0, name.size() - suffix.size());
  return name;
}

// `dispatch` with the shared slices' tiles in its down pass, for a combine that sums what the pass wrote.
ComputeDispatch sharedInDown(ComputeDispatch dispatch) {
  const std::string_view pass = withoutSlices(dispatch.pipelineName);
  if (pass.starts_with("moe_expert_") && pass.ends_with("_down")) dispatch.indirectThreadgroups = {};
  if (pass != "moe_combine_shared") return dispatch;
  dispatch.pipelineName = "moe_combine_vec";
  dispatch.constants = {};
  dispatch.buffers.resize(5);
  dispatch.bytes[0] = {5, dispatch.bytes[0].data, sizeof(MoeCombineParams)};
  dispatch.threadgroups = {static_cast<const MoeCombineParams *>(dispatch.bytes[0].data)->rows, kHidden / 256, 1};
  dispatch.threadsPerThreadgroup = {32, 1, 1};
  return dispatch;
}

// `graph` on the grids of every tile a step could fill, its gate/up pass split into gguf_moe_test.metal's gate and up
// on the staged tile, with a gather (of `gathers`) before one that reads its rows in place. int8 passes stay.
std::vector<ComputeDispatch> fullGridsTwoPasses(const CommandGraph &graph, const MetalBuffer &gate,
                                                std::deque<MoeGgufExpertParams> &passes, CommandGraph &gathers,
                                                const MetalBuffer &grouped) {
  constexpr std::string_view kMerged = "moe_expert_gguf_m", kMatrix = "moe_expert_gguf_matrix";
  std::vector<ComputeDispatch> dispatches;
  for (const ComputeDispatch &added : graph.dispatches()) {
    ComputeDispatch dispatch = sharedInDown(added);
    dispatch.indirectThreadgroups = {};
    if (dispatch.pipelineName.starts_with(kMatrix)) {
      dispatch.pipelineName = std::string(kMerged) + "32" + dispatch.pipelineName.substr(kMatrix.size());
      if (withoutSlices(dispatch.pipelineName).ends_with("_down")) dispatch.threadgroups.x = kHidden / GGUF_TILE_COLUMNS;
      if (withoutSlices(dispatch.pipelineName) == "moe_expert_gguf_m32_up") {
        gathers.add("moe_gather_rows",
                    {dispatch.buffers[0].buffer, dispatch.buffers[6].buffer, dispatch.buffers[1].buffer,
                     dispatch.buffers[2].buffer, grouped},
                    MoeGatherParams{kHidden, kRoutes}, {dispatch.threadgroups.y, kHidden / 256, 1});
        dispatches.push_back(gathers.dispatches().back());
        dispatch.buffers[0].buffer = grouped;
      }
    }
    const size_t merged = dispatch.pipelineName.rfind("_gate_up");
    if (merged == std::string::npos || dispatch.pipelineName.starts_with("moe_expert_int8_")) {
      dispatches.push_back(std::move(dispatch));
      continue;
    }
    require(dispatch.pipelineName.starts_with(kMerged), "a gate/up pass is not the GGUF experts'");
    const std::string rows = dispatch.pipelineName.substr(kMerged.size(), merged - kMerged.size());
    MoeGgufGateUpParams both;
    std::memcpy(&both, dispatch.bytes[0].data, sizeof(both));
    if (both.input_rows) {
      gathers.add("moe_gather_rows",
                  {dispatch.buffers[0].buffer, dispatch.buffers[12].buffer, dispatch.buffers[1].buffer,
                   dispatch.buffers[2].buffer, grouped},
                  MoeGatherParams{both.input_size, both.routes_per_row},
                  {dispatch.threadgroups.y, both.input_size / 256, 1});
      dispatches.push_back(gathers.dispatches().back());
    }
    for (const bool up : {false, true}) {
      ComputeDispatch pass = dispatch;
      pass.pipelineName = "gguf_moe_test_m" + rows + (up ? "_up" : "_gate") +
                          std::string(kShape.compiledRouting()->slicesSuffix) +
                          std::string(kShape.compiledRouting()->activationSuffix);
      pass.buffers.resize(3);
      if (both.input_rows) pass.buffers[0].buffer = grouped;
      for (uint32_t plane = 0; plane < 3; ++plane)
        pass.buffers.push_back({3 + plane, dispatch.buffers[(up ? 6 : 3) + plane].buffer});
      pass.buffers.push_back({6, up ? dispatch.buffers[9].buffer : gate});
      pass.buffers.push_back({7, gate});
      pass.buffers.push_back({8, dispatch.buffers[10].buffer});
      pass.buffers.push_back({9, dispatch.buffers[11].buffer});
      const MoeGgufExpertParams &params = passes.emplace_back(MoeGgufExpertParams{
          both.input_size, both.output_size, both.experts, up ? both.up_routed_format : both.gate_routed_format,
          up ? both.up_shared_format : both.gate_shared_format, both.floor_slots, both.chunk_slots, both.tiles});
      pass.bytes[0] = {10, &params, sizeof(params)};
      pass.constants = {params.routed_format, params.shared_format};
      pass.addresses.index = 11;
      pass.threadgroups.x = dispatch.threadgroups.x * GGUF_STAGED_COLUMNS / GGUF_TILE_COLUMNS;
      dispatches.push_back(std::move(pass));
    }
  }
  return dispatches;
}

// The byte every grouped route and grouped input holds before a run.
constexpr uint8_t kCanary = 0xa5;

bool untouched(const void *data, uint64_t bytes) {
  const auto *begin = static_cast<const uint8_t *>(data);
  return std::all_of(begin, begin + bytes, [](uint8_t byte) { return byte == kCanary; });
}

// Each grouped row's tile, UINT32_MAX where none holds it.
std::vector<uint32_t> rowTiles(const MoeScratch &scratch, const MoePlan &plan, const std::string &label) {
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const uint32_t tileCount = *static_cast<const uint32_t *>(scratch.tileCount.contents());
  std::vector<uint32_t> tileOf(uint64_t{plan.rows()} * kRoutes, UINT32_MAX);
  for (uint32_t tile = 0; tile < tileCount; ++tile)
    for (uint32_t row = 0; row < tiles[tile].rows; ++row) {
      const uint64_t grouped = uint64_t{tiles[tile].first_row} + row;
      require(grouped < tileOf.size() && tileOf[grouped] == UINT32_MAX,
              label + ": a tile's rows pass the routes' or another tile's");
      tileOf[grouped] = tile;
    }
  return tileOf;
}

// As many tiles as each expert's routes fill, their live rows packed in tile order, every route at a grouped row that
// names it back, and nothing written past the tiles' rows but the router's scores.
void checkGrouping(const MoeScratch &scratch, const MoePlan &plan, const std::string &label) {
  const uint32_t rows = plan.rows(), tileRows = plan.tileRows();
  const auto *selected = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
  const auto *routeRows = static_cast<const uint32_t *>(scratch.routeRows.contents());
  const auto *groupedRoutes = static_cast<const uint32_t *>(scratch.groupedRoutes.contents());
  const auto *groupedInput = static_cast<const uint8_t *>(scratch.groupedInput.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const uint32_t tileCount = *static_cast<const uint32_t *>(scratch.tileCount.contents());
  uint32_t packed = 0;
  for (uint32_t tile = 0; tile < tileCount; ++tile) {
    require(tiles[tile].rows > 0 && tiles[tile].rows <= tileRows, label + ": invalid tile live row count");
    require(tiles[tile].first_row == packed, label + ": a tile's rows do not follow the tile before it's");
    packed += tiles[tile].rows;
  }
  const std::vector<uint32_t> tileOf = rowTiles(scratch, plan, label);
  std::array<uint32_t, kExperts + kSharedSlices> routes{};
  for (uint32_t route = 0; route < rows * kRoutes; ++route) {
    require(selected[route] < routes.size(), label + ": invalid selected expert");
    ++routes[selected[route]];
    const uint32_t grouped = routeRows[route];
    require(grouped < packed && groupedRoutes[grouped] == route && tiles[tileOf[grouped]].expert == selected[route],
            label + ": grouped route mapping does not round-trip");
  }
  uint32_t occupied = 0;
  for (const uint32_t count : routes) occupied += (count + tileRows - 1) / tileRows;
  require(tileCount == occupied, label + ": tile count differs from per-expert occupancy");
  require(untouched(groupedRoutes + packed, scratch.groupedRoutes.sizeBytes() - uint64_t{packed} * sizeof(uint32_t)),
          label + ": the grouping wrote past the tiles' rows");
  const uint64_t rowBytes = uint64_t{kHidden} * 2,
                 scoreBytes = uint64_t{rows} * kShape.routerWidth() * 4;
  for (uint64_t grouped = packed; grouped < scratch.groupedInput.sizeBytes() / rowBytes; ++grouped)
    require(grouped * rowBytes < scoreBytes || untouched(groupedInput + grouped * rowBytes, rowBytes),
            label + ": the gather wrote past the tiles' rows");
}

// columnTile: whether the route's tile ran the column tile.
struct MoeRun {
  std::vector<uint16_t> output;
  std::vector<bool> column;
};
std::vector<bool> columnRoutes(const MoeScratch &scratch, const MoePlan &plan, const std::string &label) {
  const uint32_t routes = plan.rows() * kRoutes;
  const auto *routeRows = static_cast<const uint32_t *>(scratch.routeRows.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const std::vector<uint32_t> tileOf = rowTiles(scratch, plan, label);
  std::vector<bool> column(routes);
  for (uint32_t route = 0; route < routes; ++route)
    column[route] = moe_column_tile(tiles, tileOf[routeRows[route]]);
  return column;
}
// Rows whose routes ran the same tile kinds must be bitwise equal; `acrossKinds` counts the others.
struct RowComparison {
  uint32_t compared = 0, differ = 0, acrossKinds = 0;
};
RowComparison compareRows(const MoeRun &a, const MoeRun &b, uint32_t rows) {
  RowComparison c;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto routes = [&](const MoeRun &run) { return run.column.begin() + uint64_t{r} * kRoutes; };
    if (!std::equal(routes(a), routes(a) + kRoutes, routes(b))) {
      ++c.acrossKinds;
      continue;
    }
    const auto row = [&](const MoeRun &run) { return run.output.begin() + uint64_t{r} * kHidden; };
    ++c.compared;
    c.differ += !std::equal(row(a), row(a) + kHidden, row(b));
  }
  return c;
}
// `previous` is the chunk before, whose tile kinds a narrow chunk shares more often than the widest's.
RowComparison compareChunks(const MoeRun &run, const MoeRun &widest, const MoeRun &previous, uint32_t rows,
                            const std::string &label) {
  RowComparison sum;
  for (const MoeRun *other : {&widest, &previous}) {
    if (other == &previous && previous.output.size() == widest.output.size()) continue;
    const RowComparison c = compareRows(run, *other, rows);
    if (c.differ)
      printf("  %s: %u rows differ from the %u-row chunk FAIL\n", label.c_str(), c.differ,
             uint32_t(other->output.size() / kHidden));
    sum.compared += c.compared;
    sum.differ += c.differ;
    sum.acrossKinds += c.acrossKinds;
  }
  return sum;
}
// The same plan again on fresh scratch routes every row alike, so that every row must compare: it keeps the comparison
// from testing nothing. Returns the failures.
int compareRepeat(const MoeRun &first, const MoeRun &again, const std::string &label) {
  const uint32_t rows = uint32_t(first.output.size() / kHidden);
  const RowComparison c =
      again.output.size() == first.output.size() ? compareRows(again, first, rows) : RowComparison{};
  if (c.compared == rows && !c.differ) return 0;
  printf("  %s: a repeat of the run compared %u of its %u rows bitwise, %u differ FAIL\n", label.c_str(), c.compared,
         rows, c.differ);
  return 1;
}

// A product times an expert's scale, with its error bounds.
Dot scaled(const Dot &d, double s) { return {d.value * s, d.magnitude * s, d.inputs * s, d.largest}; }

// int8 activations add at most half a step, max|x| / 127 of `group` inputs, times the sum of its |w|.
double int8ActivationError(const float *x, const float *w, uint32_t K, uint32_t group = GGUF_PREFILL_INT8_GROUP) {
  double error = 0;
  for (uint32_t g = 0; g < K; g += group) {
    double largest = 0, weights = 0;
    for (uint32_t k = g; k < g + group; ++k) {
      largest = std::max(largest, double(std::fabs(x[k])));
      weights += std::fabs(w[k]);
    }
    error += largest / 254.0 * weights;
  }
  return error;
}

bool chainedPass(std::string_view pipeline) {
  const std::string_view pass = withoutSlices(pipeline);
  return pass.ends_with("_chained") || pass.ends_with("_chained_mixed");
}

std::vector<uint8_t> bytesOf(const MetalBuffer &buffer, uint64_t bytes) {
  const auto *begin = static_cast<const uint8_t *>(buffer.contents());
  return {begin, begin + bytes};
}

// The times runPlan repeats a step.
int repeats = 2;

// One plan's run against the fp64 model; chained passes poll `polls` times (MoeGgufChainedParams).
MoeRun runPlan(MetalBackend &backend, const Model &m, Buffers &b, const MoePlan &plan,
               std::map<std::pair<uint32_t, uint32_t>, GateUp> &products, Stats &stats, const std::string &label,
               bool twoPasses = true, uint32_t polls = MOE_CHAINED_POLLS) {
  const uint32_t rows = plan.rows();
  allocate(backend, b, plan);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  for (const MetalBuffer *buffer : {&b.moe.scratch.groupedRoutes, &b.moe.scratch.groupedInput})
    std::memset(buffer->contents(), kCanary, buffer->sizeBytes());
  // The grouping must zero the chained passes' counters.
  std::memset(b.moe.scratch.tileCount.contents(), 0xff, b.moe.scratch.tileCount.sizeBytes());
  CommandGraph graph;
  splash::test::addMoeStep(graph, b.moe, m.weights, plan);
  std::vector<ComputeDispatch> step(graph.dispatches().begin(), graph.dispatches().end());
  MoeGgufChainedParams chained{};
  for (ComputeDispatch &dispatch : step)
    if (chainedPass(dispatch.pipelineName)) {
      std::memcpy(&chained, dispatch.bytes[0].data, sizeof(chained));
      chained.polls = polls;
      dispatch.bytes[0].data = &chained;
    }
  static_cast<void>(backend.submitCommandAsync(step).wait());
  // Where the combine ran the shared slices' down products: bitwise a step whose down pass writes them.
  const bool sharedApart = std::ranges::any_of(
      step, [](const ComputeDispatch &d) { return withoutSlices(d.pipelineName) == "moe_combine_shared"; });
  if (sharedApart) {
    const std::vector<uint8_t> combined = bytesOf(b.moe.output, uint64_t{rows} * kHidden * 2);
    std::vector<ComputeDispatch> whole;
    for (const ComputeDispatch &dispatch : step) whole.push_back(sharedInDown(dispatch));
    static_cast<void>(backend.submitCommandAsync(whole).wait());
    require(combined == bytesOf(b.moe.output, combined.size()),
            label + ": the output differs from the down pass's shared products'");
  }
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *routing = static_cast<const float *>(b.moe.scratch.routingWeights.contents());
  const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
  const auto *intermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  const auto *down = static_cast<const __bf16 *>(b.moe.scratch.expertOutput.contents());
  const auto *output = static_cast<const __bf16 *>(b.moe.output.contents());
  const uint32_t tiles = *static_cast<const uint32_t *>(b.moe.scratch.tileCount.contents());
  require(tiles <= plan.maximumTiles(), label + ": tile count exceeds its bound");
  checkGrouping(b.moe.scratch, plan, label);
  // Each pass runs on the live tiles' grid.
  uint32_t gateUpPasses = 0, downPasses = 0;
  bool int8 = false, coded8 = false;
  for (const ComputeDispatch &dispatch : graph.dispatches()) {
    const uint32_t *grid = nullptr;
    if (const MetalBuffer &buffer = dispatch.indirectThreadgroups.buffer)
      grid = static_cast<const uint32_t *>(buffer.contents()) + dispatch.indirectThreadgroups.offsetBytes / 4;
    const bool chainedGrid = chainedPass(dispatch.pipelineName);
    const uint32_t live = sharedApart && withoutSlices(dispatch.pipelineName).ends_with("_down")
                              ? tiles - kSharedSlices * ((rows + plan.tileRows() - 1) / plan.tileRows())
                              : tiles;
    require(dispatch.pipelineName.starts_with("moe_expert_") == (grid != nullptr) &&
                (!grid || ((chainedGrid ? grid[0] == dispatch.threadgroups.x / plan.maximumTiles() * tiles &&
                                              grid[1] == 1 && dispatch.threadgroups.y == 1
                                        : grid[0] == dispatch.threadgroups.x && grid[1] == live &&
                                              dispatch.threadgroups.y == plan.maximumTiles()) &&
                           grid[2] == 1)),
            label + ": " + dispatch.pipelineName + " runs another grid than its live tiles");
    const std::string_view pass = withoutSlices(dispatch.pipelineName);
    gateUpPasses += pass.ends_with("_up") || pass.ends_with("_gate_up_mixed") || chainedGrid;
    downPasses += pass.ends_with("_down") || chainedGrid;
    int8 |= pass.starts_with("moe_expert_int8_") && pass.ends_with("_up");
    coded8 |= pass.starts_with("moe_expert_int8_") && pass.ends_with("_down");
  }
  require(gateUpPasses == 1 && downPasses == 1 && (int8 || !coded8 || !kShape.gated()),
          label + ": gate and up do not run in one pass before down");
  // A coded intermediate holds each group's scale beside the scale times the sum of its codes, without a gate as
  // unsigned codes and a MoeInt8Block for each MOE_INT8_BLOCK.
  const uint32_t routes = rows * kRoutes;
  const auto *codes = static_cast<const int8_t *>(b.moe.scratch.expertIntermediate.contents());
  const auto *scales = reinterpret_cast<const float *>(codes + uint64_t{routes} * kIntermediate);
  static_assert(MOE_INT8_RUN == GGUF_PREFILL_INT8_GROUP);
  const auto coded = [&](uint32_t grouped, uint32_t n) {
    const uint32_t k = n % GGUF_PREFILL_INT8_GROUP;
    const auto *group = codes + uint64_t{grouped} * kIntermediate + n - k;
    return kShape.gated() ? int(group[gguf_int8_rows_position(k)]) : int(uint8_t(group[moe_int8_position(k)]));
  };
  const auto groupScale = [&](uint32_t grouped, uint32_t n) {
    return scales + 2 * (kShape.gated() ? uint64_t{n / GGUF_PREFILL_INT8_GROUP} * routes + grouped
                                        : uint64_t{grouped} * (kIntermediate / MOE_INT8_BLOCK) + n / MOE_INT8_BLOCK);
  };
  // An unsigned weight's code stands for 127.5 less.
  const uint32_t group = kShape.gated() ? GGUF_PREFILL_INT8_GROUP : MOE_INT8_BLOCK;
  for (uint32_t grouped = 0; coded8 && grouped < routes; ++grouped)
    for (uint32_t n = 0; n < kIntermediate; n += group) {
      int sum = 0;
      for (uint32_t k = 0; k < group; ++k) sum += coded(grouped, n + k);
      const float *scale = groupScale(grouped, n), carried = scale[0] * float(sum) * (kShape.gated() ? 1.0F : -127.5F);
      require(std::fabs(scale[1] - carried) <= std::ldexp(std::fabs(carried), kShape.gated() ? -100 : -22),
              label + ": a group's scale does not carry its codes' sum");
    }
  for (uint32_t r = 0; r < rows; ++r) {
    const float *x = b.input.data() + uint64_t{r} * kHidden;
    const uint32_t routerInputs = m.router.columns;
    const float *routerRow = (b.routerInput.empty() ? b.input : b.routerInput).data() + uint64_t{r} * routerInputs;
    // The fp64 top-k by descending key, then id; fp32 scores may reorder only experts within their error bounds.
    const auto sigmoid = [](double value) { return 1.0 / (1.0 + std::exp(-value)); };
    std::array<double, kExperts> score{}, bound{}, key{}, keyBound{};
    for (uint32_t e = 0; e < kExperts; ++e) {
      const Dot d = dot(routerRow, m.router.row(e), routerInputs);
      score[e] = d.value;
      bound[e] = floatBound(d, routerInputs, plan.configuration().router.tile);
      key[e] = kShape.selectionBias ? sigmoid(score[e]) + m.bias[e] : score[e];
      keyBound[e] = kShape.selectionBias ? bound[e] / 4 + std::ldexp(1.0, -22) : bound[e];
    }
    std::array<uint32_t, kExperts> order;
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t c) {
      return key[a] != key[c] ? key[a] > key[c] : a < c;
    });
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      const uint32_t got = selected[r * kRoutes + rank], want = order[rank];
      require(got == want || std::fabs(key[got] - key[want]) <= keyBound[got] + keyBound[want],
              label + ": row " + std::to_string(r) + " routes expert " + std::to_string(got) + " at rank " +
                  std::to_string(rank) + ", fp64 ranks " + std::to_string(want));
    }
    // A softmax weight moves by at most twice the largest score error, a sigmoid by its own, over a sum by twice it.
    const auto routed = [&](uint32_t rank) { return selected[r * kRoutes + rank]; };
    const auto weight = [&](uint32_t rank) {
      return kShape.router == splash::ops::MoeRouter::Softmax ? std::exp(score[routed(rank)] - score[routed(0)])
                                                              : sigmoid(score[routed(rank)]);
    };
    double denominator = 0, scoreError = 0;
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      denominator += weight(rank);
      scoreError = std::max(scoreError, bound[routed(rank)]);
    }
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      const double want = weight(rank) / denominator * kShape.routedScale;
      require(std::fabs(routing[r * kRoutes + rank] - want) <= want * (2 * scoreError + std::ldexp(1.0, -18)),
              label + ": routing weight of row " + std::to_string(r) + " differs from the fp64 router's");
    }
    double sharedWeight = 1, sharedError = 0;
    if (kShape.sharedGate) {
      const Dot gate = dot(x, m.sharedGate.row(0), kHidden);
      sharedWeight = sigmoid(gate.value);
      sharedError = sharedWeight * (floatBound(gate, kHidden) + std::ldexp(1.0, -18));
    }
    for (uint32_t slice = 0; slice < kSharedSlices; ++slice)
      require(selected[r * kRoutes + kTopK + slice] == kExperts + slice &&
                  std::fabs(routing[r * kRoutes + kTopK + slice] - sharedWeight) <= sharedError,
              label + ": shared slice " + std::to_string(slice) + " route of row " + std::to_string(r) +
                  " is wrong");

    // Down runs over the GPU's own intermediate, the weighted sum over the GPU's outputs.
    std::vector<double> expected(kHidden), magnitude(kHidden);
    for (uint32_t c = 0; c < kHidden; ++c) expected[c] = b.residual[uint64_t{r} * kHidden + c];
    for (uint32_t slot = 0; slot < kRoutes; ++slot) {
      const uint32_t route = r * kRoutes + slot, expert = selected[route], grouped = routeRows[route];
      const bool isShared = expert >= kExperts;
      // Among the routed experts or the shared slices.
      const uint64_t place = isShared ? expert - kExperts : expert;
      GateUp &gu = products[{r, expert}];
      if (gu.gate.empty())
        for (uint32_t n = 0; n < kIntermediate; ++n) {
          const uint64_t row = place * kIntermediate + n;
          gu.gate.push_back(kShape.gated() ? dot(x, (isShared ? m.shared[0] : m.routed[0]).row(row), kHidden) : Dot{});
          gu.up.push_back(dot(x, (isShared ? m.shared[1] : m.routed[1]).row(row), kHidden));
        }
      std::vector<float> h(kIntermediate);
      for (uint32_t n = 0; n < kIntermediate; ++n) {
        const Dot g = scaled(gu.gate[n], m.scale(0, expert)), u = scaled(gu.up[n], m.scale(1, expert));
        const uint64_t weightRow = place * kIntermediate + n;
        const double eg = !kShape.gated() ? 0
                          : int8 ? projectionBound(g, false) +
                                     m.scale(0, expert) * int8ActivationError(
                                                              x, (isShared ? m.shared[0] : m.routed[0]).row(weightRow),
                                                              kHidden)
                               : projectionBound(g, true);
        const Tensor &ups = isShared ? m.shared[1] : m.routed[1];
        const double eu = !int8 ? projectionBound(u, true)
                                : projectionBound(u, false) +
                                      m.scale(1, expert) * int8ActivationError(x, ups.row(weightRow), kHidden, group);
        // Over the gate's interval, its minimum inside where the interval holds it, times the up interval.
        const double g0 = bf16(g.value - eg), g1 = bf16(g.value + eg);
        double s0 = std::min(gateFactor(g0), gateFactor(g1)), s1 = std::max(gateFactor(g0), gateFactor(g1));
        if (g0 < kGateArgmin && g1 > kGateArgmin) s0 = gateFactor(kGateArgmin);
        double lo = 1e300, hi = -1e300;
        for (const double sc : {s0, s1})
          for (const double uc : {upFactor(activated(u.value - eu)), upFactor(activated(u.value + eu))}) {
            lo = std::min(lo, uc * sc);
            hi = std::max(hi, uc * sc);
          }
        // Codes hold the value to within half a step of their group.
        const double step8 = coded8 ? groupScale(grouped, n)[0] : 0;
        const double slack = std::ldexp(std::max(std::fabs(lo), std::fabs(hi)), -8) + 1e-7 + 0.5001 * step8;
        const float got = coded8 ? float(coded(grouped, n)) * groupScale(grouped, n)[0]
                                 : float(intermediate[uint64_t{grouped} * kIntermediate + n]);
        h[n] = got;
        const double exact = upFactor(activated(u.value)) * gateFactor(bf16(g.value));
        if (!(got >= bf16(lo - slack) && got <= bf16(hi + slack)))
          fail(label + ": gate/up of row " + std::to_string(r) + " expert " + std::to_string(expert) + " column " +
               std::to_string(n) + ": " + std::to_string(got) + " outside [" + std::to_string(lo) + ", " +
               std::to_string(hi) + "]");
        stats.gateUpFlips += got != bf16(exact);
        // First order in the products' magnitudes, |gate(g) up'(u)| sum|x w_u| + |up(u) gate'(g)| sum|x w_g|.
        const double step = 1e-6 * (1.0 + std::fabs(g.value) + std::fabs(u.value));
        const double gateSlope = (gateFactor(g.value + step) - gateFactor(g.value - step)) / (2 * step);
        const double upSlope = (upFactor(u.value + step) - upFactor(u.value - step)) / (2 * step);
        const double scale = std::fabs(gateFactor(g.value) * upSlope) * u.magnitude +
                             std::fabs(upFactor(u.value) * gateSlope) * g.magnitude + 1e-30;
        stats.gateUpWorst = std::max(stats.gateUpWorst, std::fabs(got - exact) / scale);
      }
      for (uint32_t n = 0; n < kHidden; ++n) {
        const uint64_t row = place * kHidden + n;
        const float *w = (isShared ? m.shared[2] : m.routed[2]).row(row);
        const Dot y = scaled(dot(h.data(), w, kIntermediate), m.scale(2, expert));
        const double e = projectionBound(y, !coded8);
        const float got = float(down[uint64_t{grouped} * kHidden + n]);
        if (!inside(got, y.value, e))
          fail(label + ": down of row " + std::to_string(r) + " expert " + std::to_string(expert) + " column " +
               std::to_string(n) + ": " + std::to_string(got) + " outside fp64 " + std::to_string(y.value) + " +- " +
               std::to_string(e));
        stats.downFlips += got != bf16(y.value);
        stats.downWorst = std::max(stats.downWorst, std::fabs(got - y.value) / y.magnitude);
        ++stats.outputs;
        const double weight = routing[route];
        expected[n] += weight * got;
        magnitude[n] += std::fabs(weight * got);
      }
    }
    for (uint32_t c = 0; c < kHidden; ++c) {
      const double e = std::ldexp(magnitude[c] + std::fabs(b.residual[uint64_t{r} * kHidden + c]), -21);
      const float got = float(output[uint64_t{r} * kHidden + c]);
      require(inside(got, expected[c], e), label + ": output of row " + std::to_string(r) + " column " +
                                               std::to_string(c) + " differs from the weighted expert sum");
    }
  }
  MoeRun result{std::vector<uint16_t>(uint64_t{rows} * kHidden), columnRoutes(b.moe.scratch, plan, label)};
  std::memcpy(result.output.data(), output, result.output.size() * 2);
  // Bitwise the same dispatches again, whose atomics order the routes anew, and every tile's grids in two passes.
  for (int repeat = 0; repeat < repeats; ++repeat) {
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    static_cast<void>(backend.submitCommandAsync(step).wait());
    require(!std::memcmp(result.output.data(), output, result.output.size() * 2),
            label + ": the output differs from a repeat of the run");
  }
  if (!twoPasses || (plan.configuration().matrixTile && readByEntry(m))) return result;
  std::deque<MoeGgufExpertParams> passes;
  // As many rows as a gather writes.
  const uint64_t tileRows = uint64_t{routes} + plan.tileRows() - 1;
  const MetalBuffer gate = zeros(backend, tileRows * kIntermediate * 2, "moe-two-pass-gate");
  const MetalBuffer grouped = zeros(backend, tileRows * kHidden * 2, "moe-two-pass-grouped");
  CommandGraph gathers;
  const std::vector<ComputeDispatch> reference = fullGridsTwoPasses(graph, gate, passes, gathers, grouped);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  static_cast<void>(backend.submitCommandAsync(reference).wait());
  require(!std::memcmp(result.output.data(), output, result.output.size() * 2),
          label + ": the output differs from the full grids' and two gate/up passes'");
  return result;
}

// Each buffer and weight a decode and a prefill plan reach is refused one element short, a chunk's region where the
// chunks are made (ExpertChunks::of), and a block without chunks or with another block's by its MoE.
void bufferExtents(MetalBackend &backend) {
  std::mt19937 rng(137);
  const MoeShape shape = kShape;
  const Model m = makeModel(backend, shape, 0, false, rng);
  Buffers b;
  b.moe.input = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-input");
  b.moe.residual = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const std::vector<MoePlan> plans{MoE::plan(shape, SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8}),
                                   MoE::plan(shape, 33, MoeConfig{MoeExpertTile::M32})};
  for (const MoePlan &plan : plans) {
    allocate(backend, b, plan);
    splash::test::requireMoeExtents(backend, b.moe, m.weights, plan);
  }
  const MoePlan plan = MoE::plan(shape, 33, MoeConfig{MoeExpertTile::M32});
  allocate(backend, b, plan);
  const BlockMoeWeights &blocks = m.weights;
  const uint32_t floorSlots = kMultiChunkFloorSlots, chunkSlots = kMultiChunkSlots;
  const BlockMoeWeights chunked = chunkedWeights(backend, m, floorSlots, chunkSlots);
  const BlockMoeWeights chunkedPlane1 =
      chunkedWeights(backend, makeModel(backend, shape, Q5K, false, rng), floorSlots, chunkSlots);
  const auto chunksOf = [](const BlockMoeWeights &weights, std::vector<MetalBuffer> planes, uint32_t floor,
                           uint32_t elastic) {
    return ExpertChunks::of(std::move(planes), floor, elastic, weights.slots, weights.gate.routed, weights.up.routed,
                            weights.down.routed);
  };
  // `buffer`, which `with` puts into the block `base`, one element short.
  const auto requireWeightExtent = [&](const BlockMoeWeights &base, const MetalBuffer &buffer, uint64_t bytes,
                                       uint64_t element, const std::string &name, const auto &with) {
    splash::test::requireExtent(backend, buffer, bytes, element, name, [&](CommandGraph &graph, const MetalBuffer &view) {
      BlockMoeWeights changed = base;
      with(changed, view);
      splash::test::addMoeStep(graph, b.moe, changed, plan);
    });
  };
  for (const auto &[member, name, z] : {std::tuple{&BlockMoeWeights::gate, "gate", 0u},
                                        std::tuple{&BlockMoeWeights::up, "up", 1u},
                                        std::tuple{&BlockMoeWeights::down, "down", 2u}}) {
    if (!shape.gated() && z == 0) continue;
    // Without a shared expert its planes have no format either.
    if (kSharedSlices) {
      const QuantizedSegment &tensor = (blocks.*member).shared;
      const QuantFormat &format = kQuantFormats[tensor.formatId];
      const uint64_t groups = uint64_t{tensor.outputSize} * (tensor.inputSize / 32);
      for (const auto &[plane, planeName, unitBytes, units] :
           {std::tuple{&QuantizedSegment::plane0, " plane0", format.plane0_bytes, groups},
            std::tuple{&QuantizedSegment::plane1, " plane1", format.plane1_bytes, groups},
            std::tuple{&QuantizedSegment::meta, " meta", format.meta_bytes, groups / format.meta_groups}}) {
        if (!unitBytes) continue;
        requireWeightExtent(blocks, tensor.*plane, units * unitBytes, unitBytes,
                            std::string("MoE shared ") + name + planeName,
                            [&](BlockMoeWeights &changed, const MetalBuffer &view) {
                              (changed.*member).shared.*plane = view;
                            });
      }
    }
    for (const BlockMoeWeights *weights : {&chunked, &chunkedPlane1}) {
      const QuantizedSegment &routed = (weights->*member).routed;
      const QuantFormat &routedFormat = kQuantFormats[routed.formatId];
      const uint64_t slotGroups = uint64_t{routed.outputSize / weights->slots} * (routed.inputSize / 32);
      const std::vector<MetalBuffer> &planes = *weights->chunks.planes();
      for (uint32_t chunk = 0, first = 0; first < weights->slots; first += chunk++ ? chunkSlots : floorSlots) {
        const uint64_t held = std::min(chunk ? chunkSlots : floorSlots, weights->slots - first);
        for (const auto &[plane, planeName, unitBytes, units] :
             {std::tuple{0u, " plane0", routedFormat.plane0_bytes, slotGroups},
              std::tuple{1u, " plane1", routedFormat.plane1_bytes, slotGroups},
              std::tuple{2u, " meta", routedFormat.meta_bytes, slotGroups / routedFormat.meta_groups}}) {
          if (!unitBytes) continue;
          const size_t entry = size_t{chunk} * MOE_EXPERT_CHUNK_ADDRESSES + z * 3 + plane;
          requireWeightExtent(*weights, planes[entry], held * units * unitBytes, unitBytes,
                              std::string("MoE expert ") + name + " chunk " + std::to_string(chunk) + planeName,
                              [&](BlockMoeWeights &changed, const MetalBuffer &view) {
                                std::vector<MetalBuffer> replaced = planes;
                                replaced[entry] = view;
                                changed.chunks = chunksOf(changed, std::move(replaced), floorSlots, chunkSlots);
                              });
        }
      }
    }
  }
  // A missing last chunk, chunks of no slots or of more than their views hold, and a list that ends inside a chunk.
  const std::vector<MetalBuffer> &planes = *chunked.chunks.planes();
  const auto refused = [&](std::vector<MetalBuffer> changed, uint32_t floor, uint32_t elastic,
                           std::string_view expected, const std::string &what) {
    splash::test::rejects([&] { static_cast<void>(chunksOf(chunked, std::move(changed), floor, elastic)); },
                          expected, "MoE expert chunks that " + what + " were made");
  };
  refused({planes.begin(), planes.end() - MOE_EXPERT_CHUNK_ADDRESSES}, floorSlots, chunkSlots,
          "MoE expert chunks hold", "hold fewer slots than the block");
  refused(planes, 0, chunkSlots, "MoE expert chunks hold", "have a floor of no slots");
  refused(planes, floorSlots, 0, "MoE expert chunks hold", "have elastic chunks of no slots");
  const std::string first = std::string("MoE expert ") + (shape.gated() ? "gate" : "up");
  refused(planes, floorSlots + 1, chunkSlots, first + " chunk 0 plane0 buffer holds",
          "have a floor of more slots than the floor chunk's views");
  refused(planes, floorSlots, chunkSlots + 1, first + " chunk 1 plane0 buffer holds",
          "have elastic chunks of more slots than their views");
  refused({planes.begin(), planes.end() - 1}, floorSlots, chunkSlots, "MoE expert chunks take",
          "end inside a chunk");
  for (const auto &[chunks, expected, what] :
       {std::tuple{ExpertChunks{}, "MoE routed experts have no chunks", "no chunks"},
        std::tuple{chunkedPlane1.chunks, "MoE expert chunks were checked for another block",
                   "chunks checked for another block"}}) {
    BlockMoeWeights changed = chunked;
    changed.chunks = chunks;
    CommandGraph graph;
    splash::test::rejects([&] { splash::test::addMoeStep(graph, b.moe, changed, plan); }, expected,
                          std::string("a block's MoE with ") + what + " was accepted");
    require(graph.empty(), std::string("a block's MoE with ") + what + " encoded a dispatch");
  }
  if (shape.sharedGate)
    requireWeightExtent(blocks, blocks.sharedScalarGate.plane0, uint64_t{kHidden} * 4, 4,
                        "MoE shared scalar gate weight", [](BlockMoeWeights &changed, const MetalBuffer &view) {
                          changed.sharedScalarGate.plane0 = view;
                        });
}

// Buffers of the rows b.input and b.residual, and of their outputs.
void uploadRows(MetalBackend &backend, Buffers &b) {
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, b.input.size() * 2, "moe-output");
  if (!b.routerInput.empty()) b.moe.routerInput = bfloatBuffer(backend, b.routerInput, "moe-router-input");
}
Buffers randomRows(MetalBackend &backend, uint32_t rows, std::mt19937 &rng) {
  Buffers b;
  b.input = activations(uint64_t{rows} * kHidden, rng);
  b.residual = activations(uint64_t{rows} * kHidden, rng);
  for (float &v : b.residual) v = bf16(0.1f * v);
  // Sums past 700, where a fast tanh of a sixteenth is NaN.
  if (!kShape.gated())
    for (uint32_t k = 0; k < kHidden; ++k) b.input[k] = bf16(4096.0f * b.input[k]);
  uploadRows(backend, b);
  return b;
}
// The output rows of one step on fresh scratch.
std::vector<uint16_t> stepOutput(MetalBackend &backend, Buffers &b, const BlockMoeWeights &weights,
                                 const MoePlan &plan) {
  allocate(backend, b, plan);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  CommandGraph graph;
  splash::test::addMoeStep(graph, b.moe, weights, plan);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
  return {output, output + uint64_t{plan.rows()} * kHidden};
}

// The int8 passes, each where its experts' formats take int8 rows, inside the int8 rule's interval; without int8Passes
// the bf16 passes run.
int int8Experts(MetalBackend &backend) {
  std::mt19937 rng(139);
  int failures = 0;
  if (splash::ops::Linear(backend.capabilities(), splash::ops::Int8Activations::On, splash::ops::StepKind::Prefill)
          .calibration().projection.prefillInt8Inputs == splash::ops::kNever) {
    printf("int8 passes: not run here (the device's family does not run the int8 prefill tile)\n");
    return 0;
  }
  Buffers b = randomRows(backend, kMaximumRows, rng);
  // Routed gate and up, routed down, shared; the blocks of 256 inputs need whole ones.
  std::vector<std::array<const char *, 3>> sets{{"af4g64", "af5g64", "af5g64"}, {"af3g64", "af4g64", "af4g64"},
                                                {"iq4nl", "af5g64", "q80"}};
  if (kHidden % 256 == 0 && kIntermediate % 256 == 0)
    sets.insert(sets.end(), {{"q4k", "q5k", "q80"}, {"iq3xxs", "iq4xs", "iq2xxs"}, {"q5k", "q6k", "iq4xs"}});
  // Without a gate each pass takes int8 rows by its own format, and codes the intermediate where the down pass does.
  if (!kShape.gated())
    sets = {{"iq1s", "iq1m", "q80"},   {"iq3s", "iq1s", "q80"},    {"q4k", "iq1m", "q80"},     {"mxfp4", "iq1s", "q80"},
            {"iq1s", "iq3xxs", "q80"}, {"iq1m", "mxfp4", "q80"},   {"iq2s", "iq2xxs", "q80"}, {"iq2xxs", "iq3s", "q80"},
            {"iq3xxs", "iq2s", "q80"}};
  for (const auto &[gateUp, down, shared] : sets) {
    const Fmt g = fmtNamed(gateUp), d = fmtNamed(down), s = fmtNamed(shared);
    const Model m = makeModel(backend, kShape, {g, g, d, s, s, s}, rng);
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    const bool takes = splash::ops::moeInt8GateUp(m.weights), takesDown = splash::ops::moeInt8Down(m.weights);
    const std::string name = std::string(gateUp) + "/" + down + "/" + shared;
    // As a target's (QwenTargetGeometry::finish).
    MoeShape shape = kShape;
    shape.codedIntermediate = splash::ops::moeCodedIntermediate(std::array{&m.weights});
    for (const bool on : {true, false}) {
      const int before = failures;
      Stats stats;
      MoeRun widest;
      uint32_t compared = 0;
      for (const uint32_t rows : {kRaggedChunkRows, 33u, 16u, 1u}) {
        MoeConfig config{.expertTile = MoeExpertTile::M32, .int8Passes = on, .matrixTile = true};
        if (rows == 33 && kShape.gated()) config.downColumnTiles = splash::ops::kMoeDownColumnTiles;
        const MoePlan plan = MoE::plan(shape, rows, config);
        const std::string label = name + (on ? " int8" : " bf16") + " prefill rows=" + std::to_string(rows);
        allocate(backend, b, plan);
        CommandGraph graph;
        splash::test::addMoeStep(graph, b.moe, m.weights, plan);
        const auto runs = [&](std::string_view pass) {
          return std::ranges::any_of(graph.dispatches(), [&](const ComputeDispatch &x) {
            return x.pipelineName.starts_with("moe_expert_int8_") && withoutSlices(x.pipelineName).ends_with(pass);
          });
        };
        if (runs("_up") != (on && takes) || runs("_down") != (on && takesDown)) {
          printf("  %s: other passes than its formats' take int8 rows FAIL\n", label.c_str());
          ++failures;
        }
        const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
        if (widest.output.empty()) {
          widest = result;
          continue;
        }
        // Where both passes sum integers, a row is the widest chunk's whatever tile kinds its routes ran.
        if (on && takes && takesDown) widest.column = result.column;
        const RowComparison c = compareRows(result, widest, rows);
        compared += c.compared;
        if (c.differ) {
          printf("  %s: %u rows differ from the %u-row chunk's FAIL\n", label.c_str(), c.differ, kRaggedChunkRows);
          ++failures;
        }
      }
      printf("%-18s %s prefill 263/33/16/1: gate/up worst %.1e, down %.1e of sum|x w|, %u rows bitwise the widest "
             "chunk's %s\n",
             name.c_str(), on ? "int8" : "bf16", stats.gateUpWorst, stats.downWorst, compared,
             failures > before ? "FAIL" : "ok");
    }
  }
  return failures;
}

// Skipping shared tiles must retain the shared row mapping and every routed tile.
void sharedGroupingSkip(MetalBackend &backend) {
  if constexpr (kSharedSlices != 1) return;
  constexpr uint32_t rows = 7, tileRows = 8;
  const uint32_t routes = rows * kRoutes;
  std::vector<uint32_t> selected(routes);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t slot = 0; slot < kRoutes; ++slot)
      selected[row * kRoutes + slot] = slot == kTopK ? kExperts : slot;
  const auto input = upload(backend, selected.data(), selected.size() * sizeof(uint32_t), "skip-selected");
  const auto slots = zeros(backend, kExperts * sizeof(uint32_t), "skip-slots");
  for (uint32_t skip : {0u, 1u}) {
    const auto tiles = zeros(backend, routes * sizeof(MoeTileDescriptor), "skip-tiles");
    const auto count = zeros(backend, sizeof(MoeTileCount), "skip-count");
    const auto grouped = zeros(backend, routes * sizeof(uint32_t), "skip-grouped");
    const auto routeRows = zeros(backend, routes * sizeof(uint32_t), "skip-route-rows");
    const auto expertSlots = zeros(backend, kExperts * sizeof(uint32_t), "skip-expert-slots");
    const MoeGroupParams params{rows, kTopK, tileRows, kExperts, 1, 1, 0, 0, 0, skip, 0};
    CommandGraph graph;
    graph.add(kShape.routerWidth() == SPLASH_MOE_WIDE_EXPERT_SLOTS ? "moe_group_routes_e512" : "moe_group_routes",
              {input, tiles, count, grouped, routeRows, slots, expertSlots}, params, {1, 1, 1},
              {kShape.routerWidth(), 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *descriptors = static_cast<const MoeTileDescriptor *>(tiles.contents());
    const auto *counts = static_cast<const MoeTileCount *>(count.contents());
    const auto *mapped = static_cast<const uint32_t *>(routeRows.contents());
    const auto *reverse = static_cast<const uint32_t *>(grouped.contents());
    require(counts->tiles == kTopK + (skip ? 0u : 1u), "shared skip changed routed tile count");
    for (uint32_t tile = 0; tile < counts->tiles; ++tile)
      require(descriptors[tile].expert < kExperts || (!skip && descriptors[tile].expert == kExperts),
              "shared skip retained an unexpected tile");
    for (uint32_t route = 0; route < routes; ++route)
      require(mapped[route] < routes && reverse[mapped[route]] == route, "shared skip lost a route mapping");
  }
}

// A shared FFN writes token rows into the eventual combine destination.
// Even a row with no routed experts has its shared slot. Shuffle the
// packed rows so only routeRows identifies the slots to replace.
void sharedOutputScatter(MetalBackend &backend) {
  if constexpr (kSharedSlices != 1) return;
  for (const uint32_t rows : {1u, 7u, 67u}) for (const uint32_t mode : {0u, 1u, 2u}) {
    const MoePlan plan = MoE::plan(kShape, rows, MoeConfig{MoeExpertTile::M32});
    const uint32_t routes = rows * kRoutes;
    std::vector<uint32_t> index(routes, UINT32_MAX);
    std::vector<float> weights(routes, 0.25f);
    uint32_t live = 0;
    for (uint32_t r = 0; r < rows; ++r)
      live += r % 5 == 2 ? 1 : kRoutes;
    std::vector<uint32_t> order(live);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 random(712);
    std::shuffle(order.begin(), order.end(), random);
    uint32_t next = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t slot = 0; slot < kRoutes; ++slot)
        if (r % 5 != 2 || slot == kTopK) index[r * kRoutes + slot] = order[next++];
      weights[r * kRoutes + kTopK] = 0.25f * (1 + r % 3);
    }

    // Distinct exact bf16 values for routed rows, padding and the replacement.
    std::vector<__bf16> grouped(routes * kHidden, -99);
    for (uint32_t g = 0; g < live; ++g)
      for (uint32_t d = 0; d < kHidden; ++d)
        grouped[g * kHidden + d] = -float(1 + (g + d) % 7);
    splash::ops::MoeBuffers b;
    b.scratch.routeRows = upload(backend, index.data(), index.size() * sizeof(uint32_t), "scatter-routes");
    b.scratch.routingWeights = upload(backend, weights.data(), weights.size() * sizeof(float), "scatter-weights");
    b.scratch.expertOutput = upload(backend, grouped.data(), grouped.size() * sizeof(__bf16), "scatter-experts");
    std::vector<float> shared(rows * kHidden), residual(rows * kHidden, 0.5f);
    std::vector<__bf16> expected(rows * kHidden);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t route = r * kRoutes;
      for (uint32_t d = 0; d < kHidden; ++d) {
        const uint32_t at = r * kHidden + d;
        shared[at] = float(1 + (r * 17 + d) % 79);
        float sum = residual[at];
        const bool replace = mode == 0 || (mode == 1 ? r >= rows / 2 : r % 2 == 0);
        if (replace) grouped[index[route + kTopK] * kHidden + d] = shared[at];
        for (uint32_t slot = 0; slot < kTopK; ++slot)
          if (index[route + slot] != UINT32_MAX)
            sum += weights[route + slot] * float(grouped[index[route + slot] * kHidden + d]);
        sum += weights[route + kTopK] * float(grouped[index[route + kTopK] * kHidden + d]);
        expected[at] = __bf16(sum);
      }
    }
    b.output = bfloatBuffer(backend, shared, "scatter-shared");
    b.residual = bfloatBuffer(backend, residual, "scatter-residual");
    splash::ops::ProjectionLora update;
    update.rank = 16;
    std::vector<splash::ops::LinearLoraRows> owners;
    MetalBuffer indices;
    if (mode == 1) {
      owners = {{rows / 2, nullptr, {}}, {rows - rows / 2, &update, {}}};
    } else if (mode == 2) {
      std::vector<uint32_t> selected;
      for (uint32_t row = 0; row < rows; row += 2) selected.push_back(row);
      selected.push_back(UINT32_MAX);
      indices = upload(backend, selected.data(), selected.size() * sizeof(uint32_t), "scatter-indices");
      owners = {{uint32_t(selected.size()), &update, indices}};
    }
    CommandGraph graph;
    splash::ops::lora::replaceSharedOutput(graph, b, plan, owners);
    MoE::addCombine(graph, b, {.sharedLora = true}, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(!std::memcmp(b.scratch.expertOutput.contents(), grouped.data(), grouped.size() * sizeof(__bf16)),
            "the shared scatter missed its grouped row or wrote a routed row or padding");
    require(!std::memcmp(b.output.contents(), expected.data(), expected.size() * sizeof(__bf16)),
            "combine did not add the weighted shared output exactly once");
  }
}

// Every configuration the device's plans run 32-row tiles with.
std::vector<MoeConfig> wideTilePasses(const MetalBackend &backend) {
  std::vector<MoeConfig> configs{{MoeExpertTile::M32}};
  if (matrixTile(backend))
    for (const uint8_t tiles : {uint8_t{1}, splash::ops::kMoeDownColumnTiles})
      configs.push_back({.expertTile = MoeExpertTile::M32, .matrixTile = true, .downColumnTiles = tiles});
  return configs;
}

int moe(MetalBackend &backend) {
  std::mt19937 rng(149);
  int failures = 0;
  if (!kOqhTiles)
    printf("16-row tiles: not compiled for the routing's %u shared slices\n", kSharedSlices);
  Buffers b = randomRows(backend, kMaximumRows, rng);
  MoeShape shape = kShape;
  // A router of rows of its own, wider than the experts'.
  if (!shape.gated()) {
    shape.routerInputSize = 2 * kHidden;
    b.routerInput = activations(uint64_t{kMaximumRows} * shape.routerInputSize, rng);
    uploadRows(backend, b);
  }
  // Every chunk, apart and, up to 64 rows, chained, with down threadgroups that poll and that hand off at once.
  // The matrix tile must be bitwise the staged one, or, for experts read by entry, itself.
  const auto prefill32 = [&](const Model &m, std::map<std::pair<uint32_t, uint32_t>, GateUp> &products,
                             const std::string &formats) {
    for (const FloatTile router : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator}) {
      const int before = failures;
      Stats stats;
      MoeRun widest, previous;
      uint32_t compared = 0, acrossKinds = 0;
      for (const uint32_t rows : {kRaggedChunkRows, 33u, 16u}) {
        MoeConfig config{MoeExpertTile::M32};
        config.router.tile = router;
        const MoePlan plan = MoE::plan(shape, rows, config);
        const std::string label = formats + " prefill rows=" + std::to_string(rows) +
                                  (router == FloatTile::NeuralAccelerator ? " (accelerator router)" : "");
        const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
        const auto compareChained = [&](MoeConfig chain, const MoeRun &apart, const std::string &name) {
          if (!shape.gated() || (!chain.matrixTile && rows > splash::ops::kMaximumDecodeTileRows)) return;
          chain.chainedPasses = true;
          for (const uint32_t polls : {MOE_CHAINED_POLLS, 0u}) {
            const std::string chained = name + " chained, " + std::to_string(polls) + " polls";
            failures += compareRepeat(
                apart, runPlan(backend, m, b, MoE::plan(shape, rows, chain), products, stats, chained, false, polls),
                chained);
          }
        };
        if (router == FloatTile::Simdgroup) compareChained(config, result, label);
        if (router == FloatTile::Simdgroup && matrixTile(backend)) {
          MoeConfig matrix = config;
          matrix.matrixTile = true;
          MoeRun reference = readByEntry(m) ? MoeRun{} : result;
          for (const uint8_t tiles : {uint8_t{1}, splash::ops::kMoeDownColumnTiles}) {
            matrix.downColumnTiles = tiles;
            const std::string name = label + " on the matrix tile, " + std::to_string(tiles) + " down column tiles";
            const MoeRun run = runPlan(backend, m, b, MoE::plan(shape, rows, matrix), products, stats, name);
            if (reference.output.empty()) reference = run;
            else failures += compareRepeat(reference, run, name);
            if (tiles == 1) compareChained(matrix, run, name);
          }
        }
        if (widest.output.empty()) {
          Stats repeat;
          failures += compareRepeat(result, runPlan(backend, m, b, plan, products, repeat, label + " repeat"),
                                    label);
          widest = previous = result;
          continue;
        }
        const RowComparison c = compareChunks(result, widest, previous, rows, label);
        compared += c.compared;
        acrossKinds += c.acrossKinds;
        failures += c.differ > 0;
        previous = result;
      }
      printf("%-20s staged   prefill 263/33/16 (32-row tiles, %s router): gate/up %.2f%% and down %.2f%% of outputs "
             "differ from bf16(fp64), errors at most %.1e/%.1e of sum|x w|, %u rows compared bitwise, %u across tile "
             "kinds %s\n",
             formats.c_str(), router == FloatTile::NeuralAccelerator ? "accelerator" : "simdgroup",
             100.0 * stats.gateUpFlips / (stats.outputs / 2), 100.0 * stats.downFlips / stats.outputs, stats.gateUpWorst,
             stats.downWorst, compared, acrossKinds, failures > before ? "FAIL" : "ok");
    }
    if (shape.gated() || !matrixTile(backend)) return;
    // A down pass whose simdgroups share the inputs: a row's bits do not depend on the step's.
    Stats stats;
    MoeRun widest;
    for (const uint32_t rows : {MOE_PARTED_DOWN_ROWS, 3u, 1u}) {
      const MoePlan plan = MoE::plan(
          shape, rows, {.expertTile = MoeExpertTile::M32, .matrixTile = true, .partedDown = true});
      const std::string label = formats + " parted down rows=" + std::to_string(rows);
      const MoeRun run = runPlan(backend, m, b, plan, products, stats, label, false);
      if (widest.output.empty()) widest = run;
      const RowComparison c = compareRows(run, widest, rows);
      if (c.differ) printf("  %s: %u rows differ from the widest step's FAIL\n", label.c_str(), c.differ);
      failures += c.differ > 0;
    }
  };
  // A biased routing runs the formats of the model it serves alone.
  std::vector<std::array<Fmt, 6>> models;
  if (!kShape.gated()) {
    for (const auto &[up, down] : {std::pair{"iq3xxs", "iq3s"}, {"iq2s", "iq2xxs"}, {"iq2xs", "iq1m"},
                                   {"mxfp4", "mxfp4"}, {"q5k", "q80"}, {"q2k", "q4k"}})
      models.push_back({Q4K, fmtNamed(up), fmtNamed(down), Q4K, Q4K, Q4K});
  } else if (kShape.selectionBias) {
    for (const auto &[gate, up, down] : {std::array<const char *, 3>{"nvfp4", "nvfp4", "nvfp464"},
                                         std::array<const char *, 3>{"q5k", "q5k", "q80"},
                                         std::array<const char *, 3>{"q5k", "nvfp4", "q80"}})
      models.push_back({fmtNamed(gate), fmtNamed(up), fmtNamed(down), fmtNamed(gate), fmtNamed(up), fmtNamed(down)});
  } else {
    for (int f = 0; f < FMT_COUNT; ++f)
      if (testedFormat(f))
        for (const bool upInGateFormats : {false, true}) models.push_back(modelFormats(shape, f, upInGateFormats));
  }
  for (const std::array<Fmt, 6> &formatSet : models) {
    const Model m = makeModel(backend, shape, formatSet, rng);
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    const std::string formats = formatNames(m);
    const int before = failures;
    Stats stats;
    MoeRun widest;
    uint32_t compared = 0, acrossKinds = 0;
    // Rows that differ from the widest dispatch's where their routes ran the same tile kinds.
    const auto compareTo = [&](const MoeRun &run, const MoeRun &widest, const std::string &label) {
      const RowComparison c =
          compareRows(run, widest, uint32_t(std::min(run.output.size(), widest.output.size()) / kHidden));
      compared += c.compared;
      acrossKinds += c.acrossKinds;
      if (c.differ) {
        printf("  %s: %u rows differ from the widest dispatch FAIL\n", label.c_str(), c.differ);
        ++failures;
      }
    };
    const auto compareWidest = [&](const MoeRun &run, const std::string &label) { compareTo(run, widest, label); };
    // Bitwise the passes apart, with down threadgroups that poll and that hand off at once.
    uint32_t chainedRuns = 0;
    const auto compareChained = [&](uint32_t rows, MoeConfig config, const MoeRun &apart, const std::string &label) {
      config.chainedPasses = true;
      const MoePlan plan = MoE::plan(shape, rows, config);
      for (const uint32_t polls : {MOE_CHAINED_POLLS, 0u}) {
        const std::string chained = label + " chained, " + std::to_string(polls) + " polls";
        failures += compareRepeat(apart, runPlan(backend, m, b, plan, products, stats, chained, false, polls), chained);
        ++chainedRuns;
      }
    };
    for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH) | std::views::reverse) {
      const MoePlan plan = MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8});
      const std::string label = formats + " staged decode B" + std::to_string(lanes);
      const MoeRun run = runPlan(backend, m, b, plan, products, stats, label);
      if (shape.gated() && (lanes <= 4 || lanes == SPLASH_MAXIMUM_BATCH_WIDTH))
        compareChained(lanes * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8}, run, label);
      if (widest.output.empty()) {
        Stats repeat;
        failures += compareRepeat(run, runPlan(backend, m, b, plan, products, repeat, label + " repeat"), label);
        widest = run;
      } else {
        compareWidest(run, label);
      }
    }
    // Prefill chunks on the same 8-row tiles.
    for (const uint32_t chunk : {kRaggedChunkRows, 27u, 9u, 8u}) {
      const MoePlan plan = MoE::plan(shape, chunk, MoeConfig{MoeExpertTile::M8});
      const std::string label = formats + " staged prefill rows=" + std::to_string(chunk);
      compareWidest(runPlan(backend, m, b, plan, products, stats, label), label);
    }
    // On 16-row tiles, which the affine blocks of a target of oQh experts run (selectMoe).
    MoeRun widest16;
    for (const uint32_t rows : {16u, 12u}) {
      if (!kOqhTiles) break;
      const MoePlan plan = MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M16});
      const std::string label = formats + " decode rows=" + std::to_string(rows) + " on 16-row tiles";
      const MoeRun run = runPlan(backend, m, b, plan, products, stats, label);
      if (widest16.output.empty())
        widest16 = run;
      else
        compareTo(run, widest16, label);
    }
    printf("%-20s staged   decode at the checked lanes of B1-%u (%s%u chained runs), prefill 263/27/9/8: gate/up "
           "%.2f%% and down "
           "%.2f%% of outputs differ from "
           "bf16(fp64), errors at most %.1e/%.1e of sum|x w|, %u rows compared bitwise, %u across tile kinds %s\n",
           formats.c_str(), SPLASH_MAXIMUM_BATCH_WIDTH, kOqhTiles ? "12 and 16 rows also on 16-row tiles, " : "",
           chainedRuns, 100.0 * stats.gateUpFlips / (stats.outputs / 2),
           100.0 * stats.downFlips / stats.outputs,
           stats.gateUpWorst, stats.downWorst, compared, acrossKinds, failures > before ? "FAIL" : "ok");
    prefill32(m, products, formats);
  }
  return failures;
}

// Expert e scores 4 x[e]; every row (Concentrated) or six of eight (Skewed) route to experts 0 and 1 first. The row
// counts leave tiles of 8- and 16-row matmuls, and a row's result is the same at each.
int routingLoads(MetalBackend &backend) {
  std::mt19937 rng(151);
  enum class Load { Concentrated, Skewed };
  const MoeShape shape = kShape;
  Model m = makeModel(backend, shape, Q4K, true, rng);
  m.router.values.assign(uint64_t{kExperts} * kHidden, 0.0f);
  static_assert(kExperts <= 2 * kHidden, "the routing fixture holds two experts per input column");
  const auto column = [](uint32_t expert) { return expert % kHidden; };
  const auto sign = [](uint32_t expert) { return expert < kHidden ? 1.0f : -1.0f; };
  for (uint32_t e = 0; e < kExperts; ++e)
    m.router.values[uint64_t{e} * kHidden + column(e)] = 4.0f * sign(e);
  m.router.segment = floatSegment(backend, m.router.values, kExperts, kHidden);
  m.weights.router = m.router.segment;
  const std::string formats = formatNames(m);
  int failures = 0;
  for (const Load load : {Load::Concentrated, Load::Skewed}) {
    const std::string name = load == Load::Concentrated ? "concentrated" : "skewed";
    Buffers b;
    b.input = activations(uint64_t{kMaximumRows} * kHidden, rng);
    b.residual = activations(uint64_t{kMaximumRows} * kHidden, rng);
    for (float &v : b.residual) v = bf16(0.1f * v);
    for (uint32_t r = 0; r < kMaximumRows; ++r) {
      const uint32_t first = load == Load::Concentrated || r % 8 < 6 ? 0 : r % kExperts;
      const uint32_t next = (first + 1) % kExperts;
      for (uint32_t c = 0; c < std::min(kExperts, kHidden); ++c)
        b.input[uint64_t{r} * kHidden + c] = bf16(0.01 * c * std::min(1.0, 16.0 / kExperts));
      b.input[uint64_t{r} * kHidden + column(first)] = sign(first);
      b.input[uint64_t{r} * kHidden + column(next)] = bf16(0.5f * sign(next));
    }
    uploadRows(backend, b);
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    Stats stats;
    MoeRun widest, previous;
    uint32_t compared = 0, acrossKinds = 0;
    const int before = failures;
    for (const uint32_t rows : {256u, 48u, 12u, 1u}) {
      const MoePlan plan = MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M32});
      const std::string label = formats + " " + name + " prefill rows=" + std::to_string(rows);
      const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
      const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t first = load == Load::Concentrated || r % 8 < 6 ? 0 : r % kExperts;
        require(selected[r * kRoutes] == first && selected[r * kRoutes + 1] == (first + 1) % kExperts,
                label + ": fixture routes to its intended first two experts");
      }
      if (widest.output.empty()) {
        Stats repeat;
        failures +=
            compareRepeat(result, runPlan(backend, m, b, plan, products, repeat, label + " repeat"), label);
        widest = previous = result;
        continue;
      }
      const RowComparison c = compareChunks(result, widest, previous, rows, label);
      compared += c.compared;
      acrossKinds += c.acrossKinds;
      failures += c.differ > 0;
      previous = result;
    }
    printf("%-20s staged   prefill 256/48/12/1 (32-row tiles, %s routing): gate/up %.2f%% and down %.2f%% of "
           "outputs differ from bf16(fp64), errors at most %.1e/%.1e of sum|x w|, %u rows compared bitwise, %u across "
           "tile kinds %s\n",
           formats.c_str(), name.c_str(), 100.0 * stats.gateUpFlips / (stats.outputs / 2),
           100.0 * stats.downFlips / stats.outputs, stats.gateUpWorst, stats.downWorst, compared, acrossKinds,
           failures > before ? "FAIL" : "ok");
    if (!matrixTile(backend)) continue;
    // Experts 0 and 1 have tiles of each count of live rows: the matrix tile, chained at odd rows, in wide down
    // threadgroups at even ones, gives the staged tile's bits and gathers no row.
    uint32_t chunks = 0, differ = 0;
    for (uint32_t rows = 1; rows <= 65; ++rows) {
      std::array<std::vector<uint16_t>, 2> outputs;
      for (const bool matrix : {false, true}) {
        const MoePlan plan = MoE::plan(
            shape, rows, {.expertTile = MoeExpertTile::M32,
                          .chainedPasses = matrix && rows % 2 && shape.gated(),
                          .matrixTile = matrix,
                          .downColumnTiles = matrix && rows % 2 == 0 ? splash::ops::kMoeDownColumnTiles : uint8_t{1}});
        allocate(backend, b, plan);
        std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
        CommandGraph graph;
        splash::test::addMoeStep(graph, b.moe, m.weights, plan);
        require(std::ranges::any_of(graph.dispatches(), [](const ComputeDispatch &d) {
                  return d.pipelineName == "moe_gather_rows";
                }) == (!matrix && !plan.narrow()),
                name + ": a chunk gathers its rows on the staged tile alone, unless narrow");
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
        outputs[matrix].assign(output, output + uint64_t{rows} * kHidden);
      }
      ++chunks;
      differ += outputs[0] != outputs[1];
    }
    printf("%-20s matrix   prefill 1-65 (%s routing): %u of %u chunks bitwise the staged tile's %s\n", formats.c_str(),
           name.c_str(), chunks - differ, chunks, differ ? "FAIL" : "ok");
    failures += differ != 0;
  }
  return failures;
}

// A router of quantized native rows routes as the F32 values the token gather decodes from them, bit for bit.
int nativeRouter(MetalBackend &backend) {
  std::mt19937 rng(157);
  const MoeShape shape = kShape;
  Model m = makeModel(backend, shape, Q4K, true, rng);
  Buffers b = randomRows(backend, kMaximumRows, rng);
  const auto run = [&](const MoePlan &plan, const QuantizedSegment &router) {
    m.weights.router = router;
    std::vector<uint16_t> output = stepOutput(backend, b, m.weights, plan);
    const uint64_t routes = uint64_t{plan.rows()} * kRoutes * 4;
    return std::tuple{std::move(output), bytesOf(b.moe.scratch.selectedExperts, routes),
                      bytesOf(b.moe.scratch.routingWeights, routes)};
  };
  int failures = 0;
  for (const Fmt f : {Fmt(GGUF_FMT_AF8G64), Q80}) {
    const std::vector<uint8_t> native = makeNative(f, kExperts, kHidden, rng);
    const QuantizedSegment rows =
        QuantizedSegment::rows(f, kExperts, kHidden, upload(backend, native.data(), native.size(), "router-rows"));
    const QuantizedSegment values = gatheredValues(backend, f, kExperts, kHidden, rows.plane0);
    std::vector<std::pair<std::string, MoePlan>> plans;
    for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
      plans.emplace_back("decode B" + std::to_string(lanes),
                         MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{}));
    for (const FloatTile tile : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator})
      for (const uint32_t count : {kRaggedChunkRows, 33u, 16u}) {
        MoeConfig config{MoeExpertTile::M32};
        config.router.tile = tile;
        plans.emplace_back("prefill rows=" + std::to_string(count) +
                               (tile == FloatTile::NeuralAccelerator ? " (accelerator router)" : ""),
                           MoE::plan(shape, count, config));
      }
    int formatFailures = 0;
    for (const auto &[label, plan] : plans)
      if (run(plan, values) != run(plan, rows)) {
        printf("  %s router %s: routes, weights or outputs differ from its F32 values' FAIL\n",
               kQuantFormats[f].name, label.c_str());
        ++formatFailures;
      }
    printf("%-20s %s router: decode at the checked lanes of B1-%u, prefill 263/33/16 on both float tiles route and "
           "output as its F32 values bit for bit %s\n",
           formatNames(m).c_str(), kQuantFormats[f].name, SPLASH_MAXIMUM_BATCH_WIDTH, formatFailures ? "FAIL" : "ok");
    failures += formatFailures;
  }
  return failures;
}

} // namespace

// Redraws a row while two of its top k + 1 keys lie within 2^-18 of their magnitudes: scores that tie go to the lower
// id, so permuted experts would rightly route it otherwise.
void rankApart(std::vector<float> &input, const Model &m, std::mt19937 &rng) {
  for (uint32_t r = 0; r < kMaximumRows; ++r)
    for (bool apart = false; !apart;) {
      float *x = input.data() + uint64_t{r} * kHidden;
      std::array<std::pair<double, double>, kExperts> keys;   // a key, and how far from it the next has to lie
      for (uint32_t e = 0; e < kExperts; ++e) {
        const Dot d = dot(x, m.router.row(e), kHidden);
        keys[e] = kShape.selectionBias
                      ? std::pair{1.0 / (1.0 + std::exp(-d.value)) + m.bias[e], std::ldexp(d.magnitude, -20)}
                      : std::pair{d.value, std::ldexp(d.magnitude, -18)};
      }
      std::partial_sort(keys.begin(), keys.begin() + kTopK + 1, keys.end(), std::greater<>());
      apart = true;
      for (uint32_t rank = 0; rank < kTopK; ++rank)
        apart &= keys[rank].first - keys[rank + 1].first > keys[rank].second + keys[rank + 1].second;
      if (!apart) std::ranges::copy(activations(kHidden, rng), x);
    }
}

// Experts permuted across a floor chunk and elastic ones, their router rows, biases and scales with them, give the bits
// of one chunk in its own order; Q5_K has a second plane.
int chunkedSlots(MetalBackend &backend) {
  std::mt19937 rng(167);
  const MoeShape shape = kShape;
  const auto sigma = [](uint32_t expert) { return (expert * 7 + 3) % kExperts; };
  Buffers b = randomRows(backend, kMaximumRows, rng);
  int failures = 0;
  for (const bool upInGateFormats : {false, true}) {
    for (const int format : {0, int(Q5K)}) {
      const Model m = makeModel(backend, shape, format, upInGateFormats, rng);
      rankApart(b.input, m, rng);
      uploadRows(backend, b);
      BlockMoeWeights chunked = chunkedWeights(backend, m, kMultiChunkFloorSlots, kMultiChunkSlots);
      std::vector<uint32_t> table(kExperts);
      std::vector<float> router(m.router.values.size()), bias(kShape.selectionBias ? kExperts : 0),
          scales(m.scales.size());
      for (uint32_t expert = 0; expert < kExperts; ++expert) {
        const uint32_t from = table[expert] = sigma(expert);
        std::copy_n(m.router.row(from), kHidden, router.begin() + uint64_t{expert} * kHidden);
        if (!bias.empty()) bias[expert] = m.bias[from];
        for (uint32_t z = 0; z < 3; ++z) scales[z * kExperts + expert] = float(m.scale(z, from));
      }
      chunked.slotTable = upload(backend, table.data(), table.size() * sizeof(uint32_t), "permuted-slots");
      chunked.router = floatSegment(backend, router, kExperts, kHidden);
      if (!bias.empty())
        chunked.selectionBias = upload(backend, bias.data(), bias.size() * sizeof(float), "permuted-bias");
      chunked.expertScales = upload(backend, scales.data(), scales.size() * sizeof(float), "permuted-scales");
      std::vector<MoePlan> plans;
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        plans.push_back(MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8}));
      for (const uint32_t rows : {33u, kRaggedChunkRows})
        for (const MoeConfig &config : wideTilePasses(backend)) plans.push_back(MoE::plan(shape, rows, config));
      int tileFailures = 0;
      for (const MoePlan &plan : plans)
        if (stepOutput(backend, b, m.weights, plan) != stepOutput(backend, b, chunked, plan)) {
          printf("  chunked slots, %u rows%s: the output differs from one chunk's FAIL\n", plan.rows(),
                 plan.configuration().matrixTile ? " on the matrix tile" : "");
          ++tileFailures;
        }
      printf("%-20s %s a floor of %u slots and chunks of %u, permuted slots, decode at the checked lanes of "
             "B1-%u and prefill 33/%u: %s\n",
             formatNames(m).c_str(), matrixTile(backend) ? "both    " : "staged  ", kMultiChunkFloorSlots, kMultiChunkSlots, SPLASH_MAXIMUM_BATCH_WIDTH, kRaggedChunkRows,
             tileFailures ? "FAIL" : "ok");
      failures += tileFailures;
    }
  }
  return failures;
}

// Rows of no lane have no routed tile and stay finite, every lane's row has the all-rows run's bits, and lanes that
// hold every row route as the all-rows grouping. Each lane's first row alone routes expert kTopK + lane.
int laneRowsRoute(MetalBackend &backend, const std::string &name, uint32_t rows,
                  const std::vector<SplashLaneRows> &lanes, const MoeConfig &config = {MoeExpertTile::M8}) {
  constexpr uint32_t kMostLanes = 8;
  const MoeShape shape = kShape;
  static_assert(kTopK + kMostLanes <= std::min(kExperts, kHidden) && kExperts <= 2 * kHidden,
                "each lane's first row has an expert of its own, each expert a router column");
  int failures = 0;
  std::mt19937 rng(0x5e1);
  Model m = makeModel(backend, shape, 0, false, rng);
  // Expert e scores 4 x[e % kHidden], negated past kHidden (routingLoads).
  m.router.values.assign(uint64_t{kExperts} * kHidden, 0.0f);
  for (uint32_t e = 0; e < kExperts; ++e)
    m.router.values[uint64_t{e} * kHidden + e % kHidden] = e < kHidden ? 4.0f : -4.0f;
  m.router.segment = floatSegment(backend, m.router.values, kExperts, kHidden);
  m.weights.router = m.router.segment;
  // So that the sigmoid keys rank the experts as their inputs do.
  if (kShape.selectionBias) {
    m.bias.assign(kExperts, 0.0f);
    m.weights.selectionBias = moe_fixture::upload(backend, m.bias.data(), m.bias.size() * sizeof(float), "zero-bias");
  }
  const MoePlan plan = MoE::plan(shape, rows, config), staged = MoE::plan(shape, rows, {config.expertTile});
  const uint32_t tileRows = plan.tileRows();
  constexpr uint32_t kNoLane = UINT32_MAX;
  std::vector<uint32_t> laneOf(rows, kNoLane);
  for (uint32_t lane = 0; lane < lanes.size(); ++lane)
    std::fill_n(laneOf.begin() + lanes[lane].first, lanes[lane].rows, lane);
  const auto own = [&](uint32_t row) { return laneOf[row] != kNoLane && row == lanes[laneOf[row]].first; };
  // Lanes of eight rows that hold every row of the step.
  std::vector<SplashLaneRows> every;
  for (uint32_t first = 0; first < rows; first += 8) every.push_back({first, std::min(8u, rows - first)});
  if (every.size() > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::logic_error("a step of more rows than the most lanes of 8");
  // Inputs near zero score at most 1, a row's routes above 2.
  std::uniform_real_distribution<float> near(-0.25f, 0.25f);
  Buffers b;
  b.input.resize(uint64_t{rows} * kHidden);
  b.residual.resize(uint64_t{rows} * kHidden);
  for (std::vector<float> *values : {&b.input, &b.residual})
    for (float &v : *values) v = bf16(near(rng));
  const auto routeInput = [](uint32_t k) { return bf16(1.0 - k / (2.0 * kTopK)); };
  for (uint32_t row = 0; row < rows; ++row) {
    float *x = b.input.data() + uint64_t{row} * kHidden;
    for (uint32_t k = 0; k + 1 < kTopK; ++k) x[k] = routeInput(k);
    x[kTopK - 1] = own(row) ? 0.0f : routeInput(kTopK - 1);
    if (own(row)) x[kTopK + laneOf[row]] = routeInput(kTopK - 1);
  }
  uploadRows(backend, b);
  // Per route its tile kind, column or not, UINT32_MAX where the run left it out.
  const auto run = [&](const std::vector<SplashLaneRows> &layout, const MoePlan &plan) {
    b.moe.lanes = uint32_t(layout.size());
    b.moe.laneRows = layout.empty() ? MetalBuffer{}
                                    : upload(backend, layout.data(), layout.size() * sizeof(SplashLaneRows), "lanes");
    std::vector<uint16_t> output = stepOutput(backend, b, m.weights, plan);
    const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
    const auto *tiles = static_cast<const MoeTileDescriptor *>(b.moe.scratch.tileDescriptors.contents());
    const std::vector<uint32_t> tileOf = rowTiles(b.moe.scratch, plan, name);
    std::vector<uint32_t> kinds(uint64_t{rows} * kRoutes);
    for (uint32_t route = 0; route < kinds.size(); ++route)
      kinds[route] = routeRows[route] == UINT32_MAX ? UINT32_MAX
                                                    : uint32_t(moe_column_tile(tiles, tileOf[routeRows[route]]));
    return std::pair{std::move(output), std::move(kinds)};
  };
  const auto [allOutput, allKinds] = run({}, staged);
  const auto [fullOutput, fullKinds] = run(every, plan);
  const auto [output, kinds] = run(lanes, plan);
  const auto fail = [&](const std::string &what) {
    printf("  %s: %s FAIL\n", name.c_str(), what.c_str());
    ++failures;
  };
  const bool fullBitwise = fullOutput == allOutput && fullKinds == allKinds;
  if (!fullBitwise) fail("lanes that hold every row are not bitwise the all-rows run");

  const MoeScratch &scratch = b.moe.scratch;
  const auto *selected = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
  const auto *routeRows = static_cast<const uint32_t *>(scratch.routeRows.contents());
  const auto *groupedRoutes = static_cast<const uint32_t *>(scratch.groupedRoutes.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const uint32_t tileCount = *static_cast<const uint32_t *>(scratch.tileCount.contents());
  for (uint32_t tile = 0, packed = 0; tile < tileCount; packed += tiles[tile++].rows)
    if (tiles[tile].first_row != packed) fail("a tile's rows do not follow the tile before it's");
  const std::vector<uint32_t> tileOf = rowTiles(scratch, plan, name);
  std::array<uint32_t, kExperts + kSharedSlices> routes{};
  for (uint32_t route = 0; route < rows * kRoutes; ++route) {
    const uint32_t row = route / kRoutes, slot = route % kRoutes;
    if (slot < kTopK) {
      const uint32_t ranked = slot + 1 < kTopK ? slot : own(row) ? kTopK + laneOf[row] : kTopK - 1;
      if (selected[route] != ranked) fail("row " + std::to_string(row) + " left the experts its inputs rank");
    }
    if (slot < kTopK && laneOf[row] == kNoLane) {
      if (routeRows[route] != UINT32_MAX) fail("a route of row " + std::to_string(row) + " of no lane was grouped");
      continue;
    }
    ++routes[selected[route]];
    const uint32_t grouped = routeRows[route];
    if (grouped >= tileOf.size() || tileOf[grouped] == UINT32_MAX || groupedRoutes[grouped] != route ||
        tiles[tileOf[grouped]].expert != selected[route])
      fail("a routed route's grouped row does not round-trip");
  }
  uint32_t occupied = 0;
  for (const uint32_t count : routes) occupied += (count + tileRows - 1) / tileRows;
  if (tileCount != occupied) fail("the tiles hold other routes than the lanes' rows'");

  // Every lane's row compares, those whose routes ran the column tile too.
  uint32_t compared = 0, column = 0, expected = 0;
  for (uint32_t row = 0; row < rows; ++row) {
    const auto at = [&](const std::vector<uint16_t> &values) { return values.begin() + uint64_t{row} * kHidden; };
    if (laneOf[row] == kNoLane) {
      if (!std::all_of(at(output), at(output) + kHidden, [](uint16_t v) { return (v & 0x7F80) != 0x7F80; }))
        fail("row " + std::to_string(row) + " of no lane is not finite");
      continue;
    }
    ++expected;
    const auto routeKinds = kinds.begin() + uint64_t{row} * kRoutes;
    if (!std::equal(routeKinds, routeKinds + kRoutes, allKinds.begin() + uint64_t{row} * kRoutes)) continue;
    ++compared;
    column += std::find(routeKinds, routeKinds + kRoutes, 1u) != routeKinds + kRoutes;
    if (!std::equal(at(output), at(output) + kHidden, at(allOutput)))
      fail("lane row " + std::to_string(row) + " differs from the all-rows run");
  }
  if (compared != expected || column != lanes.size())
    fail(std::to_string(compared) + " of " + std::to_string(expected) + " lane rows kept their tile kinds, " +
         std::to_string(column) + " of them on the column tile, not every one and " + std::to_string(lanes.size()));
  printf("%-20s %s %s, lanes of every row: %s; %u lane rows bitwise, %u with a column-tile route: %s\n",
         formatNames(m).c_str(), config.matrixTile ? "matrix  " : "staged  ", name.c_str(), fullBitwise ? "bitwise" : "differs", compared, column,
         failures ? "FAIL" : "ok");
  return failures;
}

// A backend that stages every expert tile (BackendInstrumentation::stageExpertTiles) gives eight rows the bits of the
// same rows three times over, whose experts all run the staged tile anyway.
int stagedTiles(MetalBackend &backend, const char *metallib) {
  constexpr uint32_t rows = 8, copies = 3;
  const MoeShape shape = kShape;
  MetalBackend staged(metallib);
  splash::metal::BackendInstrumentation::stageExpertTiles(staged);
  // The same weights on both backends, each drawn from a copy of one generator.
  std::mt19937 rng(173), again = rng;
  const Model m = makeModel(backend, shape, Q4K, true, rng);
  const Model ms = makeModel(staged, shape, Q4K, true, again);
  Buffers b, bs;
  b.input = activations(uint64_t{rows} * kHidden, rng);
  b.residual = activations(uint64_t{rows} * kHidden, rng);
  for (float &v : b.residual) v = bf16(0.1f * v);
  for (std::vector<float> *values : {&b.input, &b.residual})
    for (uint32_t copy = 1; copy < copies; ++copy)
      values->insert(values->end(), values->begin(), values->begin() + uint64_t{rows} * kHidden);
  bs.input = b.input;
  bs.residual = b.residual;
  uploadRows(backend, b);
  uploadRows(staged, bs);
  std::map<std::pair<uint32_t, uint32_t>, GateUp> products, stagedProducts;
  Stats stats;
  const std::string formats = formatNames(m);
  const MoeRun copied = runPlan(backend, m, b, MoE::plan(shape, copies * rows, MoeConfig{MoeExpertTile::M8}),
                                products, stats, formats + " staged-only copies");
  const MoeRun plain = runPlan(backend, m, b, MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M8}), products, stats,
                               formats + " staged-only default");
  const MoeRun only = runPlan(staged, ms, bs, MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M8}), stagedProducts,
                              stats, formats + " staged-only", false);
  int failures = 0;
  uint32_t column = 0, changed = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto routes = [&](const MoeRun &run) { return run.column.begin() + uint64_t{r} * kRoutes; };
    const auto row = [&](const MoeRun &run) { return run.output.begin() + uint64_t{r} * kHidden; };
    if (std::find(routes(copied), routes(copied) + kRoutes, true) != routes(copied) + kRoutes) {
      printf("  staged-only: row %u's copies ran a column tile FAIL\n", r);
      ++failures;
    }
    if (!std::equal(row(only), row(only) + kHidden, row(copied))) {
      printf("  staged-only: row %u is not its copies' row FAIL\n", r);
      ++failures;
    }
    if (std::find(routes(plain), routes(plain) + kRoutes, true) != routes(plain) + kRoutes) {
      ++column;
      changed += !std::equal(row(only), row(only) + kHidden, row(plain));
    }
  }
  if (!column) {
    printf("  staged-only: no row ran a column route on the default passes FAIL\n");
    ++failures;
  }
  printf("%-20s staged-only decode %u rows: each its %u copies' row bitwise, %u ran a column route by default, %u of "
         "them changed: %s\n",
         formats.c_str(), rows, copies, column, changed, failures ? "FAIL" : "ok");
  return failures;
}

// The formats the matrix tile reads by entry decode to the values they have by chunk, bit for bit.
int entryValues(MetalBackend &backend) {
  std::mt19937 rng(179);
  constexpr uint32_t rows = 2 * QUANT_TILE_ROWS, K = 1024, groups = K / 32;
  int failures = 0;
  std::string formats;
  for (int f = 0; f < FMT_COUNT; ++f) {
    if (!testedFormat(f) || !splash::ops::gridLookup(f)) continue;
    const QuantizedSegment tensor = quantized(backend, Fmt(f), rows, K, rng).segment;
    const MetalBuffer chunks = zeros(backend, uint64_t{rows} * K * 2, "chunk-values"),
                      entries = zeros(backend, uint64_t{rows} * K * 2, "entry-values");
    std::memset(entries.contents(), 0xff, entries.sizeBytes());
    CommandGraph graph;
    graph.add("gguf_moe_test_entries", {tensor.plane0, tensor.plane1Slot(), tensor.meta, chunks, entries},
              std::array<uint32_t, 2>{uint32_t(f), groups}, {groups, rows, 1}, {1, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *want = static_cast<const uint16_t *>(chunks.contents()),
               *got = static_cast<const uint16_t *>(entries.contents());
    size_t differ = 0;
    for (uint64_t i = 0; i < uint64_t{rows} * K; ++i) differ += want[i] != got[i];
    if (differ) printf("  %s by entry: %zu values differ from its chunks' FAIL\n", fmtName(Fmt(f)), differ);
    failures += differ != 0;
    formats += std::string(formats.empty() ? "" : ", ") + fmtName(Fmt(f));
  }
  if (!formats.empty())
    printf("entries: %s decode as by chunk, bit for bit %s\n", formats.c_str(), failures ? "FAIL" : "ok");
  return failures;
}

// Padding must contribute zero even when the next expert's rows are already filled.
void partialExpertInput(MetalBackend &backend) {
  std::vector<float> rows(8 * 64, 99.0f);
  std::fill_n(rows.begin(), 3 * 64, 1.0f);
  const std::vector<float> weights(QUANT_TILE_ROWS * 64, 1.0f), scales(QUANT_TILE_ROWS, 1.0f);
  const std::vector<float> poison(8 * 32, -1.0f);
  const MetalBuffer output = upload(backend, poison.data(), poison.size() * sizeof(float), "partial-output");
  CommandGraph graph;
  graph.add("gguf_moe_test_partial",
            {bfloatBuffer(backend, rows, "partial-input"), bfloatBuffer(backend, weights, "partial-weights"),
             upload(backend, scales.data(), scales.size() * sizeof(float), "partial-scales"), output},
            {1, 1, 1}, {32, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t i = 0; i < 8 * 32; ++i)
    require(static_cast<const float *>(output.contents())[i] == (i < 3 * 32 ? 64.0f : 0.0f),
            "a partial expert tile missed a live row or read its neighbor");
}

// Zero polls do not force a handoff, so this marks every down group kMoeChainedGivenUp (moe_gguf.metal) and dispatches
// the producers alone.
void forceTakeover(MetalBackend &backend, std::span<const ComputeDispatch> step, const MetalBuffer &counts) {
  const auto pass = std::find_if(step.begin(), step.end(), [](const auto &d) { return chainedPass(d.pipelineName); });
  const size_t first = pass - step.begin();
  require(first && first < step.size(), "expected grouping before a chained pass");
  static_cast<void>(backend.submitCommandAsync(step.first(first)).wait());

  auto *count = static_cast<MoeTileCount *>(counts.contents());
  const uint32_t gate = count->gate_up_grid[0], down = count->down_grid[0], words = moe_chained_tile_words(down);
  require(count->tiles && gate && down && down <= MOE_CHAINED_MAX_DOWN_COLUMNS &&
              sizeof(*count) + uint64_t{count->tiles} * words * sizeof(uint32_t) <= counts.sizeBytes(),
          "invalid chained counter extent");
  auto *base = reinterpret_cast<uint32_t *>(count + 1);
  for (uint32_t t = 0; t < count->tiles; ++t)
    std::fill_n(base + t * words + 1, down, 2u);
  count->chained_grid[0] = count->tiles * gate;
  static_cast<void>(backend.submitCommandAsync(step.subspan(first)).wait());
  for (uint32_t t = 0; t < count->tiles; ++t) {
    const auto *tile = base + t * words;
    require(tile[0] == gate && std::all_of(tile + 1, tile + words, [](uint32_t x) { return x == 1; }),
            "incomplete chained takeover");
  }
}

// The first route whose gate/up or down row differs, or an empty string: the weighted sum could round it away.
std::string chainedExpertDifference(const MoeScratch &apart, const MoeScratch &chain, uint32_t rows) {
  const auto *a = static_cast<const uint32_t *>(apart.routeRows.contents());
  const auto *b = static_cast<const uint32_t *>(chain.routeRows.contents());
  const uint32_t routes = rows * kRoutes;
  require(!std::memcmp(apart.selectedExperts.contents(), chain.selectedExperts.contents(), routes * sizeof(uint32_t)),
          "chained passes selected different experts");
  for (uint32_t r = 0; r < routes; ++r) {
    require(a[r] < routes && b[r] < routes, "invalid expert row in chained comparison");
    const auto same = [&](const MetalBuffer &left, const MetalBuffer &right, size_t width) {
      const auto *expected = static_cast<const __bf16 *>(left.contents()) + a[r] * width;
      const auto *actual = static_cast<const __bf16 *>(right.contents()) + b[r] * width;
      return !std::memcmp(expected, actual, width * sizeof(__bf16));
    };
    if (!same(apart.expertIntermediate, chain.expertIntermediate, kIntermediate))
      return "gate/up of route " + std::to_string(r);
    if (!same(apart.expertOutput, chain.expertOutput, kHidden)) return "down of route " + std::to_string(r);
  }
  return {};
}

// Chained against separate passes on fresh rows. Returns the iterations of which any run differed.
int chainedStress(MetalBackend &backend, int iterations) {
  std::mt19937 rng(181);
  const MoeShape shape = kShape;
  const uint32_t H = kHidden, I = kIntermediate;
  const std::array<std::array<Fmt, 6>, 4> formatSets{
      std::array<Fmt, 6>{fitting(fmtNamed("q4k"), H), fitting(fmtNamed("q4k"), H), fitting(fmtNamed("q5k"), I),
                         fitting(fmtNamed("q80"), H), fitting(fmtNamed("q80"), H), fitting(fmtNamed("q80"), I)},
      std::array<Fmt, 6>{fitting(fmtNamed("q4k"), H), fitting(fmtNamed("iq4xs"), H), fitting(fmtNamed("iq4nl"), I),
                         fitting(fmtNamed("q80"), H), fitting(fmtNamed("q80"), H), fitting(fmtNamed("iq4nl"), I)},
      std::array<Fmt, 6>{fitting(fmtNamed("af4g64"), H), fitting(fmtNamed("af4g64"), H),
                         fitting(fmtNamed("af4g64"), I), fitting(fmtNamed("af4g64"), H),
                         fitting(fmtNamed("af4g64"), H), fitting(fmtNamed("af4g64"), I)},
      std::array<Fmt, 6>{fitting(fmtNamed("iq2xs"), H), fitting(fmtNamed("iq2xs"), H), fitting(fmtNamed("iq3xxs"), I),
                         fitting(fmtNamed("q80"), H), fitting(fmtNamed("q80"), H), fitting(fmtNamed("q80"), I)}};
  std::vector<Model> models;
  for (const std::array<Fmt, 6> &formats : formatSets) models.push_back(makeModel(backend, shape, formats, rng));
  const MoeConfig eight{MoeExpertTile::M8}, thirtyTwo{MoeExpertTile::M32};
  constexpr uint32_t kRows = splash::ops::kMatrixMoeChainedRows;
  // 64 rows on 8-row tiles add load past production, which chains them up to 32 rows (ops::selectMoe).
  std::vector<std::pair<uint32_t, MoeConfig>> steps{
      std::pair{1u, eight},  std::pair{2u, eight},       std::pair{3u, eight},
      std::pair{7u, eight},  std::pair{33u, thirtyTwo},  std::pair{64u, eight},
      std::pair{8u, eight},  std::pair{16u, eight},      std::pair{32u, eight},
      std::pair{40u, thirtyTwo}, std::pair{64u, thirtyTwo}};
  if (matrixTile(backend))
    for (const uint32_t rows : {1u, 3u, 7u, 8u, 17u, 33u, 64u, kRows})
      steps.emplace_back(rows, MoeConfig{.expertTile = MoeExpertTile::M32, .matrixTile = true});
  Buffers b;
  const auto run = [&](const Model &m, const MoePlan &plan, uint32_t polls, bool takeover = false) {
    allocate(backend, b, plan);
    // A stale read must not pass because the last dispatch wrote the same rows: all ones is a NaN.
    const auto &intermediate = b.moe.scratch.expertIntermediate;
    const auto &down = b.moe.scratch.expertOutput;
    std::memset(intermediate.contents(), 0xff, intermediate.sizeBytes());
    std::memset(down.contents(), 0xff, down.sizeBytes());
    std::memset(b.moe.scratch.tileCount.contents(), 0xff, b.moe.scratch.tileCount.sizeBytes());
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, m.weights, plan);
    std::vector<ComputeDispatch> step(graph.dispatches().begin(), graph.dispatches().end());
    MoeGgufChainedParams chained{};
    uint32_t chainedDispatches = 0;
    for (ComputeDispatch &dispatch : step)
      if (chainedPass(dispatch.pipelineName)) {
        ++chainedDispatches;
        std::memcpy(&chained, dispatch.bytes[0].data, sizeof(chained));
        chained.polls = polls;
        dispatch.bytes[0].data = &chained;
      }
    require(chainedDispatches == uint32_t(plan.configuration().chainedPasses),
            "chained stress did not encode the requested passes");
    if (takeover) {
      forceTakeover(backend, step, b.moe.scratch.tileCount);
    } else {
      static_cast<void>(backend.submitCommandAsync(step).wait());
    }
    // A chained output that is not finite differs from this reference, which must be.
    const auto *values = static_cast<const __bf16 *>(b.moe.output.contents());
    for (uint64_t i = 0; !chainedDispatches && i < uint64_t{plan.rows()} * H; ++i)
      require(std::isfinite(float(values[i])), "non-finite MoE reference with separate passes");
    const auto *bytes = static_cast<const uint8_t *>(b.moe.output.contents());
    return std::vector<uint8_t>(bytes, bytes + uint64_t{plan.rows()} * H * 2);
  };
  int failed = 0;
  uint32_t runs = 0, differed = 0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    b.input = activations(uint64_t{kRows} * H, rng);
    b.residual = activations(uint64_t{kRows} * H, rng);
    uploadRows(backend, b);
    bool same = true;
    for (const Model &m : models)
      for (const auto &[rows, config] : steps) {
        const std::vector<uint8_t> apart = run(m, MoE::plan(shape, rows, config), MOE_CHAINED_POLLS);
        const MoeScratch reference = b.moe.scratch;
        MoeConfig chain = config;
        chain.chainedPasses = true;
        // Its first expert row that differs, or else its output.
        const auto compare = [&](uint32_t polls, bool takeover) {
          const auto output = run(m, MoE::plan(shape, rows, chain), polls, takeover);
          std::string difference = chainedExpertDifference(reference, b.moe.scratch, rows);
          if (difference.empty() && output != apart) difference = "output";
          ++runs;
          if (difference.empty()) return;
          const std::string handoff = takeover ? "a forced takeover" : std::to_string(polls) + " polls";
          printf("  chained-stress iteration %d: %s, %u rows on %u-row%s tiles, %s: the chained %s differs from the "
                 "passes' apart FAIL\n",
                 iteration, formatNames(m).c_str(), rows, uint32_t(config.expertTile),
                 config.matrixTile ? " matrix" : "", handoff.c_str(), difference.c_str());
          ++differed;
          same = false;
        };
        // The natural schedule may never hand off a column tile or a partial 32-row tile.
        if (iteration == 0 && (rows == 7 || rows == 33)) compare(0, true);
        for (const uint32_t polls : {MOE_CHAINED_POLLS, 0u}) compare(polls, false);
      }
    failed += !same;
  }
  printf("chained-stress: %d of %d iterations failed, %u of %u chained runs differed\n", failed, iterations, differed,
         runs);
  return failed;
}

// Exercise the production MoE with a base row and two independently owned
// rows. Each owner updates a different logical expert and one projection.
void routedLora(MetalBackend &backend) {
  constexpr uint32_t rows = 3;
  std::mt19937 rng(107);
  Model m = makeModel(backend, kShape, 0, true, rng);
  m.router.values.assign(uint64_t{kExperts} * kHidden, 0.0f);
  m.weights.router = floatSegment(backend, m.router.values, kExperts, kHidden);
  if (kShape.selectionBias) {
    m.bias.assign(kExperts, 0.0f);
    m.weights.selectionBias = upload(backend, m.bias.data(), m.bias.size() * sizeof(float), "lora-bias");
  }
  Buffers b;
  std::vector<float> x = activations(kHidden, rng);
  // Keep the base sum small enough to observe the signed correction after
  // the real expert/output stores to BF16.
  for (auto &value : x) value *= 1.0f / 32.0f;
  b.input.reserve(uint64_t{rows} * kHidden);
  for (uint32_t r = 0; r < rows; ++r) b.input.insert(b.input.end(), x.begin(), x.end());
  // A's only nonzero input is exactly one.
  for (uint32_t r = 0; r < rows; ++r) {
    b.input[uint64_t{r} * kHidden] = 1.0f;
    b.input[uint64_t{r} * kHidden + 1] = -1.0f;
  }
  b.residual.assign(uint64_t{rows} * kHidden, 0.0f);
  const MoePlan plan = MoE::plan(kShape, rows, MoeConfig{MoeExpertTile::M8});
  std::vector<float> paddedInput = b.input;
  paddedInput.resize(uint64_t{plan.inputRows()} * kHidden, 0.0f);
  b.moe.input = bfloatBuffer(backend, paddedInput, "routed-lora-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "routed-lora-residual");
  b.moe.output = zeros(backend, uint64_t{rows} * kHidden * 2, "routed-lora-output");
  allocate(backend, b, plan);
  b.moe.routedLoraScratch = zeros(backend, splash::ops::routedLoraScratchBytes(kShape, rows, 1),
                                   "routed-lora-scratch");

  const auto run = [&] {
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, m.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *out = static_cast<const __bf16 *>(b.moe.output.contents());
    for (uint64_t i = 0; i < uint64_t{rows} * kHidden; ++i)
      require(std::isfinite(float(out[i])), "routed LoRA produced a non-finite output");
    return std::vector<__bf16>(out, out + uint64_t{rows} * kHidden);
  };
  const auto base = run();
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
  const auto *routing = static_cast<const float *>(b.moe.scratch.routingWeights.contents());
  const auto *intermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  std::array<float, 2> routeWeight{}, baseIntermediate{}, downIntermediate{};
  std::array<uint32_t, 2> downInput{};
  for (uint32_t owner = 0; owner < 2; ++owner) {
    const uint32_t row = owner + 1;
    uint32_t slot = 0;
    while (slot < kTopK && selected[row * kRoutes + slot] != owner) ++slot;
    require(slot < kTopK, "routed LoRA fixture did not route its logical expert");
    const uint32_t route = row * kRoutes + slot;
    routeWeight[owner] = routing[route];
    const auto *rowValues = intermediate + uint64_t{routeRows[route]} * kIntermediate;
    baseIntermediate[owner] = float(rowValues[0]);
    for (uint32_t column = 0; column < kIntermediate; ++column) {
      const float value = float(rowValues[column]);
      if (std::fabs(value) > std::fabs(downIntermediate[owner])) {
        downIntermediate[owner] = value;
        downInput[owner] = column;
      }
    }
  }

  for (uint32_t projection = 0; projection < 3; ++projection) {
    std::array<splash::ops::RoutedLoraLayer, 2> layers;
    std::array<uint32_t, 2> column{};
    for (uint32_t owner = 0; owner < 2; ++owner) {
      // Gate/up modify intermediate column zero; choose the most visible down
      // output. Down modifies that same output from intermediate column zero.
      float largest = 0;
      for (uint32_t c = 0; c < kHidden; ++c) {
        const float w = std::fabs(m.routed[2].row(uint64_t{owner} * kHidden + c)[0]);
        if (w > largest) { largest = w; column[owner] = c; }
      }
      const uint32_t input = projection == 2 ? kIntermediate : kHidden;
      const uint32_t output = projection == 2 ? kHidden : kIntermediate;
      std::vector<__bf16> packed(input + output, __bf16(0));
      packed[projection == 2 ? downInput[owner] : 0] = __bf16(1);
      packed[input + (projection == 2 ? column[owner] : 0)] = __bf16(16);
      std::vector<splash::ops::RoutedLoraEntry> entries(3 * kExperts);
      auto &entry = entries[projection * kExperts + owner];
      entry.aOffset = 0;
      entry.bOffset = uint64_t{input} * sizeof(__bf16);
      entry.rank = 1;
      entry.inputSize = input;
      entry.outputSize = output;
      layers[owner].weights = upload(backend, packed.data(), packed.size() * sizeof(__bf16), "routed-lora-weights");
      layers[owner].entries = upload(backend, entries.data(), entries.size() * sizeof(entries[0]), "routed-lora-entries");
      layers[owner].maxRank = 1;
      layers[owner].projectionMask = 1u << projection;
      b.moe.routedLoraOwners[owner] = {&layers[owner], owner + 1, owner + 2};
    }
    const auto adapted = run();
    if (projection == 0) {
      // All slots are in the floor; the remaining empty chunks still exercise
      // the maximum expert-address table alongside the adapter table.
      const auto originalChunks = m.weights.chunks;
      const auto &floor = *originalChunks.planes();
      std::vector<MetalBuffer> planes;
      planes.reserve(MOE_EXPERT_MAX_CHUNKS * MOE_EXPERT_CHUNK_ADDRESSES);
      for (uint32_t i = 0; i < MOE_EXPERT_MAX_CHUNKS; ++i)
        planes.insert(planes.end(), floor.begin(), floor.end());
      m.weights.chunks = ExpertChunks::of(std::move(planes), kExperts, 1, kExperts, m.weights.gate.routed,
                                          m.weights.up.routed, m.weights.down.routed);
      const auto maximumChunks = run();
      require(std::memcmp(adapted.data(), maximumChunks.data(), adapted.size() * sizeof(__bf16)) == 0,
              "routed LoRA changed with a maximum-size expert address table");
      m.weights.chunks = originalChunks;
    }
    require(std::memcmp(base.data(), adapted.data(), kHidden * sizeof(__bf16)) == 0,
            "routed LoRA changed the base row");
    for (uint32_t owner = 0; owner < 2; ++owner) {
      const float *input = b.input.data() + uint64_t{owner + 1} * kHidden;
      const double gate = dot(input, m.routed[0].row(uint64_t{owner} * kIntermediate), kHidden).value *
                          m.scale(0, owner);
      const double up = dot(input, m.routed[1].row(uint64_t{owner} * kIntermediate), kHidden).value *
                        m.scale(1, owner);
      double delta;
      if (projection == 2) {
        delta = 16.0 * downIntermediate[owner];
      } else {
        const double g = bf16(gate + (projection == 0 ? 16.0 : 0.0));
        const double u = bf16(up + (projection == 1 ? 16.0 : 0.0));
        const double h = bf16(gateFactor(g) * upFactor(u));
        delta = (h - baseIntermediate[owner]) *
                m.routed[2].row(uint64_t{owner} * kHidden + column[owner])[0] * m.scale(2, owner);
      }
      const uint64_t at = uint64_t{owner + 1} * kHidden + column[owner];
      const double expected = routeWeight[owner] * delta;
      const double actual = float(adapted[at]) - float(base[at]);
      require(std::fabs(expected) > 0.01, "routed LoRA fixture's expected effect is too small");
      require(actual * expected > 0 && std::fabs(actual - expected) <= 0.08 + 0.08 * std::fabs(expected),
              "routed LoRA projection " + std::to_string(projection) + " owner " + std::to_string(owner) +
              ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }
    // Relabel logical experts 0 and 1 while retaining the physical expert
    // planes. This exercises the same slot-table remapping used by streaming.
    std::vector<uint32_t> slots(kExperts);
    std::iota(slots.begin(), slots.end(), 0u);
    std::swap(slots[0], slots[1]);
    std::vector<float> scales = m.scales;
    for (uint32_t p = 0; p < 3; ++p) std::swap(scales[p * kExperts], scales[p * kExperts + 1]);
    const MetalBuffer originalSlots = m.weights.slotTable, originalScales = m.weights.expertScales;
    m.weights.slotTable = upload(backend, slots.data(), slots.size() * sizeof(uint32_t), "lora-slots");
    m.weights.expertScales = upload(backend, scales.data(), scales.size() * sizeof(float), "lora-scales");
    for (auto &layer : layers) {
      auto *entries = static_cast<splash::ops::RoutedLoraEntry *>(layer.entries.contents());
      std::swap(entries[projection * kExperts], entries[projection * kExperts + 1]);
    }
    const auto remapped = run();
    for (uint64_t i = 0; i < uint64_t{rows} * kHidden; ++i)
      require(std::fabs(float(remapped[i]) - float(adapted[i])) <= 0.05 + 0.02 * std::fabs(float(adapted[i])),
              "routed LoRA changed under logical expert and slot remapping");
    m.weights.slotTable = originalSlots;
    m.weights.expertScales = originalScales;
  }
  // The trained B bias is outside DoRA's magnitude ratio, and belongs only
  // to the selected owner's logical expert, even when B itself is zero.
  b.moe.routedLoraOwners = {};
  const auto plain = run();
  const uint32_t route = kRoutes; // owner row 1, first selected route
  const uint32_t expert = selected[route];
  const uint32_t grouped = routeRows[route];
  const auto *expertOutput = static_cast<const __bf16 *>(b.moe.scratch.expertOutput.contents());
  const float original = float(expertOutput[uint64_t(grouped) * kHidden]);
  const uint64_t aBytes = uint64_t(kIntermediate) * sizeof(__bf16);
  const uint64_t bBytes = uint64_t(kHidden) * sizeof(__bf16);
  const uint64_t biasOffset = aBytes + bBytes, ratioOffset = biasOffset + uint64_t(kHidden) * sizeof(float);
  std::vector<uint8_t> data(ratioOffset + uint64_t(kHidden) * sizeof(float), 0);
  for (uint32_t i = 0; i < kHidden; ++i) {
    const float bias = i == 0 ? 16.0f : 0.0f, ratio = i == 0 ? 2.0f : 1.0f;
    std::memcpy(data.data() + biasOffset + i * sizeof(float), &bias, sizeof(float));
    std::memcpy(data.data() + ratioOffset + i * sizeof(float), &ratio, sizeof(float));
  }
  std::vector<splash::ops::RoutedLoraEntry> variantEntries(3 * kExperts);
  auto &variant = variantEntries[2 * kExperts + expert];
  variant.aOffset = 0; variant.bOffset = aBytes; variant.biasOffset = biasOffset; variant.ratioOffset = ratioOffset;
  variant.rank = 1; variant.inputSize = kIntermediate; variant.outputSize = kHidden;
  splash::ops::RoutedLoraLayer variantLayer;
  variantLayer.weights = upload(backend, data.data(), data.size(), "routed-variant-weights");
  variantLayer.entries = upload(backend, variantEntries.data(), variantEntries.size() * sizeof(variantEntries[0]), "routed-variant-entries");
  variantLayer.maxRank = 1; variantLayer.projectionMask = 4;
  b.moe.routedLoraOwners.back() = {&variantLayer, 1, 2};
  const auto variantOutput = run();
  const float expectedVariant = routing[route] * (original + 16.0f);
  const float actualVariant = float(variantOutput[kHidden]) - float(plain[kHidden]);
  require(std::fabs(actualVariant - expectedVariant) <= 0.08f + 0.08f * std::fabs(expectedVariant),
          "routed DoRA ratio or B bias was applied to the wrong expert or in the wrong order");
  require(std::memcmp(plain.data(), variantOutput.data(), kHidden * sizeof(__bf16)) == 0,
          "routed DoRA variant changed an unselected owner");
  // F16-representable A distinguishes 1 + 2^-10 from 1. Rounding it to
  // BF16 before A*x would erase the entire correction of 1024 * 2^-10.
  b.moe.routedLoraOwners = {};
  std::vector<float> precise(kHidden + 2 * kIntermediate, 0.0f);
  precise[0] = 1.0f + 1.0f / 1024.0f;
  precise[1] = 1.0f;
  precise[kHidden] = 1024.0f;
  precise[kHidden + kIntermediate] = 16384.0f;
  std::vector<splash::ops::RoutedLoraEntry> preciseEntries(3 * kExperts);
  auto &preciseEntry = preciseEntries[expert];
  preciseEntry.aOffset = 0; preciseEntry.bOffset = uint64_t(kHidden) * sizeof(float);
  preciseEntry.rank = 1; preciseEntry.inputSize = kHidden; preciseEntry.outputSize = kIntermediate;
  preciseEntry.floatFactors = 3;
  auto &preciseUp = preciseEntries[kExperts + expert];
  preciseUp = preciseEntry;
  preciseUp.bOffset = uint64_t(kHidden + kIntermediate) * sizeof(float);
  splash::ops::RoutedLoraLayer preciseLayer;
  preciseLayer.weights = upload(backend, precise.data(), precise.size() * sizeof(float), "routed-precise-weights");
  preciseLayer.entries = upload(backend, preciseEntries.data(), preciseEntries.size() * sizeof(preciseEntries[0]), "routed-precise-entries");
  preciseLayer.maxRank = 1; preciseLayer.projectionMask = 3;
  b.moe.routedLoraOwners[0] = {&preciseLayer, 1, 2};
  static_cast<void>(run());
  const auto *preciseIntermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  const float *witnessInput = b.input.data() + kHidden;
  const double witnessGate = dot(witnessInput, m.routed[0].row(uint64_t(expert) * kIntermediate), kHidden).value * m.scale(0, expert);
  const double witnessUp = dot(witnessInput, m.routed[1].row(uint64_t(expert) * kIntermediate), kHidden).value * m.scale(1, expert);
  const double expectedWitness = bf16(gateFactor(bf16(witnessGate + 1.0)) * upFactor(bf16(witnessUp + 16.0)));
  const double actualWitness = float(preciseIntermediate[uint64_t(grouped) * kIntermediate]);
  require(std::fabs(actualWitness - expectedWitness) <= 0.08 + 0.02 * std::fabs(expectedWitness),
          "routed FP32 factor multiplication lost the rank-one precision witness");

  // DoRA must normalize with the same precise factors as the routed update.
  const std::vector<float> doraBase{-1.0f, -1.0f};
  const float doraA[]{1.0f + 1.0f / 1024.0f, 1.0f}, doraB[]{1.0f}, magnitude[]{1.0f};
  auto doraABuffer = upload(backend, doraA, sizeof(doraA), "routed-dora-a");
  auto doraBBuffer = upload(backend, doraB, sizeof(doraB), "routed-dora-b");
  auto doraMagnitude = upload(backend, magnitude, sizeof(magnitude), "routed-dora-magnitude");
  auto doraRatio = zeros(backend, sizeof(float), "routed-dora-ratio");
  CommandGraph doraGraph;
  splash::ops::lora::addDoraRatios(doraGraph, floatSegment(backend, doraBase, 1, 2), doraABuffer,
                                   doraBBuffer, doraMagnitude, doraRatio, 1, 0, {}, 1.0f, 3);
  static_cast<void>(backend.submitCommandAsync(doraGraph.dispatches()).wait());
  require(std::fabs(*static_cast<const float *>(doraRatio.contents()) - 1024.0f) < 0.1f,
          "routed DoRA normalized rounded factors instead of the precise update");

  printf("routed-lora: base and two owners, gate/up before activation, down and remapped slots: ok\n");
}

void routerLora(MetalBackend &backend) {
  if (!kShape.sharedGate || kShape.selectionBias) return;
  constexpr uint32_t rows = 3, rank = 16;
  std::vector<__bf16> input(rows * kHidden, __bf16(0));
  for (uint32_t row = 0; row < rows; ++row) input[row * kHidden] = __bf16(1);
  std::vector<float> router(kExperts * kHidden, 0), scalar(kHidden, 0);
  router[0] = 1;
  const auto inputBuffer = upload(backend, input.data(), input.size() * sizeof(__bf16), "router-lora-input");
  const auto routerWeights = QuantizedSegment::floats(
      kExperts, kHidden, upload(backend, router.data(), router.size() * sizeof(float), "router-lora-base"));
  const auto scalarWeights = QuantizedSegment::floats(
      1, kHidden, upload(backend, scalar.data(), scalar.size() * sizeof(float), "scalar-lora-base"));
  std::vector<__bf16> a(rank * kHidden, __bf16(0));
  std::vector<__bf16> routerB(std::max(kExperts, 64u) * rank, __bf16(0)), scalarB(64 * rank, __bf16(0));
  a[0] = __bf16(1);
  routerB[rank] = __bf16(4);
  scalarB[0] = __bf16(2);
  const auto aBuffer = upload(backend, a.data(), a.size() * sizeof(__bf16), "router-lora-a");
  const auto makeUpdate = [&](const std::vector<__bf16> &b) {
    splash::ops::ProjectionLora update;
    update.rank = rank;
    update.slots = 1;
    update.a = QuantizedSegment::rows(GGUF_FMT_BF16, rank, kHidden, aBuffer);
    update.segments.push_back({upload(backend, b.data(), b.size() * sizeof(__bf16), "router-lora-b"), 0});
    return update;
  };
  const auto routerUpdate = makeUpdate(routerB), scalarUpdate = makeUpdate(scalarB);
  auto scores = zeros(backend, uint64_t(rows) * kShape.routerWidth() * sizeof(float), "router-lora-scores");
  auto selected = zeros(backend, uint64_t(rows) * kRoutes * sizeof(uint32_t), "router-lora-selected");
  auto weights = zeros(backend, uint64_t(rows) * kRoutes * sizeof(float), "router-lora-weights");
  const uint32_t index = 1;
  const auto indices = upload(backend, &index, sizeof(index), "router-lora-index");
  for (bool indexed : {false, true}) {
    const std::vector<splash::ops::LinearLoraRows> routerOwners = indexed
        ? std::vector<splash::ops::LinearLoraRows>{{1, &routerUpdate, indices}}
        : std::vector<splash::ops::LinearLoraRows>{{1, nullptr}, {1, &routerUpdate}, {1, nullptr}};
    const std::vector<splash::ops::LinearLoraRows> scalarOwners = indexed
        ? std::vector<splash::ops::LinearLoraRows>{{1, &scalarUpdate, indices}}
        : std::vector<splash::ops::LinearLoraRows>{{1, nullptr}, {1, &scalarUpdate}, {1, nullptr}};
    CommandGraph graph;
    MoE::addRoutes(graph, inputBuffer, routerWeights, scalarWeights, {}, scores, selected, weights, rows,
                   kShape, {FloatTile::Simdgroup}, routerOwners, scalarOwners);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *experts = static_cast<const uint32_t *>(selected.contents());
    const auto *routing = static_cast<const float *>(weights.contents());
    for (uint32_t row = 0; row < rows; ++row) {
      require(experts[row * kRoutes] == (row == 1 ? 1u : 0u), "router LoRA changed the wrong route");
      const float expected = row == 1 ? 1.0f / (1.0f + std::exp(-2.0f)) : 0.5f;
      require(std::fabs(routing[row * kRoutes + kTopK] - expected) < 0.001f,
              "scalar LoRA changed the wrong shared routing weight");
    }
  }
}

// A graph that prepares pipelines names the passes a streamed block runs while it loads and once its store is whole,
// whichever holds at the time.
void streamedAlternates(MetalBackend &backend) {
  struct Stream final : splash::ops::MoeExpertStream {
    explicit Stream(bool all) : all(all) {}
    void addLoad(CommandGraph &, std::span<const splash::ops::MoeLoadPart>, uint32_t,
                 std::span<const std::function<void()>>) const override {}
    bool whole() const override { return all; }
    bool all;
  };
  std::mt19937 rng(281);
  const Model m = makeModel(backend, kShape, 0, false, rng);
  const MoePlan plan = MoE::plan(kShape, SPLASH_DRAFT_QUERY_ROWS, {.chainedPasses = kShape.gated()});
  Buffers b;
  b.moe.input = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-input");
  allocate(backend, b, plan);
  for (const bool whole : {false, true}) {
    const Stream stream(whole);
    BlockMoeWeights weights = m.weights;
    weights.stream = &stream;
    weights.loadSlotTable = weights.slotTable;
    CommandGraph graph;
    graph.prepareAlternates();
    MoE::addExpertOutputs(graph, b.moe, weights, plan);
    for (const std::string_view pass : {kShape.gated() ? "_chained" : "_up", "_up", "_down"})
      require(std::ranges::any_of(graph.dispatches(),
                                  [&](const ComputeDispatch &d) {
                                    return std::string_view(d.pipelineName).find(pass) != std::string_view::npos;
                                  }),
              std::string(whole ? "a whole" : "a loading") + " store does not prepare its block's " +
                  std::string(pass) + " pass");
  }
}

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    const bool stress = argc == 4 && std::string(argv[2]) == "float-stress";
    const bool chained = argc == 4 && std::string(argv[2]) == "chained-stress";
    const bool repeated = argc == 4 && std::string(argv[2]) == "repeat-stress";
    const bool shared = argc == 3 && std::string_view(argv[2]) == "shared-lora";
    const bool routed = argc == 3 && std::string_view(argv[2]) == "routed-lora";
    const bool router = argc == 3 && std::string_view(argv[2]) == "router-lora";
    if (argc != 2 && !stress && !chained && !repeated && !shared && !routed && !router) {
      std::cerr << "usage: gguf-moe <production-and-test.metallib> [shared-lora|routed-lora|router-lora|float-stress N|chained-stress N|repeat-stress N]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      if (chained || argc == 2) partialExpertInput(backend);
      if (chained) return chainedStress(backend, std::atoi(argv[3])) ? 1 : 0;
      if (repeated) {
        repeats = std::atoi(argv[3]);
        return moe(backend) ? 1 : 0;
      }
      if (routed) { routedLora(backend); return 0; }
      if (router) { routerLora(backend); return 0; }
      if (stress) {
        const int iterations = std::atoi(argv[3]);
        int failed = 0;
        for (int iteration = 0; iteration < iterations; ++iteration)
          failed += nativeRowWeights(backend, iteration) != 0;
        printf("float-stress: %d of %d iterations failed\n", failed, iterations);
        return failed ? 1 : 0;
      }
      sharedGroupingSkip(backend);
      bufferExtents(backend);
      streamedAlternates(backend);
      sharedOutputScatter(backend);
      if (shared) return 0;
      const bool floats = !kShape.selectionBias;
      const int failures = (floats ? floatProjection(backend) + bfloat16Weights(backend) +
                                         nativeRowWeights(backend, 0) + nativePairs(backend) + floatPairs(backend) +
                                         floatSegments(backend, 64) + floatSegments(backend, 96) +
                                         floatOnlyChain(backend)
                                   : 0) +
                           moe(backend) + routingLoads(backend) + (floats ? nativeRouter(backend) : 0) +
                           laneRowsRoute(backend, "lanes of 8/5/2/1/7/3/8/1 rows, 29 of no lane", 64,
                                         {{0, 8}, {8, 5}, {13, 2}, {15, 1}, {16, 7}, {23, 3}, {26, 8}, {34, 1}}) +
                           laneRowsRoute(backend, "lanes of 6/2/3 rows, 49 of no lane", 60, {{0, 6}, {6, 2}, {8, 3}}) +
                           laneRowsRoute(backend, "lanes of 8/5/2/1/7/3/8/1 rows, 61 of no lane", 96,
                                         {{0, 8}, {8, 5}, {13, 2}, {15, 1}, {16, 7}, {23, 3}, {26, 8}, {34, 1}},
                                         wideTilePasses(backend).back()) +
                           chunkedSlots(backend) + int8Experts(backend) +
                           stagedTiles(backend, argv[1]) +
                           (floats ? entryValues(backend) : 0);
      if (failures) {
        std::cerr << "gguf_moe_test: " << failures << " failures\n";
        return 1;
      }
      std::cout << "gguf_moe_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
