// GGUF sparse MoE (ops::MoE over BlockMoeWeights) and the fp32 projection of
// GGUF float tensors, against fp64 references over GGML's dequantized weights
// (GgufFormatReference.hpp), through the production dispatch code.
// - Float projection, both tiles (fp32 simdgroup MMA, and the neural
//   accelerator on three exact bf16 parts per weight): every row count a
//   decode or prefill dispatch takes (with ragged tile tails), the router and
//   alpha/beta widths at K of whole and partial 64-input steps, bf16 and fp32
//   destinations at a column offset of a wider row; neighbours stay
//   untouched. BF16 weights (a router a GGUF stores so) give the outputs of
//   the F32 tensor of their values bit for bit, and so do the native rows of
//   every quantized format (an MLX checkpoint's quantized router) those of
//   the F32 values the gather decodes from them, as load-time widening wrote
//   them; their bf16 destination is refused. Two projections of one input
//   (the QSA indexer's query and key) share a dispatch when they share a tile
//   and each gives the outputs of its own dispatch bit for bit.
// - Float segments of a fused GGUF projection (Linear), the 35B's and the
//   27B's F32 alpha/beta widths, on either float tile: the quantized
//   segments' outputs unchanged, the padding past the segments unwritten.
// - MoE: every GGUF plan (the staged 8-, 16- and 32-row tiles; decode steps
//   and prefill chunks) for every format, gate, up and down in three formats
//   and the shared expert in three more, also with up in the gate's formats
//   (gate and up run in one pass); routes and weights against the fp64 router,
//   each pass inside the fp64 interval its numerics allow, the block's output,
//   a row's output bitwise at each checked lane count and chunk of one tile
//   where its routes run the same tile kinds (the staged expert passes run an
//   expert's only tile of at most GGUF_COLUMN_ROWS live rows on the column
//   tile; the rows so compared are counted) and at every repeat of a run (a
//   set's first plan also on fresh scratch, where every row must compare), the
//   output of the live tiles' grids bitwise that of every tile's with the gate
//   and up passes apart (gguf_moe_test.metal, on the down pass's expert tile;
//   a narrow step's, whose gate/up pass reads its rows in place, on the rows a
//   gather writes), each decode step's chained passes (MoeConfig::chainedPasses)
//   bitwise its passes apart, with down threadgroups that poll for their tile
//   and with ones that hand it at once to its last gate/up threadgroup,
//   and the grouping: tiles as each expert's routes fill them, their rows
//   packed in tile order, every route's grouped row naming it back in a tile
//   of its expert, and the rows past the tiles' unwritten, though a last
//   tile's matmul reads them. A prefill chunk's every row on the matrix tile
//   (MoeConfig::matrixTile, on Apple10 and Apple11), whose steps run no
//   gather, bitwise its row on the staged one, with tiles of every count of
//   live rows, but for the grid lookup formats: the matrix tile reads those by
//   entry (kernels/common/quant_entries.h) and so sums a group's products in
//   another order, whose outputs are held to fp64 and to each other, and their
//   decoded values bitwise to the chunks'. Concentrated and skewed router loads on
//   the staged 32-row tiles of one format, at ragged row counts. A decode step
//   that routes its lanes' rows alone, no row of no lane, the rows of no lane
//   after the lanes', every lane's row bitwise the all-rows step's, on the
//   matrix tile too where a step of its rows runs it.
// - The router and the shared expert's slices are the build's
//   (ops::kCompiledMoeRoutings): softmax weights and one gated shared slice by
//   default; gguf-moe-sigmoid builds Flint's, sigmoid weights over the sum of
//   the top 6 and two ungated 512-wide slices of a 1024-wide shared expert,
//   each slice's passes against the fp64 products of its rows and column
//   window of the whole expert, on 8- and 32-row tiles alone: no 16-row
//   passes are compiled for two slices (ops::MoePlan refuses them).
// Streamed experts (model::ExpertStore) run in expert_store_test.mm.
// `gguf-moe METALLIB chained-stress N` runs the chained passes against their
// passes apart alone, N times on fresh rows (chainedStress), under shader
// validation as float-stress runs, and counts the chained runs that differ.
// `gguf-moe METALLIB float-stress N` runs the native rows' check alone N
// times, on fresh rows each time, for a failure one run may not show. Run it
// as test-engine-metal runs the test, under shader validation, beside a
// second, unvalidated float-stress as load:
//   gguf-moe production-and-test.metallib float-stress 1000 &
//   MTL_SHADER_VALIDATION=1 gguf-moe production-and-test.metallib float-stress 20
//   kill %1
// With the simdgroup tile's fragment loop ended by a break (MMAs under a loop
// exit the compiler cannot prove uniform, kernels/shared/gguf_float.metal),
// one of a simdgroup's sums for the last fragment of native rows came out
// zero or another fragment's: 16 of 20 iterations failed so on an Apple11 GPU
// under macOS 27.0 beside the load (alone, far fewer or none), none of 20 on
// an Apple9 under macOS 26.6. With the fragment skipped instead, none failed.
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

// K = 1024 on the hidden side (16 spans, four 256-input coefficient units)
// and 512 on the intermediate side, as the 35B's experts.
// gguf-moe-e512 builds the test at Qwen3.8-Flash-Next's routing: 512
// experts, top 10, a 640-wide intermediate; gguf-moe-sigmoid at Flint's:
// 256 experts, top 6 by a sigmoid router, a 512-wide intermediate and a
// shared expert of two ungated slices, at hidden 256.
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
// gguf-moe-biased builds a biased sigmoid router with a routing scale, no
// shared expert and the softcapped SwiGLU, at 128 experts, top 8, width 1152
// and hidden 2304.
#ifndef GGUF_MOE_SELECTION_BIAS
#define GGUF_MOE_SELECTION_BIAS false
#define GGUF_MOE_ROUTED_SCALE 1.0f
#define GGUF_MOE_GATE_SOFTCAP 0
#define GGUF_MOE_UP_SOFTCAP 0
#endif
// gguf-moe-gemma: Gemma 4's GELU-tanh experts (ops::MoeActivation::GeluTanh).
#ifndef GGUF_MOE_GELU_TANH
#define GGUF_MOE_GELU_TANH false
#endif
// gguf-moe-gemma-n4-mass and -n16-mass: Gemma 4 served with 4 and 16 experts
// a token whose weights are their exps over the top 8's
// (ops::MoeShape::massRanks, --expert-weight-scale mass).
#ifndef GGUF_MOE_MASS_RANKS
#define GGUF_MOE_MASS_RANKS 0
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
                          .activation = GGUF_MOE_GELU_TANH ? splash::ops::MoeActivation::GeluTanh
                                                           : splash::ops::MoeActivation::Silu,
                          .massRanks = GGUF_MOE_MASS_RANKS};
// The ranks whose weights' sum each weight divides.
constexpr uint32_t kMassRanks = GGUF_MOE_MASS_RANKS ? GGUF_MOE_MASS_RANKS : kTopK;
static_assert(kShape.valid(), "the test's routing is compiled");
// The 16-row passes are compiled for a routing of one shared slice, a target
// of oQh experts' (ops::MoePlan refuses another's): gguf-moe-sigmoid and
// gguf-moe-biased run 8- and 32-row tiles alone.
constexpr bool kOqhTiles = kSharedSlices == 1;
// The floor chunk's slots and each elastic chunk's but the last in the tests
// of chunked experts: neither a power of two, the floor of other slots than
// an elastic chunk, two elastic chunks or more, and the last holds fewer.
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
// Where silu has its minimum (silu' = 0).
constexpr double kSiluArgmin = -1.2784645427610738;
// The routing's activation of an up value u and a gate value g: the up
// factor (u, or c tanh(u / c), monotonic) times the gate factor (silu(g), or
// c tanh(g / c) sigmoid(g)), whose minimum lies at kGateArgmin.
double upFactor(double u) {
  return kShape.upSoftcap ? kShape.upSoftcap * std::tanh(u / kShape.upSoftcap) : u;
}
double gateFactor(double g) {
  if (GGUF_MOE_GELU_TANH) return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
  return kShape.gateSoftcap ? kShape.gateSoftcap * std::tanh(g / kShape.gateSoftcap) / (1.0 + std::exp(-g)) : silu(g);
}
// Found by ternary search; at a gate softcap of 4.
// gelu_pytorch_tanh's minimum (-0.170040750571254) by ternary search.
constexpr double kGateArgmin = GGUF_MOE_GELU_TANH          ? -0.7524614184790372
                               : GGUF_MOE_GATE_SOFTCAP == 4 ? -1.218755728162627
                                                            : kSiluArgmin;
static_assert(GGUF_MOE_GATE_SOFTCAP == 0 || GGUF_MOE_GATE_SOFTCAP == 4, "the gate factor's minimum is known");

// fp32 accumulation of n exact products: at most n u sum |x w| (u = 2^-24).
// The simdgroup float tile adds K products, the neural accelerator tile the
// 3 K products of the weights' bf16 parts.
double floatBound(const Dot &d, uint32_t K, FloatTile tile = FloatTile::Simdgroup) {
  return std::ldexp(d.magnitude * K * (tile == FloatTile::NeuralAccelerator ? 3 : 1), -24) + 1e-30;
}

bool inside(float got, double exact, double bound) {
  return got >= bf16(exact - bound) && got <= bf16(exact + bound);
}

// ---------------------------------------------------------------- float projection
// The input holds exactly the dispatch's rows, so a tile reading past them
// would fail shader validation. The simdgroup tile reads K in steps of 64
// inputs, zeros past a row's end: K = 96 and 2080 end in part of a step, and
// K = 96 leaves six of its eight K parts without one.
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
            // A destination row of N + 96 columns at offset 32, one row more than
            // the dispatch writes; the sentinel must survive outside the tile.
            const uint32_t stride = N + 96, offset = 32;
            const uint64_t element = type == FloatOutput::Float32 ? 4 : 2;
            MetalBuffer output = backend.allocateBuffer(uint64_t{rows + 1} * stride * element, BufferStorage::Shared,
                                                        "float-output");
            std::memset(output.contents(), 0x7F, output.sizeBytes());
            CommandGraph graph;
            splash::ops::addGgufFloat(graph, input, w.segment, output, rows, stride, offset, type, {tile});
            static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
            size_t outside = 0, touched = 0;
            // The grid with its row tiles on x (FloatPlan::rowsFirst) writes the same bytes.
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

// BF16 weights, as some GGUFs store the MoE router: on both tiles, at every
// row count and destination floatProjection takes, the outputs of the F32
// tensor of their values bit for bit, the bytes outside the tile untouched.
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
          if (accelerator && rows < 16) continue;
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

// The F32 values of rows of quantized format f, as the token gather decodes
// them (gguf_embed_f32_<format>, which load-time widening runs).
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

// The native rows of every quantized format, as an MLX checkpoint's quantized
// router loads: on both tiles, at the row counts and fp32 destination
// bfloat16Weights takes and at K of whole blocks of 96 and 160 (the
// simdgroup tile's last step half full) to 2048, the outputs of the F32
// values the token gather decodes from the rows bit for bit, the bytes
// outside the tile untouched; a bf16 destination is refused. Each `draw` has
// weights and rows of its own: the test's is 0, float-stress's count from it.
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

// Two projections of one quantized format's native rows of one input in one
// dispatch, and one beside the F32 values of another in two: each
// projection's fp32 outputs and the bytes around them those of its own
// dispatch bit for bit, at decode and prefill row counts on either tile, at
// K = 160 (a half-full last simdgroup step) and 2048.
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

// Two float projections of one input, each into a destination of its own
// stride and offset and on a tile of its own, as the QSA indexer projects its
// query and key: at decode and prefill row counts and bf16 and fp32
// destinations, one dispatch when they share a value type and a tile and two
// otherwise, each projection's outputs and the bytes around them those of its
// own dispatch bit for bit.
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

// A fused projection with a float segment of `floatColumns` columns, as the
// GDN input (qkv | z | alpha-beta) of a GGUF storing alpha/beta as F32 (64
// columns on the 35B, 96 on the 27B): the float projection writes the float
// segment's columns, the quantized kernels the others bit for bit as without
// it, and the padding past the last segment stays unwritten; decode through
// both GGUF decode families (register, staged) at one lane to a full batch, and
// prefill, where a one-core device takes the neural accelerator float tile
// from 16 rows.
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
    // The scratch of the plan, whose staged tiles may split K and hold more rows than the step.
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

// A projection of float segments alone runs no quantized kernel, so it leaves
// the scratch table as it found it: an Apple9 register plan chained after it
// on the same input (as the draft chains its head and selector) prepares its
// own table and writes what it writes alone, bit for bit.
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
    // The buffers hold the plans' rows, whose tiles may hold more rows than
    // the step.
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

// ---------------------------------------------------------------- MoE
// The fp64 gate and up products of (row, expert), shared by every plan.
struct GateUp {
  std::vector<Dot> gate, up;
};

struct Stats {
  size_t outputs = 0, gateUpFlips = 0, downFlips = 0;
  // The worst |error| relative to the magnitudes its products sum (sum |x w|).
  double gateUpWorst = 0, downWorst = 0;
};

// A pipeline's name without the slices suffix of the test's routing
// (ops::CompiledMoeRouting).
std::string_view withoutSlices(std::string_view name) {
  for (const std::string_view suffix :
       {kShape.compiledRouting()->activationSuffix, kShape.compiledRouting()->slicesSuffix})
    if (name.ends_with(suffix)) name = name.substr(0, name.size() - suffix.size());
  return name;
}

// The dispatches of `graph` on the grids of their bounds, every tile a step
// could fill, with a gate/up pass split into the gate and up passes
// (gguf_moe_test.metal's gguf_moe_test_m<rows>_gate and _up, on the down
// pass's expert tile), the gate parked in `gate`, of the intermediate's size;
// the passes' parameters live in `passes`. A gate/up pass that reads its
// step's rows in place (MoeGgufGateUpParams::input_rows): its two passes read
// the tiles' grouped rows, which a gather (moe_gather_rows, of `gathers`)
// writes into `grouped` before them. Passes on the matrix tile
// (MoeConfig::matrixTile) have the staged 32-row ones for reference, whose
// down threadgroups run a column tile each. The int8 passes stay as they are.
std::vector<ComputeDispatch> fullGridsTwoPasses(const CommandGraph &graph, const MetalBuffer &gate,
                                                std::deque<MoeGgufExpertParams> &passes, CommandGraph &gathers,
                                                const MetalBuffer &grouped) {
  constexpr std::string_view kMerged = "moe_expert_gguf_m", kMatrix = "moe_expert_gguf_matrix";
  std::vector<ComputeDispatch> dispatches;
  for (ComputeDispatch dispatch : graph.dispatches()) {
    dispatch.indirectThreadgroups = {};
    if (dispatch.pipelineName.starts_with(kMatrix)) {
      dispatch.pipelineName = std::string(kMerged) + "32" + dispatch.pipelineName.substr(kMatrix.size());
      if (withoutSlices(dispatch.pipelineName).ends_with("_down")) dispatch.threadgroups.x = kHidden / GGUF_TILE_COLUMNS;
    }
    const size_t merged = dispatch.pipelineName.rfind("_gate_up");
    if (merged == std::string::npos || dispatch.pipelineName.starts_with("moe_expert_int8_")) {
      dispatches.push_back(std::move(dispatch));
      continue;
    }
    // Input, tiles, tile count, gate's and up's shared planes, output, slot
    // table, expert scales, grouped routes, parameters and the routed
    // experts' chunks (an address table); a pass binds one projection's
    // shared planes, its output, the gate, the slot table and the expert
    // scales, and reaches the same chunks for its projection.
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
      // The reference decodes every format, of no function constants.
      pass.constants.clear();
      pass.buffers.resize(3);
      if (both.input_rows) pass.buffers[0].buffer = grouped;
      for (uint32_t plane = 0; plane < 3; ++plane)
        pass.buffers.push_back({3 + plane, dispatch.buffers[(up ? 6 : 3) + plane].buffer});
      pass.buffers.push_back({6, up ? dispatch.buffers[9].buffer : gate});
      pass.buffers.push_back({7, gate});
      pass.buffers.push_back({8, dispatch.buffers[10].buffer});
      pass.buffers.push_back({9, dispatch.buffers[11].buffer});
      // The pass's own parameters: the passes' sizes, floor and chunk slots, and
      // this pass's formats (its projection is its kernel's).
      const MoeGgufExpertParams &params = passes.emplace_back(MoeGgufExpertParams{
          both.input_size, both.output_size, both.experts, up ? both.up_routed_format : both.gate_routed_format,
          up ? both.up_shared_format : both.gate_shared_format, both.floor_slots, both.chunk_slots, both.tiles});
      pass.bytes[0] = {10, &params, sizeof(params)};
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

// Each grouped row's tile by the tiles' first rows, UINT32_MAX where none
// holds it: a step's routes' rows, which no tile's rows pass or share.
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

// The grouping of a run whose grouped routes and input held kCanary: as many
// tiles as each expert's routes fill, their live rows packed in tile order (a
// tile's first row where the tile before it's end), every route at a grouped
// row that names it back in a tile of its expert, and the rows past the
// tiles' written neither by the grouping nor by the gather (the passes'
// matmuls read up to tileRows - 1 of them past a last tile's live rows), but
// where the router's scores, which come first in the grouped input, overwrote
// them.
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

// A run's output rows and, per route, whether its expert tile ran the column tile (columnTile, on the staged expert
// passes).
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
// The first `rows` rows of two runs: rows whose routes ran the same tile kinds are bitwise equal, as a row's output
// depends on its own routes only and a route's on its tile kind only (the rows of one expert tile are independent);
// of the `compared` rows that ran them, `differ` counts the rows that are not. Rows whose routes ran other tile kinds,
// which lie within fp64 in both runs (runPlan), are counted in `acrossKinds`.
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
// The first `rows` rows of a prefill chunk against the widest chunk and against the chunk before it, which holds more
// rows than it but whose routes run more of its own tile kinds than the widest's do (a lone row's routes run the
// column tile, a wide chunk's mostly the staged tile, so the widest chunk can compare none of a narrow chunk's rows).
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
// A set's first run against its partner of the same tile kinds by construction: the same plan run again on fresh
// scratch, whose grouping orders each expert's routes anew but routes every row as before, so each route runs the
// tile kind it ran and every row must compare bitwise. The set's runs of other rows compare only the rows whose
// routes happen to run the same kinds, which a shape need not have (a 512-expert block's narrow chunks run the column
// tile where its widest runs staged); this pair keeps the comparison from testing nothing. Returns the failures.
int compareRepeat(const MoeRun &first, const MoeRun &again, const std::string &label) {
  const uint32_t rows = uint32_t(first.output.size() / kHidden);
  const RowComparison c =
      again.output.size() == first.output.size() ? compareRows(again, first, rows) : RowComparison{};
  if (c.compared == rows && !c.differ) return 0;
  printf("  %s: a repeat of the run compared %u of its %u rows bitwise, %u differ FAIL\n", label.c_str(), c.compared,
         rows, c.differ);
  return 1;
}

// A product times a positive scale s, as an expert pass multiplies its fp32 sum by its expert's scale
// (ops::BlockMoeWeights::expertScales): its value, the magnitudes its error bounds rest on and so the bounds
// (projectionBound) times s, which also covers the rounding of the multiplication (2^-24 of the value).
Dot scaled(const Dot &d, double s) { return {d.value * s, d.magnitude * s, d.inputs * s, d.largest}; }

// The error int8 activations add to a projection (MoeConfig::int8Passes): each input codes to within half its
// group's step, max|x| / 127 over 64 inputs, so a group adds at most half a step times the sum of its |w|.
double int8ActivationError(const float *x, const float *w, uint32_t K) {
  double error = 0;
  for (uint32_t g = 0; g < K; g += GGUF_PREFILL_INT8_GROUP) {
    double largest = 0, weights = 0;
    for (uint32_t k = g; k < g + GGUF_PREFILL_INT8_GROUP; ++k) {
      largest = std::max(largest, double(std::fabs(x[k])));
      weights += std::fabs(w[k]);
    }
    error += largest / 254.0 * weights;
  }
  return error;
}

// Whether a pass is the gate/up and down passes chained in one dispatch (MoeConfig::chainedPasses).
bool chainedPass(std::string_view pipeline) {
  const std::string_view pass = withoutSlices(pipeline);
  return pass.ends_with("_chained") || pass.ends_with("_chained_mixed");
}

// One plan's run checked against the fp64 model, gate and up in one pass on the staged tiles or apart on the int8
// passes (each pass then inside the int8 rule's interval too); returns its output rows and the tile kinds of its
// routes. Chained passes run with `polls` loads a down threadgroup (MoeGgufChainedParams).
MoeRun runPlan(MetalBackend &backend, const Model &m, Buffers &b, const MoePlan &plan,
               std::map<std::pair<uint32_t, uint32_t>, GateUp> &products, Stats &stats, const std::string &label,
               bool twoPasses = true, uint32_t polls = MOE_CHAINED_POLLS) {
  const uint32_t rows = plan.rows();
  allocate(backend, b, plan);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  for (const MetalBuffer *buffer : {&b.moe.scratch.groupedRoutes, &b.moe.scratch.groupedInput})
    std::memset(buffer->contents(), kCanary, buffer->sizeBytes());
  // Counters the grouping must zero for chained passes.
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
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *routing = static_cast<const float *>(b.moe.scratch.routingWeights.contents());
  const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
  const auto *intermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  const auto *down = static_cast<const __bf16 *>(b.moe.scratch.expertOutput.contents());
  const auto *output = static_cast<const __bf16 *>(b.moe.output.contents());
  const uint32_t tiles = *static_cast<const uint32_t *>(b.moe.scratch.tileCount.contents());
  require(tiles <= plan.maximumTiles(), label + ": tile count exceeds its bound");
  checkGrouping(b.moe.scratch, plan, label);
  // Each expert pass runs the live tiles of its column tiles; gate and up run
  // in one pass (_gate_up, _gate_up_mixed where their formats differ), then
  // down.
  // Chained passes run the live tiles' gate/up and down column tiles on a grid of one dimension.
  uint32_t gateUpPasses = 0, downPasses = 0, int8Passes = 0;
  for (const ComputeDispatch &dispatch : graph.dispatches()) {
    const uint32_t *grid = nullptr;
    if (const MetalBuffer &buffer = dispatch.indirectThreadgroups.buffer)
      grid = static_cast<const uint32_t *>(buffer.contents()) + dispatch.indirectThreadgroups.offsetBytes / 4;
    const bool chainedGrid = chainedPass(dispatch.pipelineName);
    require(dispatch.pipelineName.starts_with("moe_expert_") == (grid != nullptr) &&
                (!grid || ((chainedGrid ? grid[0] == dispatch.threadgroups.x / plan.maximumTiles() * tiles &&
                                              grid[1] == 1 && dispatch.threadgroups.y == 1
                                        : grid[0] == dispatch.threadgroups.x && grid[1] == tiles &&
                                              dispatch.threadgroups.y == plan.maximumTiles()) &&
                           grid[2] == 1)),
            label + ": " + dispatch.pipelineName + " runs another grid than its live tiles");
    const std::string_view pass = withoutSlices(dispatch.pipelineName);
    gateUpPasses += pass.ends_with("_gate_up") || pass.ends_with("_gate_up_mixed") || chainedGrid;
    downPasses += pass.ends_with("_down") || chainedGrid;
    int8Passes += pass.starts_with("moe_expert_int8_");
  }
  const bool int8 = int8Passes != 0;
  require(gateUpPasses == 1 && downPasses == 1 && (!int8 || int8Passes == 2),
          label + ": gate and up do not run in one pass before down");
  // The int8 passes' intermediate: a grouped row's value n as the down pass takes it, its code times its group's
  // scale, which lies beside the scale times the sum of the group's codes.
  const uint32_t routes = rows * kRoutes;
  const auto *codes = static_cast<const int8_t *>(b.moe.scratch.intermediateCodes.contents());
  const auto *scales = static_cast<const float *>(b.moe.scratch.intermediateScales.contents());
  const auto coded = [&](uint32_t grouped, uint32_t n) {
    const uint32_t k = n % GGUF_PREFILL_INT8_GROUP, g = n - k;
    return codes[uint64_t{grouped} * kIntermediate + g + gguf_int8_rows_position(k)];
  };
  const auto groupScale = [&](uint32_t grouped, uint32_t n) {
    return scales + 2 * (uint64_t{n / GGUF_PREFILL_INT8_GROUP} * routes + grouped);
  };
  if (int8)
    for (uint32_t grouped = 0; grouped < routes; ++grouped)
      for (uint32_t n = 0; n < kIntermediate; n += GGUF_PREFILL_INT8_GROUP) {
        int sum = 0;
        for (uint32_t k = 0; k < GGUF_PREFILL_INT8_GROUP; ++k) sum += coded(grouped, n + k);
        const float *scale = groupScale(grouped, n);
        require(scale[1] == scale[0] * float(sum), label + ": a group's scale does not carry its codes' sum");
      }
  for (uint32_t r = 0; r < rows; ++r) {
    const float *x = b.input.data() + uint64_t{r} * kHidden;
    // Routes: the fp64 top-k by descending key, ascending id, the key the
    // score or, biased, sigmoid(score) plus the expert's bias (which moves by
    // at most a quarter of the score's error); the GPU's fp32 scores may
    // reorder only experts closer than their error bounds.
    const auto sigmoid = [](double value) { return 1.0 / (1.0 + std::exp(-value)); };
    std::array<double, kExperts> score{}, bound{}, key{}, keyBound{};
    for (uint32_t e = 0; e < kExperts; ++e) {
      const Dot d = dot(x, m.router.row(e), kHidden);
      score[e] = d.value;
      bound[e] = floatBound(d, kHidden, plan.configuration().router.tile);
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
    // fp32 weights: a softmax weight moves by at most twice the largest score
    // error of the routes (relative), a sigmoid by its argument's error, and
    // a sigmoid over the sum of the top k's sigmoids by twice it; the
    // routing's scale multiplies them. Under mass ranks a softmax weight is
    // its exp over the sum of the top kMassRanks' exps.
    const auto weight = [&](uint32_t rank) {
      return kShape.router == splash::ops::MoeRouter::Softmax ? std::exp(score[order[rank]] - score[order[0]])
                                                              : sigmoid(score[order[rank]]);
    };
    double denominator = 0, scoreError = 0;
    for (uint32_t rank = 0; rank < std::max(kTopK, kMassRanks); ++rank) {
      if (rank < kMassRanks) denominator += weight(rank);
      scoreError = std::max(scoreError, bound[order[rank]]);
    }
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      const double want = weight(rank) / denominator * kShape.routedScale;
      require(std::fabs(routing[r * kRoutes + rank] - want) <= want * (2 * scoreError + std::ldexp(1.0, -18)),
              label + ": routing weight of row " + std::to_string(r) + " differs from the fp64 router's");
    }
    // Every shared slice weighs the sigmoid of the scalar gate, or exactly 1.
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

    // Each route: silu(gate) * up from the fp64 products, then down over the
    // GPU's own intermediate, then the weighted sum over the GPU's outputs,
    // each product times its expert's scale of its projection. A shared
    // slice's rows are its slice of the shared expert's (and of its down
    // projection, the rows of its column window).
    std::vector<double> expected(kHidden), magnitude(kHidden);
    for (uint32_t c = 0; c < kHidden; ++c) expected[c] = b.residual[uint64_t{r} * kHidden + c];
    for (uint32_t slot = 0; slot < kRoutes; ++slot) {
      const uint32_t route = r * kRoutes + slot, expert = selected[route], grouped = routeRows[route];
      const bool isShared = expert >= kExperts;
      // The expert's place among the routed experts or the shared slices.
      const uint64_t place = isShared ? expert - kExperts : expert;
      GateUp &gu = products[{r, expert}];
      if (gu.gate.empty())
        for (uint32_t n = 0; n < kIntermediate; ++n) {
          const uint64_t row = place * kIntermediate + n;
          gu.gate.push_back(dot(x, (isShared ? m.shared[0] : m.routed[0]).row(row), kHidden));
          gu.up.push_back(dot(x, (isShared ? m.shared[1] : m.routed[1]).row(row), kHidden));
        }
      std::vector<float> h(kIntermediate);
      for (uint32_t n = 0; n < kIntermediate; ++n) {
        const Dot g = scaled(gu.gate[n], m.scale(0, expert)), u = scaled(gu.up[n], m.scale(1, expert));
        const uint64_t weightRow = place * kIntermediate + n;
        const double eg = int8 ? projectionBound(g, false) +
                                     m.scale(0, expert) * int8ActivationError(
                                                              x, (isShared ? m.shared[0] : m.routed[0]).row(weightRow),
                                                              kHidden)
                               : projectionBound(g, true);
        const double eu = int8 ? projectionBound(u, false) +
                                     m.scale(1, expert) * int8ActivationError(
                                                              x, (isShared ? m.shared[1] : m.routed[1]).row(weightRow),
                                                              kHidden)
                               : projectionBound(u, true);
        // The activation of bf16(u) and bf16(g) rounded to bf16: the gate
        // factor over the gate's interval (its minimum inside if the interval
        // holds it) times the up factor over the up interval.
        const double g0 = bf16(g.value - eg), g1 = bf16(g.value + eg);
        double s0 = std::min(gateFactor(g0), gateFactor(g1)), s1 = std::max(gateFactor(g0), gateFactor(g1));
        if (g0 < kGateArgmin && g1 > kGateArgmin) s0 = gateFactor(kGateArgmin);
        double lo = 1e300, hi = -1e300;
        for (const double sc : {s0, s1})
          for (const double uc : {upFactor(bf16(u.value - eu)), upFactor(bf16(u.value + eu))}) {
            lo = std::min(lo, uc * sc);
            hi = std::max(hi, uc * sc);
          }
        // GELU-tanh (gguf-moe-gemma): the kernel's fp32 1 + tanh(z) cancels for a negative gate, where
        // precise::tanh is within a few ulps (2^-24 each) of -1, or is -1, which makes the gate factor exactly 0
        // past g ~ -5.1. Its absolute error is then up to 0.5 |g| x 8 ulps, times the up factor, a term the
        // relative slack misses (an M5 Max, staged decode B64: 0 outside [0.000000, 0.000001]). Emulated
        // on the CPU (bf16 g in [-7, -3], |u| 0.5-8, tanh +-4 ulps): the old bound fails 1,505,976 of 3,600,090
        // such cases, this one none.
        // An int8 plan stores the value to within half a step of its group.
        const double step8 = int8 ? groupScale(grouped, n)[0] : 0;
        double slack = std::ldexp(std::max(std::fabs(lo), std::fabs(hi)), -8) + 1e-7 + 0.5001 * step8;
        if (GGUF_MOE_GELU_TANH)
          slack += std::max(std::fabs(upFactor(bf16(u.value - eu))), std::fabs(upFactor(bf16(u.value + eu)))) * 0.5 *
                   std::max(std::fabs(g0), std::fabs(g1)) * std::ldexp(1.0, -21);
        const float got = int8 ? float(coded(grouped, n)) * groupScale(grouped, n)[0]
                               : float(intermediate[uint64_t{grouped} * kIntermediate + n]);
        h[n] = got;
        const double exact = upFactor(bf16(u.value)) * gateFactor(bf16(g.value));
        if (!(got >= bf16(lo - slack) && got <= bf16(hi + slack)))
          fail(label + ": gate/up of row " + std::to_string(r) + " expert " + std::to_string(expert) + " column " +
               std::to_string(n) + ": " + std::to_string(got) + " outside [" + std::to_string(lo) + ", " +
               std::to_string(hi) + "]");
        stats.gateUpFlips += got != bf16(exact);
        // First order in the two products' magnitudes: |gate(g) up'(u)| sum|x w_u| + |up(u) gate'(g)| sum|x w_g|,
        // the derivatives by central differences.
        const double step = 1e-6 * (1.0 + std::fabs(g.value) + std::fabs(u.value));
        const double gateSlope = (gateFactor(g.value + step) - gateFactor(g.value - step)) / (2 * step);
        const double upSlope = (upFactor(u.value + step) - upFactor(u.value - step)) / (2 * step);
        const double scale = std::fabs(gateFactor(g.value) * upSlope) * u.magnitude +
                             std::fabs(upFactor(u.value) * gateSlope) * g.magnitude;
        stats.gateUpWorst = std::max(stats.gateUpWorst, std::fabs(got - exact) / scale);
      }
      for (uint32_t n = 0; n < kHidden; ++n) {
        const uint64_t row = place * kHidden + n;
        const float *w = (isShared ? m.shared[2] : m.routed[2]).row(row);
        const Dot y = scaled(dot(h.data(), w, kIntermediate), m.scale(2, expert));
        // (An int8 plan's h are the values its codes stand for.)
        const double e = projectionBound(y, !int8);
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
  // Bitwise the output of the same dispatches again, whose grouping orders each expert's routes anew (its atomics),
  // and of every tile's threadgroups and two gate/up passes.
  for (int repeat = 0; repeat < 2; ++repeat) {
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    static_cast<void>(backend.submitCommandAsync(step).wait());
    require(!std::memcmp(result.output.data(), output, result.output.size() * 2),
            label + ": the output differs from a repeat of the run");
  }
  if (!twoPasses || (plan.configuration().matrixTile && readByEntry(m))) return result;
  std::deque<MoeGgufExpertParams> passes;
  // The gate of the steps' tiles' grouped rows, and their input, as many as a gather writes into a grouped input.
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

// Each buffer a decode plan and a 32-row prefill plan reach, at its extent and one element
// short, and each weight: the planes of every shared expert tensor and each
// region of every chunk of the routed experts
// (a floor chunk and elastic chunks of other slots, the last holding fewer),
// whose rows fill whole tiles, in units of a row's group of 32 inputs or meta
// unit (metal/abi/QuantFormat.h), also of routed formats with a second plane
// (Q5_K, Q6_K and Q3_K), and a gated shared expert's scalar gate's fp32
// weights. A region of the floor chunk or of an elastic chunk one element
// short, chunks that hold fewer slots than the block, a floor or elastic
// chunks of more slots than their views hold and a malformed list of them
// are refused where the chunks are made (ExpertChunks::of); a block
// without chunks, or with chunks made for another block, is refused by its
// MoE.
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
  // The chunks `planes`, a floor of `floor` slots and elastic chunks of
  // `elastic` slots each, for the routed experts of `weights`
  // (ExpertChunks::of).
  const auto chunksOf = [](const BlockMoeWeights &weights, std::vector<MetalBuffer> planes, uint32_t floor,
                           uint32_t elastic) {
    return ExpertChunks::of(std::move(planes), floor, elastic, weights.slots, weights.gate.routed, weights.up.routed,
                            weights.down.routed);
  };
  // A weight buffer of the block `base` that `with` puts in its place.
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
    const QuantizedSegment &tensor = (blocks.*member).shared;
    const QuantFormat &format = kQuantFormats[tensor.formatId];
    const uint64_t groups = uint64_t{tensor.outputSize} * (tensor.inputSize / 32);
    for (const auto &[plane, planeName, unitBytes, units] :
         {std::tuple{&QuantizedSegment::plane0, " plane0", format.plane0_bytes, groups},
          std::tuple{&QuantizedSegment::plane1, " plane1", format.plane1_bytes, groups},
          std::tuple{&QuantizedSegment::meta, " meta", format.meta_bytes, groups / format.meta_groups}}) {
      // A block without a shared expert has no shared planes.
      if (!unitBytes || !kSharedSlices) continue;
      requireWeightExtent(blocks, tensor.*plane, units * unitBytes, unitBytes,
                          std::string("MoE shared ") + name + planeName,
                          [&](BlockMoeWeights &changed, const MetalBuffer &view) {
                            (changed.*member).shared.*plane = view;
                          });
    }
    // Each region of each chunk of the routed experts, of its slots' rows.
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
  // Chunks without the last, a floor or elastic chunks of no slots or of
  // more slots than their views hold, or a list that ends inside a chunk.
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
  refused(planes, floorSlots + 1, chunkSlots, "MoE expert gate chunk 0 plane0 buffer holds",
          "have a floor of more slots than the floor chunk's views");
  refused(planes, floorSlots, chunkSlots + 1, "MoE expert gate chunk 1 plane0 buffer holds",
          "have elastic chunks of more slots than their views");
  refused({planes.begin(), planes.end() - 1}, floorSlots, chunkSlots, "MoE expert chunks take",
          "end inside a chunk");
  // A block without chunks, or with the chunks made for another block's
  // routed formats.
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

// The int8 passes (MoeConfig::int8Passes) of a block whose six projections are one format: af4g64 and af5g64, which
// the passes take (quant_moe_int8_format, and so moeInt8Experts for the block), run them, the gate/up pass inside the
// int8 rule's interval and the down pass inside fp64's over the codes it reads, a row's result the same in every chunk
// (its codes and sums depend on its own inputs alone); af3g64,
// which the int8 tile does not take, and Q8_0, which it takes for dense projections alone, keep the staged passes,
// and so does a plan without int8Passes (--activations bf16). As the plans select them, the passes run only
// where the device's family runs the int8 prefill tile (ProjectionCalibration::prefillInt8: not Apple9, where the
// tile's int8 fragments do not compute these products); elsewhere every plan keeps the staged passes. The wide
// fixtures of gguf-moe-e512 and gguf-moe-sigmoid (experts of 640 and 512 on a hidden size of 256) run them too.
int int8Experts(MetalBackend &backend) {
  std::mt19937 rng(139);
  int failures = 0;
  // The int8 passes are compiled for the SiLU routings' shared slices alone (moeInt8Experts).
  if (!kShape.compiledRouting()->activationSuffix.empty()) {
    printf("int8 passes: not compiled for the routing\n");
    return 0;
  }
  const bool runs =
      splash::ops::Linear(backend.capabilities(), splash::ops::Int8Activations::On, splash::ops::StepKind::Prefill).calibration().projection.prefillInt8;
  if (!runs)
    printf("int8 passes: not run here (the device's family does not run the int8 prefill tile); every plan keeps the "
           "staged passes\n");
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden, rng);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden, rng);
  for (float &v : b.residual) v = bf16(0.1f * v);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  for (const Fmt f : {fmtNamed("af4g64"), fmtNamed("af5g64"), fmtNamed("q80"), fmtNamed("af3g64")}) {
    const Model m = makeModel(backend, kShape, modelFormats(kShape, f, false, true), rng);
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    const bool takes = quant_moe_int8_format(f);
    const splash::ops::BlockMoeWeights *block = &m.weights;
    if (splash::ops::moeInt8Experts(kShape, {&block, 1}) != takes) {
      printf("  %s: moeInt8Experts %s the block FAIL\n", fmtName(f), takes ? "refuses" : "takes");
      ++failures;
    }
    for (const bool on : {true, false}) {
      const int before = failures;
      Stats stats;
      MoeRun widest;
      uint32_t compared = 0;
      for (const uint32_t rows : {kRaggedChunkRows, 33u, 16u, 1u}) {
        MoeConfig config{MoeExpertTile::M32};
        config.int8Passes = on && runs && takes;
        // One chunk's down threadgroups run several column tiles each: its rows too are the widest chunk's.
        if (config.int8Passes && rows == 33) config.downColumnTiles = splash::ops::kMoeDownColumnTiles;
        const MoePlan plan = MoE::plan(kShape, rows, config);
        const std::string label = std::string(fmtName(f)) + (on ? " int8" : " staged") + " prefill rows=" +
                                  std::to_string(rows);
        allocate(backend, b, plan);
        CommandGraph graph;
        splash::test::addMoeStep(graph, b.moe, m.weights, plan);
        const bool ran = std::ranges::any_of(graph.dispatches(), [](const ComputeDispatch &d) {
          return d.pipelineName.starts_with("moe_expert_int8_");
        });
        if (ran != (on && takes && runs)) {
          printf("  %s: %s the int8 passes FAIL\n", label.c_str(), ran ? "ran" : "did not run");
          ++failures;
        }
        const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
        if (widest.output.empty()) {
          widest = result;
          continue;
        }
        if (on && takes && runs) {
          // Every row of a narrower chunk is the widest chunk's, bitwise, whatever tiles its routes ran.
          for (uint32_t r = 0; r < rows; ++r, ++compared)
            if (!std::equal(result.output.begin() + uint64_t{r} * kHidden,
                            result.output.begin() + uint64_t{r + 1} * kHidden,
                            widest.output.begin() + uint64_t{r} * kHidden)) {
              printf("  %s: row %u differs from the %u-row chunk's FAIL\n", label.c_str(), r, kRaggedChunkRows);
              ++failures;
              break;
            }
        }
      }
      printf("%-8s %s prefill 263/33/16/1: gate/up worst %.1e, down %.1e of sum|x w|, %u rows bitwise the widest "
             "chunk's %s\n",
             fmtName(f), on && takes && runs ? "int8  " : "staged", stats.gateUpWorst, stats.downWorst, compared,
             failures > before ? "FAIL" : "ok");
    }
  }
  return failures;
}

// A shared FFN writes token rows into the eventual combine destination.
// Even a row with no routed experts has its shared slot. Shuffle the
// packed rows so only routeRows identifies the slots to replace.
void sharedOutputScatter(MetalBackend &backend) {
  if constexpr (kSharedSlices != 1) return;
  for (const uint32_t rows : {1u, 7u, 67u}) {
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

    // Distinct exact bf16 values for routed rows, unused padding and the replacement.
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
        grouped[index[route + kTopK] * kHidden + d] = shared[at];
        for (uint32_t slot = 0; slot < kTopK; ++slot)
          if (index[route + slot] != UINT32_MAX)
            sum += weights[route + slot] * float(grouped[index[route + slot] * kHidden + d]);
        sum += weights[route + kTopK] * shared[at];
        expected[at] = __bf16(sum);
      }
    }
    b.output = bfloatBuffer(backend, shared, "scatter-shared");
    b.residual = bfloatBuffer(backend, residual, "scatter-residual");
    CommandGraph graph;
    splash::ops::lora::replaceSharedOutput(graph, b, plan);
    MoE::addCombine(graph, b, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(!std::memcmp(b.scratch.expertOutput.contents(), grouped.data(), grouped.size() * sizeof(__bf16)),
            "the shared scatter missed its grouped row or wrote a routed row or padding");
    require(!std::memcmp(b.output.contents(), expected.data(), expected.size() * sizeof(__bf16)),
            "combine did not add the weighted shared output exactly once");
  }
}

// Whether the device's plans run the matrix tile (MoeConfig::matrixTile).
bool matrixTile(const MetalBackend &backend) {
  return splash::ops::KernelCalibration::of(backend.capabilities()).matmulLanes == splash::ops::MatmulLanes::Quads;
}
// The passes of 32-row tiles the device's plans run: the staged ones, and on
// the matrix tile where the family has it, in down threadgroups of one column
// tile and of several (MoeConfig::downColumnTiles).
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
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden, rng);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden, rng);
  for (float &v : b.residual) v = bf16(0.1f * v);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const MoeShape shape = kShape;
  // A model's prefill on the staged 32-row tiles, whose live-row matmuls
  // (moe_live_rows) differ by chunk, with the router on each float tile: a
  // row's result is the same in every chunk on one tile (either tile's scores
  // of a row depend on that row alone). A chunk of at most the decode tiles' 64 rows also runs its passes
  // chained (MoeConfig::chainedPasses), bitwise its passes apart, with down
  // threadgroups that poll and with ones that hand their tile off at once.
  // Where the family selects the matrix tile (matrixTile), every chunk runs on
  // it too, its down threadgroups of one column tile and of several
  // (MoeConfig::downColumnTiles) and its passes chained, bitwise the staged
  // passes (compareRepeat) and their two-pass reference (runPlan), or with
  // experts it reads by entry bitwise each other.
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
          if (!chain.matrixTile && rows > splash::ops::kMaximumDecodeTileRows) return;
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
  };
  // The models of every format (makeModel); a biased routing's, the formats
  // of the model it serves alone, which every other build sweeps through the
  // same tiles: NVFP4 gate and up with NVFP4 down of 64-element blocks (rows
  // of 320, not whole 256-element ones), Q5_K gate and up with Q8_0 down, and
  // gate and up in two formats (the _mixed pass).
  std::vector<std::array<Fmt, 6>> models;
  if (kShape.selectionBias) {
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
    // The rows of a run that differ from the widest dispatch's where their routes ran the same tile kinds.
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
    // A decode plan's chained passes (MoeConfig::chainedPasses): its output bitwise that of its passes apart, with
    // down threadgroups that poll for their tile's gate/up tiles and with ones that do not, which hand most down tiles
    // to the tile's last gate/up threadgroup.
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
      if (lanes <= 4 || lanes == SPLASH_MAXIMUM_BATCH_WIDTH)
        compareChained(lanes * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8}, run, label);
      // A row's result depends on its own routes and the tile kinds they
      // run only, not on the rows it is batched with (the tile rows of one
      // expert are independent).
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
    // Steps of 16 and 12 rows on 16-row tiles, the affine blocks' of a target of oQh experts (selectMoe): each pass
    // inside its fp64 interval and bitwise the passes apart (runPlan, gguf_moe_test_m16_*), a row bitwise where its
    // routes ran the same tile kinds as in the widest step.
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

// Concentrated and skewed loads: a router whose expert e scores 4 x[e], and
// rows whose first kExperts inputs rank the experts, the first at 1, the next
// expert at 0.5. When experts outnumber hidden columns, paired experts read
// the same column with opposite signs; the remaining inputs stay below 0.5.
// Every row (Concentrated) or
// six of every eight (Skewed) route to experts 0 and 1 first, the others to
// expert row % kExperts and the next. On the staged 32-row tiles of the
// Q4_K gate/up model, 1, 12 and 48 rows leave ragged tiles of 8- and 16-row
// matmuls; at 256 rows the concentrated load fills whole tiles and the skewed
// one leaves 16-row tails. A row's result is the same at every row count.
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
    b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
    b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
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
    // Chunks of 1 to 65 rows, whose concentrated rows leave experts 0 and 1 a tile of each count of live rows: the
    // matrix tile's outputs are the staged tile's, bit for bit, its passes chained at odd rows and apart, in
    // down threadgroups of several column tiles, at even ones, and it gathers no row, as a narrow staged step
    // (MoePlan::narrow) does not.
    uint32_t chunks = 0, differ = 0;
    for (uint32_t rows = 1; rows <= 65; ++rows) {
      std::array<std::vector<uint16_t>, 2> outputs;
      for (const bool matrix : {false, true}) {
        const MoePlan plan = MoE::plan(
            shape, rows, {.expertTile = MoeExpertTile::M32,
                          .chainedPasses = matrix && rows % 2,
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

// A router of a quantized format's native rows, as an MLX checkpoint's
// quantized router loads, routes as the F32 values the token gather decodes
// from them: the same experts, routing weights and outputs bit for bit, in
// decode at one lane to a full batch and in prefill with the router on each float
// tile.
int nativeRouter(MetalBackend &backend) {
  std::mt19937 rng(157);
  const MoeShape shape = kShape;
  Model m = makeModel(backend, shape, Q4K, true, rng);
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden, rng);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden, rng);
  for (float &v : b.residual) v = bf16(0.1f * v);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  // A plan's routes, routing weights and output rows.
  const auto run = [&](const MoePlan &plan, const QuantizedSegment &router) {
    allocate(backend, b, plan);
    m.weights.router = router;
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, m.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const uint64_t routes = uint64_t{plan.rows()} * kRoutes * 4, output = uint64_t{plan.rows()} * kHidden * 2;
    std::vector<uint8_t> bytes(2 * routes + output);
    std::memcpy(bytes.data(), b.moe.scratch.selectedExperts.contents(), routes);
    std::memcpy(bytes.data() + routes, b.moe.scratch.routingWeights.contents(), routes);
    std::memcpy(bytes.data() + 2 * routes, b.moe.output.contents(), output);
    return bytes;
  };
  if constexpr (kSharedSlices == 1) {
    // Omitting unused experts must leave the last row's groups intact,
    // even when just one route of that row would select the column tile.
    for (const MoeConfig &config : wideTilePasses(backend)) {
      const MoePlan plan = MoE::plan(shape, kRaggedChunkRows, config);
      const auto reference = run(plan, m.weights.router);
      const uint32_t tiles = *static_cast<const uint32_t *>(b.moe.scratch.tileCount.contents());
      std::memset(b.moe.output.contents(), 0xff, b.moe.output.sizeBytes());
      CommandGraph graph;
      MoE::addRouting(graph, b.moe, m.weights, plan, true);
      MoE::addRouted(graph, b.moe, m.weights, plan);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      require(*static_cast<const uint32_t *>(b.moe.scratch.tileCount.contents()) < tiles,
              "last-row routing kept all expert tiles");
      const auto *last = static_cast<const __bf16 *>(b.moe.output.contents()) + (plan.rows() - 1) * kHidden;
      require(!std::memcmp(last, reference.data() + reference.size() - 2 * kHidden, 2 * kHidden),
              "last-row routing changed the last row");
      const auto *experts = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
      const auto *route = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
      const auto *read = experts + (plan.rows() - 1) * kRoutes;
      for (uint32_t i = 0; i < plan.rows() * kRoutes; ++i) {
        const bool keep = i % kRoutes >= kTopK || std::find(read, read + kTopK, experts[i]) != read + kTopK;
        require((route[i] != UINT32_MAX) == keep, "last-row routing split an expert group");
      }
    }
  }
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

// The kernels read each routed expert from the slot its table names: the
// experts in slots permuted by sigma, with each expert's router row and scales
// moved to match (expert e routes as e' did where sigma(e) = e'), give the
// identity table's output bit for bit, in decode and in prefill.
// A biased routing's bias of `m` for the permuted experts `sigma` names
// (expert e the model's sigma(e)), as their router rows; none without one.
template <class Sigma> MetalBuffer permutedBias(MetalBackend &backend, const Model &m, Sigma sigma) {
  if (!kShape.selectionBias) return {};
  std::vector<float> bias(kExperts);
  for (uint32_t expert = 0; expert < kExperts; ++expert) bias[expert] = m.bias[sigma(expert)];
  return moe_fixture::upload(backend, bias.data(), bias.size() * sizeof(float), "permuted-bias");
}
// The expert scales of `m` for the permuted experts `sigma` names, as their
// router rows (ops::BlockMoeWeights::expertScales).
template <class Sigma> MetalBuffer permutedScales(MetalBackend &backend, const Model &m, Sigma sigma) {
  std::vector<float> scales(m.scales.size());
  for (uint32_t z = 0; z < 3; ++z)
    for (uint32_t expert = 0; expert < kExperts; ++expert)
      scales[z * kExperts + expert] = float(m.scale(z, sigma(expert)));
  return moe_fixture::upload(backend, scales.data(), scales.size() * sizeof(float), "permuted-scales");
}

// Draws a row of `input` again while two of its top k + 1 experts' keys (runPlan's) lie closer than fp32 scores may
// tell apart, 2^-18 of what their products sum to in magnitude. Scores that round alike tie, a selection then takes the
// lower id, and the same experts under other ids route the row otherwise, rightly: a comparison of the two would fail
// for that. It did on an M6 where a row's last routed expert and the next scored 2e-7 apart. Its redraws come from
// the caller's generator.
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

int permutedSlots(MetalBackend &backend) {
  std::mt19937 rng(163);
  const MoeShape shape = kShape;
  const auto sigma = [](uint32_t expert) { return (expert * 7 + 3) % kExperts; };
  const Model m = makeModel(backend, shape, 0, false, rng);
  Model permuted = m;
  MetalBuffer table = backend.allocateBuffer(uint64_t{kExperts} * sizeof(uint32_t), BufferStorage::Shared,
                                             "permuted-slots");
  std::vector<float> router(m.router.values.size());
  for (uint32_t expert = 0; expert < kExperts; ++expert) {
    static_cast<uint32_t *>(table.contents())[expert] = sigma(expert);
    std::copy_n(m.router.row(sigma(expert)), kHidden, router.begin() + uint64_t{expert} * kHidden);
  }
  permuted.weights.slotTable = table;
  permuted.weights.router = floatSegment(backend, router, kExperts, kHidden);
  permuted.weights.selectionBias = permutedBias(backend, m, sigma);
  permuted.weights.expertScales = permutedScales(backend, m, sigma);
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden, rng);
  rankApart(b.input, m, rng);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden, rng);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const auto run = [&](const Model &model, const MoePlan &plan) {
    allocate(backend, b, plan);
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, model.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    return std::vector<uint16_t>(output, output + uint64_t{plan.rows()} * kHidden);
  };
  int failures = 0;
  std::vector<MoePlan> plans{
      MoE::plan(shape, SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8})};
  for (const MoeConfig &config : wideTilePasses(backend)) plans.push_back(MoE::plan(shape, kRaggedChunkRows, config));
  for (const MoePlan &plan : plans)
    if (run(m, plan) != run(permuted, plan)) {
      printf("  permuted slots, %u rows%s: the output differs from the identity table's FAIL\n", plan.rows(),
             plan.configuration().matrixTile ? " on the matrix tile" : "");
      ++failures;
    }
  printf("%-20s %s permuted slot table, decode B%u and prefill %u: %s\n", formatNames(m).c_str(),
         matrixTile(backend) ? "both    " : "staged  ", SPLASH_MAXIMUM_BATCH_WIDTH, kRaggedChunkRows,
         failures ? "FAIL" : "ok");
  return failures;
}

// The kernels find a slot in its chunk (moe_expert_chunk): the experts copied
// into a floor chunk of kMultiChunkFloorSlots slots and elastic chunks of
// kMultiChunkSlots, the last of fewer, in slots permuted by sigma across the
// floor and elastic chunks as permutedSlots permutes them, give the
// output of the one chunk and identity table bit for bit, in decode of one
// lane to a full batch and prefill 33 and 263 (column tiles in decode, and gate and up in one pass
// in their own formats and in the gate's), each in the first formats and in
// Q5_K's, whose formats have a second plane, so every chunk's plane1 regions
// are read.
int chunkedSlots(MetalBackend &backend) {
  std::mt19937 rng(167);
  const MoeShape shape = kShape;
  const auto sigma = [](uint32_t expert) { return (expert * 7 + 3) % kExperts; };
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden, rng);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden, rng);
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const auto run = [&](const BlockMoeWeights &weights, const MoePlan &plan) {
    allocate(backend, b, plan);
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    return std::vector<uint16_t>(output, output + uint64_t{plan.rows()} * kHidden);
  };
  int failures = 0;
  for (const bool upInGateFormats : {false, true}) {
    for (const int format : {0, int(Q5K)}) {
      const Model m = makeModel(backend, shape, format, upInGateFormats, rng);
      rankApart(b.input, m, rng);
      b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
      BlockMoeWeights chunked = chunkedWeights(backend, m, kMultiChunkFloorSlots, kMultiChunkSlots);
      MetalBuffer table = backend.allocateBuffer(uint64_t{kExperts} * sizeof(uint32_t), BufferStorage::Shared,
                                                 "chunked-slots");
      std::vector<float> router(m.router.values.size());
      for (uint32_t expert = 0; expert < kExperts; ++expert) {
        static_cast<uint32_t *>(table.contents())[expert] = sigma(expert);
        std::copy_n(m.router.row(sigma(expert)), kHidden, router.begin() + uint64_t{expert} * kHidden);
      }
      chunked.slotTable = table;
      chunked.router = floatSegment(backend, router, kExperts, kHidden);
      chunked.selectionBias = permutedBias(backend, m, sigma);
      chunked.expertScales = permutedScales(backend, m, sigma);
      std::vector<MoePlan> plans;
      for (const uint32_t lanes : checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        plans.push_back(MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, MoeConfig{MoeExpertTile::M8}));
      for (const uint32_t rows : {33u, kRaggedChunkRows})
        for (const MoeConfig &config : wideTilePasses(backend)) plans.push_back(MoE::plan(shape, rows, config));
      int tileFailures = 0;
      for (const MoePlan &plan : plans)
        if (run(m.weights, plan) != run(chunked, plan)) {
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

// A decode step whose lanes hold fewer rows than the step routes its lanes'
// rows alone (MoeBuffers::laneRows): a routed route of a row of no lane
// stays out of every tile with the route row ~0u, every other route
// round-trips and the tiles hold exactly those routes, a row of no lane stays
// finite (its residual and shared expert), and every lane's row's output is
// bitwise the all-rows run's, where its routes run the same tile kinds (a
// row's output depends on its own routes and their tile kinds only). Lanes
// that hold every row of the step route as the all-rows grouping, bitwise.
// The rows and the router are the case's own, so those kinds are: every row
// routes experts 0 to kTopK - 2 and, but for each lane's first row, which
// takes expert kTopK + lane alone (the column tile in both runs), expert
// kTopK - 1, whose tiles stay staged in both runs. The steps' lanes are
// packed from row 0, as the selector lays them out, and their rows of no lane
// follow them: eight lanes of 8, 5, 2, 1, 7, 3, 8 and 1 rows of a step of
// 64, its last 29 rows of no lane; and three lanes of 6, 2 and 3 rows
// of a step of 60, its last 49. And the eight lanes of a step of 96 rows, past
// the chained steps', on the passes `config` names: the matrix tile's, whose
// lanes read their rows through the grouping's routes, against the all-rows
// run of the staged ones.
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
  // A biased routing's biases are zero here, so that its sigmoid keys rank
  // the experts as their inputs do.
  if (kShape.selectionBias) {
    m.bias.assign(kExperts, 0.0f);
    m.weights.selectionBias = moe_fixture::upload(backend, m.bias.data(), m.bias.size() * sizeof(float), "zero-bias");
  }
  const MoePlan plan = MoE::plan(shape, rows, config), staged = MoE::plan(shape, rows, {config.expertTile});
  const uint32_t tileRows = plan.tileRows();
  // Each row's lane, or none.
  constexpr uint32_t kNoLane = UINT32_MAX;
  std::vector<uint32_t> laneOf(rows, kNoLane);
  for (uint32_t lane = 0; lane < lanes.size(); ++lane)
    std::fill_n(laneOf.begin() + lanes[lane].first, lanes[lane].rows, lane);
  const auto own = [&](uint32_t row) { return laneOf[row] != kNoLane && row == lanes[laneOf[row]].first; };
  // Lanes of eight rows, the last of the rest, that hold every row of the
  // step.
  std::vector<SplashLaneRows> every;
  for (uint32_t first = 0; first < rows; first += 8) every.push_back({first, std::min(8u, rows - first)});
  if (every.size() > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::logic_error("a step of more rows than the most lanes of 8");
  // Inputs within 0.25 of zero, which score an expert at most 1, and a row's
  // route k at 1 - k / (2 kTopK), which scores its expert above 2.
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
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{rows} * kHidden * 2, "moe-output");
  // A run's output rows and, per route, its tile kind: column or not,
  // UINT32_MAX where the run left it out. Without lanes every row routes.
  const auto run = [&](const std::vector<SplashLaneRows> &layout, const MoePlan &plan) {
    allocate(backend, b, plan);
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    b.moe.lanes = uint32_t(layout.size());
    b.moe.laneRows = layout.empty() ? MetalBuffer{}
                                    : upload(backend, layout.data(), layout.size() * sizeof(SplashLaneRows), "lanes");
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, m.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
    const auto *tiles = static_cast<const MoeTileDescriptor *>(b.moe.scratch.tileDescriptors.contents());
    const std::vector<uint32_t> tileOf = rowTiles(b.moe.scratch, plan, name);
    std::vector<uint32_t> kinds(uint64_t{rows} * kRoutes);
    for (uint32_t route = 0; route < kinds.size(); ++route)
      kinds[route] = routeRows[route] == UINT32_MAX ? UINT32_MAX
                                                    : uint32_t(moe_column_tile(tiles, tileOf[routeRows[route]]));
    return std::pair{std::vector<uint16_t>(output, output + uint64_t{rows} * kHidden), kinds};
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

// A backend that stages every expert tile (BackendInstrumentation::
// stageExpertTiles, function constant kMoeStagedOnly) runs no column tile:
// eight rows, whose routes leave most of their experts' only tiles at one or
// two rows, which the default passes run on the column tile, give each row
// the bits that the same rows three times over give it, where each of a
// row's experts holds at least its three copies and runs the staged tile. The
// rows that ran a column route on the default passes, and how many of them
// that changed, are counted. The staged backend's run is held to its repeats
// alone: the two-pass reference (gguf_moe_test.metal) takes the column tile.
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
  const auto upload = [&](MetalBackend &on, Buffers &buffers) {
    buffers.moe.input = bfloatBuffer(on, buffers.input, "moe-input");
    buffers.moe.residual = bfloatBuffer(on, buffers.residual, "moe-residual");
    buffers.moe.output = zeros(on, uint64_t{copies} * rows * kHidden * 2, "moe-output");
  };
  upload(backend, b);
  upload(staged, bs);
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

// The formats the matrix tile reads by entry give every group the values they give by chunk, bit for bit.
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

// Unit weights give a sum of 64 on the live rows. Padding must contribute
// zero even when the next expert's rows are already filled.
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

// Zero polls do not force a handoff: a down group can still start after its producer.
// Model every down group giving up first, then dispatch only the producers. The
// marks are kMoeChainedGivenUp and kMoeChainedReady in moe_gguf.metal.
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

// Grouping can permute an expert's rows between runs. Compare in route order
// before weighting can hide a bad expert behind BF16 rounding. Returns the
// first route whose gate/up or down row differs, or an empty string.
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

// Compare chained and separate passes on fresh rows, from single-row columns
// through partial and full tiles, on the matrix tile too where the family has
// it. Exercise both polling and handoff, and mixed codebooks and grid lookups
// as well as affine experts.
// A race may show in few runs, so count every run that differs and return
// the iterations that had one.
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
  // 64 rows on 8-row tiles add load past production, which chains 8-row tiles up to 32 rows (ops::selectMoe).
  std::vector<std::pair<uint32_t, MoeConfig>> steps{
      std::pair{1u, eight},  std::pair{2u, eight},       std::pair{3u, eight},
      std::pair{7u, eight},  std::pair{33u, thirtyTwo},  std::pair{64u, eight},
      std::pair{8u, eight},  std::pair{16u, eight},      std::pair{32u, eight},
      std::pair{40u, thirtyTwo}, std::pair{64u, thirtyTwo}};
  if (matrixTile(backend))
    for (const uint32_t rows : {1u, 3u, 7u, 8u, 17u, 33u, 64u, kRows})
      steps.emplace_back(rows, MoeConfig{.expertTile = MoeExpertTile::M32, .matrixTile = true});
  Buffers b;
  b.moe.output = zeros(backend, uint64_t{kRows} * H * 2, "moe-output");
  // The output of `plan`'s step, its chained passes' down threadgroups making `polls` loads.
  const auto run = [&](const Model &m, const MoePlan &plan, uint32_t polls, bool takeover = false) {
    allocate(backend, b, plan);
    // Stale intermediate reads must not pass merely because the previous
    // dispatch wrote the same rows. All-ones is a NaN in BF16.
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
    b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
    b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    bool same = true;
    for (const Model &m : models)
      for (const auto &[rows, config] : steps) {
        const std::vector<uint8_t> apart = run(m, MoE::plan(shape, rows, config), MOE_CHAINED_POLLS);
        const MoeScratch reference = b.moe.scratch;
        MoeConfig chain = config;
        chain.chainedPasses = true;
        // One chained run against the passes apart: its first expert row that differs, or else its output.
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
        // Once per format, cover column tiles and a partial 32-row tile outside the natural scheduling loop.
        if (iteration == 0 && (rows == 7 || rows == 33)) compare(0, true);
        for (const uint32_t polls : {MOE_CHAINED_POLLS, 0u}) compare(polls, false);
      }
    failed += !same;
  }
  printf("chained-stress: %d of %d iterations failed, %u of %u chained runs differed\n", failed, iterations, differed,
         runs);
  return failed;
}

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    const bool stress = argc == 4 && std::string(argv[2]) == "float-stress";
    const bool chained = argc == 4 && std::string(argv[2]) == "chained-stress";
    if (argc != 2 && !stress && !chained) {
      std::cerr << "usage: gguf-moe <production-and-test.metallib> [float-stress|chained-stress <iterations>]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      if (chained || argc == 2) partialExpertInput(backend);
      if (chained) return chainedStress(backend, std::atoi(argv[3])) ? 1 : 0;
      if (stress) {
        const int iterations = std::atoi(argv[3]);
        int failed = 0;
        for (int iteration = 0; iteration < iterations; ++iteration)
          failed += nativeRowWeights(backend, iteration) != 0;
        printf("float-stress: %d of %d iterations failed\n", failed, iterations);
        return failed ? 1 : 0;
      }
      bufferExtents(backend);
      sharedOutputScatter(backend);
      // The float projections and the router's formats are the same
      // whatever the routing: a biased routing's build runs its MoE alone.
      const bool floats = !kShape.selectionBias;
      const int failures = (floats ? floatProjection(backend) + bfloat16Weights(backend) +
                                         nativeRowWeights(backend, 0) + nativePairs(backend) + floatPairs(backend) +
                                         floatSegments(backend, 64) + floatSegments(backend, 96) +
                                         floatOnlyChain(backend)
                                   : 0) +
                           moe(backend) + routingLoads(backend) + (floats ? nativeRouter(backend) : 0) +
                           permutedSlots(backend) +
                           laneRowsRoute(backend, "lanes of 8/5/2/1/7/3/8/1 rows, 29 of no lane", 64,
                                         {{0, 8}, {8, 5}, {13, 2}, {15, 1}, {16, 7}, {23, 3}, {26, 8}, {34, 1}}) +
                           laneRowsRoute(backend, "lanes of 6/2/3 rows, 49 of no lane", 60, {{0, 6}, {6, 2}, {8, 3}}) +
                           laneRowsRoute(backend, "lanes of 8/5/2/1/7/3/8/1 rows, 61 of no lane", 96,
                                         {{0, 8}, {8, 5}, {13, 2}, {15, 1}, {16, 7}, {23, 3}, {26, 8}, {34, 1}},
                                         wideTilePasses(backend).back()) +
                           chunkedSlots(backend) + int8Experts(backend) + stagedTiles(backend, argv[1]) +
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
