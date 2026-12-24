// Gemma 4's FFN kernels on the GPU (kernels/shared/gemma4_ffn.metal through ops::Gemma4Ffn) against
// their CPU mirrors (Gemma4FfnReference.hpp), whose op plan gemma4-ffn checks against llama.cpp's op order:
// - gemma4_ffn_inputs (F32 and bf16 norm weights): h, the dense FFN's, the experts' and the router's inputs, at
//   Gemma's 2816 columns, the widest rows (4096), rows of 256 and a ragged 300, of 1, 7 and 64 rows;
// - gemma4_geglu of gate | up side by side and of two buffers, Gemma's 2112;
// - gemma4_ffn_output (F32 and bf16 weights) from a MoE step's scratch (MoE::plan of Gemma's shape at 2816 and 256
//   columns): grouped expert rows in a scrambled order, a route a verified grouping left out (~0u), its fp32
//   routing weights; and served with 4 and 12 experts a token under --expert-weight-scale mass
//   (MoeShape::massRanks 8), whose weights sum to 0.6 and 1.3 and scale the normed MoE output so;
// each value within one bf16 step of the mirror's (the GPU's rsqrt, tanh and fused multiply-adds round apart from
// the CPU's), the share bit for bit printed, and the row past the last untouched.
//   gemma4-ffn-metal <splash.metallib>
#include "Gemma4FfnReference.hpp"
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gemma4Ffn.h"
#include "model/Gemma4.hpp"
#include "ops/Gemma4Ffn.hpp"
#include "ops/MoE.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using splash::test::sharedBuffer;

namespace {

std::mt19937 rng(20261203);
constexpr uint16_t kSentinel = 0x7FC1; // a NaN no kernel writes

uint16_t toBf16(float value) { return roundBfloat16(value); }
float fromBf16(uint16_t bits) { return widenBfloat16(bits); }

// bf16 values of N(0, sigma), and their floats.
std::vector<float> bf16Values(size_t count, float sigma) {
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<float> values(count);
  for (float &v : values) v = gemma4_reference::bf16(normal(rng));
  return values;
}
std::vector<float> weights(size_t count, float scale = 1.0f) {
  std::uniform_real_distribution<float> around(0.5f, 1.5f);
  std::vector<float> values(count);
  for (float &v : values) v = gemma4_reference::bf16(scale * around(rng)); // bf16-exact: either storage holds them
  return values;
}

// A bf16 buffer of `values` and `extra` sentinel values past them.
MetalBuffer bf16Buffer(MetalBackend &backend, const std::vector<float> &values, size_t extra = 0) {
  MetalBuffer buffer = sharedBuffer(backend, (values.size() + extra) * 2);
  auto *bits = static_cast<uint16_t *>(buffer.contents());
  for (size_t i = 0; i < values.size(); ++i) bits[i] = toBf16(values[i]);
  for (size_t i = 0; i < extra; ++i) bits[values.size() + i] = kSentinel;
  return buffer;
}
MetalBuffer output(MetalBackend &backend, size_t count, size_t extra) {
  return bf16Buffer(backend, std::vector<float>(count, 0.0f), extra);
}
ops::NormWeights normWeights(MetalBackend &backend, const std::vector<float> &values, bool float32) {
  if (!float32) return {bf16Buffer(backend, values), false};
  MetalBuffer buffer = sharedBuffer(backend, values.size() * 4);
  std::memcpy(buffer.contents(), values.data(), values.size() * 4);
  return {buffer, true};
}
template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}

struct Comparison {
  size_t values = 0, exact = 0, far = 0;
  bool sentinel = true;
};
// GPU bf16 rows against the mirror's: one bf16 step of the mirror's magnitude at most; `extra` sentinels past them.
// With `terms` (gemma4_reference::outputRow's magnitudes), a value that adds two terms also takes 2^-16
// of their magnitude: where they cancel (h + the normed sum, ~N(0, 4) + ~N(0, 1)), the fp32 rounding apart of the
// terms (the GPU's strided reduction, rsqrt and FMAs against the mirror's column-order sums) is many bf16 steps of
// the small sum. On an M5 Max, 64 x 2816 F32 had 6 of 180,224 values past a bf16 step; a CPU emulation of the GPU's
// reduction order against the mirror gives 3.0 a run (20 seeds), 0.10 with this bound (50 seeds), and a 0.1% error
// in one norm weight ~3,400 a run with it. 2^-16 is 1/256 of a bf16 step of the terms.
// The inputs (h = normed attention + residual, and the three inputs h's rounding carries into) and the GEGLU
// (1 + tanh for a negative gate) cancel the same way. On an M5 Max: inputs_f32 7/64 x 2816 9/36, 7/64 x 4096
// 9/34, geglu 6/7 past a step; the CPU emulation gives 1.5/26/7.8/52 a run for the inputs and 21 for a tanh 2 ulps
// apart, none with the terms (10 seeds); a 0.1% error in one column's weight still fails 3-8 a run, a GELU constant
// 0.044 for 0.044715 ~900.
void compare(Comparison &c, const MetalBuffer &buffer, const std::vector<float> &expected, size_t extra,
             const std::vector<float> *terms = nullptr) {
  const auto *bits = static_cast<const uint16_t *>(buffer.contents());
  for (size_t i = 0; i < expected.size(); ++i) {
    const float got = fromBf16(bits[i]), want = expected[i];
    ++c.values;
    c.exact += bits[i] == toBf16(want);
    const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(double(want)), 1e-30)) - 7) +
                        (terms ? std::ldexp(double((*terms)[i]), -16) : 0.0);
    c.far += !(std::fabs(double(got) - want) <= step);
  }
  for (size_t i = 0; i < extra; ++i) c.sentinel &= bits[expected.size() + i] == kSentinel;
}
// GPU fp32 rows (the router's input) against the mirror's: 2^-16 of the value and of its terms, far
// inside a bf16 step (2^-8), so a row rounded to bf16 on the way fails; `extra` sentinels past them.
constexpr uint32_t kFloatSentinel = 0x7FC00001; // a NaN no kernel writes
void compareFloat(Comparison &c, const MetalBuffer &buffer, const std::vector<float> &expected, size_t extra,
                  const std::vector<float> &terms) {
  const auto *values = static_cast<const float *>(buffer.contents());
  for (size_t i = 0; i < expected.size(); ++i) {
    ++c.values;
    c.exact += values[i] == expected[i];
    c.far += !(std::fabs(double(values[i]) - expected[i]) <=
               std::ldexp(std::fabs(double(expected[i])) + double(terms[i]), -16));
  }
  const auto *bits = static_cast<const uint32_t *>(buffer.contents());
  for (size_t i = 0; i < extra; ++i) c.sentinel &= bits[expected.size() + i] == kFloatSentinel;
}
MetalBuffer floatOutput(MetalBackend &backend, size_t count, size_t extra) {
  MetalBuffer buffer = sharedBuffer(backend, (count + extra) * 4);
  auto *bits = static_cast<uint32_t *>(buffer.contents());
  std::fill_n(bits, count, 0u);
  std::fill_n(bits + count, extra, kFloatSentinel);
  return buffer;
}
int report(const std::string &what, const Comparison &c) {
  const bool ok = !c.far && c.sentinel;
  std::cout << what << ": " << c.exact << " of " << c.values << " values bit for bit, " << c.far
            << " past a bf16 step" << (c.sentinel ? "" : ", wrote past its rows") << (ok ? " ok" : " FAIL") << '\n';
  return ok ? 0 : 1;
}

void submit(MetalBackend &backend, const CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

int inputs(MetalBackend &backend, uint32_t width, uint32_t rows, bool float32) {
  const std::vector<float> attention = bf16Values(size_t{rows} * width, 0.7f);
  const std::vector<float> residual = bf16Values(size_t{rows} * width, 4.0f);
  const std::vector<float> attentionNorm = weights(width), denseNorm = weights(width), moeNorm = weights(width),
                           routerNorm = weights(width, 31.25f);
  const size_t values = size_t{rows} * width;
  ops::Gemma4FfnInputBuffers b{bf16Buffer(backend, attention), bf16Buffer(backend, residual),
                               output(backend, values, width), output(backend, values, width),
                               output(backend, values, width), floatOutput(backend, values, width)};
  const ops::Gemma4FfnInputWeights w{normWeights(backend, attentionNorm, float32),
                                     normWeights(backend, denseNorm, float32), normWeights(backend, moeNorm, float32),
                                     normWeights(backend, routerNorm, float32)};
  CommandGraph graph;
  ops::Gemma4Ffn::addInputs(graph, b, w, rows, width);
  submit(backend, graph);
  std::vector<float> h, dense, moe, router, hTerms, denseTerms, moeTerms, routerTerms;
  for (uint32_t r = 0; r < rows; ++r) {
    const gemma4_reference::InputsRow row = gemma4_reference::inputsRow(
        attention.data() + size_t{r} * width, residual.data() + size_t{r} * width, attentionNorm.data(),
        denseNorm.data(), moeNorm.data(), routerNorm.data(), ops::gemma4RouterScale(width), width);
    h.insert(h.end(), row.h.begin(), row.h.end());
    dense.insert(dense.end(), row.dense.begin(), row.dense.end());
    moe.insert(moe.end(), row.moe.begin(), row.moe.end());
    router.insert(router.end(), row.router.begin(), row.router.end());
    hTerms.insert(hTerms.end(), row.hTerms.begin(), row.hTerms.end());
    denseTerms.insert(denseTerms.end(), row.denseTerms.begin(), row.denseTerms.end());
    moeTerms.insert(moeTerms.end(), row.moeTerms.begin(), row.moeTerms.end());
    routerTerms.insert(routerTerms.end(), row.routerTerms.begin(), row.routerTerms.end());
  }
  Comparison c;
  compare(c, b.h, h, width, &hTerms);
  compare(c, b.denseInput, dense, width, &denseTerms);
  compare(c, b.moeInput, moe, width, &moeTerms);
  compareFloat(c, b.routerInput, router, width, routerTerms);
  return report("gemma4_ffn_inputs" + std::string(float32 ? "_f32 " : " ") + std::to_string(rows) + " x " +
                    std::to_string(width),
                c);
}

int geglu(MetalBackend &backend, bool sideBySide) {
  constexpr uint32_t rows = 5, width = 2112;
  const std::vector<float> gate = bf16Values(size_t{rows} * width, 1.5f), up = bf16Values(size_t{rows} * width, 1.0f);
  std::vector<float> expected(size_t{rows} * width), terms(expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = gemma4_reference::bf16(gemma4_reference::geluTanhGate(up[i], gate[i]));
    terms[i] = gemma4_reference::geluTanhGateTerms(up[i], gate[i]);
  }
  MetalBuffer gateBuffer, upBuffer;
  Gemma4GegluParams params;
  if (sideBySide) {
    std::vector<float> both;
    for (uint32_t r = 0; r < rows; ++r) {
      both.insert(both.end(), gate.begin() + size_t{r} * width, gate.begin() + size_t{r + 1} * width);
      both.insert(both.end(), up.begin() + size_t{r} * width, up.begin() + size_t{r + 1} * width);
    }
    gateBuffer = upBuffer = bf16Buffer(backend, both);
    params = ops::Gemma4Ffn::gegluParams(rows, width, 2 * width, 0, 2 * width, width);
  } else {
    gateBuffer = bf16Buffer(backend, gate);
    upBuffer = bf16Buffer(backend, up);
    params = ops::Gemma4Ffn::gegluParams(rows, width, width, 0, width, 0);
  }
  const MetalBuffer out = output(backend, expected.size(), width);
  CommandGraph graph;
  graph.add("gemma4_geglu", {gateBuffer, upBuffer, out}, params,
            {rows, (width + GEMMA4_FFN_THREADS - 1) / GEMMA4_FFN_THREADS, 1}, {GEMMA4_FFN_THREADS, 1, 1});
  submit(backend, graph);
  Comparison c;
  compare(c, out, expected, width, &terms);
  return report(std::string("gemma4_geglu ") + (sideBySide ? "gate | up" : "gate, up"), c);
}

// gemma4_embed_<format>: the gather with the embedding scale before its one rounding to bf16, against
// the reference decode times the scale, rounded once; a token past the table reads token 0's row.
int scaledEmbedding(MetalBackend &backend, gguf_reference::Fmt format, uint32_t halfAt) {
  constexpr uint32_t vocabulary = 64, width = 2816, rows = 9;
  constexpr float scale = 53.0659981F;
  const uint32_t rowBytes = gguf_reference::rowBytes(format, width), blockBytes = kQuantFormats[format].block_bytes;
  std::vector<uint8_t> table(size_t{vocabulary} * rowBytes);
  for (uint8_t &byte : table) byte = uint8_t(rng());
  // Each block's half scale a finite one of 2^-12 to 2^-4.
  std::uniform_int_distribution<uint16_t> half(0x0C00, 0x2BFF);
  for (size_t at = 0; at < table.size(); at += blockBytes) {
    const uint16_t d = half(rng);
    std::memcpy(table.data() + at + halfAt, &d, 2);
  }
  const std::vector<uint32_t> tokens{0, 63, 5, 5, 17, vocabulary + 3, 42, 1, 30};
  MetalBuffer tableBuffer = sharedBuffer(backend, table.size());
  std::memcpy(tableBuffer.contents(), table.data(), table.size());
  const ops::EmbeddingWeights weights(vocabulary, width, ops::StoredRows(tableBuffer, format));
  const MetalBuffer out = output(backend, size_t{rows} * width, width);
  CommandGraph graph;
  ops::Gemma4Ffn::addScaledEmbedding(graph, upload(backend, tokens), weights, out, rows, scale);
  submit(backend, graph);
  std::vector<float> expected, decoded(width);
  size_t twice = 0;
  for (const uint32_t token : tokens) {
    gguf_reference::rowValues(format, table.data() + size_t{token < vocabulary ? token : 0} * rowBytes, width,
                              decoded.data());
    for (const float value : decoded) {
      expected.push_back(gemma4_reference::bf16(value * scale));
      twice += gemma4_reference::bf16(gemma4_reference::bf16(value) * scale) != expected.back();
    }
  }
  Comparison c;
  compare(c, out, expected, width);
  std::cout << "  (" << twice << " of " << expected.size() << " values the old bf16 gather and scale rounded apart)\n";
  return report("gemma4_embed_" + std::string(kQuantFormats[format].name), c);
}

// The router's projection of fp32 input rows (gguf_float_f32_f32_xf32, Gemma 4's router), against the
// fp64 product: within 2^-20 of the sum of |x w| (fp32 accumulation), where bf16 input rows miss by far more.
int floatInputRouter(MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t k = 2816, n = 128;
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> w(size_t{n} * k), x(size_t{rows} * k);
  for (float &v : w) v = 0.02F * normal(rng);
  for (float &v : x) v = normal(rng);
  const ops::QuantizedSegment router = ops::QuantizedSegment::floats(n, k, upload(backend, w));
  const MetalBuffer scores = floatOutput(backend, size_t{rows} * n, n);
  CommandGraph graph;
  ops::addGgufFloat(graph, upload(backend, x), router, scores, rows, n, 0, ops::FloatOutput::Float32,
                    ops::FloatPlan{ops::FloatTile::Simdgroup}, ops::FloatInput::Float32);
  submit(backend, graph);
  const auto *got = static_cast<const float *>(scores.contents());
  Comparison c;
  size_t bf16Far = 0;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t j = 0; j < n; ++j) {
      double exact = 0, magnitude = 0, rounded = 0;
      for (uint32_t i = 0; i < k; ++i) {
        const double xi = x[size_t{r} * k + i], wi = w[size_t{j} * k + i];
        exact += xi * wi;
        magnitude += std::fabs(xi * wi);
        rounded += double(gemma4_reference::bf16(float(xi))) * wi;
      }
      const double bound = std::ldexp(magnitude, -20);
      ++c.values;
      c.exact += double(got[size_t{r} * n + j]) == double(float(exact));
      c.far += !(std::fabs(got[size_t{r} * n + j] - exact) <= bound);
      bf16Far += !(std::fabs(rounded - exact) <= bound);
    }
  const auto *bits = static_cast<const uint32_t *>(scores.contents());
  for (uint32_t i = 0; i < n; ++i) c.sentinel &= bits[size_t{rows} * n + i] == kFloatSentinel;
  std::cout << "  (bf16 input rows: " << bf16Far << " of " << c.values << " scores past the bound)\n";
  const bool ok = !c.far && c.sentinel && bf16Far > c.values / 2;
  std::cout << "gguf_float_f32_f32_xf32 " << rows << " x " << k << " -> " << n << ": " << c.far
            << " scores past 2^-20 of sum |x w|" << (c.sentinel ? "" : ", wrote past its rows")
            << (ok ? " ok" : " FAIL") << '\n';
  return ok ? 0 : 1;
}

// `experts` a token (0: Gemma's 8), their weights summing to `mass` under massRanks 8 (0: to 1, without).
int ffnOutput(MetalBackend &backend, uint32_t width, uint32_t rows, bool float32, uint32_t experts = 0,
              float mass = 0.0f) {
  ops::MoeShape shape = model::Gemma4Layout{}.moeBlockShape();
  shape.hiddenSize = width;
  if (experts) shape.expertsPerToken = experts;
  if (mass) shape.massRanks = 8;
  const ops::MoePlan plan = ops::MoE::plan(shape, rows, ops::MoeConfig{});
  const uint32_t routesPerRow = shape.routesPerToken(), routes = rows * routesPerRow;
  // Grouped rows in a scrambled order; row 0's last route left out.
  std::vector<uint32_t> grouped(routes);
  std::iota(grouped.begin(), grouped.end(), 0u);
  std::shuffle(grouped.begin(), grouped.end(), rng);
  grouped[routesPerRow - 1] = ~0u;
  std::vector<float> routing(routes);
  std::gamma_distribution<float> gamma(1.0f, 1.0f);
  for (uint32_t r = 0; r < rows; ++r) {
    float sum = 0;
    for (uint32_t k = 0; k < routesPerRow; ++k) sum += routing[r * routesPerRow + k] = gamma(rng);
    for (uint32_t k = 0; k < routesPerRow; ++k) routing[r * routesPerRow + k] *= (mass ? mass : 1.0f) / sum;
  }
  const std::vector<float> expertOutput = bf16Values(size_t{routes} * width, 0.3f);
  const std::vector<float> dense = bf16Values(size_t{rows} * width, 2.0f), h = bf16Values(size_t{rows} * width, 4.0f);
  const std::vector<float> w1 = weights(width), w2 = weights(width), wp = weights(width);
  const float layerScale = 0.523f;
  ops::MoeBuffers moe;
  moe.scratch.expertOutput = sharedBuffer(backend, plan.workspace().expertOutputBytes);
  {
    auto *bits = static_cast<uint16_t *>(moe.scratch.expertOutput.contents());
    for (size_t i = 0; i < expertOutput.size(); ++i) bits[i] = toBf16(expertOutput[i]);
  }
  moe.scratch.routeRows = upload(backend, grouped);
  moe.scratch.routingWeights = upload(backend, routing);
  const ops::Gemma4FfnOutputWeights w{normWeights(backend, w1, float32), normWeights(backend, w2, float32),
                                      normWeights(backend, wp, float32), upload(backend, std::vector<float>{layerScale})};
  const MetalBuffer denseBuffer = bf16Buffer(backend, dense), hBuffer = bf16Buffer(backend, h);
  const MetalBuffer out = output(backend, size_t{rows} * width, width);
  CommandGraph graph;
  ops::Gemma4Ffn::addOutput(graph, denseBuffer, moe, plan, hBuffer, w, out);
  submit(backend, graph);
  std::vector<float> expected, terms;
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<gemma4_reference::Route> rowRoutes;
    for (uint32_t k = 0; k < routesPerRow; ++k) {
      const uint32_t route = r * routesPerRow + k;
      rowRoutes.push_back({routing[route], grouped[route] == ~0u ? nullptr
                                                                 : expertOutput.data() + size_t{grouped[route]} * width});
    }
    const std::vector<float> row =
        gemma4_reference::outputRow(dense.data() + size_t{r} * width, rowRoutes, h.data() + size_t{r} * width,
                                    w1.data(), w2.data(), wp.data(), layerScale, width, &terms, mass != 0.0f);
    expected.insert(expected.end(), row.begin(), row.end());
  }
  Comparison c;
  compare(c, out, expected, width, &terms);
  return report("gemma4_ffn_output" + std::string(float32 ? "_f32 " : " ") + std::to_string(rows) + " x " +
                    std::to_string(width) +
                    (mass ? ", " + std::to_string(routesPerRow) + " experts, mass " + std::to_string(mass) : ""),
                c);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: gemma4-ffn-metal <splash.metallib>\n";
      return 2;
    }
    int failures = 0;
    try {
      MetalBackend backend(argv[1]);
      for (const uint32_t width : {2816u, 4096u, 256u, 300u})
        for (const uint32_t rows : {1u, 7u, 64u}) failures += inputs(backend, width, rows, true);
      failures += inputs(backend, 2816, 7, false);
      failures += geglu(backend, true);
      failures += geglu(backend, false);
      failures += scaledEmbedding(backend, gguf_reference::Q6K, 208); // Q6_K's d after ql, qh and scales
      failures += scaledEmbedding(backend, gguf_reference::Q80, 0);   // Q8_0's d first
      for (const uint32_t rows : {1u, 9u, 40u}) failures += floatInputRouter(backend, rows);
      for (const uint32_t width : {2816u, 256u})
        for (const uint32_t rows : {1u, 9u, 64u}) failures += ffnOutput(backend, width, rows, true);
      failures += ffnOutput(backend, 2816, 9, false);
      failures += ffnOutput(backend, 2816, 9, true, 4, 0.6f);
      failures += ffnOutput(backend, 2816, 9, true, 12, 1.3f);
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
    std::cout << (failures ? "gemma4-ffn-metal: FAIL\n" : "gemma4-ffn-metal: ok\n");
    return failures ? 1 : 0;
  }
}
