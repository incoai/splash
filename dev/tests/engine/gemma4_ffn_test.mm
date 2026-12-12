// Gemma 4's FFN block and sandwich norms on the CPU (no Metal device, no dispatch):
// - The MoE routing: Gemma4Layout's moeBlockShape() is valid and compiled (softmax, no shared expert, GELU-tanh
//   experts: ops::kCompiledMoeRoutings), takes no int8 expert passes, plans every tile; GELU with a shared expert
//   or softcaps is not compiled; every other family's shape is unchanged (SiLU, the routing it had).
// - The parameters of ops::Gemma4Ffn: the router scale is llama.cpp's 1.0f / sqrtf(2816), and the refusals.
// - The op plan's math against llama.cpp's op order (checked
//   against its per-layer dumps), on random small tensors:
//   a CPU mirror of the kernels (gemma4_ffn_inputs, the dense FFN through gemma4_geglu, moe_route_select_f32_s0's
//   softmax of the top k, the experts' GELU-tanh gate/up pass and down pass times ffn_down_exps.scale, and
//   gemma4_ffn_output), bf16 where they store, against a reference in llama.cpp's order and fp32/fp64: the same
//   experts on every row, their weights, and the layer's output. Wrong orders (layer_output_scale on the delta
//   alone, the router on the experts' input, no post_ffw_norm_1/2, SiLU for GELU) must miss it, so the comparison
//   tells them apart.
// - GELU-tanh's values (gelu_pytorch_tanh).
// - Given a metallib, every kernel the Gemma routing and ops::Gemma4Ffn name is in it (its NAME records), and so
//   is every other routing's.
//   gemma4-ffn [METALLIB]
#include "Gemma4FfnReference.hpp"
#include "metal/abi/Gemma4Ffn.h"
#include "metal/abi/MoE.h"
#include "model/Bfloat16.hpp"
#include "model/Gemma4.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTarget.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/Linear.hpp"
#include "ops/Gemma4Ffn.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using namespace splash;

namespace {

int failures = 0, checks = 0;

void check(bool condition, const std::string &what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

template <class F> bool throws(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

// ---- routing ----------------------------------------------------------------------------------------------------

void routingChecks() {
  const ops::MoeShape gemma = model::Gemma4Layout{}.moeBlockShape();
  check(gemma.valid(), "Gemma 4's MoE shape is valid");
  const ops::CompiledMoeRouting *routing = gemma.compiledRouting();
  check(routing != nullptr, "Gemma 4's MoE routing is compiled");
  if (routing) {
    check(routing->router == ops::MoeRouter::Softmax && routing->sharedSlices == 0 && !routing->sharedGate,
          "Gemma's routing: softmax, no shared expert");
    check(routing->activation == ops::MoeActivation::GeluTanh && routing->activationSuffix == "_gelu_tanh",
          "Gemma's routing: GELU-tanh experts (_gelu_tanh)");
    check(routing->selectSuffix == "_s0" && routing->slicesSuffix == "_s0", "Gemma's routing: _s0 kernels");
    check(routing->maximumExperts >= 128, "Gemma's routing takes 128 experts");
  }
  check(gemma.activation == ops::MoeActivation::GeluTanh && gemma.experts == 128 && gemma.expertsPerToken == 8 &&
            gemma.expertIntermediateSize == 704 && gemma.hiddenSize == 2816 && gemma.routesPerToken() == 8 &&
            gemma.routerWidth() == SPLASH_MOE_EXPERT_SLOTS,
        "Gemma's MoE shape values");
  check(!ops::moeInt8Experts(gemma, {}), "Gemma's GELU experts take no int8 passes (they compile SiLU alone)");

  // GELU is compiled without a shared expert or softcaps alone; SiLU of Gemma's otherwise shape is not compiled.
  ops::MoeShape other = gemma;
  other.sharedSlices = 1;
  other.sharedGate = true;
  check(!other.compiledRouting(), "GELU with a gated shared slice is not compiled");
  other = gemma;
  other.gateSoftcap = 4;
  other.upSoftcap = 25;
  check(!other.compiledRouting(), "a softcapped GELU is not compiled");
  other = gemma;
  other.activation = ops::MoeActivation::Silu;
  check(!other.compiledRouting(), "Gemma's shape with SiLU experts is not compiled");

  // Every other family: SiLU, and the routing its shape had (activation is the only field added). Gemma, in
  // kFamilies, is the GELU one, checked above.
  model::forEachFamily([&](const auto &family) {
    if constexpr (std::is_same_v<std::decay_t<decltype(family)>, model::Gemma4Layout>) {
      const ops::MoeShape shape = family.moeBlockShape();
      check(shape.activation == ops::MoeActivation::GeluTanh && shape.compiledRouting(),
            "Gemma-4-26B-A4B, a family now, has GELU experts and a compiled routing");
    } else if constexpr (requires { family.moeBlockShape(); }) {
      const ops::MoeShape shape = family.moeBlockShape();
      check(shape.activation == ops::MoeActivation::Silu, std::string(family.family) + " keeps SiLU experts");
      if (shape.experts && shape.compiledRouting())
        check(shape.compiledRouting()->activation == ops::MoeActivation::Silu,
              std::string(family.family) + " keeps a SiLU routing");
    }
  });

  // Every tile and the narrow decode plans: Gemma's plans and their workspace.
  for (const ops::MoeExpertTile tile :
       {ops::MoeExpertTile::M8, ops::MoeExpertTile::M16, ops::MoeExpertTile::M32, ops::MoeExpertTile::M64})
    for (const uint32_t rows : {1u, 2u, 8u, 16u, 17u, 64u, 512u}) {
      ops::MoeConfig config;
      config.expertTile = tile;
      bool planned = false;
      try {
        const ops::MoePlan plan = ops::MoE::plan(gemma, rows, config);
        planned = plan.workspace().routingWeightsBytes == uint64_t{rows} * 8 * sizeof(float) &&
                  plan.workspace().expertOutputBytes == uint64_t{rows} * 8 * 2816 * 2;
      } catch (const std::exception &) {
      }
      check(planned, "Gemma's MoE plan of " + std::to_string(rows) + " rows on M" +
                         std::to_string(static_cast<int>(tile)) + " tiles");
    }
  {
    ops::MoeConfig k2;
    k2.gateUpPartitions = k2.downPartitions = 2;
    check(!throws([&] { (void)ops::MoE::plan(gemma, 4, k2); }), "Gemma's 8-row plan of two K partitions");
  }
}

// ---- parameters -------------------------------------------------------------------------------------------------

void parameterChecks() {
  const float scale = ops::gemma4RouterScale(2816);
  check(scale == 1.0f / sqrtf(2816.0f), "router scale = llama.cpp's 1.0f / sqrtf(2816)");
  check(std::fabs(double(scale) - 0.018844459036110227) < 1e-9, "router scale = 2816^-1/2");
  const Gemma4FfnInputParams in = ops::Gemma4Ffn::inputParams(7, 2816);
  check(in.rows == 7 && in.width == 2816 && in.router_scale == scale, "input parameters");
  check(throws([] { (void)ops::Gemma4Ffn::inputParams(0, 2816); }), "input parameters refuse 0 rows");
  check(throws([] { (void)ops::Gemma4Ffn::inputParams(SPLASH_PREFILL_TOKEN_BUDGET + 1, 2816); }),
        "input parameters refuse rows past a prefill chunk");
  check(throws([] { (void)ops::Gemma4Ffn::inputParams(1, GEMMA4_FFN_MAXIMUM_WIDTH + 1); }),
        "input parameters refuse rows past the registers");
  check(!throws([] { (void)ops::Gemma4Ffn::inputParams(SPLASH_PREFILL_TOKEN_BUDGET, GEMMA4_FFN_MAXIMUM_WIDTH); }),
        "input parameters take the widest rows of a whole chunk");
  const Gemma4FfnOutputParams out = ops::Gemma4Ffn::outputParams(3, 2816, 8);
  check(out.rows == 3 && out.width == 2816 && out.routes_per_row == 8, "output parameters");
  check(throws([] { (void)ops::Gemma4Ffn::outputParams(3, 2816, 0); }), "output parameters refuse no routes");
  const Gemma4GegluParams side = ops::Gemma4Ffn::gegluParams(5, 2112, 4224, 0, 4224, 2112);
  check(side.gate_stride == 4224 && side.up_stride == 4224 && side.gate_offset == 0 && side.up_offset == 2112,
        "GEGLU of gate | up side by side");
  check(throws([] { (void)ops::Gemma4Ffn::gegluParams(5, 2112, 4224, 0, 4224, 2113); }),
        "GEGLU refuses up past its row");
  ops::NormWeights f32{{}, true}, bf16{{}, false};
  check(throws([&] { (void)ops::Gemma4Ffn::kernel("gemma4_ffn_output", {&f32, &bf16}, 2816); }),
        "a kernel of F32 and bf16 weights is refused");
  check(throws([&] { (void)ops::Gemma4Ffn::kernel("gemma4_ffn_output", {&f32, &f32}, 2816); }),
        "a kernel of weights short of the row is refused");
}

// ---- math -------------------------------------------------------------------------------------------------------

using gemma4_reference::bf16;
using gemma4_reference::kEpsilon;

double geluTanh(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }

using Vector = std::vector<float>;
using Matrix = std::vector<Vector>; // [output][input]

// ggml_rms_norm: x * 1 / sqrtf(mean(x^2) + eps), the sum in fp64 here.
Vector rmsNorm(const Vector &x) {
  double sum = 0;
  for (const float v : x) sum += double(v) * v;
  const float inverse = 1.0f / std::sqrt(float(sum / x.size()) + kEpsilon);
  Vector y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inverse;
  return y;
}
Vector mul(const Vector &a, const Vector &b) {
  Vector y(a.size());
  for (size_t i = 0; i < a.size(); ++i) y[i] = a[i] * b[i];
  return y;
}
Vector add(const Vector &a, const Vector &b) {
  Vector y(a.size());
  for (size_t i = 0; i < a.size(); ++i) y[i] = a[i] + b[i];
  return y;
}
Vector scaled(const Vector &a, float s) {
  Vector y(a.size());
  for (size_t i = 0; i < a.size(); ++i) y[i] = a[i] * s;
  return y;
}
Vector matvec(const Matrix &w, const Vector &x) {
  Vector y(w.size());
  for (size_t o = 0; o < w.size(); ++o) {
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i) sum += double(w[o][i]) * x[i];
    y[o] = float(sum);
  }
  return y;
}

struct Layer {
  uint32_t hidden, experts, topK, expertWidth, denseWidth;
  Vector attentionOutputNorm, denseNorm, moeNorm, routerInputScale, denseOutputNorm, moeOutputNorm, ffnOutputNorm;
  float layerOutputScale;
  Matrix router;                                  // [experts][hidden], F32
  std::vector<Matrix> expertGate, expertUp, expertDown; // [e][704][hidden], [e][hidden][704]
  Vector expertDownScale;                         // ffn_down_exps.scale
  Matrix denseGate, denseUp, denseDown;
};

Layer randomLayer(std::mt19937 &rng) {
  Layer l{256, 16, 4, 64, 128, {}, {}, {}, {}, {}, {}, {}, 0.523f, {}, {}, {}, {}, {}, {}, {}, {}};
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> around(0.5f, 1.5f);
  const auto vector = [&](uint32_t n, auto &&value) {
    Vector v(n);
    for (float &x : v) x = value();
    return v;
  };
  const auto matrix = [&](uint32_t out, uint32_t in) {
    Matrix m(out, Vector(in));
    const float s = 1.0f / std::sqrt(float(in));
    for (Vector &row : m)
      for (float &x : row) x = normal(rng) * s;
    return m;
  };
  const auto weight = [&] { return around(rng); };
  l.attentionOutputNorm = vector(l.hidden, weight);
  l.denseNorm = vector(l.hidden, weight);
  l.moeNorm = vector(l.hidden, weight);
  // One constant a layer in the GGUF (31.25, ...); here it varies per element too.
  l.routerInputScale = vector(l.hidden, [&] { return 31.25f * around(rng); });
  l.denseOutputNorm = vector(l.hidden, weight);
  l.moeOutputNorm = vector(l.hidden, weight);
  l.ffnOutputNorm = vector(l.hidden, weight);
  l.router = matrix(l.experts, l.hidden);
  for (uint32_t e = 0; e < l.experts; ++e) {
    l.expertGate.push_back(matrix(l.expertWidth, l.hidden));
    l.expertUp.push_back(matrix(l.expertWidth, l.hidden));
    l.expertDown.push_back(matrix(l.hidden, l.expertWidth));
  }
  l.expertDownScale = vector(l.experts, [&] { return 0.25f + around(rng); });
  l.denseGate = matrix(l.denseWidth, l.hidden);
  l.denseUp = matrix(l.denseWidth, l.hidden);
  l.denseDown = matrix(l.hidden, l.denseWidth);
  return l;
}

struct Routes {
  std::vector<uint32_t> experts;
  std::vector<double> weights;
};

// How the reference may go wrong, to show the comparison tells each apart.
enum class Variant { Llama, ScaleDeltaOnly, RouterOnExpertInput, NoPostNorms12, SiluGate };

// llama.cpp's order, fp32 values, fp64 dot products. `routes` receives each row's experts and weights.
Vector llamaLayer(const Layer &l, const Vector &attention, const Vector &residual, Variant variant, Routes *routes) {
  const Vector attnOut = add(mul(rmsNorm(attention), l.attentionOutputNorm), residual);
  const auto act = [&](float g) { return float(variant == Variant::SiluGate ? silu(g) : geluTanh(g)); };
  // Dense FFN (ffn_norm_1, build_ffn LLM_FFN_GELU LLM_FFN_PAR, ffn_post_norm_1).
  const Vector m = mul(rmsNorm(attnOut), l.denseNorm);
  const Vector g = matvec(l.denseGate, m), u = matvec(l.denseUp, m);
  Vector a(g.size());
  for (size_t i = 0; i < a.size(); ++i) a[i] = act(g[i]) * u[i];
  Vector dense = matvec(l.denseDown, a);
  if (variant != Variant::NoPostNorms12) dense = mul(rmsNorm(dense), l.denseOutputNorm);
  // Router: rms_norm(attn_out) * 1/sqrtf(n_embd) * ffn_gate_inp.scale, F32 logits, softmax over all, top k by
  // probability, the selected probabilities over max(their sum, 6.1035e-5).
  const Vector expertInput = mul(rmsNorm(attnOut), l.moeNorm);
  const Vector routerInput = variant == Variant::RouterOnExpertInput
                                 ? expertInput
                                 : mul(scaled(rmsNorm(attnOut), 1.0f / sqrtf(float(l.hidden))), l.routerInputScale);
  const Vector logits = matvec(l.router, routerInput);
  const double top = *std::max_element(logits.begin(), logits.end());
  std::vector<double> probabilities(l.experts);
  double total = 0;
  for (uint32_t e = 0; e < l.experts; ++e) total += probabilities[e] = std::exp(logits[e] - top);
  for (double &p : probabilities) p /= total;
  std::vector<uint32_t> order(l.experts);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return probabilities[a] > probabilities[b]; });
  order.resize(l.topK);
  double selected = 0;
  for (const uint32_t e : order) selected += probabilities[e];
  selected = std::max(selected, 6.103515625e-5);
  Vector sum(l.hidden, 0.0f);
  Routes r;
  for (const uint32_t e : order) {
    const double weight = probabilities[e] / selected;
    r.experts.push_back(e);
    r.weights.push_back(weight);
    const Vector eg = matvec(l.expertGate[e], expertInput), eu = matvec(l.expertUp[e], expertInput);
    Vector ea(eg.size());
    for (size_t i = 0; i < ea.size(); ++i) ea[i] = act(eg[i]) * eu[i];
    // build_lora_mm_id's per-expert scale on the down product, then the routing weight.
    const Vector out = scaled(matvec(l.expertDown[e], ea), l.expertDownScale[e]);
    for (uint32_t i = 0; i < l.hidden; ++i) sum[i] += float(out[i] * weight);
  }
  if (routes) *routes = r;
  const Vector moe = variant == Variant::NoPostNorms12 ? sum : mul(rmsNorm(sum), l.moeOutputNorm);
  const Vector ffn = mul(rmsNorm(add(dense, moe)), l.ffnOutputNorm);
  if (variant == Variant::ScaleDeltaOnly) return add(attnOut, scaled(ffn, l.layerOutputScale));
  return scaled(add(ffn, attnOut), l.layerOutputScale);
}

// A projection's bf16 output of bf16 inputs: its fp32 sum times `scale`, rounded once (the GGUF tiles, and the
// expert passes' moe_expert_scale).
Vector projection(const Matrix &w, const Vector &x, float scale = 1.0f) {
  Vector y = matvec(w, x);
  for (float &v : y) v = bf16(v * scale);
  return y;
}

// The op plan: gemma4_ffn_inputs, the dense FFN (gate, up, gemma4_geglu, down), the MoE block (router of fp32
// scores from the fp32 router input, moe_route_select_f32_s0, the experts' gate/up pass with GeluTanhGate and
// down pass times ffn_down_exps.scale), gemma4_ffn_output, each storing bf16 where the kernels store. With
// bf16RouterInput the router reads its input rounded to bf16, as the kernel did before .
Vector splashLayer(const Layer &l, const Vector &attention, const Vector &residual, Routes *routes,
                   bool bf16RouterInput = false) {
  const uint32_t n = l.hidden;
  const float routerScale = ops::gemma4RouterScale(n);
  // gemma4_ffn_inputs.
  const gemma4_reference::InputsRow inputs =
      gemma4_reference::inputsRow(attention.data(), residual.data(), l.attentionOutputNorm.data(),
                                  l.denseNorm.data(), l.moeNorm.data(), l.routerInputScale.data(), routerScale, n);
  const Vector &h = inputs.h, &denseInput = inputs.dense, &moeInput = inputs.moe;
  Vector routerInput = inputs.router;
  if (bf16RouterInput)
    for (float &value : routerInput) value = bf16(value);
  // Dense FFN.
  const Vector gate = projection(l.denseGate, denseInput), up = projection(l.denseUp, denseInput);
  Vector intermediate(gate.size());
  for (size_t i = 0; i < gate.size(); ++i) intermediate[i] = bf16(gemma4_reference::geluTanhGate(up[i], gate[i]));
  const Vector dense = projection(l.denseDown, intermediate);
  // Router: fp32 scores, the top k by score (lower id among equals), weights the softmax of theirs.
  const Vector scores = matvec(l.router, routerInput);
  std::vector<uint32_t> order(l.experts);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
  order.resize(l.topK);
  float denominator = 0;
  for (const uint32_t e : order) denominator += std::exp2((scores[e] - scores[order[0]]) * 1.44269504089f);
  Routes r;
  std::vector<Vector> expertOutputs;
  expertOutputs.reserve(order.size());
  std::vector<gemma4_reference::Route> routeRows;
  for (const uint32_t e : order) {
    const float weight = std::exp2((scores[e] - scores[order[0]]) * 1.44269504089f) / denominator;
    r.experts.push_back(e);
    r.weights.push_back(weight);
    const Vector eg = projection(l.expertGate[e], moeInput), eu = projection(l.expertUp[e], moeInput);
    Vector ea(eg.size());
    for (size_t i = 0; i < ea.size(); ++i) ea[i] = bf16(gemma4_reference::geluTanhGate(eu[i], eg[i]));
    expertOutputs.push_back(projection(l.expertDown[e], ea, l.expertDownScale[e]));
    routeRows.push_back({weight, expertOutputs.back().data()});
  }
  if (routes) *routes = r;
  // gemma4_ffn_output.
  return gemma4_reference::outputRow(dense.data(), routeRows, h.data(), l.denseOutputNorm.data(),
                                     l.moeOutputNorm.data(), l.ffnOutputNorm.data(), l.layerOutputScale, n);
}

// ||a - b|| / ||b|| over all rows.
double relativeError(const std::vector<Vector> &a, const std::vector<Vector> &b) {
  double difference = 0, norm = 0;
  for (size_t r = 0; r < a.size(); ++r)
    for (size_t i = 0; i < a[r].size(); ++i) {
      difference += double(a[r][i] - b[r][i]) * (a[r][i] - b[r][i]);
      norm += double(b[r][i]) * b[r][i];
    }
  return std::sqrt(difference / norm);
}
double minimumCosine(const std::vector<Vector> &a, const std::vector<Vector> &b) {
  double worst = 1;
  for (size_t r = 0; r < a.size(); ++r) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a[r].size(); ++i) {
      ab += double(a[r][i]) * b[r][i];
      aa += double(a[r][i]) * a[r][i];
      bb += double(b[r][i]) * b[r][i];
    }
    worst = std::min(worst, ab / std::sqrt(aa * bb));
  }
  return worst;
}

void mathChecks() {
  // GELU-tanh at source values (gelu_pytorch_tanh, fp64).
  const std::pair<double, double> values[] = {{-3, -0.0036373920817729943}, {-1, -0.1588080093917233},
                                              {-0.5, -0.15428599017485606}, {0, 0.0},
                                              {0.5, 0.34571400982514394},  {1, 0.8411919906082768},
                                              {3, 2.996362607918227}};
  for (const auto &[x, y] : values) {
    check(std::fabs(geluTanh(x) - y) < 1e-15, "gelu_tanh(" + std::to_string(x) + ") reference");
    check(std::fabs(double(gemma4_reference::geluTanh(float(x))) - y) < 2e-7 * std::max(1.0, std::fabs(y)),
          "splash_gelu_tanh(" + std::to_string(x) + ") in fp32");
  }

  // Router order: softmax over every expert, top k, renormalized = softmax over the top k's scores.
  {
    std::mt19937 rng(7);
    std::normal_distribution<double> normal(0.0, 3.0);
    double worst = 0;
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<double> s(128);
      for (double &x : s) x = normal(rng);
      std::vector<uint32_t> order(128);
      std::iota(order.begin(), order.end(), 0u);
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return s[a] > s[b]; });
      double all = 0, top = 0, kept = 0;
      for (const double x : s) all += std::exp(x - s[order[0]]);
      for (int k = 0; k < 8; ++k) top += std::exp(s[order[k]] - s[order[0]]);
      for (int k = 0; k < 8; ++k) kept += std::exp(s[order[k]] - s[order[0]]) / all;
      check(kept >= 8.0 / 128, "the top 8 of 128 probabilities sum past llama.cpp's clamp (6.1e-5)");
      for (int k = 0; k < 8; ++k)
        worst = std::max(worst, std::fabs(std::exp(s[order[k]] - s[order[0]]) / all / kept -
                                          std::exp(s[order[k]] - s[order[0]]) / top));
    }
    check(worst < 1e-14, "softmax, top 8, renormalize = softmax of the top 8 (worst " + std::to_string(worst) + ")");
  }

  // One layer, 32 rows, against llama.cpp's order.
  std::mt19937 rng(20261203);
  const Layer layer = randomLayer(rng);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const uint32_t rows = 32;
  std::vector<Vector> attention(rows, Vector(layer.hidden)), residual(rows, Vector(layer.hidden));
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < layer.hidden; ++i) {
      attention[r][i] = bf16(normal(rng) * 0.7f);
      residual[r][i] = bf16(normal(rng) * 4.0f);
    }
  std::vector<Vector> reference(rows), splash(rows);
  uint32_t sameExperts = 0;
  double worstWeight = 0, weightSum = 0, worstBf16Weight = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    Routes llamaRoutes, splashRoutes, bf16Routes;
    reference[r] = llamaLayer(layer, attention[r], residual[r], Variant::Llama, &llamaRoutes);
    splash[r] = splashLayer(layer, attention[r], residual[r], &splashRoutes);
    (void)splashLayer(layer, attention[r], residual[r], &bf16Routes, true);
    sameExperts += llamaRoutes.experts == splashRoutes.experts;
    for (size_t k = 0; k < bf16Routes.weights.size() && llamaRoutes.experts == bf16Routes.experts; ++k)
      worstBf16Weight = std::max(worstBf16Weight, std::fabs(bf16Routes.weights[k] - llamaRoutes.weights[k]));
    double sum = 0;
    for (size_t k = 0; k < splashRoutes.weights.size() && llamaRoutes.experts == splashRoutes.experts; ++k) {
      worstWeight = std::max(worstWeight, std::fabs(splashRoutes.weights[k] - llamaRoutes.weights[k]));
      sum += splashRoutes.weights[k];
    }
    weightSum = std::max(weightSum, std::fabs(sum - 1.0));
  }
  check(sameExperts == rows, "the plan routes every row to llama.cpp's experts, in its order (" +
                                 std::to_string(sameExperts) + " of " + std::to_string(rows) + ")");
  // The router reads fp32 rows, as llama.cpp's (addGgufFloat's _xf32 kernels): its weights are
  // llama.cpp's to fp32 rounding. The bf16 rows it read before moved them by up to the bf16 figure printed.
  check(worstWeight < 1e-5, "routing weights within 1e-5 of llama.cpp's (worst " + std::to_string(worstWeight) + ")");
  check(worstBf16Weight > 10 * worstWeight, "a bf16 router input moves them by far more (worst " +
                                                std::to_string(worstBf16Weight) + ")");
  check(weightSum < 1e-5, "routing weights sum to 1");
  const double error = relativeError(splash, reference), cosine = minimumCosine(splash, reference);
  std::printf("op plan vs llama.cpp order: relative error %.6f, worst row cosine %.7f, worst weight %.2e (bf16 "
              "router input %.2e), %u of %u rows the same experts\n",
              error, cosine, worstWeight, worstBf16Weight, sameExperts, rows);
  check(cosine >= 0.9999, "the op plan's layer output: cosine >= 0.9999 on every row");
  check(error < 0.01, "the op plan's layer output: relative error < 1%");

  // Each wrong order misses llama.cpp's by far more than the plan's bf16 storage does.
  for (const auto &[variant, name] :
       {std::pair{Variant::ScaleDeltaOnly, "layer_output_scale on the FFN delta alone"},
        std::pair{Variant::RouterOnExpertInput, "the router reading the experts' input"},
        std::pair{Variant::NoPostNorms12, "no post_ffw_norm_1 / post_ffw_norm_2"},
        std::pair{Variant::SiluGate, "SiLU in place of GELU-tanh"}}) {
    std::vector<Vector> wrong(rows);
    for (uint32_t r = 0; r < rows; ++r) wrong[r] = llamaLayer(layer, attention[r], residual[r], variant, nullptr);
    const double off = relativeError(wrong, reference);
    std::printf("  wrong order (%s): relative error %.4f\n", name, off);
    check(off > 5 * error && off > 0.01, std::string("the comparison tells ") + name + " apart");
  }
}

// ---- metallib ---------------------------------------------------------------------------------------------------

void metallibChecks(const char *path) {
  std::ifstream file(path, std::ios::binary);
  const std::string library((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  check(!library.empty(), std::string("read ") + path);
  // A function's NAME record: "NAME", its length with the NUL (uint16, little-endian), the name, NUL.
  const auto has = [&](const std::string &name) {
    std::string record = "NAME";
    const uint16_t length = static_cast<uint16_t>(name.size() + 1);
    record += char(length & 0xFF);
    record += char(length >> 8);
    record += name;
    record += '\0';
    return library.find(record) != std::string::npos;
  };
  check(has("moe_combine") && !has("moe_combine_no_such_kernel"), "the metallib's NAME records read");
  uint32_t found = 0, named = 0;
  const auto require = [&](const std::string &name) {
    ++named;
    if (has(name)) ++found;
    else check(false, "the metallib has " + name);
  };
  // Every compiled routing's kernels, the names ops/MoE.cpp composes (routingKernel, addExperts).
  for (const ops::CompiledMoeRouting &routing : ops::kCompiledMoeRoutings) {
    const std::string slices(routing.slicesSuffix), activation(routing.activationSuffix);
    // The selection and grouping of SPLASH_MOE_EXPERT_SLOTS slots, and of the wide ones where the routing takes
    // more experts (MoeShape::routerWidth).
    std::vector<std::string> widths{""};
    if (routing.maximumExperts > SPLASH_MOE_EXPERT_SLOTS) widths.push_back("_e512");
    for (const std::string &wide : widths) {
      require("moe_route_select_f32" + wide + std::string(routing.selectSuffix));
      require("moe_group_routes" + wide + slices);
      require("moe_group_routes_verified" + wide + slices);
    }
    std::vector<std::string> tiles{"m8", "m16", "m32", "m8k2"};
    if (routing.sharedSlices != 2) tiles.push_back("m64");
    for (const std::string &tile : tiles) {
      require("moe_expert_gguf_" + tile + "_gate_up" + slices + activation);
      require("moe_expert_gguf_" + tile + "_gate_up_mixed" + slices + activation);
      require("moe_expert_gguf_" + tile + "_down" + slices);
    }
  }
  for (const char *name : {"gemma4_ffn_inputs", "gemma4_ffn_inputs_f32", "gemma4_ffn_output",
                           "gemma4_ffn_output_f32", "gemma4_geglu", "gemma4_embed_q6k", "gemma4_embed_q80",
                           "gemma4_embed_bf16", "gguf_float_f32_f32_xf32", "gguf_float_bf16_f32_xf32",
                           "gguf_float_q80_f32_xf32"})
    require(name);
  std::printf("metallib: %u of %u kernels the MoE routings and Gemma4Ffn name\n", found, named);
}

// ---- dense FFN storage rows ---------------------------------------------------------------------------
// The dense FFN's plans read and write their storage rows (LinearPlan::storageRows), which pad a step's rows to a
// tile's: a GPU smoke without them refused 33 rows ("projection input buffer holds 185856 bytes, needs 270336") and
// 1363 ("holds 7676416, needs 7929856"), Gemma4Target's views of exactly `rows` rows of 2816. Host code alone (no
// device): the plans of the QAT GGUF's Q4_0 dense FFN on simulated Apple9/Apple10 devices, the bytes the failing
// views held against the plans' needs, and the step tensors Gemma4Target binds whole now (the prefill arena's, a
// prefill group chunk's and the decode arena's, targetTensorBytes) against every plan of every row count they serve.
void denseStorageChecks() {
  const model::Gemma4Layout layout;
  const std::array<uint32_t, 8> captures{0, 1, 5, 6, 11, 17, 23, 29};
  const model::QwenTargetGeometry geometry(layout, captures);
  const uint32_t hidden = layout.hiddenSize, intermediate = layout.intermediateSize;
  const auto q40 = [](uint32_t n, uint32_t k) {
    return ops::Projection(n, k, ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_Q40, n, k, {}, {}, {})}});
  };
  const ops::Projection gate = q40(intermediate, hidden), up = q40(intermediate, hidden),
                        down = q40(hidden, intermediate);
  const std::array<const ops::Projection *, 2> pair{&gate, &up};
  const std::optional<ops::Projection> gateUp = ops::Projection::sideBySide(pair);
  check(gateUp.has_value(), "the Q4_0 dense gate and up run side by side");
  const auto tensor = [&](const model::TargetRows &shape, model::TargetTensor t) {
    return model::targetTensorBytes(geometry, shape)[static_cast<uint32_t>(t)];
  };
  const auto bf16Bytes = [](uint64_t rows, uint64_t width) { return rows * width * 2; };
  uint32_t reproduced = 0, served = 0, padded = 0;
  for (const uint32_t family : {9u, 10u})
    for (const uint32_t cores : {10u, 20u, 40u}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = uint64_t{13'500'000'000} * device.plannedGpuCores();
      const std::string where = "family " + std::to_string(family) + ", " + std::to_string(cores) + " cores";
      const ops::Linear prefill(device, ops::Int8Activations::On, ops::StepKind::Prefill);
      const ops::Linear decode(device, ops::Int8Activations::On, ops::StepKind::Decode);
      // The failing views: `rows` rows of 2816 against the gate | up plan's input.
      if (gateUp)
        for (const auto &[rows, held, needed] : {std::tuple{33u, uint64_t{185856}, uint64_t{270336}},
                                                 std::tuple{1363u, uint64_t{7676416}, uint64_t{7929856}}}) {
          const uint32_t storage = prefill.plan(*gateUp, rows, ops::LinearEpilogue::None, nullptr, rows).storageRows();
          if (bf16Bytes(rows, hidden) == held && bf16Bytes(storage, hidden) == needed) ++reproduced;
        }
      for (const bool fused : {true, false}) {
        const ops::Gemma4DenseProjections p{&gate, &up, &down, fused && gateUp ? &*gateUp : nullptr};
        // Every row count a step serves, on the Linear its step takes (QwenTarget::linear).
        const auto serves = [&](const ops::Linear &linear, uint32_t rows, const model::TargetRows &arena,
                                const model::TargetRows &group, const char *what) {
          const uint32_t storage = ops::Gemma4Ffn::denseStorageRows(linear, p, rows, rows);
          ++served;
          padded += storage > rows;
          const bool holds =
              storage >= rows && tensor(arena, model::TargetTensor::AttentionHidden) >= bf16Bytes(storage, hidden) &&
              tensor(arena, model::TargetTensor::FullPacked) >=
                  (bf16Bytes(storage, intermediate) + 255) / 256 * 256 + bf16Bytes(storage, intermediate) &&
              std::min(tensor(arena, model::TargetTensor::FullQueries),
                       tensor(group, model::TargetTensor::FullQueries)) >= uint64_t{rows} * hidden * 4 &&
              tensor(arena, model::TargetTensor::Intermediate) >= bf16Bytes(storage, intermediate) &&
              tensor(group, model::TargetTensor::AttentionOutput) >= bf16Bytes(storage, hidden);
          if (!holds)
            check(false, std::string(what) + " " + std::to_string(rows) + " rows (" + std::to_string(storage) +
                             " stored), " + where + (fused ? ", gate | up" : ", gate and up apart") +
                             ": a step tensor Gemma4Target binds holds fewer than the storage rows");
        };
        const model::TargetRows whole{.rows = model::kPrefillRows, .chunks = 1, .chunkRows = model::kPrefillRows};
        const model::TargetRows half{.rows = model::kPrefillRows / 2, .chunks = 1,
                                     .chunkRows = model::kPrefillRows / 2};
        for (uint32_t rows = 1; rows <= model::kPrefillRows; ++rows) serves(prefill, rows, whole, whole, "prefill");
        for (uint32_t rows = 1; rows <= model::kPrefillRows / 2; ++rows)
          serves(prefill, rows, whole, half, "prefill group chunk");
        const uint32_t decodeRows = model::decodeStorageRows(SPLASH_MAXIMUM_BATCH_WIDTH);
        const model::TargetRows step{.rows = decodeRows, .chunks = 1, .chunkRows = decodeRows,
                                     .lanes = SPLASH_MAXIMUM_BATCH_WIDTH};
        for (uint32_t rows = 1; rows <= model::ExecutionLimits::stepRows(SPLASH_MAXIMUM_BATCH_WIDTH); ++rows)
          serves(decode, rows, step, step, "decode");
      }
    }
  check(served > 0, "dense storage rows: plans checked");
  // Both refused GPU-smoke checks are 2816-wide views of `rows` rows read by plans of padded rows.
  check(reproduced >= 2, "views of exactly `rows` rows reproduce 185856 < 270336 (33 rows) and 7676416 < 7929856 "
                         "(1363 rows) on some simulated device: " + std::to_string(reproduced) + " matches");
  std::printf("dense storage rows: %u plans of 1-%u prefill and 1-%u decode rows fit the step tensors (%u padded); "
              "%u device matches of the GPU smoke's refused bytes\n",
              served, model::kPrefillRows, model::ExecutionLimits::stepRows(SPLASH_MAXIMUM_BATCH_WIDTH), padded,
              reproduced);
}

} // namespace

int main(int argc, char **argv) {
  routingChecks();
  parameterChecks();
  mathChecks();
  denseStorageChecks();
  if (argc > 1) metallibChecks(argv[1]);
  std::printf("gemma4-ffn: %d checks, %d failures%s\n", checks, failures, argc > 1 ? "" : " (no metallib given)");
  return failures ? 1 : 0;
}
