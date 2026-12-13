#pragma once

// CPU mirrors of kernels/shared/gemma4_ffn.metal's rows, in fp32 in the kernels' order, rounding to
// bf16 where they store: gemma4-ffn checks the op plan they make against llama.cpp's op order, and
// gemma4-ffn-metal checks the kernels against them. The GPU's rsqrt and tanh, and its fused multiply-adds, may
// round apart from these, so the kernels compare within a bf16 step, not bit for bit.

#include "model/Bfloat16.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace gemma4_reference {

inline float bf16(float value) { return splash::model::widenBfloat16(splash::model::roundBfloat16(value)); }
inline constexpr float kEpsilon = 1e-6f; // SPLASH_RMS_EPSILON, Gemma's rms_norm_eps

// kernels/common/activation.h splash_gelu_tanh and GeluTanhGate, in fp32.
inline float geluTanh(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float geluTanhGate(float up, float gate) { return up * geluTanh(gate); }
// The magnitude of geluTanhGate's two terms, |0.5 g u| (1 + |tanh|): for a negative gate 1 + tanh cancels,
// and a tanh a few ulps of 1 apart (the GPU's precise::tanh against std::tanh) is many bf16 steps of the small value
// (gemma4-ffn-metal's tolerance).
inline float geluTanhGateTerms(float up, float gate) {
  return std::fabs(0.5f * gate * up) *
         (1.0f + std::fabs(std::tanh(0.7978845608028654f * (gate + 0.044715f * gate * gate * gate))));
}

// rms_inverse_of_sums: 1 / sqrt(sum of squares / width + eps), the squares summed in fp32 in column order.
inline float inverseRms(const float *x, uint32_t width) {
  float sum = 0;
  for (uint32_t i = 0; i < width; ++i) sum += x[i] * x[i];
  return 1.0f / std::sqrt(sum / float(width) + kEpsilon);
}

struct InputsRow {
  std::vector<float> h, dense, moe; // bf16 values
  std::vector<float> router;         // fp32, as the kernel stores it and llama.cpp keeps it
  // Each value's terms' magnitude: h's, |normed attention| + |residual|, which cancel where h is small;
  // the three inputs', h's through its norm and weight, as h's fp32 rounding carries into them (gemma4-ffn-metal's
  // tolerance).
  std::vector<float> hTerms, denseTerms, moeTerms, routerTerms;
};
// gemma4_ffn_inputs of one row: attention and residual bf16 values, the four weights as fp32.
inline InputsRow inputsRow(const float *attention, const float *residual, const float *attentionNorm,
                           const float *denseNorm, const float *moeNorm, const float *routerNorm, float routerScale,
                           uint32_t width) {
  InputsRow row{std::vector<float>(width), std::vector<float>(width), std::vector<float>(width),
                std::vector<float>(width), {}, {}, {}, {}};
  const float attentionInverse = inverseRms(attention, width);
  std::vector<float> h(width);
  for (uint32_t i = 0; i < width; ++i) {
    h[i] = (attention[i] * attentionInverse) * attentionNorm[i] + residual[i];
    row.h[i] = bf16(h[i]);
    row.hTerms.push_back(std::fabs((attention[i] * attentionInverse) * attentionNorm[i]) + std::fabs(residual[i]));
  }
  const float hInverse = inverseRms(h.data(), width);
  for (uint32_t i = 0; i < width; ++i) {
    const float normed = h[i] * hInverse, terms = row.hTerms[i] * hInverse;
    row.dense[i] = bf16(normed * denseNorm[i]);
    row.moe[i] = bf16(normed * moeNorm[i]);
    row.router[i] = (normed * routerScale) * routerNorm[i];
    row.denseTerms.push_back(terms * std::fabs(denseNorm[i]));
    row.moeTerms.push_back(terms * std::fabs(moeNorm[i]));
    row.routerTerms.push_back(terms * std::fabs(routerScale * routerNorm[i]));
  }
  return row;
}

// One route of a row: its routing weight and its expert's bf16 output row.
struct Route {
  float weight;
  const float *output; // nullptr: a route a verified grouping left out
};
// gemma4_ffn_output of one row: the dense FFN's bf16 output, the routes in route order, h, the three weights and
// layer_output_scale; with `mass`, the normed MoE output times the sum of the row's routing weights
// (ops::MoeShape::massRanks).
inline std::vector<float> outputRow(const float *dense, const std::vector<Route> &routes, const float *h,
                                    const float *denseOutputNorm, const float *moeOutputNorm,
                                    const float *ffnOutputNorm, float layerOutputScale, uint32_t width,
                                    std::vector<float> *magnitudes = nullptr, bool mass = false) {
  std::vector<float> moe(width, 0.0f), sum(width), out(width);
  float weights = 0.0f;
  for (const Route &route : routes) {
    weights += route.weight;
    if (route.output)
      for (uint32_t i = 0; i < width; ++i) moe[i] += route.weight * route.output[i];
  }
  const float denseInverse = inverseRms(dense, width),
              moeInverse = inverseRms(moe.data(), width) * (mass ? weights : 1.0f);
  for (uint32_t i = 0; i < width; ++i)
    sum[i] = (dense[i] * denseInverse) * denseOutputNorm[i] + (moe[i] * moeInverse) * moeOutputNorm[i];
  const float sumInverse = inverseRms(sum.data(), width);
  for (uint32_t i = 0; i < width; ++i)
    out[i] = bf16(((sum[i] * sumInverse) * ffnOutputNorm[i] + h[i]) * layerOutputScale);
  // The magnitude of each value's two terms before they add, (|normed sum| + |h|) * scale: where they
  // cancel, an fp32 rounding apart of the terms (the GPU's reduction order, rsqrt, FMAs) is many bf16 steps of the
  // small result (gemma4-ffn-metal's tolerance).
  if (magnitudes)
    for (uint32_t i = 0; i < width; ++i)
      magnitudes->push_back((std::fabs((sum[i] * sumInverse) * ffnOutputNorm[i]) + std::fabs(h[i])) *
                            std::fabs(layerOutputScale));
  return out;
}

} // namespace gemma4_reference
