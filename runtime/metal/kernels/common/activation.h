#pragma once
#include <metal_stdlib>
using namespace metal;

// Every kernel takes e^-x as fast::exp2(-x * log2(e)).
template <class T> inline T splash_silu(T x) {
  return x / (1.0f + fast::exp2(-1.44269504089f * x));
}
template <class T> inline T splash_sigmoid(T x) {
  return 1.0f / (1.0f + fast::exp2(-1.44269504089f * x));
}

// GELU with the normal CDF through tanh (gelu_pytorch_tanh) or erf. erf is Abramowitz & Stegun 7.1.26, whose error
// lies far below bf16 rounding.
inline float splash_gelu_tanh(float x) {
  return 0.5f * x *
      (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
inline float splash_erf(float x) {
  float sign = x < 0.0f ? -1.0f : 1.0f;
  x = fabs(x);
  float t = 1.0f / (1.0f + 0.3275911f * x);
  float polynomial = t * (0.254829592f + t * (-0.284496736f +
      t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  return sign * (1.0f - polynomial * precise::exp(-x * x));
}
inline float splash_gelu_erf(float x) {
  return 0.5f * x * (1.0f + splash_erf(x * 0.7071067811865476f));
}
