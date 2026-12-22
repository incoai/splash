#pragma once

#include <metal_stdlib>

using namespace metal;

// Muse Glimmer's full-attention KV: one simdgroup holds a token's 32
// consecutive dimensions. Both parameters round to FP16 before the codes
// are chosen. The offset is in code units, so it is added before scaling.
struct SplashQ4Lane {
  uint code;
  half2 scale;
};

inline SplashQ4Lane splash_q4_quantize_lane(bfloat value) {
#pragma clang fp reassociate(off) contract(off)
  const float x = float(value);
  // Canonicalize a negative zero minimum even under fast math.
  const uint minimum = as_type<uint>(simd_min(x));
  const float low = as_type<float>(minimum == 0x80000000u ? 0u : minimum), high = simd_max(x);
  // Fast math can fold isfinite away. Keep a non-finite group visible
  // through a NaN scale, even if min/max discarded the offending lane.
  if (simd_any((as_type<ushort>(value) & 0x7F80u) == 0x7F80u))
    return {0, half2(as_type<half>(ushort(0x7E00u)))};
  const float span = high > low ? high - low : abs(high);
  const half scale = half(max(span * (1.0f / 15.0f), 0x1p-24f));
  const half offset = half(precise::divide(low, float(scale)));
  const float code = precise::rint(precise::divide(x, float(scale)) - float(offset));
  return {uint(clamp(code, 0.0f, 15.0f)), half2(scale, offset)};
}

// The lower dimension of a pair is in the low nibble.
inline bfloat2 splash_q4_expand(uchar packed, half2 scale) {
#pragma clang fp reassociate(off) contract(off)
  const float2 codes = float2(packed & 15u, packed >> 4);
  return bfloat2((codes + float(scale.y)) * float(scale.x));
}

inline bfloat4 splash_q4_expand4(ushort packed, half2 scale) {
#pragma clang fp reassociate(off) contract(off)
  const float4 codes = float4((ushort4(packed) >> ushort4(0, 4, 8, 12)) & ushort(15));
  return bfloat4((codes + float(scale.y)) * float(scale.x));
}
