#pragma once
// Four consecutive values at once, in fp32 unless they are fp16, from and to
// any multiple of four values.
#include <metal_stdlib>

using namespace metal;

inline float4 load4(device const float *p) { return *reinterpret_cast<device const packed_float4 *>(p); }
inline float4 load4(device const bfloat *p) { return float4(*reinterpret_cast<device const vec<bfloat, 4> *>(p)); }
inline half4 load4(device const half *p) { return *reinterpret_cast<device const half4 *>(p); }
inline float4 load4(threadgroup const bfloat *p) {
  return float4(*reinterpret_cast<threadgroup const vec<bfloat, 4> *>(p));
}
inline void store4(device bfloat *p, float4 value) {
  *reinterpret_cast<device vec<bfloat, 4> *>(p) = vec<bfloat, 4>(value);
}
inline void store4(threadgroup bfloat *p, float4 value) {
  *reinterpret_cast<threadgroup vec<bfloat, 4> *>(p) = vec<bfloat, 4>(value);
}
