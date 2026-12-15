#pragma once
#include <metal_stdlib>

using namespace metal;

// Unnormalized Walsh-Hadamard butterflies. Callers choose where to apply
// signs and normalization and which dimensions live in each lane.
inline float4 hadamard4(float4 v) {
  const float2 a(v.x + v.y, v.x - v.y), b(v.z + v.w, v.z - v.w);
  return float4(a + b, a - b);
}

// One transform per component, across a 32-lane simdgroup.
template <class T>
inline T hadamard32(T v, uint lane) {
#pragma unroll
  for (ushort stride = 1; stride < 32; stride *= 2) {
    const T peer = simd_shuffle_xor(v, stride);
    v = (lane & stride) ? peer - v : v + peer;
  }
  return v;
}
