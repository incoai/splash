#pragma once

#include "metal/abi/KvExtent.h"
#include <metal_stdlib>

using namespace metal;

// The fixed rotation of a rotated KV format's heads: R = H diag(s) / sqrt(D),
// H the Walsh-Hadamard matrix of the head's D dimensions and s a sign per
// dimension. R is orthogonal, so queries and keys rotated alike keep every
// score; values are stored rotated and the attention output rotates back with
// R^T = diag(s) H / sqrt(D). The signs keep a head whose values follow H's own
// pattern from collapsing onto one coordinate.
//
// A threadgroup of D threads rotates one head, thread t holding dimension t:
// butterflies of strides below 32 pair lanes of a simdgroup, the others pass
// through `scratch` (D floats). Every thread of the threadgroup takes part.
// A simdgroup rotates one head alone in its own forms (splash_kv_simd_*).

// Dimension d's sign: bit d % 32 of one of eight fixed words.
constant uint SplashKvRotationSigns[8] = {0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2f8bu,
                                          0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu, 0x165667b1u};
inline float splash_kv_rotation_sign(uint dimension) {
  return (SplashKvRotationSigns[(dimension / 32) % 8] >> (dimension % 32)) & 1u ? -1.0f : 1.0f;
}

// The unnormalized transform of the head, `value` the thread's dimension.
template <uint HeadDim>
inline float splash_kv_hadamard(float value, threadgroup float *scratch, uint dimension) {
  static_assert(SPLASH_KV_ROTATION_FITS(HeadDim), "a power of two of whole simdgroups (kv::Layout::valid)");
#pragma unroll
  for (ushort stride = 1; stride < 32; stride *= 2) {
    const float peer = simd_shuffle_xor(value, stride);
    value = (dimension & stride) ? peer - value : value + peer;
  }
#pragma unroll
  for (uint stride = 32; stride < HeadDim; stride *= 2) {
    scratch[dimension] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float peer = scratch[dimension ^ stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = (dimension & stride) ? peer - value : value + peer;
  }
  return value;
}

// R x of the head, x's dimension `dimension` in `value`.
template <uint HeadDim>
inline float splash_kv_rotate(float value, threadgroup float *scratch, uint dimension) {
  return splash_kv_hadamard<HeadDim>(value * splash_kv_rotation_sign(dimension), scratch, dimension) *
         rsqrt(float(HeadDim));
}

// R^T y of the head.
template <uint HeadDim>
inline float splash_kv_unrotate(float value, threadgroup float *scratch, uint dimension) {
  return splash_kv_hadamard<HeadDim>(value, scratch, dimension) * rsqrt(float(HeadDim)) *
         splash_kv_rotation_sign(dimension);
}

// A simdgroup's forms of one head, a lane holding Values = HeadDim / 32 of
// its dimensions in x: Packed, dimension Values x lane + i in x[i] (a lane's
// neighbouring dimensions), or else dimension 32 i + lane (the order in
// which a simdgroup adds a head's squares). Each runs the threadgroup form's
// butterflies in its order of strides, a stride within a lane's values or
// between lanes, so that it computes the threadgroup form's bits.
template <uint HeadDim, bool Packed>
inline uint splash_kv_simd_dimension(uint i, uint lane) {
  return Packed ? HeadDim / 32 * lane + i : 32 * i + lane;
}

template <uint HeadDim, bool Packed>
inline void splash_kv_simd_hadamard(thread float *x, uint lane) {
  static_assert(SPLASH_KV_ROTATION_FITS(HeadDim), "a power of two of whole simdgroups (kv::Layout::valid)");
  constexpr uint Values = HeadDim / 32;
#pragma unroll
  for (uint stride = 1; stride < HeadDim; stride *= 2) {
    if (Packed ? stride < Values : stride >= 32) {
      const uint step = Packed ? stride : stride / 32;
      float y[Values];
#pragma unroll
      for (uint i = 0; i < Values; ++i)
        y[i] = (i & step) ? x[i ^ step] - x[i] : x[i] + x[i ^ step];
#pragma unroll
      for (uint i = 0; i < Values; ++i)
        x[i] = y[i];
    } else {
      const ushort lanes = ushort(Packed ? stride / Values : stride);
#pragma unroll
      for (uint i = 0; i < Values; ++i) {
        const float peer = simd_shuffle_xor(x[i], lanes);
        x[i] = (lane & lanes) ? peer - x[i] : x[i] + peer;
      }
    }
  }
}

// R x of the head in a simdgroup's form.
template <uint HeadDim, bool Packed>
inline void splash_kv_simd_rotate(thread float *x, uint lane) {
#pragma unroll
  for (uint i = 0; i < HeadDim / 32; ++i)
    x[i] *= splash_kv_rotation_sign(splash_kv_simd_dimension<HeadDim, Packed>(i, lane));
  splash_kv_simd_hadamard<HeadDim, Packed>(x, lane);
#pragma unroll
  for (uint i = 0; i < HeadDim / 32; ++i)
    x[i] *= rsqrt(float(HeadDim));
}

// R^T y of the head in a simdgroup's form.
template <uint HeadDim, bool Packed>
inline void splash_kv_simd_unrotate(thread float *x, uint lane) {
  splash_kv_simd_hadamard<HeadDim, Packed>(x, lane);
#pragma unroll
  for (uint i = 0; i < HeadDim / 32; ++i)
    x[i] = x[i] * rsqrt(float(HeadDim)) * splash_kv_rotation_sign(splash_kv_simd_dimension<HeadDim, Packed>(i, lane));
}

// An attention's output value of a row, `value`, rounded to bf16: Rotated, a
// rotated format's, turned back first (splash_kv_unrotate) through `scratch`
// (HeadDim floats).
template <bool Rotated, uint HeadDim, typename Value>
inline bfloat splash_kv_output_value(Value value, threadgroup float *scratch, uint dimension) {
  if constexpr (Rotated)
    return bfloat(splash_kv_unrotate<HeadDim>(value, scratch, dimension));
  else
    return value;
}
