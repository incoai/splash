#pragma once

#include "metal/abi/KvExtent.h"
#include <metal_stdlib>

using namespace metal;

// R = H diag(s) / sqrt(D), H the Walsh-Hadamard matrix of a head's D dimensions and s fixed signs, which keep a head
// that follows H's own pattern from collapsing onto one dimension. R is orthogonal: queries and keys turned alike keep
// their scores, and the output of turned values turns back with R^T = diag(s) H / sqrt(D).

constant uint SplashKvRotationSigns[8] = {0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2f8bu,
                                          0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu, 0x165667b1u};
inline float splash_kv_rotation_sign(uint dimension) {
  return (SplashKvRotationSigns[(dimension / 32) % 8] >> (dimension % 32)) & 1u ? -1.0f : 1.0f;
}

// Unnormalized. Every thread of a threadgroup of HeadDim holds one dimension; `scratch` holds HeadDim floats.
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

template <uint HeadDim>
inline float splash_kv_rotate(float value, threadgroup float *scratch, uint dimension) {
  return splash_kv_hadamard<HeadDim>(value * splash_kv_rotation_sign(dimension), scratch, dimension) *
         rsqrt(float(HeadDim));
}

template <uint HeadDim>
inline float splash_kv_unrotate(float value, threadgroup float *scratch, uint dimension) {
  return splash_kv_hadamard<HeadDim>(value, scratch, dimension) * rsqrt(float(HeadDim)) *
         splash_kv_rotation_sign(dimension);
}

// The same bits from one simdgroup, whose lane holds HeadDim / 32 dimensions: with Packed neighbouring ones, else
// 32 i + lane.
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

template <uint HeadDim, bool Packed>
inline void splash_kv_simd_unrotate(thread float *x, uint lane) {
  splash_kv_simd_hadamard<HeadDim, Packed>(x, lane);
#pragma unroll
  for (uint i = 0; i < HeadDim / 32; ++i)
    x[i] = x[i] * rsqrt(float(HeadDim)) * splash_kv_rotation_sign(splash_kv_simd_dimension<HeadDim, Packed>(i, lane));
}
