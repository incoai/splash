#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// The index of a value of a page's BF16 row in its layer's region of keys (abi/KvExtent.h splash_kv_shared_offset).
template <uint HeadDim> inline ulong splash_kv_shared_index(uint page, uint token, uint dimension) {
  return ulong(page) * SplashKvPageTokens * HeadDim + splash_kv_key_element(0, token, dimension, HeadDim);
}

// The page formats that store latent rows, as X(name, CacheElement, ...):
// INT8, a code a byte. The kernels that store and read the rows expand over
// these.
#define SPLASH_KV_LATENT_FORMATS(X, ...) X(q8, int8_t, __VA_ARGS__)

// A latent row (KvExtent.h SPLASH_KV_LATENT_ROW_BYTES) of a page whose row a
// token is both its key and its value (kv::Layout::sharedKeyValue), in a
// format of SPLASH_KV_LATENT_FORMATS, as absorbed latent attention stores and
// reads it: its Latent values take the format's key codes, INT8 a code a
// byte. A format's readers read a row as its levels times their scale
// (splash_kv_latent_levels, splash_kv_latent_scale), whatever its codes.
template <typename CacheElement, uint Latent> struct SplashKvLatentRow {
  static constexpr constant uint Bits = 8;
  static_assert(is_same<CacheElement, int8_t>::value, "a latent row takes INT8 codes");
  static_assert(Latent % SPLASH_KV_LATENT_GROUP == 0, "whole scale groups");
  // Byte offsets of the RoPE part and the scales.
  static constexpr constant uint Rope = Latent * Bits / 8;
  static constexpr constant uint Scales = Rope + 2 * SPLASH_KV_LATENT_ROPE;
  static constexpr constant uint Bytes = Scales + Latent / SPLASH_KV_LATENT_GROUP * 4;
  static_assert(Bytes == SPLASH_KV_LATENT_ROW_BYTES(Latent + SPLASH_KV_LATENT_ROPE, Bits), "the row of KvExtent.h");
};

// The int8 levels of latent values d to d + 3 (d a multiple of 4) of a row,
// an 8-bit row's codes; the scale of value d's group; the RoPE part.
template <typename CacheElement, uint Latent>
inline char4 splash_kv_latent_levels(device const uchar *row, uint d) {
  return *reinterpret_cast<device const char4 *>(row + d);
}
template <typename CacheElement, uint Latent> inline float splash_kv_latent_scale(device const uchar *row, uint d) {
  using Row = SplashKvLatentRow<CacheElement, Latent>;
  return reinterpret_cast<device const float *>(row + Row::Scales)[d / SPLASH_KV_LATENT_GROUP];
}
template <typename CacheElement, uint Latent> inline device const bfloat *splash_kv_latent_rope(device const uchar *row) {
  return reinterpret_cast<device const bfloat *>(row + SplashKvLatentRow<CacheElement, Latent>::Rope);
}
template <typename CacheElement, uint Latent> inline device bfloat *splash_kv_latent_rope(device uchar *row) {
  return reinterpret_cast<device bfloat *>(row + SplashKvLatentRow<CacheElement, Latent>::Rope);
}

// A simdgroup stores a row's latent, lane l holding dimensions Values l to
// Values l + Values - 1 in x (Values = Latent / 32). A scale group's largest
// magnitude reduces over its lanes; a code is the value times 127 over it,
// rounded to even with an exact division (as the CPU's encoder divides).
// The first lane of a group writes its scale.
template <typename CacheElement, uint Latent>
inline void splash_kv_latent_store(device uchar *row, thread float *x, uint lane) {
  using Row = SplashKvLatentRow<CacheElement, Latent>;
  constexpr uint Values = Latent / 32, ScaleLanes = SPLASH_KV_LATENT_GROUP / Values;
  static_assert(SPLASH_KV_LATENT_FITS(Latent), "whole groups of a lane's values (kv::Layout::latentRows)");
  float maximum = 0.0f;
  for (uint i = 0; i < Values; ++i) maximum = max(maximum, abs(x[i]));
  for (ushort stride = 1; stride < ScaleLanes; stride *= 2) maximum = max(maximum, simd_shuffle_xor(maximum, stride));
  const float scale = maximum == 0.0f ? 0.0f : precise::divide(maximum, 127.0f);
  if (lane % ScaleLanes == 0)
    reinterpret_cast<device float *>(row + Row::Scales)[lane / ScaleLanes] = scale;
  for (uint i = 0; i < Values; i += 4) {
    char4 codes;
    for (uint j = 0; j < 4; ++j)
      codes[j] = maximum == 0.0f ? char(0)
                                 : char(clamp(int(rint(precise::divide(x[i + j] * 127.0f, maximum))), -127, 127));
    *reinterpret_cast<device char4 *>(row + Values * lane + i) = codes;
  }
}
