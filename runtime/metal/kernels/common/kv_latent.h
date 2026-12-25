#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/kv_rotation.h"
#include <metal_stdlib>

using namespace metal;

// The index of a value of a page's BF16 row in its layer's region of keys (abi/KvExtent.h splash_kv_offset).
template <uint HeadDim> inline ulong splash_kv_shared_index(uint page, uint token, uint dimension) {
  return ulong(page) * SplashKvPageTokens * HeadDim + splash_kv_key_element(0, token, dimension, HeadDim);
}

// The page formats that store latent rows, as X(name, CacheElement, ...):
// INT8 and the rotated formats of one width for keys and values (kv_paging.h
// SPLASH_KV_ROTATED_FORMATS, SplashKvPlanes), since a latent row is its key
// and its value at once.
// The kernels that store and read the rows expand over these.
#define SPLASH_KV_LATENT_FORMATS(X, ...)                                                                    \
  X(q8, int8_t, __VA_ARGS__)                                                                                \
  X(r8, SplashKvR8, __VA_ARGS__)                                                                            \
  X(r4, SplashKvR4, __VA_ARGS__)

// A latent row (KvExtent.h SPLASH_KV_LATENT_ROW_BYTES) of a page whose row a
// token is both its key and its value (kv::Layout::sharedKeyValue), in a
// format of SPLASH_KV_LATENT_FORMATS, as absorbed latent attention stores and
// reads it: its Latent values take the format's key codes, INT8 and Rotated8
// a code a byte, Rotated4 two, with a factor per SplashKvCodeGroup of the
// scale of their SPLASH_KV_LATENT_GROUP values, as the format's pages do
// (kv_packed.h). A format's readers read a row as its levels times their
// scale (splash_kv_latent_levels, splash_kv_latent_scale), whatever its
// codes; a rotated format's rows hold R x of the latent (kv_rotation.h at
// Latent dimensions), and its readers rotate their queries alike and their
// outputs back (splash_kv_latent_rotate).
template <typename CacheElement, uint Latent> struct SplashKvLatentRow {
  using Planes = SplashKvPlanes<CacheElement>;
  static constexpr constant uint Bits = Planes::KeyBits;
  static_assert(SplashKvFormat<CacheElement>::TokenScales && Planes::KeyBits == Planes::ValueBits &&
                    (Bits == 8 || Bits == 4),
                "a latent row takes 8- or 4-bit codes, one width for its key and its value");
  static_assert(Latent % SPLASH_KV_LATENT_GROUP == 0 && SplashKvCodeGroup == 32, "whole scale and factor groups");
  // Byte offsets of the factors, the RoPE part and the scales.
  static constexpr constant uint Factors = Latent * Bits / 8;
  static constexpr constant uint Rope = Factors + (Bits == 8 ? 0 : Latent / SplashKvCodeGroup);
  static constexpr constant uint Scales = Rope + 2 * SPLASH_KV_LATENT_ROPE;
  static constexpr constant uint Bytes = Scales + Latent / SPLASH_KV_LATENT_GROUP * 4;
  static_assert(Bytes == SPLASH_KV_LATENT_ROW_BYTES(Latent + SPLASH_KV_LATENT_ROPE, Bits), "the row of KvExtent.h");
};

// The int8 levels of latent values d to d + 3 (d a multiple of 4) of a row:
// an 8-bit row's codes, or a 4-bit row's codes' levels at their group's
// factor (splash_kv_packed_level); the scale of value d's group; the RoPE part.
template <typename CacheElement, uint Latent>
inline char4 splash_kv_latent_levels(device const uchar *row, uint d) {
  using Row = SplashKvLatentRow<CacheElement, Latent>;
  if constexpr (Row::Bits == 8) {
    return *reinterpret_cast<device const char4 *>(row + d);
  } else {
    const uint codes = *reinterpret_cast<device const ushort *>(row + d / 2);
    const int factor = reinterpret_cast<device const char *>(row + Row::Factors)[d / SplashKvCodeGroup];
    return char4(splash_kv_packed_level(codes, factor), splash_kv_packed_level(codes >> 4, factor),
                 splash_kv_packed_level(codes >> 8, factor), splash_kv_packed_level(codes >> 12, factor));
  }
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

// A rotated format's rotation (SplashKvPlanes::Rotated) of a
// simdgroup's Latent values, lane l holding dimensions Values l to Values l +
// Values - 1 in x (Values = Latent / 32), or its rotation back with Inverse:
// a reader's queries before it reads the rows and its output after. INT8
// stores the latent as it is; the rotated formats rotate it by R
// (kv_rotation.h).
template <uint Latent, bool Inverse> inline void splash_kv_latent_rotate(thread float *x, uint lane) {
  if (Inverse)
    splash_kv_simd_unrotate<Latent, true>(x, lane);
  else
    splash_kv_simd_rotate<Latent, true>(x, lane);
}

// A latent value's nearest 4-bit code of its group's factor: the plain
// encoder, as Hy4-flash's latent rows store it (kv_packed.h reads it).
inline uint splash_kv_latent_code(float value, int factor, float scale) {
  const float step = float(factor) * scale / 8.0f;
  return step == 0.0f ? 0u : uint(int(clamp(rint(value / step), -8.0f, 7.0f))) & 0xFu;
}

// A simdgroup stores a row's latent, lane l holding dimensions Values l to
// Values l + Values - 1 in x (Values = Latent / 32), rotated first for a
// rotated format (splash_kv_latent_rotate). A scale group's largest magnitude
// reduces over its lanes; a code is the value times 127 over it for 8 bits,
// rounded to even with an exact division (as the CPU's encoder divides), or
// the value's 4-bit code at its group's factor (splash_kv_latent_code), the
// group's extreme the value of largest magnitude over its lanes, the positive
// one of a tie. The first lane of a group writes its factor and scale.
template <typename CacheElement, uint Latent>
inline void splash_kv_latent_store(device uchar *row, thread float *x, uint lane) {
  using Row = SplashKvLatentRow<CacheElement, Latent>;
  constexpr uint Values = Latent / 32, ScaleLanes = SPLASH_KV_LATENT_GROUP / Values;
  static_assert(SPLASH_KV_LATENT_FITS(Latent, Row::Bits), "whole groups of a lane's values (kv::Layout::latentRows)");
  if constexpr (Row::Planes::Rotated) splash_kv_latent_rotate<Latent, false>(x, lane);
  float maximum = 0.0f;
  for (uint i = 0; i < Values; ++i) maximum = max(maximum, abs(x[i]));
  for (ushort stride = 1; stride < ScaleLanes; stride *= 2) maximum = max(maximum, simd_shuffle_xor(maximum, stride));
  const float scale = maximum == 0.0f ? 0.0f : precise::divide(maximum, 127.0f);
  if (lane % ScaleLanes == 0)
    reinterpret_cast<device float *>(row + Row::Scales)[lane / ScaleLanes] = scale;
  if constexpr (Row::Bits == 8) {
    for (uint i = 0; i < Values; i += 4) {
      char4 codes;
      for (uint j = 0; j < 4; ++j)
        codes[j] = maximum == 0.0f ? char(0)
                                   : char(clamp(int(rint(precise::divide(x[i + j] * 127.0f, maximum))), -127, 127));
      *reinterpret_cast<device char4 *>(row + Values * lane + i) = codes;
    }
  } else {
    constexpr uint FactorLanes = SplashKvCodeGroup / Values;
    float magnitude = 0.0f, extreme = 0.0f;
    for (uint i = 0; i < Values; ++i)
      if (abs(x[i]) > magnitude || (abs(x[i]) == magnitude && x[i] > extreme)) {
        magnitude = abs(x[i]);
        extreme = x[i];
      }
    for (ushort stride = 1; stride < FactorLanes; stride *= 2) {
      const float peer_magnitude = simd_shuffle_xor(magnitude, stride), peer = simd_shuffle_xor(extreme, stride);
      if (peer_magnitude > magnitude || (peer_magnitude == magnitude && peer > extreme)) {
        magnitude = peer_magnitude;
        extreme = peer;
      }
    }
    // The group's extreme takes the code -8 (kv_packed.h).
    const int factor = maximum == 0.0f ? 0 : int(rint(-127.0f * extreme / maximum));
    if (lane % FactorLanes == 0)
      reinterpret_cast<device char *>(row + Row::Factors)[lane / FactorLanes] = char(factor);
    for (uint i = 0; i < Values; i += 2)
      row[(Values * lane + i) / 2] = uchar(splash_kv_latent_code(x[i], factor, scale) |
                                           splash_kv_latent_code(x[i + 1], factor, scale) << 4);
  }
}
