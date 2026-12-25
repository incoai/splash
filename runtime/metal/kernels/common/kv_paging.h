#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"
#include <metal_stdlib>

using namespace metal;

// Keys lie token-major, values dimension-major unless ValuesTokenMajor (INT8 in blocks).
constant uint SplashKvPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;

// A page format (kv::Format), named by its CacheElement: Stored is the planes' element, Staged the attention's.
// Scales are one a token that the softmax applies (TokenScales), or one a ScaleBlock dimensions applied on read.
struct SplashKvNvfp4 {};
struct SplashKvQ4 {};
template <typename CacheElement> struct SplashKvFormat;
template <> struct SplashKvFormat<int8_t> {
  using Stored = int8_t;
  using Staged = int8_t;
  using Scale = float;
  static constexpr constant uint DataBits = 8;
  static constexpr constant bool TokenScales = true;
  static constexpr constant uint ScaleBlock = 0;
};
template <> struct SplashKvFormat<bfloat> {
  using Stored = bfloat;
  using Staged = bfloat;
  using Scale = float;
  static constexpr constant uint DataBits = 16;
  static constexpr constant bool TokenScales = false;
  static constexpr constant uint ScaleBlock = 0;
};
template <> struct SplashKvFormat<SplashKvNvfp4> {
  using Stored = uchar;
  using Staged = bfloat;
  using Scale = uchar;
  static constexpr constant uint DataBits = 4;
  static constexpr constant bool TokenScales = false;
  static constexpr constant uint ScaleBlock = 16;
};

// Heads turned by a fixed rotation (kv_rotation.h), keys and values each as INT8 codes or as 4-bit ones (kv_packed.h).
// Stored and DataBits are the keys'; SplashKvPlanes has both.
template <uint KeyBits, uint ValueBits> struct SplashKvRotated {};
using SplashKvR8 = SplashKvRotated<8, 8>;
using SplashKvRK8V4 = SplashKvRotated<8, 4>;
using SplashKvR4 = SplashKvRotated<4, 4>;
template <uint K, uint V> struct SplashKvFormat<SplashKvRotated<K, V>> {
  static_assert((K == 8 || K == 4) && (V == 8 || V == 4), "INT8 or 4-bit codes");
  using Stored = conditional_t<K == 8, int8_t, uchar>;
  using Staged = int8_t;
  using Scale = float;
  static constexpr constant uint DataBits = K;
  static constexpr constant bool TokenScales = true;
  static constexpr constant uint ScaleBlock = 0;
};

// The dimensions that share a factor in a rotated format's plane of 4-bit codes.
constant uint SplashKvCodeGroup = 32;

template <typename CacheElement> struct SplashKvPlanes {
  using Key = typename SplashKvFormat<CacheElement>::Stored;
  using Value = typename SplashKvFormat<CacheElement>::Stored;
  static constexpr constant uint KeyBits = SplashKvFormat<CacheElement>::DataBits;
  static constexpr constant uint ValueBits = SplashKvFormat<CacheElement>::DataBits;
  static constexpr constant bool Rotated = false;
};
template <uint K, uint V> struct SplashKvPlanes<SplashKvRotated<K, V>> {
  using Key = conditional_t<K == 8, int8_t, uchar>;
  using Value = conditional_t<V == 8, int8_t, uchar>;
  static constexpr constant uint KeyBits = K;
  static constexpr constant uint ValueBits = V;
  static constexpr constant bool Rotated = true;
};
// Whether the keys or Values are 4-bit codes that readers expand to INT8 levels.
template <typename CacheElement, bool Values> constexpr bool splash_kv_grouped() {
  using Planes = SplashKvPlanes<CacheElement>;
  return Planes::Rotated && (Values ? Planes::ValueBits : Planes::KeyBits) < 8;
}

template <> struct SplashKvFormat<SplashKvQ4> {
  using Stored = uchar;
  using Staged = bfloat;
  using Scale = half2;
  static constexpr constant uint DataBits = 4;
  static constexpr constant bool TokenScales = false;
  static constexpr constant uint ScaleBlock = 32;
};

template <typename CacheElement>
constexpr bool splash_kv_element_per_dimension() {
  using Planes = SplashKvPlanes<CacheElement>;
  return Planes::KeyBits == 8 * sizeof(typename Planes::Key) && Planes::ValueBits == 8 * sizeof(typename Planes::Value);
}

template <typename CacheElement, uint HeadDim, bool Values = false> constexpr uint splash_kv_data_bytes() {
  constexpr uint Bits = Values ? SplashKvPlanes<CacheElement>::ValueBits : SplashKvPlanes<CacheElement>::KeyBits;
  static_assert(HeadDim * Bits % 8 == 0, "a token's row is whole bytes");
  return HeadDim * Bits / 8 + (splash_kv_grouped<CacheElement, Values>() ? HeadDim / SplashKvCodeGroup : 0);
}
template <typename CacheElement, uint HeadDim> constexpr uint splash_kv_scale_bytes() {
  using Format = SplashKvFormat<CacheElement>;
  static_assert(!Format::ScaleBlock || HeadDim % Format::ScaleBlock == 0, "a head holds whole scale blocks");
  return Format::TokenScales ? sizeof(typename Format::Scale)
                             : Format::ScaleBlock ? HeadDim / Format::ScaleBlock * sizeof(typename Format::Scale) : 0;
}

// X(kernel prefix, CacheElement, ...) for each rotated format.
#define SPLASH_KV_ROTATED_FORMATS(X, ...)                                                                   \
  X(r8, SplashKvR8, __VA_ARGS__)                                                                            \
  X(rk8v4, SplashKvRK8V4, __VA_ARGS__)                                                                      \
  X(r4, SplashKvR4, __VA_ARGS__)

template <typename CacheElement, bool ValuesTokenMajor> constexpr bool splash_kv_in_blocks() {
  return ValuesTokenMajor && is_same<CacheElement, int8_t>::value;
}

// Within a KV head's slab of a page.
template <uint HeadDim, bool InBlocks = false> inline ulong splash_kv_key_index(uint token, uint dimension) {
  return InBlocks ? splash_kv_block_element(0, token, dimension, HeadDim)
                  : splash_kv_key_element(0, token, dimension, HeadDim);
}
template <uint HeadDim, bool ValuesTokenMajor = false, bool InBlocks = false>
inline ulong splash_kv_value_index(uint token, uint dimension) {
  return ValuesTokenMajor ? splash_kv_key_index<HeadDim, InBlocks>(token, dimension)
                          : splash_kv_value_element(0, token, dimension, HeadDim);
}
