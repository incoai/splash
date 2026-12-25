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
  return SplashKvFormat<CacheElement>::DataBits == 8 * sizeof(typename SplashKvFormat<CacheElement>::Stored);
}

template <typename CacheElement, uint HeadDim> constexpr uint splash_kv_data_bytes() {
  static_assert(HeadDim * SplashKvFormat<CacheElement>::DataBits % 8 == 0, "a token's row is whole bytes");
  return HeadDim * SplashKvFormat<CacheElement>::DataBits / 8;
}
template <typename CacheElement, uint HeadDim> constexpr uint splash_kv_scale_bytes() {
  using Format = SplashKvFormat<CacheElement>;
  static_assert(!Format::ScaleBlock || HeadDim % Format::ScaleBlock == 0, "a head holds whole scale blocks");
  return Format::TokenScales ? sizeof(typename Format::Scale)
                             : Format::ScaleBlock ? HeadDim / Format::ScaleBlock * sizeof(typename Format::Scale) : 0;
}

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
