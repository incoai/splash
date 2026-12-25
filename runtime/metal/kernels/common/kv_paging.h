#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"
#include <metal_stdlib>

using namespace metal;

// KV page geometry of every format, shared by the attention and store
// kernels. A page holds SplashKvPageTokens tokens of every KV head of HeadDim
// dimensions, a value each kernel is compiled for: keys token-major, values
// dimension-major, or token-major like the keys where a layout's are
// (ValuesTokenMajor, kv::Layout::valuesTokenMajor): a block of a head's
// tokens then holds its values contiguously. A format's scales sit in the
// planes of their own beside its keys and values, [head][token] like them.
constant uint SplashKvPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;

// A page format as the kernels take it (kv::Format, kv::FormatFacts on the
// host), named by the CacheElement its kernels are compiled for: int8_t
// (INT8), bfloat (BF16), SplashKvNvfp4 or SplashKvQ4. Its trait states the
// element its keys' and values' planes store (Stored) and the one an
// attention stages them as (Staged), the bits a dimension takes (DataBits),
// and its scales: one fp32 per (KV head, token) of each tensor that the
// softmax applies (TokenScales, INT8's), or one Scale per ScaleBlock
// dimensions that a read applies as it expands the values (E4M3 for
// NVFP4, two FP16s for Q4), or none (BF16). splash_kv_data_bytes and
// splash_kv_scale_bytes give a (KV head, token)'s bytes of each, from which
// every kernel addresses a page (SplashKvAddressing). The element index
// functions below take a head's width in stored elements, half its
// dimensions for packed pairs.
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

// Whether a format stores each dimension as one element of its own.
template <typename CacheElement>
constexpr bool splash_kv_element_per_dimension() {
  return SplashKvFormat<CacheElement>::DataBits == 8 * sizeof(typename SplashKvFormat<CacheElement>::Stored);
}

// The bytes one (KV head, token) takes of keys (or values), and of their
// scales.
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

// An element's index in a layer's region of one tensor: its page's
// slab, then its place in the slab
// (abi/KvExtent.h).
template <uint KVHeads, uint HeadDim>
inline ulong splash_kv_key_index(uint page, uint head, uint token,
                                   uint dimension) {
  constexpr ulong ElementsPerPage = ulong(KVHeads) * SplashKvPageTokens * HeadDim;
  return ulong(page) * ElementsPerPage +
         splash_kv_key_element(head, token, dimension, HeadDim);
}

template <uint KVHeads, uint HeadDim, bool ValuesTokenMajor = false>
inline ulong splash_kv_value_index(uint page, uint head, uint token,
                                     uint dimension) {
  constexpr ulong ElementsPerPage = ulong(KVHeads) * SplashKvPageTokens * HeadDim;
  return ulong(page) * ElementsPerPage +
         (ValuesTokenMajor ? splash_kv_key_element(head, token, dimension, HeadDim)
                           : splash_kv_value_element(head, token, dimension, HeadDim));
}

template <uint KVHeads>
inline ulong splash_q8_scale_index(uint page, uint head, uint token) {
  constexpr ulong ScalesPerPage = ulong(KVHeads) * SplashKvPageTokens;
  return ulong(page) * ScalesPerPage + splash_kv_scale_element(head, token);
}
