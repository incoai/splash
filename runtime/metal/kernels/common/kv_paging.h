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
// (INT8), bfloat (BF16), SplashKvNvfp4, SplashKvQ4 or a rotated format's
// SplashKvRotated (below). Its trait states the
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

// The rotated formats (kv::FormatFacts::rotated), SplashKvRotated<KeyBits,
// ValueBits>: each head turned by one fixed rotation (kv_rotation.h), whose
// keys and values a plane each stores as INT8 codes (8 bits) or as 4-bit
// codes with an int8 factor of the row's scale per SplashKvCodeGroup
// dimensions (kv_packed.h), each with INT8's fp32 scale per (KV head, token),
// and staged as INT8's codes, so that an attention runs INT8's arithmetic.
// Its trait's Stored and DataBits are its keys'; SplashKvPlanes states each
// plane's.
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

// The dimensions of a group whose factor a rotated plane of 4-bit codes
// holds (kv::FormatFacts::codeGroup, kv_packed.h).
constant uint SplashKvCodeGroup = 32;

// A format's two planes: the element each stores and the bits a dimension
// takes there, the trait's Stored and DataBits for keys and values alike but
// in a rotated format, which stores each at its own width (Rotated). A plane
// of fewer than 8 bits of a rotated format (Grouped) holds two codes' low
// four bits a byte, and its group factors past them.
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

// Whether a format stores each dimension as one element of its own.
template <typename CacheElement>
constexpr bool splash_kv_element_per_dimension() {
  using Planes = SplashKvPlanes<CacheElement>;
  return Planes::KeyBits == 8 * sizeof(typename Planes::Key) && Planes::ValueBits == 8 * sizeof(typename Planes::Value);
}

// The bytes one (KV head, token) takes of keys (or Values, values), and of
// their scales.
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

// The rotated formats' kernels of an attention geometry, as X(name,
// CacheElement, ...): each kernel list instantiates every geometry for them
// beside its INT8 and BF16 lines (ops::CompiledAttention::formats), the name
// the planner selects (kv::FormatFacts::kernelPrefix) and its trait above.
#define SPLASH_KV_ROTATED_FORMATS(X, ...)                                                                   \
  X(r8, SplashKvR8, __VA_ARGS__)                                                                            \
  X(rk8v4, SplashKvRK8V4, __VA_ARGS__)                                                                      \
  X(r4, SplashKvR4, __VA_ARGS__)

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
