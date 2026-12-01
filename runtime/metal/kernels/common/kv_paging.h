#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"
#include <metal_stdlib>

using namespace metal;

// KV page geometry of both formats, shared by the attention and store
// kernels. A page holds SplashKvPageTokens tokens of every KV head of HeadDim
// dimensions, a value each kernel is compiled for: keys token-major, values
// dimension-major, or token-major like the keys where a layout's are
// (ValuesTokenMajor, kv::Layout::valuesTokenMajor): a block of a head's
// tokens then holds its values contiguously. INT8 adds one fp32 scale per
// (KV head, token) for each tensor.
constant uint SplashKvPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;

// A page format as the kernels take it (kv::Format), the CacheElement they
// are compiled for: the element its pages store of the keys and of the
// values, the values of a head one element holds (KeyValues, ValueValues),
// the bits a value takes, and whether each tensor takes a scale per (KV head,
// token). INT8 and BF16 store one value an element.
template <typename CacheElement> struct SplashKvFormat {
  using Key = CacheElement;
  using Value = CacheElement;
  static constexpr constant uint KeyValues = 1;
  static constexpr constant uint ValueValues = 1;
  static constexpr constant uint KeyBits = 8 * sizeof(CacheElement);
  static constexpr constant uint ValueBits = 8 * sizeof(CacheElement);
  static constexpr constant bool Quantized = is_same<CacheElement, int8_t>::value;
};

// Every page format the attention kernels are instantiated for, as X(name,
// CacheElement, ...): the kernel lists expand each geometry over these, the
// paged attention's INT8-query splits over the quantized ones (relative
// attention's stay INT8), so a new format's kernels are a trait above and a
// line here, whichever model's geometry reads it. The host names it apart:
// its kv::Format and kFormats entry, its option name (NativeArguments), its bits (kv::keyBits,
// kv::valueBits) and the kernel name prefix the planner selects
// (ops::kernelFormat), the line here's name.
#define SPLASH_KV_QUANTIZED_FORMATS(X, ...) X(q8, int8_t, __VA_ARGS__)
#define SPLASH_KV_FORMATS(X, ...) SPLASH_KV_QUANTIZED_FORMATS(X, __VA_ARGS__) X(bf16, bfloat, __VA_ARGS__)

// An element's index in a layer's region of one tensor: its page's slab,
// then its place in the slab (abi/KvExtent.h).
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
