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
// (KV head, token) for each tensor, as do the rotated formats.
constant uint SplashKvPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;

// A page format as the kernels take it (kv::Format), the CacheElement they
// are compiled for: the element its pages store of the keys and of the
// values, the values of a head one element holds (KeyValues, ValueValues),
// whether each tensor takes a scale per (KV head, token), and whether its
// heads are stored rotated (kv_rotation.h). INT8 and BF16 store one value an
// element, unrotated. The rotated formats (SplashKvRotated: kv::Format
// Rotated8, Rotated4, RotatedK8V4 and RotatedK5V4) store each tensor of a
// rotated head as INT8 codes or as 4- or 5-bit codes (kv_packed.h), whose low
// four bits are two a byte, dimensions 2j and 2j + 1 of one token in its low
// and high nibble, each with a scale per (KV head, token): a head's elements
// of a tensor are those of a head of HeadDim / Values dimensions, so the index
// functions below address them with that dimension, and a row's store writes
// whole bytes.
template <uint KeyBits, uint ValueBits> struct SplashKvRotated {};
using SplashKvR8 = SplashKvRotated<8, 8>;
using SplashKvR4 = SplashKvRotated<4, 4>;
using SplashKvRK8V4 = SplashKvRotated<8, 4>;
using SplashKvRK5V4 = SplashKvRotated<5, 4>;
template <typename CacheElement> struct SplashKvFormat {
  using Key = CacheElement;
  using Value = CacheElement;
  static constexpr constant uint KeyValues = 1;
  static constexpr constant uint ValueValues = 1;
  static constexpr constant uint KeyBits = 8 * sizeof(CacheElement);
  static constexpr constant uint ValueBits = 8 * sizeof(CacheElement);
  static constexpr constant bool Quantized = is_same<CacheElement, int8_t>::value;
  static constexpr constant bool Rotated = false;
};
template <uint K, uint V> struct SplashKvFormat<SplashKvRotated<K, V>> {
  static_assert((K == 8 || K == 5 || K == 4) && (V == 8 || V == 4), "INT8, 5-bit keys or 4-bit codes");
  using Key = conditional_t<K == 8, int8_t, uchar>;
  using Value = conditional_t<V == 8, int8_t, uchar>;
  // A 5-bit code's low four bits are packed as a 4-bit code's.
  static constexpr constant uint KeyValues = K == 8 ? 1 : 2;
  static constexpr constant uint ValueValues = V == 8 ? 1 : 2;
  static constexpr constant uint KeyBits = K;
  static constexpr constant uint ValueBits = V;
  static constexpr constant bool Quantized = true;
  static constexpr constant bool Rotated = true;
};

// Every page format the attention kernels are instantiated for, as X(name,
// CacheElement, ...): the kernel lists expand each geometry over these, the
// paged attention's INT8-query splits over the quantized ones (relative
// attention's stay INT8), so a new format's kernels are a trait above and a
// line here, whichever model's geometry reads it. The host names it apart:
// its kv::Format and kFormats entry, its option name (NativeArguments), its bits (kv::keyBits,
// kv::valueBits) and the kernel name prefix the planner selects
// (ops::kernelFormat), the line here's name.
#define SPLASH_KV_QUANTIZED_FORMATS(X, ...)                                                                 \
  X(q8, int8_t, __VA_ARGS__)                                                                                \
  X(r8, SplashKvR8, __VA_ARGS__)                                                                            \
  X(r4, SplashKvR4, __VA_ARGS__)                                                                            \
  X(rk8v4, SplashKvRK8V4, __VA_ARGS__)                                                                      \
  X(rk5v4, SplashKvRK5V4, __VA_ARGS__)
#define SPLASH_KV_FORMATS(X, ...) SPLASH_KV_QUANTIZED_FORMATS(X, __VA_ARGS__) X(bf16, bfloat, __VA_ARGS__)
// The ways a format may store its values, as X(name, Rotated, ...): the
// reduce of a rotated format's attention rotates each output row back
// (splash_kv_unrotate) and is instantiated for each way; INT8 and BF16 store
// values as they are, the rotated formats rotated (kv_rotation.h).
#define SPLASH_KV_ROTATIONS(X, ...) X(, false, __VA_ARGS__) X(rotated_, true, __VA_ARGS__)
// A rotated format's rotation back of value `dimension` of an output row,
// through `scratch` (HeadDim floats), defined with the rotation.
template <uint HeadDim> inline float splash_kv_unrotate(float value, threadgroup float *scratch, uint dimension);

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
