#pragma once

#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// The 4-bit codes of a rotated format's tensor (kv_paging.h SplashKvPlanes:
// kv::Format::Rotated4's keys and values, RotatedK8V4's values). A rotated
// head's row (kv_rotation.h) takes INT8's scale, its largest magnitude over
// 127, and each group of SplashKvCodeGroup dimensions an int8 factor of it,
// f = -127 e / a rounded, e the group's value of largest magnitude (the
// positive one of a tie) and a the row's. A value's code is its nearest of
// -8 .. 7 steps of f x scale / 8, so the group's extreme takes -8 as in
// llama.cpp's q4_0, and reads as the int8 level (code x f + 4) >> 3, within
// +-127, at the row's scale. A group's own step keeps the tails one 4-bit
// scale per row cuts. A tensor's store searches the factor
// (splash_kv_packed_search): f or a shrink of it to 0.79 f, whichever leaves
// the group the least squared error, each code its value's nearest level, and
// stores as the row's scale the least-squares fit of its values to their
// levels, <x, t> / <t, t>, in place of m / 127. The levels and their reading
// are the same; only the factors, codes and scale a row stores change. An attention's page loop expands a page's codes to
// these levels in threadgroup memory (splash_kv_packed_expand_*) to run INT8's
// matmuls on them. A kernel of its own attention stores codes with
// splash_kv_packed_search and reads them with these expansions or
// splash_kv_packed_level.
//
// A code is two's complement, two a byte, dimensions 2j and 2j + 1 of one
// token in the low and high nibble. A KV head's slab of such a tensor in a
// page holds the codes, then the factors a byte each in the tensor's order
// (splash_kv_packed_factor_index): [token][group] beside token-major codes,
// [group][token] beside dimension-major ones. A group is SplashKvCodeGroup
// dimensions (kv_paging.h).

// A head slab's bytes a token of a tensor of `Bits` codes: codes and
// factors.
template <uint HeadDim, uint Bits> constexpr uint splash_kv_packed_token_bytes() {
  return HeadDim / 2 + HeadDim / SplashKvCodeGroup;
}

// A head slab's factors, past its codes.
template <uint HeadDim, uint Bits> inline device char *splash_kv_factors(device uchar *slab) {
  return reinterpret_cast<device char *>(slab + SplashKvPageTokens * (splash_kv_packed_token_bytes<HeadDim, Bits>() -
                                                                      HeadDim / SplashKvCodeGroup));
}
template <uint HeadDim, uint Bits> inline device const char *splash_kv_factors(device const uchar *slab) {
  return reinterpret_cast<device const char *>(
      slab + SplashKvPageTokens * (splash_kv_packed_token_bytes<HeadDim, Bits>() - HeadDim / SplashKvCodeGroup));
}

// The place of a token's factor of `dimension`'s group among a slab's.
template <uint HeadDim, bool TokenMajor> inline uint splash_kv_packed_factor_index(uint token, uint dimension) {
  constexpr uint Groups = HeadDim / SplashKvCodeGroup;
  return TokenMajor ? token * Groups + dimension / SplashKvCodeGroup : dimension / SplashKvCodeGroup * SplashKvPageTokens + token;
}

// The factor of a group whose value of largest magnitude is `extreme`, in a
// row whose largest magnitude is `maximum`.
inline int splash_kv_packed_factor(float extreme, float maximum) {
  return maximum == 0.0f ? 0 : int(rint(-127.0f * extreme / maximum));
}

// The factor of the group a simdgroup's 32 values of one row are.
inline int splash_kv_packed_simd_factor(float value, float maximum) {
  static_assert(SplashKvCodeGroup == 32, "a group is a simdgroup's");
  const float magnitude = simd_max(abs(value));
  return splash_kv_packed_factor(simd_max(abs(value) == magnitude ? value : -INFINITY), maximum);
}

// The int8 level of a code (its low four bits) in a group of factor `factor`.
inline char splash_kv_packed_level(uint code, int factor) {
  return char(((int(code << 28) >> 28) * factor + 4) >> 3);
}

// A searched 4-bit code: its nibble, its group's factor and its int8 level.
struct SplashKvSearchedCode {
  uint code;
  int factor;
  int level;
};

// The shrinks of a 4-bit group's factor its store tries (splash_kv_packed_search).
constant float SplashKvSearchShrink[8] = {1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f, 0.82f, 0.79f};

// The nibble and level nearest z (a value over its row's scale) of a 4-bit
// group of factor f: rint's code, or a neighbour whose level is nearer, as
// the levels' rounding can make it.
inline uint2 splash_kv_searched_nearest(float z, int f) {
  const int first = f == 0 ? 0 : int(clamp(rint(z * 8.0f / float(f)), -8.0f, 7.0f));
  int best = first, level = (first * f + 4) >> 3;
  for (int side = -1; side <= 1; side += 2) {
    const int c = clamp(first + side, -8, 7);
    const int t = (c * f + 4) >> 3;
    if (abs(z - float(t)) < abs(z - float(level))) {
      best = c;
      level = t;
    }
  }
  return uint2(uint(best) & 0xfu, uint(level));
}

// The 4-bit code of `value` in a row of largest magnitude `maximum`, its
// simdgroup's 32 values one group: of the group's factor f
// (splash_kv_packed_simd_factor) shrunk by each of SplashKvSearchShrink and
// rounded, the one whose nearest levels leave the group the least squared
// error at the row's scale m / 127 (the first of a tie), and the value's
// nearest level of it. The store then refits the row's scale to the levels
// (splash_store_kv_slot), so a factor below f trades the extreme's clipping
// for finer steps; a reader reads the codes as any 4-bit group's.
inline SplashKvSearchedCode splash_kv_packed_search(float value, float maximum) {
  const float scale = maximum == 0.0f ? 0.0f : maximum / 127.0f;
  const int base = splash_kv_packed_simd_factor(value, maximum);
  const float z = scale == 0.0f ? 0.0f : value / scale;
  uint2 best = splash_kv_searched_nearest(z, base);
  int factor = base;
  float least = simd_sum((z - float(int(best.y))) * (z - float(int(best.y))));
  for (uint j = 1; j < 8; ++j) {
    const int f = int(rint(float(base) * SplashKvSearchShrink[j]));
    const uint2 t = splash_kv_searched_nearest(z, f);
    const float error = simd_sum((z - float(int(t.y))) * (z - float(int(t.y))));
    if (error < least) {
      least = error;
      best = t;
      factor = f;
    }
  }
  return {best.x, factor, int(best.y)};
}

// The levels of a word's four codes from nibble `first` (0 or 4), the low
// one first, in a group of factor `factor`.
inline char4 splash_kv_packed_levels(uint word, uint first, int factor) {
  return char4(splash_kv_packed_level(word >> (4 * first), factor), splash_kv_packed_level(word >> (4 * first + 4), factor),
               splash_kv_packed_level(word >> (4 * first + 8), factor),
               splash_kv_packed_level(word >> (4 * first + 12), factor));
}

// 16 bytes of one token's codes, 32 dimensions of one group of factor
// `factor`, as 32 levels at `target`.
inline void splash_kv_packed_expand_chunk(uint4 bytes, int factor, threadgroup char4 *target) {
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    target[2 * i] = splash_kv_packed_levels(bytes[i], 0, factor);
    target[2 * i + 1] = splash_kv_packed_levels(bytes[i], 4, factor);
  }
}

// One token's group of a tensor of `Bits` codes (token-major), chunk `chunk`
// of its head slab `slab` in a page (`bytes` its 16 bytes of codes), as 32
// levels at `target`.
template <uint HeadDim, uint Bits>
inline void splash_kv_expand_token_chunk(device const uchar *slab, uint chunk, uint4 bytes,
                                         threadgroup char4 *target) {
  const int factor = splash_kv_factors<HeadDim, Bits>(slab)[chunk * 32 / SplashKvCodeGroup];
  splash_kv_packed_expand_chunk(bytes, factor, target);
}

// A KV head's slab of keys of `Bits` codes in a page, codes [token]
// [HeadDim / 2] and factors [token][group], as
// int8 levels [token][HeadDim] in `tile`. Each of the first N x HeadDim / 32
// threads expands 16 bytes, 32 dimensions of one token.
template <uint HeadDim, uint Bits = 4>
inline void splash_kv_packed_expand_keys(device const uchar *keys, threadgroup char *tile, uint thread_index) {
  constexpr uint Chunks = SplashKvPageTokens * HeadDim / 32;
  if (thread_index >= Chunks)
    return;
  splash_kv_expand_token_chunk<HeadDim, Bits>(keys, thread_index,
                                              reinterpret_cast<device const uint4 *>(keys)[thread_index],
                                              reinterpret_cast<threadgroup char4 *>(tile) + 8 * thread_index);
}

// A KV head's slab of dimension-major values in a page, codes [HeadDim /
// 2][token] (a byte the dimensions 2j and 2j + 1 of one token) and factors
// [group][token], as int8 levels [HeadDim][token] in `tile`: the low codes
// of pair j's bytes become row 2j, the high ones row 2j + 1. Each of the
// first N x HeadDim / 32 threads expands 16 bytes, 16 tokens of one pair,
// whose factors are 16 contiguous bytes.
template <uint HeadDim>
inline void splash_kv_packed_expand_values(device const uchar *values, threadgroup char *tile, uint thread_index) {
  constexpr uint N = SplashKvPageTokens;
  constexpr uint Chunks = N * HeadDim / 32;
  static_assert(N % 16 == 0, "a chunk's 16 tokens are one pair's");
  if (thread_index >= Chunks)
    return;
  const uint4 bytes = reinterpret_cast<device const uint4 *>(values)[thread_index];
  const uint pair = thread_index * 16 / N, token = thread_index * 16 % N;
  const uint4 factor_words = *reinterpret_cast<device const uint4 *>(
      splash_kv_factors<HeadDim, 4>(values) + splash_kv_packed_factor_index<HeadDim, false>(token, 2 * pair));
  threadgroup char4 *low = reinterpret_cast<threadgroup char4 *>(tile + (2 * pair) * N + token);
  threadgroup char4 *high = reinterpret_cast<threadgroup char4 *>(tile + (2 * pair + 1) * N + token);
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const uint word = bytes[i];
    const char4 factors = as_type<char4>(factor_words[i]);
    // A byte's low nibble to `low`, its high one to `high`.
    const uint lows = word & 0x0f0f0f0fu, highs = (word >> 4) & 0x0f0f0f0fu;
    low[i] = char4(splash_kv_packed_level(lows, factors.x), splash_kv_packed_level(lows >> 8, factors.y),
                   splash_kv_packed_level(lows >> 16, factors.z), splash_kv_packed_level(lows >> 24, factors.w));
    high[i] = char4(splash_kv_packed_level(highs, factors.x), splash_kv_packed_level(highs >> 8, factors.y),
                    splash_kv_packed_level(highs >> 16, factors.z), splash_kv_packed_level(highs >> 24, factors.w));
  }
}
