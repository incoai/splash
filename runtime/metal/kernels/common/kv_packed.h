#pragma once

#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// A rotated format's planes of 4-bit codes. A row takes INT8's scale, and each group of SplashKvCodeGroup dimensions an
// int8 factor of it: a code c in -8 .. 7 reads as the int8 level (c x factor + 4) >> 3, so that INT8's matmuls run on
// the levels. A head's slab holds the codes, two a byte with the lower dimension in the low nibble, then the factors:
// [token][group] beside token-major codes, [group][token] beside dimension-major ones.

template <uint HeadDim> inline device char *splash_kv_factors(device uchar *slab) {
  return reinterpret_cast<device char *>(slab + SplashKvPageTokens * HeadDim / 2);
}
template <uint HeadDim> inline device const char *splash_kv_factors(device const uchar *slab) {
  return reinterpret_cast<device const char *>(slab + SplashKvPageTokens * HeadDim / 2);
}
template <uint HeadDim, bool TokenMajor> inline uint splash_kv_factor_index(uint token, uint group) {
  return TokenMajor ? token * (HeadDim / SplashKvCodeGroup) + group : group * SplashKvPageTokens + token;
}

inline char splash_kv_packed_level(uint code, int factor) {
  return char(((int(code << 28) >> 28) * factor + 4) >> 3);
}

struct SplashKvSearchedCode {
  uint code;
  int factor;
  int level;
};

constant float SplashKvSearchShrink[8] = {1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f, 0.82f, 0.79f};

// The {code, level} nearest z, a value over its row's scale. The levels' rounding can make a neighbour of rint's code
// nearer.
inline uint2 splash_kv_nearest_code(float z, int factor) {
  const int first = factor == 0 ? 0 : int(clamp(rint(z * 8.0f / float(factor)), -8.0f, 7.0f));
  int best = first, level = (first * factor + 4) >> 3;
  for (int side = -1; side <= 1; side += 2) {
    const int c = clamp(first + side, -8, 7);
    const int t = (c * factor + 4) >> 3;
    if (abs(z - float(t)) < abs(z - float(level))) {
      best = c;
      level = t;
    }
  }
  return uint2(uint(best) & 0xfu, uint(level));
}

// A simdgroup's 32 values are one group. The plain factor gives the value of largest magnitude the code -8; of it and
// smaller ones, which clip that value but step finer, the search takes the one of least squared error.
inline SplashKvSearchedCode splash_kv_search_code(float value, float maximum) {
  static_assert(SplashKvCodeGroup == 32, "a group is a simdgroup's");
  const float magnitude = simd_max(abs(value));
  const float extreme = simd_max(abs(value) == magnitude ? value : -INFINITY);
  const int base = maximum == 0.0f ? 0 : int(rint(-127.0f * extreme / maximum));
  const float scale = maximum == 0.0f ? 0.0f : maximum / 127.0f;
  const float z = scale == 0.0f ? 0.0f : value / scale;
  uint2 best = splash_kv_nearest_code(z, base);
  int factor = base;
  float least = simd_sum((z - float(int(best.y))) * (z - float(int(best.y))));
  for (uint j = 1; j < 8; ++j) {
    const int f = int(rint(float(base) * SplashKvSearchShrink[j]));
    const uint2 t = splash_kv_nearest_code(z, f);
    const float error = simd_sum((z - float(int(t.y))) * (z - float(int(t.y))));
    if (error < least) {
      least = error;
      best = t;
      factor = f;
    }
  }
  return {best.x, factor, int(best.y)};
}

// 32 dimensions of one token, the token-major slab's chunk `chunk`, whose codes are `bytes`.
template <uint HeadDim>
inline void splash_kv_expand_token_chunk(device const uchar *slab, uint chunk, uint4 bytes,
                                         threadgroup char4 *target) {
  static_assert(SplashKvCodeGroup == 32, "a chunk is a group");
  const int factor = splash_kv_factors<HeadDim>(slab)[chunk];
#pragma unroll
  for (uint i = 0; i < 8; ++i) {
    const uint word = bytes[i / 2] >> (16 * (i % 2));
    target[i] = char4(splash_kv_packed_level(word, factor), splash_kv_packed_level(word >> 4, factor),
                      splash_kv_packed_level(word >> 8, factor), splash_kv_packed_level(word >> 12, factor));
  }
}

// A page's token-major slab as levels [token][dimension], a chunk a thread.
template <uint HeadDim>
inline void splash_kv_expand_keys(device const uchar *keys, threadgroup int8_t *levels, uint thread_index) {
  if (thread_index >= SplashKvPageTokens * HeadDim / 32)
    return;
  splash_kv_expand_token_chunk<HeadDim>(keys, thread_index, reinterpret_cast<device const uint4 *>(keys)[thread_index],
                                        reinterpret_cast<threadgroup char4 *>(levels) + 8 * thread_index);
}

// A page's dimension-major slab as levels [dimension][token]: a thread takes 16 tokens of one pair of dimensions.
template <uint HeadDim>
inline void splash_kv_expand_values(device const uchar *values, threadgroup int8_t *levels, uint thread_index) {
  constexpr uint N = SplashKvPageTokens;
  static_assert(N % 16 == 0, "a chunk's 16 tokens are one pair's");
  if (thread_index >= N * HeadDim / 32)
    return;
  const uint4 bytes = reinterpret_cast<device const uint4 *>(values)[thread_index];
  const uint pair = thread_index * 16 / N, token = thread_index * 16 % N;
  const uint4 factor_words = *reinterpret_cast<device const uint4 *>(
      splash_kv_factors<HeadDim>(values) + splash_kv_factor_index<HeadDim, false>(token, 2 * pair / SplashKvCodeGroup));
  threadgroup char4 *low = reinterpret_cast<threadgroup char4 *>(levels + (2 * pair) * N + token);
  threadgroup char4 *high = reinterpret_cast<threadgroup char4 *>(levels + (2 * pair + 1) * N + token);
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const char4 factors = as_type<char4>(factor_words[i]);
    const uint lows = bytes[i], highs = bytes[i] >> 4;
    low[i] = char4(splash_kv_packed_level(lows, factors.x), splash_kv_packed_level(lows >> 8, factors.y),
                   splash_kv_packed_level(lows >> 16, factors.z), splash_kv_packed_level(lows >> 24, factors.w));
    high[i] = char4(splash_kv_packed_level(highs, factors.x), splash_kv_packed_level(highs >> 8, factors.y),
                    splash_kv_packed_level(highs >> 16, factors.z), splash_kv_packed_level(highs >> 24, factors.w));
  }
}

// What a page's matmul reads: the plane in place, or the levels it is expanded into.
template <bool Expanded, class Plane> inline auto splash_kv_operand(Plane plane, threadgroup int8_t *levels) {
  if constexpr (Expanded)
    return levels;
  else
    return plane;
}
