#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/kv_q4.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// One row's key and value of one KV head: a threadgroup of HeadDim threads, one per dimension. INT8 pages scale each
// row and head by its largest magnitude over 127.

// INT8's maxima, one per simdgroup for the keys, then the values; the other formats need none.
#define SPLASH_STORE_MAXIMA_int8_t(HeadDim) threadgroup float maxima[2 * ((HeadDim) / 32)];
#define SPLASH_STORE_MAXIMA_bfloat(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvNvfp4(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvQ4(HeadDim) threadgroup float *maxima = nullptr;

template <uint HeadDim>
inline float2 splash_store_maxima(float key, float value, threadgroup float *maxima, uint simd_lane,
                                  uint simd_group) {
  constexpr uint Groups = HeadDim / 32;
  const float key_maximum = simd_max(abs(key)), value_maximum = simd_max(abs(value));
  if (simd_lane == 0) {
    maxima[simd_group] = key_maximum;
    maxima[Groups + simd_group] = value_maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 maximum = 0.0f;
#pragma unroll
  for (uint group = 0; group < Groups; ++group)
    maximum = max(maximum, float2(maxima[group], maxima[Groups + group]));
  return maximum;
}

inline char splash_store_code(float value, float maximum) {
  return maximum == 0.0f ? char(0) : char(clamp(int(rint(value * 127.0f / maximum)), -127, 127));
}

// Keep `(value * 127.0f) / maximum` un-reassociated in multi-element simdgroup
// stores so LICM cannot hoist `127.0f * (1.0f / maximum)` differently from a
// single-element store.
inline char splash_store_code_simd(float value, float maximum) {
#pragma clang fp reassociate(off)
  return maximum == 0.0f ? char(0) : char(clamp(int(rint(value * 127.0f / maximum)), -127, 127));
}

// Compile-time unroll over [I, N) so every array index is a constant expression
// and Metal SROA keeps per-lane block registers out of private stack allocas.
template <uint I, uint N, class Fn>
__attribute__((always_inline)) inline void splash_store_unroll(Fn fn) {
  if constexpr (I < N) {
    fn(I);
    splash_store_unroll<I + 1, N>(fn);
  }
}

// The page entry of a sequence's row, which a store reads before its row's
// values are ready: the slot's place follows the parameters alone.
inline SplashKvPage splash_store_page(device const SplashKvPage *page_table, constant SplashAttentionSequence &sequence,
                                      uint row) {
  return page_table[(sequence.committed_tokens + row) / SplashKvPageTokens];
}

template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
__attribute__((always_inline)) inline void splash_store_kv_slot(
    SplashKvPage page, constant SplashAttentionSequence &sequence, SplashKvLayer kv, threadgroup float *maxima,
    uint head, uint row, bfloat key, bfloat value, uint dimension, uint simd_lane, uint simd_group) {
  const SplashKvPageTensors<CacheElement> slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(kv, head).page(page);
  const uint page_token = (sequence.committed_tokens + row) % SplashKvPageTokens;
  using Format = SplashKvFormat<CacheElement>;
  if constexpr (Format::ScaleBlock) {
    static_assert(Format::DataBits == 4, "a byte holds a pair of codes");
    static_assert(ValuesTokenMajor == is_same<CacheElement, SplashKvNvfp4>::value, "packed value order");
    const auto quantize = [](bfloat x) {
      if constexpr (is_same<CacheElement, SplashKvQ4>::value) return splash_q4_quantize_lane(x);
      else return splash_nvfp4_quantize_lane(x);
    };
    const auto k = quantize(key), v = quantize(value);
    const uint key_pair = simd_shuffle_xor(k.code, 1), value_pair = simd_shuffle_xor(v.code, 1);
    if (dimension % 2 == 0) {
      const ulong ki = splash_kv_key_index<HeadDim / 2>(page_token, dimension / 2);
      const ulong vi = splash_kv_value_index<HeadDim / 2, ValuesTokenMajor>(page_token, dimension / 2);
      slab.keys[ki] = uchar(k.code | key_pair << 4);
      slab.values[vi] = uchar(v.code | value_pair << 4);
    }
    if (dimension % Format::ScaleBlock == 0) {
      const uint scale = page_token * (HeadDim / Format::ScaleBlock) + dimension / Format::ScaleBlock;
      using Scale = typename Format::Scale;
      slab.key_scales[scale] = Scale(k.scale);
      slab.value_scales[scale] = Scale(v.scale);
    }
  } else {
    static_assert(splash_kv_element_per_dimension<CacheElement>(), "a format of one element a dimension");
    constexpr bool InBlocks = splash_kv_in_blocks<CacheElement, ValuesTokenMajor>();
    const ulong key_index = splash_kv_key_index<HeadDim, InBlocks>(page_token, dimension);
    const ulong value_index = splash_kv_value_index<HeadDim, ValuesTokenMajor, InBlocks>(page_token, dimension);
    if constexpr (!SplashKvFormat<CacheElement>::TokenScales) {
      slab.keys[key_index] = key;
      slab.values[value_index] = value;
    } else {
      const float2 maximum = splash_store_maxima<HeadDim>(float(key), float(value), maxima, simd_lane, simd_group);
      slab.keys[key_index] = splash_store_code(float(key), maximum.x);
      slab.values[value_index] = splash_store_code(float(value), maximum.y);
      if (dimension == 0) {
        slab.key_scales[page_token] = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f;
        slab.value_scales[page_token] = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
      }
    }
  }
}

// Barrier-free 1-simdgroup-per-head store of one row's key and value of one KV
// head into its page slot: each lane holds the Blocks = HeadDim / 32 dimensions
// `g * 32 + simd_lane` (0 <= g < Blocks), with zero threadgroup memory, zero
// barriers, and zero private stack allocas. Produces identical bytes to
// splash_store_kv_slot for BF16, INT8, NVFP4, and Q4.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
__attribute__((always_inline)) inline void splash_store_kv_slot_simd(
    SplashKvPage page, constant SplashAttentionSequence &sequence, SplashKvLayer kv,
    uint head, uint row, const thread bfloat (&keys)[HeadDim / 32], const thread bfloat (&values)[HeadDim / 32],
    uint simd_lane) {
  static_assert(HeadDim % 32 == 0, "head dimension fills whole simdgroups");
  constexpr uint Blocks = HeadDim / 32;
  const SplashKvPageTensors<CacheElement> slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(kv, head).page(page);
  const uint page_token = (sequence.committed_tokens + row) % SplashKvPageTokens;
  using Format = SplashKvFormat<CacheElement>;
  if constexpr (Format::ScaleBlock) {
    static_assert(Format::DataBits == 4, "a byte holds a pair of codes");
    static_assert(ValuesTokenMajor == is_same<CacheElement, SplashKvNvfp4>::value, "packed value order");
    static_assert(Format::ScaleBlock == 16 || Format::ScaleBlock == 32, "scale blocks divide a simdgroup");
    using Scale = typename Format::Scale;
    splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
      const uint dimension = g * 32 + simd_lane;
      const auto quantize = [](bfloat x) __attribute__((always_inline)) {
        if constexpr (is_same<CacheElement, SplashKvQ4>::value) return splash_q4_quantize_lane(x);
        else return splash_nvfp4_quantize_lane(x);
      };
      const auto k = quantize(keys[g]), v = quantize(values[g]);
      const uint key_pair = simd_shuffle_xor(k.code, 1);
      const uint value_pair = simd_shuffle_xor(v.code, 1);
      if ((simd_lane & 1u) == 0u) {
        const ulong ki = splash_kv_key_index<HeadDim / 2>(page_token, dimension / 2);
        const ulong vi = splash_kv_value_index<HeadDim / 2, ValuesTokenMajor>(page_token, dimension / 2);
        slab.keys[ki] = uchar(k.code | (key_pair << 4));
        slab.values[vi] = uchar(v.code | (value_pair << 4));
      }
      if ((simd_lane & (Format::ScaleBlock - 1u)) == 0u) {
        const uint scale = page_token * (HeadDim / Format::ScaleBlock) + dimension / Format::ScaleBlock;
        slab.key_scales[scale] = Scale(k.scale);
        slab.value_scales[scale] = Scale(v.scale);
      }
    });
    return;
  } else {
    static_assert(splash_kv_element_per_dimension<CacheElement>(), "a format of one element a dimension");
    constexpr bool InBlocks = splash_kv_in_blocks<CacheElement, ValuesTokenMajor>();
    if constexpr (!Format::TokenScales) {
      splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
        const uint dimension = g * 32 + simd_lane;
        slab.keys[splash_kv_key_index<HeadDim, InBlocks>(page_token, dimension)] = keys[g];
        slab.values[splash_kv_value_index<HeadDim, ValuesTokenMajor, InBlocks>(page_token, dimension)] = values[g];
      });
    } else {
      float key_maximum = 0.0f, value_maximum = 0.0f;
      splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
        key_maximum = max(key_maximum, abs(float(keys[g])));
        value_maximum = max(value_maximum, abs(float(values[g])));
      });
      key_maximum = simd_max(key_maximum);
      value_maximum = simd_max(value_maximum);
      if (key_maximum == 0.0f) {
        splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
          const uint dimension = g * 32 + simd_lane;
          slab.keys[splash_kv_key_index<HeadDim, InBlocks>(page_token, dimension)] = char(0);
        });
      } else {
        splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
          const uint dimension = g * 32 + simd_lane;
          slab.keys[splash_kv_key_index<HeadDim, InBlocks>(page_token, dimension)] =
              splash_store_code_simd(float(keys[g]), key_maximum);
        });
      }
      if (value_maximum == 0.0f) {
        splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
          const uint dimension = g * 32 + simd_lane;
          slab.values[splash_kv_value_index<HeadDim, ValuesTokenMajor, InBlocks>(page_token, dimension)] = char(0);
        });
      } else {
        splash_store_unroll<0, Blocks>([&](uint g) __attribute__((always_inline)) {
          const uint dimension = g * 32 + simd_lane;
          slab.values[splash_kv_value_index<HeadDim, ValuesTokenMajor, InBlocks>(page_token, dimension)] =
              splash_store_code_simd(float(values[g]), value_maximum);
        });
      }
      if (simd_lane == 0) {
        slab.key_scales[page_token] = key_maximum == 0.0f ? 0.0f : key_maximum / 127.0f;
        slab.value_scales[page_token] = value_maximum == 0.0f ? 0.0f : value_maximum / 127.0f;
      }
    }
  }
}
