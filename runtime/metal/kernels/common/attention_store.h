#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/kv_q4.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/kv_rotation.h"
#include <metal_stdlib>

using namespace metal;

// One row's key and value of one KV head: a threadgroup of HeadDim threads, one per dimension. INT8 pages scale each
// row and head by its largest magnitude over 127.

// INT8's maxima, one per simdgroup for the keys, then the values; the other formats need none.
#define SPLASH_STORE_MAXIMA_int8_t(HeadDim) threadgroup float maxima[2 * ((HeadDim) / 32)];
#define SPLASH_STORE_MAXIMA_bfloat(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvNvfp4(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvQ4(HeadDim) threadgroup float *maxima = nullptr;
// INT8's, then the rotation's HeadDim values, then four sums of the scales' fits per simdgroup.
#define SPLASH_STORE_MAXIMA_ROTATED(HeadDim) threadgroup float maxima[6 * ((HeadDim) / 32) + (HeadDim)];
#define SPLASH_STORE_MAXIMA_SplashKvR8(HeadDim) SPLASH_STORE_MAXIMA_ROTATED(HeadDim)
#define SPLASH_STORE_MAXIMA_SplashKvRK8V4(HeadDim) SPLASH_STORE_MAXIMA_ROTATED(HeadDim)
#define SPLASH_STORE_MAXIMA_SplashKvR4(HeadDim) SPLASH_STORE_MAXIMA_ROTATED(HeadDim)

template <uint HeadDim> inline threadgroup float *splash_store_rotation(threadgroup float *maxima) {
  return maxima + 2 * (HeadDim / 32);
}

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

// A rotated head's value: an INT8 code, or a 4-bit one, whose group's 32 values a simdgroup holds. Returns {value x
// level, level squared} of a 4-bit code, whose sums over the row fit its scale to the levels.
template <uint HeadDim>
inline float2 splash_store_rotated(device int8_t *slab, ulong index, uint, float value, float maximum, uint) {
  slab[index] = splash_store_code(value, maximum);
  return 0.0f;
}
template <uint HeadDim>
inline float2 splash_store_rotated(device uchar *slab, ulong index, uint factor_index, float value, float maximum,
                                   uint dimension) {
  const SplashKvSearchedCode searched = splash_kv_search_code(value, maximum);
  const uint neighbour = simd_shuffle_xor(searched.code, 1);
  if (dimension % 2 == 0)
    slab[index] = uchar(searched.code | neighbour << 4);
  if (dimension % SplashKvCodeGroup == 0)
    splash_kv_factors<HeadDim>(slab)[factor_index] = char(searched.factor);
  return float2(value * float(searched.level), float(searched.level * searched.level));
}
template <bool Grouped> inline float splash_store_rotated_scale(float maximum, float2 fit) {
  if constexpr (Grouped)
    return fit.y > 0.0f ? fit.x / fit.y : 0.0f;
  else
    return maximum == 0.0f ? 0.0f : maximum / 127.0f;
}

// Returns the {key, value} fits of splash_store_rotated.
template <uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
__attribute__((always_inline)) inline float4 splash_store_rotated_codes(SplashKvPageTensors<CacheElement> slab,
                                                                        uint token, uint dimension, float key,
                                                                        float value, float2 maximum) {
  using Planes = SplashKvPlanes<CacheElement>;
  constexpr uint KeyPack = 8 / Planes::KeyBits, ValuePack = 8 / Planes::ValueBits;
  const uint group = dimension / SplashKvCodeGroup;
  const float2 key_fit = splash_store_rotated<HeadDim>(
      slab.keys, splash_kv_key_index<HeadDim / KeyPack>(token, dimension / KeyPack),
      splash_kv_factor_index<HeadDim, true>(token, group), key, maximum.x, dimension);
  const float2 value_fit = splash_store_rotated<HeadDim>(
      slab.values, splash_kv_value_index<HeadDim / ValuePack, ValuesTokenMajor>(token, dimension / ValuePack),
      splash_kv_factor_index<HeadDim, ValuesTokenMajor>(token, group), value, maximum.y, dimension);
  return float4(key_fit, value_fit);
}
template <typename CacheElement>
inline void splash_store_rotated_scales(SplashKvPageTensors<CacheElement> slab, uint token, float2 maximum,
                                        float4 fits) {
  slab.key_scales[token] = splash_store_rotated_scale<splash_kv_grouped<CacheElement, false>()>(maximum.x, fits.xy);
  slab.value_scales[token] = splash_store_rotated_scale<splash_kv_grouped<CacheElement, true>()>(maximum.y, fits.zw);
}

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
  } else if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
    constexpr uint Groups = HeadDim / 32;
    threadgroup float *rotation = splash_store_rotation<HeadDim>(maxima);
    const float turned_key = splash_kv_rotate<HeadDim>(float(key), rotation, dimension);
    const float turned_value = splash_kv_rotate<HeadDim>(float(value), rotation, dimension);
    const float2 maximum = splash_store_maxima<HeadDim>(turned_key, turned_value, maxima, simd_lane, simd_group);
    const float4 fits = splash_store_rotated_codes<HeadDim, CacheElement, ValuesTokenMajor>(
        slab, page_token, dimension, turned_key, turned_value, maximum);
    float4 total = 0.0f;
    if constexpr (splash_kv_grouped<CacheElement, false>() || splash_kv_grouped<CacheElement, true>()) {
      threadgroup float *sums = rotation + HeadDim;
      const float4 own = float4(simd_sum(fits.x), simd_sum(fits.y), simd_sum(fits.z), simd_sum(fits.w));
      if (simd_lane == 0)
        for (uint i = 0; i < 4; ++i)
          sums[4 * simd_group + i] = own[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint group = 0; group < Groups; ++group)
        total += float4(sums[4 * group], sums[4 * group + 1], sums[4 * group + 2], sums[4 * group + 3]);
    }
    if (dimension == 0)
      splash_store_rotated_scales<CacheElement>(slab, page_token, maximum, total);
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
