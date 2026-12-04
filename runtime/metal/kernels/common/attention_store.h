#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/kv_rotation.h"
#include <metal_stdlib>

using namespace metal;

// Writes one row's key and value of one KV head into the row's page slot,
// through the slot's page entry (splash_store_page): a threadgroup of HeadDim
// threads, each one dimension of both. The slot is the row's own, at the
// sequence's committed tokens plus the row: a decode step
// writes all its rows, a lane's at the slots of their rows of its block; its
// commit moves the accepted path's rows to the slots of their depths
// (splash_path_commit_phase, kv_path_commit.metal), and the rows past
// them stay unreachable until the next command starting at the same logical
// position overwrites them. INT8 pages take a scale per row and head, the
// largest magnitude of the head's values over 127, and codes of the values
// over it rounded to nearest within +-127 (all zero for a zero row); BF16
// pages take the values' bits; the rotated formats' pages take the rotated
// key and value (kv_rotation.h), each as INT8's codes or as 4-bit codes of
// INT8's scale and a factor per group of 32 dimensions (kv_packed.h), two
// neighbouring dimensions a byte.
// Slots are addressed inside the head's slab of the page: the page index
// functions at page zero and head zero.

// The scratch of a row's scale reductions, by CacheElement: a maximum per
// simdgroup of the HeadDim threads for the keys and then the values, for
// INT8; those and then the rotation's HeadDim values, for a rotated format;
// BF16 has none. A rotated format's query heads rotate through the same
// scratch (attention_qkv_prepare.h).
template <typename CacheElement, uint HeadDim> struct SplashStoreScratch {
  static constexpr constant uint Floats = SplashKvFormat<CacheElement>::Quantized
                                              ? 2 * (HeadDim / 32) + (SplashKvFormat<CacheElement>::Rotated ? HeadDim : 0)
                                              : 0;
};
#define SPLASH_STORE_MAXIMA(CacheElement, HeadDim)                                                          \
  threadgroup float store_scratch[SplashStoreScratch<CacheElement, HeadDim>::Floats ?                       \
                                  SplashStoreScratch<CacheElement, HeadDim>::Floats : 1];                   \
  threadgroup float *maxima = SplashStoreScratch<CacheElement, HeadDim>::Floats ? store_scratch : nullptr;

// Where a rotated format's scratch holds the rotation's values.
template <uint HeadDim> inline threadgroup float *splash_store_rotation(threadgroup float *maxima) {
  return maxima + 2 * (HeadDim / 32);
}

// The largest magnitude of each of the threadgroup's two values, keys' first
// in `maxima`, values' after them: every thread's, through a maximum per
// simdgroup and then over the simdgroups'. A maximum is exact, so its order
// is any.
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

// The INT8 code of `value` at a row's largest magnitude `maximum`.
inline char splash_store_code(float value, float maximum) {
  return maximum == 0.0f ? char(0) : char(clamp(int(rint(value * 127.0f / maximum)), -127, 127));
}

// A rotated tensor's value at `index` of its head's slab `codes`, of a row
// whose largest magnitude is `maximum`: an INT8 code, or a code of `Bits`
// of its group's factor (kv_packed.h), whose low four bits the even thread of
// each pair of dimensions writes as one byte with its neighbour's, and the
// group's first thread the factor at `factor_index` of the slab's factors
// and a 5-bit group's word of fifth bits at the same place of its words (a
// simdgroup is one group, its lane a dimension's place in it). Returns the
// row's scale, INT8's.
template <uint HeadDim, uint Bits>
inline float splash_store_rotated(device int8_t *codes, ulong index, uint, float value, float maximum, uint) {
  codes[index] = splash_store_code(value, maximum);
  return maximum == 0.0f ? 0.0f : maximum / 127.0f;
}

template <uint HeadDim, uint Bits>
inline float splash_store_rotated(device uchar *codes, ulong index, uint factor_index, float value, float maximum,
                                  uint dimension) {
  const float scale = maximum == 0.0f ? 0.0f : maximum / 127.0f;
  const int factor = splash_kv_packed_simd_factor(value, maximum);
  const uint code = splash_kv_packed_code<Bits>(value, factor, scale);
  const uint neighbour = simd_shuffle_xor(code, 1);
  if (!(dimension & 1))
    codes[index] = uchar((code & 0xfu) | (neighbour & 0xfu) << 4);
  uint fifth = 0;
  if constexpr (Bits == 5)
    fifth = uint(static_cast<simd_vote::vote_t>(simd_ballot(bool(code & 0x10u))));
  if (dimension % SplashKvCodeGroup == 0) {
    splash_kv_factors<HeadDim, Bits>(codes)[factor_index] = char(factor);
    if constexpr (Bits == 5)
      splash_kv_q5_highs<HeadDim>(codes)[factor_index] = fifth;
  }
  return scale;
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
  if constexpr (SplashKvFormat<CacheElement>::Rotated) {
    using Format = SplashKvFormat<CacheElement>;
    threadgroup float *rotation = splash_store_rotation<HeadDim>(maxima);
    const float rotated_key = splash_kv_rotate<HeadDim>(float(key), rotation, dimension);
    const float rotated_value = splash_kv_rotate<HeadDim>(float(value), rotation, dimension);
    const float2 maximum = splash_store_maxima<HeadDim>(rotated_key, rotated_value, maxima, simd_lane, simd_group);
    const float key_scale = splash_store_rotated<HeadDim, Format::KeyBits>(
        slab.keys,
        splash_kv_key_index<KVHeads, HeadDim / Format::KeyValues>(0, 0, page_token, dimension / Format::KeyValues),
        splash_kv_packed_factor_index<HeadDim, true>(page_token, dimension), rotated_key, maximum.x, dimension);
    const float value_scale = splash_store_rotated<HeadDim, Format::ValueBits>(
        slab.values,
        splash_kv_value_index<KVHeads, HeadDim / Format::ValueValues, ValuesTokenMajor>(
            0, 0, page_token, dimension / Format::ValueValues),
        splash_kv_packed_factor_index<HeadDim, ValuesTokenMajor>(page_token, dimension), rotated_value, maximum.y,
        dimension);
    if (dimension == 0) {
      const ulong scale_index = splash_q8_scale_index<KVHeads>(0, 0, page_token);
      slab.key_scales[scale_index] = key_scale;
      slab.value_scales[scale_index] = value_scale;
    }
  } else {
    const ulong key_index = splash_kv_key_index<KVHeads, HeadDim>(0, 0, page_token, dimension);
    const ulong value_index = splash_kv_value_index<KVHeads, HeadDim, ValuesTokenMajor>(0, 0, page_token, dimension);
    if constexpr (is_same<CacheElement, bfloat>::value) {
      slab.keys[key_index] = key;
      slab.values[value_index] = value;
    } else {
      const float2 maximum = splash_store_maxima<HeadDim>(float(key), float(value), maxima, simd_lane, simd_group);
      slab.keys[key_index] = splash_store_code(float(key), maximum.x);
      slab.values[value_index] = splash_store_code(float(value), maximum.y);
      if (dimension == 0) {
        const ulong scale_index = splash_q8_scale_index<KVHeads>(0, 0, page_token);
        slab.key_scales[scale_index] = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f;
        slab.value_scales[scale_index] = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
      }
    }
  }
}
