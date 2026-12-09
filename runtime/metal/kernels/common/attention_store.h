#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/kv_paging.h"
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
// pages take the values' bits; NVFP4 pages each block of 16 dimensions'
// codes and scale (kv_nvfp4.h), a block the 16 lanes of half a simdgroup,
// whose early return is the threadgroup's, so every lane takes part; a
// rotated format's pages the rotated key and value (kv_rotation.h), each as
// INT8's codes or as 4- or 5-bit codes of INT8's scale and a factor per group
// of 32 dimensions (kv_packed.h), two neighbouring dimensions' low bits a
// byte, a 4-bit tensor's scale refit to its codes' levels. Slots are addressed inside the head's slab of the page: the page
// index functions at page zero and head zero, or a token's row of the
// format's bytes.

// The scratch of a row's scale reductions, by CacheElement: a maximum per
// simdgroup of the HeadDim threads for the keys and then the values, for
// INT8; BF16 has none, and NVFP4's reduce within a simdgroup.
#define SPLASH_STORE_MAXIMA_int8_t(HeadDim) threadgroup float maxima[2 * ((HeadDim) / 32)];
#define SPLASH_STORE_MAXIMA_bfloat(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvNvfp4(HeadDim) threadgroup float *maxima = nullptr;
// A rotated format's: INT8's, and then the rotation's HeadDim values
// (splash_store_rotation), through which its query heads rotate too
// (attention_qkv_prepare.h).
#define SPLASH_STORE_MAXIMA_ROTATED(HeadDim) threadgroup float maxima[2 * ((HeadDim) / 32) + (HeadDim)];
// A format with a 4-bit tensor's also the sums of its scale refits
// (splash_store_refits), four a simdgroup.
#define SPLASH_STORE_MAXIMA_REFITTED(HeadDim) threadgroup float maxima[6 * ((HeadDim) / 32) + (HeadDim)];
#define SPLASH_STORE_MAXIMA_SplashKvR8(HeadDim) SPLASH_STORE_MAXIMA_ROTATED(HeadDim)
#define SPLASH_STORE_MAXIMA_SplashKvRK8V4(HeadDim) SPLASH_STORE_MAXIMA_REFITTED(HeadDim)
#define SPLASH_STORE_MAXIMA_SplashKvRK5V4(HeadDim) SPLASH_STORE_MAXIMA_REFITTED(HeadDim)
#define SPLASH_STORE_MAXIMA_SplashKvR4(HeadDim) SPLASH_STORE_MAXIMA_REFITTED(HeadDim)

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
// row's scale, INT8's. A 4-bit tensor searches its groups' factors
// (splash_kv_packed_search) and refits its row's scale (splash_store_refits):
// `fit` takes the thread's value x level and level squared, whose sums over
// the row the caller stores as the scale in place of the returned one; other
// tensors' are zero.
template <uint Bits> constexpr bool splash_store_refits() { return Bits == 4; }

template <uint HeadDim, uint Bits>
inline float splash_store_rotated(device int8_t *codes, ulong index, uint, float value, float maximum, uint,
                                  thread float2 &fit) {
  fit = 0.0f;
  codes[index] = splash_store_code(value, maximum);
  return maximum == 0.0f ? 0.0f : maximum / 127.0f;
}

template <uint HeadDim, uint Bits>
inline float splash_store_rotated(device uchar *codes, ulong index, uint factor_index, float value, float maximum,
                                  uint dimension, thread float2 &fit) {
  const float scale = maximum == 0.0f ? 0.0f : maximum / 127.0f;
  fit = 0.0f;
  int factor;
  uint code;
  if constexpr (splash_store_refits<Bits>()) {
    const SplashKvSearchedCode searched = splash_kv_packed_search(value, maximum);
    factor = searched.factor;
    code = searched.code;
    fit = float2(value * float(searched.level), float(searched.level * searched.level));
  } else {
    factor = splash_kv_packed_simd_factor(value, maximum);
    code = splash_kv_packed_code<Bits>(value, factor, scale);
  }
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
  if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
    static_assert(ValuesTokenMajor, "NVFP4 pages hold token-major values");
    using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
    const SplashNvfp4Lane key_code = splash_nvfp4_quantize_lane(key);
    const SplashNvfp4Lane value_code = splash_nvfp4_quantize_lane(value);
    const uint key_pair = simd_shuffle_xor(key_code.code, 1), value_pair = simd_shuffle_xor(value_code.code, 1);
    const ulong data = ulong(page_token) * Bytes::TokenData + dimension / 2;
    if (dimension % 2 == 0) {
      slab.keys[data] = uchar(key_code.code | key_pair << 4);
      slab.values[data] = uchar(value_code.code | value_pair << 4);
    }
    if (dimension % SplashKvFormat<CacheElement>::ScaleBlock == 0) {
      const ulong scale = ulong(page_token) * Bytes::TokenScale + dimension / SplashKvFormat<CacheElement>::ScaleBlock;
      slab.key_scales[scale] = uchar(key_code.scale);
      slab.value_scales[scale] = uchar(value_code.scale);
    }
    return;
  } else if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
    using Planes = SplashKvPlanes<CacheElement>;
    // A plane of 4- or 5-bit codes holds two dimensions a byte.
    constexpr uint KeyValues = Planes::KeyBits < 8 ? 2 : 1, ValueValues = Planes::ValueBits < 8 ? 2 : 1;
    threadgroup float *rotation = splash_store_rotation<HeadDim>(maxima);
    const float rotated_key = splash_kv_rotate<HeadDim>(float(key), rotation, dimension);
    const float rotated_value = splash_kv_rotate<HeadDim>(float(value), rotation, dimension);
    const float2 maximum = splash_store_maxima<HeadDim>(rotated_key, rotated_value, maxima, simd_lane, simd_group);
    float2 key_fit, value_fit;
    float key_scale = splash_store_rotated<HeadDim, Planes::KeyBits>(
        slab.keys, splash_kv_key_index<KVHeads, HeadDim / KeyValues>(0, 0, page_token, dimension / KeyValues),
        splash_kv_packed_factor_index<HeadDim, true>(page_token, dimension), rotated_key, maximum.x, dimension,
        key_fit);
    float value_scale = splash_store_rotated<HeadDim, Planes::ValueBits>(
        slab.values,
        splash_kv_value_index<KVHeads, HeadDim / ValueValues, ValuesTokenMajor>(0, 0, page_token,
                                                                                dimension / ValueValues),
        splash_kv_packed_factor_index<HeadDim, ValuesTokenMajor>(page_token, dimension), rotated_value, maximum.y,
        dimension, value_fit);
    if constexpr (splash_store_refits<Planes::KeyBits>() || splash_store_refits<Planes::ValueBits>()) {
      // The refits' sums over the row: a simdgroup's, then the simdgroups'
      // (SPLASH_STORE_MAXIMA_REFITTED's floats past the rotation's).
      constexpr uint Groups = HeadDim / 32;
      threadgroup float *sums = maxima + 2 * Groups + HeadDim;
      const float4 own = float4(simd_sum(key_fit.x), simd_sum(key_fit.y), simd_sum(value_fit.x), simd_sum(value_fit.y));
      if (simd_lane == 0)
        for (uint i = 0; i < 4; ++i)
          sums[4 * simd_group + i] = own[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float4 total = 0.0f;
      for (uint group = 0; group < Groups; ++group)
        total += float4(sums[4 * group], sums[4 * group + 1], sums[4 * group + 2], sums[4 * group + 3]);
      if constexpr (splash_store_refits<Planes::KeyBits>())
        key_scale = total.y > 0.0f ? total.x / total.y : 0.0f;
      if constexpr (splash_store_refits<Planes::ValueBits>())
        value_scale = total.w > 0.0f ? total.z / total.w : 0.0f;
    }
    if (dimension == 0) {
      const ulong scale_index = splash_q8_scale_index<KVHeads>(0, 0, page_token);
      slab.key_scales[scale_index] = key_scale;
      slab.value_scales[scale_index] = value_scale;
    }
  } else {
    static_assert(splash_kv_element_per_dimension<CacheElement>(), "a format of one element a dimension");
    const ulong key_index = splash_kv_key_index<KVHeads, HeadDim>(0, 0, page_token, dimension);
    const ulong value_index = splash_kv_value_index<KVHeads, HeadDim, ValuesTokenMajor>(0, 0, page_token, dimension);
    if constexpr (!SplashKvFormat<CacheElement>::TokenScales) {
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
