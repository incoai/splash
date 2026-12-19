#pragma once

#include "metal/abi/RelativeAttention.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/rms_inverse.h"

// The K/V relative attention stores (metal/abi/RelativeAttention.h): a row's
// convolved K and V heads, the key clipped and the value normalized (times the
// inverse RMS of the head, unweighted), each rounded to bf16, in the row's
// page slot as splash_store_kv_slot stores them: a rotated format's
// (kv_paging.h SplashKvPlanes) rotated heads as its codes
// (splash_store_rotated).

// The factor that clips a head whose squares sum to `squares` to an L2 norm
// of at most `clip`, in fp32 as the source's: min(1, clip / (|x| + epsilon)).
inline float relative_attention_clip(float squares, float clip) {
  return min(clip / (sqrt(squares) + SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON), 1.0f);
}

// A KV head's row of K and V at `element` of `keys` and `values`, by one
// simdgroup, lane l its dimensions l + 32 i, whose squares it adds a block of
// 32 at a time, block after block; and, for INT8 pages, the row's largest
// magnitude of each.
struct RelativeAttentionStored {
  static constexpr constant uint HeadDim = SPLASH_RELATIVE_ATTENTION_HEAD_DIM, Blocks = HeadDim / 32;
  // A whole INT8 page's value codes as a prompt chunk's store stages them, in
  // StagedBytes: a dimension's StagedStride apart, padded so that the rows of a
  // simdgroup's dimensions start in other banks.
  static constexpr constant uint StagedStride = SplashKvPageTokens + 4, StagedBytes = HeadDim * StagedStride;
  bfloat key[Blocks], value[Blocks];
  float2 largest;
};
template <typename CacheElement>
__attribute__((always_inline)) inline RelativeAttentionStored relative_attention_stored(
    device const bfloat *keys, device const bfloat *values, ulong element, uint lane) {
#pragma clang fp reassociate(off)
  constexpr uint Blocks = RelativeAttentionStored::Blocks;
  float key[Blocks], value[Blocks];
  float key_squares = 0.0f, value_squares = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    key[i] = float(keys[element + 32 * i + lane]);
    value[i] = float(values[element + 32 * i + lane]);
    key_squares += simd_sum(key[i] * key[i]);
    value_squares += simd_sum(value[i] * value[i]);
  }
  const float clip = relative_attention_clip(key_squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
  const float inverse = rsqrt(value_squares / RelativeAttentionStored::HeadDim + kRmsEpsilon);
  RelativeAttentionStored stored;
  stored.largest = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    stored.key[i] = bfloat(key[i] * clip);
    stored.value[i] = bfloat(value[i] * inverse);
    stored.largest = max(stored.largest, abs(float2(float(stored.key[i]), float(stored.value[i]))));
  }
  if constexpr (SplashKvFormat<CacheElement>::TokenScales && !SplashKvPlanes<CacheElement>::Rotated)
    stored.largest = float2(simd_max(stored.largest.x), simd_max(stored.largest.y));
  return stored;
}

// Stores such a row of a rotated format in slot `token` of page `page` of KV
// head `head`: its key and value rotated (splash_kv_simd_rotate, lane l
// dimensions l + 32 i), each plane's codes at the rotated row's largest
// magnitude, a 4-bit plane's group factors searched and its scale refit to
// its levels, as splash_store_kv_slot stores a rotated row
// (attention_store.h).
template <uint KvHeads, typename CacheElement>
__attribute__((always_inline)) inline void relative_attention_store_rotated(RelativeAttentionStored stored,
                                                                            SplashKvPageTensors<CacheElement> slab,
                                                                            uint token, uint lane) {
  using Planes = SplashKvPlanes<CacheElement>;
  constexpr uint D = RelativeAttentionStored::HeadDim, Blocks = RelativeAttentionStored::Blocks;
  // A plane of 4-bit codes holds two dimensions a byte.
  constexpr uint KeyValues = Planes::KeyBits < 8 ? 2 : 1, ValueValues = Planes::ValueBits < 8 ? 2 : 1;
  float key[Blocks], value[Blocks];
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    key[i] = float(stored.key[i]);
    value[i] = float(stored.value[i]);
  }
  splash_kv_simd_rotate<D, false>(key, lane);
  splash_kv_simd_rotate<D, false>(value, lane);
  float2 maximum = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i)
    maximum = max(maximum, float2(simd_max(abs(key[i])), simd_max(abs(value[i]))));
  float key_scale = 0.0f, value_scale = 0.0f;
  float4 fits = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    const uint dimension = 32 * i + lane;
    float2 key_fit, value_fit;
    key_scale = splash_store_rotated<D, Planes::KeyBits>(
        slab.keys, splash_kv_key_index<KvHeads, D / KeyValues>(0, 0, token, dimension / KeyValues),
        splash_kv_packed_factor_index<D, true>(token, dimension), key[i], maximum.x, dimension, key_fit);
    value_scale = splash_store_rotated<D, Planes::ValueBits>(
        slab.values, splash_kv_value_index<KvHeads, D / ValueValues>(0, 0, token, dimension / ValueValues),
        splash_kv_packed_factor_index<D, false>(token, dimension), value[i], maximum.y, dimension, value_fit);
    fits += float4(key_fit, value_fit);
  }
  // A 4-bit tensor's refit scale (splash_store_refits, attention_store.h):
  // the row's sums of value x level over level squared.
  if constexpr (splash_store_refits<Planes::KeyBits>() || splash_store_refits<Planes::ValueBits>()) {
    fits = float4(simd_sum(fits.x), simd_sum(fits.y), simd_sum(fits.z), simd_sum(fits.w));
    if constexpr (splash_store_refits<Planes::KeyBits>()) key_scale = fits.y > 0.0f ? fits.x / fits.y : 0.0f;
    if constexpr (splash_store_refits<Planes::ValueBits>()) value_scale = fits.w > 0.0f ? fits.z / fits.w : 0.0f;
  }
  if (lane == 0) {
    const ulong scale = splash_q8_scale_index<KvHeads>(0, 0, token);
    slab.key_scales[scale] = key_scale;
    slab.value_scales[scale] = value_scale;
  }
}

// Stores such a row in slot `token` of page `page` of KV head `head`, its
// values' codes where `value(dimension)` says.
template <uint KvHeads, typename CacheElement, class Value>
__attribute__((always_inline)) inline void relative_attention_store_row(
    RelativeAttentionStored stored, SplashKvPageTensors<CacheElement> slab, uint token, uint lane, Value value) {
  constexpr uint D = RelativeAttentionStored::HeadDim;
  static_assert(splash_kv_element_per_dimension<CacheElement>(), "relative attention stores one element a dimension");
#pragma unroll
  for (uint i = 0; i < RelativeAttentionStored::Blocks; ++i) {
    const uint dimension = 32 * i + lane;
    device CacheElement *key = slab.keys + splash_kv_key_index<KvHeads, D>(0, 0, token, dimension);
    if constexpr (SplashKvFormat<CacheElement>::TokenScales) {
      *key = splash_store_code(float(stored.key[i]), stored.largest.x);
      *value(dimension) = splash_store_code(float(stored.value[i]), stored.largest.y);
    } else {
      *key = stored.key[i];
      *value(dimension) = stored.value[i];
    }
  }
  if constexpr (SplashKvFormat<CacheElement>::TokenScales)
    if (lane == 0) {
      const ulong scale = splash_q8_scale_index<KvHeads>(0, 0, token);
      slab.key_scales[scale] = stored.largest.x == 0.0f ? 0.0f : stored.largest.x / 127.0f;
      slab.value_scales[scale] = stored.largest.y == 0.0f ? 0.0f : stored.largest.y / 127.0f;
    }
}
template <uint KvHeads, typename CacheElement>
__attribute__((always_inline)) inline void relative_attention_store_head(device const bfloat *keys,
                                                                         device const bfloat *values, ulong element,
                                                                         SplashKvPage page, SplashKvLayer kv, uint head,
                                                                         uint token, uint lane) {
  constexpr uint D = RelativeAttentionStored::HeadDim;
  const SplashKvPageTensors<CacheElement> slab = SplashKvAddressing<KvHeads, D, CacheElement>(kv, head).page(page);
  if constexpr (SplashKvPlanes<CacheElement>::Rotated) {
    relative_attention_store_rotated<KvHeads, CacheElement>(
        relative_attention_stored<CacheElement>(keys, values, element, lane), slab, token, lane);
  } else {
    relative_attention_store_row<KvHeads, CacheElement>(
        relative_attention_stored<CacheElement>(keys, values, element, lane), slab, token, lane,
        [&](uint dimension) __attribute__((always_inline)) {
          return slab.values + splash_kv_value_index<KvHeads, D>(0, 0, token, dimension);
        });
  }
}

// A prompt chunk's store: a threadgroup of eight simdgroups per (KV head, 32
// rows, sequence) of a dispatch's sequences (SplashAttentionParams), each four
// of the rows, of `keys` and `values` at its sequence's packed rows (KvHeads x
// 128 a row each), through its sequence's page table, before any part reads
// them. An INT8 threadgroup whose 32 rows fill one page whole stages the
// page's value codes in `staged` (RelativeAttentionStored::StagedBytes), to
// store each dimension's 32 as two 16-byte words.
template <uint KvHeads, typename CacheElement>
inline void relative_attention_store_phase(device const bfloat *keys, device const bfloat *values,
                                           device const SplashKvPage *page_table, device const SplashLaneRows *layout,
                                           constant SplashAttentionParams &params, threadgroup int8_t *staged,
                                           uint3 group, uint thread_index, uint lane, uint simd_group) {
  constexpr uint D = RelativeAttentionStored::HeadDim, N = SplashKvPageTokens, RowsPerSimdgroup = N / 8;
  constexpr uint Stride = RelativeAttentionStored::StagedStride;
  static_assert(Stride % 4 == 0 && (D - 1) * Stride + N <= RelativeAttentionStored::StagedBytes,
                "a dimension's staged codes start at a word, and every one lies in the staged bytes");
  // ops::RelativeAttention::addStore dispatches 2 x D threads: eight
  // simdgroups of the rows, and two threads a dimension of the staged page.
  static_assert(8 * 32 == 2 * D, "the store's eight simdgroups are two threads a dimension");
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  const uint head = group.x, base = group.y * N;
  if (head >= KvHeads || !splash_attention_rows_valid(params, sequence) || base >= rows.rows) return;
  const auto element = [&](uint row) __attribute__((always_inline)) {
    return (ulong(rows.first) + row) * (KvHeads * D) + head * D;
  };
  if constexpr (is_same_v<CacheElement, int8_t>)
    if ((sequence.committed_tokens + base) % N == 0 && base + N <= rows.rows) {
      const SplashKvPageTensors<int8_t> slab =
          SplashKvAddressing<KvHeads, D, int8_t>(params.kv, head).page(splash_store_page(page_table, sequence, base));
      for (uint r = 0; r < RowsPerSimdgroup; ++r) {
        const uint token = simd_group * RowsPerSimdgroup + r;
        relative_attention_store_row<KvHeads, int8_t>(
            relative_attention_stored<int8_t>(keys, values, element(base + token), lane), slab, token, lane,
            [&](uint dimension) __attribute__((always_inline)) { return staged + dimension * Stride + token; });
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint dimension = thread_index / 2, half_page = thread_index % 2 * (N / 2);
      threadgroup const uint *codes =
          reinterpret_cast<threadgroup const uint *>(staged + dimension * Stride + half_page);
      device int8_t *column = slab.values + splash_kv_value_index<KvHeads, D, false>(0, 0, half_page, dimension);
      *reinterpret_cast<device uint4 *>(column) = uint4(codes[0], codes[1], codes[2], codes[3]);
      return;
    }
  for (uint r = 0; r < RowsPerSimdgroup; ++r) {
    const uint row = base + simd_group * RowsPerSimdgroup + r;
    if (row >= rows.rows) break;
    relative_attention_store_head<KvHeads, CacheElement>(keys, values, element(row),
                                                         splash_store_page(page_table, sequence, row), params.kv, head,
                                                         (sequence.committed_tokens + row) % N, lane);
  }
}
