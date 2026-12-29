#pragma once

#include "metal/kernels/common/paged_attention_tile.h"
#include "metal/kernels/common/sgmatrix.h"

// Handles one INT8 or BF16 history split for groups of eight query heads, each with 128 dimensions. Eight simdgroups
// each process eight fused rows and keep queries, scores, weights, and running output in registers; they use no shared
// memory or barriers. Products are transposed: scores = K Q' and output = V P'. Each lane loads adjacent pairs from an
// 8 x 8 page block; dimension n maps to 32(n / 2) + 2b + n % 2, and token n maps to 8(n / 2) + 2t + n % 2. INT8 loads
// four values as FP16, multiplies in FP16, and accumulates in fp32. Query scaling keeps magnitudes at most 2; `gain`
// keeps the page maximum at most 2^15 and rescales the running output when a later page needs a lower gain. On M4 Pro,
// random INT8 pages (32K tokens, 1,024 rows) differ from fp64 by 4.9e-4 of output norm; a layer takes 79.5 ms. BF16
// uses stored queries, keys, and values and BF16 weights, with no scales. For BF16, one row takes .23 ms and three take
// .52 ms; 1,024-row prefill matches the tile.

// Four values of a page as the products take them.
inline half4 splash_lanes_load(device const int8_t *values) {
  return half4(*reinterpret_cast<device const rgba8snorm<half4> *>(values));
}
inline bfloat4 splash_lanes_load(device const bfloat *values) {
  return *reinterpret_cast<device const bfloat4 *>(values);
}

// Lanes holding the same column pair differ in lane-map bits 1, 2, and 4.
template <class T> inline T splash_lanes_max(T value) {
  value = max(value, simd_shuffle_xor(value, 2));
  value = max(value, simd_shuffle_xor(value, 4));
  return max(value, simd_shuffle_xor(value, 16));
}
inline float2 splash_lanes_sum(float2 value) {
  value += simd_shuffle_xor(value, 2);
  value += simd_shuffle_xor(value, 4);
  return value + simd_shuffle_xor(value, 16);
}

// Whether this geometry uses the lane-based split.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim, typename CacheElement, bool Int8Queries>
constexpr bool splash_attention_in_lanes() {
  return (is_same<CacheElement, int8_t>::value || is_same<CacheElement, bfloat>::value) && !Int8Queries &&
         HeadDim == 128 && QueryHeadsPerKVHead % 8 == 0 && RowsPerTile * QueryHeadsPerKVHead == 64;
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim, uint Window, typename CacheElement>
inline void splash_paged_attention_lanes(
    device const bfloat *queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    uint committed_tokens, uint active_rows, uint splits, uint split, uint shared_pages, device float *partials,
    device float *statistics, ulong slot, SplashAttentionTree tree, uint thread_index) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead, N = SplashKvPageTokens, D = HeadDim, Rows = 8;
  constexpr bool Codes = is_same<CacheElement, int8_t>::value;
  using Operand = conditional_t<Codes, half, bfloat>;
  static_assert(M == 64 && N == 32 && D == 128 && QueryHeadsPerKVHead % Rows == 0, "eight simdgroups of eight rows");
  const sgmatrix::Lane at = sgmatrix::lane_map(thread_index % 32);
  const ushort row = thread_index / 32 * Rows + at.fn;
  const uint query_row = row / QueryHeadsPerKVHead;
  if (query_row >= active_rows)
    return;
  const bool in_tree = tree.rows != nullptr;
  const uint visible_tokens = committed_tokens + active_rows, pages = splash_attention_pages(visible_tokens);
  uint first_page = shared_pages;
  if constexpr (Window != 0)
    first_page = splash_attention_first_page<Window>(
        splash_attention_window_position(in_tree, tree.anchor, committed_tokens));
  const uint per_split = splash_attention_pages_per_split(pages - first_page, splits);
  const uint page_begin = first_page + split * per_split;
  if (page_begin >= pages)
    return;
  const uint page_end = min(pages, page_begin + per_split);

  // Tokens visible to this query row: [start, causal_end), excluding tree rows outside its path.
  uint ancestors = 0, depth = 0;
  if (in_tree) {
    const SplashTreeRow place = tree.rows[query_row];
    ancestors = place.ancestors;
    depth = place.depth;
  }
  const uint causal_end = committed_tokens + query_row + 1;
  const uint start = splash_attention_window_start<Window>(in_tree ? tree.anchor + depth : causal_end - 1);
  const SplashAttentionWholePages whole =
      splash_attention_whole_pages<Window>(committed_tokens, active_rows, in_tree, tree.anchor);

  // Query elements for both rows, at dimension `at.fm` of each block.
  vec<Operand, 2> query[16];
  float2 score_scale = splash_attention_scale<HeadDim>();
  if constexpr (!Codes) {
    device const bfloat *first = queries + uint(row) * D + at.fm / 2 * 32 + at.fm % 2;
#pragma unroll
    for (ushort b = 0; b < 16; ++b) query[b] = bfloat2(first[2 * b], first[2 * b + D]);
  } else {
    device const bfloat *first = queries + uint(row) * D + at.fm / 2 * 32 + at.fm % 2;
    float2 value[16], largest = 0.0f;
#pragma unroll
    for (ushort b = 0; b < 16; ++b) {
      value[b] = float2(first[2 * b], first[2 * b + D]);
      largest = max(largest, abs(value[b]));
    }
    largest = splash_lanes_max(largest);
    // Power of two from the row maximum's exponent bits, or 1 for a zero row. Clamp to 2^-100 so its inverse fits in
    // float.
    const float2 power = select(max(as_type<float2>(as_type<uint2>(largest) & 0x7f800000u), 0x1p-100f), float2(1.0f),
                                largest == 0.0f);
    const float2 inverse = 1.0f / power;
#pragma unroll
    for (ushort b = 0; b < 16; ++b) query[b] = half2(value[b] * inverse);
    score_scale = score_scale * 127.0f * power;
  }
  float2 running[16];
#pragma unroll
  for (ushort e = 0; e < 16; ++e) running[e] = 0.0f;
  // Each lane's running sum of weights for its tokens.
  float2 row_max = -INFINITY, row_sum = 0.0f;
  float gain = 0.0f;
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  const ushort token0 = at.fm / 2 * 8 + at.fm % 2;

  for (uint page = page_begin; page < page_end; ++page) {
    const SplashKvPageTensors<CacheElement> tensors = addressing.page(page_table[page]);
    const bool sees_all = page >= whole.begin && page < whole.end;
    bool4 seen = true;
    if (!sees_all) {
      const uint4 token = page * N + token0 + uint4(0, 2, 4, 6);
      seen = token >= start && token < causal_end;
      if (in_tree)
        seen = seen && (token < tree.anchor || ((uint4(ancestors) >> min(token - tree.anchor, 31u)) & 1u) != 0u);
    }
    float2 score[4], top = -INFINITY;
    float4 value_scale = 1.0f;
#pragma unroll
    for (ushort t = 0; t < 4; ++t) {
      const ushort token = token0 + 2 * t;
      device const CacheElement *keys = tensors.keys + uint(token) * D + at.fn / 2 * 32;
      float2 sums = 0.0f;
#pragma unroll
      for (ushort j = 0; j < 8; ++j) {
        const vec<Operand, 4> key = splash_lanes_load(keys + 4 * j);
        sgmatrix::mma_acc<Operand>(sums, key.xy, query[2 * j]);
        sgmatrix::mma_acc<Operand>(sums, key.zw, query[2 * j + 1]);
      }
      if constexpr (Codes) {
        score[t] = sums * (tensors.key_scales[token] * score_scale);
        // An unseen token may belong to a page returned by another chat; its value scale is zero.
        value_scale[t] = seen[t] ? tensors.value_scales[token] : 0.0f;
      } else {
        score[t] = sums * score_scale;
      }
      if (seen[t]) top = max(top, score[t]);
    }
    float largest = 1.0f;
    if constexpr (Codes) {
      const float3 most = splash_lanes_max(
          float3(top, max(max(value_scale.x, value_scale.y), max(value_scale.z, value_scale.w))));
      top = most.xy;
      largest = most.z;
    } else {
      top = splash_lanes_max(top);
      gain = 1.0f;
    }
    const float2 next = max(row_max, top);
    if (Codes && (largest * gain > 0x1p15f || gain == 0.0f)) {
      // The gain keeps the page maximum in [2^7, 2^8). Values 2^7 times larger pass before gain changes; FP16 weights
      // retain values down to 2^-31 of the maximum.
      const float power = max(as_type<float>(as_type<uint>(largest) & 0x7f800000u), 0x1p-100f);
      const float lowered = largest > 0.0f ? 0x1p7f / power : gain;
      if (gain != 0.0f) {
        const float ratio = lowered / gain;
#pragma unroll
        for (ushort e = 0; e < 16; ++e) running[e] *= ratio;
      }
      gain = lowered;
    }
    vec<Operand, 2> weight[4];
    float2 sum = 0.0f;
#pragma unroll
    for (ushort t = 0; t < 4; ++t) {
      const float2 w = seen[t] ? fast::exp(score[t] - next) : float2(0.0f);
      sum += w;
      weight[t] = vec<Operand, 2>(Codes ? w * (value_scale[t] * gain) : w);
    }
    if (simd_any(any(next != row_max))) {
      const float2 scale = select(fast::exp(row_max - next), float2(1.0f), next == row_max || row_max == -INFINITY);
      row_sum *= scale;
#pragma unroll
      for (ushort e = 0; e < 16; ++e) running[e] *= scale;
      row_max = next;
    }
    row_sum += sum;
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      device const CacheElement *values = tensors.values + uint(8 * e + at.fm) * N + at.fn / 2 * 8;
      const vec<Operand, 4> low = splash_lanes_load(values), high = splash_lanes_load(values + 4);
      sgmatrix::mma_acc<Operand>(running[e], low.xy, weight[0]);
      sgmatrix::mma_acc<Operand>(running[e], low.zw, weight[1]);
      sgmatrix::mma_acc<Operand>(running[e], high.xy, weight[2]);
      sgmatrix::mma_acc<Operand>(running[e], high.zw, weight[3]);
    }
  }
  row_sum = splash_lanes_sum(row_sum);
  device float *out = partials + (slot * M + row) * D + at.fm;
  const float scale = !Codes ? 1.0f : gain != 0.0f ? 127.0f / gain : 0.0f;
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    out[8 * e] = running[e].x * scale;
    out[8 * e + D] = running[e].y * scale;
  }
  if (at.fm == 0) {
    device float4 *statistic = reinterpret_cast<device float4 *>(statistics + (slot * M + row) * 2);
    *statistic = float4(row_max.x, row_sum.x, row_max.y, row_sum.y);
  }
}
