#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_packed.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/kv_q4.h"
#include "metal/kernels/common/kv_rotation.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// A threadgroup owns one KV head, one query tile or a part of it, and one history split; it writes fp32 partials and
// statistics for a reduce in fixed order.
constant uint SplashAttentionMaximumSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;
constant uint SplashAttentionTileRows = SPLASH_ATTENTION_TILE_ROWS;

inline bool splash_attention_contract_valid(constant SplashAttentionParams &params,
                                            constant SplashAttentionSequence &s) {
  return splash_attention_rows_valid(params, s) && s.split_count > 0 && s.split_count <= SplashAttentionMaximumSplits;
}

// Inactive past its sequence's rows. Split and reduce entries, dense and sparse, must take their tiles from here to
// agree on every offset.
struct SplashAttentionTile {
  ulong offset;
  ulong first_slot;
  uint first_position;
  uint active_rows;
  uint splits;
  bool active;
};

// `splits` and `first_slot` are a dense dispatch's; the overload below takes the sequence's own.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline SplashAttentionTile splash_attention_tile(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 uint kv_head, uint tile, uint first_slot, uint splits) {
  const uint start = tile * SplashAttentionTileRows;
  if (!splash_attention_rows_valid(params, sequence) || !splits || splits > SplashAttentionMaximumSplits ||
      kv_head >= KVHeads || start >= rows.rows)
    return {};
  return {(ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + start) * QueryHeadsPerKVHead *
              HeadDim,
          ulong(first_slot) + (ulong(tile) * KVHeads + kv_head) * splits,
          sequence.committed_tokens + start, min(SplashAttentionTileRows, rows.rows - start),
          splits, true};
}

template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline SplashAttentionTile splash_attention_tile(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 uint kv_head, uint tile) {
  return splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(params, sequence, rows, kv_head, tile,
                                                                      sequence.first_slot, sequence.split_count);
}

// Part `part` of a tile run as Parts threadgroups over the same pages; the parts' partial slots lie slot_stride apart.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Parts, uint HeadDim>
inline SplashAttentionTile splash_attention_tile_part(SplashAttentionTile tile, uint part,
                                                      uint slot_stride) {
  static_assert(Parts > 0 && RowsPerTile % Parts == 0, "parts of whole rows");
  constexpr uint Rows = RowsPerTile / Parts;
  const uint first = part * Rows;
  if (!tile.active || first >= tile.active_rows)
    return {};
  return {tile.offset + ulong(first) * QueryHeadsPerKVHead * HeadDim,
          tile.first_slot * Parts + ulong(part) * slot_stride, tile.first_position + first,
          min(Rows, tile.active_rows - first), tile.splits, true};
}

// A decode block's tile as a tree: the tree row of its first row, and the slot of the block's anchor, from which the
// block's K/V sit at the slots of their rows. A prompt's tile has null rows and attends causally.
struct SplashAttentionTree {
  device const SplashTreeRow *rows;
  uint anchor;
};

inline SplashAttentionTree splash_attention_tree(constant SplashAttentionParams &params,
                                                 constant SplashAttentionSequence &sequence, SplashAttentionRows rows,
                                                 device const SplashTreeRow *tree, uint first_position) {
  if (!params.trees)
    return {nullptr, 0};
  return {tree + rows.first + (first_position - sequence.committed_tokens), sequence.committed_tokens};
}

// The position a tile's window starts from. A tree takes its anchor's, as a tree row's depth may be less than its row.
inline uint splash_attention_window_position(bool tree, uint anchor, uint first_position) {
  return tree ? anchor : first_position;
}

// Split and reduce must derive the same balanced partition of a tile's visible pages.
inline uint splash_attention_pages(uint visible_tokens) {
  return (visible_tokens + SplashKvPageTokens - 1) / SplashKvPageTokens;
}

inline uint splash_attention_pages_per_split(uint pages, uint splits) {
  return (pages + splits - 1) / splits;
}

template <uint Window> inline uint splash_attention_window_start(uint position) {
  return Window && position > Window ? position - Window : 0;
}

// Rows whose windows start later mask the keys before them.
template <uint Window> inline uint splash_attention_first_page(uint first_position) {
  return splash_attention_window_start<Window>(first_position) / SplashKvPageTokens;
}

// 1/sqrt(HeadDim) as a literal.
template <uint HeadDim> constexpr float splash_attention_scale() {
  static_assert(HeadDim == 128 || HeadDim == 256, "a score scale for each compiled head dimension");
  return HeadDim == 256 ? 0.0625f : 0.08838834764831845f;
}

// The pages that every row of a tile sees whole, so that their softmax tests no token.
struct SplashAttentionWholePages {
  uint begin;
  uint end;
};

template <uint Window>
inline SplashAttentionWholePages splash_attention_whole_pages(uint first_position, uint active_rows, bool tree,
                                                              uint anchor) {
  constexpr uint N = SplashKvPageTokens;
  const uint last_start = splash_attention_window_start<Window>(first_position + active_rows - 1);
  return {(last_start + N - 1) / N, (tree ? anchor : first_position) / N};
}

// The softmax and the query quantization must share the page loop's lanes of a fused row.
constant uint SplashAttentionLanesPerRow = 4;

// Turns one page's scores into value-scaled bf16 probabilities. The float4 loads need 16-byte aligned slabs and scales.
// Masked is false for a page that every row of the tile sees whole.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Window, bool Quantized, bool Masked, typename Score>
inline void splash_attention_page_softmax(
    threadgroup const Score *scores, float score_scale, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    device const float4 *key_scales, device const float4 *value_scales,
    uint token_start,
    uint visible_tokens, uint committed_tokens, uint active_rows,
    bool tree, uint anchor, uint ancestors, uint depth,
    uint thread_index) {
  constexpr uint N = SplashKvPageTokens;
  constexpr uint FusedRows = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = SplashAttentionLanesPerRow;
  static_assert(N == LanesPerRow * TokensPerLane, "four lanes of eight tokens span one page");
  static_assert(LanesPerRow * FusedRows <= 256,
                "one softmax lane per thread of the 256-thread tile");
  if (thread_index >= LanesPerRow * FusedRows)
    return;
  const uint fused_row = thread_index / LanesPerRow;
  const uint column = thread_index % LanesPerRow * TokensPerLane;
  bool seen[TokensPerLane];
  if constexpr (Masked) {
    const uint query_row = fused_row / QueryHeadsPerKVHead;
    const uint causal_end =
        committed_tokens + min(query_row, active_rows - 1) + 1;
    // Counted from `start`, one unsigned comparison tests both ends: a token before it wraps past every limit.
    const uint start = splash_attention_window_start<Window>(tree ? anchor + depth : causal_end - 1);
    const uint limit = min(visible_tokens, causal_end) - start;
    const uint token = token_start + column - start;
    // Bit j: the lane's token j is a row of the tree's block off this row's path.
    uint off_path = 0;
    if (tree && token_start + N > anchor) {
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j) {
        const uint slot = token_start + column + j;
        off_path |= uint(slot >= anchor && !((ancestors >> min(slot - anchor, 31u)) & 1u)) << j;
      }
    }
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j)
      seen[j] = token + j < limit && !((off_path >> j) & 1u);
  } else {
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j)
      seen[j] = true;
  }
  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * N + column);
  const uint vector = column / 4;
  float score[TokensPerLane];
  {
    float4 low = float4(scores4[0]), high = float4(scores4[1]);
    if constexpr (Quantized) {
      low *= key_scales[vector];
      high *= key_scales[vector + 1];
    }
    low *= score_scale;
    high *= score_scale;
    score[0] = low.x, score[1] = low.y, score[2] = low.z, score[3] = low.w;
    score[4] = high.x, score[5] = high.y, score[6] = high.z, score[7] = high.w;
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    score[j] = seen[j] ? score[j] : -INFINITY;
    local_max = max(local_max, score[j]);
  }
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = seen[j] ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  local_sum += simd_shuffle_xor(local_sum, 2);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    // Relaxed is enough: threadgroup barriers separate the reset, the stores of the same value and the read.
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  // Masked tokens stay exactly zero whatever their stored value scale holds.
  float4 low_scales(1.0f), high_scales(1.0f);
  if constexpr (Quantized) {
    low_scales = value_scales[vector];
    high_scales = value_scales[vector + 1];
  }
  const float4 low(seen[0] ? probability[0] * low_scales.x : 0.0f,
                   seen[1] ? probability[1] * low_scales.y : 0.0f,
                   seen[2] ? probability[2] * low_scales.z : 0.0f,
                   seen[3] ? probability[3] * low_scales.w : 0.0f);
  const float4 high(seen[4] ? probability[4] * high_scales.x : 0.0f,
                    seen[5] ? probability[5] * high_scales.y : 0.0f,
                    seen[6] ? probability[6] * high_scales.z : 0.0f,
                    seen[7] ? probability[7] * high_scales.w : 0.0f);
  threadgroup bfloat4 *probabilities4 = reinterpret_cast<threadgroup bfloat4 *>(
      probabilities + fused_row * N + column);
  probabilities4[0] = bfloat4(low);
  probabilities4[1] = bfloat4(high);
}

// Returns the scale of the lane's own row: NaN for a row holding an infinity or a NaN, whose scores are then NaN, and 0
// for lanes past those of M rows.
template <uint M, uint HeadDim>
inline float splash_attention_query_codes(device const bfloat *queries, device int8_t *codes,
                                          uint thread_index) {
  constexpr uint LanesPerRow = SplashAttentionLanesPerRow;
  static_assert(LanesPerRow == 4, "two xor shuffles reduce a row's four lanes");
  constexpr uint Quarter = HeadDim / LanesPerRow;
  if (thread_index >= LanesPerRow * M)
    return 0.0f;
  const uint first = thread_index / LanesPerRow * HeadDim + thread_index % LanesPerRow * Quarter;
  device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(queries + first);
  float maximum = 0.0f;
  uint finite = 1;
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i) {
    const bfloat4 query = source[i];
    finite &= !int8_activation_not_finite(query);
    const float4 value = abs(float4(query));
    maximum = max(maximum, max(max(value.x, value.y), max(value.z, value.w)));
  }
  maximum = max(maximum, simd_shuffle_xor(maximum, 1));
  maximum = max(maximum, simd_shuffle_xor(maximum, 2));
  finite &= simd_shuffle_xor(finite, 1);
  finite &= simd_shuffle_xor(finite, 2);
  const Int8Block block = int8_activation_block(maximum);
  device char4 *target = reinterpret_cast<device char4 *>(codes + first);
  // Rolled: unrolled, the compiler copies the operands into registers, which spill.
#pragma clang loop unroll(disable)
  for (uint i = 0; i < Quarter / 4; ++i)
    target[i] = char4(int8_activation_code(float4(source[i]), block.inverse));
  return as_type<float>(int8_activation_bits(block.scale, finite != 0));
}

// The bf16 elements of a tile's stage: Q4's bf16 K or V, or the INT8 levels of a rotated format's 4-bit K and V.
template <typename CacheElement, uint D> constexpr uint splash_kv_stage_elements() {
  constexpr uint Page = SplashKvPageTokens * D;
  constexpr uint Planes =
      uint(splash_kv_grouped<CacheElement, false>()) + uint(splash_kv_grouped<CacheElement, true>());
  return is_same<CacheElement, SplashKvQ4>::value ? Page : Planes ? Planes * Page / 2 : 1;
}

// Each thread expands 16 consecutive dimensions of one token.
template <uint D>
inline void splash_q4_stage_keys(SplashKvPageTensors<SplashKvQ4> page, threadgroup bfloat *stage, uint thread_index) {
  constexpr ushort Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  static_assert(D == 128 && SplashKvPageTokens == 32 && Block == 32);
  const uint key = thread_index * 16;
  const ushort4 codes = *reinterpret_cast<device const ushort4 *>(page.keys + key / 2);
  const half2 scale = page.key_scales[key / Block];
#pragma unroll
  for (ushort i = 0; i < 4; ++i)
    *reinterpret_cast<threadgroup bfloat4 *>(stage + key + i * 4) = splash_q4_expand4(codes[i], scale);
}

// Load before the QK barrier, store after the softmax. A stale, non-finite scale past the last visible token must never
// reach PV, even at zero weight.
template <uint D> struct SplashQ4PageValues {
  static constexpr constant ushort N = SplashKvPageTokens, Block = SplashKvFormat<SplashKvQ4>::ScaleBlock;
  ushort token, dimension;
  half2 first, second;
  uchar2 codes[4];

  void load(SplashKvPageTensors<SplashKvQ4> page, uint live, uint thread_index) {
    token = (thread_index % 16) * 2;
    dimension = thread_index / 16 * 8;
    const auto scale = [&](ushort t) {
      return t < live ? page.value_scales[t * (D / Block) + dimension / Block] : half2(0);
    };
    first = scale(token);
    second = scale(token + 1);
#pragma unroll
    for (ushort i = 0; i < 4; ++i)
      codes[i] = *reinterpret_cast<device const uchar2 *>(page.values + (dimension / 2 + i) * N + token);
  }

  void store(threadgroup bfloat *stage) const {
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      const ushort d = dimension + i * 2;
      const bfloat2 a = splash_q4_expand(codes[i].x, first), b = splash_q4_expand(codes[i].y, second);
      *reinterpret_cast<threadgroup bfloat2 *>(stage + d * N + token) = bfloat2(a.x, b.x);
      *reinterpret_cast<threadgroup bfloat2 *>(stage + (d + 1) * N + token) = bfloat2(a.y, b.y);
    }
  }
};

// Its fused rows form one contiguous M x D tensor of queries. INT8 codes live in the threadgroup's own partials slot,
// so that is written only after the last page.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim,
          uint Window, typename CacheElement, bool Int8Queries>
inline void splash_paged_attention_tile(
    device bfloat *tile_queries, device const SplashKvPage *page_table,
    SplashKvLayer kv, uint kv_head, uint committed_tokens, uint active_rows, uint splits,
    uint split, device float *partials, device float *statistics, ulong slot,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    SplashAttentionTree tree, uint thread_index, threadgroup bfloat *stage) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr bool Packed = is_same<CacheElement, SplashKvQ4>::value;
  using Planes = SplashKvPlanes<CacheElement>;
  constexpr bool KeyLevels = splash_kv_grouped<CacheElement, false>();
  constexpr bool ValueLevels = splash_kv_grouped<CacheElement, true>();
  static_assert(Packed || Planes::Rotated || splash_kv_element_per_dimension<CacheElement>());
  using KeyOperand = conditional_t<Packed, threadgroup bfloat *,
                                   conditional_t<KeyLevels, threadgroup int8_t *, device typename Planes::Key *>>;
  using ValueOperand = conditional_t<Packed, threadgroup bfloat *,
                                     conditional_t<ValueLevels, threadgroup int8_t *, device typename Planes::Value *>>;
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  constexpr ushort N = SplashKvPageTokens;
  constexpr ushort D = HeadDim;
  const bool in_tree = tree.rows != nullptr;
  uint visible_tokens = committed_tokens + active_rows;
  uint pages = splash_attention_pages(visible_tokens);
  uint first_page = 0;
  if constexpr (Window != 0)
    first_page = splash_attention_first_page<Window>(
        splash_attention_window_position(in_tree, tree.anchor, committed_tokens));
  uint per_split = splash_attention_pages_per_split(pages - first_page, splits);
  uint page_begin = first_page + split * per_split;
  if (page_begin >= pages)
    return;
  uint page_end = min(pages, page_begin + per_split);
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  device QueryElement *queries;
  float score_scale = splash_attention_scale<HeadDim>();
  if constexpr (Int8Queries) {
    queries = reinterpret_cast<device int8_t *>(partials + slot * M * D);
    score_scale *= splash_attention_query_codes<M, HeadDim>(tile_queries, queries, thread_index);
  } else {
    queries = tile_queries;
  }
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  }
  uint ancestors = 0, depth = 0;
  if (in_tree && thread_index < SplashAttentionLanesPerRow * M) {
    const SplashTreeRow place =
        tree.rows[min(thread_index / SplashAttentionLanesPerRow / QueryHeadsPerKVHead, active_rows - 1)];
    ancestors = place.ancestors;
    depth = place.depth;
  }
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  // The scores must take the space of one expanded plane, as the page loop swaps the two. Stage the first K now.
  SplashKvPageTensors<CacheElement> tensors{};
  if constexpr (Packed) {
    constexpr uint Capacity = SPLASH_ATTENTION_TILE_ROWS * QueryHeadsPerKVHead /
                              SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
    static_assert(Capacity * sizeof(Score) == D * sizeof(bfloat));
    tensors = addressing.page(page_table[page_begin]);
    splash_q4_stage_keys<D>(tensors, stage, thread_index);
  }
  threadgroup int8_t *key_levels = reinterpret_cast<threadgroup int8_t *>(stage);
  threadgroup int8_t *value_levels = key_levels + (KeyLevels ? N * D : 0);
  if constexpr (KeyLevels)
    splash_kv_expand_keys<D>(addressing.page(page_table[page_begin]).keys, key_levels, thread_index);
  // Share staged keys and, for INT8 queries, the codes written to device memory.
  threadgroup_barrier(Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device
                                  : mem_flags::mem_threadgroup);

  threadgroup Score *page_score_tile = reinterpret_cast<threadgroup Score *>(scores);
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto p0 = pt.slice<N, M>(0, 0);
  auto key_type = tensor(static_cast<KeyOperand>(nullptr),
                         dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto value_type = tensor(static_cast<ValueOperand>(nullptr),
                           dextents<int, 2>{N, D}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = key_type.template slice<D, N>(0, 0);
  auto v0 = value_type.template slice<N, D>(0, 0);
  // These scores are unscaled: the softmax applies an INT8 page's key scales.
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(v0), float>();
  // Equal capacity proves that there is no padding; otherwise only valid elements may be accessed.
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  const SplashAttentionWholePages whole =
      splash_attention_whole_pages<Window>(committed_tokens, active_rows, in_tree, tree.anchor);
  for (uint page = page_begin; page < page_end; ++page) {
    uint token_start = page * N;
    KeyOperand keys;
    ValueOperand values;
    device const float *key_scales = nullptr, *value_scales = nullptr;
    if constexpr (Packed) {
      keys = stage;
      values = stage;
    } else {
      tensors = addressing.page(page_table[page]);
      keys = splash_kv_operand<KeyLevels>(tensors.keys, key_levels);
      values = splash_kv_operand<ValueLevels>(tensors.values, value_levels);
      key_scales = tensors.key_scales;
      value_scales = tensors.value_scales;
    }
    auto kt = tensor(keys, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto vt = tensor(values, dextents<int, 2>{N, D}, array<int, 2>{1, N});

    auto page_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(k0), Score>();
    // One full-dimension product initializes the score cooperative tensor.
    auto ks = kt.template slice<D, N>(0, 0);
    qk.run(q0, ks, page_scores);
    auto st = tensor(page_score_tile, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    page_scores.store(st.template slice<N, M>(0, 0));
    SplashQ4PageValues<D> pending;
    if constexpr (Packed)
      pending.load(tensors, visible_tokens - token_start, thread_index);
    if (thread_index == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (page >= whole.begin && page < whole.end)
      splash_attention_page_softmax<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, false>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, rescale,
          reinterpret_cast<device const float4 *>(key_scales),
          reinterpret_cast<device const float4 *>(value_scales), token_start,
          visible_tokens, committed_tokens, active_rows, in_tree, tree.anchor, ancestors, depth, thread_index);
    else
      splash_attention_page_softmax<QueryHeadsPerKVHead, RowsPerTile, Window, Quantized, true>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale, rescale,
          reinterpret_cast<device const float4 *>(key_scales),
          reinterpret_cast<device const float4 *>(value_scales), token_start,
          visible_tokens, committed_tokens, active_rows, in_tree, tree.anchor, ancestors, depth, thread_index);
    if constexpr (Packed)
      pending.store(stage);
    if constexpr (ValueLevels)
      splash_kv_expand_values<D>(tensors.values, value_levels, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Packed) {
      // The softmax no longer needs the scores: stage the next K there. The current V stays in vt until the PV barrier.
      if (page + 1 < page_end) {
        tensors = addressing.page(page_table[page + 1]);
        auto next = reinterpret_cast<threadgroup bfloat *>(page_score_tile);
        splash_q4_stage_keys<D>(tensors, next, thread_index);
        page_score_tile = reinterpret_cast<threadgroup Score *>(stage);
        stage = next;
      }
    }
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= previous_scale[coordinates[1]];
      }
    }
    auto vs = vt.template slice<N, D>(0, 0);
    pv.run(p0, vs, running);
    if constexpr (KeyLevels)
      if (page + 1 < page_end)
        splash_kv_expand_keys<D>(addressing.page(page_table[page + 1]).keys, key_levels, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M},
                       array<int, 2>{1, D});
  running.store(target.slice<D, M>(0, 0));
  if (thread_index < M) {
    statistics[(slot * M + thread_index) * 2] = row_max[thread_index];
    statistics[(slot * M + thread_index) * 2 + 1] = row_sum[thread_index];
  }
}

// The sink of a fused row's query head or, without sinks, a logit below every score.
template <uint QueryHeadsPerKVHead> inline float splash_row_sink(uint) { return -INFINITY; }

template <uint QueryHeadsPerKVHead>
inline float splash_row_sink(uint fused_row, device const float *group_sinks) {
  return group_sinks[fused_row % QueryHeadsPerKVHead];
}

// In split order, one thread for each output dimension. Partials are [slot][fused row][dimension] and statistics
// [slot][fused row]{max, sum}; a sink is one more key without a value. Rotated turns the row back before it is rounded.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim, bool Rotated = false, class... GroupSinks>
inline bfloat splash_attention_combine_splits(
    device const float *partials, device const float *statistics, uint active_rows, uint written,
    ulong head_slot, uint fused_row, uint thread_index,
    threadgroup float2 *weights, threadgroup float *group_values,
    GroupSinks... group_sinks) {
  constexpr bool Sinks = sizeof...(GroupSinks) != 0;
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  static_assert(D >= SPLASH_ATTENTION_MAXIMUM_SPLITS, "a thread per split");
  if (fused_row / QueryHeadsPerKVHead >= active_rows)
    return bfloat(0.0f);
  const auto output = [&](float value) __attribute__((always_inline)) {
    if constexpr (Rotated) {
      static_assert(2 * SplashAttentionMaximumSplits >= D, "the weights hold a head's floats");
      threadgroup_barrier(mem_flags::mem_threadgroup);
      value = splash_kv_unrotate<D>(value, reinterpret_cast<threadgroup float *>(weights), thread_index);
    }
    return bfloat(value);
  };
  device const float2 *split_statistics = reinterpret_cast<device const float2 *>(statistics);
  // A lone split without sinks has weight exp(0), exactly one.
  if (written == 1 && !Sinks) {
    const ulong row = head_slot * M + fused_row;
    const float denominator = split_statistics[row].y;
    return output(denominator > 0.0f ? partials[row * D + thread_index] / denominator : 0.0f);
  }
  const uint lane = thread_index % 32, sg = thread_index / 32;
  const float2 statistic =
      thread_index < written ? split_statistics[(head_slot + thread_index) * M + fused_row] : float2(-INFINITY, 0.0f);
  const float group_maximum = simd_max(statistic.x);
  if (lane == 0) group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float split_maximum = simd_max(lane < D / 32 ? group_values[lane] : -INFINITY);
  const float sink = splash_row_sink<QueryHeadsPerKVHead>(fused_row, group_sinks...);
  const float row_maximum = Sinks ? max(split_maximum, sink) : split_maximum;
  if (thread_index < written)
    weights[thread_index] = float2(fast::exp(statistic.x - row_maximum), statistic.y);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float numerator = 0.0f, denominator = 0.0f;
  // Keep both accumulations in split order: a parallel sum of the denominator changes speculative acceptance.
  for (uint split = 0; split < written; ++split) {
    const float2 staged = weights[split];
    numerator += staged.x *
        partials[((head_slot + split) * M + fused_row) * D + thread_index];
    denominator += staged.x * staged.y;
  }
  if constexpr (Sinks)
    denominator += fast::exp(sink - row_maximum);
  return output(denominator > 0.0f ? numerator / denominator : 0.0f);
}

template <uint QueryHeadsPerKVHead>
inline device const float *splash_group_sinks(uint kv_head, device const float *sinks) {
  return sinks + kv_head * QueryHeadsPerKVHead;
}

// Recomputes the split's partition, so Window and anchor must be the same. A row past the tile's active rows is zero.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, uint Parts, uint HeadDim,
          uint Window, bool Rotated = false, class... GroupSinks>
inline bfloat splash_attention_reduce_row(
    device const float *partials, device const float *statistics, SplashAttentionTile whole, uint slot_stride,
    bool tree, uint anchor, uint fused_row, uint thread_index, threadgroup float2 *weights,
    threadgroup float *group_values, GroupSinks... group_sinks) {
  constexpr uint PartRows = RowsPerTile / Parts;
  constexpr uint PartM = PartRows * QueryHeadsPerKVHead;
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, RowsPerTile, Parts, HeadDim>(
          whole, fused_row / PartM, slot_stride);
  if (!tile.active)
    return bfloat(0.0f);
  uint pages = splash_attention_pages(tile.first_position + tile.active_rows);
  if constexpr (Window != 0)
    pages -= splash_attention_first_page<Window>(splash_attention_window_position(tree, anchor, tile.first_position));
  const uint per_split = splash_attention_pages_per_split(pages, tile.splits);
  const uint written = (pages + per_split - 1) / per_split;
  return splash_attention_combine_splits<QueryHeadsPerKVHead, PartRows, HeadDim, Rotated>(
      partials, statistics, tile.active_rows, written, tile.first_slot, fused_row % PartM, thread_index, weights,
      group_values, group_sinks...);
}
