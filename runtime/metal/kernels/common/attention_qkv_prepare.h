#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/rms_inverse.h"

// A threadgroup of HeadDim threads normalizes one head of one row of the
// packed projection: each query head's queries (and, Gated, its output gate
// after them, or with GatesAfterQueries every head's gate after every head's
// queries), then the K heads, whose threadgroups also take the V head of
// their index; group (head, row, sequence) takes row `row` of the dispatch's
// sequence (SplashAttentionParams), read from its packed row (the sequence's
// layout entry, attention_sequence.h), and a row past the sequence's rows
// returns. q_norm and k_norm are read in their stored type W: bfloat for an
// MLX target's, float for a GGUF's F32 norms; their epsilon is Epsilon
// (rms_inverse.h). The pairs of dimensions
// (i, i + RotaryPairs) then rotate by the packed row's RoPE table row of
// RotaryPairs pairs, the half split of the first 2 x RotaryPairs dimensions:
// Qwen3.5's first 64, or with HeadDim / 2 pairs the whole head (NeoX's).
// With no pairs (NoPE) the head is kept as normalized, and no table is read.
// A query head is staged at the sequence's staging rows for the attention; a
// K head's key and its V head's value go to the row's page slot through the
// sequence's page table (`page_table`, splash_attention_page_table), as
// the layer's pages store them (splash_store_kv_slot), before any tile of
// the attention reads them.
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, bool Gated, class W, typename CacheElement,
          bool ValuesTokenMajor, class Epsilon = RmsEpsilon, bool GatesAfterQueries = false>
inline void full_qkv_storage_phase(
    device const bfloat *qkv, device const W *q_norm,
    device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries,
    device const SplashKvPage *page_table, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, threadgroup float *reductions, threadgroup bfloat *normalized,
    threadgroup float *maxima, uint3 group, uint thread_index, uint lane, uint simd_group) {
  static_assert(QHeads % KHeads == 0);
  static_assert(2 * RotaryPairs <= HeadDim, "the rotated pairs are dimensions of the head");
  static_assert(Gated || !GatesAfterQueries, "an ungated projection holds no gates");
  // A query head's queries are QStride apart, and the K heads start past every
  // query head's queries and gates (QWidth).
  constexpr uint QStride = Gated && !GatesAfterQueries ? 2 * HeadDim : HeadDim;
  constexpr uint QWidth = (Gated ? 2 : 1) * QHeads * HeadDim, KWidth = KHeads * HeadDim;
  constexpr uint PackedStride = QWidth + 2 * KWidth;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const bool query = group.x < QHeads;
  // A K head stores its row where its sequence's pages, staging and bound hold
  // it, as the host checks them; its page entry, whose place the parameters
  // give, loads beside the layout's entry and the row's values.
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? group.x : group.x - QHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const bfloat *source =
      query ? qkv + packed * PackedStride + head_index * QStride
            : qkv + packed * PackedStride + QWidth + head_index * HeadDim;
  device const W *weight = query ? q_norm : k_norm;

  float element = float(source[thread_index]);
  const bfloat value = query ? bfloat(0.0f) : source[KWidth + thread_index];
  const float inverse = rms_inverse_of_sums<HeadDim / 32, Epsilon>(element * element, HeadDim,
                                                                   reductions, thread_index, lane,
                                                                   simd_group);
  normalized[thread_index] =
      bfloat(element * inverse * float(weight[thread_index]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The thread's dimension of the head: a rotated pair's first or second
  // half, or the rest as normalized.
  bfloat result = normalized[thread_index];
  if constexpr (RotaryPairs != 0) {
    if (thread_index < 2 * RotaryPairs) {
      const uint pair = thread_index % RotaryPairs;
      const float first = float(normalized[pair]), second = float(normalized[pair + RotaryPairs]);
      const float cosine = rope_cos[packed * RotaryPairs + pair];
      const float sine = rope_sin[packed * RotaryPairs + pair];
      result = thread_index < RotaryPairs ? bfloat(first * cosine - second * sine)
                                          : bfloat(second * cosine + first * sine);
    }
  }
  if (query) {
    const uint kv_head = head_index / (QHeads / KHeads), local_head = head_index % (QHeads / KHeads);
    queries[((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) *
                 (QHeads / KHeads) +
             local_head) *
                HeadDim +
            thread_index] = result;
    return;
  }
  splash_store_kv_slot<KHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      page, sequence, params.kv, maxima, head_index, sequence_row, result, value, thread_index, lane, simd_group);
}

// Gemma 4's q/k/v prepare (llama.cpp's Gemma 4 graph:
// q_norm, RoPE; k_norm, RoPE; v = rms_norm(v), weightless): a threadgroup of
// HeadDim threads normalizes one head of one row as full_qkv_storage_phase
// does, by its weighted q or k norm (W: the GGUF's F32), with no output gate.
// RoPE (NeoX) rotates the pairs (i, i + RotaryHalf) of i below RotaryPairs by
// the packed row's table row of RotaryPairs pairs and keeps the rest:
// RotaryHalf = RotaryPairs = HeadDim / 2 rotates the whole head (the sliding
// layers' 128 pairs over 256, base 1e4); RotaryHalf = HeadDim / 2 with fewer
// pairs is a proportional RoPE whose other pairs have frequency 0 (the full
// layers': 64 of 256 pairs over 512 at base 1e6, rope_freqs 1e30 past them,
// their table the 64 rotated pairs'). A K head's value is the weightless RMS
// norm (epsilon SPLASH_RMS_EPSILON) of its V head, or with SharedKv (a full
// layer: no v projection, K = V) of its raw k row, unrotated; the packed row
// holds q, k and, without SharedKv, v. A query head is staged as
// full_qkv_storage_phase stages it; a K head stores its key and value in its
// row's page slot (splash_store_kv_slot), in pages of PageKVHeads heads of
// PageHeadDim (a view's, kv::Layout::baseView). Scores scale by 1 in the
// attention (SPLASH_ATTENTION_SCORE_SCALE_ONE), so the queries are not
// scaled here.
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, uint RotaryHalf, bool SharedKv, class W,
          typename CacheElement, uint PageKVHeads, uint PageHeadDim>
inline void gemma_qkv_storage_phase(
    device const bfloat *qkv, device const W *q_norm, device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries, device const SplashKvPage *page_table,
    device const SplashLaneRows *layout, constant SplashAttentionParams &params, threadgroup float *reductions,
    threadgroup float *value_reductions, threadgroup bfloat *normalized, threadgroup float *maxima, uint3 group,
    uint thread_index, uint lane, uint simd_group) {
  static_assert(QHeads % KHeads == 0);
  static_assert(RotaryPairs != 0 && RotaryPairs <= RotaryHalf && RotaryHalf + RotaryPairs <= HeadDim,
                "the rotated pairs are dimensions of the head");
  constexpr uint QWidth = QHeads * HeadDim, KWidth = KHeads * HeadDim;
  constexpr uint PackedStride = QWidth + (SharedKv ? 1 : 2) * KWidth;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const bool query = group.x < QHeads;
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? group.x : group.x - QHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const bfloat *row = qkv + packed * PackedStride;
  device const bfloat *source = row + (query ? 0 : QWidth) + head_index * HeadDim;
  device const W *weight = query ? q_norm : k_norm;

  const float element = float(source[thread_index]);
  const float inverse = rms_inverse_of_sums<HeadDim / 32>(element * element, HeadDim, reductions, thread_index,
                                                          lane, simd_group);
  normalized[thread_index] = bfloat(element * inverse * float(weight[thread_index]));
  // A K head's value (every thread of its threadgroup takes this branch).
  bfloat value = bfloat(0.0f);
  if (!query) {
    const float raw = SharedKv ? element : float(row[QWidth + KWidth + head_index * HeadDim + thread_index]);
    const float value_inverse = rms_inverse_of_sums<HeadDim / 32>(raw * raw, HeadDim, value_reductions,
                                                                  thread_index, lane, simd_group);
    value = bfloat(raw * value_inverse);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat result = normalized[thread_index];
  const uint pair = thread_index < RotaryHalf ? thread_index : thread_index - RotaryHalf;
  if (pair < RotaryPairs) {
    const float first = float(normalized[pair]), second = float(normalized[pair + RotaryHalf]);
    const float cosine = rope_cos[packed * RotaryPairs + pair];
    const float sine = rope_sin[packed * RotaryPairs + pair];
    result = thread_index < RotaryHalf ? bfloat(first * cosine - second * sine)
                                       : bfloat(second * cosine + first * sine);
  }
  if (query) {
    const uint kv_head = head_index / (QHeads / KHeads), local_head = head_index % (QHeads / KHeads);
    queries[((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) *
                 (QHeads / KHeads) +
             local_head) *
                HeadDim +
            thread_index] = result;
    return;
  }
  splash_store_kv_slot<KHeads, HeadDim, CacheElement, false, PageKVHeads, PageHeadDim>(
      page, sequence, params.kv, maxima, head_index, sequence_row, result, value, thread_index, lane, simd_group);
}
