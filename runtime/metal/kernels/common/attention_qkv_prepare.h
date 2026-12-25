#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/rms_inverse.h"

// One head of one packed row a threadgroup: the query heads (with their gates when Gated), then the K heads, which also
// store V.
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
  constexpr uint QStride = Gated && !GatesAfterQueries ? 2 * HeadDim : HeadDim;
  constexpr uint QWidth = (Gated ? 2 : 1) * QHeads * HeadDim, KWidth = KHeads * HeadDim;
  constexpr uint PackedStride = QWidth + 2 * KWidth;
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
  bfloat result = normalized[thread_index];
  // A rotated format turns a query before it is rounded.
  float exact = float(result);
  if constexpr (RotaryPairs != 0) {
    if (thread_index < 2 * RotaryPairs) {
      const uint pair = thread_index % RotaryPairs;
      const float first = float(normalized[pair]), second = float(normalized[pair + RotaryPairs]);
      const float cosine = rope_cos[packed * RotaryPairs + pair];
      const float sine = rope_sin[packed * RotaryPairs + pair];
      result = thread_index < RotaryPairs ? bfloat(first * cosine - second * sine)
                                          : bfloat(second * cosine + first * sine);
      if constexpr (SplashKvPlanes<CacheElement>::Rotated)
        exact = thread_index < RotaryPairs ? first * cosine - second * sine : second * cosine + first * sine;
    }
  }
  if (query) {
    if constexpr (SplashKvPlanes<CacheElement>::Rotated)
      result = bfloat(splash_kv_rotate<HeadDim>(exact, splash_store_rotation<HeadDim>(maxima), thread_index));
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
