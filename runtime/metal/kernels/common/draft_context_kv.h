#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/rms_inverse.h"

// One KV head of one context row at `position` of a draft of KVHeads KV
// heads: the row's keys, then its values (KWidth each), at `source`, and its
// RoPE rows. The keys are normalized, their norm of Epsilon (rms_inverse.h),
// and rotated when UseRope is true into the ring slot of the position; the
// values are copied there.
template <uint KVHeads, class Epsilon, bool UseRope = true>
inline void draft_context_kv_phase(
    device const bfloat *source, device const bfloat *k_norm,
    device const float *rope_cos, device const float *rope_sin,
    device bfloat *keys, device bfloat *values, uint position,
    uint head_index, uint thread_index, uint lane, uint simd_group,
    threadgroup float *reductions, threadgroup bfloat *normalized) {
  constexpr uint HeadDim = SPLASH_DRAFT_HEAD_DIMENSION,
                 Window = SPLASH_DRAFT_SLIDING_WINDOW;
  constexpr uint KWidth = KVHeads * HeadDim;
  uint slot = position % Window;
  source += head_index * HeadDim;
  device bfloat *key = keys + (ulong(head_index) * Window + slot) * HeadDim;
  device bfloat *value = values + ulong(head_index) * HeadDim * Window + slot;

  float element = thread_index < HeadDim ? float(source[thread_index]) : 0.0f;
  const float inverse = rms_inverse_of_sums<8, Epsilon>(element * element, HeadDim,
                                                        reductions, thread_index, lane,
                                                        simd_group);
  if (thread_index < HeadDim) {
    normalized[thread_index] =
        bfloat(element * inverse * float(k_norm[thread_index]));
    value[ulong(thread_index) * Window] = source[KWidth + thread_index];
  }
  if constexpr (UseRope) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < HeadDim / 2) {
      float first = float(normalized[thread_index]);
      float second = float(normalized[thread_index + HeadDim / 2]);
      float cosine = rope_cos[thread_index];
      float sine = rope_sin[thread_index];
      key[thread_index] = bfloat(first * cosine - second * sine);
      key[thread_index + HeadDim / 2] = bfloat(second * cosine + first * sine);
    }
  } else {
    if (thread_index < HeadDim)
      key[thread_index] = normalized[thread_index];
  }
}
