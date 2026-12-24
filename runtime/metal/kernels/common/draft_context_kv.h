#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/rms_inverse.h"

// One KV head of one context row at `position` of a draft of KVHeads KV
// heads: the row's keys, then its values (KWidth each), at `source`, and its
// RoPE rows. The keys are normalized, their norm of Epsilon (rms_inverse.h),
// and rotated. Sliding layers (window != 0, validated == Window) write them
// into ring slot `position % Window`; full layers (window == 0) linearly into
// `position` with stride `kv_stride`; the values are copied there.
template <uint KVHeads, class Epsilon>
inline void draft_context_kv_phase(
    device const bfloat *source, device const bfloat *k_norm,
    device const float *rope_cos, device const float *rope_sin,
    device bfloat *keys, device bfloat *values, uint position,
    uint head_index, uint window, uint kv_stride, uint thread_index, uint lane,
    uint simd_group, threadgroup float *reductions,
    threadgroup bfloat *normalized) {
  constexpr uint HeadDim = SPLASH_DRAFT_HEAD_DIMENSION,
                 Window = SPLASH_DRAFT_SLIDING_WINDOW;
  constexpr uint KWidth = KVHeads * HeadDim;
  const bool full = window == 0;
  const uint slot = full ? position : position % Window;
  const ulong stride = full ? ulong(kv_stride) : ulong(Window);
  source += head_index * HeadDim;
  device bfloat *key = keys + (ulong(head_index) * stride + slot) * HeadDim;
  device bfloat *value = values + ulong(head_index) * HeadDim * stride + slot;

  float element = thread_index < HeadDim ? float(source[thread_index]) : 0.0f;
  const float inverse = rms_inverse_of_sums<8, Epsilon>(element * element, HeadDim,
                                                        reductions, thread_index, lane,
                                                        simd_group);
  if (thread_index < HeadDim) {
    normalized[thread_index] =
        bfloat(element * inverse * float(k_norm[thread_index]));
    value[ulong(thread_index) * stride] = source[KWidth + thread_index];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < HeadDim / 2) {
    float first = float(normalized[thread_index]);
    float second = float(normalized[thread_index + HeadDim / 2]);
    float cosine = rope_cos[thread_index];
    float sine = rope_sin[thread_index];
    key[thread_index] = bfloat(first * cosine - second * sine);
    key[thread_index + HeadDim / 2] = bfloat(second * cosine + first * sine);
  }
}
