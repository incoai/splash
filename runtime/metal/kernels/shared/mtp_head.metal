// An MTP head's attention of one query row over its own K/V rows, and the
// greedy token of its logits (ops/MtpHead.cpp).
#include "metal/abi/MtpHead.h"
#include <metal_stdlib>

using namespace metal;

// A key's K/V row: the ring's from its first on, then the chain's.
inline device const bfloat *mtp_key_row(device const bfloat *ring, device const bfloat *chain,
                                        constant MtpAttentionParams &p, uint key) {
  const ulong row_values = 2 * p.kv_heads * p.dimension;
  return key < p.ring_count ? ring + ((p.ring_first + key) % p.ring_rows) * row_values
                            : chain + (key - p.ring_count) * row_values;
}

// A threadgroup per query head: its threads score the keys in strides, and
// then each sums the values' columns of its own.
kernel void mtp_head_attention(device const bfloat *queries [[buffer(0)]], device const bfloat *ring [[buffer(1)]],
                               device const bfloat *chain [[buffer(2)]], device bfloat *output [[buffer(3)]],
                               constant MtpAttentionParams &p [[buffer(4)]],
                               uint head [[threadgroup_position_in_grid]],
                               uint thread_index [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Simdgroups = SPLASH_MTP_HEAD_THREADS / 32;
  threadgroup float weights[SPLASH_MTP_HEAD_KEYS];
  threadgroup float tops[Simdgroups], sums[Simdgroups];
  const uint keys = p.ring_count + p.chain_rows;
  const uint key_column = head / (p.query_heads / p.kv_heads) * p.dimension;
  const uint value_column = key_column + p.kv_heads * p.dimension;
  device const bfloat *query = queries + head * p.dimension;

  float top = -INFINITY;
  for (uint key = thread_index; key < keys; key += SPLASH_MTP_HEAD_THREADS) {
    device const bfloat *values = mtp_key_row(ring, chain, p, key) + key_column;
    float score = 0.0f;
    for (uint d = 0; d < p.dimension; ++d) score += float(query[d]) * float(values[d]);
    score *= p.scale;
    weights[key] = score;
    top = max(top, score);
  }
  top = simd_max(top);
  if (lane == 0) tops[simd_group] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < Simdgroups; ++i) top = max(top, tops[i]);

  float sum = 0.0f;
  for (uint key = thread_index; key < keys; key += SPLASH_MTP_HEAD_THREADS) {
    const float weight = precise::exp(weights[key] - top);
    weights[key] = weight;
    sum += weight;
  }
  sum = simd_sum(sum);
  if (lane == 0) sums[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0.0f;
  for (uint i = 0; i < Simdgroups; ++i) sum += sums[i];

  for (uint d = thread_index; d < p.dimension; d += SPLASH_MTP_HEAD_THREADS) {
    float value = 0.0f;
    for (uint key = 0; key < keys; ++key)
      value += weights[key] * float(mtp_key_row(ring, chain, p, key)[value_column + d]);
    output[head * p.dimension + d] = bfloat(value / sum);
  }
}

// The better of two (value, index) candidates: the larger value, the lower
// index of equal ones.
inline void mtp_argmax_take(thread float &value, thread uint &index, float other, uint other_index) {
  if (other > value || (other == value && other_index < index)) {
    value = other;
    index = other_index;
  }
}

// A threadgroup's best candidate, in its thread 0.
inline void mtp_argmax_reduce(thread float &value, thread uint &index, threadgroup float *values,
                              threadgroup uint *indices, uint thread_index, uint lane, uint simd_group) {
  for (ushort offset = 16; offset; offset >>= 1)
    mtp_argmax_take(value, index, simd_shuffle_xor(value, offset), simd_shuffle_xor(index, offset));
  if (lane == 0) {
    values[simd_group] = value;
    indices[simd_group] = index;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0)
    for (uint i = 1; i < SPLASH_MTP_HEAD_THREADS / 32; ++i) mtp_argmax_take(value, index, values[i], indices[i]);
}

kernel void mtp_head_argmax_partial(device const float *logits [[buffer(0)]], device float *values [[buffer(1)]],
                                    device uint *indices [[buffer(2)]], constant MtpArgmaxParams &p [[buffer(3)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float best_values[SPLASH_MTP_HEAD_THREADS / 32];
  threadgroup uint best_indices[SPLASH_MTP_HEAD_THREADS / 32];
  float value = -INFINITY;
  uint index = ~0u;
  const uint first = group * p.span, end = min(first + p.span, p.values);
  for (uint i = first + thread_index; i < end; i += SPLASH_MTP_HEAD_THREADS) mtp_argmax_take(value, index, logits[i], i);
  mtp_argmax_reduce(value, index, best_values, best_indices, thread_index, lane, simd_group);
  if (thread_index == 0) {
    values[group] = value;
    indices[group] = index;
  }
}

// Logits none of which is a number select token 0, a draft like any other.
kernel void mtp_head_argmax_final(device const float *values [[buffer(0)]], device const uint *indices [[buffer(1)]],
                                  device uint *token [[buffer(2)]], constant MtpArgmaxParams &p [[buffer(3)]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float best_values[SPLASH_MTP_HEAD_THREADS / 32];
  threadgroup uint best_indices[SPLASH_MTP_HEAD_THREADS / 32];
  float value = -INFINITY;
  uint index = ~0u;
  for (uint i = thread_index; i < p.groups; i += SPLASH_MTP_HEAD_THREADS)
    mtp_argmax_take(value, index, values[i], indices[i]);
  mtp_argmax_reduce(value, index, best_values, best_indices, thread_index, lane, simd_group);
  if (thread_index == 0) token[0] = index == ~0u ? 0 : index;
}
