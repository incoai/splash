#include "metal/abi/SparseSelect.h"

using namespace metal;

#include "metal/kernels/common/sparse_select.h"

kernel void sparse_select_tokens(device const float *scores [[buffer(0)]],
                                 device uint *positions [[buffer(1)]],
                                 constant SparseSelectParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint group [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPARSE_SELECT_THREADS == 256);
  threadgroup SparseSelectScratch scratch;
  sparse_select(scores + ulong(row) * p.score_stride, positions + ulong(row) * p.top_k,
                p.first_position + row + 1, p.top_k, scratch, tid, lane, group);
}

// E4M3, rounded with a shared power-of-two scale per 128 channels.
// Keep the rounded bf16 values resident so subsequent index scans need no unpack.
kernel void sparse_round(device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
                         device const uint *pages [[buffer(2)]], constant SparseRows &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[4];
  const float value = float(input[i]);
  const float peak = simd_max(abs(value));
  if (!lane) peaks[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float maximum = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
  const float scale = exp2(ceil(log2(max(maximum, 1e-10f) / 448.0f)));
  const float unscaled = value / scale;
  const float step = exp2(max(-9.0f, floor(log2(max(abs(unscaled), 0x1p-6f))) - 3.0f));
  const uint slot = p.rows ? sparse_address(pages, p.first_position + i / p.score_stride) * p.score_stride +
                             i % p.score_stride : i;
  output[slot] = bfloat(rint(unscaled / step) * step * scale);
}

// LayerNorm of a query's input or a key. Each thread owns every 128th value.
kernel void sparse_layer_norm(device const bfloat *input [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                              device const bfloat *bias [[buffer(2)]], device bfloat *output [[buffer(3)]],
                              constant uint &width [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[4];
  float mean = 0;
  for (uint pass = 0; pass < 2; ++pass) {
    float local = 0;
    for (uint i = tid; i < width; i += 128) {
      const float x = float(input[row * width + i]) - mean;
      local += pass ? x * x : x;
    }
    const float sum = simd_sum(local);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float average = (partial[0] + partial[1] + partial[2] + partial[3]) / width;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!pass) mean = average;
    else {
      const float scale = rsqrt(average + 1e-6f);
      for (uint i = tid; i < width; i += 128) {
        const float x = float(input[row * width + i]) - mean;
        output[row * width + i] = bfloat(x * scale * float(weight[i]) + float(bias[i]));
      }
    }
  }
}

// A simdgroup per head. Maintain the exponential sum relative to its running
// maximum. Before the sparse boundary the positions are the row's causal prefix.
kernel void sparse_mqa(device const bfloat4 *query [[buffer(0)]], device const bfloat4 *keys [[buffer(1)]],
                       device const bfloat4 *values [[buffer(2)]], device const uint *positions [[buffer(3)]],
                       device bfloat4 *output [[buffer(4)]], device const uint *pages [[buffer(5)]], constant SparseRows &p [[buffer(6)]],
                       uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y, end = p.first_position + row + 1;
  const uint q = (row * SPARSE_QUERY_HEADS + group.x) * 64 + lane;
  const float4 qa = float4(query[q]), qb = float4(query[q + 32]);
  float4 a = 0, b = 0;
  float high = -INFINITY, total = 0;
  for (uint j = 0; j < min(end, SPARSE_KEYS); ++j) {
    const uint key = end <= SPARSE_KEYS ? j : positions[row * SPARSE_KEYS + j];
    const uint i = sparse_address(pages, key) * 64 + lane;
    const float score = simd_sum(dot(qa, float4(keys[i])) + dot(qb, float4(keys[i + 32]))) / 16.0f;
    const float next = max(high, score);
    const float old = exp(high - next), weight = exp(score - next);
    total = total * old + weight;
    a = a * old + float4(values[i]) * weight;
    b = b * old + float4(values[i + 32]) * weight;
    high = next;
  }
  output[q] = bfloat4(a / total);
  output[q + 32] = bfloat4(b / total);
}

// The predictor keeps unquantized keys and values. Its index is still FP8.
kernel void sparse_store(device const bfloat *x [[buffer(0)]], device bfloat *cache [[buffer(1)]],
                         device const uint *pages [[buffer(2)]], constant SparseRows &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  const uint dest = sparse_address(pages, p.first_position + i / p.score_stride);
  cache[dest * p.score_stride + i % p.score_stride] = x[i];
}
