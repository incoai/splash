#include <metal_stdlib>
using namespace metal;
struct LoRAParameters {
  uint inputSize, outputSize, rank, rows;
  uint outputRowStride, outputOffset, outputStride;
  float scale;
  uint hasResidual;
};
kernel void lora_down(device const bfloat *input [[buffer(0)]],
                      device const float *down [[buffer(1)]],
                      device float *intermediate [[buffer(2)]],
                      constant LoRAParameters &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint rank = group.x * 4 + simd, row = group.y;
  if (rank >= p.rank || row >= p.rows) return;
  float value = 0.0f;
  for (uint k = lane; k < p.inputSize; k += 32)
    value += float(input[ulong(row) * p.inputSize + k]) * down[ulong(rank) * p.inputSize + k];
  value = simd_sum(value);
  if (!lane) intermediate[ulong(row) * p.rank + rank] = value;
}
kernel void lora_add(device const float *intermediate [[buffer(0)]],
                     device const float *up [[buffer(1)]],
                     device bfloat *output [[buffer(2)]],
                     device const bfloat *residual [[buffer(3)]],
                     constant LoRAParameters &p [[buffer(4)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * 4 + simd, row = group.y;
  if (column >= p.outputSize || row >= p.rows) return;
  float value = 0.0f;
  for (uint rank = lane; rank < p.rank; rank += 32)
    value += intermediate[ulong(row) * p.rank + rank] * up[ulong(column) * p.rank + rank];
  value = simd_sum(value);
  if (!lane) {
    const ulong at = ulong(row) * p.outputRowStride + p.outputOffset + column * p.outputStride;
    const bfloat delta = bfloat(value * p.scale);
    const bfloat adapted = bfloat(float(output[at]) + float(delta));
    output[at] = p.hasResidual ? bfloat(float(adapted) + float(residual[at])) : adapted;
  }
}
// Four independent rows share each F32 up-factor load. The rank traversal,
// SIMD reduction and two BF16 roundings stay the same for every row.
kernel void lora_add_rows4(device const float *intermediate [[buffer(0)]],
                           device const float *up [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           device const bfloat *residual [[buffer(3)]],
                           constant LoRAParameters &p [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * 4 + simd, row = group.y * 4;
  if (column >= p.outputSize || row >= p.rows) return;
  float4 value = float4(0.0f);
  for (uint rank = lane; rank < p.rank; rank += 32) {
    const float weight = up[ulong(column) * p.rank + rank];
    for (uint i = 0; i < 4; ++i)
      if (row + i < p.rows)
        value[i] += intermediate[ulong(row + i) * p.rank + rank] * weight;
  }
  value = simd_sum(value);
  if (!lane) {
    for (uint i = 0; i < 4; ++i) {
      if (row + i >= p.rows) break;
      const ulong at = ulong(row + i) * p.outputRowStride + p.outputOffset + column * p.outputStride;
      const bfloat delta = bfloat(value[i] * p.scale);
      const bfloat adapted = bfloat(float(output[at]) + float(delta));
      output[at] = p.hasResidual ? bfloat(float(adapted) + float(residual[at])) : adapted;
    }
  }
}
// As in the production F32 projection tile, keep persistent accumulators in
// plain float2 registers. Each SIMD group owns an 8x8 output tile; a group
// shares each up-factor across eight rank-input rows, without BF16 staging.
__attribute__((always_inline)) inline void lora_mma(thread float2 &value, float2 x, float2 w) {
  simdgroup_matrix<float, 8, 8> a, b, c, d;
  reinterpret_cast<thread float2 &>(a.thread_elements()) = x;
  reinterpret_cast<thread float2 &>(b.thread_elements()) = w;
  reinterpret_cast<thread float2 &>(c.thread_elements()) = value;
  simdgroup_multiply_accumulate(d, a, b, c);
  value = reinterpret_cast<thread float2 &>(d.thread_elements());
}
kernel void lora_add_matrix(device const float *intermediate [[buffer(0)]],
                            device const float *up [[buffer(1)]],
                            device bfloat *output [[buffer(2)]],
                            device const bfloat *residual [[buffer(3)]],
                            constant LoRAParameters &p [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint qid = lane >> 2;
  const uint fm = (qid & 4) | ((lane >> 1) & 3);
  const uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
  const uint row = group.y * 8 + fm, column = group.x * 32 + simd * 8;
  if (column >= p.outputSize) return;
  float2 value = float2(0.0f);
  for (uint k = 0; k < p.rank; k += 8) {
    const ulong x = ulong(row) * p.rank + k + fn;
    const float2 input = float2(intermediate[x], intermediate[x + 1]);
    const float2 weight = float2(up[ulong(column + fn) * p.rank + k + fm],
                                up[ulong(column + fn + 1) * p.rank + k + fm]);
    lora_mma(value, input, weight);
  }
  for (uint i = 0; i < 2; ++i) {
    const ulong at = ulong(row) * p.outputRowStride + p.outputOffset + (column + fn + i) * p.outputStride;
    const bfloat delta = bfloat(value[i] * p.scale);
    const bfloat adapted = bfloat(float(output[at]) + float(delta));
    output[at] = p.hasResidual ? bfloat(float(adapted) + float(residual[at])) : adapted;
  }
}
