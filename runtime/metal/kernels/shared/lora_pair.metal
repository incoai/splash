#pragma clang fp reassociate(off)
#include "metal/abi/LoraPair.h"
#include "metal/kernels/common/lora_math.h"

inline bfloat lora_pair_value(float gate_sum, float up_sum, float gate_delta, float up_delta) {
  const float gate = float(bfloat(gate_sum + gate_delta));
  const float up = float(bfloat(up_sum + up_delta));
  return bfloat(up * splash_silu(gate));
}

// Eight lanes per column, matching the short separate finishers.
kernel void lora_pair_finish(device const float *sums [[buffer(0)]],
                             device const bfloat *gate_t [[buffer(1)]], device const bfloat *gate_b [[buffer(2)]],
                             device const bfloat *up_t [[buffer(3)]], device const bfloat *up_b [[buffer(4)]],
                             device bfloat *output [[buffer(5)]], constant LoraPairParams &p [[buffer(6)]],
                             uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint column = tile.x * GGUF_STAGED_COLUMNS + tid / 8, row = tile.y, lane = tid % 8;
  if (column >= p.columns) return;
  const float gd = lora_short_delta(gate_t + ulong(row) * p.gate_stride + p.gate_offset,
                                    gate_b + ulong(column) * p.gate_rank, p.gate_rank, lane);
  const float ud = lora_short_delta(up_t + ulong(row) * p.up_stride + p.up_offset,
                                    up_b + ulong(column) * p.up_rank, p.up_rank, lane);
  if (lane != 0) return;
  const ulong at = ulong(row) * 2 * p.columns + column;
  output[ulong(row) * p.columns + column] = lora_pair_value(sums[at], sums[at + p.columns], gd, ud);
}

// Use the same matrix operations as the separate wide finishers.
kernel void lora_pair_tile(device const float *sums [[buffer(0)]],
                           device const bfloat *gate_t [[buffer(1)]], device const bfloat *gate_b [[buffer(2)]],
                           device const bfloat *up_t [[buffer(3)]], device const bfloat *up_b [[buffer(4)]],
                           device bfloat *output [[buffer(5)]], constant LoraPairParams &p [[buffer(6)]],
                           uint2 tile [[threadgroup_position_in_grid]]) {
  const uint origin = tile.x * GGUF_STAGED_COLUMNS, row0 = tile.y * kLoraTileRows;
  auto gate = lora_matrix_delta(gate_t, gate_b, row0, p.gate_stride, p.gate_offset, p.gate_rank, p.columns, origin,
                                p.gate_rank != 0);
  auto up = lora_matrix_delta(up_t, up_b, row0, p.up_stride, p.up_offset, p.up_rank, p.columns, origin,
                              p.up_rank != 0);
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    if (!gate.is_valid_element(i)) continue;
    const auto index = gate.get_multidimensional_index(i);
    const uint row = row0 + index[1], column = origin + index[0];
    if (row >= p.rows || column >= p.columns) continue;
    const ulong at = ulong(row) * 2 * p.columns + column;
    output[ulong(row) * p.columns + column] = lora_pair_value(sums[at], sums[at + p.columns], gate[i], up[i]);
  }
}
