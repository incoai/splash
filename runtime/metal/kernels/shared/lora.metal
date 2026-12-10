#pragma clang fp reassociate(off)
#include "metal/abi/Lora.h"

#include <metal_stdlib>

using namespace metal;

static uint lora_source_row(constant LoraMergeParams &p, uint row) {
  if (p.reversed) return p.total_rows - 1 - row;
  if (row < p.from) return row;
  const uint head = (row - p.from) / p.head_rows;
  return p.from +
         ((head % p.value_heads_per_key) * p.key_heads + head / p.value_heads_per_key) * p.head_rows +
         (row - p.from) % p.head_rows;
}

template <class Output>
static inline void lora_merge_element(device const float *base,
                                      device Output *out,
                                      device const bfloat *a_transposed,
                                      device const bfloat *b,
                                      constant LoraMergeParams &p,
                                      uint index) {
  if (ulong(index) >= ulong(p.rows) * p.inputs) return;
  const uint row = index / p.inputs, k = index % p.inputs;
  device const bfloat *ar = a_transposed + ulong(k) * p.rank;
  device const bfloat *br =
      b + (ulong(p.b_row_base) + ulong(lora_source_row(p, p.image_row_base + row))) * p.rank;
  float sum = 0.0f;
  for (uint r = 0; r < p.rank; ++r) sum = fma(float(ar[r]), float(br[r]), sum);
  const ulong at = ulong(row) * p.inputs + k;
  out[at] = Output(fma(p.scale, sum, base[at]));
}

kernel void lora_merge_bf16(device const float *base [[buffer(0)]],
                            device bfloat *out [[buffer(1)]],
                            device const bfloat *a_transposed [[buffer(2)]],
                            device const bfloat *b [[buffer(3)]],
                            constant LoraMergeParams &p [[buffer(4)]],
                            uint index [[thread_position_in_grid]]) {
  lora_merge_element(base, out, a_transposed, b, p, index);
}

kernel void lora_merge_f32(device const float *base [[buffer(0)]],
                           device float *out [[buffer(1)]],
                           device const bfloat *a_transposed [[buffer(2)]],
                           device const bfloat *b [[buffer(3)]],
                           constant LoraMergeParams &p [[buffer(4)]],
                           uint index [[thread_position_in_grid]]) {
  lora_merge_element(base, out, a_transposed, b, p, index);
}
