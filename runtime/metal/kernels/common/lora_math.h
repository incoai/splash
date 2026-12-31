#pragma once
#include "metal/kernels/common/gguf_staged_tile.h"

constant constexpr ushort kLoraTileRows = 32;

inline float lora_short_delta(device const bfloat *row, device const bfloat *b, uint rank, uint lane) {
  float correction = 0.0f;
  for (uint k = lane; k < rank; k += 8)
    correction += float(row[k]) * float(b[k]);
  correction += simd_shuffle_xor(correction, 4);
  correction += simd_shuffle_xor(correction, 2);
  correction += simd_shuffle_xor(correction, 1);
  return correction;
}

inline auto lora_matrix_delta(device const bfloat *t, device const bfloat *b, uint row0, uint stride,
                              uint offset, uint rank, uint columns, uint origin, bool enabled = true) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  using Matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
  constexpr auto descriptor = matmul2d_descriptor(kLoraTileRows, Cols, KS, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  auto acc = operation.template get_destination_cooperative_tensor<Matrix, Matrix, float>();
  gguf_zero(acc);
  if (enabled) {
    Matrix a(const_cast<device bfloat *>(t) + ulong(row0) * stride + offset,
             dextents<int, 2>{int(rank), kLoraTileRows}, array<int, 2>{1, int(stride)});
    Matrix weights(const_cast<device bfloat *>(b), dextents<int, 2>{int(rank), int(columns)},
                   array<int, 2>{1, int(rank)});
    for (uint step = 0; step < rank; step += KS) {
      auto x = a.template slice<KS, kLoraTileRows>(step, 0);
      auto w = weights.template slice<KS, Cols>(step, origin);
      operation.run(x, w, acc);
    }
  }
  return acc;
}
