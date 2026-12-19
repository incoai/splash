#pragma once
#include <metal_stdlib>
using namespace metal;

// Where a lane's elements lie of the destination of
// matmul2d(M, N, K, execution_simdgroup), by GPU family: of its rows y + 8 r,
// r < M / 8, the columns x + Stride j + i, i < Run, of run j, N / Stride runs
// a row, are elements element(r, j, N / Stride) + i, (x, y) = at(lane). A lane
// of Apple10 and Apple11 holds runs of four, one of Apple9 runs of two. A
// wrong layout permutes the product's rows and columns, which the kernels'
// tests against fp64 see (attention-variants, gguf-projection, gguf-moe).
// elements(rows, runs) is as many as a lane holds of `rows` rows, with those
// the family pads them by.
// Apple10 and Apple11 lay out the operands of matmul2d(16, N, K) by the same
// (x, y), in half, bfloat and int8 alike: left element 4 (2 t + r) + i is row
// y + 8 r, input 16 t + x + i, and right element 4 (t N / 8 + j) + i column
// y + 8 j, input 16 t + x + i, t < K / 16. So the projections' matrix tiles
// (gguf_matrix_tile.h, moe_matrix_tile.h, gguf_prefill_int8_tile.h), the GDN
// blocks and the message gates fill a lane's operands in registers; Apple9's
// lanes hold no runs of four inputs, so its tiles stage them in threadgroup
// memory instead.
struct MatmulLaneQuads {
  static constexpr constant ushort Run = 4, Stride = 16;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) {
    return r / 2 * (8 * runs) + run * 8 + r % 2 * 4;
  }
  // Element e's column and row from (x, y), element's inverse, in 32 bits: in
  // 16, macOS 27's shader validation gave the matrix tile's rows 8-15 of a
  // fragment other values (12-core M6: gguf-projection's matrix section,
  // qwen4-kernels' hyper-connection paths), though plain runs were right.
  static constexpr uint2 offset(uint e, uint runs) {
    return uint2(e / 8 % runs * Stride + e % 4, (e / (8 * runs) * 2 + e / 4 % 2) * 8);
  }
  static constexpr ushort elements(ushort rows, ushort runs) { return (rows + 1) / 2 * (8 * runs); }
};
struct MatmulLanePairs {
  static constexpr constant ushort Run = 2, Stride = 8;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 4 + (lane & 1) * 2, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) { return r * 2 * runs + run * 2; }
  static constexpr ushort elements(ushort rows, ushort runs) { return rows * 2 * runs; }
};

// Over the four lanes that hold a row's elements, which differ in bits 0 and 3
// in either layout: their values' sum and their largest.
inline float matmul_row_sum(float value) {
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}
inline float matmul_row_max(float value) {
  value = max(value, simd_shuffle_xor(value, 1));
  return max(value, simd_shuffle_xor(value, 8));
}
