#pragma once
#include <metal_stdlib>
using namespace metal;

// Where a lane's elements lie of the destination of
// matmul2d(M, N, K, execution_simdgroup), N 32 or 48 columns, by GPU family: of
// its rows y + 8 r, r < M / 8, the columns x + Stride j + i, i < Run, of run
// j, N / Stride runs a row, are elements element(r, j, N / Stride) + i. A lane
// of Apple10 and Apple11 holds runs of four, one of Apple9 runs of two. A
// wrong layout permutes the product's rows and columns; the attention's tests
// against fp64 see it. elements(rows, runs) is as many as a lane holds of
// `rows` rows, with those the family pads them by.
struct MatmulLaneQuads {
  static constexpr constant ushort Run = 4, Stride = 16;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) {
    return r / 2 * (8 * runs) + run * 8 + r % 2 * 4;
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
