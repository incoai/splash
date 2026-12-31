#pragma once
#include <metal_stdlib>
using namespace metal;

// Where a SIMD lane's elements lie in the result of matmul2d(M, N, K, execution_simdgroup): with (x, y) = at(lane),
// element(r, j, N / Stride) + i is row y + 8 r and column x + Stride j + i, i < Run.

// Loops under unroll(disable) must stay rolled: unrolled, the copies of their operands spill registers.

// Apple10 and Apple11. Operands of matmul2d(16, N, K) use the same (x, y): left 4 (2 t + r) + i is row y + 8 r, right
// 4 (t N / 8 + j) + i column y + 8 j, both at input 16 t + x + i.
struct MatmulLaneQuads {
  static constexpr constant ushort Run = 4, Stride = 16;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) {
    return r / 2 * (8 * runs) + run * 8 + r % 2 * 4;
  }
  // Element e's column and row from (x, y). Not in 16 bits: with macOS 27's shader validation that gave wrong rows.
  static constexpr uint2 offset(uint e, uint runs) {
    return uint2(e / 8 % runs * Stride + e % 4, (e / (8 * runs) * 2 + e / 4 % 2) * 8);
  }
  // As many as a lane holds of `rows` rows, padding included.
  static constexpr ushort elements(ushort rows, ushort runs) { return (rows + 1) / 2 * (8 * runs); }
};
// Apple9. Its lanes hold no runs of four inputs, so its tiles stage their operands in threadgroup memory.
struct MatmulLanePairs {
  static constexpr constant ushort Run = 2, Stride = 8;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 4 + (lane & 1) * 2, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) { return r * 2 * runs + run * 2; }
  static constexpr ushort elements(ushort rows, ushort runs) { return rows * 2 * runs; }
};

// The bytes of `word` as operands `base` to `base` + 3 of an int8 product, two at a time: a word at a time macOS 26's
// compiler takes 40% longer over the experts' tiles, one at a time macOS 27's 4 to 8%.
template <class T> __attribute__((always_inline)) inline void int8_put(thread T &tensor, int base, uint word) {
  const char4 bytes = as_type<char4>(word);
  *reinterpret_cast<thread char2 *>(&tensor[base]) = bytes.xy;
  *reinterpret_cast<thread char2 *>(&tensor[base + 2]) = bytes.zw;
}

// Over the four lanes that hold a row's elements, which differ in bits 0 and 3 in either layout.
template <class Value> inline Value matmul_row_sum(Value value) {
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}
template <class Value> inline Value matmul_row_max(Value value) {
  value = max(value, simd_shuffle_xor(value, 1));
  return max(value, simd_shuffle_xor(value, 8));
}
