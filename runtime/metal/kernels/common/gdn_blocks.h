#pragma once

#include "metal/kernels/common/gdn_solve.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// The prefill scan in blocks on the neural accelerators (Apple10, Apple11).
// matmul2d takes no fp32 there at their rate, so every fp32 operand enters as
// two half parts: the value rounded to half's 11 bits, then what that left,
// rounded again, which loses at most one unit of fp32's last place. The
// accelerator adds a product's sums to fp32 as exactly as a chain of fmas
// does (0.23 against 0.26 to 0.30 of 2^-24 of the summed magnitudes over 16
// to 128 terms, an M5 Pro and an M6 alike).
// Includers set `#pragma clang fp reassociate(off)`, which the parts need.

// The place of a lane in the layouts of matmul2d(16, 32, 16) on these
// families: x = 8 bit 3 + 4 bit 0 and y = 4 bit 4 + bits 1-2 of the lane. Its
// left operand's element 4r + i is row y + 8r, input x + i; its destination's
// element 8h + 4r + i row y + 8r, column x + 16h + i. So a lane's sums of one
// product are its elements of the next one's left operand, and neither the
// state nor its updates ever move between lanes.
inline ushort2 gdn_block_place(ushort lane) {
  return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// The two parts of a value that a scale has brought into half's range.
struct GdnHalfParts {
  half4 high, low;
  GdnHalfParts(float4 value) : high(half4(value)), low(half4(value - float4(high))) {}
};

// The powers of two that bring magnitudes of at most `most`, a row's each, to
// the top of half's range, below 2^15, and their inverses; a zero's are finite.
inline float2 gdn_half_scale(float2 most, thread float2 &inverse) {
  constexpr uint Top = 14;
  const uint2 exponent = clamp(as_type<uint2>(most) >> 23, uint2(Top + 1), uint2(254));
  inverse = as_type<float2>((exponent - Top) << 23);
  return as_type<float2>(min(uint2(254 + Top) - exponent, uint2(254)) << 23);
}

inline float gdn_largest(float4 value) {
  const float4 a = abs(value);
  return max(max(a.x, a.y), max(a.z, a.w));
}

// Over the four lanes that share rows y and y + 8.
inline float2 gdn_row_largest(float2 value) {
  value = max(value, simd_shuffle_xor(value, 1));
  return max(value, simd_shuffle_xor(value, 8));
}
inline float2 gdn_row_sum(float2 value) {
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}

// Four consecutive elements of an operand or a destination.
template <class T, class V> inline void gdn_put(thread T &tensor, ushort element, V value) {
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 4; ++i) tensor[element + i] = value[i];
}
template <class T> inline float4 gdn_four(thread T &tensor, ushort element) {
  return float4(tensor[element], tensor[element + 1], tensor[element + 2], tensor[element + 3]);
}

constant constexpr auto kGdnOuter =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto kGdnOuterFirst =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto kGdnUpdate =
    matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// A value head's block solved (gdn_solve_columns), in half parts.
inline void gdn_solve_block(threadgroup const float4 (&products)[2][kGdnBlockRows][kGdnBlockRows / 4],
                            device const float *decay, device const bfloat *beta, uint stride, uint live,
                            device GDNBlockSolution &solution, ushort lane) {
  float updates[kGdnBlockRows], outputs[kGdnBlockRows];
  gdn_solve_columns(products, decay, beta, stride, live, solution, lane, updates, outputs);
#pragma clang loop unroll(full)
  for (uint row = 0; row < 2 * kGdnBlockRows; ++row) {
    const float value = row < kGdnBlockRows ? updates[row] : outputs[row - kGdnBlockRows];
    float2 inverse;
    const float scaled = value * gdn_half_scale(float2(simd_max(abs(value))), inverse).x;
    if (lane == 0) solution.inverse[row] = inverse.x;
    const half high = half(scaled);
    solution.parts[0][row][lane] = high;
    solution.parts[1][row][lane] = half(scaled - float(high));
  }
}

// One simdgroup carries 16 rows of a value head's 128 x 128 state through the
// chunk, a block at a time, alone: it meets no other at a barrier. The state
// lives in the destinations of the update's products, which add to it in
// place, scaled by a power of two a row that keeps it in half's range: the
// scale follows a bound on the state's growth, |k| being at most one, so no
// pass looks for its largest value. Small parts' products run first, so that
// the sums round at full size once a pair. `keys` and `solutions` are the
// head's first block's, `key_stride` and `solution_stride` a block apart; the
// last block's keys are at `last_keys`, which a partial one's padding needs.
template <uint ValueHeads, class State>
inline void gdn_scan_blocks(device bfloat *keys, uint key_stride, device bfloat *last_keys,
                            device GDNBlockSolution *solutions, uint solution_stride, device const bfloat *values,
                            device const State *state_in, device State *state_out, device bfloat *output, uint tokens,
                            uint value_head, uint first_row, ushort lane) {
  constexpr uint HeadDim = 128, ValueWidth = ValueHeads * HeadDim, Block = kGdnBlockRows;
  static_assert(Block == 16, "a block's rows are the inputs of matmul2d(16, 32, 16)");
  const ushort2 at = gdn_block_place(lane);
  matmul2d<kGdnOuter, execution_simdgroup> outer;
  matmul2d<kGdnOuterFirst, execution_simdgroup> outer_first;
  matmul2d<kGdnUpdate, execution_simdgroup> update;
  // The keys then the queries of key columns 16h on, the keys of columns 32g on, and a solution's rows.
  const auto steps = [&](device bfloat *block, ushort h) {
    return tensor(block + 16 * h, extents<int, 16, 2 * Block>(), array<int, 2>{1, int(HeadDim)});
  };
  const auto columns = [&](device bfloat *block, ushort g) {
    return tensor(block + 32 * g, extents<int, 32, Block>(), array<int, 2>{1, int(HeadDim)});
  };
  const auto solution_rows = [&](device half *part) {
    return tensor(part, extents<int, Block, 2 * Block>(), array<int, 2>{1, int(Block)});
  };
  auto high = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto low = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto residual_high = outer.template get_left_input_cooperative_tensor<half, half, float>();
  auto residual_low = outer.template get_left_input_cooperative_tensor<half, half, float>();
  auto update_high = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto update_low = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
  using Columns = decltype(columns(keys, 0));
  // A cooperative tensor is no array element: the state's columns 32g on are tensor g of four.
#define GDN_STATE update.template get_destination_cooperative_tensor<decltype(update_high), Columns, float>()
  auto s0 = GDN_STATE, s1 = GDN_STATE, s2 = GDN_STATE, s3 = GDN_STATE;
#undef GDN_STATE
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    fn(ushort(1), s1);
    fn(ushort(2), s2);
    fn(ushort(3), s3);
  };
  const auto cell = [&](ushort r, ushort h) {
    return (ulong(value_head) * HeadDim + first_row + at.y + 8 * r) * HeadDim + 16 * h + at.x;
  };
  float2 bound = 0.0f, inverse;
  each([&](ushort g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
    for (ushort h = 0; h < 2; ++h)
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        const float4 value =
            float4(*reinterpret_cast<device const vec<State, 4> *>(state_in + cell(r, 2 * g + h)));
        bound[r] = max(bound[r], gdn_largest(value));
        gdn_put(s, 8 * h + 4 * r, value);
      }
  });
  bound = gdn_row_largest(bound);
  {
    const float2 scale = gdn_half_scale(bound, inverse);
    each([&](ushort, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort e = 0; e < 16; ++e) s[e] *= scale[(e >> 2) & 1];
    });
  }
  const uint last = tokens - 1;
  float carry = 0.0f;
  for (uint first = 0; first < tokens; first += Block, keys += key_stride, solutions += solution_stride) {
    device bfloat *block = first + Block >= tokens ? last_keys : keys;
    // [M | O] = S [K Q]'
    auto sums = outer.template get_destination_cooperative_tensor<decltype(high), decltype(steps(block, 0)), float>();
    each([&](ushort g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort h = 0; h < 2; ++h) {
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
          const GdnHalfParts parts(gdn_four(s, 8 * h + 4 * r));
          gdn_put(high, 4 * r, parts.high);
          gdn_put(low, 4 * r, parts.low);
        }
        auto right = steps(block, 2 * g + h);
        if (g == 0 && h == 0) outer_first.run(low, right, sums);
        else outer.run(low, right, sums);
        outer.run(high, right, sums);
      }
    });
    // R = V - A M, then [U | O1] = R [C | Y]'. A row's residuals share a
    // scale, so each is exact to 2^-39 of the row's largest in the block. A
    // value the block's later tokens write over under the same key leaves more,
    // some 2^-24 of itself until the next block, as the coefficients round: the
    // scan by rows reads what its rounding left and writes that over too. Where
    // a head falls silent so after values of 46, the loudest in 19 million
    // value rows of the 27B's and the 35B's, the gate's norm hands on an error
    // of 5e-4; after some 350 it is 2^-8, what rounding the outputs to bf16 may
    // err by. A value that is not finite spoils its state row's outputs from
    // the block's first token on, as even a coefficient of zero times it is a
    // NaN.
    const float4 decay = *reinterpret_cast<device const float4 *>(solutions->decay + at.x);
    float4 outputs[2], updates[2];
    float2 unit;
    {
      float4 residual[2];
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        float4 value;
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i)
          value[i] = float(values[ulong(min(first + at.x + i, last)) * ValueWidth + value_head * HeadDim + first_row +
                                  at.y + 8 * r]);
        residual[r] = fma(-decay * inverse[r], gdn_four(sums, 4 * r), value);
        outputs[r] = gdn_four(sums, 8 + 4 * r) * inverse[r];
      }
      const float2 scale =
          gdn_half_scale(gdn_row_largest(float2(gdn_largest(residual[0]), gdn_largest(residual[1]))), unit);
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        const GdnHalfParts parts(residual[r] * scale[r]);
        gdn_put(residual_high, 4 * r, parts.high);
        gdn_put(residual_low, 4 * r, parts.low);
      }
    }
    {
      auto rows_high = solution_rows(solutions->parts[0][0]), rows_low = solution_rows(solutions->parts[1][0]);
      auto solved =
          outer.template get_destination_cooperative_tensor<decltype(residual_high), decltype(rows_high), float>();
      outer_first.run(residual_low, rows_low, solved);
      outer.run(residual_low, rows_high, solved);
      outer.run(residual_high, rows_low, solved);
      outer.run(residual_high, rows_high, solved);
      const float4 update_unit = *reinterpret_cast<device const float4 *>(solutions->inverse + at.x),
                   output_unit = *reinterpret_cast<device const float4 *>(solutions->inverse + Block + at.x);
      // One unit at a time: their product may underflow where the sums' does not.
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        updates[r] = gdn_four(solved, 4 * r) * update_unit * unit[r];
        outputs[r] = fma(decay, outputs[r], gdn_four(solved, 8 + 4 * r) * output_unit * unit[r]);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i)
          if (first + at.x + i < tokens)
            output[ulong(first + at.x + i) * ValueWidth + value_head * HeadDim + first_row + at.y + 8 * r] =
                bfloat(outputs[r][i]);
      }
    }
    // S = A S + U K
    const float end = solutions->decay[Block - 1], rest = solutions->decay_rest + carry * end, decayed = end + rest;
    carry = decayed > 0.0f ? (rest - (decayed - end)) / decayed : 0.0f;
    const float2 grown = gdn_row_sum(float2(dot(abs(updates[0]), 1.0f), dot(abs(updates[1]), 1.0f)));
    // Half holds twice what the scale lets the bound reach, which covers the
    // hundredth a key's norm may pass one by and every rounding.
    bound = bound * decayed + grown;
    // The two scales' product overflows only where a decay of zero leaves a row
    // nothing.
    float2 next_inverse;
    const float2 next_scale = gdn_half_scale(bound, next_inverse),
                 keep = decayed * min(inverse * next_scale, float2(MAXFLOAT));
#pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
      const GdnHalfParts parts(updates[r] * next_scale[r]);
      gdn_put(update_high, 4 * r, parts.high);
      gdn_put(update_low, 4 * r, parts.low);
    }
    each([&](ushort g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort e = 0; e < 16; ++e) s[e] *= keep[(e >> 2) & 1];
      auto right = columns(block, g);
      update.run(update_low, right, s);
      update.run(update_high, right, s);
    });
    inverse = next_inverse;
  }
  each([&](ushort g, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
    for (ushort h = 0; h < 2; ++h)
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        *reinterpret_cast<device vec<State, 4> *>(state_out + cell(r, 2 * g + h)) =
            vec<State, 4>(gdn_four(s, 8 * h + 4 * r) * inverse[r]);
      }
  });
}
