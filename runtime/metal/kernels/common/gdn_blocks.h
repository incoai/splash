#pragma once

#include "metal/kernels/common/gdn_solve.h"
#include "metal/kernels/common/matmul_lanes.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// The prefill scan in blocks on the neural accelerators. matmul2d is slow with fp32 operands there, so each enters as
// the sum of two halves. Includers must set `#pragma clang fp reassociate(off)`, or the split is lost.

// Lane (x, y) of matmul2d(16, 32, 16) holds element 4r + i of the left operand at row y + 8r, input x + i, and element
// 8h + 4r + i of the destination at row y + 8r, column x + 16h + i, so no value ever moves between lanes.

// Scale the value into half's range first.
struct GdnHalfParts {
  half4 high, low;
  GdnHalfParts(float4 value) : high(half4(value)), low(half4(value - float4(high))) {}
};

// Powers of two that bring magnitudes of at most `most` just below 2^15, and their inverses; finite for zero too.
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
constant constexpr auto kGdnUpdateFirst =
    matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto kGdnProducts =
    matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);

// The Path of gdn_solve.h for this scan.
struct GdnAccelerators {
  using Solution = GDNBlockSolution;

  static void products(threadgroup bfloat *keys, threadgroup GdnBlockProducts &products, ushort simd_group,
                       ushort lane) {
    if (simd_group > 1) return;
    const auto rows = [&](uint part) {
      return tensor(keys + part * kGdnBlockRows * 128, extents<int, 128, 16>(), array<int, 2>{1, 128});
    };
    auto left = rows(0), right = rows(simd_group);
    matmul2d<kGdnProducts, execution_simdgroup> op;
    auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
    op.run(left, right, sums);
    const ushort2 at = MatmulLaneQuads::at(lane);
#pragma clang loop unroll(full)
    for (ushort e = 0; e < 8; ++e)
      reinterpret_cast<threadgroup float *>(products[simd_group][at.x + e % 4])[at.y + 8 * (e / 4)] = sums[e];
  }

  // One scale per column, a token's coefficients.
  static void store(GdnTiles updates, GdnTiles outputs, device Solution &solution, sgmatrix::Lane at) {
    const auto put = [&](ushort part, GdnTiles tiles) {
      const auto place = [&](ushort n, float2 above, float2 below) {
        float2 most = max(abs(above), abs(below)), inverse;
        most = max(most, simd_shuffle_xor(most, 2));
        most = max(most, simd_shuffle_xor(most, 4));
        most = max(most, simd_shuffle_xor(most, 16));
        const float2 scale = gdn_half_scale(most, inverse);
        const ushort column = kGdnBlockRows * part + kGdnTileRows * n + at.fn;
        const auto parts = [&](ushort row, float2 value) {
          value *= scale;
          const half2 high = half2(value);
          *reinterpret_cast<device half2 *>(&solution.parts[0][row][column]) = high;
          *reinterpret_cast<device half2 *>(&solution.parts[1][row][column]) = half2(value - float2(high));
        };
        parts(at.fm, above);
        parts(kGdnTileRows + at.fm, below);
        if (at.fm == 0) *reinterpret_cast<device float2 *>(solution.inverse + column) = inverse;
      };
      place(0, tiles.tile00, 0.0f);
      place(1, tiles.tile01, tiles.tile11);
    };
    put(0, updates);
    put(1, outputs);
  }
};

// What two simdgroups that share a group of state rows pass each other. By turns, as one may still read a block's
// values while the other writes the next one's.
template <uint Parts> struct GdnScanExchange {
  float4 passed[2][Parts][32][5];
};
template <> struct GdnScanExchange<1> {};

// One simdgroup carries its rows of a value head's 128 x 128 state through the chunk; the state stays in the products'
// destinations, scaled per row by a power of two. With two Parts each simdgroup takes half of the key columns.
template <uint KeyHeads, uint ValueHeads, uint Parts, class State>
inline void gdn_scan_blocks(GdnConvRows rows, device const bfloat *conv_weights, device bfloat *block,
                            device GDNBlockSolution *solutions, device const State *state_in, device State *state_out,
                            device bfloat *output, threadgroup GdnScanExchange<Parts> &exchange, uint value_head,
                            uint first_row, ushort simd_group, ushort lane) {
  constexpr uint HeadDim = 128, ValueWidth = ValueHeads * HeadDim, Block = kGdnBlockRows;
  static_assert(Parts == 1 || Parts == 2, "a simdgroup carries its rows' key columns or half of them");
  const ushort part = Parts == 1 ? 0 : simd_group;
  const uint first_column = HeadDim / 2 * part;
  // The groups of eight state rows whose values it convolves and whose outputs it stores.
  constexpr ushort Own = 2 / Parts;
  static_assert(SPLASH_GDN_BLOCK_SCAN_STATE_ROWS == 16, "a simdgroup's state rows are matmul2d(16, 32, 16)'s rows");
  static_assert(Block == 16, "a block's rows are the inputs of matmul2d(16, 32, 16)");
  const ushort2 at = MatmulLaneQuads::at(lane);
  const uint value_row = value_head * HeadDim + first_row + at.y, channel = 2 * KeyHeads * HeadDim + value_row;
  matmul2d<kGdnOuter, execution_simdgroup> outer;
  matmul2d<kGdnOuterFirst, execution_simdgroup> outer_first;
  matmul2d<kGdnUpdate, execution_simdgroup> update;
  matmul2d<kGdnUpdateFirst, execution_simdgroup> update_first;
  // steps: the keys, then the queries, of key columns 16h on; columns: the keys of columns 32g on.
  const auto steps = [&](device bfloat *block, ushort h) {
    return tensor(block + first_column + 16 * h, extents<int, 16, 2 * Block>(), array<int, 2>{1, int(HeadDim)});
  };
  const auto columns = [&](device bfloat *block, ushort g) {
    return tensor(block + first_column + 32 * g, extents<int, 32, Block>(), array<int, 2>{1, int(HeadDim)});
  };
  const auto solution_rows = [&](device half *part) {
    return tensor(part, extents<int, 2 * Block, Block>(), array<int, 2>{1, 2 * int(Block)});
  };
  auto high = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto low = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto residual_high = update.template get_left_input_cooperative_tensor<half, half, float>();
  auto residual_low = update.template get_left_input_cooperative_tensor<half, half, float>();
  auto update_high = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto update_low = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
  using Columns = decltype(columns(block, 0));
  // A cooperative tensor cannot be an array element, so the state's columns 32g on are tensor g of four.
#define GDN_STATE update.template get_destination_cooperative_tensor<decltype(update_high), Columns, float>()
  auto s0 = GDN_STATE, s1 = GDN_STATE, s2 = GDN_STATE, s3 = GDN_STATE;
#undef GDN_STATE
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    fn(ushort(1), s1);
    if constexpr (Parts == 1) {
      fn(ushort(2), s2);
      fn(ushort(3), s3);
    }
  };
  const auto cell = [&](ushort r, ushort h) {
    return ulong(value_row + 8 * r) * HeadDim + first_column + 16 * h + at.x;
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
  bound = matmul_row_max(bound);
  {
    const float2 scale = gdn_half_scale(bound, inverse);
    each([&](ushort, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort e = 0; e < 16; ++e) s[e] *= scale[(e >> 2) & 1];
    });
  }
  float4 weights[Own];
#pragma clang loop unroll(full)
  for (ushort r = 0; r < Own; ++r)
    weights[r] = float4(*reinterpret_cast<device const bfloat4 *>(
        conv_weights + (channel + 8 * (part + r)) * SPLASH_GDN_CONVOLUTION_TAPS));
  float carry = 0.0f;
  for (uint first = 0; first < rows.tokens;
       first += Block, block += KeyHeads * (SPLASH_GDN_KEY_BLOCK_BYTES / 2), solutions += ValueHeads) {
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
    // R = V - A M, then [U | O1] = R [C | Y]. A row's residuals share a scale, which loses only the last bits of small
    // ones beside a large one. A value that is not finite spoils its row's outputs from the block's first token on.
    const float4 key_decay = *reinterpret_cast<device const float4 *>(solutions->decays + 2 * at.x);
    float4 outputs[2], updates[2];
    float2 unit;
    {
      float4 residual[2];
      const auto values = [&](ushort r) {
        return gdn_conv_tokens<4>(rows, weights[r], channel + 8 * (part + r), first + at.x);
      };
      if constexpr (Parts == 1) {
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
          const float4 value = values(r);
          residual[r] = fma(-key_decay * inverse[r], gdn_four(sums, 4 * r), value);
          outputs[r] = gdn_four(sums, 8 + 4 * r) * inverse[r];
        }
      } else {
        const float4 value = values(0);
        float4 memory[2];
        const uint turn = first / Block % 2;
        threadgroup float4 *own = exchange.passed[turn][part][lane];
        threadgroup const float4 *other = exchange.passed[turn][1 - part][lane];
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
          own[r] = memory[r] = gdn_four(sums, 4 * r) * inverse[r];
          own[2 + r] = outputs[r] = gdn_four(sums, 8 + 4 * r) * inverse[r];
        }
        own[4] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
          residual[r] = fma(-key_decay, memory[r] + other[r], r == part ? value : other[4]);
          outputs[r] += other[2 + r];
        }
      }
      const float2 scale =
          gdn_half_scale(matmul_row_max(float2(gdn_largest(residual[0]), gdn_largest(residual[1]))), unit);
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
          update.template get_destination_cooperative_tensor<decltype(residual_high), decltype(rows_high), float>();
      update_first.run(residual_low, rows_low, solved);
      update.run(residual_low, rows_high, solved);
      update.run(residual_high, rows_low, solved);
      update.run(residual_high, rows_high, solved);
      // The queries' decays are read only here: held across the products they cost the halved scan 7%.
      const float4 update_unit = *reinterpret_cast<device const float4 *>(solutions->inverse + at.x),
                   output_unit = *reinterpret_cast<device const float4 *>(solutions->inverse + Block + at.x),
                   query_decay = *reinterpret_cast<device const float4 *>(solutions->decays + 2 * at.x + 4);
      // One unit at a time: their product may underflow where the sums' does not.
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        updates[r] = gdn_four(solved, 4 * r) * update_unit * unit[r];
        outputs[r] = fma(query_decay, outputs[r], gdn_four(solved, 8 + 4 * r) * output_unit * unit[r]);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i)
          if (ushort(r - part) < Own && first + at.x + i < rows.tokens)
            output[ulong(first + at.x + i) * ValueWidth + value_row + 8 * r] = bfloat(outputs[r][i]);
      }
    }
    // S = A S + U K
    const GdnBlockDecay block_decay = gdn_block_decay(*solutions, carry);
    const float decayed = block_decay.decay;
    carry = block_decay.carry;
    const float2 grown = matmul_row_sum(float2(dot(abs(updates[0]), 1.0f), dot(abs(updates[1]), 1.0f)));
    // Half holds twice what the scale lets the bound reach, which covers rounding and keys slightly longer than one.
    bound = bound * decayed + grown;
    // The product overflows only where a decay of zero leaves the row nothing.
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
