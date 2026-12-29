// A prompt's delta product on the neural accelerators, and its gate for every GPU.
#include "metal/kernels/common/delta_product.h"
#include "metal/kernels/common/matmul_lanes.h"

// A simdgroup gates DELTA_PRODUCT_GATE_VALUES of a row, two heads a span of 128, four values a lane. The grid is the
// rows' tasks, over any number of simdgroups a threadgroup.
kernel void delta_product_gate(device const bfloat *outputs [[buffer(0)]], device const bfloat *packed [[buffer(1)]],
                               device const float *norm [[buffer(2)]], device bfloat *hidden [[buffer(3)]],
                               constant GDNGatePrefillParams &params [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]],
                               ushort simdgroups [[simdgroups_per_threadgroup]],
                               ushort simd_group [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint Spans = DELTA_PRODUCT_GATE_VALUES / 128;
  const uint width = kHeads * kValue, row_tasks = (width - 1) / DELTA_PRODUCT_GATE_VALUES + 1;
  const uint task = group * simdgroups + simd_group, row = task / row_tasks, first = task % row_tasks * Spans;
  if (row >= params.rows) return;
#pragma unroll
  for (uint span = 0; span < Spans; ++span) {
    const uint column = (first + span) * 128 + 4 * lane;
    const bool live = column < width;
    float4 y = 0.0f, z = 0.0f, weight = 0.0f;
    if (live) {
      y = float4(*reinterpret_cast<device const bfloat4 *>(outputs + ulong(row) * width + column));
      z = float4(*reinterpret_cast<device const bfloat4 *>(packed + ulong(row) * kPackedWidth + kChannels + column));
      weight = float4(*reinterpret_cast<device const float4 *>(norm + column));
    }
    const bfloat4 x = delta_gated_norm(y, z, weight);
    if (live) *reinterpret_cast<device bfloat4 *>(hidden + ulong(row) * width + column) = x;
  }
}

// Only past the headers that other kernels share: the library links one copy of a function for all.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/delta_blocks.h"
#include "metal/kernels/common/gdn_blocks.h"

template <int Columns, int Inputs, bool TransposeRight, bool First = false>
constant constexpr auto kDeltaProduct =
    matmul2d_descriptor(16, Columns, Inputs, false, TransposeRight, false,
                        First ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate);

// The Path of delta_blocks.h on the neural accelerators. The products of a block wait for one another, so a threadgroup
// shares sixteen rows of a head's state: a simdgroup, `part`, has 32 of the key columns and finds one of the four tiles
// of sixteen of a block's columns.
struct DeltaAccelerators {
  static constexpr constant uint GroupRows = 16;
  static constexpr constant ushort Parts = kKey / 32, StepTiles = kBlockSteps / 16;
  static_assert(Parts == kBlockSimdgroups && Parts == kBlockColumns / 16, "a part finds a tile of columns");
  // Each lane's values of a tile.
  using Tile = float4[32][2];
  struct Exchange {
    // The other parts' sums for a tile; its part then leaves its residuals in the first's place.
    Tile sums[Parts][Parts - 1];
    Tile updates[StepTiles];
  };

  // Each column is the sum of two half parts, scaled by a power of two to the top of half's range, which `inverse`
  // undoes. A tile's columns lie together, their high parts first.
  struct Solution {
    float inverse[kBlockColumns];
    half parts[Parts][2][kBlockSteps][16];
  };

  static void products(device DeltaBlock<Solution> &block, threadgroup DeltaSolveScratch &scratch, ushort simd_group,
                       ushort lane) {
    auto left = tensor(block.vectors[16 * simd_group], extents<int, kKey, 16>(), array<int, 2>{1, kKey});
    auto right = tensor(block.vectors[0], extents<int, kKey, kBlockSteps>(), array<int, 2>{1, kKey});
    matmul2d<kDeltaProduct<kBlockSteps, kKey, true, true>, execution_simdgroup> op;
    auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
    op.run(left, right, sums);
    const ushort2 at = MatmulLaneQuads::at(lane);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 2 * StepTiles; ++i) {
      const ushort row = 16 * simd_group + at.y + 8 * (i % 2), step = i / 2 * 16 + at.x;
      threadgroup const float *decays = scratch.decays[delta_token(row)];
      scratch.products[row][step / 4] =
          gdn_four(sums, 4 * i) * float4(decays[step / kUpdates], decays[(step + 1) / kUpdates],
                                         decays[(step + 2) / kUpdates], decays[(step + 3) / kUpdates]);
    }
  }

  static void store(thread const float2 (&solved)[kSolveTiles], device Solution &solution, ushort m,
                    sgmatrix::Lane at) {
    float2 most = 0.0f, inverse;
#pragma clang loop unroll(full)
    for (ushort n = 0; n < kSolveTiles; ++n) most = max(most, abs(solved[n]));
    // A row's lanes differ in the same bits as those of a product's destination.
    const float scale = gdn_half_scale(matmul_row_max(max(most.x, most.y)), inverse).x;
    const ushort column = 8 * m + at.fm;
    if (at.fn == 0) solution.inverse[column] = inverse.x;
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 2 * kSolveTiles; ++i) {
      // The scan reads no more of the first two parts.
      if (m < 4 && i >= 8) break;
      const float value = solved[i / 2][i % 2] * scale;
      const half high = half(value);
      const ushort step = i / 2 * 8 + at.fn + i % 2;
      solution.parts[column / 16][0][step][column % 16] = high;
      solution.parts[column / 16][1][step][column % 16] = half(value - float(high));
    }
  }

  // The state stays in the products' destination, scaled per row by a power of two. matmul2d is slow with fp32
  // operands, so each enters as the sum of two halves. K = 48 gives zeros on macOS 27.0, so steps go by 32 and 16.
  // Value i of a lane is of columns 16 (i / 2) on and rows 8 (i % 2) on.
  template <class State>
  static void scan(uint tokens, device DeltaBlock<Solution> *block, device const State *state_in,
                   device State *state_out, device bfloat *output, threadgroup Exchange &exchange, uint head,
                   uint first_row, ushort part, ushort lane) {
    const ushort2 at = MatmulLaneQuads::at(lane);
    const uint first_column = 32 * part, value_row = head * kValue + first_row + at.y;
    matmul2d<kDeltaProduct<kBlockColumns, 32, true, true>, execution_simdgroup> outer_first;
    matmul2d<kDeltaProduct<kBlockColumns, 32, true>, execution_simdgroup> outer;
    matmul2d<kDeltaProduct<16, 32, false, true>, execution_simdgroup> solve_first;
    matmul2d<kDeltaProduct<16, 32, false>, execution_simdgroup> solve;
    matmul2d<kDeltaProduct<16, 16, false>, execution_simdgroup> solve_last;
    matmul2d<kDeltaProduct<32, 32, false>, execution_simdgroup> update;
    matmul2d<kDeltaProduct<32, 16, false>, execution_simdgroup> update_last;
    const auto columns = [&] {
      return tensor(block->vectors[0] + first_column, extents<int, 32, kBlockColumns>(), array<int, 2>{1, kKey});
    };
    const auto keys = [&] {
      return tensor(block->vectors[0] + first_column, extents<int, 32, 32>(), array<int, 2>{1, kKey});
    };
    const auto last_keys = [&] {
      return tensor(block->vectors[32] + first_column, extents<int, 32, 16>(), array<int, 2>{1, kKey});
    };
    const auto coefficients = [&](ushort low) {
      return tensor(block->solution.parts[part][low][0], extents<int, 16, 32>(), array<int, 2>{1, 16});
    };
    const auto last_coefficients = [&](ushort low) {
      return tensor(block->solution.parts[part][low][32], extents<int, 16, 16>(), array<int, 2>{1, 16});
    };
#define DELTA_LEFT(Op, Right) Op.template get_left_input_cooperative_tensor<half, Right, float>()
    auto high = DELTA_LEFT(outer, bfloat), low = DELTA_LEFT(outer, bfloat);
    auto residual_high = DELTA_LEFT(solve, half), residual_low = DELTA_LEFT(solve, half);
    auto last_residual_high = DELTA_LEFT(solve_last, half), last_residual_low = DELTA_LEFT(solve_last, half);
    auto update_high = DELTA_LEFT(update, bfloat), update_low = DELTA_LEFT(update, bfloat);
    auto last_update_high = DELTA_LEFT(update_last, bfloat), last_update_low = DELTA_LEFT(update_last, bfloat);
#undef DELTA_LEFT
    const auto put = [](thread auto &highs, thread auto &lows, ushort i, float4 value) {
      const GdnHalfParts parts(value);
      gdn_put(highs, 4 * i, parts.high);
      gdn_put(lows, 4 * i, parts.low);
    };
    const auto cell = [&](ushort i) {
      return ulong(value_row + 8 * (i % 2)) * kKey + first_column + 16 * (i / 2) + at.x;
    };
    auto state =
        update.template get_destination_cooperative_tensor<decltype(update_high), decltype(keys()), float>();
    float2 bound = 0.0f, inverse;
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
      const float4 value = float4(*reinterpret_cast<device const vec<State, 4> *>(state_in + cell(i)));
      bound[i % 2] = max(bound[i % 2], gdn_largest(value));
      gdn_put(state, 4 * i, value);
    }
    bound = matmul_row_max(bound);
    const float2 first_scale = gdn_half_scale(bound, inverse);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) gdn_put(state, 4 * i, gdn_four(state, 4 * i) * first_scale[i % 2]);
    float carry = 0.0f;
    for (uint first = 0; first < tokens; first += kBlockTokens, block += kHeads) {
      // [M | O] = S [K Q]'
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 4; ++i) put(high, low, i, gdn_four(state, 4 * i));
      auto vectors = columns();
      auto sums = outer.template get_destination_cooperative_tensor<decltype(high), decltype(vectors), float>();
      outer_first.run(low, vectors, sums);
      outer.run(high, vectors, sums);
      float4 memory[2];
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 2 * Parts; ++i) {
        const float4 value = gdn_four(sums, 4 * i) * inverse[i % 2];
        if (i / 2 == part) memory[i % 2] = value;
        else exchange.sums[i / 2][(Parts - 1 + part - i / 2) % Parts][lane][i % 2] = value;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 2 * (Parts - 1); ++i) memory[i % 2] += exchange.sums[part][i / 2][lane][i % 2];
      // R = V - A M, then [U | O1] = R [C | Y].
      const float4 decay = *reinterpret_cast<device const float4 *>(block->decays + 16 * part + at.x);
      if (part < StepTiles)
#pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r)
          exchange.sums[part][0][lane][r] =
              fma(-decay, memory[r], block->template row_values<4>(16 * part + at.x, first_row + at.y + 8 * r));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // A row's residuals share a scale, which loses only the last bits of small ones beside a large one. A value that
      // is not finite spoils its row's outputs from the block's first token on.
      float4 values[2 * StepTiles];
      float2 most = 0.0f, unit;
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 2 * StepTiles; ++i) {
        values[i] = exchange.sums[i / 2][0][lane][i % 2];
        most[i % 2] = max(most[i % 2], gdn_largest(values[i]));
      }
      const float2 scale = gdn_half_scale(matmul_row_max(most), unit);
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 2 * StepTiles; ++i) {
        if (i < 4) put(residual_high, residual_low, i, values[i] * scale[i % 2]);
        else put(last_residual_high, last_residual_low, i - 4, values[i] * scale[i % 2]);
      }
      auto rows_high = coefficients(0), rows_low = coefficients(1);
      auto solved =
          solve.template get_destination_cooperative_tensor<decltype(residual_high), decltype(rows_high), float>();
      // The product of the two low halves is below the sums' last bit.
      solve_first.run(residual_low, rows_high, solved);
      solve.run(residual_high, rows_low, solved);
      solve.run(residual_high, rows_high, solved);
      // The first two parts have no coefficients of later steps.
      if (part >= 2) {
        auto last_high = last_coefficients(0), last_low = last_coefficients(1);
        solve_last.run(last_residual_low, last_high, solved);
        solve_last.run(last_residual_high, last_low, solved);
        solve_last.run(last_residual_high, last_high, solved);
      }
      const float4 column_unit = *reinterpret_cast<device const float4 *>(block->solution.inverse + 16 * part + at.x);
#pragma clang loop unroll(full)
      for (ushort r = 0; r < 2; ++r) {
        // One unit at a time: their product may underflow where the sums' does not.
        const float4 value = gdn_four(solved, 4 * r) * column_unit * unit[r];
        if (part < StepTiles) {
          exchange.updates[part][lane][r] = value;
          continue;
        }
        const float4 result = fma(decay, memory[r], value);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i)
          if (first + at.x + i < tokens)
            output[ulong(first + at.x + i) * (kHeads * kValue) + value_row + 8 * r] = bfloat(result[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // S = A S + U K
      float2 grown = 0.0f;
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 2 * StepTiles; ++i) {
        values[i] = exchange.updates[i / 2][lane][i % 2];
        grown[i % 2] += dot(abs(values[i]), 1.0f);
      }
      const DeltaBlockDecay block_decay = delta_block_decay(*block, carry);
      carry = block_decay.carry;
      // Half holds twice what the scale lets the bound reach, which covers rounding and keys slightly longer than one.
      bound = bound * block_decay.decay + matmul_row_sum(grown);
      // The product overflows only where a decay of zero leaves the row nothing.
      float2 next_inverse;
      const float2 next_scale = gdn_half_scale(bound, next_inverse),
                   keep = block_decay.decay * min(inverse * next_scale, float2(MAXFLOAT));
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 2 * StepTiles; ++i) {
        if (i < 4) put(update_high, update_low, i, values[i] * next_scale[i % 2]);
        else put(last_update_high, last_update_low, i - 4, values[i] * next_scale[i % 2]);
      }
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 4; ++i) gdn_put(state, 4 * i, gdn_four(state, 4 * i) * keep[i % 2]);
      auto steps = keys();
      auto last_steps = last_keys();
      update.run(update_low, steps, state);
      update_last.run(last_update_low, last_steps, state);
      update.run(update_high, steps, state);
      update_last.run(last_update_high, last_steps, state);
      inverse = next_inverse;
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i)
      *reinterpret_cast<device vec<State, 4> *>(state_out + cell(i)) =
          vec<State, 4>(gdn_four(state, 4 * i) * inverse[i % 2]);
  }
};

DELTA_BLOCKS_KERNEL(delta_product_blocks, DeltaAccelerators, float)
DELTA_BLOCKS_KERNEL(delta_product_blocks_bf16_state, DeltaAccelerators, bfloat)
