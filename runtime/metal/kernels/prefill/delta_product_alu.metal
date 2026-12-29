// A prompt's delta product for GPUs without neural accelerators.
#include "metal/kernels/common/delta_product.h"
#include "metal/kernels/common/sgmatrix.h"

// Only past the headers that other kernels share: the library links one copy of a function for all.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/delta_blocks.h"

// The Path of delta_blocks.h on the ALUs. A simdgroup scans eight rows of a head's state and meets no barrier.
struct DeltaAlus {
  static constexpr constant uint GroupRows = 8 * kBlockSimdgroups;
  static constexpr constant ushort ColumnTiles = kBlockColumns / 8, StepTiles = kBlockSteps / 8, KeyTiles = kKey / 8;
  struct Exchange {};
  // [n][m] is the tile of columns 8 n on and steps 8 m on.
  struct Solution {
    float tiles[ColumnTiles][StepTiles][8][8];
  };

  static void products(device const DeltaBlock<Solution> &block, threadgroup DeltaSolveScratch &scratch,
                       ushort simd_group, ushort lane) {
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 2; ++i) {
      const ushort tile = 2 * simd_group + i, row = 8 * tile + at.fm;
      float2 left[KeyTiles];
#pragma clang loop unroll(full)
      for (ushort k = 0; k < KeyTiles; ++k)
        left[k] = float2(*reinterpret_cast<device const bfloat2 *>(&block.vectors[row][8 * k + at.fn]));
#pragma clang loop unroll(full)
      for (ushort m = 0; m < StepTiles; ++m) {
        if (m >= delta_reach(tile)) continue;
        float2 halves[2] = {};
#pragma clang loop unroll(full)
        for (ushort k = 0; k < KeyTiles; ++k) {
          device const bfloat *right = &block.vectors[8 * m + at.fn][8 * k + at.fm];
          sgmatrix::mma_acc<float>(halves[k % 2], left[k], float2(float(right[0]), float(right[kKey])));
        }
        const ushort step = 8 * m + at.fn;
        threadgroup const float *decays = scratch.decays[delta_token(row)];
        reinterpret_cast<threadgroup float2 *>(scratch.products[row])[step / 2] =
            (halves[0] + halves[1]) * float2(decays[step / kUpdates], decays[(step + 1) / kUpdates]);
      }
    }
  }

  static void store(thread const float2 (&solved)[kSolveTiles], device Solution &solution, ushort m,
                    sgmatrix::Lane at) {
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 2 * StepTiles; ++i)
      if (i / 2 < delta_reach(m)) solution.tiles[m][i / 2][at.fn + i % 2][at.fm] = solved[i / 2][i % 2];
  }

  // Each lane holds row fm, columns fn and fn + 1 of every 8 x 8 tile.
  template <class State>
  static void scan(uint tokens, device const DeltaBlock<Solution> *block, device const State *state_in,
                   device State *state_out, device bfloat *output, threadgroup Exchange &, uint head, uint first_row,
                   ushort simd_group, ushort lane) {
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
    const uint row = first_row + 8 * simd_group + at.fm, value_row = head * kValue + row;
    const ulong cell = ulong(value_row) * kKey + at.fn;
    float2 state[KeyTiles];
#pragma clang loop unroll(full)
    for (uint i = 0; i < KeyTiles; ++i)
      state[i] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + cell + 8 * i));
    float carry = 0.0f;
    for (uint first = 0; first < tokens; first += kBlockTokens, block += kHeads) {
      // A tile of the block's columns after the other: [M | O] = S [K Q]', R = V - A M and [U | O1] = R [C | Y].
      float2 residual[StepTiles], updates[StepTiles];
#pragma clang loop unroll(full)
      for (uint n = 0; n < ColumnTiles; ++n) {
        float2 halves[2] = {}, solved = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < KeyTiles; ++i) {
          device const bfloat *right = &block->vectors[8 * n + at.fn][8 * i + at.fm];
          sgmatrix::mma_acc<float>(halves[i % 2], state[i], float2(float(right[0]), float(right[kKey])));
        }
        const float2 memory = halves[0] + halves[1];
        const float2 decay = *reinterpret_cast<device const float2 *>(block->decays + 8 * n + at.fn);
        if (n < StepTiles) residual[n] = fma(-decay, memory, block->template row_values<2>(8 * n + at.fn, row));
#pragma clang loop unroll(full)
        for (uint m = 0; m < StepTiles; ++m)
          if (m < delta_reach(n))
            sgmatrix::mma_acc<float>(
                solved, residual[m],
                *reinterpret_cast<device const float2 *>(&block->solution.tiles[n][m][at.fm][at.fn]));
        if (n < StepTiles) {
          updates[n] = solved;
          continue;
        }
        const bfloat2 result = bfloat2(fma(decay, memory, solved));
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
          if (const uint token = first + 8 * (n - StepTiles) + at.fn + i; token < tokens)
            output[ulong(token) * (kHeads * kValue) + value_row] = result[i];
      }
      // S = A S + U K, A with what it rounds off. The updates are summed first, so that the state rounds once a block.
      const DeltaBlockDecay block_decay = delta_block_decay(*block, carry);
      const float decayed = block_decay.decay;
      carry = block_decay.carry;
#pragma clang loop unroll(full)
      for (uint i = 0; i < KeyTiles; ++i) {
        float2 sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint n = 0; n < StepTiles; ++n)
          sgmatrix::mma_acc<float>(
              sum, updates[n],
              float2(*reinterpret_cast<device const bfloat2 *>(&block->vectors[8 * n + at.fm][8 * i + at.fn])));
        state[i] = fma(state[i], decayed, sum);
      }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < KeyTiles; ++i)
      *reinterpret_cast<device vec<State, 2> *>(state_out + cell + 8 * i) = vec<State, 2>(state[i]);
  }
};

DELTA_BLOCKS_KERNEL(delta_product_blocks_alu, DeltaAlus, float)
DELTA_BLOCKS_KERNEL(delta_product_blocks_alu_bf16_state, DeltaAlus, bfloat)
