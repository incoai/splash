// The GDN prefill scan over blocks of SPLASH_GDN_BLOCK_ROWS rows
// (metal/abi/GDN.h) on GPUs without neural accelerators: the products of
// gdn_blocks.metal as fp32 simdgroup_matrix products, whose operands need no
// parts. The scan by tokens passes four times over the state a row; the
// products pass three times, and never wait for a row's reduction. A key
// head's keys and queries stay in rows, as that scan reads them.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gdn_solve.h"
#include "metal/kernels/common/sgmatrix.h"

// The row of `token` of a block whose first is `first`, the chunk's last row
// for a token past it: its coefficients are zero, and any finite row does.
inline ulong gdn_block_token(uint first, uint token, uint tokens) { return min(first + token, tokens - 1); }

// Solves every block of the chunk for the scan, a key head's block a
// threadgroup and a value head of it a simdgroup: the first multiplies the
// block's keys and queries by its keys, and each then solves its head's.
template <uint KeyHeads, uint ValueHeads>
inline void gdn_solve_blocks_alu(device const bfloat *q, device const bfloat *k, device const float *decay,
                                 device const bfloat *beta, device GDNBlockSolutionAlu *solutions, uint tokens,
                                 threadgroup float4 (&products)[2][kGdnBlockRows][kGdnBlockRows / 4], uint2 group,
                                 uint simd_group, uint lane) {
  constexpr uint HeadDim = 128, HeadsPerKey = ValueHeads / KeyHeads;
  const uint first = group.y * kGdnBlockRows;
  if (simd_group == 0) {
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
    const auto row = [&](device const bfloat *rows, uint token) {
      return rows + (gdn_block_token(first, token, tokens) * KeyHeads + group.x) * HeadDim;
    };
    // sums[n]: tokens 8 (n / 2 % 2) on of the keys (n < 4) or the queries by tokens 8 (n % 2) on of the keys.
    float2 sums[8] = {};
#pragma clang loop unroll(full)
    for (uint column = 0; column < HeadDim; column += 8) {
      float2 left[4], right[2];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 2; ++i) {
        left[i] = float2(*reinterpret_cast<device const bfloat2 *>(row(k, 8 * i + at.fm) + column + at.fn));
        left[2 + i] = float2(*reinterpret_cast<device const bfloat2 *>(row(q, 8 * i + at.fm) + column + at.fn));
        right[i] = float2(float(row(k, 8 * i + at.fn)[column + at.fm]), float(row(k, 8 * i + at.fn + 1)[column + at.fm]));
      }
#pragma clang loop unroll(full)
      for (uint n = 0; n < 8; ++n) sgmatrix::mma_acc<float>(sums[n], left[n / 2], right[n % 2]);
    }
#pragma clang loop unroll(full)
    for (uint n = 0; n < 8; ++n)
      *reinterpret_cast<threadgroup float2 *>(
          reinterpret_cast<threadgroup float *>(products[n / 4][8 * (n / 2 % 2) + at.fm]) + 8 * (n % 2) + at.fn) = sums[n];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane >= kGdnBlockRows) return;
  const uint head = group.x * HeadsPerKey + simd_group, gate = first * ValueHeads + head;
  device GDNBlockSolutionAlu &solution = solutions[group.y * ValueHeads + head];
  float updates[kGdnBlockRows], outputs[kGdnBlockRows];
  gdn_solve_columns(products, decay + gate, beta + gate, ValueHeads, min(kGdnBlockRows, tokens - first), solution, lane,
                    updates, outputs);
#pragma clang loop unroll(full)
  for (uint row = 0; row < kGdnBlockRows; ++row) {
    solution.rows[row][lane] = updates[row];
    solution.rows[kGdnBlockRows + row][lane] = outputs[row];
  }
}
// Each head layout's solve (SPLASH_GDN_HEAD_LAYOUTS).
#define GDN_SOLVE_ENTRY(Suffix, KeyHeads, ValueHeads)                                                              \
  kernel void prefill_gdn_solve_alu##Suffix(                                                                       \
      device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],                                  \
      device const float *decay [[buffer(2)]], device const bfloat *beta [[buffer(3)]],                            \
      device GDNBlockSolutionAlu *solutions [[buffer(4)]], constant GDNPrefillParams &params [[buffer(5)]],        \
      uint2 group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],            \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    threadgroup float4 products[2][kGdnBlockRows][kGdnBlockRows / 4];                                              \
    gdn_solve_blocks_alu<KeyHeads, ValueHeads>(q, k, decay, beta, solutions, params.tokens, products, group,       \
                                               simd_group, lane);                                                  \
  }
SPLASH_GDN_HEAD_LAYOUTS(GDN_SOLVE_ENTRY)
#undef GDN_SOLVE_ENTRY

// One simdgroup carries SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS rows of a value
// head's 128 x 128 state through the chunk in its registers, a block at a
// time, alone: it meets no other at a barrier. A lane holds row fm, columns
// fn and fn + 1 of each 8 x 8 block of the state and of every product
// (sgmatrix::lane_map), so each product's sums are the next one's operand.
// `solutions` is the head's first block's.
template <uint KeyHeads, uint ValueHeads, class State>
inline void gdn_scan_blocks_alu(device const bfloat *q, device const bfloat *k, device const bfloat *v,
                                device const GDNBlockSolutionAlu *solutions, device const State *state_in,
                                device State *state_out, device bfloat *output, uint tokens, uint value_head,
                                uint first_row, uint lane) {
  constexpr uint HeadDim = 128, KeyWidth = KeyHeads * HeadDim, ValueWidth = ValueHeads * HeadDim, Steps = HeadDim / 8;
  static_assert(SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS == 8, "a simdgroup's state rows are an 8 x 8 matrix's rows");
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint key_column = value_head / (ValueHeads / KeyHeads) * HeadDim;
  const uint value_column = value_head * HeadDim + first_row + at.fm;
  const ulong cell = ulong(value_column) * HeadDim + at.fn;
  float2 state[Steps];
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    state[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + cell + 8 * step));
  float carry = 0.0f;
  for (uint first = 0; first < tokens; first += kGdnBlockRows, solutions += ValueHeads) {
    const auto row = [&](device const bfloat *rows, uint token) {
      return rows + gdn_block_token(first, token, tokens) * KeyWidth + key_column;
    };
    // [M | O] = S [K Q]': sums[n] tokens 8 (n % 2) on of M (n < 2) or O.
    float2 sums[4] = {};
    device const bfloat *rows[4][2];
#pragma clang loop unroll(full)
    for (uint n = 0; n < 4; ++n)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 2; ++i) rows[n][i] = row(n < 2 ? k : q, 8 * (n % 2) + at.fn + i) + at.fm;
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step)
#pragma clang loop unroll(full)
      for (uint n = 0; n < 4; ++n)
        sgmatrix::mma_acc<float>(sums[n], state[step], float2(float(rows[n][0][8 * step]), float(rows[n][1][8 * step])));
    // R = V - A M, then U = R C' and O1 = A O + R Y', whose blocks above the
    // diagonal are zeros.
    float2 residual[2], updates[2] = {}, outputs[2];
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n) {
      const float2 decay = *reinterpret_cast<device const float2 *>(solutions->decay + 8 * n + at.fn);
      const auto value = [&](uint i) {
        return float(v[gdn_block_token(first, 8 * n + at.fn + i, tokens) * ValueWidth + value_column]);
      };
      residual[n] = fma(-decay, sums[n], float2(value(0), value(1)));
      outputs[n] = decay * sums[2 + n];
    }
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n)
#pragma clang loop unroll(full)
      for (uint m = 0; m <= n; ++m) {
        const auto coefficients = [&](uint from) {
          return float2(solutions->rows[from + 8 * n + at.fn][8 * m + at.fm],
                        solutions->rows[from + 8 * n + at.fn + 1][8 * m + at.fm]);
        };
        sgmatrix::mma_acc<float>(updates[n], residual[m], coefficients(0));
        sgmatrix::mma_acc<float>(outputs[n], residual[m], coefficients(kGdnBlockRows));
      }
#pragma clang loop unroll(full)
    for (uint token = 0; token < 4; ++token) {
      const uint row = first + 8 * (token / 2) + at.fn + token % 2;
      if (row < tokens) output[ulong(row) * ValueWidth + value_column] = bfloat(outputs[token / 2][token % 2]);
    }
    // S = A S + U K, A with what it rounds off (GDNBlockSolution). The
    // updates are summed first, so that the state rounds once a block.
    const GdnBlockDecay block_decay = gdn_block_decay(*solutions, carry);
    const float decayed = block_decay.decay;
    carry = block_decay.carry;
    device const bfloat *low = row(k, at.fm) + at.fn, *high = row(k, 8 + at.fm) + at.fn;
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step) {
      float2 sum = 0.0f;
      sgmatrix::mma_acc<float>(sum, updates[0], float2(*reinterpret_cast<device const bfloat2 *>(low + 8 * step)));
      sgmatrix::mma_acc<float>(sum, updates[1], float2(*reinterpret_cast<device const bfloat2 *>(high + 8 * step)));
      state[step] = fma(state[step], decayed, sum);
    }
  }
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    *reinterpret_cast<device vec<State, 2> *>(state_out + cell + 8 * step) = vec<State, 2>(state[step]);
}
// Grid: the value heads' groups of SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS rows,
// over any simdgroups a threadgroup.
#define GDN_SCAN_BLOCKS_KERNEL(Name, KeyHeads, ValueHeads, State)                                                  \
  kernel void Name(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],                     \
                   device const bfloat *v [[buffer(2)]], device const GDNBlockSolutionAlu *solutions [[buffer(3)]], \
                   device const State *state_in [[buffer(4)]], device State *state_out [[buffer(5)]],              \
                   device bfloat *output [[buffer(6)]], constant GDNPrefillParams &params [[buffer(7)]],           \
                   uint group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]], \
                   uint simdgroups [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {      \
    constexpr uint Rows = SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS, HeadGroups = 128 / Rows;                           \
    const uint index = group * simdgroups + simd_group, value_head = index / HeadGroups;                           \
    gdn_scan_blocks_alu<KeyHeads, ValueHeads, State>(q, k, v, solutions + value_head, state_in, state_out, output, \
                                                     params.tokens, value_head, index % HeadGroups * Rows, lane);  \
  }
// Each head layout's scan (SPLASH_GDN_HEAD_LAYOUTS) over an fp32 state and,
// as ..._bf16_state, a bf16 one.
#define GDN_SCAN_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads)                                                        \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_alu##Suffix, KeyHeads, ValueHeads, float)                         \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_alu##Suffix##_bf16_state, KeyHeads, ValueHeads, bfloat)
SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_BLOCKS_ENTRY)
#undef GDN_SCAN_BLOCKS_ENTRY
#undef GDN_SCAN_BLOCKS_KERNEL
