// The GDN prefill over blocks of SPLASH_GDN_BLOCK_ROWS rows, for GPUs without neural accelerators.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gdn_solve.h"

// A simdgroup multiplies eight tokens' keys or queries by the keys.
struct GdnAlus {
  using Solution = GDNBlockSolutionAlu;

  static void products(threadgroup const bfloat *keys, threadgroup GdnBlockProducts &products, ushort simd_group,
                       ushort lane) {
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
    const ushort part = simd_group / 2, n = simd_group % 2;
    threadgroup const bfloat *rows = keys + (part * kGdnBlockRows + n * kGdnTileRows + at.fm) * 128 + at.fn;
    float2 sums[2] = {};
#pragma clang loop unroll(full)
    for (ushort column = 0; column < 128; column += 8) {
      const float2 left = float2(*reinterpret_cast<threadgroup const bfloat2 *>(rows + column));
#pragma clang loop unroll(full)
      for (ushort m = 0; m < 2; ++m) {
        threadgroup const bfloat *right = keys + (m * kGdnTileRows + at.fn) * 128 + column + at.fm;
        sgmatrix::mma_acc<float>(sums[m], left, float2(float(right[0]), float(right[128])));
      }
    }
#pragma clang loop unroll(full)
    for (ushort m = 0; m < 2; ++m)
      *reinterpret_cast<threadgroup float2 *>(
          reinterpret_cast<threadgroup float *>(products[part][n * kGdnTileRows + at.fm]) + m * kGdnTileRows + at.fn) =
          sums[m];
  }

  static void store(GdnTiles updates, GdnTiles outputs, device Solution &solution, sgmatrix::Lane at) {
    const auto put = [&](ushort part, ushort tile, float2 value) {
      *reinterpret_cast<device float2 *>(&solution.tiles[part][tile][at.fm][at.fn]) = value;
    };
    put(0, 0, updates.tile00);
    put(0, 1, updates.tile01);
    put(0, 2, updates.tile11);
    put(1, 0, outputs.tile00);
    put(1, 1, outputs.tile01);
    put(1, 2, outputs.tile11);
  }
};
#define GDN_PREPARE_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads) \
  GDN_PREPARE_BLOCKS_KERNEL(prefill_gdn_prepare_blocks_alu##Suffix, KeyHeads, ValueHeads, GdnAlus)
SPLASH_GDN_HEAD_LAYOUTS(GDN_PREPARE_BLOCKS_ENTRY)
#undef GDN_PREPARE_BLOCKS_ENTRY

// A simdgroup carries its rows of a head's state through the whole chunk in registers and meets no barrier.
// Each lane holds row fm, columns fn and fn + 1 of every 8 x 8 block. `block` and `solutions` are the head's first.
template <uint KeyHeads, uint ValueHeads, class State>
inline void gdn_scan_blocks_alu(GdnConvRows rows, device const bfloat *conv_weights, device const bfloat *block,
                                device const GDNBlockSolutionAlu *solutions, device const State *state_in,
                                device State *state_out, device bfloat *output, uint value_head, uint first_row,
                                uint lane) {
  constexpr uint HeadDim = 128, ValueWidth = ValueHeads * HeadDim, Steps = HeadDim / 8;
  static_assert(SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS == 8, "a simdgroup's state rows are an 8 x 8 matrix's rows");
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint value_row = value_head * HeadDim + first_row + at.fm, channel = 2 * KeyHeads * HeadDim + value_row;
  const float4 weights =
      float4(*reinterpret_cast<device const bfloat4 *>(conv_weights + channel * SPLASH_GDN_CONVOLUTION_TAPS));
  const ulong cell = ulong(value_row) * HeadDim + at.fn;
  float2 state[Steps];
#pragma clang loop unroll(full)
  for (uint step = 0; step < Steps; ++step)
    state[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + cell + 8 * step));
  float carry = 0.0f;
  for (uint first = 0; first < rows.tokens;
       first += kGdnBlockRows, block += KeyHeads * (SPLASH_GDN_KEY_BLOCK_BYTES / 2), solutions += ValueHeads) {
    // [M | O] = S [K Q]': sums[n] tokens 8 (n % 2) on of M (n < 2) or O.
    float2 sums[4] = {};
#pragma clang loop unroll(full)
    for (uint step = 0; step < Steps; ++step)
#pragma clang loop unroll(full)
      for (uint n = 0; n < 4; ++n) {
        device const bfloat *right = block + (8 * n + at.fn) * HeadDim + 8 * step + at.fm;
        sgmatrix::mma_acc<float>(sums[n], state[step], float2(float(right[0]), float(right[HeadDim])));
      }
    // R = V - A M, then U = R C and O1 = A O + R Y, tile (m, n) of either
    // triangle the residuals of tokens 8m on by the tokens 8n on.
    float2 residual[2], updates[2] = {}, outputs[2];
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n) {
      device const float *decays = solutions->decays + 16 * n + at.fn / 4 * 8 + at.fn % 4;
      const float2 key_decay = *reinterpret_cast<device const float2 *>(decays),
                   query_decay = *reinterpret_cast<device const float2 *>(decays + 4);
      residual[n] = fma(-key_decay, sums[n], gdn_conv_tokens<2>(rows, weights, channel, first + 8 * n + at.fn));
      outputs[n] = query_decay * sums[2 + n];
    }
#pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n)
#pragma clang loop unroll(full)
      for (uint m = 0; m <= n; ++m) {
        const auto coefficients = [&](uint part) {
          return *reinterpret_cast<device const float2 *>(&solutions->tiles[part][n + m][at.fm][at.fn]);
        };
        sgmatrix::mma_acc<float>(updates[n], residual[m], coefficients(0));
        sgmatrix::mma_acc<float>(outputs[n], residual[m], coefficients(1));
      }
#pragma clang loop unroll(full)
    for (uint token = 0; token < 4; ++token) {
      const uint row = first + 8 * (token / 2) + at.fn + token % 2;
      if (row < rows.tokens) output[ulong(row) * ValueWidth + value_row] = bfloat(outputs[token / 2][token % 2]);
    }
    // S = A S + U K, A with what it rounds off. The updates are summed first, so that the state rounds once a block.
    const GdnBlockDecay block_decay = gdn_block_decay(*solutions, carry);
    const float decayed = block_decay.decay;
    carry = block_decay.carry;
    device const bfloat *low = block + at.fm * HeadDim + at.fn, *high = low + 8 * HeadDim;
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
// The grid is the value heads' groups of state rows, over any number of simdgroups a threadgroup.
#define GDN_SCAN_BLOCKS_KERNEL(Name, KeyHeads, ValueHeads, State)                                                  \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const bfloat *conv_weights [[buffer(1)]],     \
                   device const bfloat *conv_in [[buffer(2)]], device const bfloat *blocks [[buffer(3)]],          \
                   device const GDNBlockSolutionAlu *solutions [[buffer(4)]],                                      \
                   device const State *state_in [[buffer(5)]], device State *state_out [[buffer(6)]],              \
                   device bfloat *output [[buffer(7)]], constant GDNPrefillParams &params [[buffer(8)]],           \
                   uint group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]], \
                   uint simdgroups [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {      \
    constexpr uint Rows = SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS, HeadGroups = 128 / Rows;                           \
    const uint index = group * simdgroups + simd_group, value_head = index / HeadGroups;                           \
    gdn_scan_blocks_alu<KeyHeads, ValueHeads, State>(                                                              \
        gdn_conv_rows<KeyHeads, ValueHeads>(conv_in, packed, params), conv_weights,                                \
        blocks + value_head / (ValueHeads / KeyHeads) * (SPLASH_GDN_KEY_BLOCK_BYTES / 2), solutions + value_head,  \
        state_in, state_out, output, value_head, index % HeadGroups * Rows, lane);                                 \
  }
#define GDN_SCAN_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads)                                                        \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_alu##Suffix, KeyHeads, ValueHeads, float)                         \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_alu##Suffix##_bf16_state, KeyHeads, ValueHeads, bfloat)
SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_BLOCKS_ENTRY)
#undef GDN_SCAN_BLOCKS_ENTRY
#undef GDN_SCAN_BLOCKS_KERNEL
