// The GDN prefill scan over blocks of SPLASH_GDN_BLOCK_ROWS rows on the neural
// accelerators (metal/abi/GDN.h, common/gdn_blocks.h).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gdn_blocks.h"

// Solves every block of the chunk for the scan, a key head's block a
// threadgroup and a value head of it a simdgroup: the first multiplies the
// block's keys and queries by its keys, whose bf16 products are exact, and
// each then solves its head's. It zeroes the rows a partial last block lacks,
// which the scan reads: their memory may hold anything, and a NaN times a
// zero coefficient is a NaN.
template <uint KeyHeads, uint ValueHeads>
inline void gdn_solve_blocks(device bfloat *blocks, device bfloat *last_block, device const float *decay,
                             device const bfloat *beta, device GDNBlockSolution *solutions, uint tokens,
                             threadgroup float4 (&products)[2][kGdnBlockRows][kGdnBlockRows / 4], uint2 group,
                             ushort simd_group, ushort lane) {
  constexpr uint HeadDim = 128, Block = kGdnBlockRows, Elements = SPLASH_GDN_KEY_BLOCK_BYTES / 2;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  const uint first = group.y * Block, live = min(Block, tokens - first);
  if (simd_group == 0) {
    device bfloat *rows =
        (first + Block >= tokens ? last_block : blocks + ulong(group.y) * KeyHeads * Elements) + group.x * Elements;
    const ushort2 at = MatmulLaneQuads::at(lane);
    matmul2d<kGdnOuter, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
#pragma clang loop unroll(full)
    for (ushort e = 0; e < 16; ++e) sums[e] = 0.0f;
#pragma clang loop unroll(full)
    for (uint h = 0; h < HeadDim / 16; ++h) {
#pragma clang loop unroll(full)
      for (ushort j = 0; j < 4; ++j) {   // the keys of tokens y and y + 8, then their queries
        const uint token = at.y + 8 * (j % 2);
        device bfloat4 *cell = reinterpret_cast<device bfloat4 *>(
            rows + (token + j / 2 * Block) * HeadDim + 16 * h + at.x);
        bfloat4 value = bfloat4(bfloat(0.0f));
        if (token < live) value = *cell;
        else *cell = value;
        if (j < 2) gdn_put(left, 4 * j, value);
        gdn_put(right, 4 * j, value);
      }
      op.run(left, right, sums);
    }
#pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
      products[0][at.y + 8 * r][at.x / 4] = gdn_four(sums, 4 * r);
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 4; ++i)
        reinterpret_cast<threadgroup float *>(products[1][at.x + i])[at.y + 8 * r] = sums[8 + 4 * r + i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane >= Block) return;
  const uint head = group.x * HeadsPerKey + simd_group, gate = first * ValueHeads + head;
  gdn_solve_block(products, decay + gate, beta + gate, ValueHeads, live, solutions[group.y * ValueHeads + head], lane);
}
// Each head layout's solve (SPLASH_GDN_HEAD_LAYOUTS).
#define GDN_SOLVE_ENTRY(Suffix, KeyHeads, ValueHeads)                                                              \
  kernel void prefill_gdn_solve##Suffix(                                                                           \
      device bfloat *last_block [[buffer(0)]], device bfloat *blocks [[buffer(1)]],                                \
      device const float *decay [[buffer(2)]], device const bfloat *beta [[buffer(3)]],                            \
      device GDNBlockSolution *solutions [[buffer(4)]], constant GDNPrefillParams &params [[buffer(5)]],           \
      uint2 group [[threadgroup_position_in_grid]], ushort simd_group [[simdgroup_index_in_threadgroup]],          \
      ushort lane [[thread_index_in_simdgroup]]) {                                                                 \
    threadgroup float4 products[2][kGdnBlockRows][kGdnBlockRows / 4];                                              \
    gdn_solve_blocks<KeyHeads, ValueHeads>(blocks, last_block, decay, beta, solutions, params.tokens, products,    \
                                           group, simd_group, lane);                                               \
  }
SPLASH_GDN_HEAD_LAYOUTS(GDN_SOLVE_ENTRY)
#undef GDN_SOLVE_ENTRY

// Grid: the value heads' groups of SPLASH_GDN_BLOCK_SCAN_STATE_ROWS rows,
// over any simdgroups a threadgroup.
#define GDN_SCAN_BLOCKS_KERNEL(Name, KeyHeads, ValueHeads, State)                                                  \
  kernel void Name(device bfloat *last_block [[buffer(0)]], device bfloat *blocks [[buffer(1)]],                   \
                   device const bfloat *v [[buffer(2)]], device GDNBlockSolution *solutions [[buffer(3)]],         \
                   device const State *state_in [[buffer(4)]], device State *state_out [[buffer(5)]],              \
                   device bfloat *output [[buffer(6)]], constant GDNPrefillParams &params [[buffer(7)]],           \
                   uint group [[threadgroup_position_in_grid]], ushort simd_group [[simdgroup_index_in_threadgroup]], \
                   ushort simdgroups [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {  \
    constexpr uint Elements = SPLASH_GDN_KEY_BLOCK_BYTES / 2, Rows = SPLASH_GDN_BLOCK_SCAN_STATE_ROWS;             \
    constexpr uint HeadGroups = 128 / Rows;                                                                        \
    const uint index = group * simdgroups + simd_group, value_head = index / HeadGroups;                           \
    const uint key_head = value_head / (ValueHeads / KeyHeads);                                                    \
    gdn_scan_blocks<ValueHeads, State>(blocks + key_head * Elements, KeyHeads * Elements,                          \
                                       last_block + key_head * Elements, solutions + value_head, ValueHeads, v,    \
                                       state_in, state_out, output, params.tokens, value_head,                     \
                                       index % HeadGroups * Rows, lane);                                           \
  }
// Each head layout's scan (SPLASH_GDN_HEAD_LAYOUTS) over an fp32 state and,
// as ..._bf16_state, a bf16 one.
#define GDN_SCAN_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads)                                                        \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks##Suffix, KeyHeads, ValueHeads, float)                             \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks##Suffix##_bf16_state, KeyHeads, ValueHeads, bfloat)
SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_BLOCKS_ENTRY)
#undef GDN_SCAN_BLOCKS_ENTRY
#undef GDN_SCAN_BLOCKS_KERNEL
