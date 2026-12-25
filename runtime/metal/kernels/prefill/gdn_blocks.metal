// The GDN prefill over blocks of SPLASH_GDN_BLOCK_ROWS rows on the neural accelerators.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gdn_blocks.h"

#define GDN_PREPARE_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads) \
  GDN_PREPARE_BLOCKS_KERNEL(prefill_gdn_prepare_blocks##Suffix, KeyHeads, ValueHeads, GdnAccelerators)
SPLASH_GDN_HEAD_LAYOUTS(GDN_PREPARE_BLOCKS_ENTRY)
#undef GDN_PREPARE_BLOCKS_ENTRY

// A threadgroup's two simdgroups take SPLASH_GDN_BLOCK_SCAN_STATE_ROWS state rows each or, Parts 2, halve one group.
#define GDN_SCAN_BLOCKS_KERNEL(Name, KeyHeads, ValueHeads, State, Parts)                                           \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const bfloat *conv_weights [[buffer(1)]],     \
                   device const bfloat *conv_in [[buffer(2)]], device bfloat *blocks [[buffer(3)]],                \
                   device GDNBlockSolution *solutions [[buffer(4)]], device const State *state_in [[buffer(5)]],   \
                   device State *state_out [[buffer(6)]], device bfloat *output [[buffer(7)]],                     \
                   constant GDNPrefillParams &params [[buffer(8)]], uint group [[threadgroup_position_in_grid]],   \
                   ushort simd_group [[simdgroup_index_in_threadgroup]],                                           \
                   ushort lane [[thread_index_in_simdgroup]]) {                                                    \
    constexpr uint Rows = SPLASH_GDN_BLOCK_SCAN_STATE_ROWS, HeadGroups = 128 / Rows;                               \
    threadgroup GdnScanExchange<Parts> exchange;                                                                   \
    const uint index = Parts == 1 ? 2 * group + simd_group : group, value_head = index / HeadGroups;               \
    gdn_scan_blocks<KeyHeads, ValueHeads, Parts, State>(                                                           \
        gdn_conv_rows<KeyHeads, ValueHeads>(conv_in, packed, params), conv_weights,                                \
        blocks + value_head / (ValueHeads / KeyHeads) * (SPLASH_GDN_KEY_BLOCK_BYTES / 2), solutions + value_head,  \
        state_in, state_out, output, exchange, value_head, index % HeadGroups * Rows, simd_group, lane);           \
  }
// Over an fp32 state and, as ..._bf16_state, a bf16 one.
#define GDN_SCAN_BLOCKS_ENTRY(Suffix, KeyHeads, ValueHeads)                                                        \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks##Suffix, KeyHeads, ValueHeads, float, 1)                          \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks##Suffix##_bf16_state, KeyHeads, ValueHeads, bfloat, 1)            \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_halves##Suffix, KeyHeads, ValueHeads, float, 2)                   \
  GDN_SCAN_BLOCKS_KERNEL(prefill_gdn_scan_blocks_halves##Suffix##_bf16_state, KeyHeads, ValueHeads, bfloat, 2)
SPLASH_GDN_HEAD_LAYOUTS(GDN_SCAN_BLOCKS_ENTRY)
#undef GDN_SCAN_BLOCKS_ENTRY
#undef GDN_SCAN_BLOCKS_KERNEL
