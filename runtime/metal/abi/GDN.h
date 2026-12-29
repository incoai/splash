#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

// The taps of the short convolution. A state cell carries SPLASH_GDN_CONVOLUTION_TAPS - 1 rows of every channel.
#define SPLASH_GDN_CONVOLUTION_TAPS 4u
// Added to the sum of a query's or a key's squares, where an RMS norm adds its own to their mean.
#define SPLASH_GDN_QK_EPSILON 1e-6f

// The compiled head layouts as X(suffix, key heads, value heads), every head of 128 dimensions.
#define SPLASH_GDN_HEAD_LAYOUTS(X) \
  X(, 16, 48)                      \
  X(_vh32, 16, 32)                 \
  X(_vh64, 16, 64)

// A run of `tokens` rows of packed_width values each.
struct GDNPrefillParams {
  uint32_t tokens;
  uint32_t packed_width;
};

static_assert(sizeof(GDNPrefillParams) == 8,
              "GDN prefill parameters are 8 bytes on both sides");

// A prepared token's gates for a scan by tokens: a decay a value head, then what its held keys, and then its held
// queries, leave of their lengths (GdnLength), one a key head.
inline constexpr uint32_t gdn_gate_values(uint32_t key_heads, uint32_t value_heads) {
  return value_heads + 2 * key_heads;
}

// The rows of a prefill block, over which the delta rule is three matrix products and a triangular solve.
#define SPLASH_GDN_BLOCK_ROWS 16u
// A key head's block of keys, then of queries, in bf16; rows past the run's last are zeros.
#define SPLASH_GDN_KEY_BLOCK_BYTES (2u * SPLASH_GDN_BLOCK_ROWS * 128u * 2u)
// The rows of a value head's state that a simdgroup carries: those of matmul2d(16, 32, 16) on the neural accelerators
// and of an 8 x 8 simdgroup matrix on the ALUs.
#define SPLASH_GDN_BLOCK_SCAN_STATE_ROWS 16u
#define SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS 8u

// One value head's solution of a block. With S the state before it and r_t = v_t - A_t S k_t, the state after it is A S
// + sum_s (sum_t C[s][t] r_t) k_s' and token t's output is A_t S q_t + sum_s Y[t][s] r_s.
struct GDNBlockSolution {
  // A_t, the product of the decays to token t, times what its held key leaves of its length, then times what its held
  // query does: by turns of four tokens, so that a scan reads both from one cache line.
  float decays[2 * SPLASH_GDN_BLOCK_ROWS];
  // The last A_t and what it rounds off, carried from block to block: the same rounding in each would add up.
  float decay, decay_rest;
  uint32_t padding[2];
  // [C | Y], a row a residual's token. Each column is scaled by a power of two to the top of half's range and held as
  // two half parts; `inverse` undoes the scales.
  float inverse[2 * SPLASH_GDN_BLOCK_ROWS];
#ifdef __METAL_VERSION__
  half parts[2][SPLASH_GDN_BLOCK_ROWS][2 * SPLASH_GDN_BLOCK_ROWS];
#else
  uint16_t parts[2][SPLASH_GDN_BLOCK_ROWS][2 * SPLASH_GDN_BLOCK_ROWS];
#endif
};

static_assert(sizeof(GDNBlockSolution) == 144 + 128 + 2048,
              "a GDN block's solution is the same size on both sides");

// The same solution for the ALUs, which take fp32 operands whole.
struct GDNBlockSolutionAlu {
  float decays[2 * SPLASH_GDN_BLOCK_ROWS];
  float decay, decay_rest;
  uint32_t padding[2];
  // C, then Y, a row a residual's token: tiles (0, 0), (0, 1) and (1, 1) of 8 x 8.
  float tiles[2][3][8][8];
};

static_assert(sizeof(GDNBlockSolutionAlu) == 144 + 1536,
              "a GDN block's solution for the ALUs is the same size on both sides");

// GDN_TILED_HEADS puts value head h of the output at (h % heads per key) * key heads + h / heads per key, GGUF's order,
// instead of at h. GDN_SIGMOID_GATE gates it by sigmoid(z) instead of silu(z).
#define GDN_TILED_HEADS 1u
#define GDN_SIGMOID_GATE 2u
// Decode's time bias contains one value-head row per lane.
#define GDN_LANE_TIME_BIAS 4u
// The output heads that a threadgroup of a prompt's gate takes, four a simdgroup.
#define SPLASH_GDN_GATE_HEADS 32u
struct GDNGatePrefillParams {
  uint32_t flags;
  uint32_t rows;
};

static_assert(sizeof(GDNGatePrefillParams) == 8,
              "GDN prefill gate parameters are 8 bytes on both sides");

// A gate that writes int8 rows (gguf_int8_tiles_codes) from first_row on.
struct GDNGateCodesParams {
  GDNGatePrefillParams gate;
  uint32_t first_row;
  uint32_t storage_rows;
  uint32_t scale_inputs;
};

static_assert(sizeof(GDNGateCodesParams) == 20,
              "GDN prefill gate codes parameters are 20 bytes on both sides");

// One layer's decode tape: for SPLASH_TARGET_VERIFY_ROWS rows each, the convolution inputs (bf16), k then v (bf16), the
// decays and what the held keys leave of their lengths (fp32) and the betas (bf16).
inline constexpr uint64_t gdn_tape_kv_offset(uint32_t conv_dim) {
  return uint64_t(SPLASH_TARGET_VERIFY_ROWS) * conv_dim * 2;
}
inline constexpr uint64_t gdn_tape_decay_offset(uint32_t conv_dim,
                                                uint32_t kv_width) {
  return gdn_tape_kv_offset(conv_dim) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * kv_width * 2;
}
inline constexpr uint64_t gdn_tape_length_offset(uint32_t conv_dim,
                                                 uint32_t kv_width,
                                                 uint32_t value_heads) {
  return gdn_tape_decay_offset(conv_dim, kv_width) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_heads * 4;
}
inline constexpr uint64_t gdn_tape_beta_offset(uint32_t conv_dim,
                                               uint32_t kv_width,
                                               uint32_t value_heads) {
  return gdn_tape_length_offset(conv_dim, kv_width, value_heads) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_heads * 4;
}
// One layer's tape, a multiple of 16 bytes.
inline constexpr uint64_t gdn_tape_layer_bytes(uint32_t conv_dim,
                                               uint32_t kv_width,
                                               uint32_t value_heads) {
  return (gdn_tape_beta_offset(conv_dim, kv_width, value_heads) +
          uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_heads * 2 + 15) /
         16 * 16;
}

// The simdgroups of a GDN decode or fold threadgroup, except in the _sg16 kernels.
#define SPLASH_GDN_DECODE_SIMDGROUPS 8u

struct GDNDecodeBatchParams {
  uint32_t flags; // GDNGatePrefillParams flags and GDN_LANE_TIME_BIAS.
  uint32_t layer;
  uint64_t conv_layer_bytes;
  uint64_t recurrent_layer_bytes;
  uint64_t convolution_state_bytes;
  // Per lane, the accepted rows of the previous step that its state does not hold yet, as a row mask; 0 for none.
  uint32_t pending_path[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(GDNDecodeBatchParams) == 32 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "GDN decode parameters are the same size on both sides");

// Folds the first `rows` rows of a lane's accepted path. codes_layer_bytes separates the cached cell's recurrent
// layers, which start at convolution_state_bytes.
struct GDNFoldParams {
  uint64_t conv_layer_bytes;
  uint64_t recurrent_layer_bytes;
  uint64_t convolution_state_bytes;
  uint64_t codes_layer_bytes;
  uint32_t rows;
  uint32_t padding;
};

static_assert(sizeof(GDNFoldParams) == 40,
              "GDN fold parameters are 40 bytes on both sides");
