#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

// The taps of the GDN short convolution: a channel's input at a token and at
// the SPLASH_GDN_CONVOLUTION_TAPS - 1 tokens before it, which a state cell
// carries as that many rows of every channel.
#define SPLASH_GDN_CONVOLUTION_TAPS 4u

// The packed width, the value heads and the packed row stride of the GDN
// kernels are constants of their compiled variant and the grids give the
// tasks; the state cells' strides come from the host.

// The head layouts the GDN kernels are compiled for, as X(suffix, key heads,
// value heads), every head of 128 dimensions. The kernels that read no packed
// rows (the scans, the solves and the fold) are compiled for each layout under
// its suffix, those that read them for each shape, which adds the rows' width
// (ops/GDN.cpp kCompiledGdn).
#define SPLASH_GDN_HEAD_LAYOUTS(X) \
  X(, 16, 48)                      \
  X(_vh32, 16, 32)                 \
  X(_vh64, 16, 64)

// The prefill prepare, solve and scan kernels. key_blocks: the prepare writes
// the chunk's keys and queries in blocks (SPLASH_GDN_KEY_BLOCK_BYTES): its key
// binding holds every block of the chunk but the last, and its query binding
// the last.
struct GDNPrefillParams {
  uint32_t tokens;
  uint32_t key_blocks;
};

static_assert(sizeof(GDNPrefillParams) == 8,
              "GDN prefill parameters are 8 bytes on both sides");

// A prefill scan in blocks (prefill_gdn_solve, prefill_gdn_scan_blocks; on GPUs
// without neural accelerators their _alu kernels): the rows of a block, over
// which the delta rule is three matrix products and a triangular solve that
// every state row shares.
#define SPLASH_GDN_BLOCK_ROWS 16u
// A key head's block of a chunk's keys, then its queries, each a block's rows
// of 128 bf16 values: the right operand of the products with the state.
#define SPLASH_GDN_KEY_BLOCK_BYTES (2u * SPLASH_GDN_BLOCK_ROWS * 128u * 2u)
// The rows of a value head's state that a simdgroup of a scan in blocks
// carries: those of matmul2d(16, 32, 16)'s destination on the neural
// accelerators, of an 8 x 8 simdgroup matrix on the ALUs. A scan's grid is
// the value heads' groups of that many rows, a simdgroup each.
#define SPLASH_GDN_BLOCK_SCAN_STATE_ROWS 16u
#define SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS 8u

// One value head's solution of a block. Over the block's tokens t, with S the
// state before them, A_t the product of their decays to t and r_t = v_t -
// A_t S k_t, the state after them is A S + sum_s (sum_t C[s][t] r_t) k_s' and
// token t's output A_t S q_t + sum_s Y[t][s] r_s: C and Y, lower triangular,
// depend on the keys, the queries and the gates alone.
struct GDNBlockSolution {
  float decay[SPLASH_GDN_BLOCK_ROWS]; // A_t
  // What decay[last] rounds off. A scan carries it from block to block: a
  // decay just under one would round the same way in each and add up.
  float decay_rest;
  uint32_t padding[3];
  // C's rows, then Y's, each scaled by a power of two to the top of half's
  // range and held as two half parts; the scales' inverses.
  float inverse[2 * SPLASH_GDN_BLOCK_ROWS];
#ifdef __METAL_VERSION__
  half parts[2][2 * SPLASH_GDN_BLOCK_ROWS][SPLASH_GDN_BLOCK_ROWS];
#else
  uint16_t parts[2][2 * SPLASH_GDN_BLOCK_ROWS][SPLASH_GDN_BLOCK_ROWS];
#endif
};

static_assert(sizeof(GDNBlockSolution) == 80 + 128 + 2048,
              "a GDN block's solution is the same size on both sides");

// The same solution for the scan in blocks on the ALUs (prefill_gdn_solve_alu,
// prefill_gdn_scan_blocks_alu), which take fp32 operands whole.
struct GDNBlockSolutionAlu {
  float decay[SPLASH_GDN_BLOCK_ROWS];
  float decay_rest;
  uint32_t padding[3];
  // C's rows, then Y's.
  float rows[2 * SPLASH_GDN_BLOCK_ROWS][SPLASH_GDN_BLOCK_ROWS];
};

static_assert(sizeof(GDNBlockSolutionAlu) == 80 + 2048,
              "a GDN block's solution for the ALUs is the same size on both sides");

// flags: GDN_TILED_HEADS selects the value-head order of the GDN output, the
// out_proj input columns: without it a key head's value heads stay adjacent
// (head h at h); with it, the tiled order of GGUFs puts head h at
// (h % heads per key) * key heads + h / heads per key. GDN_SIGMOID_GATE gates
// the normalized output by sigmoid(z) (the Qwen4 architecture) instead of
// silu(z).
#define GDN_TILED_HEADS 1u
#define GDN_SIGMOID_GATE 2u
struct GDNGatePrefillParams {
  uint32_t flags;
};

static_assert(sizeof(GDNGatePrefillParams) == 4,
              "GDN prefill gate parameters are 4 bytes on both sides");

// A decode step leaves its rows on the tape of the state cell it writes,
// after the cell's state, and the lane's next step, which reads that cell,
// folds the path of rows it accepted into the state before its own
// (GDN::addDecode). One layer's tape holds room for SPLASH_TARGET_VERIFY_ROWS
// rows and, each field for every row of the lane's block in turn, the rows'
// convolution inputs ([conv_dim] bf16), their k then v rows ([key_width +
// value_width] bf16), decay ([value_heads] fp32) and beta ([value_heads]
// bf16); a cell's tape holds every layer's, one after another.
inline constexpr uint64_t gdn_tape_kv_offset(uint32_t conv_dim) {
  return uint64_t(SPLASH_TARGET_VERIFY_ROWS) * conv_dim * 2;
}
inline constexpr uint64_t gdn_tape_decay_offset(uint32_t conv_dim,
                                                uint32_t kv_width) {
  return gdn_tape_kv_offset(conv_dim) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * kv_width * 2;
}
inline constexpr uint64_t gdn_tape_beta_offset(uint32_t conv_dim,
                                               uint32_t kv_width,
                                               uint32_t value_heads) {
  return gdn_tape_decay_offset(conv_dim, kv_width) +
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

// The simdgroups of a GDN decode threadgroup, a value head of a lane, but in
// the _sg16 kernels (GDN::decodeSimdgroups); and of a fold's (GDN::addFold).
#define SPLASH_GDN_DECODE_SIMDGROUPS 8u

struct GDNDecodeBatchParams {
  uint32_t flags; // As in GDNGatePrefillParams.
  uint32_t layer;
  uint64_t conv_layer_bytes;
  uint64_t recurrent_layer_bytes;
  uint64_t convolution_state_bytes;
  // Per lane, the path of rows of the previous step the lane accepted and
  // its state does not hold yet: a row mask (metal/abi/VerifyTree.h), none
  // after a prefill.
  uint32_t pending_path[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(GDNDecodeBatchParams) == 32 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "GDN decode parameters are the same size on both sides");

// A fold of the first `rows` rows of a lane's accepted path of its step alone
// (GDN::addFold): the state cells' strides, as in GDNDecodeBatchParams, and
// the cached cell's recurrent layers' (codes_layer_bytes apart from its
// convolution_state_bytes, as ops::StateCodec stores them). The step's tape
// starts with its first layer's, the next layers' gdn_tape_layer_bytes
// apart.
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
