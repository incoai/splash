#pragma once

#include "metal/abi/GDN.h"

// The updates of a token, and the dimensions of a head's keys and values.
#define DELTA_PRODUCT_UPDATES 3u
#define DELTA_PRODUCT_KEY 128u
#define DELTA_PRODUCT_VALUE 64u
// Added to the sum of a query's or key's squares.
#define DELTA_PRODUCT_KEY_EPSILON 1e-6f
// The tokens of a prompt's block, whose updates are its steps, and its bytes a head (kernels/common/delta_blocks.h).
#define DELTA_PRODUCT_BLOCK_TOKENS 16u
#define DELTA_PRODUCT_BLOCK_BYTES 35344u
// The tokens of a run, which a dispatch solves and the next one scans: the scratch holds the blocks of two.
#define DELTA_PRODUCT_RUN_TOKENS 128u
static_assert(DELTA_PRODUCT_RUN_TOKENS % DELTA_PRODUCT_BLOCK_TOKENS == 0, "a run is whole blocks");
// The values of a prompt's row that a simdgroup gates.
#define DELTA_PRODUCT_GATE_VALUES 512u

// Of a prompt's `tokens` rows, the run before token `first` is scanned and the one from there on solved.
struct DeltaProductPrefillParams {
  uint32_t tokens;
  uint32_t first;
};
static_assert(sizeof(DeltaProductPrefillParams) == 8, "delta product prefill parameters are 8 bytes on both sides");

// Function constant indices of every kernel.
#define DELTA_PRODUCT_CONSTANT_HEADS 0
#define DELTA_PRODUCT_CONSTANT_PACKED_WIDTH 1

// Convolved: q [heads][KEY], then k [heads][UPDATES][KEY], then v [heads][UPDATES][VALUE].
inline constexpr uint32_t delta_product_channels(uint32_t heads) {
  return heads * (DELTA_PRODUCT_KEY + DELTA_PRODUCT_UPDATES * (DELTA_PRODUCT_KEY + DELTA_PRODUCT_VALUE));
}

// One layer's decode tape: for SPLASH_TARGET_VERIFY_ROWS rows each, the convolution inputs (bf16), k then v (bf16), the
// decays (fp32) and the betas (fp32).
inline constexpr uint64_t delta_product_tape_kv_offset(uint32_t heads) {
  return uint64_t(SPLASH_TARGET_VERIFY_ROWS) * delta_product_channels(heads) * 2;
}
inline constexpr uint64_t delta_product_tape_decay_offset(uint32_t heads) {
  return delta_product_tape_kv_offset(heads) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * DELTA_PRODUCT_UPDATES *
             (DELTA_PRODUCT_KEY + DELTA_PRODUCT_VALUE) * 2;
}
inline constexpr uint64_t delta_product_tape_beta_offset(uint32_t heads) {
  return delta_product_tape_decay_offset(heads) + uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * 4;
}
inline constexpr uint64_t delta_product_tape_layer_bytes(uint32_t heads) {
  return delta_product_tape_beta_offset(heads) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * DELTA_PRODUCT_UPDATES * 4;
}
