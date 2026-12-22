#pragma once

// Parameter layouts shared by ops/Mamba2.cpp and the Mamba-2 kernels
// (kernels/shared/mamba2.metal). A Mamba-2 state cell uses GdnStateLayout
// geometry (conv_history x conv_dim bf16, heads x P x N fp32), and a decode
// step's tape records its rows for pending-path folding and state capture.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"

// One layer's decode tape holds SPLASH_TARGET_VERIFY_ROWS rows of:
// - raw xBC convolution inputs ([conv_dim] bf16)
// - activated B ([groups * N] fp32) followed by activated x ([heads * P] fp32)
// - decay exp(softplus(dt + dt_bias) * A) ([heads] fp32)
// - softplus(dt + dt_bias) ([heads] fp32)
inline constexpr uint64_t mamba2_tape_bx_offset(uint32_t conv_dim) {
  return uint64_t(SPLASH_TARGET_VERIFY_ROWS) * conv_dim * 2;
}
inline constexpr uint64_t mamba2_tape_decay_offset(uint32_t conv_dim, uint32_t bx_width) {
  return mamba2_tape_bx_offset(conv_dim) + uint64_t(SPLASH_TARGET_VERIFY_ROWS) * bx_width * 4;
}
inline constexpr uint64_t mamba2_tape_dt_offset(uint32_t conv_dim, uint32_t bx_width, uint32_t heads) {
  return mamba2_tape_decay_offset(conv_dim, bx_width) + uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * 4;
}
// One layer's tape, rounded to 16 bytes.
inline constexpr uint64_t mamba2_tape_layer_bytes(uint32_t conv_dim, uint32_t bx_width, uint32_t heads) {
  return (mamba2_tape_dt_offset(conv_dim, bx_width, heads) + uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * 4 + 15) /
         16 * 16;
}

// Prefill scan over `tokens` consecutive rows starting at `row_begin`.
struct Mamba2PrefillParams {
  uint32_t row_begin;
  uint32_t tokens;
};
static_assert(sizeof(Mamba2PrefillParams) == 8, "Mamba-2 prefill parameters are 8 bytes on both sides");

// Grouped RMSNorm over gated FP32 Mamba-2 outputs.
struct Mamba2NormParams {
  float epsilon;
};
static_assert(sizeof(Mamba2NormParams) == 4, "Mamba-2 norm parameters are 4 bytes on both sides");
