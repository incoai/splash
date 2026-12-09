#pragma once

// Parameter layouts of the kernels that add a projection's LoRA update
// (ops::ProjectionLora; kernels/shared/gguf_linear.metal).
#include "metal/abi/Gguf.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The corrections of a staged decode tile (gguf_decode_lora_*,
// gguf_decode_fused_lora_m*; kernels/shared/gguf_linear.metal), which adds
// B t to its sums as further steps of its accumulation: up to three, a
// tensor's own, a gate/up pair's gate and up, or a fused projection's per
// segment of its dispatch. t holds bf16 rows of t_stride values, each
// correction's `rank` values from its t_offset, and each B bf16 rows
// [column][rank].
struct GgufLora {
  uint32_t rank;         // inputs of a correction, a multiple of GGUF_STAGED_STEP
  uint32_t t_stride;     // values of a row of t
  uint32_t flags;        // bit i: correction i is present
  uint32_t t_offset[3];  // each correction's first value in a row of t
};
static_assert(sizeof(GgufLora) == 24, "LoRA tile parameters are 24 bytes on both sides");
struct GgufDecodeLoraParams {
  GgufDecodeParams base;
  GgufLora lora;
};
static_assert(sizeof(GgufDecodeLoraParams) == 44, "GGUF LoRA decode parameters are 44 bytes on both sides");
struct GgufDecodeFusedLoraParams {
  GgufDecodeFusedParams base;
  GgufLora lora;
};
static_assert(sizeof(GgufDecodeFusedLoraParams) == 76, "GGUF fused LoRA decode parameters are 76 bytes on both sides");

// The matrix decode tile with fused LoRA updates (kernels/decode/linear_gguf_matrix.metal).
struct GgufMatrixLoraParams {
  GgufColumnParams base;
  GgufLora lora;
};
static_assert(sizeof(GgufMatrixLoraParams) == 48, "GGUF matrix LoRA parameters are 48 bytes on both sides");
struct GgufMatrixFusedLoraParams {
  GgufColumnFusedParams base;
  GgufLora lora;
};
static_assert(sizeof(GgufMatrixFusedLoraParams) == 76, "GGUF fused matrix LoRA parameters are 76 bytes on both sides");

// A chunk's tile kernels (lora_tile, lora_swiglu_tile), which add B t to
// the sums a plan without the update wrote: rows of row_stride values, the
// update's segment from `column`. lora_tile takes one correction and its
// flags, lora_swiglu_tile the gate's (0) and the up's (1).
#define LORA_TILE_RESIDUAL 1u  // lora_tile adds the residual rows
#define LORA_TILE_DITHER 2u    // lora_tile rounds with a dither of `seed`
struct LoraTileParams {
  uint32_t rows;
  uint32_t row_stride;
  uint32_t column;
  uint32_t flags;
  uint32_t seed;
  struct GgufLora lora;
};
static_assert(sizeof(LoraTileParams) == 44, "LoRA chunk tile parameters are 44 bytes on both sides");

// The shared-expert dense FFN's activation (shared_swiglu_scale,
// kernels/shared/gguf_linear.metal): inter = inter * silu(gate), and with
// `gated` each row also by sigmoid(scalars[row]), the block's scalar gate
// product. gate and inter are bf16 rows of `width` values.
struct SharedSwigluParams {
  uint32_t rows;
  uint32_t width;
  uint32_t gated;
};
static_assert(sizeof(SharedSwigluParams) == 12, "shared swiglu parameters are 12 bytes on both sides");
// shared_scalar_gate (kernels/shared/gguf_linear.metal): y[row] is the dot
// of x's row with the scalar gate's F32 row of `hidden` values.
struct SharedScalarParams {
  uint32_t rows;
  uint32_t hidden;
};
static_assert(sizeof(SharedScalarParams) == 8, "shared scalar parameters are 8 bytes on both sides");
