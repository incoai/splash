#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Each segment takes its own slice of t = A x and matrix B.
struct GgufLora {
  uint32_t rank;         // inputs of a correction, a multiple of GGUF_STAGED_STEP
  uint32_t t_stride;     // values of a row of t
  uint32_t flags;        // bit i: correction i is present
  uint32_t t_offset[3];  // each correction's first value in a row of t
};
static_assert(sizeof(GgufLora) == 24, "LoRA tile parameters are 24 bytes on both sides");
// The tile kernel (lora_tile_*) that adds B t to the fp32 sums a plan
// without the update wrote, then the plan's epilogue: rows of row_stride
// values, up to three consecutive segments of `cols` columns each (0 past
// the last) from `column` on, in one dispatch; segment s takes correction s
// of `lora` (flags bit s, t_offset[s]) where it has one.
struct LoraTileParams {
  uint32_t rows;
  uint32_t row_stride;
  uint32_t cols[3];
  uint32_t column;
  struct GgufLora lora;
};
static_assert(sizeof(LoraTileParams) == 48, "LoRA tile parameters are 48 bytes on both sides");

// GGUF's embedding A contains one row per token; B contains one row per
// hidden channel. Both store their original rank, without tile padding.
struct LoraEmbeddingParams {
  uint32_t rows, vocabulary, hidden, rank;
  float scale;
};
static_assert(sizeof(LoraEmbeddingParams) == 20);

// Each routed expert has its own pair of matrices.
struct LoraExpertParams {
  uint32_t experts, inputs, outputs, rank;
  float scale;
};
static_assert(sizeof(LoraExpertParams) == 20);
