#pragma once

// Parameters for load-time LoRA merge (lora_merge_bf16 / lora_merge_f32):
// F32 base rows gain scale * B A^T (A^T [inputs][rank], B [outputs][rank], bf16).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct LoraMergeParams {
  uint32_t inputs;
  uint32_t rows;           // rows in this chunk
  uint32_t total_rows;     // slice total rows (for RowOrder)
  uint32_t image_row_base; // first image row of this chunk
  uint32_t rank;
  uint32_t b_row_base;
  uint32_t from; // RowOrder: rows below `from` as stored, else grouped by heads
  uint32_t head_rows;
  uint32_t key_heads;
  uint32_t value_heads_per_key;
  uint32_t reversed;
  float scale;
};
static_assert(sizeof(LoraMergeParams) == 48, "LoraMergeParams is 48 bytes");
