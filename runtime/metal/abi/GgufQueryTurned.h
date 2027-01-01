#pragma once

// Parameters of the matrix that turns its own outputs (kernels/decode/linear_gguf_query_turned.metal,
// ops::Linear::addProjectionTurned): DeepSeek-V4.1's second query projection, whose rows are heads of `width` columns,
// the last pairs of each rotated by the row's position, as latent_query_rotate rotates them in a dispatch of its own.
#include "metal/abi/Gguf.h"

struct GgufQueryTurnedParams {
  struct GgufColumnParams matrix;
  // A head's columns, and the pairs of columns that turn at its end. Heads and their turned columns are whole tiles of
  // GGUF_COLUMN_COLUMNS columns, so a threadgroup turns all of its columns or none.
  uint32_t width;
  uint32_t pairs;
  // 0. The kernel's compiler does not know that, so a rounded value XORed with it stays the rounded value.
  uint32_t zero;
};
static_assert(sizeof(GgufQueryTurnedParams) == 36, "GGUF turned query parameters are 36 bytes on both sides");
