#pragma once

// Parameters of gguf_matrix_inputs_norms_m16 (kernels/decode/ linear_gguf_inputs_norms.metal, ops::MatrixNorms): a
// DeepSeek-V4.1 decode step's kv and first query projection, and what latent_decode_norms makes of their rows, in one
// dispatch.
#include "metal/abi/GgufInputs.h"
#include "metal/abi/LatentNorms.h"

// The words from the first projection's arrival counters, one a row, to the second's: 128 bytes, so that the two share
// no cache line.
#define MATRIX_NORMS_ARRIVALS 32u

struct MatrixNormsParams {
  // gguf_matrix_inputs_whole_m16's.
  struct GgufInputsParams inputs;
  // latent_decode_norms', whose first_job is unused: the key lists are the threadgroup after the projections' tiles,
  // where the grid has one.
  struct LatentNormsParams norms;
  // Which of the two projections is the kv's; the other is the query's.
  uint32_t window;
};

static_assert(GGUF_INPUTS_ROWS <= MATRIX_NORMS_ARRIVALS, "a projection has a counter for every row");
static_assert(sizeof(MatrixNormsParams) == 100, "matrix norms parameters are 100 bytes on both sides");
