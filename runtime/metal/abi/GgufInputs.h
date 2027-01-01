#pragma once

// Projections that share a dispatch because neither depends on the other: a DeepSeek-V4.1 decode step's kv and first
// query projection of the same normalized rows (ops::Linear::addInputs), and its indexer's head weights and queries
// (ops::addGgufFloatPair).
#include "metal/abi/Gguf.h"

#define GGUF_INPUTS 2u
// Two quantized projections of one input, each into its own destination, in its own format and K partitions, which
// decide its bits: a threadgroup sums one tile of GGUF_COLUMN_COLUMNS columns of one of them, all its K partitions
// (gguf_matrix_inputs_whole_m16).
struct GgufInputsParams {
  uint32_t rows;                  // live rows
  uint32_t input_size;            // K of both
  uint32_t cols[GGUF_INPUTS];     // columns of each, the stride of its rows too
  uint32_t fmt[GGUF_INPUTS];      // GGUF_FMT_* of each
  uint32_t splits[GGUF_INPUTS];   // K partitions of each
};
static_assert(sizeof(GgufInputsParams) == 32, "GGUF inputs parameters are 32 bytes on both sides");
// Threads of the kernel whose threadgroups hold the whole K, and the most live rows it takes: the rows a lane's
// destination elements of a fragment's first eight name.
#define GGUF_INPUTS_THREADS 512u
#define GGUF_INPUTS_ROWS 8u

// Two float projections of an input each (gguf_float_pair_*): each one's parameters as its own dispatch has them, its
// second projection unused.
struct GgufFloatPairParams {
  struct GgufFloatParams each[GGUF_INPUTS];
};
static_assert(sizeof(GgufFloatPairParams) == 72, "GGUF float pair parameters are 72 bytes on both sides");
