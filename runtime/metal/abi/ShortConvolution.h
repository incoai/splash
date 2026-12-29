#pragma once

// Static taps are F32 [channels][taps], the last weighing the row itself; dynamic taps bf16
// [rows][heads][taps], tap k weighing the input k rows back. State rows are bf16, oldest first.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

#define SHORT_CONVOLUTION_TAPS 4u
#define SHORT_CONVOLUTION_STATE_ROWS (SHORT_CONVOLUTION_TAPS - 1u)

// The most captured states one dispatch writes.
#define SHORT_CONVOLUTION_CAPTURES 4u

// The state matrix columns a thread of the commit copies.
#define SHORT_CONVOLUTION_COMMIT_COLUMNS 8u

// heads: 0 for static taps. tree: verify blocks, whose inputs go to the tape the commit reads.
// Capture q: the state after the first capture_rows[q] rows of sequence capture_sequences[q].
struct ShortConvolutionParams {
  uint32_t rows;
  uint32_t channels;
  uint32_t heads;
  uint32_t tile_rows;
  uint32_t residual;
  uint32_t write_state;
  uint32_t tree;
  uint32_t sequences;
  uint32_t state_stride;
  uint32_t state_column;
  float divisor;
  uint32_t captures;
  uint32_t captures_only;
  uint32_t dynamic_stride;
  uint32_t capture_sequences[SHORT_CONVOLUTION_CAPTURES];
  uint32_t capture_rows[SHORT_CONVOLUTION_CAPTURES];
  uint32_t input_stride;
  uint32_t input_column;
  uint32_t pair_input_column;
  uint32_t pair_state_column;
};

static_assert(sizeof(ShortConvolutionParams) == 104,
              "short convolution parameters are 104 bytes on both sides");
