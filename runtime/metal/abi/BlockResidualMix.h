#pragma once

// Learned queries attend over a row's states, its block stack and current rows, each
// RMS-normalized; an output is the softmax-weighted sum of the normalized states.
#include "metal/abi/ShortConvolution.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define BLOCK_RESIDUAL_MIX_THREADS 576u
#define BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN 2304u
// Four blocks' inputs and the current rows; an attention's q, k and v queries.
#define BLOCK_RESIDUAL_MIX_MAXIMUM_STATES 5u
#define BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES 3u

// Row r's stack state s is at value s * stack_plane + r * hidden; `scale` is hidden^-1/2.
struct BlockResidualMixParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t stack;
  uint32_t queries;
  uint32_t stack_plane;
  uint32_t message_plane;
  float scale;
};

static_assert(sizeof(BlockResidualMixParams) == 28, "block residual mix parameters are 28 bytes on both sides");

// A one-query mix that also runs the output convolution its current rows come from.
struct BlockResidualMixConvolutionParams {
  struct BlockResidualMixParams mix;
  struct ShortConvolutionParams convolution;
};

static_assert(sizeof(BlockResidualMixConvolutionParams) == 132,
              "block residual mix convolution parameters are 132 bytes on both sides");
