#pragma once

// Parameters of the block residual mix kernels (kernels/shared/block_residual_mix.metal,
// ops/BlockResidualMix.cpp): learned queries attend over a row's states, its
// block stack and its current rows, each RMS-normalized without weights, and
// each query's output is the softmax-weighted sum of the normalized states, in
// fp32: written through a weighted norm (block_residual_mix_norm) or for the
// message gates that read it (block_residual_mix, metal/abi/MessageGate.h). A
// threadgroup of BLOCK_RESIDUAL_MIX_THREADS threads a row, a thread a quad of
// its columns, at most BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN of them.
#include "metal/abi/ShortConvolution.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define BLOCK_RESIDUAL_MIX_THREADS 576u
#define BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN 2304u
// The most states a mix reads, a stack of four blocks' inputs and the
// current rows, and the most queries it runs, an attention's q, k and v
// inputs'.
#define BLOCK_RESIDUAL_MIX_MAXIMUM_STATES 5u
#define BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES 3u

// A mix of `rows` rows over `stack` bf16 stack states a row, planes of
// `rows`-row rows of `hidden` values `stack_plane` values apart (row r's
// state s at s * stack_plane + r * hidden), and the current rows, bf16 or
// fp32 (the _f32 instances) rows of `hidden` values, by `queries` queries of
// `hidden` values, the scores scaled by `scale` (hidden^-1/2). The messages
// block_residual_mix_messages mixes beside it are of two such planes,
// `message_plane` values apart.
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

// A decode step's mix of one query whose current rows are its mixer's output
// convolution (the _convolved kernels, ops::BlockResidualStates::convolution):
// the mix's, and the convolution's of static taps (heads 0) along the lanes'
// trees (tree 1), SHORT_CONVOLUTION_OUTPUT_SUM onto a bf16 residual or none,
// into the fp32 current rows, its sequences the step's lanes. Each row's
// threads convolve the quads they then mix: the convolution's dispatch
// fewer, the same bits.
struct BlockResidualMixConvolutionParams {
  struct BlockResidualMixParams mix;
  struct ShortConvolutionParams convolution;
};

static_assert(sizeof(BlockResidualMixConvolutionParams) == 132,
              "block residual mix convolution parameters are 132 bytes on both sides");
