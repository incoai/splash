#pragma once

// The block residual mix (kernels/shared/block_residual_mix.metal): learned
// queries attend over a row's states, the inputs of the blocks before it (its
// block stack) and its current rows, each RMS-normalized without weights; a
// query's output is the softmax-weighted sum of the normalized states, in
// fp32. What reads a mix's output is a weighted RMS norm writing a
// projection's input (addMixNorm), as after the hyper-connection mix
// (ops/HyperConnection.hpp), or a message gate (ops/MessageGate.hpp), which
// reads the fp32 outputs and the scalars the mix leaves of them (addMix).

#include "metal/CommandGraph.hpp"
#include "metal/abi/BlockResidualMix.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/ShortConvolution.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// A mix of `queries` queries over `stack` stack states and the current rows,
// of `hidden` values each, whole float4s up to
// BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN.
struct BlockResidualShape final {
  uint32_t hidden = 0;
  uint32_t stack = 0;
  uint32_t queries = 0;
};

// A mix's states: `stack` bf16 planes of rows of `hidden` values, plane s
// planeRows rows from plane s - 1 (a layer's inputs, as the step's hidden
// rows hold them), then the current rows, rows of `hidden` values, bf16 (a
// layer's input) or fp32 (currentFloat: the residual inside a layer).
// Without stack planes the stack binds nothing. With `convolution` the
// current rows, fp32, are that verify step's convolution of its rows (Sum,
// into its buffers.output, which `current` views), which each row's
// threadgroup of the mix, of one query, runs before it mixes the row (the
// _convolved kernels): the convolution's dispatch fewer, the same bits.
struct BlockResidualStates final {
  metal::MetalBuffer stack;
  uint32_t planeRows = 0;
  metal::MetalBuffer current;
  bool currentFloat = false;
  const ShortConvVerify *convolution = nullptr;
};

// The messages of a gated layer's mixer's inputs' mix: the pass before's two
// states, bf16 planes of rows of the mix's hidden, planeRows rows apart, by
// four F32 queries [4][hidden], the messages of the layer's q, k, v and FFN
// inputs.
struct BlockResidualMessages final {
  metal::MetalBuffer states;
  uint32_t planeRows = 0;
  metal::MetalBuffer queries;
};

struct BlockResidualMix final {
  // Each query's output of `rows` rows as fp32 rows [rows][queries][hidden]
  // at `output`, and its inverse RMS into the rows' MessageGateRow at
  // `gates`, for the message gates that read both (ops::MessageGate); of bf16
  // current rows, a gated layer's mixer's, with the layer's `messages` in the
  // same dispatch, whose scalars the same MessageGateRow takes; of fp32 ones,
  // its FFN's, without.
  static void addMix(metal::CommandGraph &graph, const BlockResidualStates &states, metal::MetalBuffer queries,
                     metal::MetalBuffer output, metal::MetalBuffer gates, BlockResidualShape shape, uint32_t rows,
                     const BlockResidualMessages *messages = nullptr);
  // Each query's output through its own weighted RMS norm (F32, as a GGUF
  // stores norms) into its own bf16 rows [rows][hidden], one norm and output
  // a query. The projections reading them prepare their own tables, so the
  // scratch describes nothing.
  static PreparedInput addMixNorm(metal::CommandGraph &graph, const BlockResidualStates &states,
                                  metal::MetalBuffer queries, std::span<const NormWeights> norms,
                                  std::span<const metal::MetalBuffer> outputs, BlockResidualShape shape,
                                  uint32_t rows);
};

} // namespace splash::ops
