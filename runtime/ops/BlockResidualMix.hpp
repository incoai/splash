#pragma once

// The block residual mix: learned queries attend over a row's block stack and its current rows, each RMS-normalized
// without weights; an output is the softmax-weighted sum of the normalized states, in fp32.

#include "metal/CommandGraph.hpp"
#include "metal/abi/BlockResidualMix.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/ShortConvolution.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// `hidden` is a multiple of 4, up to BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN.
struct BlockResidualShape final {
  uint32_t hidden = 0;
  uint32_t stack = 0;
  uint32_t queries = 0;
};

// `stack` holds bf16 planes planeRows rows apart, and binds nothing without planes; `current` is bf16, or fp32 with
// currentFloat.
struct BlockResidualStates final {
  metal::MetalBuffer stack;
  uint32_t planeRows = 0;
  metal::MetalBuffer current;
  bool currentFloat = false;
  // A verify step's convolution, whose fp32 output `current` views, run in the dispatch of a mix of one query.
  const ShortConvVerify *convolution = nullptr;
};

// The pass before's two states, bf16 planes planeRows rows apart, and the F32 queries [4][hidden] that mix them into
// the messages of a gated layer's q, k, v and FFN inputs.
struct BlockResidualMessages final {
  metal::MetalBuffer states;
  uint32_t planeRows = 0;
  metal::MetalBuffer queries;
};

struct BlockResidualMix final {
  // Writes fp32 rows [rows][queries][hidden] to `output` and the queries' inverse RMS into the MessageGateRows at
  // `gates`; only bf16 current rows take `messages`.
  static void addMix(metal::CommandGraph &graph, const BlockResidualStates &states, metal::MetalBuffer queries,
                     metal::MetalBuffer output, metal::MetalBuffer gates, BlockResidualShape shape, uint32_t rows,
                     const BlockResidualMessages *messages = nullptr);
  // Writes each query's output through its own F32 RMS norm into its own bf16 rows [rows][hidden]; the returned
  // scratch describes nothing.
  static PreparedInput addMixNorm(metal::CommandGraph &graph, const BlockResidualStates &states,
                                  metal::MetalBuffer queries, std::span<const NormWeights> norms,
                                  std::span<const metal::MetalBuffer> outputs, BlockResidualShape shape,
                                  uint32_t rows);
};

} // namespace splash::ops
