#pragma once

// The n-gram embedding of the Qwen4 architecture (kernels/shared/ngram_embedding.metal).

#include "metal/CommandGraph.hpp"
#include "metal/abi/NgramEmbedding.h"
#include "metal/abi/VerifyTree.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// `taps` convolution taps, `dilation` rows apart, over `streams` streams of `hidden` values.
struct NgramShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  uint32_t taps = 0;
  uint32_t dilation = 0;
  FloatOutput streamElement = FloatOutput::Float32;
  [[nodiscard]] constexpr uint32_t width() const noexcept { return hidden * streams; }
  [[nodiscard]] constexpr uint32_t history() const noexcept { return (taps - 1) * dilation; }
};

// `before` holds the ngram - 1 tokens before each lane's first row; `indices` receives the table rows.
struct NgramHashBuffers final {
  metal::MetalBuffer tokens;
  metal::MetalBuffer tree;
  metal::MetalBuffer laneRows;
  metal::MetalBuffer before;
  metal::MetalBuffer indices;
};

struct NgramEmbedding final {
  static void addGate(metal::CommandGraph &graph, metal::MetalBuffer key, metal::MetalBuffer value,
                      metal::MetalBuffer streams, const NormWeights &keyNorm, const NormWeights &queryNorm,
                      const NormWeights &convolutionNorm, metal::MetalBuffer gated,
                      metal::MetalBuffer convolutionInput, NgramShape shape, uint32_t rows);
  // `histories` holds each sequence's history before its rows and, for a prompt, after them (another buffer).
  // With `tree`, the taps follow each row's path and addCommit writes the history.
  static void addConvolution(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                             const LaneTable &histories, metal::MetalBuffer taps, metal::MetalBuffer gated,
                             metal::MetalBuffer streams, NgramShape shape, metal::MetalBuffer layout,
                             const LayoutRows &rows, metal::MetalBuffer tree = {});
  // The history after the first `rows` rows of one sequence's prefill.
  static void addHistory(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                         metal::MetalBuffer historyIn, metal::MetalBuffer historyOut, NgramShape shape,
                         uint32_t rows);
  // The history after each lane's accepted path (`paths`, a row mask a lane, metal/abi/VerifyTree.h).
  static void addCommit(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                        std::span<const metal::MetalBuffer> historyIn, std::span<const metal::MetalBuffer> historyOut,
                        metal::MetalBuffer paths, NgramShape shape, metal::MetalBuffer layout,
                        const LayoutRows &rows);
  // One lane's history after its path's first `pathRows` rows, bit for bit what addCommit would write;
  // a path of fewer rows leaves `fold` as it was.
  static void addFold(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput, metal::MetalBuffer historyIn,
                      metal::MetalBuffer fold, metal::MetalBuffer path, NgramShape shape, metal::MetalBuffer layout,
                      uint32_t stepRows, uint32_t pathRows);
  // Sets the lane and row counts of `params`.
  static void addHash(metal::CommandGraph &graph, NgramHashBuffers buffers, NgramHashParams params,
                      const StepRows &step, uint32_t heads);
};

} // namespace splash::ops
