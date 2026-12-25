#include "ops/NgramEmbedding.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/NgramEmbedding.h"
#include "ops/BufferExtent.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = HYPER_CONNECTION_ROW_THREADS;

void requireShape(NgramShape shape) {
  if (!shape.hidden || !shape.streams || shape.streams > HYPER_CONNECTION_MAXIMUM_STREAMS || !shape.taps ||
      !shape.dilation)
    throw std::invalid_argument("invalid n-gram embedding shape");
}

uint32_t groups(uint32_t width) { return (width + kThreads - 1) / kThreads; }

NgramEmbeddingParams ngramParams(NgramShape shape, uint32_t rows, bool tree = false, uint32_t sequences = 0,
                                 uint32_t foldRows = 0) {
  return {rows, shape.hidden, shape.streams, shape.taps, shape.dilation, tree ? 1u : 0u, sequences, foldRows};
}

// The convolution input and the history are bf16, the gated values fp32.
uint64_t bfloat16Rows(NgramShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(uint16_t); }
uint64_t floatRows(NgramShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }
uint64_t streamBytes(NgramShape shape, uint32_t rows) {
  return uint64_t{rows} * shape.width() * elementBytes(shape.streamElement);
}
uint64_t historyBytes(NgramShape shape) { return bfloat16Rows(shape, shape.history()); }

// With foldRows, the history after the paths' first foldRows rows alone.
void addPathHistory(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                    std::span<const metal::MetalBuffer> historyIn, std::span<const metal::MetalBuffer> historyOut,
                    metal::MetalBuffer paths, NgramShape shape, metal::MetalBuffer layout, uint32_t sequences,
                    uint32_t stepRows, uint32_t foldRows) {
  requireShape(shape);
  if (historyIn.size() != sequences || historyOut.size() != sequences)
    throw std::invalid_argument("invalid n-gram embedding commit");
  requireBytes(convolutionInput, bfloat16Rows(shape, stepRows), "n-gram embedding convolution input");
  for (const metal::MetalBuffer &history : historyIn)
    requireBytes(history, historyBytes(shape), "n-gram embedding history");
  for (const metal::MetalBuffer &history : historyOut)
    requireBytes(history, historyBytes(shape), "n-gram embedding next history");
  requireBytes(paths, uint64_t{sequences} * sizeof(uint32_t), "n-gram embedding accepted path");
  requireBytes(layout, uint64_t{sequences} * sizeof(SplashLaneRows), "n-gram embedding layout");
  graph.add("ngram_embedding_commit", {std::move(convolutionInput), std::move(paths), std::move(layout)},
            ngramParams(shape, stepRows, false, sequences, foldRows),
            {shape.history(), groups(shape.width()), sequences}, {kThreads, 1, 1});
  graph.addresses(laneTable({historyIn, historyOut}), true);
}

} // namespace

void NgramEmbedding::addGate(metal::CommandGraph &graph, metal::MetalBuffer key, metal::MetalBuffer value,
                             metal::MetalBuffer streams, const NormWeights &keyNorm, const NormWeights &queryNorm,
                             const NormWeights &convolutionNorm, metal::MetalBuffer gated,
                             metal::MetalBuffer convolutionInput, NgramShape shape, uint32_t rows) {
  requireShape(shape);
  if (!keyNorm.float32 || !queryNorm.float32 || !convolutionNorm.float32)
    throw std::invalid_argument("the n-gram embedding norms are not F32");
  for (const NormWeights *norm : {&keyNorm, &queryNorm, &convolutionNorm})
    requireDefaultEpsilon(*norm, "n-gram embedding norm");
  requireBytes(key, bfloat16Rows(shape, rows), "n-gram embedding key");
  requireBytes(value, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "n-gram embedding value");
  requireBytes(streams, streamBytes(shape, rows), "n-gram embedding streams");
  requireBytes(keyNorm.buffer, keyNorm.bytes(shape.width()), "n-gram embedding key norm");
  requireBytes(queryNorm.buffer, queryNorm.bytes(shape.width()), "n-gram embedding query norm");
  requireBytes(convolutionNorm.buffer, convolutionNorm.bytes(shape.width()), "n-gram embedding convolution norm");
  requireBytes(gated, floatRows(shape, rows), "n-gram embedding gated");
  requireBytes(convolutionInput, bfloat16Rows(shape, rows), "n-gram embedding convolution input");
  graph.add(kernelInstance("ngram_embedding_gate", shape.streamElement),
            {std::move(key), std::move(value), std::move(streams), keyNorm.buffer, queryNorm.buffer,
             convolutionNorm.buffer, std::move(gated), std::move(convolutionInput)},
            ngramParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

void NgramEmbedding::addConvolution(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                                    const LaneTable &histories, metal::MetalBuffer taps, metal::MetalBuffer gated,
                                    metal::MetalBuffer streams, NgramShape shape, metal::MetalBuffer layout,
                                    const LayoutRows &rows, metal::MetalBuffer tree) {
  requireShape(shape);
  // A verify block's paths are 32-bit row masks, and its history follows the path it accepts (addCommit).
  const bool inTree = static_cast<bool>(tree);
  requireLayoutRows(rows, inTree ? 32 : std::numeric_limits<uint32_t>::max());
  if (inTree) requireBytes(tree, uint64_t{rows.rows} * sizeof(SplashTreeRow), "n-gram embedding tree rows");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "n-gram embedding layout");
  requireBytes(convolutionInput, bfloat16Rows(shape, rows.rows), "n-gram embedding convolution input");
  if (inTree)
    requireLaneTable(histories, rows.sequences, {{historyBytes(shape), "n-gram embedding history"}});
  else
    requireLaneTable(histories, rows.sequences,
                     {{historyBytes(shape), "n-gram embedding history"},
                      {historyBytes(shape), "n-gram embedding next history"}});
  requireBytes(taps, uint64_t{shape.width()} * shape.taps * sizeof(float), "n-gram embedding convolution taps");
  requireBytes(gated, floatRows(shape, rows.rows), "n-gram embedding gated");
  requireBytes(streams, streamBytes(shape, rows.rows), "n-gram embedding streams");
  // Without a tree the kernel binds another buffer for it and reads none of it.
  metal::MetalBuffer treeRows = inTree ? std::move(tree) : taps;
  graph.add(kernelInstance("ngram_embedding_conv", shape.streamElement),
            {std::move(convolutionInput), std::move(taps), std::move(gated), std::move(streams), std::move(layout),
             std::move(treeRows)},
            ngramParams(shape, rows.rows, inTree, rows.sequences),
            {rows.bound + (inTree ? 0 : shape.history()), groups(shape.width()), rows.sequences},
            {kThreads, 1, 1});
  graph.addresses(histories, !inTree);
}

void NgramEmbedding::addHistory(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                                metal::MetalBuffer historyIn, metal::MetalBuffer historyOut, NgramShape shape,
                                uint32_t rows) {
  requireShape(shape);
  if (!rows) throw std::invalid_argument("invalid n-gram embedding history");
  requireBytes(convolutionInput, bfloat16Rows(shape, rows), "n-gram embedding convolution input");
  requireBytes(historyIn, historyBytes(shape), "n-gram embedding history");
  requireBytes(historyOut, historyBytes(shape), "n-gram embedding next history");
  graph.add("ngram_embedding_history", {std::move(convolutionInput), std::move(historyIn), std::move(historyOut)},
            ngramParams(shape, rows), {shape.history(), groups(shape.width()), 1}, {kThreads, 1, 1});
}

void NgramEmbedding::addCommit(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                               std::span<const metal::MetalBuffer> historyIn,
                               std::span<const metal::MetalBuffer> historyOut, metal::MetalBuffer paths,
                               NgramShape shape, metal::MetalBuffer layout, const LayoutRows &rows) {
  // A path is a 32-bit row mask.
  requireLayoutRows(rows, 32);
  addPathHistory(graph, std::move(convolutionInput), historyIn, historyOut, std::move(paths), shape,
                 std::move(layout), rows.sequences, rows.rows, 0);
}

void NgramEmbedding::addFold(metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
                             metal::MetalBuffer historyIn, metal::MetalBuffer fold, metal::MetalBuffer path,
                             NgramShape shape, metal::MetalBuffer layout, uint32_t stepRows, uint32_t pathRows) {
  if (!stepRows || !pathRows || pathRows > 32) throw std::invalid_argument("invalid n-gram embedding fold");
  addPathHistory(graph, std::move(convolutionInput), std::span(&historyIn, 1), std::span(&fold, 1), std::move(path),
                 shape, std::move(layout), 1, stepRows, pathRows);
}

void NgramEmbedding::addHash(metal::CommandGraph &graph, NgramHashBuffers buffers, NgramHashParams params,
                             const StepRows &step, uint32_t heads) {
  if (heads != (params.ngram - 1) * params.heads_per_ngram || heads > NGRAM_EMBEDDING_MAXIMUM_HEADS ||
      params.ngram > NGRAM_EMBEDDING_MAXIMUM_NGRAM)
    throw std::invalid_argument("invalid n-gram hash");
  requireStepRows(step);
  params.lanes = step.lanes;
  params.rows = step.rows;
  const uint64_t rows = step.rows;
  requireBytes(buffers.tokens, rows * sizeof(uint32_t), "n-gram hash token");
  requireBytes(buffers.tree, rows * sizeof(TreeRow), "n-gram hash tree row");
  requireBytes(buffers.laneRows, uint64_t{params.lanes} * sizeof(LaneRows), "n-gram hash lane rows");
  requireBytes(buffers.before, uint64_t{params.lanes} * (params.ngram - 1) * sizeof(uint32_t),
               "n-gram hash prior token");
  requireBytes(buffers.indices, rows * heads * sizeof(uint32_t), "n-gram hash index");
  graph.add("ngram_embedding_hash",
            {std::move(buffers.tokens), std::move(buffers.tree), std::move(buffers.laneRows), std::move(buffers.before),
             std::move(buffers.indices)},
            params, {groups(step.rows), 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
