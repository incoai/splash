#include "ops/ShortConvolution.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/ShortConvolution.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kTaps = SHORT_CONVOLUTION_TAPS;
constexpr uint32_t kStateRows = SHORT_CONVOLUTION_STATE_ROWS;
// Channels a thread takes, and the most threads a threadgroup, fewer on a grid of few tiles so that
// they spread over the cores.
constexpr uint32_t kRun = 4, kMostThreads = 1024, kFewTiles = 16, kFewTilesThreads = 64;
// A prompt's threadgroup passes its rows down its tile; a verify step's rows follow their paths.
constexpr uint32_t kPromptTileRows = 16, kVerifyTileRows = 1;

// A thread per run, in threadgroups of whole simdgroups.
struct RunGrid final {
  metal::DispatchSize groups, threads;
};
RunGrid runGrid(uint32_t runs, uint32_t x, uint32_t sets, uint32_t z) {
  const uint32_t threads =
      std::min((runs + 31) / 32 * 32, uint64_t{x} * z <= kFewTiles ? kFewTilesThreads : kMostThreads);
  return {{x, uint64_t{sets} * ((runs + threads - 1) / threads), z}, {threads, 1, 1}};
}
RunGrid tileGrid(ShortConvShape shape, const LayoutRows &rows, uint32_t tileRows, uint32_t convolutions = 1) {
  return runGrid(shape.channels / kRun, (rows.bound + tileRows - 1) / tileRows, convolutions, rows.sequences);
}

bool runs(uint64_t values) { return values % kRun == 0; }

void requireShape(ShortConvShape shape) {
  if (!shape.channels || !runs(shape.channels) ||
      (shape.dynamic() && shape.channels % (uint64_t{kRun} * shape.dynamicHeads)))
    throw std::invalid_argument("invalid short convolution shape");
}

void requireState(ShortConvShape shape, ShortConvState state) {
  if (uint64_t{state.column} + shape.channels > state.stride || !runs(state.column) || !runs(state.stride))
    throw std::invalid_argument("invalid short convolution state");
}

// sqrt(weights + 1), the input's the one; dynamic taps' products count twice as many weights.
float divisor(ShortConvShape shape) {
  return static_cast<float>(std::sqrt(static_cast<double>((shape.dynamic() ? 2 : 1) * kTaps + 1)));
}

uint32_t inputStride(const ShortConvBuffers &buffers, ShortConvShape shape) {
  return buffers.inputStride ? buffers.inputStride : shape.channels;
}

ShortConvolutionParams convolutionParams(ShortConvShape shape, uint32_t rows, ShortConvState state) {
  ShortConvolutionParams p{};
  p.rows = rows;
  p.channels = shape.channels;
  p.heads = shape.dynamicHeads;
  p.state_stride = state.stride;
  p.state_column = state.column;
  p.divisor = divisor(shape);
  p.input_stride = shape.channels;
  return p;
}

// In bytes; stateExtent reaches the convolution's columns of the last row.
uint64_t bfloat16Rows(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t floatRows(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(float); }
uint64_t stateExtent(ShortConvShape shape, ShortConvState state) {
  return rowBytes(kStateRows, state.stride, uint64_t{state.column} + shape.channels, sizeof(uint16_t));
}

// `next`: the convolution writes the sequences' states after its rows.
void requireMatrices(const LaneTable &matrices, uint32_t sequences, ShortConvShape shape, ShortConvState state,
                     bool next) {
  const uint64_t bytes = stateExtent(shape, state);
  if (next)
    requireLaneTable(matrices, sequences,
                     {{bytes, "short convolution state"}, {bytes, "short convolution next state"}});
  else
    requireLaneTable(matrices, sequences, {{bytes, "short convolution state"}});
}

void requireBuffers(const ShortConvBuffers &buffers, ShortConvShape shape, ShortConvOutput output, uint32_t rows) {
  const bool sum = output == ShortConvOutput::Sum, residual = static_cast<bool>(buffers.residual);
  const uint32_t stride = inputStride(buffers, shape);
  if (uint64_t{buffers.inputColumn} + shape.channels > stride || (output == ShortConvOutput::Plain && residual) ||
      (output == ShortConvOutput::RoundedSum && !residual) ||
      !runs(buffers.inputColumn) || !runs(stride) ||
      (shape.dynamic() && (buffers.dynamicStride < shape.dynamicHeads * kTaps || !runs(buffers.dynamicStride))))
    throw std::invalid_argument("invalid short convolution");
  requireBytes(buffers.input, rowBytes(rows, stride, uint64_t{buffers.inputColumn} + shape.channels, sizeof(uint16_t)),
               "short convolution input");
  requireBytes(buffers.taps, uint64_t{shape.channels} * kTaps * sizeof(float), "short convolution taps");
  if (shape.dynamic())
    requireBytes(buffers.dynamicTaps,
                 rowBytes(rows, buffers.dynamicStride, shape.dynamicHeads * kTaps, sizeof(uint16_t)),
                 "short convolution dynamic taps");
  if (residual)
    requireBytes(buffers.residual, sum ? bfloat16Rows(rows, shape.channels) : floatRows(rows, shape.channels),
                 "short convolution residual");
  requireBytes(buffers.output, sum ? floatRows(rows, shape.channels) : bfloat16Rows(rows, shape.channels),
               "short convolution output");
}

void requireTape(metal::MetalBuffer tree, metal::MetalBuffer tape, ShortConvShape shape, ShortConvState state,
                 uint32_t rows) {
  requireBytes(tree, uint64_t{rows} * sizeof(SplashTreeRow), "short convolution tree rows");
  requireBytes(tape, rowBytes(rows, state.stride, uint64_t{state.column} + shape.channels, sizeof(uint16_t)),
               "short convolution tape");
}

void requireCaptures(std::span<const ShortConvCapture> captures, const LayoutRows &rows, ShortConvShape shape,
                     ShortConvState state) {
  for (const ShortConvCapture &capture : captures) {
    if (capture.sequence >= rows.sequences || !capture.row)
      throw std::invalid_argument("invalid short convolution capture");
    requireBytes(capture.state, stateExtent(shape, state), "short convolution captured state");
  }
}

// The first dispatch convolves and takes the first SHORT_CONVOLUTION_CAPTURES captures, each later
// one only captures; unused capture slots bind `idle`.
void addCapturing(metal::CommandGraph &graph, const char *kernel, const metal::BufferList &bindings,
                  ShortConvolutionParams p, std::span<const ShortConvCapture> captures, const metal::MetalBuffer &idle,
                  const RunGrid &grid, const LaneTable &matrices) {
  size_t first = 0;
  do {
    const size_t count = std::min<size_t>(captures.size() - first, SHORT_CONVOLUTION_CAPTURES);
    p.captures = static_cast<uint32_t>(count);
    p.captures_only = first ? 1u : 0u;
    metal::BufferList all = bindings;
    for (size_t q = 0; q < SHORT_CONVOLUTION_CAPTURES; ++q) {
      const bool held = q < count;
      all.push_back(held ? captures[first + q].state : idle);
      p.capture_sequences[q] = held ? captures[first + q].sequence : 0;
      p.capture_rows[q] = held ? captures[first + q].row : 0;
    }
    graph.add(kernel, std::move(all), p, grid.groups, grid.threads);
    graph.addresses(matrices, p.write_state != 0);
    first += count;
  } while (first < captures.size());
}

} // namespace

void ShortConvolution::addConvolution(metal::CommandGraph &graph, const ShortConvBuffers &buffers,
                                      ShortConvShape shape, ShortConvOutput output, const LaneTable &matrices,
                                      ShortConvState state, metal::MetalBuffer layout, const LayoutRows &rows,
                                      std::span<const ShortConvCapture> captures, metal::MetalBuffer tree,
                                      metal::MetalBuffer tape) {
  requireShape(shape);
  requireState(shape, state);
  // A verify block's paths are masks of 32 rows and addCommit writes its state; a prompt writes its own.
  const bool inTree = static_cast<bool>(tree), writeState = !inTree;
  const bool sum = output == ShortConvOutput::Sum, residual = static_cast<bool>(buffers.residual);
  requireLayoutRows(rows, inTree ? 32 : std::numeric_limits<uint32_t>::max());
  if ((inTree && !captures.empty()) || inTree != static_cast<bool>(tape))
    throw std::invalid_argument("invalid short convolution");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "short convolution layout");
  requireBuffers(buffers, shape, output, rows.rows);
  requireMatrices(matrices, rows.sequences, shape, state, writeState);
  requireCaptures(captures, rows, shape, state);
  if (inTree) requireTape(tree, tape, shape, state, rows.rows);
  ShortConvolutionParams p = convolutionParams(shape, rows.rows, state);
  p.residual = residual ? 1u : 0u;
  p.write_state = writeState ? 1u : 0u;
  p.tree = inTree ? 1u : 0u;
  p.sequences = rows.sequences;
  p.dynamic_stride = buffers.dynamicStride;
  p.input_stride = inputStride(buffers, shape);
  p.input_column = buffers.inputColumn;
  p.tile_rows = inTree ? kVerifyTileRows : kPromptTileRows;
  // Buffers the dispatch does not touch bind another of its buffers.
  const metal::MetalBuffer &taps = buffers.taps, &result = buffers.output;
  addCapturing(graph, sum ? "short_convolution_sum" : "short_convolution",
               {buffers.input, taps, shape.dynamic() ? buffers.dynamicTaps : taps, residual ? buffers.residual : result,
                result, std::move(layout), inTree ? tree : taps, inTree ? tape : result},
               p, captures, result, tileGrid(shape, rows, p.tile_rows), matrices);
}

void ShortConvolution::addConvolutionPair(metal::CommandGraph &graph, std::span<const ShortConvBuffers, 2> buffers,
                                          ShortConvShape shape, std::span<const ShortConvState, 2> states,
                                          const LaneTable &matrices, metal::MetalBuffer layout, const LayoutRows &rows,
                                          std::span<const ShortConvCapture> captures, metal::MetalBuffer tree,
                                          metal::MetalBuffer tape) {
  requireShape(shape);
  const bool inTree = static_cast<bool>(tree), writeState = !inTree;
  requireLayoutRows(rows, inTree ? 32 : std::numeric_limits<uint32_t>::max());
  const ShortConvBuffers &first = buffers[0], &second = buffers[1];
  if ((inTree && !captures.empty()) || inTree != static_cast<bool>(tape) || states[0].stride != states[1].stride ||
      inputStride(first, shape) != inputStride(second, shape) ||
      (shape.dynamic() && first.dynamicStride != second.dynamicStride))
    throw std::invalid_argument("invalid short convolution pair");
  // One dispatch writes both, so their state columns and outputs must be apart.
  const uint32_t apart = states[0].column > states[1].column ? states[0].column - states[1].column
                                                             : states[1].column - states[0].column;
  if (apart < shape.channels) throw std::invalid_argument("a short convolution pair's state columns overlap");
  if (first.output.sameView(second.output)) throw std::invalid_argument("a short convolution pair writes one output");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "short convolution layout");
  for (size_t index = 0; index < buffers.size(); ++index) {
    requireState(shape, states[index]);
    requireBuffers(buffers[index], shape, ShortConvOutput::Plain, rows.rows);
    requireMatrices(matrices, rows.sequences, shape, states[index], writeState);
    requireCaptures(captures, rows, shape, states[index]);
    if (inTree) requireTape(tree, tape, shape, states[index], rows.rows);
  }
  ShortConvolutionParams p = convolutionParams(shape, rows.rows, states[0]);
  p.write_state = writeState ? 1u : 0u;
  p.tree = inTree ? 1u : 0u;
  p.sequences = rows.sequences;
  p.dynamic_stride = first.dynamicStride;
  p.input_stride = inputStride(first, shape);
  p.input_column = first.inputColumn;
  p.pair_input_column = second.inputColumn;
  p.pair_state_column = states[1].column;
  p.tile_rows = inTree ? kVerifyTileRows : kPromptTileRows;
  // Buffers the dispatch does not touch bind another of its buffers.
  addCapturing(graph, "short_convolution_pair",
               {first.input, second.input, first.taps, second.taps, shape.dynamic() ? first.dynamicTaps : first.taps,
                shape.dynamic() ? second.dynamicTaps : second.taps, first.output, second.output, std::move(layout),
                inTree ? tree : first.taps, inTree ? tape : first.output},
               p, captures, first.output, tileGrid(shape, rows, p.tile_rows, 2), matrices);
}

ShortConvolutionParams ShortConvolution::verifyParams(const ShortConvBuffers &buffers, ShortConvShape shape,
                                                      const LaneTable &matrices, ShortConvState state,
                                                      metal::MetalBuffer layout, const LayoutRows &rows,
                                                      metal::MetalBuffer tree, metal::MetalBuffer tape,
                                                      ShortConvOutput output) {
  requireShape(shape);
  requireState(shape, state);
  // A verify block's paths are row masks of 32 rows.
  requireLayoutRows(rows, 32);
  // RoundedSum convolves the rows its kernel computes, so it takes no input view.
  const bool computed = output == ShortConvOutput::RoundedSum;
  if (shape.dynamic() || output == ShortConvOutput::Plain || !tree || !tape ||
      (computed && (!buffers.residual || buffers.inputStride || buffers.inputColumn)))
    throw std::invalid_argument("invalid short convolution of a verify step that another kernel runs");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "short convolution layout");
  if (computed) {
    requireBytes(buffers.taps, uint64_t{shape.channels} * kTaps * sizeof(float), "short convolution taps");
    requireBytes(buffers.residual, floatRows(rows.rows, shape.channels), "short convolution residual");
    requireBytes(buffers.output, bfloat16Rows(rows.rows, shape.channels), "short convolution output");
  } else {
    requireBuffers(buffers, shape, output, rows.rows);
  }
  requireMatrices(matrices, rows.sequences, shape, state, false);
  requireTape(tree, tape, shape, state, rows.rows);
  ShortConvolutionParams p = convolutionParams(shape, rows.rows, state);
  p.residual = buffers.residual ? 1u : 0u;
  p.tree = 1;
  p.sequences = rows.sequences;
  p.input_stride = inputStride(buffers, shape);
  p.input_column = buffers.inputColumn;
  return p;
}

namespace {

// Each lane's state after its whole path, or after its first pathRows rows where that is not 0.
void addPathState(metal::CommandGraph &graph, metal::MetalBuffer tape, std::span<const metal::MetalBuffer> stateIn,
                  std::span<const metal::MetalBuffer> stateOut, metal::MetalBuffer paths, uint32_t columns,
                  metal::MetalBuffer layout, uint32_t sequences, uint32_t stepRows, uint32_t pathRows) {
  if (!columns || columns % SHORT_CONVOLUTION_COMMIT_COLUMNS || stateIn.size() != sequences ||
      stateOut.size() != sequences)
    throw std::invalid_argument("invalid short convolution commit");
  requireBytes(tape, bfloat16Rows(stepRows, columns), "short convolution tape");
  for (const metal::MetalBuffer &s : stateIn)
    requireBytes(s, ShortConvolution::stateBytes(columns), "short convolution state");
  for (const metal::MetalBuffer &s : stateOut)
    requireBytes(s, ShortConvolution::stateBytes(columns), "short convolution next state");
  requireBytes(paths, uint64_t{sequences} * sizeof(uint32_t), "short convolution accepted path");
  requireBytes(layout, uint64_t{sequences} * sizeof(SplashLaneRows), "short convolution layout");
  ShortConvolutionParams p{};
  p.rows = stepRows;
  p.channels = columns;
  p.sequences = sequences;
  p.state_stride = columns;
  p.captures = pathRows ? 1u : 0u;
  p.capture_rows[0] = pathRows;
  const RunGrid grid = runGrid(columns / SHORT_CONVOLUTION_COMMIT_COLUMNS, kStateRows, 1, sequences);
  graph.add("short_convolution_commit", {std::move(tape), std::move(paths), std::move(layout)}, p, grid.groups,
            grid.threads);
  graph.addresses(laneTable({stateIn, stateOut}), true);
}

} // namespace

void ShortConvolution::addCommit(metal::CommandGraph &graph, metal::MetalBuffer tape,
                                 std::span<const metal::MetalBuffer> stateIn,
                                 std::span<const metal::MetalBuffer> stateOut, metal::MetalBuffer paths,
                                 uint32_t columns, metal::MetalBuffer layout, const LayoutRows &rows) {
  // A lane's path is a row mask of its rows.
  requireLayoutRows(rows, 32);
  addPathState(graph, std::move(tape), stateIn, stateOut, std::move(paths), columns, std::move(layout),
               rows.sequences, rows.rows, 0);
}

void ShortConvolution::addFold(metal::CommandGraph &graph, metal::MetalBuffer tape, metal::MetalBuffer stateIn,
                               metal::MetalBuffer fold, metal::MetalBuffer path, uint32_t columns,
                               metal::MetalBuffer layout, uint32_t stepRows, uint32_t pathRows) {
  // A path is a mask of 32 rows.
  if (!stepRows || !pathRows || pathRows > 32)
    throw std::invalid_argument("invalid short convolution fold");
  addPathState(graph, std::move(tape), std::span(&stateIn, 1), std::span(&fold, 1), std::move(path), columns,
               std::move(layout), 1, stepRows, pathRows);
}

} // namespace splash::ops
