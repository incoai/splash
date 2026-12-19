#include "ops/ShortConvolution.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/ShortConvolution.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kTaps = SHORT_CONVOLUTION_TAPS;
constexpr uint32_t kStateRows = SHORT_CONVOLUTION_STATE_ROWS;
// The channels a thread takes, and the most threads a threadgroup, which of a
// grid of few tiles takes fewer, so that they spread over the cores: a grid's
// tiles are its threadgroups of one run of channels, x by z, each a
// sequence's tile of rows (a verify step's of one row) or the commit's state
// row of a lane.
constexpr uint32_t kRun = 4, kMostThreads = 1024, kFewTiles = 16, kFewTilesThreads = 64;
// The rows a threadgroup takes of a prompt chunk, which it passes down its
// tile, and of a verify step, whose rows follow their paths.
constexpr uint32_t kPromptTileRows = 16, kVerifyTileRows = 1;

// A grid of `runs` runs of columns, a thread each, in threadgroups of whole
// simdgroups: `x` by the runs' threadgroups `sets` times over by `z`.
struct RunGrid final {
  metal::DispatchSize groups, threads;
};
RunGrid runGrid(uint32_t runs, uint32_t x, uint32_t sets, uint32_t z) {
  const uint32_t threads =
      std::min((runs + 31) / 32 * 32, uint64_t{x} * z <= kFewTiles ? kFewTilesThreads : kMostThreads);
  return {{x, uint64_t{sets} * ((runs + threads - 1) / threads), z}, {threads, 1, 1}};
}
// Of a convolution of `shape` over a layout's rows, or of `convolutions` of it.
RunGrid tileGrid(ShortConvShape shape, const LayoutRows &rows, uint32_t tileRows, uint32_t convolutions = 1) {
  return runGrid(shape.channels / kRun, (rows.bound + tileRows - 1) / tileRows, convolutions, rows.sequences);
}

bool runs(uint64_t values) { return values % kRun == 0; }

// A dynamic convolution's heads split its channels evenly, each in whole runs.
void requireShape(ShortConvShape shape) {
  if (!shape.channels || !runs(shape.channels) ||
      (shape.dynamic() && shape.channels % (uint64_t{kRun} * shape.dynamicHeads)))
    throw std::invalid_argument("invalid short convolution shape");
}

// The convolution's columns lie in its state matrix's, in whole runs.
void requireState(ShortConvShape shape, ShortConvState state) {
  if (uint64_t{state.column} + shape.channels > state.stride || !runs(state.column) || !runs(state.stride))
    throw std::invalid_argument("invalid short convolution state");
}

// The source divides the sum of the taps' products and the input by
// sqrt(taps + 1), or for dynamic taps, whose products count twice as many
// weights, sqrt(2 taps + 1): 3 at four taps.
float divisor(ShortConvShape shape) {
  return static_cast<float>(std::sqrt(static_cast<double>((shape.dynamic() ? 2 : 1) * kTaps + 1)));
}

// The values a row of the convolution's input holds: its own stride, or its
// channels.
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

// The bytes of `rows` bf16 or fp32 rows of `width` values, and of a state
// matrix whose last row reaches the convolution's columns.
uint64_t bfloat16Rows(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t floatRows(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(float); }
uint64_t stateExtent(ShortConvShape shape, ShortConvState state) {
  return rowBytes(kStateRows, state.stride, uint64_t{state.column} + shape.channels, sizeof(uint16_t));
}

// Throws unless `matrices` holds each of `sequences` sequences' state matrix
// before its rows and, where the convolution writes them, after them, each
// reaching the convolution's columns.
void requireMatrices(const LaneTable &matrices, uint32_t sequences, ShortConvShape shape, ShortConvState state,
                     bool next) {
  const uint64_t bytes = stateExtent(shape, state);
  if (next)
    requireLaneTable(matrices, sequences,
                     {{bytes, "short convolution state"}, {bytes, "short convolution next state"}});
  else
    requireLaneTable(matrices, sequences, {{bytes, "short convolution state"}});
}

// Throws unless the buffers hold a convolution's `rows` rows written as
// `output` asks: its input's channels within its rows, a residual where the
// output adds one, the dynamic taps of a dynamic shape.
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

// Throws unless a verify step's tree rows and tape hold its rows, the tape
// the state's columns.
void requireTape(metal::MetalBuffer tree, metal::MetalBuffer tape, ShortConvShape shape, ShortConvState state,
                 uint32_t rows) {
  requireBytes(tree, uint64_t{rows} * sizeof(SplashTreeRow), "short convolution tree rows");
  requireBytes(tape, rowBytes(rows, state.stride, uint64_t{state.column} + shape.channels, sizeof(uint16_t)),
               "short convolution tape");
}

// A prompt's states captured inside its sequences, checked against its rows.
void requireCaptures(std::span<const ShortConvCapture> captures, const LayoutRows &rows, ShortConvShape shape,
                     ShortConvState state) {
  for (const ShortConvCapture &capture : captures) {
    if (capture.sequence >= rows.sequences || !capture.row)
      throw std::invalid_argument("invalid short convolution capture");
    requireBytes(capture.state, stateExtent(shape, state), "short convolution captured state");
  }
}

// `kernel` of `bindings` and then the captures' buffers, a dispatch of the
// convolution's rows with the first SHORT_CONVOLUTION_CAPTURES captures and
// one of each later group's alone. The captures a dispatch does not write bind
// `idle`, a buffer of it.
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
  // A verify block's paths are row masks of 32 rows, and its state follows
  // the path it accepts (addCommit), from the inputs its rows copy into the
  // tape; a prompt writes its state after its rows, and captures are a
  // prompt's.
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
  // The buffers a dispatch does not touch bind another of its buffers: the
  // dynamic taps and the tree the static taps, the residual, the tape and
  // the unused captures the output.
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
  // A verify block's rows, along its paths, into the tape, or a prompt's and
  // its states (addConvolution).
  const bool inTree = static_cast<bool>(tree), writeState = !inTree;
  requireLayoutRows(rows, inTree ? 32 : std::numeric_limits<uint32_t>::max());
  const ShortConvBuffers &first = buffers[0], &second = buffers[1];
  if ((inTree && !captures.empty()) || inTree != static_cast<bool>(tape) || states[0].stride != states[1].stride ||
      inputStride(first, shape) != inputStride(second, shape) ||
      (shape.dynamic() && first.dynamicStride != second.dynamicStride))
    throw std::invalid_argument("invalid short convolution pair");
  // In one dispatch each writes its state's columns and its output: the two's
  // columns lie apart, and their outputs are not one view.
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
  // A static shape binds each convolution's taps in its dynamic taps' slot,
  // which it does not read, and a prompt's the tree's and the tape's as
  // addConvolution's.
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
  // RoundedSum convolves the rows its kernel computes: no view of wider
  // input rows. Sum convolves its input's rows.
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

// The commit's dispatch over `sequences` lanes of a step of `stepRows` rows,
// each lane's state after its whole path, or with pathRows a fold's after
// its path's first pathRows rows (short_convolution_commit).
void addPathState(metal::CommandGraph &graph, metal::MetalBuffer tape, std::span<const metal::MetalBuffer> stateIn,
                  std::span<const metal::MetalBuffer> stateOut, metal::MetalBuffer paths, uint32_t columns,
                  metal::MetalBuffer layout, uint32_t sequences, uint32_t stepRows, uint32_t pathRows) {
  if (!columns || columns % SHORT_CONVOLUTION_COMMIT_COLUMNS || stateIn.size() != sequences ||
      stateOut.size() != sequences)
    throw std::invalid_argument("invalid short convolution commit");
  // The GPU's paths are of the lanes' verify rows, any of which they may hold.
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
  // A path is a row mask of a lane's rows, at most 32 of the step's.
  if (!stepRows || !pathRows || pathRows > 32)
    throw std::invalid_argument("invalid short convolution fold");
  addPathState(graph, std::move(tape), std::span(&stateIn, 1), std::span(&fold, 1), std::move(path), columns,
               std::move(layout), 1, stepRows, pathRows);
}

} // namespace splash::ops
