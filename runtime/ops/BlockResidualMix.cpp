#include "ops/BlockResidualMix.hpp"

#include "metal/abi/BlockResidualMix.h"
#include "metal/abi/MessageGate.h"
#include "ops/BufferExtent.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

// A threadgroup a row (metal/abi/BlockResidualMix.h).
constexpr metal::DispatchSize kThreads{BLOCK_RESIDUAL_MIX_THREADS, 1, 1};

// States and queries the kernels hold, of rows they divide into quads, and
// buffers that hold them.
void requireStates(const BlockResidualStates &states, const metal::MetalBuffer &queries, BlockResidualShape shape,
                   uint32_t rows) {
  if (!rows || shape.stack + 1 > BLOCK_RESIDUAL_MIX_MAXIMUM_STATES || !shape.queries ||
      shape.queries > BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES || (shape.stack && states.planeRows < rows))
    throw std::invalid_argument("invalid block residual mix shape");
  if (!shape.hidden || shape.hidden % 4 || shape.hidden > BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN)
    throw std::invalid_argument("a block residual mix is of rows of whole float4s, at most " +
                                std::to_string(BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN) + " values");
  requireBytes(states.current, uint64_t{rows} * shape.hidden * (states.currentFloat ? 4 : 2),
               "block residual mix current rows");
  if (shape.stack)
    requireBytes(states.stack, (uint64_t{shape.stack - 1} * states.planeRows + rows) * shape.hidden * 2,
                 "block residual mix stack");
  requireBytes(queries, uint64_t{shape.queries} * shape.hidden * sizeof(float), "block residual mix queries");
}

// The scores' scale, hidden^-1/2, as the source scales its dot products.
BlockResidualMixParams mixParams(const BlockResidualStates &states, BlockResidualShape shape, uint32_t rows) {
  return {.rows = rows,
          .hidden = shape.hidden,
          .stack = shape.stack,
          .queries = shape.queries,
          .stack_plane = states.planeRows * shape.hidden,
          .message_plane = 0,
          .scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(shape.hidden)))};
}

// Without stack states the kernel reads no stack, which binds the current
// rows.
metal::MetalBuffer stackBinding(const BlockResidualStates &states, BlockResidualShape shape) {
  return shape.stack ? states.stack : states.current;
}

// Adds `kernel` of `bindings`, or, of current rows that are a convolution's
// (BlockResidualStates::convolution), its _convolved form, the convolution's
// bindings after them.
void addRows(metal::CommandGraph &graph, std::string kernel, metal::BufferList bindings,
             const BlockResidualStates &states, BlockResidualShape shape, uint32_t rows) {
  const BlockResidualMixParams mix = mixParams(states, shape, rows);
  if (!states.convolution) {
    graph.add(std::move(kernel), std::move(bindings), mix, {rows, 1, 1}, kThreads);
    return;
  }
  const ShortConvVerify &c = *states.convolution;
  if (shape.queries != 1 || !states.currentFloat || c.shape.channels != shape.hidden || c.rows.rows != rows ||
      !c.buffers.output.sameView(states.current))
    throw std::invalid_argument("invalid block residual mix of a convolution's rows");
  // Without a residual the kernels read none: its slot binds the current rows.
  for (const metal::MetalBuffer &buffer :
       {c.buffers.input, c.buffers.taps, c.buffers.residual ? c.buffers.residual : states.current, c.layout, c.tree, c.tape})
    bindings.push_back(buffer);
  graph.add(kernel + "_convolved", std::move(bindings),
            BlockResidualMixConvolutionParams{
                mix, ShortConvolution::verifyParams(c.buffers, c.shape, c.matrices, c.state, c.layout, c.rows, c.tree,
                                                    c.tape, ShortConvOutput::Sum)},
            {rows, 1, 1}, kThreads);
  graph.addresses(c.matrices);
}

} // namespace

void BlockResidualMix::addMix(metal::CommandGraph &graph, const BlockResidualStates &states, metal::MetalBuffer queries,
                              metal::MetalBuffer output, metal::MetalBuffer gates, BlockResidualShape shape,
                              uint32_t rows, const BlockResidualMessages *messages) {
  requireStates(states, queries, shape, rows);
  requireBytes(output, uint64_t{rows} * shape.queries * shape.hidden * sizeof(float), "block residual mix output");
  requireBytes(gates, uint64_t{rows} * sizeof(MessageGateRow), "block residual mix gate rows");
  if (states.currentFloat == static_cast<bool>(messages))
    throw std::invalid_argument("a mix for message gates is of bf16 rows with its layer's messages, or of fp32 rows");
  metal::BufferList bindings{stackBinding(states, shape), states.current, std::move(queries), std::move(output),
                             std::move(gates)};
  if (!messages) {
    addRows(graph, "block_residual_mix", std::move(bindings), states, shape, rows);
    return;
  }
  // The messages' kernel convolves nothing: a convolution there would be dropped.
  if (states.convolution) throw std::invalid_argument("a mix for message gates runs no convolution");
  if (messages->planeRows < rows) throw std::invalid_argument("invalid block residual messages");
  requireBytes(messages->states,
               (uint64_t{MESSAGE_GATE_MESSAGE_STATES - 1} * messages->planeRows + rows) * shape.hidden * 2,
               "block residual messages' states");
  requireBytes(messages->queries, uint64_t{MESSAGE_GATE_MESSAGES} * shape.hidden * sizeof(float),
               "block residual messages' queries");
  bindings.push_back(messages->states);
  bindings.push_back(messages->queries);
  BlockResidualMixParams p = mixParams(states, shape, rows);
  p.message_plane = messages->planeRows * shape.hidden;
  graph.add("block_residual_mix_messages", std::move(bindings), p, {rows, 1, 1}, kThreads);
}

PreparedInput BlockResidualMix::addMixNorm(metal::CommandGraph &graph, const BlockResidualStates &states,
                                           metal::MetalBuffer queries, std::span<const NormWeights> norms,
                                           std::span<const metal::MetalBuffer> outputs, BlockResidualShape shape,
                                           uint32_t rows) {
  requireStates(states, queries, shape, rows);
  if (norms.size() != shape.queries || outputs.size() != shape.queries)
    throw std::invalid_argument("invalid block residual mix norms");
  for (uint32_t q = 0; q < shape.queries; ++q) {
    if (!norms[q].float32) throw std::invalid_argument("a block residual mix norm is not F32");
    requireDefaultEpsilon(norms[q], "block residual mix norm");
    requireBytes(norms[q].buffer, norms[q].bytes(shape.hidden), "block residual mix norm");
    requireBytes(outputs[q], uint64_t{rows} * shape.hidden * sizeof(uint16_t), "block residual mix normalized");
  }
  metal::BufferList bindings{stackBinding(states, shape), states.current, std::move(queries)};
  if (states.convolution) {
    bindings.push_back(norms[0].buffer);
    bindings.push_back(outputs[0]);
    addRows(graph, "block_residual_mix_norm", std::move(bindings), states, shape, rows);
    return {};
  }
  // Unused norm and output slots bind the first query's, which they never
  // read or write.
  const auto slot = [&](uint32_t q) { return q < shape.queries ? q : 0; };
  for (uint32_t q = 0; q < BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES; ++q) bindings.push_back(norms[slot(q)].buffer);
  for (uint32_t q = 0; q < BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES; ++q) bindings.push_back(outputs[slot(q)]);
  addRows(graph, states.currentFloat ? "block_residual_mix_norm_f32" : "block_residual_mix_norm", std::move(bindings),
          states, shape, rows);
  return {};
}

} // namespace splash::ops
