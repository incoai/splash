#include "ops/HyperConnection.hpp"

#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = HYPER_CONNECTION_ROW_THREADS;

void requireShape(HyperShape shape) {
  if (!shape.hidden || !shape.streams || shape.streams > HYPER_CONNECTION_MAXIMUM_STREAMS)
    throw std::invalid_argument("invalid hyper-connection shape");
}

uint32_t groups(uint32_t width) { return (width + kThreads - 1) / kThreads; }

HyperConnectionParams hyperParams(HyperShape shape, uint32_t rows, bool inject = false) {
  return {rows, shape.hidden, shape.streams, shape.rank, inject ? 1u : 0u};
}

// The bytes of `rows` rows of the fp32 streams, of `rows` bf16 rows of
// `width` values, and of `rows` rows' injection weights, an fp32 per stream.
uint64_t streamBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }
uint64_t bfloat16Bytes(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t weightBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.streams * sizeof(float); }

// The loop adapter's kernels are the norm's shapes (hyper_connection_norm_compiled).
void requireLoopShape(HyperShape shape) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no loop adapter kernel for the shape");
}

} // namespace

std::string hyperNormKernel(uint32_t groupRows, uint32_t hidden, bool combines) {
  return std::string(combines ? "hyper_connection_combine_norm_" : "hyper_connection_norm_") +
         (groupRows ? "streams" + std::to_string(groupRows) + "_" : std::string("loaded_")) + std::to_string(hidden);
}

uint32_t HyperConnection::normGroupRows(uint32_t rows, uint32_t cores, uint32_t rowThreadgroupsPerCore) noexcept {
  if (rows > HYPER_CONNECTION_NORM_STREAM_ROWS) return 0;
  return uint64_t{rows} * HYPER_CONNECTION_MAXIMUM_STREAMS <= uint64_t{rowThreadgroupsPerCore} * cores ? 1 : 2;
}

void HyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                              HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(embedding, bfloat16Bytes(rows, shape.hidden), "hyper-connection embedding");
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  graph.add("hyper_connection_init", {std::move(embedding), std::move(streams)}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                              metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                              HyperShape shape, uint32_t rows, metal::MetalBuffer branch,
                              const HyperNormScratch &scratch, uint32_t groupRows) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  const bool injects = static_cast<bool>(inject), combines = static_cast<bool>(branch);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (injects || combines) requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  if (combines) requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  // A mix binds its norm in the slots it does not use.
  std::vector<metal::MetalBuffer> bindings{std::move(streams),
                                           norm.buffer,
                                           injects ? inject : norm.buffer,
                                           std::move(normalized),
                                           injects || combines ? weights : norm.buffer,
                                           combines ? branch : norm.buffer};
  // Decode's few rows run a threadgroup per stream of groupRows rows, the
  // rest one per row (kernels/shared/hyper_connection.metal).
  if (rows > HYPER_CONNECTION_NORM_STREAM_ROWS) {
    graph.add(hyperNormKernel(0, shape.hidden, combines), std::move(bindings), hyperParams(shape, rows, injects),
              {rows, 1, 1}, {kThreads, 1, 1});
    return;
  }
  if (!groupRows || groupRows > HYPER_CONNECTION_NORM_GROUP_ROWS)
    throw std::invalid_argument("invalid hyper-connection norm group rows");
  if (injects) {
    requireBytes(scratch.partials, HyperNormScratch::kPartialsBytes, "hyper-connection norm partials");
    requireBytes(scratch.counters, HyperNormScratch::kCountersBytes, "hyper-connection norm counters");
  }
  bindings.push_back(injects ? scratch.partials : norm.buffer);
  bindings.push_back(injects ? scratch.counters : norm.buffer);
  graph.add(hyperNormKernel(groupRows, shape.hidden, combines), std::move(bindings),
            hyperParams(shape, rows, injects), {shape.streams, (rows + groupRows - 1) / groupRows, 1},
            {kThreads, 1, 1});
}

PreparedInput HyperConnection::addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(low, bfloat16Bytes(rows, shape.rank), "hyper-connection low");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_low", {std::move(low)}, hyperParams(shape, rows), {groups(rows * shape.rank), 1, 1},
              {kThreads, 1, 1});
    return {};
  }
  requireTableScratch(scratch, layout, shape.rank, rows);
  graph.add(std::string("hyper_connection_low") + tableSuffix(layout), {low, scratch.input, scratch.sums},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
  return {std::move(low), layout};
}

PreparedInput HyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized,
                                      metal::MetalBuffer gate, metal::MetalBuffer mixed, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(gate, bfloat16Bytes(rows, shape.width()), "hyper-connection gate");
  requireBytes(mixed, bfloat16Bytes(rows, shape.hidden), "hyper-connection mix");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_mix", {std::move(normalized), std::move(gate), std::move(mixed)},
              hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
    return {};
  }
  // Each threadgroup writes whole spans of its 256 values.
  if (shape.hidden % kThreads) throw std::invalid_argument("a mix table takes whole threadgroups of values");
  requireTableScratch(scratch, layout, shape.hidden, rows);
  graph.add(std::string("hyper_connection_mix") + tableSuffix(layout),
            {std::move(normalized), std::move(gate), mixed, scratch.input, scratch.sums}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
  return {std::move(mixed), layout};
}

void HyperConnection::addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                 metal::MetalBuffer weights, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  graph.add("hyper_connection_combine", {std::move(streams), std::move(branch), std::move(weights)},
            hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addSteer(metal::CommandGraph &graph, metal::MetalBuffer streams,
                               metal::MetalBuffer directions, HyperSteer steer, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!rows || !std::isfinite(steer.scale)) throw std::invalid_argument("invalid control vector step");
  requireBytes(streams, uint64_t{rows} * shape.width() * sizeof(float), "steered streams");
  requireBytes(directions, (uint64_t{steer.layer} + 1) * shape.hidden * sizeof(float), "control vector directions");
  const uint32_t mode = steer.project ? HYPER_CONNECTION_STEER_PROJECT : HYPER_CONNECTION_STEER_ADD;
  const HyperSteerParams params{rows, shape.hidden, shape.streams, steer.layer, mode, steer.scale};
  graph.add("hyper_connection_steer", {std::move(streams), std::move(directions)}, params,
            {rows, shape.streams, 1}, {kThreads, 1, 1});
}

void HyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                    metal::MetalBuffer destination, RowRegion to, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!rows || uint64_t{to.column} + shape.hidden > to.stride) throw std::invalid_argument("invalid stream mean");
  requireBytes(streams, streamBytes(shape, rows), "stream mean input");
  requireBytes(destination, (uint64_t{to.row} + rows) * to.stride * sizeof(uint16_t), "stream mean output");
  const HyperStreamMeanParams mean{rows, shape.hidden, shape.streams, to.row, to.stride, to.column};
  graph.add("hyper_connection_stream_mean", {std::move(streams), std::move(destination)}, mean,
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  const uint64_t streams = streamBytes(shape, rows), gate = streamBytes(shape, 1);
  requireBytes(entry.streams, streams, "loop entry streams");
  requireBytes(entry.exits, streams, "loop entry exits");
  requireBytes(entry.anchor, streams, "loop entry anchor");
  requireBytes(entry.delta, streams, "loop entry delta");
  if (!entry.exitNorm.float32) throw std::invalid_argument("the loop entry's norm is not F32");
  requireBytes(entry.exitNorm.buffer, gate, "loop entry norm");
  requireBytes(entry.stateGate, gate, "loop entry state gate");
  requireBytes(entry.mixGate, gate, "loop entry mix gate");
  graph.add("loop_adapter_entry_" + std::to_string(shape.hidden),
            {entry.streams, entry.exits, entry.anchor, entry.delta, entry.exitNorm.buffer, entry.stateGate,
             entry.mixGate},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                                   metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "loop mixer streams");
  requireBytes(delta, streamBytes(shape, rows), "loop mixer delta");
  requireBytes(kappa, streamBytes(shape, 1), "loop mixer kappa");
  requireBytes(gamma, streamBytes(shape, 1), "loop mixer gamma");
  graph.add("loop_adapter_mixer_" + std::to_string(shape.hidden),
            {std::move(streams), std::move(delta), std::move(kappa), std::move(gamma)}, hyperParams(shape, rows),
            {rows, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
