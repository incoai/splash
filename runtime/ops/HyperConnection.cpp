#include "ops/HyperConnection.hpp"

#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelSelection.hpp"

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

uint64_t groups(uint64_t width) { return (width + kThreads - 1) / kThreads; }

HyperConnectionParams hyperParams(HyperShape shape, uint32_t rows, bool inject = false) {
  return {rows, shape.hidden, shape.streams, shape.rank, inject ? 1u : 0u};
}

// The bytes of `rows` rows of streams, of `width` bf16 values, of an fp32 weight a stream and of an fp32 gate a value.
uint64_t streamBytes(HyperShape shape, uint32_t rows) {
  return uint64_t{rows} * shape.width() * elementBytes(shape.streamElement);
}
uint64_t bfloat16Bytes(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t weightBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.streams * sizeof(float); }
uint64_t gateBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }

// The loop adapter's kernels are the norm's shapes (hyper_connection_norm_compiled).
void requireLoopShape(HyperShape shape) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no loop adapter kernel for the shape");
}

} // namespace

std::string hyperNormKernel(uint32_t groupRows, uint32_t hidden, size_t branches, bool stores, bool codes) {
  if (branches > 2 || (branches == 2 && !stores) || (groupRows && (branches == 2 || !stores)))
    throw std::invalid_argument("no hyper-connection norm kernel for the branches");
  return std::string(!branches       ? "hyper_connection_norm_"
                     : !stores       ? "hyper_connection_branch_norm_"
                     : branches == 1 ? "hyper_connection_combine_norm_"
                                     : "hyper_connection_combine2_norm_") +
         (groupRows ? "streams" + std::to_string(groupRows) + "_" : std::string(codes ? "codes_" : "loaded_")) +
         std::to_string(hidden);
}

uint32_t HyperConnection::normGroupRows(uint32_t rows, uint32_t cores) noexcept {
  if (rows > HYPER_CONNECTION_NORM_STREAM_ROWS) return 0;
  return uint64_t{rows} * HYPER_CONNECTION_MAXIMUM_STREAMS <= uint64_t{kHyperNormThreadgroupsPerCore} * cores ? 1 : 2;
}

void HyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                              HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(embedding, bfloat16Bytes(rows, shape.hidden), "hyper-connection embedding");
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  graph.add(kernelInstance("hyper_connection_init", shape.streamElement), {std::move(embedding), std::move(streams)},
            hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                              metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                              HyperShape shape, uint32_t rows, const HyperBranches &branches,
                              const HyperNormScratch &scratch, uint32_t groupRows, bool codes) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  requireDefaultEpsilon(norm, "hyper-connection norm");
  const bool injects = static_cast<bool>(inject);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized,
               codes ? hyper_code_inverses(shape.width(), rows) + weightBytes(shape, rows)
                     : bfloat16Bytes(rows, shape.width()),
               "hyper-connection normalized");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (injects) requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  // A mix binds its norm in the slots it does not use.
  metal::BufferList bindings{std::move(streams), norm.buffer, injects ? inject : norm.buffer, std::move(normalized),
                             injects ? weights : norm.buffer};
  for (const HyperBranch &branch : branches.added) {
    requireBytes(branch.rows, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
    requireBytes(branch.weights, weightBytes(shape, rows), "hyper-connection branch weight");
    bindings.insert(bindings.end(), {branch.rows, branch.weights});
  }
  // Decode's few rows run a threadgroup per stream of groupRows rows, the rest one per row.
  const bool loaded = rows > HYPER_CONNECTION_NORM_STREAM_ROWS;
  bindings.resize(loaded ? 9 : 7, norm.buffer);
  const std::string kernel = kernelInstance(
      hyperNormKernel(loaded ? 0 : groupRows, shape.hidden, branches.added.size(), branches.stores, codes),
      shape.streamElement);
  if (loaded) {
    graph.add(kernel, std::move(bindings), hyperParams(shape, rows, injects), {rows, 1, 1},
              {HYPER_CONNECTION_LOADED_THREADS, 1, 1});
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
  graph.add(kernel, std::move(bindings), hyperParams(shape, rows, injects),
            {shape.streams, (rows + groupRows - 1) / groupRows, 1}, {kThreads, 1, 1});
}

PreparedInput HyperConnection::addNormTable(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                            const NormWeights &norm, metal::MetalBuffer inject,
                                            metal::MetalBuffer normalized, HyperShape shape, uint32_t rows,
                                            const HyperBranches &branches, const LinearScratch &scratch,
                                            const metal::MetalBuffer &parts) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden) ||
      shape.streamElement != FloatOutput::Float32 || !norm.float32 || branches.added.size() > 1 || !branches.stores)
    throw std::invalid_argument("no hyper-connection norm kernel into a table for the shape");
  requireDefaultEpsilon(norm, "hyper-connection norm");
  const uint32_t spans = shape.width() / GGUF_TABLE16_SPAN_INPUTS;
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireTableScratch(scratch, LinearInput::Table16, shape.width(), rows);
  requireBytes(parts, uint64_t{rows} * spans * HYPER_CONNECTION_SPAN_PARTS * sizeof(float), "hyper-connection parts");
  const bool injects = static_cast<bool>(inject), combines = !branches.added.empty();
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (combines) {
    requireBytes(branches.added.front().rows, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
    requireBytes(branches.added.front().weights, weightBytes(shape, rows), "hyper-connection branch weight");
  }
  graph.add(std::string(combines ? "hyper_connection_combine_norm" : "hyper_connection_norm") + "_table16_" +
                std::to_string(shape.hidden),
            {std::move(streams), norm.buffer, injects ? inject : norm.buffer, normalized,
             combines ? branches.added.front().rows : norm.buffer,
             combines ? branches.added.front().weights : norm.buffer, scratch.input, scratch.sums, parts},
            hyperParams(shape, rows, injects),
            {2 * spans, (rows + GGUF_TABLE16_ROWS - 1) / GGUF_TABLE16_ROWS, 1}, {GGUF_REGISTER_THREADS, 1, 1});
  return {std::move(normalized), LinearInput::Table16};
}

PreparedInput HyperConnection::addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(low, bfloat16Bytes(rows, shape.rank), "hyper-connection low");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_low", {std::move(low)}, hyperParams(shape, rows),
              {groups(uint64_t{rows} * shape.rank), 1, 1}, {kThreads, 1, 1});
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

// Fewer rows leave the down projection's threadgroups too few for the GPU.
bool HyperConnection::takesCodes(const Linear &prefill, uint32_t rows) noexcept {
  return int8PrefillPaths(prefill.calibration(), prefill.int8Activations(), StepKind::Prefill) &&
         rows >= GGUF_FRAGMENT_ROWS * prefill.calibration().cores && rows > HYPER_CONNECTION_NORM_STREAM_ROWS;
}

bool HyperConnection::takesCodes(const Linear &prefill, const Projection &down, const Projection &up,
                                 uint32_t rows) noexcept {
  const auto takes = [](const Projection &p) {
    const std::vector<QuantizedSegment> &segments = p.blocks().segments;
    return segments.size() == 1 && segments.front().kernelFormat() == GGUF_FMT_Q80 && !p.lora && !p.planeInputs() &&
           p.destination == FloatOutput::BFloat16;
  };
  return takesCodes(prefill, rows) && takes(down) && takes(up);
}

void HyperConnection::addCodedMix(metal::CommandGraph &graph, const Linear &prefill, const HyperCodedMix &mix,
                                  HyperShape shape, uint32_t rows, const HyperBranches &branches) {
  const uint32_t width = shape.width(), rowTiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS,
                 wholeGroups = prefillWholeGroups(prefill.calibration(), rows, width),
                 groups = gguf_prefill_groups(rows, wholeGroups);
  if (!takesCodes(prefill, mix.down, mix.up, rows) || shape.streamElement != FloatOutput::BFloat16 ||
      mix.down.outputSize != shape.rank || mix.down.inputSize != width || mix.up.outputSize != width ||
      mix.up.inputSize != shape.rank || shape.rank % 32)
    throw std::invalid_argument("invalid coded hyper-connection mix");
  const QuantizedSegment &down = mix.down.blocks().segments.front(), &up = mix.up.blocks().segments.front();
  requireSegmentPlanes(down, "hyper-connection down");
  requireSegmentPlanes(up, "hyper-connection up");
  requireBytes(mix.low, bfloat16Bytes(prefillStorageRows(rows), shape.rank), "hyper-connection low");
  requireBytes(mix.mixed, bfloat16Bytes(rows, shape.hidden), "hyper-connection mix");
  addNorm(graph, mix.streams, mix.norm, mix.inject, mix.codes, mix.weights, shape, rows, branches, {}, 0, true);
  graph.add("gguf_prefill_int8_q80_l", {mix.codes, down.plane0, down.meta, mix.low},
            GgufMatrixParams{{rows, width, shape.rank, 0, down.kernelFormat(), 1}, 2},
            {uint64_t{shape.rank} / 32 * rowTiles, 1, 1}, {shape.streams * 32, 1, 1});
  metal::BufferList bindings{mix.low, up.plane0, up.plane1Slot(), up.meta, mix.mixed, mix.streams, mix.norm.buffer,
                             mix.codes};
  const bool adds = !branches.added.empty() && !branches.stores;
  if (adds) bindings.insert(bindings.end(), {branches.added.front().rows, branches.added.front().weights});
  else bindings.resize(10, mix.norm.buffer);
  graph.add(std::string("gguf_prefill_q80_u_streams") + (adds ? "_branch" : ""), std::move(bindings),
            GgufPrefillMixParams{{rows, shape.rank, width, 0, up.kernelFormat(), 1}, wholeGroups,
                                 prefillWalk(prefill.calibration(), up.formatId, groups)},
            {uint64_t{width} / GGUF_TILE_COLUMNS * groups, 1, 1}, {GGUF_STAGED_THREADS, 1, 1});
}

void HyperConnection::addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                 metal::MetalBuffer weights, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  graph.add(kernelInstance("hyper_connection_combine", shape.streamElement),
            {std::move(streams), std::move(branch), std::move(weights)}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                    metal::MetalBuffer destination, RowRegion to, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!rows || uint64_t{to.column} + shape.hidden > to.stride) throw std::invalid_argument("invalid stream mean");
  requireBytes(streams, streamBytes(shape, rows), "stream mean input");
  requireBytes(destination, (uint64_t{to.row} + rows) * to.stride * sizeof(uint16_t), "stream mean output");
  const HyperStreamMeanParams mean{rows, shape.hidden, shape.streams, to.row, to.stride, to.column};
  graph.add(kernelInstance("hyper_connection_stream_mean", shape.streamElement),
            {std::move(streams), std::move(destination)}, mean, {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  const uint64_t streams = streamBytes(shape, rows), gate = gateBytes(shape, 1);
  requireBytes(entry.streams, streams, "loop entry streams");
  requireBytes(entry.exits, streams, "loop entry exits");
  requireBytes(entry.anchor, streams, "loop entry anchor");
  requireBytes(entry.delta, gateBytes(shape, rows), "loop entry delta");
  if (!entry.exitNorm.float32) throw std::invalid_argument("the loop entry's norm is not F32");
  requireDefaultEpsilon(entry.exitNorm, "loop entry's norm");
  requireBytes(entry.exitNorm.buffer, gate, "loop entry norm");
  requireBytes(entry.stateGate, gate, "loop entry state gate");
  requireBytes(entry.mixGate, gate, "loop entry mix gate");
  graph.add(kernelInstance("loop_adapter_entry_" + std::to_string(shape.hidden), shape.streamElement),
            {entry.streams, entry.exits, entry.anchor, entry.delta, entry.exitNorm.buffer, entry.stateGate,
             entry.mixGate},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                                   metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "loop mixer streams");
  requireBytes(delta, gateBytes(shape, rows), "loop mixer delta");
  requireBytes(kappa, gateBytes(shape, 1), "loop mixer kappa");
  requireBytes(gamma, gateBytes(shape, 1), "loop mixer gamma");
  graph.add(kernelInstance("loop_adapter_mixer_" + std::to_string(shape.hidden), shape.streamElement),
            {std::move(streams), std::move(delta), std::move(kappa), std::move(gamma)}, hyperParams(shape, rows),
            {rows, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
