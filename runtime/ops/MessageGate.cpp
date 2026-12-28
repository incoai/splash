#include "ops/MessageGate.hpp"

#include "metal/abi/MessageGate.h"
#include "metal/abi/QuantFormat.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

// Why the kernels do not take these weights, or nullptr if they do.
const char *refusal(std::span<const MessageGateWeights> gates, uint32_t hidden) {
  if (gates.empty() || gates.size() > MessageGate::kMaximumGates) return "a call takes 1 to 3 gates";
  const uint32_t format = gates.front().down.formatId;
  if (format != QuantizedSegment::kFloat32 && format != GGUF_FMT_BF16) return "the kernels read F32 or BF16 rows";
  const auto rows = [&](const QuantizedSegment &s) { return s.isFloat() && s.formatId == format; };
  for (const MessageGateWeights &weights : gates) {
    if (!rows(weights.down) || !rows(weights.forget) || !rows(weights.gain))
      return "a call's gates' projections are F32 or BF16 rows all of one format";
    if (weights.down.outputSize != MESSAGE_GATE_RANK || weights.down.inputSize != 2 * uint64_t{hidden} ||
        weights.forget.outputSize != hidden || weights.forget.inputSize != MESSAGE_GATE_RANK ||
        weights.gain.outputSize != hidden || weights.gain.inputSize != MESSAGE_GATE_RANK)
      return "a gate's projections are [64][2 hidden], [hidden][64] and [hidden][64]";
  }
  static_assert(MESSAGE_GATE_MAXIMUM_WORKERS * MESSAGE_GATE_WORKER_COLUMNS ==
                MESSAGE_GATE_MAXIMUM_PIECES * MESSAGE_GATE_PIECE_COLUMNS);
  static_assert(2 * MESSAGE_GATE_MAXIMUM_WORKERS * MESSAGE_GATE_WORKER_COLUMNS ==
                MESSAGE_GATE_MAXIMUM_PARTS * MESSAGE_GATE_PART_INPUTS);
  static_assert(MESSAGE_GATE_ROW_COLUMNS % MESSAGE_GATE_WORKER_COLUMNS == 0 &&
                MESSAGE_GATE_ROW_COLUMNS % MESSAGE_GATE_PART_INPUTS == 0);
  if (!hidden || hidden % MESSAGE_GATE_ROW_COLUMNS ||
      hidden > MESSAGE_GATE_MAXIMUM_WORKERS * MESSAGE_GATE_WORKER_COLUMNS)
    return "the kernels take rows of whole runs of 384 values, at most 2304";
  return nullptr;
}

constexpr uint32_t tiles(uint32_t rows, uint32_t tileRows) noexcept { return (rows + tileRows - 1) / tileRows; }

// Threadgroups that share a sliced tile's columns; the fewer where that gives each a core of its own.
constexpr uint32_t kSlices = 6, kFewerSlices = 4;

// From this many workers of the matrix down projection a threadgroup takes two, or four: many launch faster in groups.
// They never synchronise.
constexpr uint32_t kPairedWorkers = 64, kQuadWorkers = 256;
constexpr uint32_t matrixGroupWorkers(uint32_t workers) noexcept {
  return workers < kPairedWorkers ? 1 : workers < kQuadWorkers ? 2 : 4;
}

} // namespace

void MessageGate::requireWeights(std::span<const MessageGateWeights> gates, uint32_t hidden) {
  if (const char *reason = refusal(gates, hidden))
    throw std::invalid_argument(std::string("message gates the kernels do not take: ") + reason);
}

MessageGatePlan MessageGate::plan(const KernelCalibration &calibration, uint32_t formatId, uint32_t gates,
                                  uint32_t rows) noexcept {
  const MessageGateCalibration &law = calibration.messageGate;
  const uint64_t cores = std::max(calibration.cores, 1u), gated = uint64_t{gates} * rows;
  MessageGatePlan plan{.matrix = formatId == GGUF_FMT_BF16 && calibration.matmulLanes == MatmulLanes::Quads &&
                                 gated >= law.matrixFromRows * cores};
  const uint64_t workers = law.workersPerCore * cores, downTiles = uint64_t{gates} * tiles(rows, kTileRows);
  plan.splits = static_cast<uint32_t>(std::clamp<uint64_t>((workers + downTiles - 1) / downTiles, 1,
                                                           rows > kSlicedRows ? kWideSplits : law.mostSplits));
  const bool forceSliced = law.wholeFromRows == kNever;
  if (plan.matrix || (!forceSliced && (rows > kSlicedRows || gated >= law.wholeFromRows * cores))) return plan;
  const uint64_t slicedTiles = uint64_t{gates} * tiles(rows, kSlicedTileRows);
  plan.slices = kFewerSlices * slicedTiles <= cores && kSlices * slicedTiles > cores ? kFewerSlices : kSlices;
  return plan;
}

MessageGateScratchBytes MessageGate::scratchBytes(uint32_t gates, uint32_t hidden, uint32_t rows) noexcept {
  // Whole tiles of either height.
  const uint64_t sliced = uint64_t{tiles(std::min(rows, kSlicedRows), kTileRows)} * kTileRows;
  const uint64_t splits =
      std::max(uint64_t{MESSAGE_GATE_MAXIMUM_PARTS} * std::min(rows, kSlicedRows), uint64_t{kWideSplits} * rows);
  return {.sums = splits * gates * MESSAGE_GATE_RANK * sizeof(float),
          .gated = gates * sliced * hidden * sizeof(float),
          .squares = gates * sliced * MESSAGE_GATE_MAXIMUM_PIECES * sizeof(float),
          .counters = gates * sliced / kSlicedTileRows * sizeof(uint32_t)};
}

void MessageGate::add(metal::CommandGraph &graph, const MessageGateBuffers &buffers,
                      std::span<const MessageGateInput> gates, uint32_t hidden, uint32_t rows,
                      const MessageGatePlan &plan) {
  if (gates.empty() || gates.size() > kMaximumGates || !rows || buffers.planeRows < rows || !buffers.inputs)
    throw std::invalid_argument("invalid message gates");
  const auto count = static_cast<uint32_t>(gates.size());
  std::array<MessageGateWeights, kMaximumGates> weights;
  for (uint32_t index = 0; index < count; ++index) weights[index] = gates[index].weights;
  requireWeights(std::span(weights).first(count), hidden);
  const uint32_t format = weights[0].down.formatId;
  const bool sliced = plan.slices > 1;
  if ((plan.matrix && (sliced || format != GGUF_FMT_BF16)) || !plan.splits || !plan.slices)
    throw std::invalid_argument("invalid message gate plan");
  // Each slice must take the same number of a row's simdgroups.
  const uint32_t simdgroups = hidden / (sliced ? MESSAGE_GATE_PIECE_COLUMNS : MESSAGE_GATE_WORKER_COLUMNS);
  uint32_t slices = std::min(plan.slices, simdgroups);
  while (simdgroups % slices) --slices;
  const uint32_t splits = std::min(plan.splits, 2 * hidden / MESSAGE_GATE_PART_INPUTS);
  static_assert(MessageGate::kSlicedRows == MESSAGE_GATE_SLICED_ROWS);
  MessageGateParams p{.rows = rows,
                      .hidden = hidden,
                      .gates = count,
                      .x_stride = buffers.inputs * hidden,
                      .state_plane = buffers.planeRows * hidden,
                      .splits = splits,
                      .slices = slices,
                      .row_offset = 0,
                      .inputs = {},
                      .messages = {}};
  const uint64_t weightBytes = format == GGUF_FMT_BF16 ? sizeof(uint16_t) : sizeof(float);
  for (uint32_t index = 0; index < count; ++index) {
    const MessageGateInput &gate = gates[index];
    // The input selects one of x's mixed inputs, and a slot of input_inverse.
    if (gate.input >= buffers.inputs || gate.input >= std::size(MessageGateRow{}.input_inverse) ||
        gate.message >= MESSAGE_GATE_MESSAGES)
      throw std::invalid_argument("invalid message gate");
    if (!gate.norm.float32) throw std::invalid_argument("a message gate norm is not F32");
    requireDefaultEpsilon(gate.norm, "message gate norm");
    for (const QuantizedSegment &weight : {gate.weights.down, gate.weights.forget, gate.weights.gain})
      requireBytes(weight.plane0, uint64_t{weight.outputSize} * weight.inputSize * weightBytes, "message gate weights");
    requireBytes(gate.norm.buffer, gate.norm.bytes(hidden), "message gate norm");
    requireBytes(gate.output, uint64_t{rows} * hidden * sizeof(uint16_t), "message gate output");
    p.inputs[index] = gate.input;
    p.messages[index] = gate.message;
  }
  requireBytes(buffers.x, uint64_t{rows} * p.x_stride * sizeof(float), "message gate rows");
  requireBytes(buffers.states, (uint64_t{MESSAGE_GATE_MESSAGE_STATES - 1} * buffers.planeRows + rows) * hidden * 2,
               "message gate states");
  requireBytes(buffers.rows, uint64_t{rows} * sizeof(MessageGateRow), "message gate row scalars");
  requireBytes(buffers.sums, uint64_t{splits} * count * rows * MESSAGE_GATE_RANK * sizeof(float),
               "message gate rank sums");
  const uint32_t applyRows = sliced ? kSlicedTileRows : kTileRows, applyTiles = tiles(rows, applyRows);
  if (sliced) {
    const uint32_t batchTiles = tiles(std::min(rows, kSlicedRows), kSlicedTileRows);
    const uint64_t tiled = uint64_t{count} * batchTiles * kSlicedTileRows;
    requireBytes(buffers.gated, tiled * hidden * sizeof(float), "message gate gated rows");
    requireBytes(buffers.squares, tiled * MESSAGE_GATE_MAXIMUM_PIECES * sizeof(float), "message gate squares");
    requireBytes(buffers.counters, uint64_t{count} * batchTiles * sizeof(uint32_t), "message gate counters");
  }
  // Unused slots must still be bound; the kernels never read them.
  const auto slot = [&](uint32_t index) -> const MessageGateInput & { return gates[index < count ? index : 0]; };
  const auto form = [&](uint32_t tileRows) {
    return (plan.matrix ? "_matrix" : format == GGUF_FMT_BF16 ? "_bf16" : "_f32") + std::string("_m") + std::to_string(tileRows);
  };
  const metal::BufferList downs{buffers.x,
                                buffers.states,
                                buffers.rows,
                                slot(0).weights.down.plane0,
                                slot(1).weights.down.plane0,
                                slot(2).weights.down.plane0,
                                buffers.sums};
  const uint32_t downTiles = tiles(rows, kTileRows);
  if (plan.matrix) {
    const uint32_t workers = count * downTiles * splits, each = matrixGroupWorkers(workers);
    graph.add("message_gate_down" + form(kTileRows), downs, p, {(workers + each - 1) / each, 1, 1},
              {32 * each, 1, 1});
  } else {
    graph.add("message_gate_down" + form(kTileRows), downs, p, {count, downTiles, splits},
              {32 * (MESSAGE_GATE_RANK / 8), 1, 1});
  }
  metal::BufferList rest{buffers.x, buffers.states, buffers.rows, buffers.sums};
  for (uint32_t index = 0; index < kMaximumGates; ++index) rest.push_back(slot(index).weights.forget.plane0);
  for (uint32_t index = 0; index < kMaximumGates; ++index) rest.push_back(slot(index).weights.gain.plane0);
  for (uint32_t index = 0; index < kMaximumGates; ++index) rest.push_back(slot(index).norm.buffer);
  for (uint32_t index = 0; index < kMaximumGates; ++index) rest.push_back(slot(index).output);
  if (sliced) {
    for (const metal::MetalBuffer &scratch : {buffers.gated, buffers.squares, buffers.counters}) rest.push_back(scratch);
    for (uint32_t first = 0; first < rows; first += kSlicedRows) {
      p.row_offset = first;
      const uint32_t batch = std::min(rows - first, kSlicedRows);
      graph.add("message_gate_apply" + form(applyRows) + "_split", rest, p,
                {count, tiles(batch, applyRows), slices}, {32 * (simdgroups / slices), 1, 1});
    }
  } else {
    graph.add("message_gate_apply" + form(applyRows), std::move(rest), p,
              {count, applyTiles, slices}, {32 * (simdgroups / slices), 1, 1});
  }
}

} // namespace splash::ops
