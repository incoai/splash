// Modified for activation steering. See NOTICE.
#include "ops/Steering.hpp"

#include "metal/abi/Steering.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

// The scalar Metal loop increments its last column in uint, even on exit.
constexpr bool validWidth(uint32_t hidden) {
  return hidden && hidden <= UINT32_MAX - (kSteeringWide - 1);
}

bool active(const Steering::Direction &op) { return op.proj != 0 || op.add != 0; }

} // namespace

void Steering::addMixerResidual(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                                metal::MetalBuffer layout, LayoutRows rows, uint32_t hidden, uint64_t active,
                                Residual action) {
  static_assert(SPLASH_MAXIMUM_BATCH_WIDTH <= 64);
  requireLayoutRows(rows);
  const uint64_t stride = uint64_t{hidden} * sizeof(uint16_t);
  if (!validWidth(hidden) || rows.rows > UINT64_MAX / stride ||
      (rows.sequences < 64 && (active >> rows.sequences)))
    throw std::invalid_argument("invalid steering residual dimensions or lanes");
  const bool last = action == Residual::JoinLast;
  const uint64_t read = rows.rows * stride, written = (last ? rows.sequences : rows.rows) * stride;
  const uint64_t table = rows.sequences * sizeof(SplashLaneRows);
  requireBytes(input, read, "steering residual");
  requireBytes(output, written, "steering mixer");
  requireBytes(layout, table, "steering lane rows");
  if (output.overlaps(input, written, read) || output.overlaps(layout, written, table))
    throw std::invalid_argument("steering mixer overlaps a read-only input");
  // Distribute the average number of rows per lane, not the longest prompt times the batch width.
  const uint32_t groups = last ? 1 : 1 + (rows.rows - 1) / rows.sequences;
  const SteeringResidualParams p{active, rows.rows, hidden, action != Residual::Stage, last};
  graph.add("steer_mixer_residual", {input, output, layout}, p, {groups, rows.sequences, 1}, {kSteeringNarrow, 1, 1});
}

void Steering::add(metal::CommandGraph &graph, metal::MetalBuffer activations,
                   metal::MetalBuffer direction, uint32_t rows, uint32_t hidden,
                   float projScale, float addScale, bool fp32) {
  const Direction op{std::move(direction), projScale, addScale};
  addSequence(graph, std::move(activations), {&op, 1}, rows, hidden, fp32);
}

void Steering::addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                       metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                       uint32_t lane, uint32_t laneCap, uint32_t hidden,
                       float projScale, float addScale, uint32_t streams,
                       bool fp32) {
  const Direction op{std::move(direction), projScale, addScale};
  addSequence(graph, std::move(activations), {&op, 1}, laneCap, hidden, fp32,
              Lane{std::move(laneRows), lane, streams});
}

void Steering::addSequence(metal::CommandGraph &graph, metal::MetalBuffer activations,
                           std::span<const Direction> directions, uint32_t rows, uint32_t hidden,
                           bool fp32, std::optional<Lane> lane) {
  if (directions.empty()) return;
  const uint32_t streams = lane ? lane->streams : 1;
  const uint64_t stride = uint64_t{hidden} * (fp32 ? 4u : 2u);
  if (!rows || !validWidth(hidden) || (!lane && rows > UINT64_MAX / stride))
    throw std::invalid_argument("invalid steering dimensions");
  if (!streams || rows > UINT32_MAX / streams)
    throw std::invalid_argument("invalid steering lane dimensions");
  if (std::ranges::none_of(directions, active)) return;

  // A lane's first token is known only on the GPU. Protect every complete
  // token it can reach, and validate the entire stack before recording step 1.
  const uint64_t capacity = lane ? activations.sizeBytes() / stride / streams : rows;
  if (!capacity || capacity > UINT32_MAX) throw std::invalid_argument("invalid steering lane extent");
  const uint64_t written = capacity * streams * stride;
  requireBytes(activations, written, "steering activations");
  const auto requireInput = [&](const metal::MetalBuffer &input, uint64_t bytes, std::string_view what) {
    requireBytes(input, bytes, what);
    if (activations.overlaps(input, written, bytes))
      throw std::invalid_argument("steering activations overlap a read-only input");
  };
  if (lane) requireInput(lane->layout, (uint64_t{lane->index} + 1) * sizeof(SplashLaneRows), "steering lane rows");
  for (const auto &op : directions)
    if (active(op)) requireInput(op.buffer, uint64_t{hidden} * 2, "steering direction");

  constexpr metal::RowWidths widths{kSteeringSimd, kSteeringNarrow, kSteeringWide};
  const uint32_t groups = rows * streams;
  const metal::DispatchSize grid{groups, 1, 1}, block{steering_threads(groups), 1, 1};
  if (directions.size() == 1 || directions.size() > kSteeringDirections || hidden > kSteeringColumns) {
    for (const auto &op : directions) {
      if (!active(op)) continue;
      if (lane) {
        const SteeringLaneParams p{lane->index, rows, hidden, op.proj, op.add, streams, static_cast<uint32_t>(capacity)};
        graph.add(fp32 ? "steer_f32_lane_rows" : "steer_bf16_lane_rows",
                  {activations, op.buffer, lane->layout}, p, grid, block);
      } else {
        graph.add(fp32 ? "steer_f32_rows" : "steer_bf16_rows", {activations, op.buffer},
                  SteeringParams{rows, hidden, op.proj, op.add}, grid, block);
      }
      graph.rowWidths(widths);
    }
    return;
  }
  SteeringSequenceParams p{};
  p.hidden = hidden;
  p.rows = groups;
  if (lane) {
    p.lane = lane->index;
    p.capacity = static_cast<uint32_t>(capacity);
    p.streams = streams;
  }
  metal::BufferList buffers{std::move(activations)};
  for (const auto &op : directions) {
    if (!active(op)) continue;
    p.proj[p.count] = op.proj;
    p.add[p.count++] = op.add;
    buffers.push_back(op.buffer);
  }
  // Fixed Metal slots: unused read-only bindings alias the first direction.
  while (buffers.size() <= kSteeringDirections) buffers.push_back(buffers[1]);
  buffers.push_back(lane ? lane->layout : buffers[1]);
  graph.add(fp32 ? "steer_f32_sequence" : "steer_bf16_sequence", std::move(buffers), p, grid, block);
  graph.rowWidths(widths);
  graph.specialize({{STEERING_CONSTANT_WIDTH, hidden}});
}

} // namespace splash::ops
