#include "ops/Steering.hpp"

#include "metal/abi/Steering.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kSteeringThreads = 256u;

} // namespace

void Steering::add(metal::CommandGraph &graph, metal::MetalBuffer activations,
                   metal::MetalBuffer direction, uint32_t rows, uint32_t hidden,
                   float projScale, float addScale, bool fp32) {
  if (!rows || !hidden)
    throw std::invalid_argument("invalid steering dimensions");
  if (projScale == 0.0f && addScale == 0.0f)
    return;
  const uint32_t elemBytes = fp32 ? 4u : 2u;
  requireBytes(activations, rowBytes(rows, hidden, hidden, elemBytes),
               "steering activations");
  requireBytes(direction, uint64_t{hidden} * 2, "steering direction");
  const SteeringParams params{rows, hidden, projScale, addScale};
  graph.add(fp32 ? "steer_f32_rows" : "steer_bf16_rows",
            {std::move(activations), std::move(direction)},
            params, {rows, 1, 1}, {kSteeringThreads, 1, 1});
}

void Steering::addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                       metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                       uint32_t lane, uint32_t laneCap, uint32_t hidden,
                       float projScale, float addScale, uint32_t streams,
                       bool fp32) {
  if (!laneCap || !hidden || !streams)
    throw std::invalid_argument("invalid steering lane dimensions");
  if (projScale == 0.0f && addScale == 0.0f)
    return;
  requireBytes(direction, uint64_t{hidden} * 2, "steering direction");
  requireBytes(laneRows, uint64_t{lane + 1} * 8, "steering lane rows");
  const SteeringLaneParams params{lane, laneCap, hidden, projScale, addScale, streams};
  const uint32_t groups = fp32 ? laneCap * streams : laneCap;
  graph.add(fp32 ? "steer_f32_lane_rows" : "steer_bf16_lane_rows",
            {std::move(activations), std::move(direction), std::move(laneRows)},
            params, {groups, 1, 1}, {kSteeringThreads, 1, 1});
}

} // namespace splash::ops
