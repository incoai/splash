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
                   float projScale, float addScale) {
  if (!rows || !hidden)
    throw std::invalid_argument("invalid steering dimensions");
  if (projScale == 0.0f && addScale == 0.0f)
    return;
  requireBytes(activations, rowBytes(rows, hidden, hidden, 2),
               "steering activations");
  requireBytes(direction, uint64_t{hidden} * 2, "steering direction");
  const SteeringParams params{rows, hidden, projScale, addScale};
  graph.add("steer_bf16_rows", {std::move(activations), std::move(direction)},
            params, {rows, 1, 1}, {kSteeringThreads, 1, 1});
}

void Steering::addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                       metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                       uint32_t lane, uint32_t laneCap, uint32_t hidden,
                       float projScale, float addScale) {
  if (!laneCap || !hidden)
    throw std::invalid_argument("invalid steering lane dimensions");
  if (projScale == 0.0f && addScale == 0.0f)
    return;
  requireBytes(direction, uint64_t{hidden} * 2, "steering direction");
  requireBytes(laneRows, uint64_t{lane + 1} * 8, "steering lane rows");
  const SteeringLaneParams params{lane, laneCap, hidden, projScale, addScale, 0u};
  graph.add("steer_bf16_lane_rows",
            {std::move(activations), std::move(direction), std::move(laneRows)},
            params, {laneCap, 1, 1}, {kSteeringThreads, 1, 1});
}

} // namespace splash::ops
