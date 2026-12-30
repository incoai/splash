// Modified for activation steering. See NOTICE.
#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/LaneRows.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace splash::ops {

// Applies runtime activation steering (additive and/or orthogonal projection)
// in place on bf16 or fp32 rows, with bf16 directions (kernels/shared/steering.metal).
class Steering final {
public:
  struct Direction {
    metal::MetalBuffer buffer;
    float proj, add;
  };
  struct Lane {
    metal::MetalBuffer layout;
    uint32_t index, streams;
  };
  // Fused mixer projections add the skip connection in their epilogue.
  // Supply zero there for selected lanes and put the skip back after steering.
  enum class Residual { Stage, Join, JoinLast };
  static void addMixerResidual(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                               metal::MetalBuffer layout, LayoutRows rows, uint32_t hidden, uint64_t active,
                               Residual action);

  // rows is the token cap when lane is present, otherwise the physical row count.
  static void addSequence(metal::CommandGraph &graph, metal::MetalBuffer activations,
                          std::span<const Direction> directions, uint32_t rows, uint32_t hidden,
                          bool fp32, std::optional<Lane> lane = std::nullopt);

  static void add(metal::CommandGraph &graph, metal::MetalBuffer activations,
                  metal::MetalBuffer direction, uint32_t rows, uint32_t hidden,
                  float projScale, float addScale, bool fp32 = false);

  static void addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                      metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                      uint32_t lane, uint32_t laneCap, uint32_t hidden,
                      float projScale, float addScale, uint32_t streams = 1,
                      bool fp32 = false);
};

} // namespace splash::ops
