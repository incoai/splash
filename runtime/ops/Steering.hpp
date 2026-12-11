#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

// Applies runtime activation steering (additive and/or orthogonal projection)
// in place on `rows` bf16 rows of `hidden` values (kernels/shared/steering.metal).
class Steering final {
public:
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
