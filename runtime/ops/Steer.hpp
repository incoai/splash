#pragma once

// In-place directional subspace steering (kernels/shared/steer_project.metal):
// projects each bf16 activation row onto rank-K input directions q_rows and
// subtracts scaled output directions p_rows in fp32, with optional L2 norm
// preservation.

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

struct SteerProjection final {
  metal::MetalBuffer qRows;
  metal::MetalBuffer pRows;
  metal::MetalBuffer scales;
  uint32_t rank = 0;
  uint32_t vectorOffset = 0;
  uint32_t scaleOffset = 0;
  float globalScale = 0.0f;
  bool preserveNorm = false;
};

class Steer final {
public:
  // Steers `rows` rows of `hidden` bf16 values in `branch` in place.
  // Dispatches nothing when `rows == 0`, `rank == 0`, or `globalScale == 0`.
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer branch,
                         uint32_t rows, uint32_t hidden,
                         const SteerProjection &projection);
};

} // namespace splash::ops
