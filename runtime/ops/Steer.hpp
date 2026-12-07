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

struct SteerCast final {
  metal::MetalBuffer gateRows;
  metal::MetalBuffer addRows;
  metal::MetalBuffer taus;
  metal::MetalBuffer caps;
  metal::MetalBuffer alphas;
  uint32_t castRank = 0;
  uint32_t castVecOffset = 0;
  uint32_t castScalarOffset = 0;
  float castScale = 0.0f;
  float tauShift = 0.0f;
  metal::MetalBuffer qRows;
  metal::MetalBuffer pRows;
  metal::MetalBuffer scales;
  uint32_t projectRank = 0;
  uint32_t projectVecOffset = 0;
  uint32_t projectScaleOffset = 0;
  float projectScale = 0.0f;
  bool preserveNorm = false;
};

class Steer final {
public:
  // Steers `rows` rows of `hidden` bf16 values in `branch` in place.
  // Dispatches nothing when `rows == 0`, `rank == 0`, or `globalScale == 0`.
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer branch,
                         uint32_t rows, uint32_t hidden,
                         const SteerProjection &projection);

  // Conditionally steers `rows` rows of `hidden` bf16 values using steer_v2 CAST
  // (with optional steer_v1 projection when `projectRank > 0`).
  static void addCast(metal::CommandGraph &graph, metal::MetalBuffer branch,
                      uint32_t rows, uint32_t hidden, const SteerCast &cast);
};

} // namespace splash::ops
