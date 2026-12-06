#include "ops/Steer.hpp"

#include "metal/abi/Steer.h"
#include "ops/BufferExtent.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kSteerThreads = 256;

} // namespace

void Steer::addProject(metal::CommandGraph &graph, metal::MetalBuffer branch,
                       uint32_t rows, uint32_t hidden,
                       const SteerProjection &projection) {
  if (!hidden)
    throw std::invalid_argument("steer hidden size must be nonzero");
  if (!std::isfinite(projection.globalScale))
    throw std::invalid_argument("steer global scale must be finite");
  if (projection.rank > SPLASH_MAXIMUM_STEER_RANK)
    throw std::invalid_argument("steer rank exceeds maximum supported rank");
  if (!rows || !projection.rank || projection.globalScale == 0.0f)
    return;

  const uint64_t branchBytes = uint64_t{rows} * hidden * 2;
  const uint64_t vectorFloats = uint64_t{projection.vectorOffset} +
                                uint64_t{projection.rank} * hidden;
  const uint64_t scaleFloats = uint64_t{projection.scaleOffset} + projection.rank;
  requireBytes(branch, branchBytes, "steer branch");
  requireBytes(projection.qRows, vectorFloats * sizeof(float), "steer input vectors");
  requireBytes(projection.pRows, vectorFloats * sizeof(float), "steer output vectors");
  requireBytes(projection.scales, scaleFloats * sizeof(float), "steer scales");

  const SteerProjectParams params{rows,
                                  hidden,
                                  projection.rank,
                                  projection.vectorOffset,
                                  projection.scaleOffset,
                                  projection.globalScale,
                                  projection.preserveNorm ? 1u : 0u,
                                  0u};
  graph.add("steer_project",
            {std::move(branch), projection.qRows, projection.pRows, projection.scales},
            params, {rows, 1, 1}, {kSteerThreads, 1, 1});
}

} // namespace splash::ops
