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

void Steer::addCast(metal::CommandGraph &graph, metal::MetalBuffer branch,
                    uint32_t rows, uint32_t hidden, const SteerCast &cast) {
  if (!hidden)
    throw std::invalid_argument("steer hidden size must be nonzero");
  if (!std::isfinite(cast.castScale) || !std::isfinite(cast.tauShift) ||
      !std::isfinite(cast.projectScale))
    throw std::invalid_argument("steer scale and tau_shift must be finite");
  if (cast.castRank > SPLASH_MAXIMUM_STEER_RANK ||
      cast.projectRank > SPLASH_MAXIMUM_STEER_RANK)
    throw std::invalid_argument("steer rank exceeds maximum supported rank");
  const bool applyProj = cast.projectRank > 0 && cast.projectScale != 0.0f;
  const bool applyCast = cast.castScale != 0.0f;
  if (!rows || !cast.castRank || (!applyCast && !applyProj))
    return;

  const uint64_t branchBytes = uint64_t{rows} * hidden * 2;
  const uint64_t castVecFloats = uint64_t{cast.castVecOffset} +
                                 uint64_t{cast.castRank} * hidden;
  const uint64_t castScalarFloats = uint64_t{cast.castScalarOffset} + cast.castRank;
  requireBytes(branch, branchBytes, "steer branch");
  requireBytes(cast.gateRows, castVecFloats * sizeof(float), "steer cast gates");
  requireBytes(cast.addRows, castVecFloats * sizeof(float), "steer cast add vectors");
  requireBytes(cast.taus, castScalarFloats * sizeof(float), "steer cast taus");
  requireBytes(cast.caps, castScalarFloats * sizeof(float), "steer cast caps");
  requireBytes(cast.alphas, castScalarFloats * sizeof(float), "steer cast alphas");

  metal::MetalBuffer qBuf = applyProj ? cast.qRows : cast.gateRows;
  metal::MetalBuffer pBuf = applyProj ? cast.pRows : cast.addRows;
  metal::MetalBuffer sBuf = applyProj ? cast.scales : cast.alphas;
  const uint32_t pRank = applyProj ? cast.projectRank : 0u;
  const uint32_t pVecOff = applyProj ? cast.projectVecOffset : 0u;
  const uint32_t pScaleOff = applyProj ? cast.projectScaleOffset : 0u;
  const float pScale = applyProj ? cast.projectScale : 0.0f;
  if (applyProj) {
    const uint64_t projVecFloats = uint64_t{pVecOff} + uint64_t{pRank} * hidden;
    const uint64_t projScaleFloats = uint64_t{pScaleOff} + pRank;
    requireBytes(qBuf, projVecFloats * sizeof(float), "steer input vectors");
    requireBytes(pBuf, projVecFloats * sizeof(float), "steer output vectors");
    requireBytes(sBuf, projScaleFloats * sizeof(float), "steer scales");
  }

  const SteerCastParams params{rows,
                               hidden,
                               pRank,
                               cast.castRank,
                               pVecOff,
                               pScaleOff,
                               cast.castVecOffset,
                               cast.castScalarOffset,
                               pScale,
                               cast.castScale,
                               cast.tauShift,
                               cast.preserveNorm ? 1u : 0u};
  graph.add("steer_cast",
            {std::move(branch), cast.gateRows, cast.addRows, cast.taus,
             cast.caps, cast.alphas, std::move(qBuf), std::move(pBuf), std::move(sBuf)},
            params, {rows, 1, 1}, {kSteerThreads, 1, 1});
}

} // namespace splash::ops
