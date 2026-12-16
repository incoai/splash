#pragma once

// The projective steer of a layer's residual rows (kernels/shared/
// steer_project.metal): h <- h - alpha (h . d) d, per row, with d the layer's
// unit-norm direction (model/GlpVector.hpp). fp32 for residual rows, bf16 for
// an attention output writer armed at the hyper-connection fold site, and
// fp32 streams [rows][streams][hidden] for the fold itself: the projection of
// the streams' mean is subtracted from every copy.

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

class Steering final {
public:
  // Projects `rowCount` rows of `hidden` fp32 values off `direction`, `hidden`
  // unit-norm fp32 values, at strength `alpha`.
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer rows, metal::MetalBuffer direction,
                         float alpha, uint32_t rowCount, uint32_t hidden);

  // The same projection over `rowCount` bf16 rows of `hidden` values, for the
  // companion attention output writer at an hc fold site.
  static void addProjectBf16(metal::CommandGraph &graph, metal::MetalBuffer rows, metal::MetalBuffer direction,
                             float alpha, uint32_t rowCount, uint32_t hidden);

  // The hc fold's projection over `rowsCount` rows of `streamsCount` fp32
  // stream copies of `hidden` values ([rows][streams][hidden]): h is the mean
  // over copies, and every copy subtracts alpha * (h . d) d.
  static void addProjectFold(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer direction,
                             float alpha, uint32_t rowsCount, uint32_t streamsCount, uint32_t hidden);
};

} // namespace splash::ops
