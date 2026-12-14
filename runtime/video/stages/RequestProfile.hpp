#pragma once

// The device table's row of a request (video/metal/DeviceProfile.hpp): the stages select it as they run the request.
#include "metal/MetalBackend.hpp"
#include "video/metal/DeviceProfile.hpp"
#include "video/ops/Geometry.hpp"
#include "video/pipeline/VideoBatch.hpp"

namespace splash::video {

[[nodiscard]] inline const device::Profile &requestProfile(metal::MetalBackend &backend, const VideoBatch &batch) {
  const ops::VideoGeometry &g = batch.geometry;
  return device::selectProfile(backend.capabilities(),
                               {ops::canvasTier(g.width, g.height), g.latentFrames, batch.options.dit});
}

} // namespace splash::video
