#pragma once

// The device table's row of a request (video/metal/DeviceProfile.hpp): the stages select it as they run the request.
#include "video/metal/DeviceProfile.hpp"
#include "video/ops/Geometry.hpp"
#include "video/pipeline/VideoBatch.hpp"

namespace splash::video {

[[nodiscard]] inline const device::Profile &requestProfile(const DeviceCapabilities &caps, const VideoBatch &batch) {
  const ops::VideoGeometry &g = batch.geometry;
  return device::selectProfile(caps, {ops::canvasTier(g.width, g.height), g.latentFrames, batch.options.dit});
}

} // namespace splash::video
