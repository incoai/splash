#include "video/image/ImageProfile.hpp"

#include "StderrLine.hpp"

#include <format>
#include <stdexcept>

namespace splash::video::image {

const ImageProfile &selectImageProfile(const DeviceCapabilities &caps) {
  const ImageProfile *chosen = nullptr;
  for (const ImageProfile *p : kImageProfiles)
    if (p->appleGpuFamily <= caps.appleGpuFamily) chosen = p;  // ascending: the highest at or below the device's
  if (!chosen)
    throw std::invalid_argument(std::format("no image profile for Apple GPU family {} (the lowest is {}, family {})",
                                            caps.appleGpuFamily, kImageProfiles[0]->name,
                                            kImageProfiles[0]->appleGpuFamily));
  return *chosen;
}

bool untunedFamily(const DeviceCapabilities &caps) {
  for (const ImageProfile *p : kImageProfiles)
    if (p->appleGpuFamily >= caps.appleGpuFamily) return false;
  return true;
}

device::Profile ditProfile(const ImageProfile &profile, const device::Profile &shared) {
  device::Profile p = shared;
  if (profile.qkvSwizzle) p.qkvSwizzle = *profile.qkvSwizzle;
  return p;
}

void logImageProfile(const ImageProfile &profile, const DeviceCapabilities &caps) {
  if (untunedFamily(caps))
    splash::logLine(std::format("untuned GPU family {}: profile {}", caps.appleGpuFamily, profile.name));
  splash::logLine(std::format("H3 image profile {} device {} family {} cores {}", profile.name, caps.deviceName,
                              caps.appleGpuFamily, caps.gpuCoreCount));
}

} // namespace splash::video::image
