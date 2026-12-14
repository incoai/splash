#include "video/metal/DeviceProfile.hpp"

#include <format>
#include <stdexcept>

namespace splash::video::device {

const Profile &selectProfile(const DeviceCapabilities &caps, const RequestShape &shape) {
  uint32_t family = 0;
  for (const Profile *p : kProfiles)
    if (p->appleGpuFamily <= caps.appleGpuFamily) family = p->appleGpuFamily;  // ascending: the highest at or below
  if (!family)
    throw std::invalid_argument(std::format("no video profile for Apple GPU family {} (the lowest is {}, family {})",
                                            caps.appleGpuFamily, kProfiles[0]->name, kProfiles[0]->appleGpuFamily));
  const auto cell = [&](int32_t canvas, int32_t length, std::string_view dit) -> const Profile * {
    for (const Profile *p : kProfiles)
      if (p->appleGpuFamily == family && p->canvas == canvas && p->lengthTier == length &&
          std::string_view(p->dit ? p->dit : "") == dit)
        return p;
    return nullptr;
  };
  if (shape.canvas) {
    const int32_t length = lengthTier(shape.latentFrames);
    if (const Profile *p = shape.dit.empty() ? nullptr : cell(shape.canvas, length, shape.dit)) return *p;
    if (const Profile *p = cell(shape.canvas, length, {})) return *p;
    if (const Profile *p = cell(shape.canvas, kAnyLength, {})) return *p;
  }
  return *cell(0, kAnyLength, {});  // every family has its own row (the table's static_assert)
}

bool untunedFamily(const DeviceCapabilities &caps) {
  for (const Profile *p : kProfiles)
    if (p->appleGpuFamily >= caps.appleGpuFamily) return false;
  return true;
}

std::string profileLine(const Profile &profile, const DeviceCapabilities &caps) {
  return std::format("H3 video profile {} device {} family {} cores {}", profile.name, caps.deviceName,
                     caps.appleGpuFamily, caps.gpuCoreCount);
}

std::string untunedFamilyLine(const Profile &profile, const DeviceCapabilities &caps) {
  return std::format("untuned GPU family {}: video profile {}", caps.appleGpuFamily, profile.name);
}

std::string cellLine(const Profile &profile) { return std::format("H3 video cell {}", profile.name); }

} // namespace splash::video::device
