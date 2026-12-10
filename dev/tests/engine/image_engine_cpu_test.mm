// The image engine's per-family profiles on the CPU (video/image/ImageProfile): M5's the shared row's values, M6's
// with QKV swizzle 4 over the shared row's; selection by family.
#include "TestChecks.hpp"
#include "video/image/ImageProfile.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using splash::test::require;
using namespace splash::video;
using namespace splash::video::image;

splash::DeviceCapabilities deviceOf(uint32_t family) {
  splash::DeviceCapabilities caps;
  caps.appleGpuFamily = family;
  return caps;
}

void checkProfiles() {
  const device::Profile &shared = device::kM5;
  require(kM5.appleGpuFamily == 10 && !kM5.qkvSwizzle && kM6.appleGpuFamily == 11 && kM6.qkvSwizzle == 4,
          "the M5 row is not the shared row's values, or the M6 row not QKV swizzle 4, on their families");
  // the DiT's operators read the shared row, with the image's QKV swizzle over it
  const device::Profile m5 = ditProfile(kM5, shared), m6 = ditProfile(kM6, shared);
  require(m5.qkvSwizzle == shared.qkvSwizzle && m6.qkvSwizzle == 4 && m6.residualSwizzle == shared.residualSwizzle &&
              m6.maxRowsPerDispatch == shared.maxRowsPerDispatch && std::string_view(m6.qkv) == shared.qkv,
          "the DiT's profile is not the shared row with the image's QKV swizzle");
  // selection: the family's own, the highest at or below, the highest above every row
  require(&selectImageProfile(deviceOf(9)) == &kM4 && &selectImageProfile(deviceOf(10)) == &kM5 &&
              &selectImageProfile(deviceOf(11)) == &kM6 && &selectImageProfile(deviceOf(12)) == &kM6,
          "a family does not select its profile");
  bool below = false;
  try {
    (void)selectImageProfile(deviceOf(8));
  } catch (const std::invalid_argument &) {
    below = true;
  }
  require(below, "a family below every profile selects one");
  require(untunedFamily(deviceOf(12)) && !untunedFamily(deviceOf(11)) && !untunedFamily(deviceOf(10)) &&
              !untunedFamily(deviceOf(9)),
          "untuned families differ");
}

} // namespace

int main() {
  @autoreleasepool {
    try {
      checkProfiles();
      std::cout << "image_engine_cpu_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "image_engine_cpu_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
