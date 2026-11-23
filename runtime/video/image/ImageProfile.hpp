#pragma once

// The image path's own values per GPU family. Every value the image path shares with the video path (the DiT's GEMM
// and attention constants and kernels, the VAE's tiles, swizzle, producer groups, tiles per command and the kernels
// it shares with the video decoder) is read from the video row the device selects (device::selectProfile,
// video/metal/DeviceProfile.hpp). A row here holds what is the image's alone: the QKV swizzle the image measured on a
// family where it differs from the shared row's. The VAE's QKV GEMM, the image copy of the video template (2D, 1024
// wide), is the same on every family (ImageVaeDecoder).
// Not here: the stream slots and the key-mean chunks, which the reused weight stream and activation plan compile in
// (video/model/WeightStream.hpp, video/model/MemoryPlan.hpp).
//
// Selection at start: the row of the device's Apple GPU family, or the highest one at or below it. A family above
// every row takes the highest and is logged untuned.
#include "metal/DeviceCapabilities.hpp"
#include "video/metal/DeviceProfile.hpp"

#include <cstdint>
#include <optional>

namespace splash::video::image {

struct ImageProfile {
  const char *name;                   // "m5", "m6"
  uint32_t appleGpuFamily;            // MTLGPUFamilyAppleN it was measured on
  std::optional<int32_t> qkvSwizzle;  // over the shared row's qkvSwizzle (the DiT's QKV and QKFIX GEMMs)
};

// M5 (Apple10): the shared row's values.
inline constexpr ImageProfile kM5{"m5", 10, std::nullopt};
// M6 (Apple11): M5's, but the QKV GEMMs' tile swizzle 4 (QKV and QKFIX), which runs them faster on an M6 with equal
// outputs.
inline constexpr ImageProfile kM6{"m6", 11, 4};

// Every row, by family ascending.
inline constexpr const ImageProfile *kImageProfiles[] = {&kM5, &kM6};

// The row of a device. Throws std::invalid_argument for a family below every row's.
[[nodiscard]] const ImageProfile &selectImageProfile(const DeviceCapabilities &caps);
// Whether a device's family is above every row's (it runs the highest one untuned).
[[nodiscard]] bool untunedFamily(const DeviceCapabilities &caps);
// The shared row with the image's values over it: what the image DiT's operators read.
[[nodiscard]] device::Profile ditProfile(const ImageProfile &profile, const device::Profile &shared);

// Logs "H3 image profile <name> device <name> family <N> cores <C>", as the video engine logs its row
// (device::profileLine), and "untuned GPU family N: profile <name>" first for a family above every row.
void logImageProfile(const ImageProfile &profile, const DeviceCapabilities &caps);

} // namespace splash::video::image
