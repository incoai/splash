#pragma once

// The image path's own values per GPU family. Every value the image path shares with the video path (the DiT's GEMM
// and attention constants and kernels, the VAE's tiles, swizzle, producer groups, tiles per command and the kernels
// it shares with the video decoder) is read from the video row the device selects (device::selectProfile,
// video/metal/DeviceProfile.hpp). A row here holds what is the image's alone: the QKV swizzle the image measured on a
// family where it differs from the shared row's, and the image DiT's own GEMM instances (metal/abi/video/ImageDitABI.h)
// on a family where they run faster with equal outputs. The DiT passes the operators a copy of the shared row with
// those fields changed (ditProfile, fc2Profile, fc1Profile). The VAE's QKV GEMM, the image copy of the video template
// (2D, 1024 wide), is the same on every family (ImageVaeDecoder).
// Not here: the stream slots and the key-mean chunks, which the reused weight stream and activation plan compile in
// (video/model/WeightStream.hpp, video/model/MemoryPlan.hpp).
//
// Selection at start: the row of the device's Apple GPU family, or the highest one at or below it. A family above
// every row takes the highest and is logged untuned.
#include "metal/DeviceCapabilities.hpp"
#include "metal/abi/video/ImageDitABI.h"
#include "video/metal/DeviceProfile.hpp"

#include <cstdint>
#include <optional>

namespace splash::video::image {

struct ImageProfile {
  const char *name;                   // "m5", "m6"
  uint32_t appleGpuFamily;            // MTLGPUFamilyAppleN it was measured on
  std::optional<int32_t> qkvSwizzle;  // over the shared row's qkvSwizzle (the DiT's QKV and QKFIX GEMMs)
  // The DiT GEMMs that run an instance of the image's own, each with the tile compiled into it; null: the shared
  // row's kernel and tile.
  const char *qkfixQkv = nullptr;     // the QKFIX blocks' fp16 QKV GEMM, with qkfixTileRows (x 128, 4 simdgroups)
  int32_t qkfixTileRows = 0;
  const char *fc2 = nullptr;          // fc2's gated residual (the shared row's `residual` serves out and fc2), fc2Tile
  device::Tile fc2Tile{};
  const char *fc1Loop = nullptr;      // fc1 + SwiGLU of a forward of at most fc1LoopMaxRows rows, with fc1LoopTile
  device::Tile fc1LoopTile{};
  int32_t fc1LoopMaxRows = 0;
};

// M4 (Apple9) and M5 (Apple10): the shared row's values.
inline constexpr ImageProfile kM4{"m4", 9, std::nullopt};
inline constexpr ImageProfile kM5{"m5", 10, std::nullopt};
// M6 (Apple11): M5's, but each of these runs faster on an M6 with equal outputs: the QKV GEMMs' tile swizzle 4 (QKV
// and QKFIX); the QKFIX blocks' fp16 QKV GEMM at 64 tile rows (image_dit_qkfix_qkv_tm64); fc2 in K blocks of 1792
// with a barrier per block (image_dit_fc2_kloop); fc1 + SwiGLU the same way (image_dit_fc1_swiglu_kloop) for a
// forward of at most 2,560 rows, between the last row count measured a gain (2,311) and the first measured none
// (3,143).
inline constexpr ImageProfile kM6{.name = "m6",
                                  .appleGpuFamily = 11,
                                  .qkvSwizzle = 4,
                                  .qkfixQkv = "image_dit_qkfix_qkv_tm64",
                                  .qkfixTileRows = H3_IMAGE_QKFIX_TM,
                                  .fc2 = "image_dit_fc2_kloop",
                                  .fc2Tile = {H3_IMAGE_FC2_TM, H3_IMAGE_FC2_TN, H3_IMAGE_FC2_NSG},
                                  .fc1Loop = "image_dit_fc1_swiglu_kloop",
                                  .fc1LoopTile = {H3_IMAGE_FC1_TM, H3_IMAGE_FC1_TN, H3_IMAGE_FC1_NSG},
                                  .fc1LoopMaxRows = 2560};

// Every row, by family ascending.
inline constexpr const ImageProfile *kImageProfiles[] = {&kM4, &kM5, &kM6};

// The row of a device. Throws std::invalid_argument for a family below every row's.
[[nodiscard]] const ImageProfile &selectImageProfile(const DeviceCapabilities &caps);
// Whether a device's family is above every row's (it runs the highest one untuned).
[[nodiscard]] bool untunedFamily(const DeviceCapabilities &caps);
// The shared row with the image's values over it: what the image DiT's operators read (its QKV swizzle and QKFIX
// GEMM; with a null qkfixQkv the shared row's).
[[nodiscard]] device::Profile ditProfile(const ImageProfile &profile, const device::Profile &shared);
// ditProfile with fc2's kernel and tile as the residual (the gated residual call of fc2; out keeps ditProfile's).
[[nodiscard]] device::Profile fc2Profile(const ImageProfile &profile, const device::Profile &shared);
// ditProfile with fc1Loop and its tile as fc1 for a forward of at most fc1LoopMaxRows rows; else ditProfile.
[[nodiscard]] device::Profile fc1Profile(const ImageProfile &profile, const device::Profile &shared, int32_t rows);

// Logs "H3 image profile <name> device <name> family <N> cores <C>", as the video engine logs its row
// (device::profileLine), and "untuned GPU family N: profile <name>" first for a family above every row.
void logImageProfile(const ImageProfile &profile, const DeviceCapabilities &caps);

} // namespace splash::video::image
