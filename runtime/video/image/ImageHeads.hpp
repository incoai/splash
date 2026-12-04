#pragma once

// MiniMax-H3-Image's per-step output heads, resident for the request's whole denoising: the release's
// pdd_fused_heads video_out as the installer copies it, weight fp32 [steps][96][5376] and bias fp32 [steps][96]
// (12.4 MB for 6 steps). Step i's final layer projects with head i (the official pdd_proj_out[i]); the DiT's own
// final_layer.video_out is never applied. A head's views are what ops::finalLayer takes as its video weights.
#include "video/metal/Encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace splash::video::image {

inline constexpr int32_t kImageHeadOutputs = 96;  // the 96 channels of a DiT row (24 latents x 2 x 2)

class ImageHeads {
public:
  // The heads of the DiT in ditDir: its manifest.json's image.heads names the tensors (weight F32 [S][96][5376],
  // bias F32 [S][96]). Throws std::invalid_argument for a missing entry or other shapes.
  static ImageHeads load(metal::MetalBackend &backend, const std::string &ditDir);
  // Heads from host values: weight [count][96][5376], bias [count][96] (the tests' synthetic heads).
  ImageHeads(metal::MetalBackend &backend, const float *weight, const float *bias, int32_t count);

  [[nodiscard]] int32_t count() const { return count_; }
  // Head `step`'s weight fp32 [96][5376] and bias fp32 [96], step < count() (prepare checks the DiT's steps against
  // count()).
  [[nodiscard]] BufferView weight(int32_t step) const;
  [[nodiscard]] BufferView bias(int32_t step) const;
  [[nodiscard]] size_t bytes() const;

private:
  ImageHeads() = default;

  metal::MetalBuffer weight_, bias_;
  int32_t count_ = 0;
};

} // namespace splash::video::image
