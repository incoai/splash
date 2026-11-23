#pragma once

// The packed DiT rows of a text-to-image request, [text L | target], as the official build_image_packed_sequence
// lays them out (diffusers 875373ac, modular_pipelines/minimax_h3_image before_denoise.py:69-167):
//   positions  float64 (t, h, w) per row; the transformer casts them to float32. Text row i sits at (i, 0, 0).
//              The target is one frame on the rotary time axis at time L; its (h, w) are the image's spatial grid,
//              per axis of `dim` latents value i = (i * (ratio / (dim / 2)) + (1 - ratio) / 2) * 32 with
//              ratio = dim / sqrt(H x W), numpy's float64 linspace without its endpoint, written out as numpy
//              computes it.
//   tags       the official token tags: 1 text, 0 image.
//   slots      the adaLN table slot of each row (metal/abi/video/Layout.h): text 1, target 0.
#include "video/image/ImageGeometry.hpp"

#include <cstdint>
#include <vector>

namespace splash::video::image {

struct ImageLayout {
  std::vector<double> pos;     // [rows][3] (t, h, w)
  std::vector<uint8_t> tags;   // [rows] 1 text, 0 image
  std::vector<uint8_t> slots;  // [rows] adaLN slot: 0 target, 1 text
  int32_t textRows = 0, targetRows = 0;
  int32_t gridH = 0, gridW = 0;  // the target's

  [[nodiscard]] int32_t rows() const { return textRows + targetRows; }
  // pos cast to float32, [rows][3], as model::Prepared::pos holds it for the RoPE kernels.
  [[nodiscard]] std::vector<float> positions() const;

  // textRows >= 1 (a prompt holds a token or more) of an admitted canvas (ImageGeometry::of).
  static ImageLayout build(const ImageGeometry &geometry, int32_t textRows);
};

} // namespace splash::video::image
