#pragma once

// MiniMax-H3-Image request geometry: one latent frame of H / 16 x W / 16 latents (24 channels), patchified 2 x 2 into
// one DiT row per 32 x 32 px, row-major over the H / 32 x W / 32 grid. The server chose the canvas (the official
// get_image_canvas_size); the engine takes any canvas of multiples of 32 within its announced side and area bounds.
#include "video/ops/Geometry.hpp"

#include <cstdint>

namespace splash::video::image {

inline constexpr int32_t kImageCanvasStep = 32;            // pixels per row side: 16 px latents, 2 x 2 per row
inline constexpr int32_t kImageLatentStep = 16;            // pixels per latent side
inline constexpr int32_t kImageLatentChannels = 24;
inline constexpr int32_t kImageRowChannels = 96;           // 24 channels x 2 x 2 latents, (channel, dy, dx)
inline constexpr int32_t kMaxImageCanvasSide = 8192;       // the server's side cap (43 VAE tiles)
inline constexpr int64_t kMaxImageCanvasPixels = 20000000; // 20 MP, the model card's largest

struct ImageGeometry {
  int32_t width = 0, height = 0;               // canvas, pixels
  int32_t latentHeight = 0, latentWidth = 0;   // H / 16, W / 16
  int32_t gridH = 0, gridW = 0, targetRows = 0; // H / 32, W / 32, gridH x gridW

  // The noise and latents of the image: 24 x H / 16 x W / 16 values (torch's (1, 24, 1, h, w)).
  [[nodiscard]] int64_t latentValues() const {
    return int64_t(kImageLatentChannels) * latentHeight * latentWidth;
  }
  // A canvas of positive multiples of 32 within kMaxImageCanvasSide and kMaxImageCanvasPixels, as checkImageRequest
  // admits it.
  static ImageGeometry of(int32_t width, int32_t height);
  // The geometry of a one-frame clip of this canvas, which the dense FastH3 tile map (ops::VsaTable) and the
  // activation plan (model::MemoryPlan) take: frames 1, latent frames 1, no audio rows.
  [[nodiscard]] ops::VideoGeometry asVideoGeometry() const;
};

} // namespace splash::video::image
