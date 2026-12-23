#pragma once

#include "diffusion/AudioDecoder.hpp"
#include "diffusion/AudioEncoder.hpp"
#include "diffusion/PixelDecoder.hpp"
#include "diffusion/PixelEncoder.hpp"
#include "diffusion/Request.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace splash::diffusion {

// The codecs of a file for whoever has latents and pixels as ComfyUI's own model
// of the file takes and makes them, one picture, video or sound at a time:
//
//   the file of        latent                                   pixels
//   Qwen-Image-2.1     [64][height / 16][width / 16]            [4][height][width]
//   FLUX.1, Z-Image    [16][height / 8][width / 8]              [3][height][width]
//   FLUX.2, Ideogram   [128][height / 16][width / 16]           [3][height][width]
//   MiniMax-H3, -Image [24][frames][height / 16][width / 16]    [3][frames][height][width]
//   MiniMax-H3's sound [32][2][times]                           [2][samples]
//
// The first two latents are as the autoencoder makes them, as ComfyUI normalizes
// them outside of it; the others are normalized, as all of ours. Pixels go in
// from -1 to 1 and come out so, with what the decoder overshoots, but those of
// MiniMax's from 0 to 1, cut off there. Nothing is rounded to bytes.
class Autoencoder final {
public:
  // fp32 values, the last axis the innermost.
  struct Array final {
    std::vector<uint32_t> shape;
    std::vector<float> values;
  };

  // Refuses a file of none of these. What decodes and what encodes is loaded as
  // it is first asked for, and stays with it.
  Autoencoder(metal::MetalBackend &backend, model::SsdReaders &readers,
              std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint);

  // Both throw std::invalid_argument for a shape that the file's model does not
  // take. `progress` may throw to give up, which leaves all as it was.
  [[nodiscard]] Array decode(const Array &latent, const Progress &progress);
  // The mean of the distribution that the encoder gives or, by an autoencoder of
  // pictures alone of MiniMax's, one drawn from it with the noise of seed 42. A
  // video is cut or, by its last frame, filled up to 17 n + 5 frames.
  [[nodiscard]] Array encode(const Array &pixels, const Progress &progress);

private:
  // Whether its pixels and latents have an axis of time.
  [[nodiscard]] bool ofFrames() const noexcept {
    return family_ == CodecFamily::MiniMax || family_ == CodecFamily::Sol;
  }
  // ComfyUI normalizes the latents of these outside of the model.
  [[nodiscard]] LatentForm form() const noexcept {
    return family_ == CodecFamily::Rgba || family_ == CodecFamily::Flux1 ? LatentForm::Own : LatentForm::Normalized;
  }
  // The pixels that a place stands for, down and across.
  [[nodiscard]] uint32_t placePixels() const noexcept { return family_ == CodecFamily::Flux1 ? 8 : 16; }
  void loadDecoder();
  void loadEncoder();

  metal::MetalBackend *backend_;
  model::SsdReaders *readers_;
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  CodecFamily family_;
  std::unique_ptr<PixelDecoder> decoder_;
  std::unique_ptr<PixelEncoder> encoder_;
  std::unique_ptr<AudioDecoder> soundDecoder_;
  std::unique_ptr<AudioEncoder> soundEncoder_;
};

} // namespace splash::diffusion
