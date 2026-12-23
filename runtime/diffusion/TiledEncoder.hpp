#pragma once

#include "diffusion/Convolution.hpp"
#include "diffusion/PixelEncoder.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace splash::diffusion {

// The encoder of the video model's autoencoder, for pictures and videos:
// residual convolutions in levels, of which the first four halve the image and
// two of those the frames, over tiles of 256 x 256 pixels that overlap. A
// frame sees those before it in its clip of 17 and no others.
class TiledEncoder final : public PixelEncoder {
public:
  // `draws`: whether a latent is drawn from the distribution that the encoder
  // gives, as the release has it, or is its mean.
  TiledEncoder(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint, bool draws = true);

  // A latent of kLatentChannels. Each clip has a frame of it for its first one
  // and one for every 4 after it. The sides are 32 pixels or more.
  [[nodiscard]] std::vector<float> encode(const Pixels &pixels,
                                          const std::function<void(uint32_t tiles)> &finished = {}) const override;
  // The tiles of all its clips.
  [[nodiscard]] uint32_t parts(const Pixels &pixels) const override;

private:
  struct Level final {
    std::vector<ResidualBlock> blocks;
    Convolution downsampling;  // none: the size stays
  };
  // What tiles go through the encoder in: their pixels, a block's input and
  // the images between its convolutions, and what those take.
  struct Workspace final {
    Images pixels, x, hidden;
    ConvolutionScratch scratch;
  };
  [[nodiscard]] Workspace workspace(const ImageSize &size) const;
  // Encodes the pixels of clips to moments [clip][frame][row][column][moment],
  // which lie in the workspace.
  [[nodiscard]] std::span<const float> run(const Workspace &work, ImageSize size) const;

  metal::MetalBackend *backend_;
  bool draws_;
  Convolution input_;
  std::vector<Level> levels_;
  Convolution output_;  // to the moments of the latent's distribution
};

} // namespace splash::diffusion
