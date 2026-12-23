#pragma once

#include "diffusion/Convolution.hpp"
#include "diffusion/ImageAttention.hpp"
#include "diffusion/PixelDecoder.hpp"
#include "diffusion/PixelEncoder.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// The autoencoder of Qwen-Image-2.1, of pictures with transparency: residual
// convolutions in five levels, each of which halves the image but the
// smallest, where all places attend one another. What a level leaves out goes
// past it in a shortcut. All else is local, since what normalizes a pixel is
// its own size, so the decoder's large levels run in bands of lines: each is
// an image of its own, with as many lines more at its cut edges as the
// convolutions carry what is wrong there, and what remains is what the whole
// image would give.
namespace splash::diffusion {

// The blocks of a level, the convolution that doubles the decoder's images
// before them or halves the encoder's after them, and what goes past either.
struct RgbaLevel final {
  std::vector<ResidualBlock> blocks;
  Convolution resampling;  // none: the size stays
  ImageShortcut shortcut;
};

// The pixels of a picture's band, but for its margins. In these a 12-core M6
// decoded 2048 x 2048 pixels in 5.0 s and 3.3 GB, in bands of half as many in
// 5.5 s and 2.5 GB, and in bands of twice as many in 5.0 s and 4.9 GB.
inline constexpr uint32_t kBandPixels = 1u << 19;

class RgbaDecoder final : public PixelDecoder {
public:
  RgbaDecoder(metal::MetalBackend &backend, std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
              uint32_t bandPixels = kBandPixels, LatentForm form = LatentForm::Normalized);
  void decode(const LatentView &latent, const Progress &progress, const Take &take) override;

private:
  metal::MetalBackend *backend_;
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  uint32_t bandPixels_;
  LatentForm form_;
};

class RgbaEncoder final : public PixelEncoder {
public:
  RgbaEncoder(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
              LatentForm form = LatentForm::Normalized);
  // Of an RGBA picture, a latent of kRgbaLatentChannels: the mean of the
  // distribution that the encoder gives, as the release takes it.
  [[nodiscard]] std::vector<float> encode(const Pixels &pixels,
                                          const std::function<void(uint32_t pictures)> &finished = {}) const override;
  [[nodiscard]] uint32_t parts(const Pixels &) const override { return 1; }

private:
  metal::MetalBackend *backend_;
  Convolution input_;
  std::vector<RgbaLevel> levels_;
  ImageMiddle middle_;
  Convolution output_;  // to the latent
};

} // namespace splash::diffusion
