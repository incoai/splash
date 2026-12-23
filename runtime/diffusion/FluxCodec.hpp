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

// The autoencoders of FLUX.1, which Z-Image uses too, and of FLUX.2, which
// Ideogram 4.6 does: residual convolutions in four levels, each of which halves
// the image but the smallest, where all places attend one another. What
// normalizes them is taken over the whole image, so each convolution runs over
// all of it before the next, a range of lines at a time. The images of the
// larger levels are fp16 and lie in one memory, of 512 bytes a pixel of the
// picture, in which each is written over those that are read no more.
namespace splash::diffusion {

// The blocks of a level, and the convolution that doubles the decoder's images
// before them or halves the encoder's after them.
struct FluxLevel final {
  uint32_t inputs = 0, outputs = 0;  // channels
  std::vector<ResidualBlock> blocks;
  Convolution resampling;  // none: the size stays
};
// How a latent's values lie to those of a file's autoencoder (diffusion/
// LatentStatistics.hpp): a place is side x side of theirs, and a value times its
// channel's deviation, plus its mean, is one of theirs.
struct FluxStatistics final {
  FluxStatistics(const model::SafetensorsCheckpoint &checkpoint, LatentForm form);
  [[nodiscard]] uint32_t channels() const noexcept { return static_cast<uint32_t>(means.size()); }
  [[nodiscard]] uint32_t ownChannels() const noexcept { return channels() / (side * side); }
  // The pixels that a place stands for, down and across.
  [[nodiscard]] uint32_t placePixels() const noexcept { return side * 8; }
  uint32_t side;
  std::vector<float> means, deviations;
};

// The most memory that the points of a convolution's lines take at a time: those
// of 512 x 341 pixels of the widest images, of 512 channels.
inline constexpr uint64_t kFluxPointBytes = uint64_t{1} << 28;

class FluxDecoder final : public PixelDecoder {
public:
  FluxDecoder(metal::MetalBackend &backend, std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
              uint64_t pointBytes = kFluxPointBytes, LatentForm form = LatentForm::Normalized);
  // Of a latent of kFlux1LatentChannels or kFlux2LatentChannels, if it is ours.
  void decode(const LatentView &latent, const Progress &progress, const Take &take) override;

private:
  metal::MetalBackend *backend_;
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  uint64_t pointBytes_;
  FluxStatistics statistics_;
};

class FluxEncoder final : public PixelEncoder {
public:
  FluxEncoder(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
              uint64_t pointBytes = kFluxPointBytes, LatentForm form = LatentForm::Normalized);
  // Of an RGB picture, a latent of as many channels as the decoder takes: the
  // mean of the distribution that the encoder gives. Its sides are multiples of
  // the pixels that a place stands for.
  [[nodiscard]] std::vector<float> encode(const Pixels &pixels,
                                          const std::function<void(uint32_t pictures)> &finished = {}) const override;
  [[nodiscard]] uint32_t parts(const Pixels &) const override { return 1; }

private:
  metal::MetalBackend *backend_;
  uint64_t pointBytes_;
  FluxStatistics statistics_;
  Convolution input_;
  std::vector<FluxLevel> levels_;  // from the picture's size down
  ImageMiddle middle_;
  Convolution output_;  // to the means of the latent's distribution
};

} // namespace splash::diffusion
