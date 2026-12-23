#pragma once

#include "diffusion/Request.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::diffusion {

// Whose autoencoder a file holds, which the names of its decoder's tensors tell:
// that of Qwen-Image-2.1, FLUX.1 or FLUX.2, of MiniMax's videos or pictures as
// released, or as Sol-H3-VAE has it, or of MiniMax's sounds.
enum class CodecFamily : uint8_t { Rgba, Flux1, Flux2, MiniMax, Sol, Sound };
// Refuses a file of none of these.
[[nodiscard]] CodecFamily codecFamily(const model::SafetensorsCheckpoint &checkpoint);

// The latent that a codec of pictures takes or makes: ours, normalized, or the
// autoencoder's own as it is, which of FLUX's has a quarter of the channels and a
// place for 8 x 8 pixels. MiniMax's codecs know the first alone.
enum class LatentForm : uint8_t { Normalized, Own };

// A latent, [channels][frames][height][width], of as many channels as its model
// has.
struct LatentView final {
  LatentView(std::span<const float> values, uint32_t frames, uint32_t height, uint32_t width);
  // Writes the channels of a place to `place`. The frames past the last, with
  // which a decoder fills up what it decodes as one, repeat it.
  void read(uint32_t frame, uint32_t y, uint32_t x, float *place) const noexcept;
  // Refuses the latent of a model of other channels.
  void require(uint32_t channels) const;

  std::span<const float> values;
  uint32_t channels, frames, height, width;
};

// A frame of so many pixels as bytes, cut off at 0 and 255: three a pixel, or
// four of a picture with alpha, unless it is opaque but for a pixel here and there.
[[nodiscard]] std::vector<uint8_t> frameBytes(std::span<const float> frame, uint64_t pixels);

// A decoder of latents to pixels, by the family of its checkpoint: MiniMax's
// (TiledDecoder.hpp), Sol's (WindowedDecoder.hpp), Qwen-Image-2.1's
// (RgbaCodec.hpp), or one of FLUX's (FluxCodec.hpp).
class PixelDecoder {
public:
  [[nodiscard]] static std::unique_ptr<PixelDecoder> load(
      metal::MetalBackend &backend, model::SsdReaders &readers,
      const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint, LatentForm form = LatentForm::Normalized);
  virtual ~PixelDecoder() = default;

  // Hears of the frames in order, each as soon as it is final: rows top down,
  // the three colors of a pixel or, by a decoder of transparent pictures, those
  // and its alpha, from 0 to 255 but for what the model overshoots. They hold
  // through the call. It may be called on another thread than decode()'s, one
  // frame at a time, while the GPU goes on.
  using Take = std::function<void(std::span<const float> frame)>;
  // Decodes a latent to frames 16 times as high and as wide, or 8 times by one of
  // FLUX's own.
  virtual void decode(const LatentView &latent, const Progress &progress, const Take &take) = 0;
  // The frames that so many latent frames decode to.
  [[nodiscard]] virtual uint32_t frames(uint32_t latentFrames) const noexcept { return latentFrames; }
};

} // namespace splash::diffusion
