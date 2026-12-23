#pragma once

#include "diffusion/PixelDecoder.hpp"
#include "diffusion/Request.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace splash::diffusion {

// The pixels to encode: `frames` of one size, of so many channels. `read` writes
// `count` of a line, from a column on, [pixel][channel] from 0 to 255; several
// threads may call it at once.
struct Pixels final {
  using Read = std::function<void(uint32_t frame, uint32_t line, uint32_t column, uint32_t count, float *to)>;
  Pixels(uint32_t frames, uint32_t height, uint32_t width, uint32_t channels, Read read)
      : frames(frames), height(height), width(width), channels(channels), read(std::move(read)) {}
  // Those of a picture or a video, which stays the caller's.
  Pixels(const Picture &picture);
  // Refuses others than a picture, or if `video` frames, of so many channels
  // whose sides are multiples of `step`.
  void require(uint32_t channels, uint32_t step, bool video = false) const;

  uint32_t frames, height, width, channels;
  Read read;
};

// An encoder of pixels to latents, by the family of its checkpoint (codecFamily):
// MiniMax's, for pictures and videos (TiledEncoder.hpp), Qwen-Image-2.1's, for
// pictures with their alpha (RgbaCodec.hpp), or one of FLUX's, for pictures
// (FluxCodec.hpp).
class PixelEncoder {
public:
  [[nodiscard]] static std::unique_ptr<PixelEncoder> load(metal::MetalBackend &backend,
                                                          const model::SafetensorsCheckpoint &checkpoint,
                                                          LatentForm form = LatentForm::Normalized);
  virtual ~PixelEncoder() = default;

  // The latent, [channel][frame][height / 16][width / 16], of a picture or a video
  // whose sides are multiples of 16, or by one of FLUX's own of 8 in place of 16. `finished` hears how
  // many more of its parts are encoded, and may throw to give up.
  [[nodiscard]] virtual std::vector<float> encode(const Pixels &pixels,
                                                  const std::function<void(uint32_t parts)> &finished = {}) const = 0;
  // The parts it is encoded in.
  [[nodiscard]] virtual uint32_t parts(const Pixels &pixels) const = 0;
};

} // namespace splash::diffusion
