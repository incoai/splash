#include "diffusion/PixelEncoder.hpp"

#include "diffusion/FluxCodec.hpp"
#include "diffusion/RgbaCodec.hpp"
#include "diffusion/TiledEncoder.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace splash::diffusion {

Pixels::Pixels(const Picture &picture)
    : Pixels(picture.frames, picture.height, picture.width, picture.channels,
             [&picture](uint32_t frame, uint32_t line, uint32_t column, uint32_t count, float *to) {
               const uint64_t place = (uint64_t{frame} * picture.height + line) * picture.width + column;
               std::copy_n(&picture.pixels[place * picture.channels], uint64_t{count} * picture.channels, to);
             }) {
  if (picture.pixels.size() != uint64_t{frames} * height * width * channels)
    throw std::invalid_argument("a picture to encode does not hold the pixels of its size");
}

void Pixels::require(uint32_t expected, uint32_t step, bool video) const {
  if (!frames || (frames > 1 && !video) || !height || !width || height % step || width % step || channels != expected)
    throw std::invalid_argument((video ? "a picture or a video" : "a picture") + std::string(" to encode has ") +
                                std::to_string(expected) + " channels and sides of multiples of " +
                                std::to_string(step) + " pixels, not " + std::to_string(channels) + " channels of " +
                                std::to_string(frames) + " x " + std::to_string(height) + " x " +
                                std::to_string(width));
}

std::unique_ptr<PixelEncoder> PixelEncoder::load(metal::MetalBackend &backend,
                                                 const model::SafetensorsCheckpoint &checkpoint, LatentForm form) {
  switch (codecFamily(checkpoint)) {
  case CodecFamily::Rgba: return std::make_unique<RgbaEncoder>(backend, checkpoint, form);
  case CodecFamily::Flux1:
  case CodecFamily::Flux2: return std::make_unique<FluxEncoder>(backend, checkpoint, kFluxPointBytes, form);
  case CodecFamily::MiniMax:
  case CodecFamily::Sol: return std::make_unique<TiledEncoder>(backend, checkpoint);
  case CodecFamily::Sound: throw std::runtime_error("the autoencoder is one of sounds, which have no pixels");
  }
}

} // namespace splash::diffusion
