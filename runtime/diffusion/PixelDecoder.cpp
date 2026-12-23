#include "diffusion/PixelDecoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/FluxCodec.hpp"
#include "diffusion/PixelTransformer.hpp"
#include "diffusion/RgbaCodec.hpp"
#include "diffusion/TiledDecoder.hpp"
#include "diffusion/WindowedDecoder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace splash::diffusion {
namespace {

// What the names of the blocks of MiniMax's decoders begin with.
constexpr const char *kTiledBlocks = "decoder.transformer_blocks.", *kWindowedBlocks = "decoder.blocks.";

} // namespace

CodecFamily codecFamily(const model::SafetensorsCheckpoint &checkpoint) {
  const auto has = [&](const char *prefix) { return !checkpoint.names(prefix).empty(); };
  if (has("pre_block.attn.zero_k_bias")) return CodecFamily::Sound;
  if (has("decoder.upsamples.")) return CodecFamily::Rgba;
  if (has("decoder.conv_in.weight")) return has("bn.") ? CodecFamily::Flux2 : CodecFamily::Flux1;
  if (has(kTiledBlocks)) return CodecFamily::MiniMax;
  if (has(kWindowedBlocks)) return CodecFamily::Sol;
  throw std::runtime_error("the file holds no autoencoder that is known here");
}

LatentView::LatentView(std::span<const float> values, uint32_t frames, uint32_t height, uint32_t width)
    : values(values), channels(0), frames(frames), height(height), width(width) {
  const uint64_t places = uint64_t{frames} * height * width;
  if (places) channels = static_cast<uint32_t>(values.size() / places);
  if (!channels || values.size() != channels * places)
    throw std::invalid_argument("a latent of " + std::to_string(values.size()) + " values is not one of " +
                                std::to_string(frames) + " x " + std::to_string(height) + " x " +
                                std::to_string(width));
}

void LatentView::read(uint32_t frame, uint32_t y, uint32_t x, float *place) const noexcept {
  for (uint32_t channel = 0; channel < channels; ++channel)
    place[channel] = values[((uint64_t{channel} * frames + std::min(frame, frames - 1)) * height + y) * width + x];
}

void LatentView::require(uint32_t expected) const {
  if (channels != expected)
    throw std::invalid_argument("a latent of " + std::to_string(channels) + " channels is of another model than its " +
                                "decoder, which takes " + std::to_string(expected));
}

std::vector<uint8_t> frameBytes(std::span<const float> frame, uint64_t pixels) {
  // The least alpha of an opaque pixel, and the share of the others in a picture
  // that is no transparent one: the decoder makes an opaque picture's alpha 252
  // to 255, but that of a pixel here and there, where a latent is a little off,
  // anything.
  constexpr uint8_t kOpaque = 240;
  constexpr uint64_t kOpaqueShare = 1000;
  constexpr size_t kPart = 1u << 16;  // values that a core takes at a time

  std::vector<uint8_t> bytes(frame.size());
  parallelFor((frame.size() + kPart - 1) / kPart, [&](size_t part, unsigned) {
    for (size_t i = part * kPart, end = std::min(i + kPart, frame.size()); i < end; ++i)
      bytes[i] = static_cast<uint8_t>(std::nearbyint(std::clamp(frame[i], 0.0f, 255.0f)));
  });
  if (frame.size() != 4 * pixels) return bytes;
  uint64_t transparent = 0;
  for (uint64_t pixel = 0; pixel < pixels; ++pixel) transparent += bytes[pixel * 4 + 3] < kOpaque;
  if (transparent * kOpaqueShare >= pixels) return bytes;
  for (uint64_t pixel = 0; pixel < pixels; ++pixel) std::copy_n(&bytes[pixel * 4], 3, &bytes[pixel * 3]);
  bytes.resize(pixels * 3);
  return bytes;
}

std::unique_ptr<PixelDecoder> PixelDecoder::load(
    metal::MetalBackend &backend, model::SsdReaders &readers,
    const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint, LatentForm form) {
  switch (codecFamily(*checkpoint)) {
  case CodecFamily::Rgba: return std::make_unique<RgbaDecoder>(backend, checkpoint, kBandPixels, form);
  case CodecFamily::Flux1:
  case CodecFamily::Flux2: return std::make_unique<FluxDecoder>(backend, checkpoint, kFluxPointBytes, form);
  case CodecFamily::MiniMax:
    return std::make_unique<TiledDecoder>(backend, PixelTransformer(backend, readers, checkpoint, kTiledBlocks));
  case CodecFamily::Sol:
    return std::make_unique<WindowedDecoder>(backend, PixelTransformer(backend, readers, checkpoint, kWindowedBlocks));
  case CodecFamily::Sound: throw std::runtime_error("the autoencoder is one of sounds, which have no pixels");
  }
}

} // namespace splash::diffusion
