#include "diffusion/Autoencoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/PixelTransformer.hpp"
#include "diffusion/TiledEncoder.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using model::SafetensorsCheckpoint;
using Array = Autoencoder::Array;

void require(const Array &array, bool fits, const char *what) {
  uint64_t values = 1;
  std::string shape;
  for (const uint32_t size : array.shape) {
    values *= size;
    shape += (shape.empty() ? "" : " x ") + std::to_string(size);
  }
  if (!fits || !values || array.values.size() != values)
    throw std::invalid_argument("the autoencoder takes no " + std::string(what) + " of " + shape + " in " +
                                std::to_string(array.values.size()) + " values");
}

// Whether a file of MiniMax's is of pictures alone.
bool ofPictures(const SafetensorsCheckpoint &checkpoint) { return patchFrames(checkpoint) == 1; }

// The frames that a video is encoded as.
uint32_t encodedFrames(uint32_t frames) {
  return frames == 1 ? 1 : (frames - 1) / kStrideFrames * kStrideFrames + kTailFrames;
}

} // namespace

Autoencoder::Autoencoder(metal::MetalBackend &backend, model::SsdReaders &readers,
                         std::shared_ptr<const SafetensorsCheckpoint> checkpoint)
    : backend_(&backend), readers_(&readers), checkpoint_(std::move(checkpoint)), family_(codecFamily(*checkpoint_)) {}

void Autoencoder::loadDecoder() {
  if (family_ == CodecFamily::Sound) {
    if (!soundDecoder_) soundDecoder_ = std::make_unique<AudioDecoder>(*checkpoint_);
  } else if (!decoder_) {
    decoder_ = PixelDecoder::load(*backend_, *readers_, checkpoint_, form());
  }
}

void Autoencoder::loadEncoder() {
  if (family_ == CodecFamily::Sound) {
    if (!soundEncoder_) soundEncoder_ = std::make_unique<AudioEncoder>(*checkpoint_);
  } else if (!encoder_) {
    if (ofFrames())
      encoder_ = std::make_unique<TiledEncoder>(*backend_, *checkpoint_, ofPictures(*checkpoint_));
    else
      encoder_ = PixelEncoder::load(*backend_, *checkpoint_, form());
  }
}

Array Autoencoder::decode(const Array &latent, const Progress &progress) {
  const std::vector<uint32_t> &shape = latent.shape;
  if (family_ == CodecFamily::Sound) {
    require(latent, shape.size() == 3 && shape[0] == kSoundValues && shape[1] == kSoundChannels, "latent");
    loadDecoder();
    const std::vector<float> samples = soundDecoder_->decode(latent.values);
    const auto times = static_cast<uint32_t>(samples.size() / kSoundChannels);
    Array sound{{kSoundChannels, times}, std::vector<float>(samples.size())};
    for (size_t i = 0; i < samples.size(); ++i)
      sound.values[i % kSoundChannels * times + i / kSoundChannels] = samples[i];
    progress(Stage::Decode, 1, 1);
    return sound;
  }

  const bool frames = ofFrames();
  require(latent, shape.size() == (frames ? 4 : 3), "latent");
  loadDecoder();
  const LatentView view(latent.values, frames ? shape[1] : 1, shape.end()[-2], shape.back());
  const uint32_t count = decoder_->frames(view.frames), height = view.height * placePixels(),
                 width = view.width * placePixels();
  const uint64_t plane = uint64_t{count} * height * width;  // of a color
  Array pixels;
  uint32_t done = 0;
  decoder_->decode(view, progress, [&](std::span<const float> frame) {
    const uint64_t colors = frame.size() / (uint64_t{height} * width);
    if (!done) pixels.values.resize(colors * plane);
    parallelFor(height, [&](size_t line, unsigned) {
      for (uint64_t color = 0; color < colors; ++color) {
        const float *from = &frame[line * width * colors + color];
        float *to = &pixels.values[color * plane + (uint64_t{done} * height + line) * width];
        for (uint32_t i = 0; i < width; ++i)
          to[i] = frames ? std::clamp(from[i * colors] / 255.0f, 0.0f, 1.0f) : from[i * colors] / 127.5f - 1.0f;
      }
    });
    ++done;
  });
  pixels.shape = {static_cast<uint32_t>(pixels.values.size() / plane), height, width};
  if (frames) pixels.shape.insert(pixels.shape.begin() + 1, count);
  return pixels;
}

Array Autoencoder::encode(const Array &pixels, const Progress &progress) {
  const std::vector<uint32_t> &shape = pixels.shape;
  const std::vector<float> &values = pixels.values;
  if (family_ == CodecFamily::Sound) {
    require(pixels, shape.size() == 2 && shape[0] == kSoundChannels, "sound");
    loadEncoder();
    std::vector<float> samples(values.size());
    for (size_t i = 0; i < samples.size(); ++i) samples[i] = values[i % kSoundChannels * shape[1] + i / kSoundChannels];
    Array latent{{kSoundValues, kSoundChannels, 0}, soundEncoder_->encode(samples)};
    latent.shape.back() = static_cast<uint32_t>(latent.values.size() / (kSoundValues * kSoundChannels));
    progress(Stage::Text, 1, 1);
    return latent;
  }

  const bool video = ofFrames();
  require(pixels, shape.size() == (video ? 4 : 3) && (!video || shape[1] == 1 || !ofPictures(*checkpoint_)), "pixels");
  loadEncoder();
  const uint32_t channels = shape[0], frames = video ? shape[1] : 1, height = shape.end()[-2], width = shape.back();
  const uint64_t plane = values.size() / channels;
  const Pixels source(encodedFrames(frames), height, width, channels,
                      [&](uint32_t frame, uint32_t line, uint32_t column, uint32_t count, float *to) {
                        const uint64_t place =
                            (uint64_t{std::min(frame, frames - 1)} * height + line) * width + column;
                        for (uint32_t channel = 0; channel < channels; ++channel)
                          for (uint32_t i = 0; i < count; ++i)
                            to[i * channels + channel] = values[channel * plane + place + i] * 127.5f + 127.5f;
                      });
  uint32_t done = 0;
  Array latent;
  latent.values = encoder_->encode(
      source, [&](uint32_t parts) { progress(Stage::Text, done += parts, encoder_->parts(source)); });
  const uint32_t down = height / placePixels(), across = width / placePixels(), count = latentFrames(source.frames);
  const size_t places = size_t{count} * down * across;
  latent.shape = {static_cast<uint32_t>(latent.values.size() / places), down, across};
  if (video) latent.shape.insert(latent.shape.begin() + 1, count);
  return latent;
}

} // namespace splash::diffusion
