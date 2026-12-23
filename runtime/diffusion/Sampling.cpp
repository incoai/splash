#include "diffusion/Sampling.hpp"

#include "diffusion/LatentStatistics.hpp"

#include <utility>
#include <vector>

namespace splash::diffusion {

namespace {

// Values [channel][frame][line][column] with each patch x patch places as one,
// which has their values as channels (foldedChannel).
std::vector<float> patched(const std::vector<float> &values, const LatentSize &size, uint32_t patch) {
  const uint32_t lines = size.height * patch, columns = size.width * patch;
  const size_t planes = values.size() / (size_t{lines} * columns), channels = planes / size.frames;
  std::vector<float> result(values.size());
  const float *next = values.data();
  for (uint32_t channel = 0; channel < channels; ++channel)
    for (uint32_t frame = 0; frame < size.frames; ++frame)
      for (uint32_t y = 0; y < lines; ++y)
        for (uint32_t x = 0; x < columns; ++x) {
          const size_t plane = size_t{foldedChannel(channel, y % patch, x % patch, patch)} * size.frames + frame;
          result[(plane * size.height + y / patch) * size.width + x / patch] = *next++;
        }
  return result;
}

} // namespace

Latent drawLatent(Noise &stream, const LatentSize &size, uint32_t channels, uint32_t patch) {
  Latent latent{size, std::vector<float>(size_t{channels} * size.frames * size.height * size.width),
                std::vector<float>(size_t{kSoundValues} * kSoundChannels * size.audio)};
  stream.draw(latent.video);
  stream.draw(latent.audio);
  if (patch > 1) latent.video = patched(latent.video, size, patch);
  return latent;
}

void addNoise(std::span<float> values, std::span<const float> noise, float sigma) {
  for (size_t i = 0; i < values.size(); ++i) values[i] = (1.0f - sigma) * values[i] + sigma * noise[i];
}

void advance(Latent &latent, const Latent &velocity, const Step &step) {
  const auto move = [](std::span<float> values, std::span<const float> velocities, float levels) {
    for (size_t i = 0; i < values.size(); ++i) values[i] += levels * velocities[i];
  };
  move(latent.video, velocity.video, step.sigma - step.next);
  move(latent.audio, velocity.audio, step.audioSigma - step.audioNext);
}

void renoise(Latent &latent, const Latent &velocity, const Step &step, const Latent &noise) {
  advance(latent, velocity, {.sigma = step.sigma, .audioSigma = step.audioSigma});
  addNoise(latent.video, noise.video, step.next);
  addNoise(latent.audio, noise.audio, step.audioNext);
}

Latent sample(const Request &request, const LatentSize &size, uint32_t channels, const Velocity &velocity,
              const Take &take, uint32_t patch) {
  Noise noise(request.seed), newNoise(request.seed + 1);
  Latent latent = drawLatent(noise, size, channels, patch);
  for (const Step &step : request.steps) {
    const Latent predicted = velocity(latent, step);
    if (take) {
      Latent finished = latent;
      advance(finished, predicted, {.sigma = step.sigma, .audioSigma = step.audioSigma});
      take(std::move(finished.video));
    }
    if (request.renoise) renoise(latent, predicted, step, drawLatent(newNoise, size, channels, patch));
    else advance(latent, predicted, step);
  }
  return latent;
}

} // namespace splash::diffusion
