#pragma once

#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::diffusion {

// The decoder of MiniMax-H3's audio VAE: latents to stereo sound. It runs on
// the CPU, in fp32, so that a video's sound costs the GPU nothing.
class AudioDecoder final {
public:
  explicit AudioDecoder(const model::SafetensorsCheckpoint &checkpoint);
  ~AudioDecoder();
  // The samples, -1 to 1, left and right in turn, of a normalized latent
  // [kSoundValues][channel][time].
  [[nodiscard]] std::vector<float> decode(std::span<const float> latent) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::diffusion
