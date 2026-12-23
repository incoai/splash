#pragma once

#include "model/SafetensorsCheckpoint.hpp"

#include <memory>
#include <span>
#include <vector>

namespace splash::diffusion {

// The encoder of MiniMax-H3's audio VAE: stereo sound to latents, by the mean
// it gives them. Like the decoder it runs on the CPU, in fp32.
class AudioEncoder final {
public:
  explicit AudioEncoder(const model::SafetensorsCheckpoint &checkpoint);
  ~AudioEncoder();
  // The normalized latent that AudioDecoder::decode takes, of a sound of
  // kSoundRate: samples from -1 to 1, left and right in turn.
  // Silence fills the last latent time.
  [[nodiscard]] std::vector<float> encode(std::span<const float> samples) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::diffusion
