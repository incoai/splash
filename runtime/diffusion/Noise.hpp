#pragma once

#include <cstdint>
#include <random>
#include <span>

namespace splash::diffusion {

// Normal noise as torch's CPU generator draws it (torch.randn of float32
// after manual_seed), so that a seed gives the picture other tools give. A
// request draws from four streams:
//   its seed's: the noise it starts from, the video's and then the sound's;
//   its seed's again, from the start for each picture or video it gives: the
//   noise on it;
//   the next seed's: what every step that renoises adds, the video's and
//   then the sound's;
//   seed 42's, whatever its own, from the start for each picture or video it
//   gives: where in the encoder's distribution its latent lies.
class Noise final {
public:
  explicit Noise(uint64_t seed);
  // The stream's next values, 16 of them or more, as every latent has. Torch
  // makes noise in blocks of 16, and the last 16 anew where they are no whole one.
  void draw(std::span<float> values);

private:
  std::mt19937 engine_;
};

} // namespace splash::diffusion
