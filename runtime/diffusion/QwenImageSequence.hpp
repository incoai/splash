#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/Sequence.hpp"

#include <cstdint>
#include <span>
#include <vector>

// What Qwen-Image-2.1's denoiser computes on the CPU around its blocks: the
// rows it runs over, a latent as rows, and what it knows of a noise level, of
// which diffusion/LevelModulation.hpp makes the rest.
namespace splash::diffusion {

// The rows of a request: [the prompt | the output]. The prompt has a row for
// each of its tokens, and for a picture's one for each place of its latent,
// four to a token. A row of text attends the rows up to its own, a picture's
// those up to the picture's last, and the output's all: no row of the prompt
// attends the output, so the prompt's come out the same at every step.
struct QwenImageSequence final : Sequence {
  // `tokens`: the prompt's, but for those the denoiser leaves out; `pictures`:
  // the latents of its pictures, in order.
  QwenImageSequence(std::span<const uint32_t> tokens, std::span<const LatentSize> pictures, const LatentSize &output);
  // The rows of a picture's latent.
  [[nodiscard]] static constexpr uint32_t rows(const LatentSize &size) noexcept {
    return size.frames * size.height * size.width;
  }
  static constexpr uint32_t kTokenRows = 4;
};
// The ends of the keys that each row of a prompt attends, whose stretches are of
// text and of a picture each.
[[nodiscard]] std::vector<uint32_t> qwenImageEnds(std::span<const Stretch> prompt);

// What the denoiser knows of a noise level: `second` silu(`first` waves), and
// a SiLU after it, of so many waves of the level (timeWaves).
inline constexpr uint32_t kQwenImageWaves = 256;
[[nodiscard]] std::vector<float> qwenImageTime(const AffineMap &first, const AffineMap &second, float sigma);

} // namespace splash::diffusion
