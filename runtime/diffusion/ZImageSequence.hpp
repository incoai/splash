#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/Sequence.hpp"

#include <cstdint>
#include <span>
#include <vector>

// What Z-Image's denoiser computes on the CPU around its blocks: the rows it
// runs over, a latent as rows, and what it knows of a noise level, of which
// diffusion/LevelModulation.hpp makes the rest.
namespace splash::diffusion {

// The rows of a request: [the prompt | the output], a row for each token and for
// each place of the output, and each of the two filled up to a multiple of kFill
// rows. The prompt moves on along time alone, from 1 on, with what fills it up.
// The output is at the time after that, its places counted from its corner, and
// what fills it up at 0 on every axis.
struct ZImageSequence final : Sequence {
  static constexpr uint32_t kFill = 32;
  [[nodiscard]] static constexpr uint32_t filled(uint32_t rows) noexcept { return (rows + kFill - 1) / kFill * kFill; }

  ZImageSequence(uint32_t tokens, const LatentSize &output);
};

// A latent of kFlux1LatentChannels as rows, [place][row][column][channel] of
// its four places of FLUX.1's, and back.
[[nodiscard]] std::vector<float> zImageRows(std::span<const float> latent);
[[nodiscard]] std::vector<float> zImageLatent(std::span<const float> rows);

// What the denoiser knows of a noise level: `second` silu(`first` waves), of so
// many waves (timeWaves) of its time, which goes from 0, all noise, to 1000.
inline constexpr uint32_t kZImageWaves = 256;
[[nodiscard]] std::vector<float> zImageTime(const AffineMap &first, const AffineMap &second, float sigma);

} // namespace splash::diffusion
