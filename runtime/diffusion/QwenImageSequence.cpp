#include "diffusion/QwenImageSequence.hpp"

#include "Bfloat16.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/LevelModulation.hpp"
#include "diffusion/Request.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace splash::diffusion {
// Text moves on along all three axes alike. A picture stays at one time, its
// places counted from its middle, and what follows it goes on from there after
// its longer side.
QwenImageSequence::QwenImageSequence(std::span<const uint32_t> tokens, std::span<const LatentSize> pictures,
                                     const LatentSize &output) {
  double next = 0.0;
  const auto addPicture = [&](const LatentSize &size) {
    for (uint32_t y = 0; y < size.height; ++y)
      for (uint32_t x = 0; x < size.width; ++x)
        positions.push_back({next, double(y) - size.height / 2, double(x) - size.width / 2});
    next += std::max(size.height, size.width);
  };
  // The prompt is free of noise at every step.
  const auto addPrompt = [&](Stretch::Of of, uint32_t rows) { stretches.push_back({.of = of, .rows = rows, .most = 0.0f}); };
  auto picture = pictures.begin();
  for (auto token = tokens.begin(); token != tokens.end();) {
    const bool isPicture = *token == kPictureToken;
    const auto end = std::find_if(token, tokens.end(), [&](uint32_t t) { return (t == kPictureToken) != isPicture; });
    const auto count = static_cast<uint32_t>(end - token);
    if (isPicture) {
      if (picture == pictures.end() || rows(*picture) != kTokenRows * count)
        throw std::invalid_argument("the prompt has " + std::to_string(count) +
                                    " tokens for a picture that does not fill them");
      addPrompt(Stretch::Of::Given, rows(*picture));
      addPicture(*picture++);
    } else {
      addPrompt(Stretch::Of::Text, count);
      for (uint32_t i = 0; i < count; ++i, ++next) positions.push_back({next, next, next});
    }
    token = end;
  }
  if (picture != pictures.end()) throw std::invalid_argument("the prompt has no tokens for a picture it is given");
  stretches.push_back({.of = Stretch::Of::Output, .rows = rows(output)});
  addPicture(output);
}

std::vector<uint32_t> qwenImageEnds(std::span<const Stretch> prompt) {
  std::vector<uint32_t> ends;
  for (const Stretch &stretch : prompt) {
    const auto first = static_cast<uint32_t>(ends.size()), end = first + stretch.rows;
    ends.resize(end, end);
    if (stretch.of == Stretch::Of::Text) std::iota(ends.begin() + first, ends.end(), first + 1);
  }
  return ends;
}

std::vector<float> qwenImageTime(const AffineMap &first, const AffineMap &second, float sigma) {
  // From 0 to 1000 and rounded to bf16 on the way, twice, as the release does:
  // it moves the finished latent by up to 3%.
  const auto bf16 = [](float value) { return widenBfloat16(roundBfloat16(value)); };
  const double time = 1000.0 * bf16(bf16(1000.0f * sigma) / 1000.0f);
  std::vector<float> hidden = first.apply(timeWaves(time, kQwenImageWaves));
  silu(hidden);
  hidden = second.apply(hidden);
  silu(hidden);
  return hidden;
}

} // namespace splash::diffusion
