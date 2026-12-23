#include "diffusion/ZImageSequence.hpp"

#include "diffusion/LatentStatistics.hpp"
#include "diffusion/LevelModulation.hpp"

namespace splash::diffusion {
namespace {

constexpr uint32_t kPlaces = 4, kChannels = kFlux1LatentChannels / kPlaces;

// Runs body(value of the rows, value of the latent) for each of a latent's.
template <class Body> void eachRowValue(size_t values, Body body) {
  const size_t rows = values / kFlux1LatentChannels;
  for (size_t row = 0; row < rows; ++row)
    for (uint32_t place = 0; place < kPlaces; ++place)
      for (uint32_t channel = 0; channel < kChannels; ++channel)
        body(row * kFlux1LatentChannels + place * kChannels + channel,
             foldedChannel(channel, place / 2, place % 2) * rows + row);
}

} // namespace

ZImageSequence::ZImageSequence(uint32_t tokens, const LatentSize &output) {
  // Rows of a kind, and those of the checkpoint's tensor `filler` that fill them up.
  const auto add = [&](Stretch::Of of, uint32_t rows, const char *filler) {
    stretches.push_back({.of = of, .rows = rows});
    if (const uint32_t more = filled(rows) - rows)
      stretches.push_back({.of = Stretch::Of::Filler, .rows = more, .filler = filler});
  };
  add(Stretch::Of::Text, tokens, "cap_pad_token");
  add(Stretch::Of::Output, output.height * output.width, "x_pad_token");
  const uint32_t promptRows = filled(tokens);
  for (uint32_t row = 0; row < promptRows; ++row) positions.push_back({.time = row + 1.0});
  for (uint32_t y = 0; y < output.height; ++y)
    for (uint32_t x = 0; x < output.width; ++x) positions.push_back({promptRows + 1.0, double(y), double(x)});
  positions.resize(promptRows + filled(output.height * output.width));
}

std::vector<float> zImageRows(std::span<const float> latent) {
  std::vector<float> rows(latent.size());
  eachRowValue(latent.size(), [&](size_t row, size_t from) { rows[row] = latent[from]; });
  return rows;
}

std::vector<float> zImageLatent(std::span<const float> rows) {
  std::vector<float> latent(rows.size());
  eachRowValue(rows.size(), [&](size_t row, size_t to) { latent[to] = rows[row]; });
  return latent;
}

std::vector<float> zImageTime(const AffineMap &first, const AffineMap &second, float sigma) {
  std::vector<float> hidden = first.apply(timeWaves(1000.0 * (1.0 - sigma), kZImageWaves));
  silu(hidden);
  return second.apply(hidden);
}

} // namespace splash::diffusion
