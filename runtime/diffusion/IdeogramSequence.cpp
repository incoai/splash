#include "diffusion/IdeogramSequence.hpp"

#include "diffusion/LatentStatistics.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::diffusion {
namespace {

// The output's places count from here on along all three axes, past those of any
// prompt and its references.
constexpr double kOutputPosition = 65536.0;

// Where the checkpoint has value `i` of a row of `values`, a square of places of
// the autoencoder, which it lists place by place.
size_t checkpointOrder(size_t i, size_t values) {
  constexpr size_t kChannels = kFlux2LatentChannels / 4;
  const size_t side = values == kFlux2LatentChannels ? 2 : 4, square = i / kFlux2LatentChannels;
  const UnfoldedChannel of = unfoldedChannel(i % kFlux2LatentChannels);
  const size_t row = square / (side / 2) * 2 + of.row, column = square % (side / 2) * 2 + of.column;
  return (row * side + column) * kChannels + of.channel;
}

void requireRow(size_t values) {
  if (values != kFlux2LatentChannels && values != 4 * kFlux2LatentChannels)
    throw std::invalid_argument("a layer beside Ideogram's latents takes or makes 128 or 512 values");
}

// `change`: of a channel's values, its scale and its shift.
template <class Change> void eachChannel(std::span<float> latent, const Change &change) {
  const size_t places = latent.size() / kFlux2LatentChannels;
  for (size_t channel = 0; channel < kFlux2LatentChannels; ++channel)
    change(latent.subspan(channel * places, places), kIdeogramLatentScales[channel], kIdeogramLatentShifts[channel]);
}

} // namespace

// Text moves on along all three axes alike. A reference starts there one place
// after the text or the longer side of the reference before it, and counts its
// rows and columns.
IdeogramSequence::IdeogramSequence(uint32_t tokens, std::span<const LatentSize> references,
                                   const LatentSize &output) {
  stretches.push_back({.of = Stretch::Of::Text, .rows = tokens});
  for (uint32_t token = 0; token < tokens; ++token) positions.push_back({double(token), double(token), double(token)});
  const auto addPlaces = [&](double first, uint32_t height, uint32_t width) {
    for (uint32_t y = 0; y < height; ++y)
      for (uint32_t x = 0; x < width; ++x) positions.push_back({first, first + y, first + x});
  };
  double next = tokens;
  for (const LatentSize &size : references) {
    if (size.frames != 1 || !size.height || !size.width || size.height % 2 || size.width % 2)
      throw std::invalid_argument("a reference is a picture whose sides are multiples of 32 pixels");
    stretches.push_back({.of = Stretch::Of::Given, .rows = referenceRows(size)});
    addPlaces(next, size.height / 2, size.width / 2);
    next += std::max(size.height, size.width) / 2 + 1;
  }
  if (next > kOutputPosition) throw std::invalid_argument("the prompt and its references reach the output's places");
  stretches.push_back({.of = Stretch::Of::Output, .rows = outputRows(output)});
  addPlaces(kOutputPosition, output.height, output.width);
}

void toIdeogramStatistics(std::span<float> latent) {
  eachChannel(latent, [](std::span<float> values, float scale, float shift) {
    vDSP_vsmsa(values.data(), 1, &scale, &shift, values.data(), 1, values.size());
  });
}

void fromIdeogramStatistics(std::span<float> latent) {
  eachChannel(latent, [](std::span<float> values, float scale, float shift) {
    for (float &value : values) value = (value - shift) / scale;
  });
}

std::vector<float> ideogramReferenceRows(std::span<const float> latent, const LatentSize &size) {
  const std::vector<float> places = placesOf(latent, kFlux2LatentChannels);
  std::vector<float> rows;
  rows.reserve(places.size());
  for (uint32_t y = 0; y < size.height; y += 2)
    for (uint32_t x = 0; x < size.width; x += 2)
      for (const uint32_t line : {y, y + 1}) {
        const auto first = places.begin() + (size_t{line} * size.width + x) * kFlux2LatentChannels;
        rows.insert(rows.end(), first, first + 2 * kFlux2LatentChannels);
      }
  return rows;
}

void orderInputs(AffineMap &layer) {
  const size_t inputs = layer.inputs();
  requireRow(inputs);
  std::vector<float> stored(inputs);
  for (auto row = layer.weights.begin(); row != layer.weights.end(); row += ptrdiff_t(inputs)) {
    std::copy_n(row, inputs, stored.begin());
    for (size_t i = 0; i < inputs; ++i) row[ptrdiff_t(i)] = stored[checkpointOrder(i, inputs)];
  }
}

void orderOutputs(AffineMap &layer) {
  const size_t outputs = layer.outputs(), inputs = layer.inputs();
  requireRow(outputs);
  const AffineMap stored = layer;
  for (size_t i = 0; i < outputs; ++i) {
    const size_t from = checkpointOrder(i, outputs);
    std::copy_n(&stored.weights[from * inputs], inputs, &layer.weights[i * inputs]);
    layer.bias[i] = stored.bias[from];
  }
}

void ideogramReorder(std::span<float> values, uint32_t rows, bool out) {
  const size_t width = values.size() / rows;
  requireRow(width);
  std::vector<float> from(width);
  for (; !values.empty(); values = values.subspan(width)) {
    std::copy_n(values.begin(), width, from.begin());
    for (size_t i = 0; i < width; ++i) {
      const size_t stored = checkpointOrder(i, width);
      if (out) values[stored] = from[i];
      else values[i] = from[stored];
    }
  }
}

std::vector<float> ideogramLevel(const AffineMap &first, const AffineMap &second, const AffineMap &projection,
                                 float sigma) {
  const double time = 1e4 * (1.0f - sigma);
  const size_t half = first.inputs() / 2;
  std::vector<float> waves(2 * half);
  for (size_t i = 0; i < half; ++i) {
    const double angle = time * std::pow(1e4, -double(i) / double(half - 1));
    waves[i] = static_cast<float>(std::sin(angle));
    waves[half + i] = static_cast<float>(std::cos(angle));
  }
  std::vector<float> level = first.apply(waves);
  silu(level);
  level = projection.apply(second.apply(level));
  silu(level);
  return level;
}

} // namespace splash::diffusion
