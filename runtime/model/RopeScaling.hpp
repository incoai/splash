#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>

namespace splash::model {

// YaRN with its default beta_fast (32), beta_slow (1) and attention factor; every request takes the same factor.
struct RopeScaling final {
  // The context served over the native window; 1 without YaRN.
  double factor = 1.0;
  // original_max_position_embeddings; zero without YaRN.
  uint32_t originalContextTokens = 0;

  [[nodiscard]] bool yarn() const noexcept { return factor != 1.0; }
  [[nodiscard]] float attentionFactor() const noexcept {
    return yarn() ? static_cast<float>(0.1 * std::log(factor) + 1.0) : 1.0F;
  }
  bool operator==(const RopeScaling &) const = default;
};

// The inverse frequencies must be the reference's to the bit: one ulp turns a pair visibly near position 1M.
// The platform's fp32 pow is not correctly rounded, so the power is taken in double and rounded once.
inline void rotaryInverseFrequencies(float theta, uint32_t pairs, const RopeScaling &scaling,
                                     std::span<float> frequencies) {
  if (!pairs || frequencies.size() < pairs)
    throw std::invalid_argument("invalid rotary inverse frequency table");
  if (scaling.yarn() && (!(scaling.factor > 1.0) || !scaling.originalContextTokens))
    throw std::invalid_argument("invalid YaRN scaling");
  // YaRN's correction range over the rotated dimensions, in double as the reference computes it.
  const double dimensions = 2.0 * pairs;
  const auto correction = [&](double rotations) {
    return dimensions *
           std::log(scaling.originalContextTokens / (rotations * 2.0 * std::numbers::pi)) /
           (2.0 * std::log(double{theta}));
  };
  double low = 0.0, high = 0.0;
  if (scaling.yarn()) {
    low = std::max(std::floor(correction(32.0)), 0.0);
    high = std::min(std::ceil(correction(1.0)), dimensions - 1.0);
    if (low == high)
      high += 0.001;
  }
  const float factor = static_cast<float>(scaling.factor);
  for (uint32_t pair = 0; pair < pairs; ++pair) {
    const float exponent = static_cast<float>(pair) / static_cast<float>(pairs);
    const float power = static_cast<float>(std::pow(double{theta}, double{exponent}));
    const float extrapolation = 1.0F / power;
    if (!scaling.yarn()) {
      frequencies[pair] = extrapolation;
      continue;
    }
    // The reference's fp32 steps, each rounded on its own.
    const float interpolation = 1.0F / (factor * power);
    const float ramp = std::clamp((static_cast<float>(pair) - static_cast<float>(low)) / static_cast<float>(high - low),
                                  0.0F, 1.0F);
    const float kept = 1.0F - ramp;
    const float interpolated = interpolation * (1.0F - kept);
    const float extrapolated = extrapolation * kept;
    frequencies[pair] = interpolated + extrapolated;
  }
}

} // namespace splash::model
