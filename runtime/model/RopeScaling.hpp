#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>

namespace splash::model {

// YaRN, the RoPE scaling that stretches a target's native window by a factor
// (servedFor). The rotary frequencies whose wavelengths fit the native
// window beta_fast (32) times or more keep their value, those that fit it
// beta_slow (1) times or less are divided by the factor, and those between
// blend linearly; the rotated dimensions of queries and keys are then scaled
// by the attention factor, 0.1 ln(factor) + 1. These are YaRN's defaults, as
// a rope_parameters of type yarn with only a factor and
// original_max_position_embeddings configures them, which is how Qwen
// describes stretching these models. The scaling is static: every request,
// short or long, takes the same factor. The draft keeps its own RoPE. A
// family YaRN serves states the most context it stretches the window to
// (QwenTargetDimensions::yarnContextTokens).
struct RopeScaling final {
  // 1 without YaRN; with it, the context served over the native window, as
  // Qwen's model cards take it.
  double factor = 1.0;
  // The window YaRN stretches, original_max_position_embeddings; zero
  // without YaRN.
  uint32_t originalContextTokens = 0;

  [[nodiscard]] bool yarn() const noexcept { return factor != 1.0; }
  [[nodiscard]] float attentionFactor() const noexcept {
    return yarn() ? static_cast<float>(0.1 * std::log(factor) + 1.0) : 1.0F;
  }
  bool operator==(const RopeScaling &) const = default;
};

// A proportional RoPE's (Gemma 4's full layers, llama.cpp's
// rope_freqs): of `pairs` NeoX pairs of base `theta` over 2 x `pairs`
// dimensions, the first `rotated` rotate at theta^(-i / pairs), as ggml's
// freq_base^(-2i / n_dims) with factor 1, and the rest have factor 1e30,
// frequency 0 in fp32, so their table is the identity and takes no row. YaRN
// does not stretch it.
inline void proportionalInverseFrequencies(float theta, uint32_t pairs, uint32_t rotated,
                                           const RopeScaling &scaling, std::span<float> frequencies) {
  if (!pairs || !rotated || rotated > pairs || frequencies.size() < rotated || scaling.yarn())
    throw std::invalid_argument("invalid proportional rotary inverse frequency table");
  for (uint32_t pair = 0; pair < rotated; ++pair)
    frequencies[pair] = std::pow(theta, -static_cast<float>(pair) / pairs);
}

// The inverse frequencies of `pairs` rotated pairs of base `theta`, as YaRN
// scales them where `scaling` asks for it, each as the reference
// implementation computes it in fp32: pair i's exponent 2i / 2pairs (i /
// pairs, the same rational, rounded once), the power theta^exponent
// correctly rounded, and its fp32 reciprocal. Every target and draft table
// is made here. Their angles are the fp32 products of these with fp32
// positions (target_rope_pair), as the reference's are, so they must be
// the reference's to the bit: one ulp off turns a pair by up to 2^-4 rad
// near position 1M. The platform's fp32 pow is not correctly rounded
// (500000^(6/64) is one it misses); the power in double, rounded once to
// fp32, is for every base and pair count a family takes, which
// model-configuration pins against exact arithmetic.
inline void rotaryInverseFrequencies(float theta, uint32_t pairs, const RopeScaling &scaling,
                                     std::span<float> frequencies) {
  if (!pairs || frequencies.size() < pairs)
    throw std::invalid_argument("invalid rotary inverse frequency table");
  if (scaling.yarn() && (!(scaling.factor > 1.0) || !scaling.originalContextTokens))
    throw std::invalid_argument("invalid YaRN scaling");
  // YaRN's correction range over the rotated dimensions, from the rotations
  // the native window holds at each wavelength, in double as the reference
  // computes it; the linear ramp across it over the pairs.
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
    // The reference's fp32 steps, each rounded on its own: the interpolated
    // frequency 1 / (factor * power), the ramp, the extrapolated frequency's
    // share 1 - ramp, and the blend of the two by their shares.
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
