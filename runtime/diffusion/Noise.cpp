#include "diffusion/Noise.hpp"

#include <math.h>

#include <numbers>

namespace splash::diffusion {

Noise::Noise(uint64_t seed) : engine_(static_cast<uint32_t>(seed)) {}

void Noise::draw(std::span<float> values) {
  for (float &value : values) value = static_cast<float>(engine_() & 0xFFFFFFu) * 0x1p-24f;
  // Box-Muller: a block's first 8 values are radii, its last 8 the angles.
  const size_t part = values.size() % 16;
  for (size_t block = 0; block + part < values.size(); block += 16)
    for (size_t i = block; i < block + 8; ++i) {
      const float radius = sqrtf(-2.0f * logf(1.0f - values[i]));
      const auto angle = static_cast<float>(2.0 * std::numbers::pi * values[i + 8]);
      // One call for both, as in torch: sinf and cosf round some angles
      // otherwise.
      float sine = 0.0f, cosine = 0.0f;
      __sincosf(angle, &sine, &cosine);
      values[i] = radius * cosine;
      values[i + 8] = radius * sine;
    }
  if (part) draw(values.last(16));
}

} // namespace splash::diffusion
