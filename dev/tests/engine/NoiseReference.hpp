#pragma once

// The noise of sampled selections (SPLASH_NOISE_STRIDE, metal/abi/Sampling.h) in double.
#include "metal/abi/Sampling.h"

#include <cmath>
#include <cstdint>

namespace splash::test {

// The splitmix64 finalizer.
[[nodiscard]] constexpr uint64_t noiseHash(uint64_t value) noexcept {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// The standard exponential of `token` at `depth` past the position of `noise`: a sampled row takes the token of the
// largest weight over it.
[[nodiscard]] inline double noiseExponential(uint64_t noise, uint32_t depth, uint32_t token) noexcept {
  const uint64_t key = noiseHash(noise + SPLASH_NOISE_STRIDE * depth);
  const uint64_t bits = noiseHash(key ^ 0xd1b54a32d192ed03ULL * (uint64_t{token} + 1)) >> 32;
  return -std::log1p(-(double(bits) + 0.5) * 0x1p-32);
}

} // namespace splash::test
