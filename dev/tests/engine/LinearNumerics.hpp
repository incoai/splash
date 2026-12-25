#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace splash::test {

inline float bf16ToFloat(uint16_t value) noexcept {
  return std::bit_cast<float>(uint32_t{value} << 16);
}
// Round to nearest even, as the kernels' bfloat conversion does.
inline uint16_t floatToBf16(float value) noexcept {
  uint32_t bits = std::bit_cast<uint32_t>(value);
  bits += 0x7fff + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}

// The bf16 step of the binade that holds `value`. Zero and denormals take the smallest normal step, so that a reference
// that rounds to zero still admits the noise of the other summation order.
inline float ulpBf16(float value) noexcept {
  const float magnitude = std::fabs(value);
  if (!(magnitude >= std::ldexp(1.0f, -126)) || !std::isfinite(magnitude))
    return std::ldexp(1.0f, -133);
  int exponent = 0;
  (void)std::frexp(magnitude, &exponent); // magnitude = m * 2^exponent, m in [0.5, 1)
  return std::ldexp(1.0f, exponent - 8);
}

// The int8-activation rule (kernels/common/int8_activations.h) of a block of largest magnitude m: clamp(rint(x *
// (127 / m)), -127, 127), ties to even, under the scale m / 127; zeros with scale 0 where m is 2^-100 or less.
struct Int8Block {
  float scale = 0, inverse = 0;
};
inline Int8Block int8Block(float largest) noexcept {
  if (!(largest > 0x1p-100f)) return {};
  return {largest / 127.0f, 127.0f / largest};
}
inline int int8Code(float x, const Int8Block &block) noexcept {
  return int(std::clamp(std::rint(x * block.inverse), -127.0f, 127.0f));
}

} // namespace splash::test
