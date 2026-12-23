#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace splash {

// The bf16 bits of value when it is exactly a bf16: preparation rounds no F32
// or F16 weight, and of the F16 values a checkpoint stores only an MLX affine
// tensor's scales and biases (roundBfloat16).
[[nodiscard]] inline std::optional<uint16_t> exactBfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  if (bits & 0xFFFFu) return std::nullopt;
  return static_cast<uint16_t>(bits >> 16);
}

// The bf16 nearest value (ties to even), for a finite value. Preparation
// rounds with it the scale and bias of a group of 64 it quantizes to 4 bits,
// an MLX affine tensor's F16 scales and biases, and an FP8 value times its
// tensor scale (model/GgufPreparation.cpp); relative attention its bias table
// (ops::RelativeAttention::writeBiasTable).
[[nodiscard]] inline uint16_t roundBfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7FFFu + (bits >> 16 & 1u)) >> 16);
}

// The float a bf16's bits hold.
[[nodiscard]] inline float widenBfloat16(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }

// The float the bits of a bf16 or, with float16, an F16 value hold.
[[nodiscard]] inline float widenFloat16(uint16_t bits, bool float16) {
  return float16 ? static_cast<float>(std::bit_cast<__fp16>(bits)) : widenBfloat16(bits);
}

// The float an E4M3 byte holds (OCP FP8: no infinities, a NaN only at
// S.1111.111): 1.mmm * 2^(e - 7), or m * 2^-9 for e 0.
[[nodiscard]] inline float widenFloat8(uint8_t bits) {
  const int exponent = bits >> 3 & 15, mantissa = bits & 7;
  const float magnitude = exponent == 15 && mantissa == 7 ? std::numeric_limits<float>::quiet_NaN()
                          : exponent                      ? std::ldexp(float(8 + mantissa), exponent - 10)
                                                          : std::ldexp(float(mantissa), -9);
  return bits & 0x80 ? -magnitude : magnitude;
}

} // namespace splash
