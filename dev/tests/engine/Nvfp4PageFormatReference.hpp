#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

// The NVFP4 KV format Qwen4-35B-A3B was trained with (kv::Format::Nvfp4,
// kernels/common/kv_nvfp4.h), written apart from the kernels: each block of
// 16 dimensions of a (KV head, token) as 8 bytes of E2M1 codes, dimension 2j
// in byte j's low nibble, and one E4M3 scale byte. The scale is the E4M3
// value nearest the block's largest magnitude times the fp32 constant 1 / 6
// (vLLM's and SGLang's), clamped to 2^-9 and 448, of the nearer even
// mantissa on a tie, found among all of E4M3's values; a code is the E2M1
// magnitude nearest |x| / scale, the even one on a tie, by exact fp64
// distances; its sign bit set for a negative value whose code is not zero. A
// block holding a NaN or an infinity has the scale byte 0x7F, its codes
// unspecified.
namespace splash::test::nvfp4 {

inline constexpr uint32_t kBlock = 16;
inline constexpr uint8_t kNanScale = 0x7F;
inline constexpr std::array<double, 8> kMagnitudes{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

// The value of a positive E4M3 byte, 0x00 to 0x7E; 0x7F is NaN.
[[nodiscard]] inline double scaleOf(uint8_t byte) noexcept {
  if ((byte & 0x7F) == kNanScale) return std::numeric_limits<double>::quiet_NaN();
  const int exponent = (byte >> 3) & 0xF, mantissa = byte & 7;
  return exponent ? std::ldexp(1.0 + mantissa / 8.0, exponent - 7) : std::ldexp(mantissa / 8.0, -6);
}

// The value of a code at a scale byte.
[[nodiscard]] inline double valueOf(uint8_t code, uint8_t scale) noexcept {
  const double magnitude = kMagnitudes[code & 7] * scaleOf(scale);
  return code & 8 ? -magnitude : magnitude;
}

// The scale byte of a finite block whose largest magnitude is `amax`.
[[nodiscard]] inline uint8_t scaleByte(float amax) noexcept {
  const float y = std::clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
  uint8_t best = 1;
  for (uint8_t byte = 1; byte < kNanScale; ++byte) {
    const double distance = std::abs(scaleOf(byte) - y), bestDistance = std::abs(scaleOf(best) - y);
    if (distance < bestDistance || (distance == bestDistance && byte % 2 == 0)) best = byte;
  }
  return best;
}

// The 4-bit code of `value` at a finite scale byte. Past 12 times the scale
// the largest magnitude, 6, is the nearest by far; below, every distance is
// exact in fp64, so that a tie is a tie.
[[nodiscard]] inline uint8_t code(float value, uint8_t scale) noexcept {
  const double magnitude = std::abs(double(value)), unit = scaleOf(scale);
  if (magnitude > 12 * unit) return std::signbit(value) ? 15 : 7;
  uint8_t best = 0;
  for (uint8_t candidate = 1; candidate < 8; ++candidate) {
    const double distance = std::abs(magnitude - kMagnitudes[candidate] * unit),
                 bestDistance = std::abs(magnitude - kMagnitudes[best] * unit);
    if (distance < bestDistance || (distance == bestDistance && candidate % 2 == 0)) best = candidate;
  }
  return best && std::signbit(value) ? best | 8 : best;
}

// One block's bytes: its codes, two a byte, and its scale.
struct Block final {
  std::array<uint8_t, kBlock / 2> codes{};
  uint8_t scale = 0;
};

[[nodiscard]] inline Block quantize(std::span<const float, kBlock> values) noexcept {
  Block block;
  float amax = 0.0f;
  bool finite = true;
  for (const float value : values) {
    finite = finite && std::isfinite(value);
    amax = std::max(amax, std::abs(value));
  }
  if (!finite) {
    block.scale = kNanScale;
    return block;
  }
  block.scale = scaleByte(amax);
  for (uint32_t j = 0; j < kBlock / 2; ++j)
    block.codes[j] = uint8_t(code(values[2 * j], block.scale) | code(values[2 * j + 1], block.scale) << 4);
  return block;
}

// The value of dimension `dimension` of a block's bytes.
[[nodiscard]] inline double dequantize(const Block &block, uint32_t dimension) noexcept {
  return valueOf(uint8_t(block.codes[dimension / 2] >> (dimension % 2 * 4) & 0xF), block.scale);
}

// A KV head's row of a token, values.size() dimensions, as a page holds it:
// its codes (values.size() / 2 bytes) and scales (a byte per block).
inline void storeRow(std::span<const float> values, uint8_t *codes, uint8_t *scales) noexcept {
  for (size_t first = 0; first < values.size(); first += kBlock) {
    const Block block = quantize(values.subspan(first).template first<kBlock>());
    std::copy(block.codes.begin(), block.codes.end(), codes + first / 2);
    scales[first / kBlock] = block.scale;
  }
}

// Dimension `dimension` of a row a page holds.
[[nodiscard]] inline double loadValue(const uint8_t *codes, const uint8_t *scales, uint32_t dimension) noexcept {
  return valueOf(uint8_t(codes[dimension / 2] >> (dimension % 2 * 4) & 0xF), scales[dimension / kBlock]);
}

} // namespace splash::test::nvfp4
