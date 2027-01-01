#pragma once

#include "HostKvExtents.hpp"
#include "LinearNumerics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <span>

// The reference round trip for one of Muse Glimmer's full-attention heads.
// Each group rounds its scale and fractional offset to binary16 before the
// codes are computed. Only the final product rounds back to BF16.
namespace splash::test::q4 {

inline constexpr uint32_t kWidth = 128, kGroup = 32;

struct Row {
  uint8_t *codes;
  _Float16 *parameters;
  uint32_t stride;

  [[nodiscard]] float load(uint32_t dimension) const {
    const uint32_t at = 2 * (dimension / kGroup);
    const uint32_t code = (codes[(dimension / 2) * stride] >> (4 * (dimension % 2))) & 15;
    return bf16ToFloat(floatToBf16((float(code) + float(parameters[at + 1])) * float(parameters[at])));
  }
};

// K pairs are consecutive. In V each dimension pair spans a page of tokens.
// Both parameter planes are token-major.
inline Row row(const HostKvExtents &pool, uint32_t layer, uint32_t tensor, uint32_t page, uint32_t head,
               uint32_t token) {
  const bool key = tensor == SPLASH_KV_KEYS;
  const uint32_t first = head * kv::kPageTokens * (kWidth / 2) + (key ? token * (kWidth / 2) : token);
  return {pool.slab<uint8_t>(layer, tensor, page) + first, pool.row<_Float16>(layer, tensor + 1, page, head, token),
          key ? 1U : kv::kPageTokens};
}

struct Encoded {
  std::array<uint8_t, kWidth / 2> codes{};
  std::array<_Float16, 2 * kWidth / kGroup> parameters{};

  explicit Encoded(std::span<const float, kWidth> values) {
    for (uint32_t start = 0; start < kWidth; start += kGroup) {
      const auto group = values.subspan(start, kGroup);
      const uint32_t at = 2 * (start / kGroup);
      if (std::ranges::any_of(group, [](float x) { return !std::isfinite(x); })) {
        parameters[at] = parameters[at + 1] = _Float16(NAN);
        continue;
      }
      const auto [low, high] = std::minmax_element(group.begin(), group.end());
      const float span = *low == *high ? std::abs(*high) : *high - *low;
      parameters[at] = _Float16(std::max(span * (1.0f / 15), 0x1p-24f));
      const float scale = float(parameters[at]);
      parameters[at + 1] = _Float16(*low == 0 ? 0 : *low / scale);
      for (uint32_t i = 0; i < kGroup; ++i) {
        const float code = std::nearbyint(group[i] / scale - float(parameters[at + 1]));
        codes[(start + i) / 2] |= uint8_t(std::clamp(code, 0.0f, 15.0f)) << (4 * (i % 2));
      }
    }
  }

  void store(Row dest) const {
    std::copy(parameters.begin(), parameters.end(), dest.parameters);
    for (uint32_t i = 0; i < codes.size(); ++i) dest.codes[i * dest.stride] = codes[i];
  }

  [[nodiscard]] bool matches(Row actual) const {
    if (std::memcmp(parameters.data(), actual.parameters, sizeof(parameters))) return false;
    for (uint32_t i = 0; i < codes.size(); ++i)
      if (codes[i] != actual.codes[i * actual.stride]) return false;
    return true;
  }
};

} // namespace splash::test::q4
