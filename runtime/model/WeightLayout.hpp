#pragma once

// The weight files' layout, which preparation writes and the weight store reads.

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace splash::model {

inline constexpr uint64_t kBFloat16Bytes = 2;

inline constexpr uint64_t kWeightFileAlignment = 16 * 1024;

inline constexpr std::string_view kVisionMagic = "MDFV0001";

[[nodiscard]] inline constexpr uint64_t alignWeightOffset(uint64_t offset) {
  return (offset + kWeightFileAlignment - 1) & ~(kWeightFileAlignment - 1);
}

// The magic, then the layer and the type, little-endian.
[[nodiscard]] inline std::array<uint8_t, 16> weightFileHeader(std::string_view magic, uint32_t layer,
                                                              uint32_t type) {
  if (magic.size() != 8) throw std::invalid_argument("a weight file magic is eight bytes");
  std::array<uint8_t, 16> header{};
  std::memcpy(header.data(), magic.data(), 8);
  std::memcpy(header.data() + 8, &layer, 4);
  std::memcpy(header.data() + 12, &type, 4);
  return header;
}

} // namespace splash::model
