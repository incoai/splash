#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>

// Private runtime format for the Muse GGUF input table only. It is never a
// GGUF tensor type on disk. The output projection keeps its own representation.
namespace splash::muse_table {
inline constexpr uint32_t descriptor = 0x4d423303;
inline constexpr uint32_t rows = 202048, width = 6656, tilesPerRow = width / 256;
inline constexpr uint32_t tiles = rows * tilesPerRow;
inline constexpr uint64_t raw = uint64_t{rows} * width * 2;
inline constexpr uint32_t tileBytes = 352; // 256 low bytes + 32 lanes x 3 tag bytes
inline constexpr uint32_t exceptions = 16 + tiles * (4 + tileBytes);
// 1,844.95 MiB on GSQ-RCO-IQ3_XXS. A bounded arena keeps planning free of file reads.
inline constexpr uint32_t capacity = 1856u * 1024 * 1024;
static_assert(exceptions < capacity && width % 256 == 0);
inline constexpr std::array<uint8_t, 16> palette{61, 189, 188, 60, 59, 187, 62};
inline constexpr auto codes = [] {
  std::array<uint8_t, 256> table{};
  table.fill(7);
  for (unsigned i = 0; i < 7; ++i) table[palette[i]] = i;
  return table;
}();

inline bool enabled() {
  const char *v = std::getenv("SPLASH_MUSE_BF16_TABLE");
  return v && std::string_view(v) == "1";
}

// Each SIMD lane owns eight values. Outliers follow lane order so a single
// SIMD prefix sum locates them. Caller provides room for up to 256 outliers.
inline unsigned encode(const uint8_t *src, uint8_t *dst, uint8_t *extra) {
  unsigned n = 0;
  for (unsigned lane = 0; lane < 32; ++lane) {
    uint32_t tags = 0;
    for (unsigned k = 0; k < 8; ++k) {
      const unsigned i = lane + k * 32;
      dst[i] = src[2 * i];
      const uint8_t high = src[2 * i + 1], code = codes[high];
      tags |= uint32_t{code} << (k * 3);
      if (code == 7) extra[n++] = high;
    }
    for (unsigned k = 0; k < 3; ++k)
      dst[256 + lane + 32 * k] = static_cast<uint8_t>(tags >> (8 * k));
  }
  return n;
}
} // namespace splash::muse_table
