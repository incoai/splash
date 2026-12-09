#pragma once

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#elif defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace splash::model {

// CRC-32C (Castagnoli), which a persistent slot file keeps for each slot's
// payload and record. A running value continues across calls:
// crc32c(b, crc32c(a)) is the CRC of a followed by b.
#if defined(__ARM_FEATURE_CRC32) || defined(__SSE4_2__)
[[nodiscard]] inline uint32_t crc32c(std::span<const std::byte> bytes,
                                     uint32_t crc = 0) noexcept {
  uint32_t state = ~crc;
  const std::byte *data = bytes.data();
  size_t size = bytes.size();
  for (; size >= sizeof(uint64_t); data += sizeof(uint64_t), size -= sizeof(uint64_t)) {
    uint64_t word;
    std::memcpy(&word, data, sizeof(word));
#if defined(__ARM_FEATURE_CRC32)
    state = __crc32cd(state, word);
#else
    state = static_cast<uint32_t>(_mm_crc32_u64(state, word));
#endif
  }
  for (; size; ++data, --size)
#if defined(__ARM_FEATURE_CRC32)
    state = __crc32cb(state, static_cast<uint8_t>(*data));
#else
    state = _mm_crc32_u8(state, static_cast<uint8_t>(*data));
#endif
  return ~state;
}
#else
namespace detail {
// The CRC-32C polynomial, reflected, one entry per byte value.
inline constexpr uint32_t kTable[256] = [] {
  uint32_t table[256]{};
  for (uint32_t value = 0; value < 256; ++value) {
    uint32_t crc = value;
    for (int bit = 0; bit < 8; ++bit)
      crc = crc & 1 ? (crc >> 1) ^ 0x82F63B78u : crc >> 1;
    table[value] = crc;
  }
  return table;
}();
} // namespace detail

[[nodiscard]] inline uint32_t crc32c(std::span<const std::byte> bytes,
                                     uint32_t crc = 0) noexcept {
  uint32_t state = ~crc;
  for (std::byte each : bytes)
    state = detail::kTable[(state ^ static_cast<uint8_t>(each)) & 0xff] ^ (state >> 8);
  return ~state;
}
#endif

} // namespace splash::model
