#pragma once

#include <arm_acle.h>
#if defined(__ARM_FEATURE_CRC32) && defined(__ARM_FEATURE_CRYPTO) && defined(__ARM_NEON)
#define SPLASH_CRC32C_PMULL 1
#include <arm_neon.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace splash::model {
namespace detail {

#if defined(SPLASH_CRC32C_PMULL)
// Shift a reflected CRC-32C state forward by N zero bytes using K_N = x^(8*N - 33) mod P(x).
[[nodiscard]] inline uint32_t crc32cShift(uint32_t state, uint64_t kShift) noexcept {
  const poly128_t prod = vmull_p64(static_cast<poly64_t>(state), static_cast<poly64_t>(kShift));
  return __crc32cd(0u, static_cast<uint64_t>(prod));
}

template <size_t kStripeBytes, uint64_t kShift1, uint64_t kShift2>
inline void crc32cParallel3Way(const std::byte *&data, size_t &size, uint32_t &state) noexcept {
  constexpr size_t kBlockBytes = kStripeBytes * 3;
  while (size >= kBlockBytes) {
    uint32_t c0 = state;
    uint32_t c1 = 0u;
    uint32_t c2 = 0u;
    const std::byte *p0 = data;
    const std::byte *p1 = data + kStripeBytes;
    const std::byte *p2 = data + kStripeBytes * 2;
    for (size_t offset = 0; offset < kStripeBytes; offset += sizeof(uint64_t)) {
      uint64_t w0, w1, w2;
      std::memcpy(&w0, p0 + offset, sizeof(w0));
      std::memcpy(&w1, p1 + offset, sizeof(w1));
      std::memcpy(&w2, p2 + offset, sizeof(w2));
      c0 = __crc32cd(c0, w0);
      c1 = __crc32cd(c1, w1);
      c2 = __crc32cd(c2, w2);
    }
    state = crc32cShift(c0, kShift2) ^ crc32cShift(c1, kShift1) ^ c2;
    data += kBlockBytes;
    size -= kBlockBytes;
  }
}
#endif

} // namespace detail

// CRC-32C (Castagnoli); crc32c(b, crc32c(a)) is the CRC of a followed by b.
[[nodiscard]] inline uint32_t crc32c(std::span<const std::byte> bytes,
                                     uint32_t crc = 0) noexcept {
  uint32_t state = ~crc;
  const std::byte *data = bytes.data();
  size_t size = bytes.size();
#if defined(SPLASH_CRC32C_PMULL)
  // 3-way hardware CRC32C striping with exact GF(2) PMULL block folding (x^(8*N - 33) mod 0x82F63B78).
  detail::crc32cParallel3Way<1024, 0x170076faULL, 0xa51b6135ULL>(data, size, state);
  detail::crc32cParallel3Way<128, 0x0d3b6092ULL, 0xb9e02b86ULL>(data, size, state);
#endif
  for (; size >= sizeof(uint64_t); data += sizeof(uint64_t), size -= sizeof(uint64_t)) {
    uint64_t word;
    std::memcpy(&word, data, sizeof(word));
    state = __crc32cd(state, word);
  }
  for (; size; ++data, --size)
    state = __crc32cb(state, static_cast<uint8_t>(*data));
  return ~state;
}

} // namespace splash::model

#undef SPLASH_CRC32C_PMULL
