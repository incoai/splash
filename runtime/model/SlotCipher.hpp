#pragma once

#include <CommonCrypto/CommonCryptor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>

namespace splash::model {

using SlotKey = std::array<std::byte, kCCKeySizeAES256>;
// No two writes under one key may share a nonce, so each draws its own.
using SlotNonce = std::array<std::byte, 12>;

template <class Bytes> [[nodiscard]] Bytes randomBytes() noexcept {
  Bytes bytes;
  ::arc4random_buf(bytes.data(), bytes.size());
  return bytes;
}

// AES-256 in counter mode, which enciphers and deciphers alike and each part by itself: `from` starts `offset` bytes, a
// multiple of 16, into what the nonce was drawn for. `to` may be `from`. False only without memory.
[[nodiscard]] inline bool applyCipher(const SlotKey &key, const SlotNonce &nonce, uint64_t offset,
                                      std::span<const std::byte> from, std::byte *to) noexcept {
  std::array<std::byte, kCCBlockSizeAES128> counter;
  const uint32_t block = __builtin_bswap32(static_cast<uint32_t>(offset / counter.size()));
  std::memcpy(counter.data(), nonce.data(), nonce.size());
  std::memcpy(counter.data() + nonce.size(), &block, sizeof(block));
  CCCryptorRef cryptor = nullptr;
  if (CCCryptorCreateWithMode(kCCEncrypt, kCCModeCTR, kCCAlgorithmAES, ccNoPadding, counter.data(), key.data(),
                              key.size(), nullptr, 0, 0, kCCModeOptionCTR_BE, &cryptor) != kCCSuccess)
    return false;
  size_t moved = 0;
  const bool applied =
      CCCryptorUpdate(cryptor, from.data(), from.size(), to, from.size(), &moved) == kCCSuccess && moved == from.size();
  CCCryptorRelease(cryptor);
  return applied;
}

} // namespace splash::model
