#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "ops/SealKvPolicy.hpp"

#include <cstdint>
#include <limits>

namespace splash::ops {

// Byte layout for SealKV's sealed interior. One block and head has a shared,
// padded K/V mean record followed by 16 packed token rows. Dense prefix and
// ring storage remain in the ordinary KV pool; this sidecar stores only the
// compressed middle.
struct SealKvStorageLayout final {
  uint32_t attentionLayers = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  uint32_t keyPayloadBits = 0;
  uint32_t valuePayloadBits = 0;
  uint32_t maximumContextTokens = 0;

  static constexpr uint64_t kMeanRecordAlignment = 16;
  static constexpr uint64_t kInvalidOffset = std::numeric_limits<uint64_t>::max();

  [[nodiscard]] constexpr uint32_t sealedCapacityEnd() const noexcept {
    return SealKvPolicy::prefillSealEnd(maximumContextTokens);
  }
  [[nodiscard]] constexpr uint32_t blockCount() const noexcept {
    const uint32_t end = sealedCapacityEnd();
    if (end <= SealKvPolicy::kPrefixTokens) return 0;
    const uint32_t sealedTokens = end - SealKvPolicy::kPrefixTokens;
    return sealedTokens / SealKvPolicy::kBlockTokens;
  }
  [[nodiscard]] constexpr uint64_t keyCodeBytes() const noexcept {
    return uint64_t{headDimension} * keyPayloadBits / 8;
  }
  [[nodiscard]] constexpr uint64_t valueCodeBytes() const noexcept {
    return uint64_t{headDimension} * valuePayloadBits / 8;
  }
  [[nodiscard]] constexpr uint64_t meanRecordBytes() const noexcept {
    const uint64_t raw = headDimension + 4; // BF16 scales plus two INT4 mean vectors.
    return (raw + kMeanRecordAlignment - 1) / kMeanRecordAlignment * kMeanRecordAlignment;
  }
  [[nodiscard]] constexpr uint64_t tokenRecordBytes() const noexcept {
    return keyCodeBytes() + valueCodeBytes() + 2 * sizeof(uint16_t);
  }
  [[nodiscard]] constexpr uint64_t blockBytes() const noexcept {
    return meanRecordBytes() + SealKvPolicy::kBlockTokens * tokenRecordBytes();
  }
  [[nodiscard]] static constexpr uint64_t multiply(uint64_t left, uint64_t right) noexcept {
    return right && left > std::numeric_limits<uint64_t>::max() / right ? kInvalidOffset : left * right;
  }
  [[nodiscard]] constexpr uint64_t headBytes() const noexcept { return multiply(blockCount(), blockBytes()); }
  [[nodiscard]] constexpr uint64_t layerBytes() const noexcept { return multiply(kvHeads, headBytes()); }
  [[nodiscard]] constexpr uint64_t totalBytes() const noexcept { return multiply(attentionLayers, layerBytes()); }

  [[nodiscard]] constexpr bool valid() const noexcept {
    return attentionLayers && attentionLayers <= 256 && kvHeads && kvHeads <= 32 &&
           (headDimension == 64 || headDimension == 128 || headDimension == 256) &&
           (keyPayloadBits == 2 || keyPayloadBits == 4) &&
           (valuePayloadBits == 2 || valuePayloadBits == 4) && maximumContextTokens > SealKvPolicy::kPrefixTokens &&
           maximumContextTokens <= SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS &&
           blockCount() && totalBytes() != kInvalidOffset;
  }

  [[nodiscard]] constexpr uint64_t blockOffset(uint32_t layer, uint32_t head,
                                               uint32_t absolutePosition) const noexcept {
    if (!valid() || layer >= attentionLayers || head >= kvHeads ||
        absolutePosition < SealKvPolicy::kPrefixTokens || absolutePosition >= sealedCapacityEnd())
      return kInvalidOffset;
    const uint64_t block = (absolutePosition - SealKvPolicy::kPrefixTokens) / SealKvPolicy::kBlockTokens;
    return (uint64_t{layer} * kvHeads + head) * headBytes() + block * blockBytes();
  }

  [[nodiscard]] constexpr uint64_t meanKeyScaleOffset(uint32_t layer, uint32_t head,
                                                      uint32_t position) const noexcept {
    const uint64_t base = blockOffset(layer, head, position);
    return base;
  }
  [[nodiscard]] constexpr uint64_t meanKeyCodesOffset(uint32_t layer, uint32_t head,
                                                      uint32_t position) const noexcept {
    const uint64_t base = blockOffset(layer, head, position);
    return base == kInvalidOffset ? base : base + sizeof(uint16_t);
  }
  [[nodiscard]] constexpr uint64_t meanValueScaleOffset(uint32_t layer, uint32_t head,
                                                        uint32_t position) const noexcept {
    const uint64_t base = blockOffset(layer, head, position);
    return base == kInvalidOffset ? base : base + sizeof(uint16_t) + headDimension / 2;
  }
  [[nodiscard]] constexpr uint64_t meanValueCodesOffset(uint32_t layer, uint32_t head,
                                                       uint32_t position) const noexcept {
    const uint64_t base = blockOffset(layer, head, position);
    return base == kInvalidOffset ? base : base + 2 * sizeof(uint16_t) + headDimension / 2;
  }
  [[nodiscard]] constexpr uint64_t tokenOffset(uint32_t layer, uint32_t head,
                                               uint32_t position) const noexcept {
    const uint64_t base = blockOffset(layer, head, position);
    if (base == kInvalidOffset) return base;
    const uint64_t token = (position - SealKvPolicy::kPrefixTokens) % SealKvPolicy::kBlockTokens;
    return base + meanRecordBytes() + token * tokenRecordBytes();
  }
  [[nodiscard]] constexpr uint64_t keyCodesOffset(uint32_t layer, uint32_t head,
                                                  uint32_t position) const noexcept {
    return tokenOffset(layer, head, position);
  }
  [[nodiscard]] constexpr uint64_t valueCodesOffset(uint32_t layer, uint32_t head,
                                                    uint32_t position) const noexcept {
    const uint64_t base = tokenOffset(layer, head, position);
    return base == kInvalidOffset ? base : base + keyCodeBytes();
  }
  [[nodiscard]] constexpr uint64_t keyScaleOffset(uint32_t layer, uint32_t head,
                                                  uint32_t position) const noexcept {
    const uint64_t base = tokenOffset(layer, head, position);
    return base == kInvalidOffset ? base : base + keyCodeBytes() + valueCodeBytes();
  }
  [[nodiscard]] constexpr uint64_t valueScaleOffset(uint32_t layer, uint32_t head,
                                                    uint32_t position) const noexcept {
    const uint64_t base = keyScaleOffset(layer, head, position);
    return base == kInvalidOffset ? base : base + sizeof(uint16_t);
  }
};

} // namespace splash::ops
