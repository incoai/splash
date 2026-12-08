#pragma once

#include "ops/VideoToolboxKvCodec.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::kv {

// Fast block-32 symmetric 4-bit KV codec (pure C++ / NEON friendly, zero
// external dependencies). Preserves sparse-attention indexSpans and INT8 scales
// bit-exact while packing K/V elements into 4-bit signed nibbles (17 B/32 elems
// for INT8, 18 B/32 elems for BF16) with IEEE CRC32 integrity verification.
class Q4KvCodec final {
public:
  static constexpr uint32_t kMagic = 0x34514B56u; // "VKQ4"
  static constexpr uint32_t kVersion = 1;
  static constexpr uint32_t kGroupSize = 32;

  explicit Q4KvCodec(Layout layout) noexcept : layout_(layout) {}

  [[nodiscard]] std::vector<std::byte> encodeToWire(const KvBatchInput &input, uint64_t &rawBytesOut) const;
  [[nodiscard]] KvBatchInput decodeFromWire(std::span<const std::byte> wire) const;
  [[nodiscard]] static std::vector<std::vector<std::byte>>
  decodeIndexFromWire(std::span<const std::byte> wire, uint32_t attentionLayers);

private:
  Layout layout_;
};

} // namespace splash::kv
