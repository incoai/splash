#pragma once

#include "engine/KvCache.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace splash::engine {

// What a persistent tier's record keeps with a slot, stored as this host lays it out (little-endian arm64).
struct KvBlockLabel final {
  uint64_t id = 0;
  uint64_t parent = 0;
  uint64_t lastUsed = 0;
  uint64_t identityLo = 0;
  uint64_t identityHi = 0;
  std::array<uint32_t, KvCache::pageTokens> tokens{};
};

struct StateLabel final {
  uint64_t block = 0;
  uint64_t lastUsed = 0;
  uint32_t tokens = 0;
  uint32_t checkpoint = 0;
};

static_assert(std::endian::native == std::endian::little);
static_assert(std::is_trivially_copyable_v<KvBlockLabel> && sizeof(KvBlockLabel) == 168);
static_assert(std::is_trivially_copyable_v<StateLabel> && sizeof(StateLabel) == 24);

template <typename Label>
[[nodiscard]] std::vector<std::byte> encodeLabel(const Label &label) {
  std::vector<std::byte> bytes(sizeof(Label));
  std::memcpy(bytes.data(), &label, sizeof(Label));
  return bytes;
}

template <typename Label>
[[nodiscard]] std::optional<Label> decodeLabel(std::span<const std::byte> bytes) noexcept {
  if (bytes.size() != sizeof(Label))
    return std::nullopt;
  Label label;
  std::memcpy(&label, bytes.data(), sizeof(Label));
  return label;
}

// The serial pairs a copy's two parts, unique across processes; one-part layouts keep the plain label.
struct KvSlotLabel final {
  KvBlockLabel block;
  uint64_t copy = 0;
};

[[nodiscard]] constexpr uint32_t kvSlotLabelBytes(bool parts) noexcept {
  return sizeof(KvBlockLabel) + (parts ? sizeof(uint64_t) : 0);
}

[[nodiscard]] inline std::vector<std::byte> encodeKvSlotLabel(const KvSlotLabel &label, bool parts) {
  std::vector<std::byte> bytes = encodeLabel(label.block);
  if (parts) {
    const std::vector<std::byte> copy = encodeLabel(label.copy);
    bytes.insert(bytes.end(), copy.begin(), copy.end());
  }
  return bytes;
}

[[nodiscard]] inline std::optional<KvSlotLabel> decodeKvSlotLabel(std::span<const std::byte> bytes,
                                                                 bool parts) noexcept {
  if (bytes.size() != kvSlotLabelBytes(parts))
    return std::nullopt;
  KvSlotLabel label{*decodeLabel<KvBlockLabel>(bytes.first(sizeof(KvBlockLabel)))};
  if (parts)
    label.copy = *decodeLabel<uint64_t>(bytes.subspan(sizeof(KvBlockLabel)));
  return label;
}

} // namespace splash::engine
