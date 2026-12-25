#pragma once

// Reads of a tier copy's bytes (model::KvCopy::readAt) on the calling thread.

#include "model/Model.hpp"
#include "ops/KvSlotFormat.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace splash::model {

// Memory aligned for uncached IO, grown to the largest read made into it.
class KvReadBuffer final {
public:
  KvReadBuffer() = default;
  ~KvReadBuffer();
  KvReadBuffer(const KvReadBuffer &) = delete;
  KvReadBuffer &operator=(const KvReadBuffer &) = delete;

  // At least `bytes`; what the buffer held before is gone.
  [[nodiscard]] std::span<std::byte> hold(uint64_t bytes);

private:
  std::span<std::byte> held_;
};

// Valid until the buffer's next read; nothing when the read failed.
[[nodiscard]] std::optional<std::span<const std::byte>> readKvCopy(const KvCopy &copy, kv::SlotRange range,
                                                                   KvReadBuffer &buffer);
// Into the calling thread's own buffer, for reads no larger than a layer's records.
[[nodiscard]] std::optional<std::span<const std::byte>> readKvCopy(const KvCopy &copy, kv::SlotRange range);

} // namespace splash::model
