#pragma once

#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace splash::ops {

// The bytes from a buffer's start past the last element of `rows` rows that start `stride` elements apart.
[[nodiscard]] constexpr uint64_t rowBytes(uint64_t rows, uint64_t stride, uint64_t width,
                                          uint64_t elementBytes) noexcept {
  return rows && width ? ((rows - 1) * stride + width) * elementBytes : 0;
}

// A buffer the dispatch does not touch needs no bytes and may be absent.
inline void requireBytes(const metal::MetalBuffer &buffer, uint64_t bytes, std::string_view what) {
  if (buffer.sizeBytes() < bytes)
    throw std::invalid_argument(std::string(what) + " buffer holds " + std::to_string(buffer.sizeBytes()) +
                                " bytes, needs " + std::to_string(bytes));
}

} // namespace splash::ops
