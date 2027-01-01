#pragma once

// The records of the decode kernels that have their shapes in their code
// (metal/abi/FixedShapes.h). Their dispatches
// bind no parameter block, which their threads would wait for at the start.
// What may not be in the code they read from a record in memory, beside their
// first loads.

#include "metal/MetalBackend.hpp"
#include "metal/abi/FixedShapes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace splash::ops {

// A decode step's records. They hold numbers of the model and of its layers, never of a step: a record is written when
// its numbers are first asked for and not changed again until clear(), so that the commands on their way keep theirs.
class FixedShapes final {
public:
  using Words = std::array<uint32_t, FIXED_SHAPES_WORDS>;
  // The model needs six: the attention's of each KV source, the streams' and the routing's.
  static constexpr uint32_t kRecords = 32;
  static constexpr uint64_t kRecordBytes = sizeof(Words) * FIXED_SHAPES_COPIES;
  static constexpr uint64_t kBytes = kRecords * kRecordBytes;

  // Takes the first kBytes of `memory`, which the CPU writes and nothing else.
  FixedShapes(metal::MetalBackend &backend, const metal::MetalBuffer &memory) {
    if (memory.sizeBytes() < kBytes ||
        !memory.contents()) throw std::invalid_argument("invalid memory of fixed records");
    for (uint32_t i = 0; i < kRecords; ++i) memory_[i] = backend.view(memory, i * kRecordBytes, kRecordBytes);
  }

  // Forgets every record, once the memory was given back and taken again. No command may be on its way.
  void clear() noexcept { used_ = 0; }

  // The memory that holds `words`, for the kernel to bind. Null once all of it is taken: the caller then runs the
  // kernel that binds its parameters.
  [[nodiscard]] const metal::MetalBuffer *find(const Words &words) {
    const auto end = words_.begin() + used_, found = std::find(words_.begin(), end, words);
    const uint32_t at = static_cast<uint32_t>(found - words_.begin());
    if (found != end) return &memory_[at];
    if (used_ == kRecords) return nullptr;
    auto *copies = static_cast<std::byte *>(memory_[at].contents());
    for (uint32_t i = 0; i < FIXED_SHAPES_COPIES; ++i) std::memcpy(copies + i * sizeof(Words), words.data(),
        sizeof(Words));
    words_[used_++] = words;
    return &memory_[at];
  }

  [[nodiscard]] static uint32_t word(float value) noexcept { return std::bit_cast<uint32_t>(value); }

private:
  std::array<metal::MetalBuffer, kRecords> memory_;
  std::array<Words, kRecords> words_{};
  uint32_t used_ = 0;
};

} // namespace splash::ops
