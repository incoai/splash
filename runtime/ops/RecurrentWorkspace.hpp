#pragma once

#include <cstdint>

namespace splash::ops {

// The bytes a recurrent layer's operator needs of a prompt chunk's or decode step's scratch for its rows.
struct RecurrentWorkspace final {
  uint64_t packed = 0;
  uint64_t keyBlocks = 0;
  uint64_t solutions = 0;
  uint64_t decay = 0;
  uint64_t beta = 0;
  uint64_t outputs = 0;
  uint64_t hidden = 0;
};

} // namespace splash::ops
