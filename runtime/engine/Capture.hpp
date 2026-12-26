#pragma once

#include <cstdint>

namespace splash::engine {

// A state boundary a command captures, or the one a prefill command ends at.
struct LaneCapture final {
  uint32_t tokens = 0;
  // Room for its buffers came from reclaiming cached memory.
  bool recycled = false;
  // Its buffers were refused: the state is taken from the lane after the command instead of captured.
  bool fromLane = false;
};

} // namespace splash::engine
