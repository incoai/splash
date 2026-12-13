#pragma once

#include "model/Model.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace splash::model {

// Text advances all three M-RoPE axes together. Each image occupies a single
// frame, then text resumes beyond the longer side of its merged patch grid.
inline std::array<uint32_t, 3> imageRopePosition(const auto &images, uint64_t logical) {
  int64_t delta = 0;
  for (const auto &image : images) {
    const ImageSpan &span = image.span;
    if (logical < span.offset)
      break;
    const uint32_t mergedHeight = span.gridHeight / 2;
    const uint32_t mergedWidth = span.gridWidth / 2;
    const uint32_t start = static_cast<uint32_t>(static_cast<int64_t>(span.offset) + delta);
    if (logical < span.end()) {
      const uint32_t local = static_cast<uint32_t>(logical - span.offset);
      return {start, start + local / mergedWidth, start + local % mergedWidth};
    }
    delta += static_cast<int64_t>(std::max(mergedHeight, mergedWidth)) - static_cast<int64_t>(span.tokens);
  }
  const uint32_t position = static_cast<uint32_t>(static_cast<int64_t>(logical) + delta);
  return {position, position, position};
}

} // namespace splash::model
