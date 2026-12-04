#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

// Rows of `stride` bf16 values from row `row` of a buffer, of which a copy
// reads or writes the values from `column` on.
struct RowRegion final {
  uint32_t row = 0;
  uint32_t stride = 0;
  uint32_t column = 0;
};

// Copies rows of bf16 values between two row regions: a finished prompt's
// last prefill row into the head's input, a capture layer's output into its
// slot of the draft's captured target hidden rows, and an image's embedding
// rows over its placeholder rows of a prefill chunk's hidden rows.
class RowCopy final {
public:
  // Copies `rows` rows of `width` values from `source` at `from` to
  // `destination` at `to`.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width);
  // 将分组主序 bf16 缓冲 [groups][groupRowStride][groupWidth] 的前 rows 行
  // 单次拼装为行主序 [rows][groups * groupWidth]（替代多组串行 RowCopy）。
  static void addJoinGroups(metal::CommandGraph &graph, metal::MetalBuffer source,
                            metal::MetalBuffer destination, uint32_t groups,
                            uint32_t rows, uint32_t groupRowStride,
                            uint32_t groupWidth);
};

} // namespace splash::ops
