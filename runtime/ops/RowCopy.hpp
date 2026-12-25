#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

// Rows of `stride` values from row `row` on, of which a copy takes the values from `column` on.
struct RowRegion final {
  uint32_t row = 0;
  uint32_t stride = 0;
  uint32_t column = 0;
  FloatOutput element = FloatOutput::BFloat16;
};

// Copies rows between two regions, rounding each value once where fp32 goes into bf16.
class RowCopy final {
public:
  static void add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width);
};

} // namespace splash::ops
