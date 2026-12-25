#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

// Rows of `stride` values of `element` (bf16, or fp32: a residual stream held
// in fp32) from row `row` of a buffer, of which a copy reads or writes the
// values from `column` on.
struct RowRegion final {
  uint32_t row = 0;
  uint32_t stride = 0;
  uint32_t column = 0;
  FloatOutput element = FloatOutput::BFloat16;
};

// Copies rows of values between two row regions, converting them where their
// elements differ (each value rounded once into bf16): a finished prompt's
// last prefill row into the head's input, a capture layer's output into its
// slot of the draft's captured target hidden rows, a draft step's proposal
// rows, packed, out of its blocks for the vocabulary head, and an image's
// embedding rows over its placeholder rows of a prefill chunk's hidden rows.
class RowCopy final {
public:
  // Copies `rows` rows of `width` values from `source` at `from` to
  // `destination` at `to`.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width);
};

} // namespace splash::ops
