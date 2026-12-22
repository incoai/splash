#pragma once

// GLP control vector: after a decoder layer's writes are all in its streams,
// each row of the residual stream loses the component of that layer's unit
// direction d (metal kernel glp_project):
//
//   h <- h - alpha (h . d) d
//
// over `width` fp32 values a row (hc_count streams concatenated,
// hc_count x hidden_size wide).

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

class GlpProject final {
public:
  // `streams` holds `rows` rows of `width` fp32 values; `direction` holds the
  // layer's unit direction, `width` fp32 values.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer direction,
                  float alpha, uint32_t rows, uint32_t width);
};

} // namespace splash::ops
