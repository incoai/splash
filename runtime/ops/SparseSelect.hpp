#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/SparseSelect.h"

#include <cstdint>

namespace splash::ops {

// Token-level sparse attention. Each row has at least top_k causal keys.
// Scores are fp32, positions are uint32 in ascending cache order. Equal
// scores prefer the earlier key.
class SparseSelect final {
public:
  static void add(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                  uint32_t rows, SparseSelectParams params);
};

} // namespace splash::ops
