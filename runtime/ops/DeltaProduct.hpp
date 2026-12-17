#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/DeltaProduct.h"

#include <array>
#include <cstdint>

namespace splash::ops {

struct DeltaProductWeights final {
  std::array<metal::MetalBuffer, 3> convolution;
  metal::MetalBuffer logA, bias, norm;
};

struct DeltaProductState final {
  std::array<metal::MetalBuffer, 3> history;
  metal::MetalBuffer memory;
};

struct DeltaProductBuffers final {
  std::array<metal::MetalBuffer, 3> projected;
  std::array<metal::MetalBuffer, 3> convolved;
  metal::MetalBuffer strength, decay, gate, recurrent, output;
};

// A token applies one decay and three rank-one state updates per head.
// Projections and history are bf16. Convolved rows and state are fp32.
class DeltaProduct final {
public:
  static constexpr std::array<uint32_t, 3> widths{GDP_Q, GDP_K, GDP_V};
  static constexpr uint64_t stateBytes = GDP_OUTPUT * GDP_KEY * sizeof(float);
  static void add(metal::CommandGraph &graph, const DeltaProductWeights &weights, const DeltaProductState &state,
                  const DeltaProductBuffers &buffers, uint32_t rows, bool capture = false);
  // A verified prefix keeps its final row's state, dropping the suffix.
  static void commit(const DeltaProductState &state, uint32_t acceptedRows);
};

} // namespace splash::ops
