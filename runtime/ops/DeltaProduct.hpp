#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/DeltaProduct.h"

#include <array>
#include <cstdint>
#include <span>

namespace splash::ops {

struct DeltaProductWeights final {
  std::array<metal::MetalBuffer, 3> convolution;
  metal::MetalBuffer logA, bias, norm;
};

struct DeltaProductState final {
  std::array<metal::MetalBuffer, 3> history;
  metal::MetalBuffer memory;
  uint32_t slot = 0;
};

struct DeltaProductBuffers final {
  metal::MetalBuffer packed; // Optional [rows][GDP_PACKED_WIDTH] input projection buffer.
  std::array<metal::MetalBuffer, 3> projected;
  std::array<metal::MetalBuffer, 3> convolved;
  metal::MetalBuffer strength, decay, gate, recurrent, output;
};

struct DeltaBatchLane final {
  DeltaProductState *state = nullptr;
  uint32_t rowOffset = 0;
  uint32_t rows = 0;
  bool capture = false;
};

// A token applies one decay and three rank-one state updates per head.
// Projections and history are bf16. Convolved rows and state are fp32.
class DeltaProduct final {
public:
  static constexpr std::array<uint32_t, 3> widths{GDP_Q, GDP_K, GDP_V};
  static constexpr uint64_t stateBytes = GDP_OUTPUT * GDP_KEY * sizeof(float);
  static void add(metal::CommandGraph &graph, const DeltaProductWeights &weights, DeltaProductState &state,
                  const DeltaProductBuffers &buffers, uint32_t rows, bool capture = false);
  // Batched short-row (rows <= 8 per lane) packed GDP across up to 8 lanes in
  // 2 dispatches total (delta_conv_carry_qkv_batch + delta_product_gate_batch).
  static void addBatch(metal::CommandGraph &graph, const DeltaProductWeights &weights,
                       std::span<const DeltaBatchLane> lanes, const DeltaProductBuffers &buffers, uint32_t totalRows);
  // A verified prefix selects its final row's snapshot slot without copying.
  static void commit(DeltaProductState &state, uint32_t acceptedRows);
};

} // namespace splash::ops
