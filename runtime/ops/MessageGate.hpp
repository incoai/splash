#pragma once

// Message gates: (1 - tanh(forget g)) x + tanh(gain g) m, where g = down(norm(x), norm(m)), then the norm of the
// projections that read the row. The kernels mix each message m themselves, so that nothing stores it.

#include "metal/CommandGraph.hpp"
#include "metal/abi/MessageGate.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Normalization.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// Float segments: down is [rank][2 hidden], forget and gain are [hidden][rank].
struct MessageGateWeights final {
  QuantizedSegment down;
  QuantizedSegment forget;
  QuantizedSegment gain;
};

// One gate: `input` is the mixed input of x and `message` the state that it reads. The norm is F32, and the output
// bf16 [rows][hidden].
struct MessageGateInput final {
  MessageGateWeights weights;
  NormWeights norm;
  uint32_t input = 0;
  uint32_t message = 0;
  metal::MetalBuffer output;
};

// `matrix` runs on the neural accelerators; `splits` workers share the down projection's inputs, and `slices`
// threadgroups a tile's columns. Slices never change a result, but the kernel set and the splits can.
struct MessageGatePlan final {
  bool matrix = false;
  uint32_t splits = 1;
  uint32_t slices = 1;
  [[nodiscard]] bool operator==(const MessageGatePlan &) const = default;
};

// Bytes of the splits' sums, the slices' gated values and squares, and their counters.
struct MessageGateScratchBytes final {
  uint64_t sums = 0;
  uint64_t gated = 0;
  uint64_t squares = 0;
  uint64_t counters = 0;
};
// x is fp32 rows of `inputs` mixed inputs, states bf16 planes planeRows rows apart, and rows the MessageGateRow
// scalars of the mixes. The counters must be zero before a call, which leaves them so.
struct MessageGateBuffers final {
  metal::MetalBuffer x;
  uint32_t inputs = 1;
  metal::MetalBuffer states;
  uint32_t planeRows = 0;
  metal::MetalBuffer rows;
  metal::MetalBuffer sums;
  metal::MetalBuffer gated;
  metal::MetalBuffer squares;
  metal::MetalBuffer counters;
};

struct MessageGate final {
  // A layer's q, k and v inputs.
  static constexpr uint32_t kMaximumGates = MESSAGE_GATE_MAXIMUM_GATES;
  static constexpr uint32_t kTileRows = 16;
  // Sliced tiles, and more than kWideSplits splits, run only for up to kSlicedRows rows, which bounds their scratch.
  static constexpr uint32_t kSlicedTileRows = 8;
  static constexpr uint32_t kSlicedRows = 512;
  static constexpr uint32_t kWideSplits = 8;
  [[nodiscard]] static MessageGatePlan plan(const KernelCalibration &calibration, uint32_t formatId, uint32_t gates,
                                            uint32_t rows) noexcept;
  // Enough for any plan of calls up to this size.
  [[nodiscard]] static MessageGateScratchBytes scratchBytes(uint32_t gates, uint32_t hidden, uint32_t rows) noexcept;
  // Throws for a call that the kernels do not take.
  static void add(metal::CommandGraph &graph, const MessageGateBuffers &buffers,
                  std::span<const MessageGateInput> gates, uint32_t hidden, uint32_t rows,
                  const MessageGatePlan &plan);
  // Throws, saying why, for weights that the kernels do not take.
  static void requireWeights(std::span<const MessageGateWeights> gates, uint32_t hidden);
};

} // namespace splash::ops
