#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/GDN.hpp"

#include <cstdint>
#include <span>
#include <string_view>

namespace splash::ops {

// A Mamba-2 mixer's geometry (kernels/shared/mamba2.metal): `heads` heads of
// `headDimension` state rows over `stateDimension` state columns shared by
// `groups` groups. In-projection rows are z | x B C | dt; x B C go through
// the 4-tap causal convolution with bias and SiLU.
struct Mamba2Shape final {
  uint32_t groups = 0;
  uint32_t heads = 0;
  uint32_t headDimension = 0;
  uint32_t stateDimension = 0;

  [[nodiscard]] constexpr uint32_t innerSize() const noexcept { return heads * headDimension; }
  [[nodiscard]] constexpr uint32_t convolutionDimension() const noexcept {
    return innerSize() + 2 * groups * stateDimension;
  }
  [[nodiscard]] constexpr uint32_t packedWidth() const noexcept {
    return innerSize() + convolutionDimension() + heads;
  }
  [[nodiscard]] constexpr uint32_t bxWidth() const noexcept { return groups * stateDimension + innerSize(); }
  [[nodiscard]] constexpr uint32_t normWidth() const noexcept { return groups ? innerSize() / groups : 0; }
  [[nodiscard]] std::string_view compiledSuffix() const noexcept;
  bool operator==(const Mamba2Shape &) const = default;
};

[[nodiscard]] uint64_t mamba2TapeLayerBytes(const Mamba2Shape &shape);

// A layer's F32 mixer parameters: 4-tap conv weights [conv_dim, 4], conv bias
// [conv_dim], A = -exp(A_log) [heads], dt_bias [heads], D [heads], and grouped
// RMSNorm weights [inner_size].
struct Mamba2Weights final {
  metal::MetalBuffer convolution;
  metal::MetalBuffer convolutionBias;
  metal::MetalBuffer a;
  metal::MetalBuffer dtBias;
  metal::MetalBuffer d;
  metal::MetalBuffer norm;
};

struct Mamba2PrefillStates final {
  metal::MetalBuffer convolutionIn;
  metal::MetalBuffer recurrentIn;
  metal::MetalBuffer convolutionOut;
  metal::MetalBuffer recurrentOut;
};

class Mamba2 final {
public:
  // Prefill scan over `tokens` consecutive rows starting at `rowBegin` of
  // `packed`, advancing `(convolutionIn, recurrentIn)` -> `(convolutionOut,
  // recurrentOut)` and writing gated FP32 outputs to `y`.
  static void addPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &packed, const Mamba2Weights &weights,
                         const Mamba2PrefillStates &states, const metal::MetalBuffer &y, uint32_t rowBegin,
                         uint32_t tokens, const Mamba2Shape &shape);

  // Batched decode step over `lanes` lanes: folds each lane's pending accepted
  // path from its `pendingTape` into `stateOut`, runs the lane's active rows
  // in `laneRows`, records them into `stepTape`, and writes gated FP32 outputs
  // to `y`.
  static void addDecode(metal::CommandGraph &graph, const metal::MetalBuffer &packed, const Mamba2Weights &weights,
                        std::span<const metal::MetalBuffer> stateIn, std::span<const metal::MetalBuffer> stateOut,
                        const metal::MetalBuffer &tape, std::span<const uint64_t> pendingTape,
                        std::span<const uint64_t> stepTape, std::span<const uint32_t> pendingPath,
                        const metal::MetalBuffer &y, const metal::MetalBuffer &laneRows, uint32_t totalRows,
                        uint32_t layer, const GdnStateStrides &strides, const Mamba2Shape &shape);

  // Folds the first `rows` rows of a lane's step tape across `layers` Mamba-2
  // layers from `stateIn` into `stateOut` (cached cell, exact FP32).
  static void addFold(metal::CommandGraph &graph, const metal::MetalBuffer &stateIn, const metal::MetalBuffer &tape,
                      const metal::MetalBuffer &stateOut, uint64_t stepTape, uint32_t rows, uint32_t layers,
                      const GdnStateStrides &strides, const Mamba2Shape &shape);

  // Grouped RMSNorm over `rows` gated FP32 rows of `y` into bf16 `hidden`.
  static void addGroupNorm(metal::CommandGraph &graph, const metal::MetalBuffer &y, const metal::MetalBuffer &norm,
                           const metal::MetalBuffer &hidden, uint32_t rows, float epsilon, const Mamba2Shape &shape);
};

} // namespace splash::ops
