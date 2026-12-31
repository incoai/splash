#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

struct MoeBuffers;
class MoePlan;

namespace lora {

// The lora_tile kernel reads the rows of whole tiles.
inline constexpr uint32_t kTileRows = 32;
inline constexpr uint32_t kShortFinishRows = 16;
inline constexpr uint32_t kSmallStepRows = 128;
[[nodiscard]] constexpr uint64_t rowsBytes(uint64_t rows, uint32_t values) noexcept {
  return (rows + kTileRows - 1) / kTileRows * kTileRows * values * sizeof(uint16_t);
}

// Make one owner's indices from the verify selector's GPU-produced lane
// ranges. Returns the number of slots, including any trailing padding.
[[nodiscard]] uint32_t addVerifyOwnerRows(metal::CommandGraph &graph, const metal::MetalBuffer &layout,
                                          const StepRows &step, uint64_t laneMask,
                                          const metal::MetalBuffer &indices);

// Prepare FP32 magnitude / ||W + BA|| per output row. A and B are packed
// BF16 by default, or F32 according to floatFactors, with scale
// already folded into the factors. Supports F32/BF16/native GGUF rows and
// GGUF planes; Trellis is not supported.
void addDoraRatios(metal::CommandGraph &graph, const QuantizedSegment &base, const metal::MetalBuffer &a,
                   const metal::MetalBuffer &b, const metal::MetalBuffer &magnitude,
                   const metal::MetalBuffer &ratios, uint32_t rank, uint32_t slot,
                   const InputRotation &rotation = {}, float baseScale = 1.0f, uint32_t floatFactors = 0);

// Finish the base projection's FP32 sums once per row, after its owner's
// correction, if any. The FP32 vocabulary head can use its destination.
void addUpdates(metal::CommandGraph &graph, const Linear &linear, const LinearBuffers &buffers, const Projection &p,
                const LinearPlan &plan, metal::MetalBuffer sums, bool decode,
                std::span<const LinearLoraRows> owners);

// Project each owner's gathered rows through its head and scatter FP32 logits.
void addOwnedHead(metal::CommandGraph &graph, const metal::MetalBackend &backend, const Linear &linear,
                  const Projection &head, const LinearBuffers &buffers, uint32_t rows,
                  std::span<const LinearLoraRows> owners, LogitFinishValues finish);

// Scatter the adapted shared expert's output to its route before the normal combine.
void replaceSharedOutput(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan,
                         std::span<const LinearLoraRows> owners = {});

} // namespace lora
} // namespace splash::ops
