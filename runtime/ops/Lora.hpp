#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Linear.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

struct MoeBuffers;
class MoePlan;

namespace lora {

// The rows of a tile of the kernel that adds B t (lora_tile): it reads the
// rows t of whole tiles.
inline constexpr uint32_t kTileRows = 32;
// The bytes of the rows t of `rows` rows of `values` values.
[[nodiscard]] constexpr uint64_t rowsBytes(uint64_t rows, uint32_t values) noexcept {
  return (rows + kTileRows - 1) / kTileRows * kTileRows * values * sizeof(uint16_t);
}

// Apply B(Ax) to the base projection's FP32 sums, then run the requested
// epilogue. The FP32 vocabulary head may use its destination for sums.
void addUpdate(metal::CommandGraph &graph, const Linear &linear, const LinearBuffers &buffers, const Projection &p,
               const LinearPlan &plan, metal::MetalBuffer sums, bool decode);

// Scatter the adapted shared expert's output to its route before the normal combine.
void replaceSharedOutput(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan);

} // namespace lora
} // namespace splash::ops
