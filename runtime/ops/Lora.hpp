#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Linear.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

struct MoeBuffers;
class MoePlan;

namespace lora {

// The largest row tile of the kernel that adds B t (lora_tile): rows t are
// padded to whole tiles of this height so every tile height reads in bounds.
inline constexpr uint32_t kTileRows = 32;
// The row tile height of lora_tile for `rows` rows (8, 16, or 32).
[[nodiscard]] constexpr uint32_t tileRows(uint32_t rows) noexcept {
  return rows <= 8 ? 8 : rows <= 16 ? 16 : kTileRows;
}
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
