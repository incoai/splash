#pragma once

#include "engine/MemoryPlan.hpp"

#include <stdexcept>
#include <utility>

namespace splash::test {

// Synthetic nonzero allocations for planner/status tests. Production obtains
// these values from the loaded model and plannedRuntimeMemory().
[[nodiscard]] inline engine::ModelMemoryFootprint
modelMemoryFootprint(uint64_t targetWeightsBytes,
                     uint64_t draftWeightsBytes,
                     uint64_t visionWeightsBytes) {
  // Qwen3.8-27B's cached state: its cached cell's int8 codes and its window.
  return {.targetWeightsBytes = targetWeightsBytes,
          .draftWeightsBytes = draftWeightsBytes,
          .visionWeightsBytes = visionWeightsBytes,
          .runtime = {350'224'384, 734'396'416, 160'669'696},
          .restoreStateBytes = 43'253'760 + 5'898'240};
}

[[nodiscard]] inline engine::ModelMemoryProfile
modelMemoryProfile(uint64_t targetWeightsBytes,
                   uint64_t draftWeightsBytes,
                   uint64_t visionWeightsBytes) {
  // Qwen3.8-27B's native window.
  return {"Qwen3.8-27B", 262'144,
          kv::Layout{16, 4, 256},
          modelMemoryFootprint(targetWeightsBytes, draftWeightsBytes,
                               visionWeightsBytes)};
}

// A block-sparse target's KV, Qwen3.8-Flash-Next's: 12 attention layers of 2
// KV heads of 256 in int8, a 128-wide block index and token-major values, read
// by the blocks the index selects, so its pages can spill
// (kv::Layout::spillable); each of a lane's up to 16 verify rows attends at
// most 512 blocks of 4 tokens, and rows with up to 2,048 tokens of history
// read their page table.
[[nodiscard]] constexpr kv::Layout sparseKvLayout() noexcept {
  return {12, 2, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks};
}
[[nodiscard]] constexpr model::SparseKvShape sparseKvShape() noexcept {
  return {.blockTokens = 4,
          .selectedBlocks = 512,
          .verifyRows = model::ExecutionLimits::targetVerifyRows,
          .denseHistoryTokens = 2048};
}
static_assert(sparseKvLayout().spillable());

// The plan for a profile the test expects to fit; throws with the planner's
// verdict otherwise.
[[nodiscard]] inline engine::EngineMemoryPlan
requireMemoryPlan(const DeviceCapabilities &device,
                  const engine::ModelMemoryProfile &model,
                  uint64_t maximumMemoryBytes = 0) {
  engine::EngineMemoryPlanResult result =
      engine::evaluateEngineMemoryPlan(device, model, maximumMemoryBytes);
  if (!result.plan)
    throw std::runtime_error(result.status.describe());
  return std::move(*result.plan);
}

} // namespace splash::test
