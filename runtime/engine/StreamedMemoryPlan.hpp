#pragma once

// Sizes the stores of streamed weights before the model loads. EngineMemoryPlan then plans beside them.

#include "engine/MemoryPlan.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace splash::engine {

struct StreamedMemoryInputs final {
  uint64_t hardBudgetBytes = 0;
  // All that the plan holds besides streamed parts, arenas, lane state and KV.
  uint64_t fixedBytes = 0;
  // By what streams, [experts][table]. Streaming only makes the arenas larger.
  std::array<std::array<uint64_t, 2>, 2> arenaBytes{};
  // The same for a runtime whose K/V spills; never less than arenaBytes.
  std::array<std::array<uint64_t, 2>, 2> spillArenaBytes{};
  uint64_t laneStateBytes = 0;
  kv::Layout kvLayout;
  // Zero in requestedContextTokens: automatic. Zero in relaunchContextTokens: a first start.
  uint32_t windowTokens = 0;
  uint32_t requestedContextTokens = 0;
  uint32_t relaunchContextTokens = 0;
  StreamedPart experts;
  StreamedPart table;
  // Whether an automatic table loads where the K/V of the whole window fits beside it.
  bool tableLoads = false;
  // The most an automatic table's row cache takes.
  uint64_t tableShareBytes = 0;
  // The hot block cache's target, never below its floor; none: at its floor.
  std::optional<uint64_t> hotCacheBytes;
  // Only a block-sparse target has one.
  std::optional<model::SparseKvShape> sparseKv;
  // The SSD cache; activeLimitBytes is what the KV of running requests may take of it.
  bool tierWritable = false;
  uint64_t kvSlotBytes = 0;
  uint64_t stateSlotBytes = 0;
  uint64_t activeLimitBytes = 0;
  // In memory.
  uint64_t cachedStateBytes = 0;
  // The pages of a prefill group's rows.
  uint32_t groupPages = 0;
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  uint32_t speculativeScratchTokens = model::ExecutionLimits::speculativeScratchTokens;
};

// The share of its slots that an automatic expert store keeps however short memory is, where nothing is lent to it.
inline constexpr double kExpertFloorShare = 0.85;

// Zero for a part loaded whole or absent.
struct StreamedMemoryPlan final {
  // What the plan holds for the expert store, what is lent to it besides, and the share of its planned slots it keeps.
  uint64_t expertBytes = 0;
  uint64_t expertLentBytes = 0;
  double expertFloorShare = 1.0;
  uint64_t tableBytes = 0;
  // Kept from the K/V capacity for cached states.
  uint64_t cachedStatesBytes = 0;
  KvSpillPlan spill{};
};

struct StreamedMemoryResult final {
  std::optional<StreamedMemoryPlan> plan;
  // Why nothing was planned.
  std::string error;
  // Set when the floors exceed the budget.
  uint64_t requiredBytes = 0;
};

// From the engine's limit alone, never the host: floors, a minimum context's KV, experts, table.
[[nodiscard]] StreamedMemoryResult planStreamedMemory(const StreamedMemoryInputs &inputs);

} // namespace splash::engine
