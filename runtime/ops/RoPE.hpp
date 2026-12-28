#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/RoPE.h"
#include "ops/LaneRows.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

class RoPE final {
public:
  [[nodiscard]] static const char *tablePipeline(uint32_t targetPairs, bool tree, bool precise);
  [[nodiscard]] static constexpr const char *draftRangePipeline(bool precise) noexcept {
    return precise ? "rope_build_draft_range_tables_precise" : "rope_build_draft_range_tables";
  }
  // The target's tables have `targetPairs` pairs a row, scaled by rows.target_scale; without target rows its buffers
  // may be empty.
  static void addTables(
      metal::CommandGraph &graph, metal::MetalBuffer targetPositions,
      metal::MetalBuffer draftPositions,
      metal::MetalBuffer targetInverseFrequencies,
      metal::MetalBuffer draftInverseFrequencies,
      metal::MetalBuffer targetCosine, metal::MetalBuffer targetSine,
      metal::MetalBuffer draftCosine, metal::MetalBuffer draftSine,
      RopeTableParams rows, uint32_t maximumRows,
      uint32_t targetPairs = SPLASH_TARGET_ROPE_PAIRS, bool precise = false);
  // The target's tables of a step laid out on the device: each of lane l's rows at anchors[l] plus its depth.
  static void addTreeTables(metal::CommandGraph &graph, metal::MetalBuffer layout, metal::MetalBuffer tree,
                            std::span<const uint32_t> anchors, metal::MetalBuffer targetInverseFrequencies,
                            metal::MetalBuffer targetCosine, metal::MetalBuffer targetSine, const StepRows &step,
                            float scale, uint32_t targetPairs = SPLASH_TARGET_ROPE_PAIRS, bool precise = false);
  // Of `rows` consecutive positions.
  static void addDraftRangeTables(metal::CommandGraph &graph,
                                  metal::MetalBuffer draftInverseFrequencies,
                                  metal::MetalBuffer draftCosine,
                                  metal::MetalBuffer draftSine, uint32_t rows,
                                  uint32_t startPosition, uint32_t maximumRows, bool precise = false);
};

} // namespace splash::ops
