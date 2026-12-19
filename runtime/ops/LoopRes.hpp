#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// LoopRes (Sabi-Noema-1.5): a bank of superblock-end hidden rows and the route
// step that mixes them into the next pass's input rows.
class LoopRes final {
public:
  // A source bank slot and its k_loop key and relative-bias rows.
  struct Source final {
    uint32_t slot = 0;
    uint32_t keyId = 0;
    uint32_t relId = 0;
  };

  // What a route step reads: its site, the pass slot of its w_pseudo row, the
  // tensor's extents and its sources in kernel order.
  struct Route final {
    uint32_t site = 0;
    uint32_t passSlot = 0;
    uint32_t sites = 0;
    uint32_t relSlots = 0;
    uint32_t hiddenSize = 0;
    uint32_t numHeads = 0;
    uint32_t queryRank = 0;
    std::span<const Source> sources;
  };

  // Copies the `rows` hidden rows into bank slot `slot` (each slot holds
  // `maxRows` rows of `hiddenSize` bf16 values).
  static void addStoreBank(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer bank,
                           uint32_t slot, uint32_t rows, uint32_t maxRows, uint32_t hiddenSize);

  // Runs the route over `rows` rows of `hiddenInOut`, in place: the row's
  // hidden values become the convex mix of its source slot rows.
  static void addRoute(metal::CommandGraph &graph, metal::MetalBuffer hiddenInOut, metal::MetalBuffer bank,
                       const ops::NormWeights &normKey, const ops::NormWeights &normQuery,
                       metal::MetalBuffer kLoop, metal::MetalBuffer relBias, metal::MetalBuffer wPseudo,
                       metal::MetalBuffer aQ, metal::MetalBuffer bQ, const Route &route, uint32_t rows,
                       uint32_t maxRows);
};

} // namespace splash::ops
