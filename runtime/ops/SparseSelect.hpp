#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/SparseSelect.h"

#include <cstdint>

namespace splash::ops {

// The fixed prefix of the scratch buffer survives every fallback wave.
struct SparseLiteMetadata {
  uint32_t thresholds[SPARSE_LITETOPK_MAX_ROWS];
  uint32_t counts[SPARSE_LITETOPK_MAX_ROWS];
  uint32_t fallbackRows[SPARSE_LITETOPK_MAX_ROWS];
  uint32_t fallbackCount;
  alignas(128) SparseLiteFallbackWave waves[SPARSE_LITETOPK_MAX_WAVES];
};

// Token-level sparse attention. Each row has at least top_k causal keys.
// Scores are fp32, positions are uint32 in ascending cache order. Equal
// scores prefer the earlier key.
class SparseSelect final {
public:
  static uint64_t scratchBytes(uint32_t rows, uint32_t topK) noexcept;
  // Sample score keys, filtered candidates and fallback scratch share storage in dispatch order.
  static uint64_t liteScratchBytes(uint32_t rows, uint32_t fallbackCap, uint32_t topK) noexcept;
  static void add(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                  uint32_t rows, SparseSelectParams params, metal::MetalBuffer scratch = {});
  static void addBatch(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer positions,
                       uint32_t rows, SparseBatchSelectParams params, metal::MetalBuffer scratch = {});
  static void addLiteTopKAlternates(metal::CommandGraph &graph);
  static void addLiteTopK(metal::MetalBackend &backend, metal::CommandGraph &graph, metal::MetalBuffer qCodes,
                          metal::MetalBuffer keys, metal::MetalBuffer keyScales, metal::MetalBuffer weights,
                          metal::MetalBuffer qScales, metal::MetalBuffer pages, metal::MetalBuffer scores,
                          metal::MetalBuffer positions, metal::MetalBuffer scratch, SparseLiteParams params);
};

} // namespace splash::ops
