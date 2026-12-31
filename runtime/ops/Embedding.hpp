#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"

#include <cstdint>

namespace splash::ops {

class Embedding final {
public:
  // `element` is fp32 for a residual stream held in fp32.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                  const EmbeddingWeights &table, metal::MetalBuffer output,
                  uint32_t rows, FloatOutput element = FloatOutput::BFloat16);
  static void addOwned(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                       const EmbeddingWeights &table, metal::MetalBuffer output, uint32_t rows,
                       uint32_t count, uint32_t first, metal::MetalBuffer indices, uint32_t indexBase,
                       FloatOutput element = FloatOutput::BFloat16);
  static void addLoraOwned(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                           metal::MetalBuffer tokenRows, metal::MetalBuffer columns, metal::MetalBuffer magnitudes,
                           metal::MetalBuffer output, uint32_t rows, uint32_t vocab, uint32_t width, uint32_t rank,
                           uint32_t count, uint32_t first, metal::MetalBuffer indices, uint32_t indexBase,
                           FloatOutput element = FloatOutput::BFloat16);
  static void addTokenRowsOwned(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                metal::MetalBuffer tokenIds, metal::MetalBuffer replacements, metal::MetalBuffer output,
                                uint32_t rows, uint32_t width, uint32_t tokenCount, uint32_t count,
                                uint32_t first, metal::MetalBuffer indices, uint32_t indexBase,
                                FloatOutput element = FloatOutput::BFloat16, uint32_t formatId = GGUF_FMT_BF16);
  static void addDoraNorm(metal::CommandGraph &graph, const EmbeddingWeights &base, metal::MetalBuffer tokenRows,
                          metal::MetalBuffer columns, metal::MetalBuffer ratios, metal::MetalBuffer tokenIds,
                          metal::MetalBuffer scratch, metal::MetalBuffer partials, uint32_t rank,
                          metal::MetalBuffer replacementIds = {}, metal::MetalBuffer replacementRows = {},
                          uint32_t replacementCount = 0, FloatOutput element = FloatOutput::BFloat16,
                          uint32_t replacementFormat = GGUF_FMT_BF16);
  // Each of `lanes` lanes' mask rows of its SPLASH_DRAFT_QUERY_ROWS draft
  // input rows of `width` values, all but row 0, its anchor's, set to the bf16
  // row `mask`.
  static void addDraftMaskRows(metal::CommandGraph &graph, metal::MetalBuffer mask,
                               metal::MetalBuffer rows, uint32_t width, uint32_t lanes, uint32_t blockRows);
};

} // namespace splash::ops
