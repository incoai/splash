#pragma once

// Ranks the tokens a row may attend by learned heads and keeps the best of them.

#include "metal/CommandGraph.hpp"
#include "metal/abi/TokenIndexer.h"
#include "ops/LaneTable.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedAttention.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

struct TokenIndexerShape final {
  uint32_t hidden = 0;
  uint32_t heads = 0;
  uint32_t selected = 0;
  bool operator==(const TokenIndexerShape &) const = default;
};

// q = Wq norm(x), k = norm(Wk x), g = Wg x; a token's score is sum_h g_h relu(q_h . k).
struct TokenIndexerWeights final {
  LayerNormWeights queryNorm;                // bf16 [hidden]
  LayerNormWeights keyNorm;                  // bf16 [128]
  QuantizedSegment query, key, headWeights;  // float rows of [heads * 128], [128] and [heads] outputs, the last F32
};

struct TokenIndexerRows final {
  metal::MetalBuffer normalized;  // bf16 [rows][hidden]
  metal::MetalBuffer queries;     // fp32 [rows][heads][128]
  metal::MetalBuffer projected;   // fp32 [projectedRows(rows)][128 + heads]: what the selection reads
  metal::MetalBuffer scores;      // TokenIndexScores [rows]
};

// Entry l of `tables` is sequence l's index table; a layer's keys lie `offset` bytes into the plane each entry names.
struct TokenIndex final {
  LaneTable tables;
  uint32_t offset = 0;
};

struct TokenIndexer final {
  // The rows of `projected` that `rows` rows bind: the last tile of a sequence reads whole ones.
  [[nodiscard]] static constexpr uint64_t projectedRows(uint32_t rows) noexcept {
    return uint64_t{rows} + TOKEN_INDEXER_SCORE_ROWS - 1;
  }
  // Whether a row sees more than shape.selected tokens; otherwise no list is needed.
  [[nodiscard]] static bool selects(std::span<const kv::ChunkedPrefillParams> sequences,
                                    TokenIndexerShape shape) noexcept;
  // Writes each row's key into its slot of the index and, where a row selects, what addSelect reads of the rows.
  static void addProject(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                         const TokenIndexerWeights &weights, const TokenIndexerRows &rows, const TokenIndex &index,
                         std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &layout,
                         TokenIndexerShape shape, FloatPlan plan);
  // Writes `positions`, uint32 [rows][selected]: ascending slots, of each row that sees more tokens than those.
  static void addSelect(metal::CommandGraph &graph, const TokenIndexerRows &rows, const TokenIndex &index,
                        const metal::MetalBuffer &positions, std::span<const kv::ChunkedPrefillParams> sequences,
                        const AttentionRows &layout, TokenIndexerShape shape);
  // Moves each lane's accepted rows' keys together in every layer, as the K/V's path commit.
  static void addCommit(metal::CommandGraph &graph, const LaneTable &indexTables, uint32_t indexLayerBytes,
                        uint32_t layers, std::span<const uint32_t> committed, const metal::MetalBuffer &paths);
};

} // namespace splash::ops
