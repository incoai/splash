#pragma once

// Query heads over one K/V head whose keys are single tokens: a row attends every token it sees or, past `selected`
// of them, those of its list (ops::TokenIndexer).

#include "metal/CommandGraph.hpp"
#include "metal/abi/TokenAttention.h"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

struct TokenAttentionShape final {
  uint32_t queryHeads = 0;
  uint32_t selected = 0;
  static constexpr uint32_t kHeadDimension = TOKEN_ATTENTION_HEAD_DIMENSION;
  [[nodiscard]] constexpr uint32_t outputWidth() const noexcept { return queryHeads * kHeadDimension; }
  [[nodiscard]] constexpr uint32_t packedWidth() const noexcept { return outputWidth() + 2 * kHeadDimension; }
  bool operator==(const TokenAttentionShape &) const = default;
};

struct TokenAttentionBuffers final {
  metal::MetalBuffer packed;                // bf16 [rows][packedWidth]: q by head, k, v
  metal::MetalBuffer hidden;                // bf16 [rows][outputWidth]
  metal::MetalBuffer partials, statistics;  // a decode step's alone
  metal::MetalBuffer positions;             // the indexer's, where a row selects
  LinearScratch scratch{};
  LinearInput input = LinearInput::Plain;   // Plain for a prompt
};

struct TokenAttention final {
  [[nodiscard]] static bool compiles(TokenAttentionShape shape, kv::Layout layout) noexcept;
  // Of a decode step.
  [[nodiscard]] static AttentionWorkspace stepWorkspace(TokenAttentionShape shape, uint32_t rows) noexcept;
  // Needed before the attention of the rows.
  static void addStore(metal::CommandGraph &graph, const metal::MetalBuffer &packed, SplashKvLayer layer,
                       const LaneTable &pageTables, std::span<const kv::ChunkedPrefillParams> sequences,
                       const AttentionRows &rows, TokenAttentionShape shape, kv::Layout layout);
  // `lanes` picks a prompt's tile.
  static PreparedInput add(metal::CommandGraph &graph, const TokenAttentionBuffers &buffers, SplashKvLayer layer,
                           const LaneTable &pageTables, std::span<const kv::ChunkedPrefillParams> sequences,
                           const AttentionRows &rows, TokenAttentionShape shape, kv::Layout layout, StepKind step,
                           MatmulLanes lanes);
  static void addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                            const LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                            const metal::MetalBuffer &paths);
};

} // namespace splash::ops
