#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/RelativeAttention.h"
#include "ops/AttentionPlanning.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace splash::ops {

// Inkling-2-Mini's attention: a bias by each key's distance, a sink for each query head, and no RoPE. It shares KV
// pages, page tables and rows with PagedAttention.

// Zero for a full layer; kWindowTokens for a sliding one, whose queries and states stay unscaled.
struct RelativeAttentionVariant final {
  uint32_t windowTokens = 0;
  bool operator==(const RelativeAttentionVariant &) const = default;
};

// `projection` holds the queries, output gates, relative states and sinks, rows kProjectionStride apart; `keys` and
// `values` are KV heads x head dimension. All bf16.
struct RelativeAttentionRows final {
  metal::MetalBuffer projection;
  metal::MetalBuffer keys;
  metal::MetalBuffer values;
};

// `low` tells whether the table's second rows hold anything.
struct RelativeAttentionBias final {
  metal::MetalBuffer table;
  bool low = false;
};

// F32: queryScale is [query head][dimension], relativeScale [query head][state].
struct RelativeAttentionWeights final {
  metal::MetalBuffer queryScale;
  metal::MetalBuffer relativeScale;
  RelativeAttentionBias bias;
};

// `counters` must be allocated zero; every dispatch leaves them zero.
struct RelativeAttentionWorkspace final {
  metal::MetalBuffer partials;
  metal::MetalBuffer statistics;
  metal::MetalBuffer counters;
};

// Of one layer variant, planned once a step.
class RelativeAttentionPlan final {
public:
  // `passes` counts the dispatches in which a sequence of one split reads its history.
  struct Sequence final {
    uint32_t rows = 0;
    uint32_t historyTokens = 0;
    uint32_t splits = 0;
    uint32_t passes = 1;
  };
  // Consecutive sequences; each of their threadgroups takes a slot of the workspace.
  struct Dispatch final {
    uint32_t first = 0;
    uint32_t sequences = 0;
    uint32_t slots = 0;
  };

  const kv::Layout layout;
  const StepKind step;

  [[nodiscard]] std::span<const Sequence> sequences() const noexcept { return {sequences_.data(), sequenceCount_}; }
  [[nodiscard]] std::span<const Dispatch> dispatches() const noexcept { return {dispatches_.data(), dispatchCount_}; }
  [[nodiscard]] const std::string &pipeline() const noexcept { return pipeline_; }
  // The kernel that other histories would pick, which a start compiles too; empty where there is none.
  [[nodiscard]] const std::string &alternate() const noexcept { return alternate_; }
  [[nodiscard]] uint32_t passPages() const noexcept { return passPages_; }
  [[nodiscard]] AttentionWorkspace workspace() const noexcept;
  // Whether addStore must store the K/V first. Decode lanes of one part store their own.
  [[nodiscard]] bool storesApart() const noexcept { return step == StepKind::Prefill || parts(sequences_.front()) > 1; }
  // Of a KV head.
  [[nodiscard]] static constexpr uint32_t parts(const Sequence &sequence) noexcept {
    return SPLASH_RELATIVE_ATTENTION_PARTS(sequence.rows);
  }
  [[nodiscard]] uint32_t threadgroups(const Sequence &sequence) const noexcept {
    return layout.kvHeads * parts(sequence) * sequence.splits;
  }

private:
  friend class RelativeAttention;
  RelativeAttentionPlan(kv::Layout layout, StepKind step) : layout(layout), step(step) {}
  std::array<Sequence, SPLASH_MAXIMUM_BATCH_WIDTH> sequences_{};
  uint32_t sequenceCount_ = 0;
  std::array<Dispatch, SPLASH_MAXIMUM_BATCH_WIDTH> dispatches_{};
  uint32_t dispatchCount_ = 0;
  uint32_t passPages_ = 0;
  std::string pipeline_, alternate_;
};

class RelativeAttention final {
public:
  static constexpr uint32_t kQueryHeads = SPLASH_RELATIVE_ATTENTION_QUERY_HEADS;
  static constexpr uint32_t kKvHeads = SPLASH_RELATIVE_ATTENTION_KV_HEADS;
  static constexpr uint32_t kHeadDimension = SPLASH_RELATIVE_ATTENTION_HEAD_DIM;
  // A row's own key makes it 1024.
  static constexpr uint32_t kWindowTokens = 1023;
  static constexpr uint64_t kProjectionWidth = SPLASH_RELATIVE_ATTENTION_PROJECTION_WIDTH;
  static constexpr uint64_t kProjectionStride = SPLASH_RELATIVE_ATTENTION_PROJECTION_STRIDE;
  // One counter each.
  static constexpr uint32_t kDispatchSlots = SPLASH_ATTENTION_DISPATCH_TILES * kKvHeads;
  static constexpr uint64_t kCountersBytes = uint64_t{kDispatchSlots} * sizeof(uint32_t);

  [[nodiscard]] static bool stores(kv::Layout layout) noexcept;

  // `bias` is [distance][state]. Returns whether the second rows are used; throws on a value that is not finite.
  static constexpr uint64_t kBiasTableValues =
      uint64_t{2} * SPLASH_RELATIVE_ATTENTION_TABLE_ROWS * SPLASH_RELATIVE_ATTENTION_STATES;
  static constexpr uint64_t kBiasTableBytes = kBiasTableValues * sizeof(uint16_t);
  static bool writeBiasTable(std::span<const float> bias, std::span<uint16_t> table);

  // One for a prompt sequence, one for a decode step of `lanes` lanes.
  [[nodiscard]] static AttentionWorkspace sequenceWorkspace(kv::Layout layout);
  [[nodiscard]] static AttentionWorkspace stepWorkspace(kv::Layout layout, uint32_t lanes);

  // Each dispatch of the plan fits `capacity`. `splits` forces the splits of every sequence, in one pass.
  [[nodiscard]] static RelativeAttentionPlan plan(std::span<const kv::ChunkedPrefillParams> sequences,
                                                  kv::Layout layout, const AttentionCalibration &calibration,
                                                  Int8Activations int8Activations, AttentionWorkspace capacity,
                                                  RelativeAttentionVariant variant, StepKind step = StepKind::Prefill,
                                                  std::optional<uint32_t> splits = std::nullopt);

  // Needed before the attention of a plan that storesApart().
  static void addStore(metal::CommandGraph &graph, const RelativeAttentionRows &layerRows, SplashKvLayer layer,
                       const LaneTable &pageTables, std::span<const kv::ChunkedPrefillParams> sequences,
                       const AttentionRows &rows, kv::Layout layout);
  // Attends into output.hidden, gated. `histories` must name no block lists.
  static PreparedInput addAttention(metal::CommandGraph &graph, const RelativeAttentionPlan &plan,
                                    const RelativeAttentionRows &layerRows, const RelativeAttentionWeights &weights,
                                    const RelativeAttentionWorkspace &workspace,
                                    std::span<const kv::ChunkedPrefillParams> sequences, const LaneTable &pageTables,
                                    std::span<const AttentionHistory> histories, const AttentionRows &rows,
                                    const AttentionOutputRows &output);

  static void addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                            const LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                            const metal::MetalBuffer &paths);
};

} // namespace splash::ops
