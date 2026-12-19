#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Gguf.h"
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

// Relative attention (metal/abi/RelativeAttention.h, kernels/shared/
// relative_attention.metal): Inkling-2-Mini's attention, over the same KV
// pages, page tables and rows as the paged attention (PagedAttention), whose
// scores also take a bias of each key's backward distance, mixed by the row's
// own relative states, and whose softmax takes a sink of the row's own for
// each query head; its queries and keys are clipped heads without RoPE, its
// values normalized heads, its output gated. Its one compiled geometry is the
// model's: kQueryHeads query heads over the KV heads of the layouts it stores
// (stores), kWindowTokens keys before each row for a sliding layer.
//
// A KV head's fused rows, a row of each of its query heads after another, run
// in parts of SPLASH_RELATIVE_ATTENTION_PART_ROWS, a decode lane's block of
// rows in one, each split of a part's history a threadgroup, which stages the
// part's queries itself and of which the last to finish writes the part's rows
// (kernels/common/relative_attention_part.h). One kernel so runs a layer's
// attention of a prompt chunk, whose K/V a dispatch before it stores
// (addStore), and of a decode step, whose lanes' K/V it stores too.

// How one layer attends: over its whole history, its queries and relative
// states positionScaled by their rows' log scale (a full layer), or over a
// window of the windowTokens keys before each row, unscaled (kWindowTokens, a
// sliding layer).
struct RelativeAttentionVariant final {
  uint32_t windowTokens = 0;
  bool positionScaled = false;
  bool operator==(const RelativeAttentionVariant &) const = default;
};

// A layer's rows, a row each of the command's packed rows: `projection`,
// bf16 rows of every query head's queries, then their output gates, their
// relative states (SPLASH_RELATIVE_ATTENTION_STATES a head) and their sinks
// (one a head), each a block, kProjectionWidth columns of rows
// kProjectionStride apart; `keys` and `values`, its convolved K and V rows,
// bf16, KV heads x head dimension each.
struct RelativeAttentionRows final {
  metal::MetalBuffer projection;
  metal::MetalBuffer keys;
  metal::MetalBuffer values;
};

// A layer's bias table as the kernels read it (writeBiasTable), and whether
// its second rows hold anything.
struct RelativeAttentionBias final {
  metal::MetalBuffer table;
  bool low = false;
};

// A layer's weights: the learned scales of its queries ([query head]
// [dimension]) and relative states ([query head][state]), F32, and its bias.
struct RelativeAttentionWeights final {
  metal::MetalBuffer queryScale;
  metal::MetalBuffer relativeScale;
  RelativeAttentionBias bias;
};

// What a plan's dispatches work in: its parts' splits' partials and
// statistics (RelativeAttentionPlan::workspace) and the parts' counters
// (RelativeAttention::kCountersBytes), which every dispatch leaves zero, so
// the runtime allocates them zero.
struct RelativeAttentionWorkspace final {
  metal::MetalBuffer partials;
  metal::MetalBuffer statistics;
  metal::MetalBuffer counters;
};

// The attention of a command's sequences for one layer variant, planned once
// a step: the splits of each sequence's parts' history, its kernel, and the
// dispatches its sequences share.
class RelativeAttentionPlan final {
public:
  // `passes`: the dispatches a prompt chunk's sequence of one split reads its
  // history in, passPages() pages each, the last what is left.
  struct Sequence final {
    uint32_t rows = 0;
    uint32_t historyTokens = 0;
    uint32_t splits = 0;
    uint32_t passes = 1;
  };
  // Consecutive sequences in one dispatch: the first, their number, and their
  // threadgroups, a split of a part of a KV head each, a slot of the workspace
  // each.
  struct Dispatch final {
    uint32_t first = 0;
    uint32_t sequences = 0;
    uint32_t slots = 0;
  };

  const kv::Layout layout;
  const StepKind step;
  const RelativeAttentionVariant variant;

  [[nodiscard]] std::span<const Sequence> sequences() const noexcept { return {sequences_.data(), sequenceCount_}; }
  [[nodiscard]] std::span<const Dispatch> dispatches() const noexcept { return {dispatches_.data(), dispatchCount_}; }
  [[nodiscard]] const std::string &pipeline() const noexcept { return pipeline_; }
  // The kernel that other histories of its sequences pick, of the other
  // queries' format, where the device scores INT8 pages with either: a start
  // creates it too (CommandGraph::alternate). Empty elsewhere.
  [[nodiscard]] const std::string &alternate() const noexcept { return alternate_; }
  [[nodiscard]] uint32_t passPages() const noexcept { return passPages_; }
  // The workspace its largest dispatch writes.
  [[nodiscard]] AttentionWorkspace workspace() const noexcept;
  // Whether RelativeAttention::addStore stores its sequences' K/V before it: a
  // prompt chunk's, and those of lanes of several parts a KV head, each of
  // which reads all its lane's rows. Lanes of one part store their own.
  [[nodiscard]] bool storesApart() const noexcept { return step == StepKind::Prefill || parts(sequences_.front()) > 1; }
  // A sequence's parts of a KV head, and its threadgroups.
  [[nodiscard]] static constexpr uint32_t parts(const Sequence &sequence) noexcept {
    return SPLASH_RELATIVE_ATTENTION_PARTS(sequence.rows);
  }
  [[nodiscard]] uint32_t threadgroups(const Sequence &sequence) const noexcept {
    return layout.kvHeads * parts(sequence) * sequence.splits;
  }

private:
  friend class RelativeAttention;
  RelativeAttentionPlan(kv::Layout layout, StepKind step, RelativeAttentionVariant variant)
      : layout(layout), step(step), variant(variant) {}
  std::array<Sequence, SPLASH_MAXIMUM_BATCH_WIDTH> sequences_{};
  uint32_t sequenceCount_ = 0;
  std::array<Dispatch, SPLASH_MAXIMUM_BATCH_WIDTH> dispatches_{};
  uint32_t dispatchCount_ = 0;
  uint32_t passPages_ = 0;
  std::string pipeline_, alternate_;
};

class RelativeAttention final {
public:
  static constexpr uint32_t kQueryHeads = 24;
  static constexpr uint32_t kKvHeads = 8;
  static constexpr uint32_t kHeadDimension = 128;
  // A sliding layer's 1024 keys: the 1023 before a row and its own
  // (kv::Layout::windowTokens).
  static constexpr uint32_t kWindowTokens = 1023;
  static constexpr uint64_t kProjectionWidth =
      uint64_t{kQueryHeads} * (2 * kHeadDimension + SPLASH_RELATIVE_ATTENTION_STATES + 1);
  // The projection's rows are whole tiles of GGUF_TILE_COLUMNS outputs
  // (ops::Linear): its columns past kProjectionWidth are padding, which no
  // kernel reads (kernels/common/relative_attention_part.h
  // RelativeAttentionRow::Stride).
  static constexpr uint64_t kProjectionStride =
      (kProjectionWidth + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS * GGUF_TILE_COLUMNS;
  // The most threadgroups of a dispatch, whose parameters name the sequence of
  // every kKvHeads of them, and its counters (RelativeAttentionWorkspace), one
  // each.
  static constexpr uint32_t kDispatchSlots = SPLASH_ATTENTION_DISPATCH_TILES * kKvHeads;
  static constexpr uint64_t kCountersBytes = uint64_t{kDispatchSlots} * sizeof(uint32_t);

  // Whether a layout's pages are those the kernels read and store: kKvHeads
  // heads of kHeadDimension, every page read, values dimension-major.
  [[nodiscard]] static bool stores(kv::Layout layout) noexcept;

  // The kernels' bias table (RelativeAttentionBias) of a layer's, F32
  // [distance][state] as its file holds it: its bytes, and its writing, which
  // returns whether a value needs the second rows.
  static constexpr uint64_t kBiasTableValues =
      uint64_t{2} * SPLASH_RELATIVE_ATTENTION_TABLE_ROWS * SPLASH_RELATIVE_ATTENTION_STATES;
  static constexpr uint64_t kBiasTableBytes = kBiasTableValues * sizeof(uint16_t);
  static bool writeBiasTable(std::span<const float> bias, std::span<uint16_t> table);

  // The workspaces the runtime allocates: a prompt sequence's, of as many
  // parts as a chunk's rows fill, and a decode step's of `lanes` lanes, each of
  // one part at the most splits, which a longer verify block's two share, up to
  // a dispatch's threadgroups.
  [[nodiscard]] static AttentionWorkspace sequenceWorkspace(kv::Layout layout);
  [[nodiscard]] static AttentionWorkspace stepWorkspace(kv::Layout layout, uint32_t lanes);

  // The plan of a command's sequences, whose dispatches each fit `capacity`: a
  // prompt chunk's, or a decode step's lanes of one lane cap, at most a verify
  // block's rows. Each takes the splits whose modeled time is least on the
  // device that they all share (AttentionPlanning.hpp chunkSplits, of the
  // calibration's relativePart). INT8 pages are scored with INT8 queries where
  // a split of the longest reads at least the device's int8QueriesFromPages
  // pages. A chunk whose parts fill the device four times reads a history of
  // two passes' pages or more in passes, one split a part (chunkRuns; the
  // calibration's chunkPassBytes of a KV head's keys and values each): every
  // part reads a pass's pages before any the next's, so that the caches hold
  // them for all. `splits` forces every sequence's, in one pass.
  [[nodiscard]] static RelativeAttentionPlan plan(std::span<const kv::ChunkedPrefillParams> sequences,
                                                  kv::Layout layout, const AttentionCalibration &calibration,
                                                  Int8Activations int8Activations, AttentionWorkspace capacity,
                                                  RelativeAttentionVariant variant, StepKind step = StepKind::Prefill,
                                                  std::optional<uint32_t> splits = std::nullopt);

  // A command's K/V into the pages of `layer`, each sequence's through its
  // page table (`pageTables`, as PagedAttention::addProjection's), each head's
  // key clipped and value normalized, in one dispatch before the attention of
  // a plan that does not store them (RelativeAttentionPlan::storesApart).
  static void addStore(metal::CommandGraph &graph, const RelativeAttentionRows &layerRows, SplashKvLayer layer,
                       const LaneTable &pageTables, std::span<const kv::ChunkedPrefillParams> sequences,
                       const AttentionRows &rows, kv::Layout layout);
  // The plan's dispatches into the out-projection's input rows (`output`, as
  // PagedAttention::addAttention's: every row, gated by layerRows'
  // projection), each sequence reading its history through its page table
  // (`pageTables`), placed as `histories` say (dense: no block lists). A
  // dispatch whose sequences read their layer in two placements runs as a
  // dispatch per run of them that reads one. A decode step's lanes of one part
  // store their K/V into the pages first; with rows' tree its lanes' rows
  // attend their paths, each at its anchor's position plus its depth.
  static PreparedInput addAttention(metal::CommandGraph &graph, const RelativeAttentionPlan &plan,
                                    const RelativeAttentionRows &layerRows, const RelativeAttentionWeights &weights,
                                    const RelativeAttentionWorkspace &workspace,
                                    std::span<const kv::ChunkedPrefillParams> sequences, const LaneTable &pageTables,
                                    std::span<const AttentionHistory> histories, const AttentionRows &rows,
                                    const AttentionOutputRows &output);

  // The commit of each lane's accepted path after a decode step, as
  // PagedAttention::addPathCommit's (SplashKvPathCommitParams), of the pages
  // relative attention stores.
  static void addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                            const LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                            const metal::MetalBuffer &paths);
};

} // namespace splash::ops
