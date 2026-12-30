#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneTable.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace splash::kv {

using AttentionParams = ::SplashAttentionParams;
static_assert(std::is_standard_layout_v<AttentionParams>);
static_assert(std::is_trivially_copyable_v<AttentionParams>);

// chunk_tokens is the most rows the sequence may have after committed_tokens; chunk_stride is the staged rows per KV
// head, in whole KV blocks.
struct ChunkedPrefillParams final {
  uint32_t committed_tokens = 0;
  uint32_t chunk_tokens = 0;
  uint32_t chunk_stride = 0;
  uint32_t page_table_entries = 0;
};

inline constexpr uint32_t kChunkedPrefillMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
inline constexpr uint32_t kAttentionTileRows = SPLASH_ATTENTION_TILE_ROWS;
inline constexpr uint32_t kAttentionMaximumSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;

[[nodiscard]] constexpr uint32_t attentionTiles(uint32_t rows) noexcept {
  return (rows + kAttentionTileRows - 1) / kAttentionTileRows;
}
// Rows before the tile that holds the chunk's last: they do not attend where only the last is read.
[[nodiscard]] constexpr uint32_t rowsBeforeLastTile(uint32_t rows) noexcept {
  return (attentionTiles(rows) - 1) * kAttentionTileRows;
}
// Each part of a sparse tile reads a block list of its own; in a prompt chunk that selects blocks two rows may.
inline constexpr uint32_t kAttentionListRows = SPLASH_ATTENTION_LIST_ROWS;
inline constexpr uint32_t kAttentionPairRows = SPLASH_ATTENTION_PAIR_ROWS;
[[nodiscard]] constexpr uint32_t attentionLists(uint32_t rows, uint32_t listRows) noexcept {
  return attentionTiles(rows) * (kAttentionTileRows / listRows);
}
// The rows' own topBlocks blocks each, and those of the lane's own slots.
inline constexpr uint32_t kVerifySlotBlocks =
    (SPLASH_TARGET_VERIFY_ROWS + 2 * SPLASH_ATTENTION_BLOCK_TOKENS - 2) / SPLASH_ATTENTION_BLOCK_TOKENS;
[[nodiscard]] constexpr uint32_t attentionListStride(uint32_t topBlocks,
                                                     uint32_t listRows = kAttentionListRows) noexcept {
  return listRows * topBlocks + (listRows == kAttentionListRows ? std::max(listRows, kVerifySlotBlocks) : listRows);
}

// A tile's keys may straddle a page boundary at either end of the window.
[[nodiscard]] constexpr uint32_t windowAttentionPages(uint32_t windowTokens) noexcept {
  return pagesOf(windowTokens + kAttentionTileRows - 1) + 1;
}

[[nodiscard]] constexpr uint32_t
chunkedPrefillRequiredPages(const ChunkedPrefillParams &params) noexcept {
  return pagesOf(params.committed_tokens + params.chunk_tokens);
}

[[nodiscard]] constexpr std::string_view
chunkedPrefillValidationError(const ChunkedPrefillParams &params) noexcept {
  if (!params.chunk_tokens || params.chunk_tokens > kChunkedPrefillMaximumRows)
    return "chunk_tokens_out_of_range";
  if (uint64_t{params.committed_tokens} + params.chunk_tokens >
      kMaximumPhysicalTokens)
    return "context_out_of_range";
  if (params.chunk_stride < params.chunk_tokens ||
      params.chunk_stride > kChunkedPrefillMaximumRows ||
      params.chunk_stride % kPageTokens)
    return "chunk_stride_invalid";
  if (params.page_table_entries < chunkedPrefillRequiredPages(params))
    return "page_table_too_short";
  return {};
}

} // namespace splash::kv

namespace splash::ops {

struct AttentionWorkspace final {
  uint64_t partialsBytes = 0;
  uint64_t statisticsBytes = 0;
};

// A workspace of this many holds any one sequence.
inline constexpr uint32_t kAttentionSequenceSplits = 2 * kv::kAttentionMaximumSplits;
static_assert(kAttentionSequenceSplits == SPLASH_ATTENTION_DISPATCH_SPLITS, "a dispatch lists any one sequence's splits");

// Only the variants of kCompiledAttention exist.
struct AttentionVariant final {
  bool rotated = true;
  // Keys before each row that it attends; zero: the whole history.
  uint32_t windowTokens = 0;
  // Most blocks a row selects on a sparse layout; zero: unbounded.
  uint32_t selectedBlocks = 0;
  bool operator==(const AttentionVariant &) const = default;
};

// Block lists of `stride` entries. Without a stride every tile attends its whole history.
struct AttentionBlocks final {
  metal::MetalBuffer lists;
  metal::MetalBuffer counts;
  uint32_t stride = 0;
  // The sequence's first list.
  uint32_t list = 0;
  // Where each entry's block lies if K/V spilled: SPLASH_ATTENTION_PAGED, or a place in a page of locationPages.
  metal::MetalBuffer locations{};
  metal::MetalBuffer locationPages{};
  // For tree rows: a bit per row of a block, a word per row of the command.
  metal::MetalBuffer rowMasks{};
  uint32_t listRows = kv::kAttentionListRows;
};

struct AttentionHistory final {
  SplashKvLayer kv{};
  AttentionBlocks blocks{};
};

struct AttentionRows final {
  metal::MetalBuffer layout;
  uint32_t rows = 0;
  // Places in the lanes' verify trees. Without them rows attend causally.
  metal::MetalBuffer tree{};
  // Read only by a plan that leaves its splits to the device.
  metal::MetalBuffer splits{};
};

// `Last`: each sequence's last row alone, as output row s.
enum class AttentionOutput : uint8_t { Every, Last };

// A gated geometry reads its gates from `packed`.
struct AttentionOutputRows final {
  metal::MetalBuffer packed;
  metal::MetalBuffer hidden;
  AttentionOutput output = AttentionOutput::Every;
  LinearScratch scratch{};
  LinearInput input = LinearInput::Plain;
};

// Planned once a step. A sequence's splits never depend on which others share its dispatch.
class AttentionPlan final {
public:
  struct Sequence final {
    uint32_t rows = 0;
    uint32_t historyTokens = 0;
    // Tiles before this one do not run.
    uint32_t firstTile = 0;
    // At most, where the device picks them.
    uint32_t splits = 0;
    // Splits of a chunk's last part when only that runs.
    uint32_t lastSplits = 0;
    // A chunk of one split may read its history in several passes; its parts keep their state between them.
    uint32_t passes = 1;
    uint32_t listRows = kv::kAttentionListRows;
    // Build a host plan for one dense prompt sequence: the host attends whole pages committed before the command, while
    // GPU splits attend pages from `pages` onward. Host partials and statistics go to `hostSlot()` before reduce.
    // Returns `plan` when `pages` is zero. Throws std::invalid_argument for an unsupported plan, pages not wholly past
    // the step, or insufficient workspace.
    uint32_t sharedPages = 0;
    [[nodiscard]] uint32_t tiles() const noexcept { return kv::attentionTiles(rows); }
    [[nodiscard]] uint32_t lists() const noexcept { return kv::attentionLists(rows, listRows); }
  };
  struct Dispatch final {
    uint32_t first = 0;
    uint32_t sequences = 0;
    uint32_t tiles = 0;
    // `splits`: the most of any sequence's tiles. `slots`: this dispatch's share of the workspace.
    uint32_t splits = 0;
    uint32_t slots = 0;

    void add(const Dispatch &share) noexcept {
      sequences += share.sequences;
      tiles += share.tiles;
      splits = std::max(splits, share.splits);
      slots += share.slots;
    }
  };

  const kv::Layout layout;
  const uint32_t queryHeads;
  const bool sparse;
  // Runs in parts of partRows() fused rows instead of tiles.
  const bool chunk;
  const bool sinks;
  // Tile splits, or a chunk's code slots; each dispatch must fit in them.
  const uint32_t workspaceSlots;

  [[nodiscard]] std::span<const Sequence> sequences() const noexcept { return {sequences_.data(), sequenceCount_}; }
  [[nodiscard]] std::span<const Dispatch> dispatches() const noexcept { return {dispatches_.data(), dispatchCount_}; }
  // Only for a dense decode step, whose splits the device picks once its rows are known.
  [[nodiscard]] const std::optional<SplashAttentionStepParams> &stepSplits() const noexcept { return stepSplits_; }
  // The split kernels of such steps over other histories, for a start to create.
  [[nodiscard]] std::span<const std::string> otherStepSplits() const noexcept { return otherStepSplits_; }
  [[nodiscard]] bool lastRows() const noexcept { return lastRows_; }
  [[nodiscard]] AttentionWorkspace workspace() const noexcept;
  [[nodiscard]] const std::string &splitPipeline(bool located = false) const noexcept {
    return located ? locatedSplitPipeline_ : splitPipeline_;
  }
  [[nodiscard]] const std::string &reducePipeline() const noexcept { return reducePipeline_; }
  [[nodiscard]] const std::string &splitPipeline(const Dispatch &dispatch) const noexcept {
    return pairs(dispatch) ? pairSplitPipeline_ : splitPipeline_;
  }
  [[nodiscard]] const std::string &reducePipeline(const Dispatch &dispatch) const noexcept {
    return pairs(dispatch) ? pairReducePipeline_ : reducePipeline_;
  }
  [[nodiscard]] metal::DispatchSize splitGroups(const Dispatch &dispatch) const noexcept;
  [[nodiscard]] metal::DispatchSize reduceGroups(const Dispatch &dispatch) const noexcept;
  [[nodiscard]] uint32_t partRows(const Sequence &sequence) const noexcept;
  [[nodiscard]] uint32_t chunkParts(const Sequence &sequence) const noexcept;
  // An entry of place_sequence names 1 << entryShift places; each sequence starts at an entry of its own.
  struct ChunkPlaces final {
    uint32_t entryShift = 0;
    uint32_t places = 0;
  };
  [[nodiscard]] ChunkPlaces chunkPlaces(const Dispatch &dispatch) const noexcept;
  // Zero where every sequence reads its history in one pass.
  [[nodiscard]] uint32_t passPages() const noexcept { return passPages_; }
  [[nodiscard]] Dispatch chunkShare(const Sequence &sequence) const noexcept;
  [[nodiscard]] metal::DispatchSize chunkReduceGroups(const Sequence &sequence) const noexcept;

private:
  friend class PagedAttention;
  AttentionPlan(kv::Layout layout, uint32_t queryHeads, bool sparse, bool chunk, bool sinks, uint32_t workspaceSlots)
      : layout(layout), queryHeads(queryHeads), sparse(sparse), chunk(chunk), sinks(sinks),
        workspaceSlots(workspaceSlots) {}
  [[nodiscard]] bool pairs(const Dispatch &dispatch) const noexcept {
    return sequences_[dispatch.first].listRows == kv::kAttentionPairRows;
  }
  std::array<Sequence, SPLASH_MAXIMUM_BATCH_WIDTH> sequences_{};
  uint32_t sequenceCount_ = 0;
  std::array<Dispatch, SPLASH_MAXIMUM_BATCH_WIDTH> dispatches_{};
  uint32_t dispatchCount_ = 0;
  std::optional<SplashAttentionStepParams> stepSplits_;
  std::string splitPipeline_;
  std::string locatedSplitPipeline_;
  std::string reducePipeline_;
  std::vector<std::string> otherStepSplits_;
  std::string pairSplitPipeline_;
  std::string pairReducePipeline_;
  uint32_t passPages_ = 0;
  // A dense decode step's lanes run in a chunk's parts, not in tiles.
  bool laneParts_ = false;
  bool lastRows_ = false;
};

// `rows` is the sequence's bound; `list` its first list.
struct BlockListRows final {
  uint32_t sequence = 0;
  uint32_t rows = 0;
  uint32_t firstPosition = 0;
  uint32_t list = 0;
};

// For each layer call addProjection, then addAttention.
class PagedAttention final {
public:
  // Each dispatch fits `capacity`. INT8 queries are chosen for all sequences together.
  [[nodiscard]] static AttentionPlan plan(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                          kv::Layout layout, const AttentionCalibration &calibration,
                                          Int8Activations int8Activations, AttentionWorkspace capacity, StepKind step,
                                          AttentionVariant variant = {});
  // Same kernels and splits as `plan`, so that each last tile or part computes the same as there.
  [[nodiscard]] static AttentionPlan lastTiles(const AttentionPlan &plan);
  // Return the partial and statistics slot for a host tile part. Rows are fused as [row][query head within KV head].
  [[nodiscard]] static AttentionPlan shared(const AttentionPlan &plan, uint32_t pages);
  // `output.hidden` must not alias queries. `sinks` has one F32 per query head when enabled by the plan.
  // `AttentionOutput::Last` requires a lastTiles plan; `beforeReduce` runs between split and reduce.
  [[nodiscard]] static uint64_t hostSlot(const AttentionPlan &plan, uint32_t tile, uint32_t kvHead, uint32_t part);
  [[nodiscard]] static uint32_t hostParts(const AttentionPlan &plan) noexcept;
  [[nodiscard]] static uint32_t hostRows(const AttentionPlan &plan) noexcept;

  [[nodiscard]] static AttentionWorkspace workspace(uint32_t slots, uint32_t queryHeads, kv::Layout layout);
  // The most tile splits that the lanes of a decode step take together.
  [[nodiscard]] static uint32_t stepSlots(uint32_t queryHeads, kv::Layout layout, uint32_t lanes,
                                          const AttentionCalibration &calibration);
  // Whether the compiled geometry computes attention as the target's layout states it. Throws if it has no kernels.
  [[nodiscard]] static bool compiles(uint32_t queryHeads, kv::Layout layout, bool gated,
                                     uint32_t rotaryPairs, bool gatesAfterQueries = false);

  // The rows are staged in whole KV pages.
  [[nodiscard]] static kv::ChunkedPrefillParams chunkParams(uint64_t logicalPosition, uint32_t chunkTokens,
                                                            uint32_t pageTableEntries);

  // Writes K/V into the pages and the queries, by KV head, into `queries`. An unrotated variant may pass empty RoPE
  // tables. Throws for q/k norms the kernels do not compute.
  static void addProjection(metal::CommandGraph &graph, metal::MetalBuffer packed, const NormWeights &queryNorm,
                            const NormWeights &keyNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                            metal::MetalBuffer queries, SplashKvLayer layer, const LaneTable &pageTables,
                            std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                            uint32_t queryHeads, kv::Layout layout, AttentionVariant variant = {});
  // After the rows' layout is written, once for all layers of the plan.
  static void addStepSplits(metal::CommandGraph &graph, const AttentionPlan &plan, const AttentionRows &rows);
  // Vision tower weights; projections may use their source format. Tower-specific initialized members are optional.
  static PreparedInput addAttention(metal::CommandGraph &graph, const AttentionPlan &plan,
                                    metal::MetalBuffer queries, const metal::MetalBuffer &partials,
                                    const metal::MetalBuffer &statistics,
                                    std::span<const kv::ChunkedPrefillParams> sequences, const LaneTable &pageTables,
                                    std::span<const AttentionHistory> histories, const AttentionRows &rows,
                                    const AttentionOutputRows &output, metal::MetalBuffer sinks = {},
                                    const std::function<void()> &beforeReduce = {});
  // `mask` has `maskWords` words a packed row. No list may need more than blocks.stride entries.
  static void addBlockLists(metal::CommandGraph &graph, const metal::MetalBuffer &mask, uint32_t maskWords,
                            std::span<const BlockListRows> sequences, const AttentionRows &rows,
                            const AttentionBlocks &blocks);
  // From the pool to the same pages of the staging. Entries of SPLASH_KV_PAGE_ABSENT are left to a read.
  static void addStageLayer(metal::CommandGraph &graph, SplashKvLayer poolLayer, metal::MetalBuffer poolTable,
                            SplashKvLayer stagedLayer, metal::MetalBuffer stagedTable, uint32_t firstPage,
                            uint32_t pages, kv::Layout layout);
  // Moves each lane's accepted rows together after its committed ones, in every layer. `paths` holds a row mask a lane;
  // laneRows is the most rows a lane's block held.
  static void addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                            const LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                            const metal::MetalBuffer &paths);

private:
  static void group(AttentionPlan &plan);
};

} // namespace splash::ops
