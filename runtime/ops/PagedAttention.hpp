#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"
#include "ops/KernelCalibration.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace splash::kv {

// Host alias for the layout shared with Metal; containers require these traits.
using AttentionParams = ::SplashAttentionParams;
static_assert(std::is_standard_layout_v<AttentionParams>);
static_assert(std::is_trivially_copyable_v<AttentionParams>);

// A sequence's rows of a command: at most chunk_tokens rows (its bound: a
// prompt sequence's rows, a decode lane's most) at positions from
// committed_tokens, staged chunk_stride rows per KV head (whole KV blocks),
// whose history and rows the first page_table_entries entries of its page
// table hold. Its rows are its entry of the command's layout
// (ops::AttentionRows).
struct ChunkedPrefillParams final {
  uint32_t committed_tokens = 0;
  uint32_t chunk_tokens = 0;
  uint32_t chunk_stride = 0;
  uint32_t page_table_entries = 0;
};

inline constexpr uint32_t kChunkedPrefillMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
// Attention runs each sequence's rows in tiles of kAttentionTileRows, its
// last holding the rest (a decode lane's rows one tile or two), each over at
// most kAttentionMaximumSplits history splits.
inline constexpr uint32_t kAttentionTileRows = SPLASH_ATTENTION_TILE_ROWS;
inline constexpr uint32_t kAttentionMaximumSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;

[[nodiscard]] constexpr uint32_t attentionTiles(uint32_t rows) noexcept {
  return (rows + kAttentionTileRows - 1) / kAttentionTileRows;
}

// The rows of a tile one pass over a sequence's history serves: a tile's,
// or a part's where a GQA group of `group` query heads at `headDimension`
// runs its tile in parts (SPLASH_ATTENTION_TILE_PARTS_D), each of which reads
// the history again.
[[nodiscard]] constexpr uint32_t attentionPassRows(uint32_t group, uint32_t headDimension) noexcept {
  return kAttentionTileRows / SPLASH_ATTENTION_TILE_PARTS_D(group, headDimension);
}

// The most pages a tile reads with a window of windowTokens keys before each
// row: its keys span windowTokens + kAttentionTileRows tokens, which may
// straddle a page boundary at either end.
[[nodiscard]] constexpr uint32_t windowAttentionPages(uint32_t windowTokens) noexcept {
  return (windowTokens + kAttentionTileRows - 1 + kPageTokens - 1) / kPageTokens + 1;
}

[[nodiscard]] constexpr uint32_t
chunkedPrefillRequiredPages(const ChunkedPrefillParams &params) noexcept {
  return (params.committed_tokens + params.chunk_tokens + kPageTokens - 1) /
         kPageTokens;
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

// The tile splits all of a sequence's tiles take at most (PagedAttention.cpp
// attentionSplits): a workspace of this many, a prompt chunk's, holds any one
// sequence's partials.
inline constexpr uint32_t kAttentionSequenceSplits = 2 * kv::kAttentionMaximumSplits;

// How one attention layer attends, of the variants its geometry is compiled
// for (kCompiledAttention, PagedAttention.cpp): its queries and keys rotated
// by the geometry's RoPE, or unrotated (NoPE); and each row over its whole
// history, or over a window of the windowTokens keys before it (keys
// p - windowTokens to p, a sliding-window layer's). The default is every
// geometry's.
struct AttentionVariant final {
  bool rotated = true;
  uint32_t windowTokens = 0;
  // Maximum complete blocks each row selects on a sparse layout (0: unbounded,
  // full history); caps a sparse decode tile's split grid to the splits its
  // selected list can use instead of full committed history.
  uint32_t selectedBlocks = 0;
  bool operator==(const AttentionVariant &) const = default;
};

// What a geometry's kernels compute beyond its heads, gate and
// RoPE, as a target's layout states it (PagedAttention::compiles): its scores'
// scale (0 for 1/sqrt(head dimension), model::QwenTargetDimensions::
// attentionScale), a weightless RMS norm of its values (valueNorm), and
// values that are the k projection's rows (sharedKv, K = V). Every family's
// but Gemma 4's are the defaults.
struct AttentionTraits final {
  float scoreScale = 0.0F;
  bool valueNorm = false;
  bool sharedKv = false;
};

// The block lists a sparse plan's tiles attend through (metal/abi/
// PagedAttention.h, PagedAttention::addBlockLists): lists of `stride` entries,
// each list's count in `counts`; a sequence's tile t reads list `list` + t.
// Without a stride every tile attends to every block of its history. Only a
// sparse plan takes lists. With `locations`, an array of the lists' shape,
// each entry's block is read where its location names (SPLASH_ATTENTION_PAGED,
// or a page of locationPages and the block's place in it), as the hot block
// cache of a request whose K/V spilled gives them (model::KvBlockCache). A
// decode step's tree rows (PagedAttention::addAttention's `tree`) attend,
// of the rows of their block in the blocks their lists name, those their
// row masks hold (`rowMasks`, a bit per row of the block, a word per row of
// the command, ops::BlockIndexer::addTreeSelect's) and their ancestors.
struct AttentionBlocks final {
  metal::MetalBuffer lists;
  metal::MetalBuffer counts;
  uint32_t stride = 0;
  uint32_t list = 0;
  metal::MetalBuffer locations{};
  metal::MetalBuffer locationPages{};
  metal::MetalBuffer rowMasks{};
};

// Where a sequence's attention reads its history: the layer's pages, placed
// in the pool's extents by `kv`, through `pageTable`, and for a sparse plan
// its block lists.
struct AttentionHistory final {
  SplashKvLayer kv{};
  metal::MetalBuffer pageTable;
  AttentionBlocks blocks{};
};

// A command's rows as its sequences hold them: `rows` packed rows, sequence
// s's first row and rows entry s of `layout` (SplashLaneRows,
// metal/abi/VerifyTree.h: a prompt chunk's as its host writes them, a decode
// step's as its selector writes them on the device), each at most its
// chunk's chunk_tokens. The per-row kernel (q/k projection and store) takes
// a grid of the sequences' rows up to the largest bound, and each
// sequence's attention tiles are its bound's, whose splits its history and
// bound plan (PagedAttention::plan); a row or tile past the sequence's rows
// writes nothing. With `tree`, a decode step's rows' places in their lanes'
// trees (a SplashTreeRow a packed row), each row attends its path
// (SplashAttentionParams::trees); without, every row attends causally.
struct AttentionRows final {
  metal::MetalBuffer layout;
  uint32_t rows = 0;
  metal::MetalBuffer tree{};
};

// Which of its sequences' attention rows a layer outputs: every row, or each
// sequence's last row alone, sequence s's as output row s.
enum class AttentionOutput : uint8_t { Every, Last };

// Where a layer's attention writes its rows (addAttention): as the
// out-projection's input rows `hidden`, each multiplied by the sigmoid of its
// query head's gate in its packed row of `packed` where the geometry is
// gated, or for an ungated one gathered as they are, which reads no packed
// row; the rows `output` names, every row as its packed row or each
// sequence's last row as row s; and, when `input` is not Plain, the
// out-projection's table of them in `scratch` too.
struct AttentionOutputRows final {
  metal::MetalBuffer packed;
  metal::MetalBuffer hidden;
  AttentionOutput output = AttentionOutput::Every;
  LinearScratch scratch{};
  LinearInput input = LinearInput::Plain;
};

// The attention of a command's sequences (at most a batch's) for one layer
// variant, planned once a step: each sequence's history splits and the tiles
// of it that run, the plan's kernels, and the dispatches of a split and a
// reduce its sequences share. A dispatch holds sequences while their tiles'
// splits fit the workspace, so no sequence's partition depends on another's
// dispatch; a sparse verify step's lanes share the device's cores
// (PagedAttention::plan).
class AttentionPlan final {
public:
  struct Sequence final {
    uint32_t rows = 0;
    uint32_t historyTokens = 0;
    // Its tiles from this one on run: its first, or the one that holds its
    // last row (PagedAttention::lastTiles).
    uint32_t firstTile = 0;
    uint32_t splits = 0;
    [[nodiscard]] uint32_t tiles() const noexcept { return kv::attentionTiles(rows); }
  };
  struct Dispatch final {
    // The plan's sequences it runs, in row order.
    std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> sequence{};
    uint32_t sequences = 0;
    uint32_t tiles = 0;
    // The most splits of its sequences' tiles, and their splits all told.
    uint32_t splits = 0;
    uint32_t slots = 0;
  };

  const kv::Layout layout;
  const uint32_t queryHeads;
  // Whether the kernels attend through block lists (AttentionBlocks).
  const bool sparse;
  // Whether the reduce adds the layer's learned sinks, which addAttention
  // then takes: its geometry's (kCompiledAttention).
  const bool sinks;
  // The tile splits the workspace holds, which each dispatch's fit.
  const uint32_t workspaceSlots;
  // The threadgroups a sparse split runs each tile in: a verify step's
  // SPLASH_SPARSE_VERIFY_PARTS (PagedAttention::plan), otherwise one.
  [[nodiscard]] uint32_t sparseParts() const noexcept { return sparseParts_; }

  [[nodiscard]] std::span<const Sequence> sequences() const noexcept { return {sequences_.data(), sequenceCount_}; }
  [[nodiscard]] std::span<const Dispatch> dispatches() const noexcept { return {dispatches_.data(), dispatchCount_}; }
  // The workspace its largest dispatch writes.
  [[nodiscard]] AttentionWorkspace workspace() const noexcept;
  // The kernels and grids of its dispatches: a sparse plan's split for lists
  // with locations, or without.
  [[nodiscard]] const std::string &splitPipeline(bool located = false) const noexcept {
    return located ? locatedSplitPipeline_ : splitPipeline_;
  }
  [[nodiscard]] const std::string &reducePipeline() const noexcept { return reducePipeline_; }
  [[nodiscard]] metal::DispatchSize splitGroups(const Dispatch &dispatch) const noexcept;
  [[nodiscard]] metal::DispatchSize reduceGroups(const Dispatch &dispatch) const noexcept;

private:
  friend class PagedAttention;
  AttentionPlan(kv::Layout layout, uint32_t queryHeads, bool sparse, bool sinks, uint32_t workspaceSlots)
      : layout(layout), queryHeads(queryHeads), sparse(sparse), sinks(sinks), workspaceSlots(workspaceSlots) {}
  std::array<Sequence, SPLASH_MAXIMUM_BATCH_WIDTH> sequences_{};
  uint32_t sequenceCount_ = 0;
  std::array<Dispatch, SPLASH_MAXIMUM_BATCH_WIDTH> dispatches_{};
  uint32_t dispatchCount_ = 0;
  uint32_t sparseParts_ = 1;
  std::string splitPipeline_;
  std::string locatedSplitPipeline_;
  std::string reducePipeline_;
};

// A sequence whose rows' block masks become block lists
// (PagedAttention::addBlockLists): entry `sequence` of the command's layout
// (AttentionRows), at most `rows` rows (its bound), the first at position
// `firstPosition`, whose tiles of its bound take the lists from `list` on, a
// tile past its rows an empty one.
struct BlockListRows final {
  uint32_t sequence = 0;
  uint32_t rows = 0;
  uint32_t firstPosition = 0;
  uint32_t list = 0;
};

// Target attention over paged INT8 or BF16 history, one op for every
// command: each layer stages its sequences' queries and stores their K/V in
// their pages (addProjection), then attends them into the out-projection's
// input rows (addAttention, whose reduce gates them), each once for all its
// sequences, whether a decode step's lanes or a prompt
// chunk's, each reading the sequences' rows from the command's layout
// (AttentionRows). A tile reads its history one Page32 at a time, or,
// sparse, the blocks of its list a few at a time; neither changes cache
// ownership or commit semantics. A layer's AttentionVariant selects its
// geometry's kernels: the projection's RoPE, and the window of the plans'
// kernels and of their split counts.
class PagedAttention final {
public:
  // The plan of a command's sequences (their chunks, in row order), whose
  // dispatches each fit `capacity`, a workspace. Each sequence's tiles take
  // the history splits its rows and the pages its tiles read of its history
  // decide (attentionSplits, PagedAttention.cpp), with the device's
  // `pagesPerSplit` (AttentionCalibration). With `int8Activations`
  // on, the plan's queries score as INT8 against INT8 pages (the dense
  // kernels' q8q entries) where some tile's splits read at least the
  // device's `int8QueriesFromPages` pages each: a command's sequences share
  // the choice, as a decode step's lanes do.
  [[nodiscard]] static AttentionPlan plan(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                          kv::Layout layout, const AttentionCalibration &calibration,
                                          Int8Activations int8Activations, AttentionWorkspace capacity,
                                          AttentionVariant variant = {});
  // `plan`'s sequences from the tile that holds each one's last row: their
  // kernels and splits, so each tile computes what it does in `plan`.
  [[nodiscard]] static AttentionPlan lastTiles(const AttentionPlan &plan);

  // The workspace of `slots` tile splits of a geometry's tiles. The runtime
  // owns allocation: a prompt chunk's takes kAttentionSequenceSplits, a decode
  // lane's kAttentionMaximumSplits (its one tile at the most splits, or each
  // of its two, past 8 rows, at most 32).
  [[nodiscard]] static AttentionWorkspace workspace(uint32_t slots, uint32_t queryHeads, kv::Layout layout);
  // Whether the compiled geometry of `queryHeads` over a layout's KV heads
  // (kCompiledAttention) computes attention as a target's layout states it:
  // gated or not, rotating `rotaryPairs` pairs (the pairs of its RoPE table's
  // rows), with `traits`. Throws for a geometry with no kernels.
  [[nodiscard]] static bool compiles(uint32_t queryHeads, kv::Layout layout, bool gated,
                                     uint32_t rotaryPairs, AttentionTraits traits = {});
  // The kernels a geometry's operations dispatch, for tests: the
  // path commit of a layout's pages (addPathCommit: a view's, of the base
  // page, kv::Layout::pageLayout, or the pages' own), the q/k projection of a
  // variant with F32 or bf16 norms (addProjection), and the width of its
  // packed projection rows (q, gates, k and, unless K = V, v).
  [[nodiscard]] static std::string pathCommitKernel(kv::Layout layout);
  [[nodiscard]] static std::string projectionKernel(uint32_t queryHeads, kv::Layout layout,
                                                    AttentionVariant variant, bool float32Norms);
  [[nodiscard]] static uint64_t packedRowWidth(uint32_t queryHeads, kv::Layout layout);

  // A sequence's chunk: `chunkTokens` rows after `logicalPosition`, staged
  // `chunkStride` rows per KV head, its page table `pageTableEntries` long.
  [[nodiscard]] static kv::ChunkedPrefillParams chunkParams(uint64_t logicalPosition, uint32_t chunkTokens,
                                                            uint32_t chunkStride, uint32_t pageTableEntries);

  // The q/k norms and, for a rotated variant, the RoPE of the sequences'
  // packed projection rows (every query head's queries, and a gated
  // geometry's gates, then the K and V heads): their queries staged in
  // `queries` for the attention, each sequence's after the one before it, a
  // KV head's rows its chunk_stride apart ([KV head][row][query head in
  // group][dimension]), and their keys and values written into the pages of
  // `layer`,
  // each sequence's through its page table, in one dispatch before the
  // attention, which reads them there. A row rotates by its packed row's
  // rows of the RoPE tables (ops::RoPE). An unrotated variant reads no RoPE
  // tables; ropeCos and ropeSin may be empty.
  static void addProjection(metal::CommandGraph &graph, metal::MetalBuffer packed, const NormWeights &queryNorm,
                            const NormWeights &keyNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                            metal::MetalBuffer queries, SplashKvLayer layer,
                            std::span<const metal::MetalBuffer> pageTables,
                            std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                            uint32_t queryHeads, kv::Layout layout, AttentionVariant variant = {});
  // The plan's dispatches over the staged queries into the out-projection's
  // input rows (`output`, AttentionOutputRows), which must not alias them,
  // each sequence reading its history where `histories` say: each reduce
  // gates its rows and writes them, and the out-projection's table where
  // output.input is not Plain (it throws when output.scratch cannot hold
  // it), which the returned input names. The plan owns the grids; partials
  // and statistics hold its workspace. A dispatch whose sequences read their
  // layer in two placements (`kv`) runs as a dispatch per run of them that
  // reads one. `sinks` holds the layer's learned sinks, an F32 per query
  // head, for a plan whose reduce adds them (its `sinks`). With rows' tree,
  // each sequence is a decode lane's block of at most 32 rows whose rows
  // attend their paths (SplashAttentionParams::trees). An output of each
  // sequence's last row takes the plan of its last tiles (lastTiles).
  static PreparedInput addAttention(metal::CommandGraph &graph, const AttentionPlan &plan,
                                    metal::MetalBuffer queries, const metal::MetalBuffer &partials,
                                    const metal::MetalBuffer &statistics,
                                    std::span<const kv::ChunkedPrefillParams> sequences,
                                    std::span<const AttentionHistory> histories, const AttentionRows &rows,
                                    const AttentionOutputRows &output, metal::MetalBuffer sinks = {});
  // One dispatch of the block lists of up to a batch of sequences of a
  // command's rows (`rows`, whose tree it does not read), whose block masks
  // are rows of `mask`, one a packed row, `maskWords` words each
  // (metal/abi/PagedAttention.h) that cover each sequence's history: each
  // sequence's tiles of kAttentionTileRows rows, its tile t's list into list
  // blocks.list + its list + t. A list holds at most blocks.stride entries,
  // which the masks' rows must keep to.
  static void addBlockLists(metal::CommandGraph &graph, const metal::MetalBuffer &mask, uint32_t maskWords,
                            std::span<const BlockListRows> sequences, const AttentionRows &rows,
                            const AttentionBlocks &blocks);
  // Stages one layer's history for a prefill that reads it apart from the
  // pool (SplashKvStageParams, kernels/shared/kv_stage.metal): copies the K/V
  // of pages [firstPage, firstPage + pages) of poolTable, in the pool's layer
  // poolLayer, to the same pages of stagedTable, in the staging storage's one
  // layer stagedLayer; a pool entry that is SPLASH_KV_PAGE_ABSENT is left to
  // the reads that fill its staging page. Both storages have the layout's
  // heads, dimension and format.
  static void addStageLayer(metal::CommandGraph &graph, SplashKvLayer poolLayer, metal::MetalBuffer poolTable,
                            SplashKvLayer stagedLayer, metal::MetalBuffer stagedTable, uint32_t firstPage,
                            uint32_t pages, kv::Layout layout);
  // The commit of each lane's accepted path after a decode step stored its
  // block's rows at the slots of their rows (SplashKvPathCommitParams): in
  // every attention layer of `layout`, in extents of extentPages pages, the
  // path's row at depth k moves from committed[lane] plus its row to
  // committed[lane] plus k, through the lane's page table, which holds the
  // slots of laneRows rows from committed[lane], the most rows a lane's
  // block held. `paths` holds each lane's path (a row mask, metal/abi/
  // VerifyTree.h), as acceptance wrote it; a chain's moves nothing.
  static void addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                            std::span<const metal::MetalBuffer> pageTables, std::span<const uint32_t> committed,
                            uint32_t laneRows, const metal::MetalBuffer &paths);
  // addProjection's query heads alone, of packed rows whose K and V heads are
  // never read: a query that attends keys and values already in the pages
  // (Gemma 4's MTP drafter), which it writes nothing into.
  static void addQueries(metal::CommandGraph &graph, metal::MetalBuffer packed, const NormWeights &queryNorm,
                         metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin, metal::MetalBuffer queries,
                         SplashKvLayer layer, std::span<const metal::MetalBuffer> pageTables,
                         std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                         uint32_t queryHeads, kv::Layout layout, AttentionVariant variant = {});

private:
  // Gathers a plan's sequences into dispatches that fit its workspace.
  static void group(AttentionPlan &plan);
};

} // namespace splash::ops
