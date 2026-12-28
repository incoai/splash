#pragma once

// Picks the blocks that the rows of a block-sparse attention attend.

#include "metal/CommandGraph.hpp"
#include "metal/abi/BlockIndexer.h"
#include "ops/LaneRows.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// Entry l of `tables` is lane l's index table, with an entry per logical page; the index lies `offset` bytes into the
// plane each entry names.
struct BlockIndex final {
  LaneTable tables;
  uint32_t offset = 0;
};

// The rows attend sparsely past topBlocks complete blocks. A row has maskWords words of bitmap and a score for each of
// their bits, which cover its complete blocks and its tail.
struct IndexerSequence final {
  uint32_t rows = 0;
  uint32_t firstPosition = 0;
  metal::MetalBuffer indexTable;
  uint32_t indexOffset = 0;
  uint32_t topBlocks = 0;
  uint32_t maskWords = 0;
  [[nodiscard]] uint32_t scoreStride() const noexcept { return maskWords * 32; }
};

// The blocks a prompt sequence's rows complete, pooled from the rows' raw keys and from the pending keys of the tokens
// before its first row.
struct IndexerSequenceBlocks final {
  metal::MetalBuffer records;  // `count` BlockIndexerBlock
  uint32_t count = 0;
  metal::MetalBuffer keys;     // bf16 rows of BLOCK_INDEXER_DIMENSION
  metal::MetalBuffer pending;  // BLOCK_INDEXER_PENDING such rows
};

// The blocks a verify step's lanes may complete: lane l has counts[l] records from record l * laneRecords on, and its
// pending keys pendingOffset bytes into entry l of `states`.
struct IndexerBlocks final {
  metal::MetalBuffer records;
  std::span<const uint32_t> counts;
  uint32_t laneRecords = 0;
  metal::MetalBuffer keys;
  LaneTable states;
  uint32_t pendingOffset = 0;
};

// Lane l has 1 to laneCap rows in `laneRows`, each row's place in the lane's tree in `tree`, and its anchor at logical
// position anchors[l].
struct IndexerTreeRows final {
  metal::MetalBuffer laneRows;
  metal::MetalBuffer tree;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
  std::span<const uint32_t> anchors;
  BlockIndex index;
  uint32_t topBlocks = 0;
  uint32_t maskWords = 0;
  uint32_t scoreStrideOverride = 0;
  [[nodiscard]] uint32_t scoreStride() const noexcept {
    return scoreStrideOverride ? scoreStrideOverride : maskWords * 32;
  }
};

struct IndexerSuperBoxBuild final {
  LaneTable indexTables;
  LaneTable superBoxes;
  uint32_t layers = 0;
  uint32_t indexLayerBytes = 0;
  uint32_t sboxLayerStride = 0;
  std::span<const uint32_t> startSbox;
  std::span<const uint32_t> endSbox;
};

struct IndexerSuperBoxes final {
  LaneTable superBoxes;
  uint32_t layerOffset = 0;
  metal::MetalBuffer selectedSboxes;
  uint32_t thresholdBlocks = BLOCK_INDEXER_SBOX_THRESHOLD_BLOCKS;
  uint32_t topUb = BLOCK_INDEXER_SBOX_TOP_UB;
  uint32_t topMid = BLOCK_INDEXER_SBOX_TOP_MID;
};

// In every attention layer of a step. A fold names one lane and no index table.
struct IndexerCommit final {
  metal::MetalBuffer keys;       // raw keys, a layer's layerRows rows after the last one's
  metal::MetalBuffer blockKeys;  // addTreePool's, laid out as `keys`
  uint32_t layers = 0;
  uint32_t layerRows = 0;
  metal::MetalBuffer paths;      // a row mask per lane
  metal::MetalBuffer laneRows;
  std::span<const uint32_t> anchors;
  std::span<const metal::MetalBuffer> statesIn;
  std::span<const metal::MetalBuffer> statesOut;
  uint32_t pendingOffset = 0;    // of the pending keys of every layer, in bytes into a state
  std::span<const metal::MetalBuffer> indexTables;
  uint32_t indexLayerBytes = 0;  // from one attention layer's index to the next one's in a page's plane
};

struct BlockIndexer final {
  // A block that the last row ends included.
  [[nodiscard]] static constexpr uint64_t completeBlocks(uint64_t firstPosition, uint32_t rows) noexcept {
    return (firstPosition + rows) / BLOCK_INDEXER_BLOCK;
  }
  // Whether any of the rows has more than topBlocks complete blocks.
  [[nodiscard]] static bool sparse(uint32_t firstPosition, uint32_t rows, uint32_t topBlocks) noexcept {
    return completeBlocks(firstPosition, rows) > topBlocks;
  }
  // The query heads are normalized and rotated, the keys raw bf16, each at its packed row.
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                         const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                         metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer layout,
                         const LayoutRows &rows);
  // For dense steps, which skip query projection.
  static void addProjectKeys(metal::CommandGraph &graph, metal::MetalBuffer key, metal::MetalBuffer keys,
                             metal::MetalBuffer layout, const LayoutRows &rows);
  // ropeScale must be that of the queries' tables: YaRN's attention factor, or 1.
  static void addPool(metal::CommandGraph &graph, const IndexerSequenceBlocks &blocks, const NormWeights &keyNorm,
                      metal::MetalBuffer inverseFrequencies, float ropeScale, const IndexerSequence &sequence);
  // The keys and query heads that a selection by codes holds, and the bytes of their codes, scales and limits.
  [[nodiscard]] static constexpr uint64_t codeEntries(uint32_t rows, uint32_t scoreStride) noexcept {
    return scoreStride + (uint64_t{rows} + 15) / 16 * 16 * BLOCK_INDEXER_HEADS;
  }
  [[nodiscard]] static constexpr uint64_t codeBytes(uint32_t rows, uint32_t scoreStride) noexcept {
    return codeEntries(rows, scoreStride) * (BLOCK_INDEXER_DIMENSION + sizeof(float)) +
           BLOCK_INDEXER_CODE_GROUPS * 2 * sizeof(float);
  }
  // In batches of the scoreRows rows that `scores` holds. byCodes ranks by codeBytes() of INT8 codes at its front, then
  // by bf16.
  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer scores,
                        uint32_t scoreRows, metal::MetalBuffer mask, const IndexerSequence &sequence, bool byCodes);
  // Pools the block each row of a verify step completes into the row's block key. None goes into the index here.
  static void addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                          const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                          const IndexerTreeRows &rows);
  // addProject and addTreePool in one dispatch, whose pool reads the raw keys as the bf16 the projection writes.
  static void addTreeProjectPool(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                                 const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                                 metal::MetalBuffer queries, const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                                 const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                                 const IndexerTreeRows &rows);
  // Once the largest lane's anchor has more complete blocks than this, tree selection shards its radix passes across
  // GPU cores and needs selectScratchRowBytes() of scratch for each row of the step.
  static constexpr uint32_t kShardedSelectBlocks = 32768;
  [[nodiscard]] static constexpr uint64_t selectScratchRowBytes() noexcept {
    return BLOCK_INDEXER_SELECT_SCRATCH_ROW_BYTES;
  }
  // Verify rows past the anchor do not count, so a runtime of a context that cannot reach it reserves no scratch.
  [[nodiscard]] static constexpr bool shardsSelection(uint64_t contextTokens) noexcept {
    return contextTokens / BLOCK_INDEXER_BLOCK > kShardedSelectBlocks;
  }
  // Builds outward-rounded int8 [lo, hi] + float32 scale Level-2 super-boxes for [startSbox[l], endSbox[l]).
  static void addBuildSuperBoxes(metal::CommandGraph &graph, const IndexerSuperBoxBuild &build);
  // Scores the rows against the index and against the block keys of blocks their own paths complete. `rowMasks` gets a
  // word per row, the rows of its lane's block that it attends.
  static void addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer blockKeys,
                            metal::MetalBuffer scores, metal::MetalBuffer mask, metal::MetalBuffer rowMasks,
                            const IndexerTreeRows &rows, metal::MetalBuffer selectScratch = {},
                            const IndexerSuperBoxes *superBoxes = nullptr);
  // The selection of addTreeSelect alone, over scores that the rows already hold.
  static void addTreeRank(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer mask,
                          metal::MetalBuffer rowMasks, const IndexerTreeRows &rows,
                          metal::MetalBuffer selectScratch = {});
  // Keeps the keys of the block that a sequence's first `retained` rows leave open. `pendingIn` holds those from before
  // the rows.
  static void addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer pendingIn,
                         metal::MetalBuffer pendingOut, uint32_t firstPosition, uint32_t retained);
  // Writes the blocks each accepted path completes into every layer's index, and each lane's pending keys after its
  // path.
  static void addCommit(metal::CommandGraph &graph, const IndexerCommit &commit);
  // Writes the one lane's pending keys after its path's first `pathRows` rows, bit for bit as addCommit would for just
  // those. A shorter path leaves the fold as it was.
  static void addFold(metal::CommandGraph &graph, const IndexerCommit &fold, uint32_t pathRows);
};

} // namespace splash::ops
