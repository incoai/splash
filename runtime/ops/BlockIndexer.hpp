#pragma once

// The block indexer of a block-sparse attention (Qwen3.8-Flash-Next's QSA,
// for one), which picks the blocks a full-attention layer's rows attend
// (kernels/shared/block_indexer.metal). Its projections run through
// ops::Linear; a target composes them (model/Qwen4ExpTarget.cpp).

#include "metal/CommandGraph.hpp"
#include "metal/abi/BlockIndexer.h"
#include "ops/LaneRows.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// Where a layer's block index sits for a dispatch's lanes: lane l's pooled
// keys through index table tables[l], an entry per logical page
// (SplashKvPage), `offset` bytes into the index plane each entry names
// (metal/abi/BlockIndexer.h). Every KV page keeps its index in its extent's
// index plane, whatever its form, so an index table has entries of its own
// (kv::PageStorage::writeIndexEntries and indexOffset).
struct BlockIndex final {
  std::span<const metal::MetalBuffer> tables;
  uint32_t offset = 0;
};

// The indexer's rows of a prompt sequence, committed as they run: `rows`
// rows (its queries', keys' and bitmaps' from their first) from logical
// position firstPosition, its index through `indexTable`, `indexOffset`
// bytes into each entry's plane, which attend sparsely past topBlocks
// complete blocks; bitmaps of maskWords words and scores of scoreStride per
// row, which cover each row's complete blocks and its tail.
struct IndexerSequence final {
  uint32_t rows = 0;
  uint32_t firstPosition = 0;
  metal::MetalBuffer indexTable;
  uint32_t indexOffset = 0;
  uint32_t topBlocks = 0;
  uint32_t maskWords = 0;
  uint32_t scoreStride = 0;
  // The most blocks of each eight-row tile's selection the bitmap keeps, by
  // their highest score over the tile's rows (0: every block the rows chose).
  uint32_t unionCap = 0;
};

// The blocks a prompt sequence's rows complete, which the pool pools into
// its index: `count` BlockIndexerBlock records of `records`, from the rows'
// raw keys (`keys`, bf16 rows of BLOCK_INDEXER_DIMENSION as the project
// writes them) and the tokens before its first row from `pending`, its
// pending keys (BLOCK_INDEXER_PENDING bf16 rows).
struct IndexerSequenceBlocks final {
  metal::MetalBuffer records;
  uint32_t count = 0;
  metal::MetalBuffer keys;
  metal::MetalBuffer pending;
};

// The blocks a verify step's lanes' rows may complete, which the tree pool
// pools: lane l's counts[l] BlockIndexerBlock records from record
// l * laneRecords of `records`, of the blocks from its anchor's on that a
// path of its most rows may complete, from the rows' raw keys (`keys`) and
// the tokens before lane l's anchor from pending[l], its pending keys.
struct IndexerBlocks final {
  metal::MetalBuffer records;
  std::span<const uint32_t> counts;
  uint32_t laneRecords = 0;
  metal::MetalBuffer keys;
  std::span<const metal::MetalBuffer> pending;
};

// The indexer's rows of a verify step, whose lanes are blocks of rows from
// their anchors as the step's proposer lays them out on the device
// (metal/abi/VerifyTree.h): each lane's rows of the step's `rows` rows from
// row 0 (SplashLaneRows, in lane order, 1 to laneCap a lane,
// ops::verifyLaneCap) in `laneRows` and every row's place in its lane's tree
// (SplashTreeRow) in `tree`; lane l's anchor at logical position anchors[l];
// and as a sequence's (IndexerSequence) the lanes' index, the budget, and the
// words of a row's bitmap and its scores, a row of each per row of the step.
struct IndexerTreeRows final {
  metal::MetalBuffer laneRows;
  metal::MetalBuffer tree;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
  std::span<const uint32_t> anchors;
  BlockIndex index;
  uint32_t topBlocks = 0;
  uint32_t maskWords = 0;
  uint32_t scoreStride = 0;
};

// The commit after a verify accepted each lane's path, in every attention
// layer of the step: `layers` layers whose raw keys (`keys`) and block keys
// (`blockKeys`, BlockIndexer::addTreePool's) are layerRows rows apart from
// the step's row 0; each lane's accepted path (`paths`, a row mask of its
// rows a lane, metal/abi/VerifyTree.h), its rows on the device
// (`laneRows`), its anchor and its pending keys of every layer before and
// after the step; and each lane's index table, the index of attention layer
// a a * indexLayerBytes into every entry's plane
// (kv::PageStorage::indexLayerBytes). A fold (BlockIndexer::addFold) names
// one lane and no index table.
struct IndexerCommit final {
  metal::MetalBuffer keys;
  metal::MetalBuffer blockKeys;
  uint32_t layers = 0;
  uint32_t layerRows = 0;
  metal::MetalBuffer paths;
  metal::MetalBuffer laneRows;
  std::span<const uint32_t> anchors;
  std::span<const metal::MetalBuffer> pendingIn;
  std::span<const metal::MetalBuffer> pendingOut;
  std::span<const metal::MetalBuffer> indexTables;
  uint32_t indexLayerBytes = 0;
};

struct BlockIndexer final {
  // The complete blocks of BLOCK_INDEXER_BLOCK tokens before the last of
  // `rows` rows from `firstPosition`, its own included.
  [[nodiscard]] static constexpr uint64_t completeBlocks(uint64_t firstPosition, uint32_t rows) noexcept {
    return (firstPosition + rows) / BLOCK_INDEXER_BLOCK;
  }
  // Whether any row of `rows` from `firstPosition` attends sparsely: has
  // more than topBlocks complete blocks.
  [[nodiscard]] static bool sparse(uint32_t firstPosition, uint32_t rows, uint32_t topBlocks) noexcept {
    return completeBlocks(firstPosition, rows) > topBlocks;
  }
  // The indexer's query heads of a command's sequences' rows (a prompt
  // chunk's sequences, or a verify step's lanes) as its layout holds them
  // (`layout`, a SplashLaneRows a sequence, of `rows`), normalized and
  // rotated by each row's RoPE table (bf16 rows of BLOCK_INDEXER_HEADS
  // heads), and the rows' raw keys (bf16), each in its packed row: one
  // dispatch, whose grid spans the sequences' bound.
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                         const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                         metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer layout,
                         const LayoutRows &rows);
  // Raw keys alone (fp32 to bf16), for dense steps that skip query projection.
  static void addProjectKeys(metal::CommandGraph &graph, metal::MetalBuffer key, metal::MetalBuffer keys,
                             metal::MetalBuffer layout, const LayoutRows &rows);
  // The pooled keys of the blocks a prompt sequence's rows complete, into its
  // index, rotated by the target's RoPE of `inverseFrequencies` scaled by
  // ropeScale, as the queries' tables are: YaRN's attention factor, 1
  // without YaRN.
  static void addPool(metal::CommandGraph &graph, const IndexerSequenceBlocks &blocks, const NormWeights &keyNorm,
                      metal::MetalBuffer inverseFrequencies, float ropeScale, const IndexerSequence &sequence);
  // A prompt sequence's rows' scores of their complete blocks' pooled keys
  // and, from them, their bitmaps, in batches of the score scratch's
  // scoreRows rows. Above kShardedSelectBlocks blocks of history, and with
  // `selectScratch` (rows * selectScratchRowBytes()), each row's radix
  // selection shards across threadgroups as a verify's does; the bitmaps are
  // the ones the one-threadgroup select writes. The queries allocation
  // behind a view must hold whole eight-row score tiles: a batch's last
  // tile reads its eight rows from the device buffer, discarding the rows
  // past the batch's, so a caller whose buffer ends at its row count pads
  // it by a tile (as the runtime's query scratch does).
  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer scores,
                        uint32_t scoreRows, metal::MetalBuffer mask, const IndexerSequence &sequence,
                        metal::MetalBuffer selectScratch = {});
  // The selection alone, over scores a sequence's rows already hold: each
  // batch's bitmaps as addSelect writes them, without scoring. The scores
  // buffer holds one batch (scoreRows rows at a time, reused per batch);
  // the mask holds every row's bitmap.
  static void addRank(metal::CommandGraph &graph, metal::MetalBuffer scores, uint32_t scoreRows,
                      metal::MetalBuffer mask, const IndexerSequence &sequence,
                      metal::MetalBuffer selectScratch = {});
  // A verify step's pool: each of its rows that completes a block pools it
  // from its path into its block key (bf16 rows of BLOCK_INDEXER_DIMENSION,
  // a row per row of the step); none goes into the index.
  static void addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                          const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                          const IndexerTreeRows &rows);
  // A verify step's projection (addProject's, its layout the rows') and pool
  // (addTreePool's, its keys the projection's `blocks.keys`) in one dispatch:
  // the pool reads the rows' fp32 raw keys as the bf16 the projection writes.
  static void addTreeProjectPool(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                                 const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                                 metal::MetalBuffer queries, const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                                 const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                                 const IndexerTreeRows &rows);
  // Tree selection shards its radix passes across GPU cores once the largest
  // lane's anchor has more than this many complete blocks (128K tokens), with
  // selectScratchRowBytes() of scratch a row of the step. The queries
  // allocation behind addTreeSelect's view holds whole eight-row score
  // tiles, as addSelect's does.
  static constexpr uint32_t kShardedSelectBlocks = 32768;
  [[nodiscard]] static constexpr uint64_t selectScratchRowBytes() noexcept {
    return BLOCK_INDEXER_SELECT_SCRATCH_ROW_BYTES;
  }
  // The history a prompt must have committed before a prefill chunk's tile
  // union cap applies (IndexerSequence::unionCap): a shorter prompt keeps
  // every block its rows selected, where a fixed budget would be a large
  // share of a short history and a large share of its quality. 32,768 keeps
  // an 8K or 32K prompt bit for bit and pays from 128K. Below it the trade
  // was priced twice (2026-12-10): 16,384 bought ~2.7% of a 32K prompt for a
  // 32K mean KL of 1.6e-2, and 8,192 bought ~2.8% for a 16K KL of 1.9e-2 — a
  // 32K prompt is not attention-bound enough for any gate to clear 5%.
  static constexpr uint64_t kUnionCapHistoryTokens = 32768;
  // Whether a lane's anchor, at most `contextTokens` in, can reach sharded
  // selection: the verify rows past it count in no history, so a context of
  // 128K tokens cannot, and a runtime of such a context reserves no
  // selection scratch.
  [[nodiscard]] static constexpr bool shardsSelection(uint64_t contextTokens) noexcept {
    return contextTokens / BLOCK_INDEXER_BLOCK > kShardedSelectBlocks;
  }
  // A verify step's scores and bitmaps: each row's of the blocks complete
  // before its anchor from the index and of those its path completes from
  // the step's block keys (addTreePool's), and its bitmap of the blocks of
  // K/V slots it reads with its row mask (a word per row of the step) of
  // its block's rows it attends (ops::AttentionBlocks::rowMasks). With
  // `selectScratch` (rows * selectScratchRowBytes()), long-context selection
  // shards its radix passes across GPU cores.
  static void addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer blockKeys,
                            metal::MetalBuffer scores, metal::MetalBuffer mask, metal::MetalBuffer rowMasks,
                            const IndexerTreeRows &rows, metal::MetalBuffer selectScratch = {});
  // The selection passes of addTreeSelect alone, over scores a row already
  // holds: each row's bitmap and row mask, sharded as addTreeSelect's are.
  static void addTreeRank(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer mask,
                          metal::MetalBuffer rowMasks, const IndexerTreeRows &rows,
                          metal::MetalBuffer selectScratch = {});
  // A sequence's pending keys of one layer after its first `retained` rows
  // from `firstPosition`, of which `keys` holds the raw keys: those of the
  // block they leave open, from `keys` and `pendingIn`, its pending keys
  // before them.
  static void addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer pendingIn,
                         metal::MetalBuffer pendingOut, uint32_t firstPosition, uint32_t retained);
  // The commit after a verify accepted each lane's path: the block keys of
  // the blocks the path's rows complete into each layer's index, and the
  // lane's pending keys of each layer after the path.
  static void addCommit(metal::CommandGraph &graph, const IndexerCommit &commit);
  // A decode capture's fold of `fold`'s one lane: its pending keys of each
  // layer after its path's first `pathRows` rows, from its pending keys
  // before the step into fold.pendingOut, bit for bit those addCommit
  // writes where the lane retained exactly those rows, by the same kernel.
  // The index is the lane's commit's to write. A path of fewer rows leaves
  // the fold as it was.
  static void addFold(metal::CommandGraph &graph, const IndexerCommit &fold, uint32_t pathRows);
};

} // namespace splash::ops
