#include "ops/BlockIndexer.hpp"

#include "metal/abi/BlockIndexer.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/RoPE.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace splash::ops {

// The kernels bind each lane's buffers, eight (metal/kernels/common/lane_bindings.h).
static_assert(SPLASH_MAXIMUM_BATCH_WIDTH == 8, "the lane bindings name eight lanes");

namespace {

constexpr uint64_t kKeyBytes = BLOCK_INDEXER_DIMENSION * sizeof(uint16_t);
constexpr uint64_t kPendingBytes = BLOCK_INDEXER_PENDING * kKeyBytes;

// The parameters of a prompt sequence's dispatches.
BlockIndexerSequenceParams sequenceParams(const IndexerSequence &sequence) {
  if (!sequence.rows) throw std::invalid_argument("invalid indexer sequence");
  return {.first_position = sequence.firstPosition,
          .rows = sequence.rows,
          .blocks = 0,
          .row_offset = 0,
          .top_blocks = sequence.topBlocks,
          .mask_words = sequence.maskWords,
          .score_stride = sequence.scoreStride,
          .index_offset = sequence.indexOffset,
          .rope_scale = 0.0F,
          .select_shards = 1,
          .union_cap = sequence.unionCap,
          .union_candidates = 0};
}

// The parameters of a selection over `sequence`, whose rows shard across
// threadgroups past kShardedSelectBlocks blocks of history where the caller
// supplies the sharded scratch.
BlockIndexerSequenceParams selectParams(const IndexerSequence &sequence, uint32_t scoreRows,
                                        const metal::MetalBuffer &selectScratch) {
  BlockIndexerSequenceParams params = sequenceParams(sequence);
  if (!scoreRows || !sequence.topBlocks || !sequence.maskWords)
    throw std::invalid_argument("invalid indexer selection");
  const auto blocks =
      static_cast<uint32_t>(BlockIndexer::completeBlocks(sequence.firstPosition, sequence.rows));
  // A row's scores hold each complete block before it, and its bitmap those
  // and its tail block: the kernels write no further.
  if (sequence.scoreStride < blocks || uint64_t{sequence.maskWords} * 32 <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  const uint64_t history = sequence.firstPosition / BLOCK_INDEXER_BLOCK;
  if (selectScratch && history > BlockIndexer::kShardedSelectBlocks) {
    requireBytes(selectScratch,
                 uint64_t{std::min(scoreRows, sequence.rows)} * BlockIndexer::selectScratchRowBytes(),
                 "indexer select scratch");
    const uint64_t words = (blocks + BLOCK_INDEXER_TILE_SLACK) / 32 + 1;
    const uint32_t byBlocks = static_cast<uint32_t>(history / 1024);
    const uint32_t byWords = static_cast<uint32_t>(words / 4);
    params.select_shards = std::clamp(std::min<uint32_t>(byBlocks, BLOCK_INDEXER_SELECT_MAX_SHARDS), 1U,
                                      std::max<uint32_t>(byWords, 1U));
  }
  return params;
}

// A batch's selection: one threadgroup a row, or the four sharded passes,
// and then, with a union cap, the tile's pruning. A graph that prepares
// pipelines creates both selection forms, as a chunk's history picks one or
// the other.
void addSelection(metal::CommandGraph &graph, const metal::MetalBuffer &scores, const metal::MetalBuffer &mask,
                  const BlockIndexerSequenceParams &params, const metal::MetalBuffer &selectScratch) {
  if (params.select_shards > 1) {
    const metal::DispatchSize shards{params.select_shards, params.rows, 1};
    const metal::DispatchSize threads{BLOCK_INDEXER_SELECT_SHARD_THREADS, 1, 1};
    graph.add("block_indexer_select_hist", {scores, selectScratch}, params, shards, threads);
    graph.add("block_indexer_select_thresh", {selectScratch}, params, {params.rows, 1, 1}, threads);
    graph.add("block_indexer_select_gather", {scores, mask, selectScratch}, params, shards, threads);
    graph.add("block_indexer_select_rank", {scores, mask, selectScratch}, params, {params.rows, 1, 1}, threads);
    graph.alternate("block_indexer_select");
  } else {
    graph.add("block_indexer_select", {scores, mask}, params, {params.rows, 1, 1},
              {BLOCK_INDEXER_SELECT_THREADS, 1, 1});
    graph.alternate("block_indexer_select_hist");
    graph.alternate("block_indexer_select_thresh");
    graph.alternate("block_indexer_select_gather");
    graph.alternate("block_indexer_select_rank");
  }
  // The tile's union cap, after the rows the batch selected, while the
  // scores that rank them are still live. The selection scratch, when the
  // batch has one, holds each tile's candidates (block, value) so that the
  // cap ranks them once instead of re-reading the mask and scores.
  if (params.union_cap) {
    BlockIndexerSequenceParams cap = params;
    if (selectScratch && selectScratch.sizeBytes() >= uint64_t{params.rows} * BlockIndexer::selectScratchRowBytes())
      cap.union_candidates = BLOCK_INDEXER_SELECT_MAX_CANDIDATES;
    const metal::MetalBuffer &ranking = cap.union_candidates ? selectScratch : scores;
    graph.add("block_indexer_union_cap", {scores, mask, ranking}, cap,
              {(params.rows + SPLASH_ATTENTION_TILE_ROWS - 1) / SPLASH_ATTENTION_TILE_ROWS, 1, 1},
              {BLOCK_INDEXER_SELECT_SHARD_THREADS, 1, 1});
  }
}

// The parameters a verify step's dispatches share: its lanes' anchors, and
// its rows' lanes and places on the device.
BlockIndexerTreeParams treeParams(const IndexerTreeRows &rows) {
  const auto lanes = static_cast<uint32_t>(rows.anchors.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || rows.index.tables.size() != lanes || !rows.laneCap ||
      rows.laneCap > SPLASH_TARGET_VERIFY_ROWS || rows.rows < lanes || rows.rows > uint64_t{lanes} * rows.laneCap)
    throw std::invalid_argument("invalid indexer tree rows");
  requireBytes(rows.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "indexer lane rows");
  requireBytes(rows.tree, uint64_t{rows.rows} * sizeof(SplashTreeRow), "indexer tree rows");
  BlockIndexerTreeParams params{.lanes = lanes,
                                .first_position = {},
                                .counts = {},
                                .lane_records = 0,
                                .top_blocks = rows.topBlocks,
                                .mask_words = rows.maskWords,
                                .score_stride = rows.scoreStride,
                                .index_offset = rows.index.offset,
                                .rope_scale = 0.0F,
                                .select_shards = 1};
  std::ranges::copy(rows.anchors, std::begin(params.first_position));
  return params;
}

} // namespace

void BlockIndexer::addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                              const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                              metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer layout,
                              const LayoutRows &rows) {
  requireLayoutRows(rows);
  if (!queryNorm.float32) throw std::invalid_argument("the indexer query norm is not F32");
  const uint64_t count = rows.rows;
  requireBytes(query, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query");
  requireBytes(key, count * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer key");
  requireBytes(queryNorm.buffer, BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query norm");
  requireBytes(ropeCos, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE cosine");
  requireBytes(ropeSin, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE sine");
  requireBytes(queries, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t), "indexer queries");
  requireBytes(keys, count * kKeyBytes, "indexer keys");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "indexer layout");
  graph.add("block_indexer_project",
            {std::move(query), std::move(key), queryNorm.buffer, std::move(ropeCos), std::move(ropeSin),
             std::move(queries), std::move(keys), std::move(layout)},
            BlockIndexerProjectParams{.sequences = rows.sequences, .rows = rows.rows},
            {rows.bound, BLOCK_INDEXER_HEADS + 1, rows.sequences}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addProjectKeys(metal::CommandGraph &graph, metal::MetalBuffer key, metal::MetalBuffer keys,
                                  metal::MetalBuffer layout, const LayoutRows &rows) {
  requireLayoutRows(rows);
  const uint64_t count = rows.rows;
  requireBytes(key, count * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer key");
  requireBytes(keys, count * kKeyBytes, "indexer keys");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "indexer layout");
  graph.add("block_indexer_project_keys", {std::move(key), std::move(keys), std::move(layout)},
            BlockIndexerProjectParams{.sequences = rows.sequences, .rows = rows.rows},
            {rows.bound, rows.sequences, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addPool(metal::CommandGraph &graph, const IndexerSequenceBlocks &blocks,
                           const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                           const IndexerSequence &sequence) {
  BlockIndexerSequenceParams params = sequenceParams(sequence);
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  // A sequence's rows complete at most the blocks its last row ends, the
  // first of them reaching back into its pending keys.
  if (blocks.count > completeBlocks(sequence.firstPosition, sequence.rows) -
                         sequence.firstPosition / BLOCK_INDEXER_BLOCK)
    throw std::invalid_argument("an indexer sequence's blocks are not its rows'");
  if (!blocks.count) return;
  requireBytes(blocks.records, uint64_t{blocks.count} * sizeof(BlockIndexerBlock), "indexer block");
  requireBytes(blocks.pending, kPendingBytes, "indexer pending keys");
  requireBytes(blocks.keys, uint64_t{sequence.rows} * kKeyBytes, "indexer keys");
  params.blocks = blocks.count;
  params.rope_scale = ropeScale;
  graph.add("block_indexer_pool",
            {blocks.records, blocks.keys, blocks.pending, keyNorm.buffer, std::move(inverseFrequencies),
             sequence.indexTable},
            params, {blocks.count, 1, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer scores,
                             uint32_t scoreRows, metal::MetalBuffer mask, const IndexerSequence &sequence,
                             metal::MetalBuffer selectScratch) {
  const BlockIndexerSequenceParams params = selectParams(sequence, scoreRows, selectScratch);
  const auto blocks = static_cast<uint32_t>(completeBlocks(sequence.firstPosition, sequence.rows));
  requireBytes(queries, uint64_t{sequence.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(scores, uint64_t{std::min(scoreRows, sequence.rows)} * sequence.scoreStride * sizeof(float),
               "indexer score");
  requireBytes(mask, uint64_t{sequence.rows} * sequence.maskWords * sizeof(uint32_t), "indexer bitmap");
  // The rows in batches of the scratch's rows.
  for (uint32_t offset = 0; offset < sequence.rows; offset += scoreRows) {
    const uint32_t rows = std::min(scoreRows, sequence.rows - offset);
    BlockIndexerSequenceParams batch = params;
    batch.row_offset = offset;
    batch.rows = rows;
    graph.add("block_indexer_score", {queries, sequence.indexTable, scores}, batch,
              {(blocks + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS,
               (rows + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS, 1},
              {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
    addSelection(graph, scores, mask, batch, selectScratch);
  }
}

void BlockIndexer::addRank(metal::CommandGraph &graph, metal::MetalBuffer scores, uint32_t scoreRows,
                           metal::MetalBuffer mask, const IndexerSequence &sequence,
                           metal::MetalBuffer selectScratch) {
  const BlockIndexerSequenceParams params = selectParams(sequence, scoreRows, selectScratch);
  requireBytes(scores, uint64_t{std::min(scoreRows, sequence.rows)} * sequence.scoreStride * sizeof(float),
               "indexer score");
  requireBytes(mask, uint64_t{sequence.rows} * sequence.maskWords * sizeof(uint32_t), "indexer bitmap");
  for (uint32_t offset = 0; offset < sequence.rows; offset += scoreRows) {
    BlockIndexerSequenceParams batch = params;
    batch.row_offset = offset;
    batch.rows = std::min(scoreRows, sequence.rows - offset);
    addSelection(graph, scores, mask, batch, selectScratch);
  }
}

namespace {
// A verify step's pool parameters (addTreePool's), its blocks' records
// checked against its rows.
BlockIndexerTreeParams treePoolParams(const IndexerBlocks &blocks, metal::MetalBuffer blockKeys, float ropeScale,
                                      const IndexerTreeRows &rows) {
  BlockIndexerTreeParams params = treeParams(rows);
  if (blocks.counts.size() != params.lanes || blocks.pending.size() != params.lanes || !blocks.laneRecords)
    throw std::invalid_argument("invalid indexer blocks");
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  params.lane_records = blocks.laneRecords;
  params.rope_scale = ropeScale;
  for (uint32_t lane = 0; lane < params.lanes; ++lane) {
    // A lane's records hold every block a path of its most rows may
    // complete, from its anchor's block on.
    const uint32_t anchor = rows.anchors[lane], count = blocks.counts[lane];
    if (count > blocks.laneRecords ||
        count < BlockIndexer::completeBlocks(anchor, rows.laneCap) - anchor / BLOCK_INDEXER_BLOCK)
      throw std::invalid_argument("an indexer lane's blocks are not its rows'");
    requireBytes(blocks.records, (uint64_t{blocks.laneRecords} * lane + count) * sizeof(BlockIndexerBlock),
                 "indexer block");
    requireBytes(blocks.pending[lane], kPendingBytes, "indexer pending keys");
    params.counts[lane] = count;
  }
  requireBytes(blocks.keys, uint64_t{rows.rows} * kKeyBytes, "indexer keys");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "indexer block keys");
  return params;
}
} // namespace

void BlockIndexer::addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                               const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                               const IndexerTreeRows &rows) {
  const BlockIndexerTreeParams params = treePoolParams(blocks, blockKeys, ropeScale, rows);
  const auto pending = laneBindings(blocks.pending);
  graph.add("block_indexer_pool_tree",
            {blocks.records, blocks.keys, rows.tree, rows.laneRows, pending[0], pending[1], pending[2], pending[3],
             pending[4], pending[5], pending[6], pending[7], keyNorm.buffer, std::move(inverseFrequencies),
             std::move(blockKeys)},
            params, {rows.laneCap, params.lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addTreeProjectPool(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                                      const NormWeights &queryNorm, metal::MetalBuffer ropeCos,
                                      metal::MetalBuffer ropeSin, metal::MetalBuffer queries,
                                      const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                                      const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies,
                                      float ropeScale, const IndexerTreeRows &rows) {
  const BlockIndexerTreeParams tree = treePoolParams(blocks, blockKeys, ropeScale, rows);
  if (!queryNorm.float32) throw std::invalid_argument("the indexer query norm is not F32");
  const uint64_t count = rows.rows;
  requireBytes(query, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query");
  requireBytes(key, count * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer key");
  requireBytes(queryNorm.buffer, BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query norm");
  requireBytes(ropeCos, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE cosine");
  requireBytes(ropeSin, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE sine");
  requireBytes(queries, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t), "indexer queries");
  const auto pending = laneBindings(blocks.pending);
  // Heads past the key's pool: the queries' heads, the key's, then the pool.
  graph.add("block_indexer_project_pool_tree",
            {std::move(query), std::move(key), queryNorm.buffer, std::move(ropeCos), std::move(ropeSin),
             std::move(queries), blocks.keys, rows.laneRows, blocks.records, rows.tree, pending[0], pending[1],
             pending[2], pending[3], pending[4], pending[5], pending[6], pending[7], keyNorm.buffer,
             std::move(inverseFrequencies), std::move(blockKeys)},
            BlockIndexerTreeProjectParams{.tree = tree, .rows = rows.rows},
            {rows.laneCap, BLOCK_INDEXER_HEADS + 2, tree.lanes}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

namespace {
// The largest lane's complete blocks before its anchor, and the most blocks
// a row of the step's scores and bitmaps hold (each complete block before
// it, its tail block and the blocks of its lane's slots up to its own).
std::pair<uint32_t, uint32_t> treeHistory(const IndexerTreeRows &rows) {
  uint32_t blocks = 0, history = 0;
  for (const uint32_t anchor : rows.anchors) {
    blocks = std::max(blocks, static_cast<uint32_t>(BlockIndexer::completeBlocks(anchor, rows.laneCap)));
    history = std::max(history, anchor / BLOCK_INDEXER_BLOCK);
  }
  return {history, blocks};
}
} // namespace

void BlockIndexer::addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer blockKeys,
                                 metal::MetalBuffer scores, metal::MetalBuffer mask, metal::MetalBuffer rowMasks,
                                 const IndexerTreeRows &rows, metal::MetalBuffer selectScratch) {
  const BlockIndexerTreeParams params = treeParams(rows);
  const auto [history, blocks] = treeHistory(rows);
  if (rows.scoreStride < blocks) throw std::invalid_argument("indexer scores narrower than the rows' history");
  requireBytes(queries, uint64_t{rows.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "indexer block keys");
  requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride * sizeof(float), "indexer score");
  const auto tables = laneBindings(rows.index.tables);
  // The history's tiles, then each row of tiles' last, the step's own blocks.
  graph.add("block_indexer_score_tree",
            {std::move(queries), std::move(blockKeys), rows.tree, rows.laneRows,
             tables[0], tables[1], tables[2], tables[3], tables[4], tables[5], tables[6], tables[7], scores},
            params,
            {(history + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS + 1,
             (rows.laneCap + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS, params.lanes},
            {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
  addTreeRank(graph, std::move(scores), std::move(mask), std::move(rowMasks), rows, std::move(selectScratch));
}

void BlockIndexer::addTreeRank(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer mask,
                               metal::MetalBuffer rowMasks, const IndexerTreeRows &rows,
                               metal::MetalBuffer selectScratch) {
  BlockIndexerTreeParams params = treeParams(rows);
  if (!rows.topBlocks || !rows.maskWords) throw std::invalid_argument("invalid indexer selection");
  const auto [history, blocks] = treeHistory(rows);
  if (rows.scoreStride < blocks || uint64_t{rows.maskWords} * 32 <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride * sizeof(float), "indexer score");
  requireBytes(mask, uint64_t{rows.rows} * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
  requireBytes(rowMasks, uint64_t{rows.rows} * sizeof(uint32_t), "indexer row masks");
  // Shard the radix top-k past kShardedSelectBlocks blocks (128K tokens),
  // where the extra dispatches break even.
  if (selectScratch && history > kShardedSelectBlocks) {
    requireBytes(selectScratch, uint64_t{rows.rows} * selectScratchRowBytes(), "indexer select scratch");
    const uint32_t byRows = std::max<uint32_t>(2u, 64u / std::max<uint32_t>(1u, rows.laneCap * params.lanes));
    const uint32_t byBlocks = std::max<uint32_t>(1u, history / 1024u);
    params.select_shards = std::min<uint32_t>(BLOCK_INDEXER_SELECT_MAX_SHARDS, std::min(byRows, byBlocks));
  }
  if (params.select_shards > 1) {
    graph.add("block_indexer_select_hist_tree", {scores, rows.tree, rows.laneRows, selectScratch}, params,
              {params.select_shards, rows.laneCap, params.lanes}, {BLOCK_INDEXER_SELECT_SHARD_THREADS, 1, 1});
    graph.add("block_indexer_select_thresh_tree", {rows.tree, rows.laneRows, selectScratch}, params,
              {rows.laneCap, params.lanes, 1}, {BLOCK_INDEXER_SELECT_SHARD_THREADS, 1, 1});
    graph.add("block_indexer_select_gather_tree", {scores, rows.tree, rows.laneRows, mask, selectScratch}, params,
              {params.select_shards, rows.laneCap, params.lanes}, {BLOCK_INDEXER_SELECT_SHARD_THREADS, 1, 1});
  }
  const uint32_t selectThreads =
      params.select_shards > 1 ? BLOCK_INDEXER_SELECT_SHARD_THREADS : BLOCK_INDEXER_SELECT_THREADS;
  metal::MetalBuffer scratchBinding = params.select_shards > 1 ? std::move(selectScratch) : scores;
  graph.add("block_indexer_select_tree",
            {scores, rows.tree, rows.laneRows, std::move(mask), std::move(rowMasks), std::move(scratchBinding)},
            params, {rows.laneCap, params.lanes, 1}, {selectThreads, 1, 1});
}

void BlockIndexer::addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer pendingIn,
                              metal::MetalBuffer pendingOut, uint32_t firstPosition, uint32_t retained) {
  requireBytes(keys, uint64_t{retained} * kKeyBytes, "indexer keys");
  requireBytes(pendingIn, kPendingBytes, "indexer pending keys");
  requireBytes(pendingOut, kPendingBytes, "indexer pending keys");
  const BlockIndexerPendingParams params{.first_position = firstPosition, .retained = retained};
  graph.add("block_indexer_pending", {std::move(keys), std::move(pendingIn), std::move(pendingOut)}, params, {1, 1, 1},
            {BLOCK_INDEXER_DIMENSION, 1, 1});
}

namespace {

// The commit of each lane's accepted path (block_indexer_commit), or with
// foldRows a fold of its first foldRows rows, which writes no index:
// addCommit's and addFold's dispatch.
void addPathCommit(metal::CommandGraph &graph, const IndexerCommit &commit, uint32_t foldRows) {
  const auto lanes = static_cast<uint32_t>(commit.anchors.size());
  if (!commit.layers || !commit.layerRows || !lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH ||
      commit.pendingIn.size() != lanes || commit.pendingOut.size() != lanes ||
      commit.indexTables.size() != (foldRows ? 0 : lanes))
    throw std::invalid_argument("invalid indexer commit");
  const uint64_t keyBytes = uint64_t{commit.layers} * commit.layerRows * kKeyBytes;
  requireBytes(commit.keys, keyBytes, "indexer keys");
  requireBytes(commit.blockKeys, keyBytes, "indexer block keys");
  requireBytes(commit.paths, uint64_t{lanes} * sizeof(uint32_t), "indexer accepted paths");
  requireBytes(commit.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "indexer lane rows");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(commit.pendingIn[lane], commit.layers * kPendingBytes, "indexer pending keys");
    requireBytes(commit.pendingOut[lane], commit.layers * kPendingBytes, "indexer pending keys");
  }
  BlockIndexerCommitParams params{.lanes = lanes,
                                  .layer_rows = commit.layerRows,
                                  .index_layer_bytes = commit.indexLayerBytes,
                                  .fold_rows = foldRows,
                                  .first_position = {}};
  std::ranges::copy(commit.anchors, std::begin(params.first_position));
  const auto in = laneBindings(commit.pendingIn), out = laneBindings(commit.pendingOut);
  // A fold binds the keys in place of the index tables, of which it reads
  // nothing.
  const auto tables = laneBindings(foldRows ? std::span(&commit.keys, 1) : commit.indexTables);
  static_assert(4 + 3 * SPLASH_MAXIMUM_BATCH_WIDTH <= metal::kInlineBufferBindings,
                "block indexer commit bindings outgrow the inline binding capacity");
  graph.add("block_indexer_commit",
            {commit.keys, commit.blockKeys, commit.paths, commit.laneRows,
             in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
             out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
             tables[0], tables[1], tables[2], tables[3], tables[4], tables[5], tables[6], tables[7]},
            params, {commit.layers, lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

} // namespace

void BlockIndexer::addCommit(metal::CommandGraph &graph, const IndexerCommit &commit) {
  addPathCommit(graph, commit, 0);
}

void BlockIndexer::addFold(metal::CommandGraph &graph, const IndexerCommit &fold, uint32_t pathRows) {
  // A path is a row mask of a lane's rows, at most 32 of the step's.
  if (fold.anchors.size() != 1 || !pathRows || pathRows > 32) throw std::invalid_argument("invalid indexer fold");
  addPathCommit(graph, fold, pathRows);
}

} // namespace splash::ops
