#include "ops/BlockIndexer.hpp"

#include "metal/abi/BlockIndexer.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/RoPE.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint64_t kKeyBytes = BLOCK_INDEXER_DIMENSION * sizeof(uint16_t);
constexpr uint64_t kPendingBytes = BLOCK_INDEXER_PENDING * kKeyBytes;

// A score threadgroup loops over a run of its row tile's steps of
// BLOCK_INDEXER_SCORE_BLOCKS blocks, at most kScoreSteps, as few as leave the
// dispatch kScoreGroups threadgroups: the threadgroups of each of `rowTiles`
// row tiles over `blockTiles` steps (the score kernels' grid x), none for no
// step. Both are the same on every GPU (#1088): kScoreGroups keeps an
// 80-core Ultra fed at 32K tokens, whose history is 256 steps, a step a
// threadgroup, and a longer history loops up to kScoreSteps steps a
// threadgroup before the dispatch grows.
constexpr uint64_t kScoreSteps = 8, kScoreGroups = 256;
uint32_t scoreGroups(uint32_t rowTiles, uint32_t blockTiles) {
  const uint64_t steps =
      std::clamp<uint64_t>((uint64_t{rowTiles} * blockTiles + kScoreGroups - 1) / kScoreGroups, 1, kScoreSteps);
  return static_cast<uint32_t>((blockTiles + steps - 1) / steps);
}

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
          .precise = 0,
          .rope_scale = 0.0F};
}

// The parameters a verify step's dispatches share: its lanes' anchors, and
// its rows' lanes and places on the device.
BlockIndexerTreeParams treeParams(const IndexerTreeRows &rows, bool precise = false) {
  const auto lanes = static_cast<uint32_t>(rows.anchors.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !rows.laneCap || rows.laneCap > SPLASH_TARGET_VERIFY_ROWS ||
      rows.rows < lanes || rows.rows > uint64_t{lanes} * rows.laneCap)
    throw std::invalid_argument("invalid indexer tree rows");
  requireLaneTable(rows.index.tables, lanes, {{0, "indexer index table"}});
  requireBytes(rows.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "indexer lane rows");
  requireBytes(rows.tree, uint64_t{rows.rows} * sizeof(SplashTreeRow), "indexer tree rows");
  BlockIndexerTreeParams params{.lanes = lanes,
                                .first_position = {},
                                .counts = {},
                                .lane_records = 0,
                                .pending_offset = 0,
                                .top_blocks = rows.topBlocks,
                                .mask_words = rows.maskWords,
                                .score_stride = rows.scoreStride,
                                .index_offset = rows.index.offset,
                                .precise = precise ? 1u : 0u,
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
  requireDefaultEpsilon(queryNorm, "indexer query norm");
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
                           const IndexerSequence &sequence, bool precise) {
  BlockIndexerSequenceParams params = sequenceParams(sequence);
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  requireDefaultEpsilon(keyNorm, "indexer key norm");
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
  params.precise = precise ? 1u : 0u;
  params.rope_scale = ropeScale;
  graph.add("block_indexer_pool",
            {blocks.records, blocks.keys, blocks.pending, keyNorm.buffer, std::move(inverseFrequencies),
             sequence.indexTable},
            params, {blocks.count, 1, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer scores,
                             uint32_t scoreRows, metal::MetalBuffer mask, const IndexerSequence &sequence,
                             bool smallSelect) {
  BlockIndexerSequenceParams params = sequenceParams(sequence);
  if (!scoreRows || !sequence.topBlocks || !sequence.maskWords) throw std::invalid_argument("invalid indexer selection");
  const auto blocks = static_cast<uint32_t>(completeBlocks(sequence.firstPosition, sequence.rows));
  // A row's scores hold each complete block before it, and its bitmap those
  // and its tail block: the kernels write no further.
  if (sequence.scoreStride < blocks || uint64_t{sequence.maskWords} * 32 <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  requireBytes(queries, uint64_t{sequence.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(scores, uint64_t{std::min(scoreRows, sequence.rows)} * sequence.scoreStride * sizeof(float),
               "indexer score");
  requireBytes(mask, uint64_t{sequence.rows} * sequence.maskWords * sizeof(uint32_t), "indexer bitmap");
  // The rows in batches of the scratch's rows: a batch's whole 64-row tiles
  // on the 64-row kernel, its rows past them in tiles of 8 on the 8-row one.
  const uint32_t blockTiles = (blocks + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS;
  const auto score = [&](const char *kernel, uint32_t rowTiles) {
    if (rowTiles)
      graph.add(kernel, {queries, sequence.indexTable, scores}, params,
                {scoreGroups(rowTiles, blockTiles), rowTiles, 1}, {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
  };
  for (uint32_t offset = 0; offset < sequence.rows; offset += scoreRows) {
    params.row_offset = offset;
    params.rows = std::min(scoreRows, sequence.rows - offset);
    score("block_indexer_score", params.rows / BLOCK_INDEXER_PREFILL_ROWS);
    score("block_indexer_score_small",
          (params.rows % BLOCK_INDEXER_PREFILL_ROWS + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS);
    graph.add(smallSelect ? "block_indexer_select_small" : "block_indexer_select", {scores, mask}, params,
              {params.rows, 1, 1},
              {smallSelect ? BLOCK_INDEXER_SELECT_SMALL_THREADS : BLOCK_INDEXER_SELECT_THREADS, 1, 1});
  }
}

namespace {
// A verify step's pool parameters (addTreePool's), its blocks' records
// checked against its rows.
BlockIndexerTreeParams treePoolParams(const IndexerBlocks &blocks, metal::MetalBuffer blockKeys, float ropeScale,
                                      const IndexerTreeRows &rows, bool precise) {
  BlockIndexerTreeParams params = treeParams(rows, precise);
  if (blocks.counts.size() != params.lanes || !blocks.laneRecords)
    throw std::invalid_argument("invalid indexer blocks");
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  requireLaneTable(blocks.states, params.lanes,
                   {{uint64_t{blocks.pendingOffset} + kPendingBytes, "indexer pending keys"}});
  params.lane_records = blocks.laneRecords;
  params.pending_offset = blocks.pendingOffset;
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
    params.counts[lane] = count;
  }
  requireBytes(blocks.keys, uint64_t{rows.rows} * kKeyBytes, "indexer keys");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "indexer block keys");
  return params;
}
} // namespace

void BlockIndexer::addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                               const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies, float ropeScale,
                               const IndexerTreeRows &rows, bool precise) {
  const BlockIndexerTreeParams params = treePoolParams(blocks, blockKeys, ropeScale, rows, precise);
  requireDefaultEpsilon(keyNorm, "indexer key norm");
  graph.add("block_indexer_pool_tree",
            {blocks.records, blocks.keys, rows.tree, rows.laneRows, keyNorm.buffer, std::move(inverseFrequencies),
             std::move(blockKeys)},
            params, {rows.laneCap, params.lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
  graph.addresses(blocks.states);
}

void BlockIndexer::addTreeProjectPool(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                                      const NormWeights &queryNorm, metal::MetalBuffer ropeCos,
                                      metal::MetalBuffer ropeSin, metal::MetalBuffer queries,
                                      const IndexerBlocks &blocks, metal::MetalBuffer blockKeys,
                                      const NormWeights &keyNorm, metal::MetalBuffer inverseFrequencies,
                                      float ropeScale, const IndexerTreeRows &rows, bool precise) {
  const BlockIndexerTreeParams tree = treePoolParams(blocks, blockKeys, ropeScale, rows, precise);
  if (!queryNorm.float32) throw std::invalid_argument("the indexer query norm is not F32");
  requireDefaultEpsilon(queryNorm, "indexer query norm");
  requireDefaultEpsilon(keyNorm, "indexer key norm");
  const uint64_t count = rows.rows;
  requireBytes(query, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query");
  requireBytes(key, count * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer key");
  requireBytes(queryNorm.buffer, BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query norm");
  requireBytes(ropeCos, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE cosine");
  requireBytes(ropeSin, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE sine");
  requireBytes(queries, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t), "indexer queries");
  // Heads past the key's pool: the queries' heads, the key's, then the pool.
  graph.add("block_indexer_project_pool_tree",
            {std::move(query), std::move(key), queryNorm.buffer, std::move(ropeCos), std::move(ropeSin),
             std::move(queries), blocks.keys, rows.laneRows, blocks.records, rows.tree, keyNorm.buffer,
             std::move(inverseFrequencies), std::move(blockKeys)},
            BlockIndexerTreeProjectParams{.tree = tree, .rows = rows.rows},
            {rows.laneCap, BLOCK_INDEXER_HEADS + 2, tree.lanes}, {BLOCK_INDEXER_DIMENSION, 1, 1});
  graph.addresses(blocks.states);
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
                                 const IndexerTreeRows &rows, metal::MetalBuffer selectScratch, bool smallSelect) {
  const BlockIndexerTreeParams params = treeParams(rows);
  const auto [history, blocks] = treeHistory(rows);
  if (rows.scoreStride < blocks) throw std::invalid_argument("indexer scores narrower than the rows' history");
  requireBytes(queries, uint64_t{rows.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "indexer block keys");
  requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride * sizeof(float), "indexer score");
  // A lane's rows in one tile of the lane cap's rows: the threadgroups of the
  // history's steps, then the last, the step's own blocks.
  const uint32_t historyTiles = (history + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS;
  graph.add(rows.laneCap <= BLOCK_INDEXER_SCORE_ROWS ? "block_indexer_score_tree" : "block_indexer_score_tree16",
            {std::move(queries), std::move(blockKeys), rows.tree, rows.laneRows, scores}, params,
            {scoreGroups(params.lanes, historyTiles) + 1, 1, params.lanes}, {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
  graph.addresses(rows.index.tables);
  addTreeRank(graph, std::move(scores), std::move(mask), std::move(rowMasks), rows, std::move(selectScratch),
              smallSelect);
}

void BlockIndexer::addTreeRank(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer mask,
                               metal::MetalBuffer rowMasks, const IndexerTreeRows &rows,
                               metal::MetalBuffer selectScratch, bool smallSelect) {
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
  const bool small = smallSelect && params.select_shards <= 1;
  const uint32_t selectThreads = params.select_shards > 1 ? BLOCK_INDEXER_SELECT_SHARD_THREADS
                                   : small               ? BLOCK_INDEXER_SELECT_SMALL_THREADS
                                                         : BLOCK_INDEXER_SELECT_THREADS;
  metal::MetalBuffer scratchBinding = params.select_shards > 1 ? std::move(selectScratch) : scores;
  graph.add(small ? "block_indexer_select_tree_small" : "block_indexer_select_tree",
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
      commit.statesIn.size() != lanes || commit.statesOut.size() != lanes ||
      commit.indexTables.size() != (foldRows ? 0 : lanes))
    throw std::invalid_argument("invalid indexer commit");
  const uint64_t keyBytes = uint64_t{commit.layers} * commit.layerRows * kKeyBytes;
  requireBytes(commit.keys, keyBytes, "indexer keys");
  requireBytes(commit.blockKeys, keyBytes, "indexer block keys");
  requireBytes(commit.paths, uint64_t{lanes} * sizeof(uint32_t), "indexer accepted paths");
  requireBytes(commit.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "indexer lane rows");
  const uint64_t pendingBytes = commit.pendingOffset + commit.layers * kPendingBytes;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(commit.statesIn[lane], pendingBytes, "indexer pending keys");
    requireBytes(commit.statesOut[lane], pendingBytes, "indexer pending keys");
  }
  BlockIndexerCommitParams params{.lanes = lanes,
                                  .layer_rows = commit.layerRows,
                                  .index_layer_bytes = commit.indexLayerBytes,
                                  .fold_rows = foldRows,
                                  .pending_offset = commit.pendingOffset,
                                  .first_position = {}};
  std::ranges::copy(commit.anchors, std::begin(params.first_position));
  graph.add("block_indexer_commit", {commit.keys, commit.blockKeys, commit.paths, commit.laneRows}, params,
            {commit.layers, lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
  // Each lane's states and, but in a fold, its index table.
  graph.addresses(foldRows ? laneTable({commit.statesIn, commit.statesOut})
                           : laneTable({commit.statesIn, commit.statesOut, commit.indexTables}),
                  true);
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
