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

// Enough threadgroups to fill the largest GPU on a short history, then longer loops before a larger grid.
constexpr uint64_t kScoreSteps = 8, kScoreGroups = 256;
uint32_t scoreGroups(uint32_t rowTiles, uint32_t blockTiles) {
  const uint64_t steps =
      std::clamp<uint64_t>((uint64_t{rowTiles} * blockTiles + kScoreGroups - 1) / kScoreGroups, 1, kScoreSteps);
  return static_cast<uint32_t>((blockTiles + steps - 1) / steps);
}

BlockIndexerSequenceParams sequenceParams(const IndexerSequence &sequence) {
  if (!sequence.rows) throw std::invalid_argument("invalid indexer sequence");
  return {.first_position = sequence.firstPosition,
          .rows = sequence.rows,
          .blocks = 0,
          .row_offset = 0,
          .top_blocks = sequence.topBlocks,
          .mask_words = sequence.maskWords,
          .score_stride = sequence.scoreStride(),
          .index_offset = sequence.indexOffset,
          .rope_scale = 0.0F};
}

BlockIndexerTreeParams treeParams(const IndexerTreeRows &rows) {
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
                                .score_stride = rows.scoreStride(),
                                .index_offset = rows.index.offset,
                                .rope_scale = 0.0F,
                                .select_shards = 1};
  std::ranges::copy(rows.anchors, std::begin(params.first_position));
  return params;
}

// Of `count` rows; `queries` is what the projection writes.
void requireProjection(const metal::MetalBuffer &query, const metal::MetalBuffer &key, const NormWeights &queryNorm,
                       const metal::MetalBuffer &ropeCos, const metal::MetalBuffer &ropeSin,
                       const metal::MetalBuffer &queries, uint64_t count) {
  if (!queryNorm.float32) throw std::invalid_argument("the indexer query norm is not F32");
  requireDefaultEpsilon(queryNorm, "indexer query norm");
  requireBytes(query, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query");
  requireBytes(key, count * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer key");
  requireBytes(queryNorm.buffer, BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query norm");
  requireBytes(ropeCos, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE cosine");
  requireBytes(ropeSin, count * SPLASH_TARGET_ROPE_PAIRS * sizeof(float), "indexer RoPE sine");
  requireBytes(queries, count * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t), "indexer queries");
}

} // namespace

void BlockIndexer::addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                              const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                              metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer layout,
                              const LayoutRows &rows) {
  requireLayoutRows(rows);
  const uint64_t count = rows.rows;
  requireProjection(query, key, queryNorm, ropeCos, ropeSin, queries, count);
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
  requireDefaultEpsilon(keyNorm, "indexer key norm");
  // The first of the blocks may reach back into the pending keys.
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
                             bool byCodes) {
  BlockIndexerSequenceParams params = sequenceParams(sequence);
  if (!scoreRows || !sequence.topBlocks || !sequence.maskWords) throw std::invalid_argument("invalid indexer selection");
  const auto blocks = static_cast<uint32_t>(completeBlocks(sequence.firstPosition, sequence.rows));
  // A row's scores hold each complete block before it, and its bitmap those and its tail block.
  if (sequence.scoreStride() <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  requireBytes(queries, uint64_t{sequence.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(scores, uint64_t{std::min(scoreRows, sequence.rows)} * sequence.scoreStride() * sizeof(float),
               "indexer score");
  requireBytes(mask, uint64_t{sequence.rows} * sequence.maskWords * sizeof(uint32_t), "indexer bitmap");
  if (byCodes) {
    constexpr uint32_t kTile = BLOCK_INDEXER_PREFILL_ROWS;
    const uint64_t entries = codeEntries(sequence.rows, sequence.scoreStride());
    const metal::MetalBuffer scales = scores.from(entries * BLOCK_INDEXER_DIMENSION),
                             limits = scales.from(entries * sizeof(float)),
                             batch = scores.from(codeBytes(sequence.rows, sequence.scoreStride()));
    scoreRows = static_cast<uint32_t>(batch.sizeBytes() / (kTile * sizeof(uint16_t) * sequence.scoreStride())) * kTile;
    if (!scoreRows) throw std::invalid_argument("the indexer's codes leave no room for scores");
    graph.add("block_indexer_code", {queries, sequence.indexTable, scores, scales, limits}, params,
              {BLOCK_INDEXER_CODE_GROUPS, 1, 1}, {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
    const uint32_t steps = (blocks + 2 * BLOCK_INDEXER_SCORE_BLOCKS - 1) / (2 * BLOCK_INDEXER_SCORE_BLOCKS);
    for (; params.row_offset < sequence.rows; params.row_offset += scoreRows) {
      params.rows = std::min(scoreRows, sequence.rows - params.row_offset);
      const uint32_t rowTiles = (params.rows + kTile - 1) / kTile;
      graph.add("block_indexer_score_codes", {scores, scales, limits, batch}, params,
                {scoreGroups(rowTiles, steps), rowTiles, 1}, {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
      graph.alternate("block_indexer_score");
      graph.add("block_indexer_select_codes", {batch, mask, queries, sequence.indexTable, scales, limits}, params,
                {params.rows, 1, 1}, {BLOCK_INDEXER_SELECT_CODES_THREADS, 1, 1});
      graph.alternate("block_indexer_select");
    }
    return;
  }
  // In batches of the scratch's rows: whole 64-row tiles first, the rest in tiles of 8.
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
    graph.add("block_indexer_select", {scores, mask}, params, {params.rows, 1, 1},
              {BLOCK_INDEXER_SELECT_THREADS, 1, 1});
  }
}

namespace {
BlockIndexerTreeParams treePoolParams(const IndexerBlocks &blocks, metal::MetalBuffer blockKeys, float ropeScale,
                                      const IndexerTreeRows &rows) {
  BlockIndexerTreeParams params = treeParams(rows);
  if (blocks.counts.size() != params.lanes || !blocks.laneRecords)
    throw std::invalid_argument("invalid indexer blocks");
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  requireLaneTable(blocks.states, params.lanes,
                   {{uint64_t{blocks.pendingOffset} + kPendingBytes, "indexer pending keys"}});
  params.lane_records = blocks.laneRecords;
  params.pending_offset = blocks.pendingOffset;
  params.rope_scale = ropeScale;
  for (uint32_t lane = 0; lane < params.lanes; ++lane) {
    // Records must cover every block a path of the lane's most rows may complete.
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
                               const IndexerTreeRows &rows) {
  const BlockIndexerTreeParams params = treePoolParams(blocks, blockKeys, ropeScale, rows);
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
                                      float ropeScale, const IndexerTreeRows &rows) {
  const BlockIndexerTreeParams tree = treePoolParams(blocks, blockKeys, ropeScale, rows);
  requireDefaultEpsilon(keyNorm, "indexer key norm");
  requireProjection(query, key, queryNorm, ropeCos, ropeSin, queries, rows.rows);
  // Grid y: the queries' heads, then the key's, then the pool.
  graph.add("block_indexer_project_pool_tree",
            {std::move(query), std::move(key), queryNorm.buffer, std::move(ropeCos), std::move(ropeSin),
             std::move(queries), blocks.keys, rows.laneRows, blocks.records, rows.tree, keyNorm.buffer,
             std::move(inverseFrequencies), std::move(blockKeys)},
            BlockIndexerTreeProjectParams{.tree = tree, .rows = rows.rows},
            {rows.laneCap, BLOCK_INDEXER_HEADS + 2, tree.lanes}, {BLOCK_INDEXER_DIMENSION, 1, 1});
  graph.addresses(blocks.states);
}

namespace {
// The largest lane's complete blocks before its anchor, and the most blocks a row's scores and bitmaps hold.
std::pair<uint32_t, uint32_t> treeHistory(const IndexerTreeRows &rows) {
  uint32_t blocks = 0, history = 0;
  for (const uint32_t anchor : rows.anchors) {
    blocks = std::max(blocks, static_cast<uint32_t>(BlockIndexer::completeBlocks(anchor, rows.laneCap)));
    history = std::max(history, anchor / BLOCK_INDEXER_BLOCK);
  }
  return {history, blocks};
}
} // namespace

void BlockIndexer::addBuildSuperBoxes(metal::CommandGraph &graph, const IndexerSuperBoxBuild &build) {
  const auto lanes = static_cast<uint32_t>(build.startSbox.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || build.endSbox.size() != lanes || !build.layers ||
      !build.sboxLayerStride)
    throw std::invalid_argument("invalid super-box build");
  uint32_t maxNew = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (build.endSbox[lane] < build.startSbox[lane] || build.endSbox[lane] > build.sboxLayerStride)
      throw std::invalid_argument("invalid super-box build range");
    maxNew = std::max(maxNew, build.endSbox[lane] - build.startSbox[lane]);
  }
  if (!maxNew) return;
  requireLaneTable(build.indexTables, lanes, {{0, "indexer index table"}});
  requireLaneTable(build.superBoxes, lanes,
                   {{uint64_t{build.layers} * build.sboxLayerStride * sizeof(BlockIndexerSuperBox),
                     "indexer super-boxes"}});
  BlockIndexerBuildSboxParams params{.lanes = lanes,
                                     .layers = build.layers,
                                     .index_layer_bytes = build.indexLayerBytes,
                                     .sbox_layer_stride = build.sboxLayerStride,
                                     .start_sbox = {},
                                     .end_sbox = {}};
  std::ranges::copy(build.startSbox, std::begin(params.start_sbox));
  std::ranges::copy(build.endSbox, std::begin(params.end_sbox));
  graph.add("block_indexer_build_sbox", {}, params, {maxNew, build.layers, lanes}, {BLOCK_INDEXER_DIMENSION, 1, 1});
  graph.addresses(laneTable({*build.indexTables, *build.superBoxes}), true);
}

void BlockIndexer::addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer blockKeys,
                                 metal::MetalBuffer scores, metal::MetalBuffer mask, metal::MetalBuffer rowMasks,
                                 const IndexerTreeRows &rows, metal::MetalBuffer selectScratch,
                                 const IndexerSuperBoxes *superBoxes) {
  const BlockIndexerTreeParams params = treeParams(rows);
  const auto [history, blocks] = treeHistory(rows);
  if (superBoxes && history > superBoxes->thresholdBlocks) {
    const uint32_t minStride =
        std::max(std::min(history, superBoxes->thresholdBlocks) + 128u, BLOCK_INDEXER_SBOX_MAX_CANDIDATES);
    if (rows.scoreStride() < minStride)
      throw std::invalid_argument("indexer scores narrower than super-box candidates");
    if (!rows.topBlocks || !rows.maskWords) throw std::invalid_argument("invalid indexer selection");
    if (rows.maskWords * 32u <= blocks)
      throw std::invalid_argument("indexer bitmaps narrower than the rows' history");
    requireLaneTable(superBoxes->superBoxes, params.lanes, {{0, "indexer super-boxes"}});
    requireBytes(superBoxes->selectedSboxes,
                 uint64_t{params.lanes} * BLOCK_INDEXER_SBOX_LIST_STRIDE * sizeof(uint32_t),
                 "indexer selected super-boxes");
    requireBytes(queries, uint64_t{rows.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
                 "indexer queries");
    requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "indexer block keys");
    requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride() * sizeof(float), "indexer score");
    requireBytes(mask, uint64_t{rows.rows} * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
    requireBytes(rowMasks, uint64_t{rows.rows} * sizeof(uint32_t), "indexer row masks");
    const BlockIndexerSboxTreeParams sboxParams{.tree = params,
                                                .sbox_layer_offset = superBoxes->layerOffset,
                                                .sbox_threshold = superBoxes->thresholdBlocks,
                                                .sbox_top_ub = superBoxes->topUb,
                                                .sbox_top_mid = superBoxes->topMid,
                                                .sbox_list_stride = BLOCK_INDEXER_SBOX_LIST_STRIDE};
    const uint32_t nSboxes = history / BLOCK_INDEXER_SBOX_BLOCKS;
    const uint32_t sboxGroups = std::clamp((nSboxes + 31u) / 32u, 1u, 128u);
    graph.add("block_indexer_score_sbox_tree", {queries, rows.laneRows, scores}, sboxParams,
              {sboxGroups, 1, params.lanes}, {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
    graph.addresses(superBoxes->superBoxes);
    graph.add("block_indexer_select_sbox_tree", {scores, rows.laneRows, superBoxes->selectedSboxes}, sboxParams,
              {1, params.lanes, 1}, {BLOCK_INDEXER_SBOX_SELECT_THREADS, 1, 1});
    const uint32_t maxSelected = std::min(nSboxes, BLOCK_INDEXER_SBOX_MAX_SELECTED);
    const uint32_t fineTiles = maxSelected * 2u + 2u;
    const uint32_t mixedHistoryTiles = (std::min(history, superBoxes->thresholdBlocks) + BLOCK_INDEXER_SCORE_BLOCKS - 1u) /
                                       BLOCK_INDEXER_SCORE_BLOCKS;
    const uint32_t histTiles = std::max(fineTiles, mixedHistoryTiles);
    graph.add(rows.laneCap <= BLOCK_INDEXER_SCORE_ROWS ? "block_indexer_score_sbox_fine_tree"
                                                       : "block_indexer_score_sbox_fine_tree16",
              {std::move(queries), std::move(blockKeys), rows.tree, rows.laneRows, scores, superBoxes->selectedSboxes},
              sboxParams, {scoreGroups(params.lanes, histTiles) + 1u, 1, params.lanes},
              {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
    graph.addresses(rows.index.tables);
    metal::MetalBuffer scratchBinding = selectScratch ? std::move(selectScratch) : scores;
    graph.add("block_indexer_select_sbox_fine_tree",
              {scores, rows.tree, rows.laneRows, std::move(mask), std::move(rowMasks), std::move(scratchBinding),
               superBoxes->selectedSboxes},
              sboxParams, {rows.laneCap, params.lanes, 1}, {BLOCK_INDEXER_SBOX_SELECT_THREADS, 1, 1});
    return;
  }
  if (rows.scoreStride() <= blocks) throw std::invalid_argument("indexer scores narrower than the rows' history");
  requireBytes(queries, uint64_t{rows.rows} * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "indexer block keys");
  requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride() * sizeof(float), "indexer score");
  // Each lane is one row tile: threadgroups for the history's steps, then one for the step's own blocks.
  const uint32_t historyTiles = (history + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS;
  graph.add(rows.laneCap <= BLOCK_INDEXER_SCORE_ROWS ? "block_indexer_score_tree" : "block_indexer_score_tree16",
            {std::move(queries), std::move(blockKeys), rows.tree, rows.laneRows, scores}, params,
            {scoreGroups(params.lanes, historyTiles) + 1, 1, params.lanes}, {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
  graph.addresses(rows.index.tables);
  addTreeRank(graph, std::move(scores), std::move(mask), std::move(rowMasks), rows, std::move(selectScratch));
}

void BlockIndexer::addTreeRank(metal::CommandGraph &graph, metal::MetalBuffer scores, metal::MetalBuffer mask,
                               metal::MetalBuffer rowMasks, const IndexerTreeRows &rows,
                               metal::MetalBuffer selectScratch) {
  BlockIndexerTreeParams params = treeParams(rows);
  if (!rows.topBlocks || !rows.maskWords) throw std::invalid_argument("invalid indexer selection");
  const auto [history, blocks] = treeHistory(rows);
  if (rows.scoreStride() <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride() * sizeof(float), "indexer score");
  requireBytes(mask, uint64_t{rows.rows} * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
  requireBytes(rowMasks, uint64_t{rows.rows} * sizeof(uint32_t), "indexer row masks");
  // Sharding adds dispatches, so it pays off only on a long history.
  if (selectScratch && history > kShardedSelectBlocks) {
    requireBytes(selectScratch, uint64_t{rows.rows} * selectScratchRowBytes(), "indexer select scratch");
    params.select_shards = std::clamp(64U / (rows.laneCap * params.lanes), 2U, BLOCK_INDEXER_SELECT_MAX_SHARDS);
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

// With foldRows only the pending keys after the path's first foldRows rows; no index is written.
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
  graph.addresses(foldRows ? laneTable({commit.statesIn, commit.statesOut})
                           : laneTable({commit.statesIn, commit.statesOut, commit.indexTables}),
                  true);
}

} // namespace

void BlockIndexer::addCommit(metal::CommandGraph &graph, const IndexerCommit &commit) {
  addPathCommit(graph, commit, 0);
}

void BlockIndexer::addFold(metal::CommandGraph &graph, const IndexerCommit &fold, uint32_t pathRows) {
  // A path is a 32-bit row mask.
  if (fold.anchors.size() != 1 || !pathRows || pathRows > 32) throw std::invalid_argument("invalid indexer fold");
  addPathCommit(graph, fold, pathRows);
}

} // namespace splash::ops
