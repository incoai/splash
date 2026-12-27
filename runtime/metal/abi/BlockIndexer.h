#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"

// A complete block's pooled key is bf16 [dimension]; a lane's pending keys, its open block's, bf16 [slot][dimension].
#define BLOCK_INDEXER_DIMENSION 128u
#define BLOCK_INDEXER_HEADS 4u
#define BLOCK_INDEXER_BLOCK SPLASH_ATTENTION_BLOCK_TOKENS
#define BLOCK_INDEXER_PENDING (BLOCK_INDEXER_BLOCK - 1u)
// The score kernels' tiles: rows (decode, prefill), blocks a step, threads.
#define BLOCK_INDEXER_SCORE_ROWS 8u
#define BLOCK_INDEXER_PREFILL_ROWS 64u
#define BLOCK_INDEXER_SCORE_BLOCKS 32u
#define BLOCK_INDEXER_SCORE_THREADS 256u
#define BLOCK_INDEXER_CODE_GROUPS 256u
#define BLOCK_INDEXER_SELECT_CODES_THREADS 512u
// The select kernel's scratch per row: histograms, a 16-byte aligned candidate counter, a 16-byte threshold record,
// then (score, block) pairs.
#define BLOCK_INDEXER_SELECT_THREADS 1024u
// Apple8's pipelines cap the select kernels below 1024 threads (832 for the
// tree select): its selections run the same kernels with this many threads.
#define BLOCK_INDEXER_SELECT_SMALL_THREADS 512u
#define BLOCK_INDEXER_SELECT_SHARD_THREADS 256u
#define BLOCK_INDEXER_SELECT_HIST_BINS 2048u
#define BLOCK_INDEXER_SELECT_MAX_SHARDS 8u
#define BLOCK_INDEXER_SELECT_MAX_CANDIDATES 8192u
#define BLOCK_INDEXER_SELECT_COUNT_OFFSET (BLOCK_INDEXER_SELECT_MAX_SHARDS * BLOCK_INDEXER_SELECT_HIST_BINS * 4u)
#define BLOCK_INDEXER_SELECT_META_OFFSET (BLOCK_INDEXER_SELECT_COUNT_OFFSET + 16u)
#define BLOCK_INDEXER_SELECT_CANDS_OFFSET (BLOCK_INDEXER_SELECT_COUNT_OFFSET + 32u)
#define BLOCK_INDEXER_SELECT_SCRATCH_ROW_BYTES \
  (BLOCK_INDEXER_SELECT_CANDS_OFFSET + BLOCK_INDEXER_SELECT_MAX_CANDIDATES * 8u)
// Blocks past a row's own tail that its tile's block lists read of its bitmap.
#define BLOCK_INDEXER_TILE_SLACK \
  ((SPLASH_ATTENTION_BLOCK_ROW_BITS - 1u + BLOCK_INDEXER_BLOCK - 1u) / BLOCK_INDEXER_BLOCK)
// Sequence s's rows are entry s of the command's layout (SplashLaneRows).
struct BlockIndexerProjectParams {
  uint32_t sequences;
  uint32_t rows;
};

static_assert(sizeof(BlockIndexerProjectParams) == 8,
              "block indexer projection parameters are the same size on both sides");

// A prompt sequence's rows from `row_offset` of its queries and bitmaps, the first at logical position first_position +
// row_offset.
struct BlockIndexerSequenceParams {
  uint32_t first_position;
  uint32_t rows;
  uint32_t blocks;
  uint32_t row_offset;
  uint32_t top_blocks;
  uint32_t mask_words;   // 32-bit words of a row's block bitmap
  uint32_t score_stride; // scores per row of the score scratch
  uint32_t index_offset; // the layer's index in every index entry's plane, in bytes
  // Nonzero runs the precise trig Apple8's long-context angles need.
  uint32_t precise;
  float rope_scale;
};

static_assert(sizeof(BlockIndexerSequenceParams) == 40,
              "block indexer sequence parameters are the same size on both sides");

// Lane l has its anchor at first_position[l] and its counts[l] pool records lane_records after the lane before.
struct BlockIndexerTreeParams {
  uint32_t lanes;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t counts[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t lane_records;
  uint32_t pending_offset;
  uint32_t top_blocks;
  uint32_t mask_words;
  uint32_t score_stride;
  uint32_t index_offset;
  // Nonzero runs the precise trig Apple8's long-context angles need.
  uint32_t precise;
  float rope_scale;
  uint32_t select_shards;
};

static_assert(sizeof(BlockIndexerTreeParams) == 40 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "block indexer tree parameters are the same size on both sides");

struct BlockIndexerTreeProjectParams {
  BlockIndexerTreeParams tree;
  uint32_t rows;
};

static_assert(sizeof(BlockIndexerTreeProjectParams) == sizeof(BlockIndexerTreeParams) + 4,
              "block indexer tree projection parameters are the same size on both sides");

// Keeps the keys of the block the first `retained` rows leave incomplete.
struct BlockIndexerPendingParams {
  uint32_t first_position;
  uint32_t retained;
};

static_assert(sizeof(BlockIndexerPendingParams) == 8,
              "block indexer pending parameters are the same size on both sides");

// In every attention layer; with fold_rows set, only the pending keys after each path's first fold_rows rows.
struct BlockIndexerCommitParams {
  uint32_t lanes;
  uint32_t layer_rows;
  uint32_t index_layer_bytes;
  uint32_t fold_rows;
  uint32_t pending_offset;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(BlockIndexerCommitParams) == 20 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "block indexer commit parameters are the same size on both sides");

// A block's first token: its logical position and RoPE position (t, h, w).
struct BlockIndexerBlock {
  uint32_t position;
  uint32_t rope[3];
};

static_assert(sizeof(BlockIndexerBlock) == 16,
              "block indexer blocks are 16 bytes on both sides");
