#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

#ifdef __METAL_VERSION__
inline uint sparse_address(device const uint *pages, uint position) {
  constexpr uint size = SPLASH_TARGET_KV_BLOCK_TOKENS;
  return pages[position / size] * size + position % size;
}
#endif

#define SPARSE_SELECT_THREADS 256u
#define SPARSE_SELECT_BINS 2048u
#define SPARSE_SELECT_MAX_SHARDS 64u
#define SPARSE_SELECT_MAX_CANDS 16384u
#define SPARSE_SELECT_HEADER_BYTES 64u
// A candidate is two uints. Exact cutoffs reuse that space for one bit per key.
#define SPARSE_SELECT_BITMAP_KEYS (SPARSE_SELECT_MAX_CANDS * 64u)

struct SparseSelectParams {
  uint32_t first_position;
  uint32_t score_stride;
  uint32_t top_k;
  uint32_t shards;
  uint32_t row_scratch_bytes;
};

#define SPARSE_INDEX_WIDTH 128u
#define SPARSE_INDEX_HEADS 4u
#define SPARSE_QUERY_HEADS 16u
#define SPARSE_MQA_WIDTH 256u
#define SPARSE_KEYS 2048u
#define SPARSE_MQA_SPLIT_KEYS 128u
#define SPARSE_MQA_MAX_SPLITS 16u

struct SparseRows {
  uint32_t first_position;
  uint32_t rows;
  uint32_t score_stride;
  uint32_t splits;
  uint32_t slot_bias;
};

#define SPARSE_MAX_BATCH_ROWS 32u

struct SparseRowMeta {
  uint32_t position;
  uint32_t page_table;
  uint32_t src_row;
  uint32_t pad;
};

struct SparseBatchRows {
  uint32_t total_rows;
  uint32_t score_stride;
  uint32_t splits;
  uint32_t slot_bias;
  SparseRowMeta row[SPARSE_MAX_BATCH_ROWS];
};

struct SparseBatchSelectParams {
  uint32_t score_stride;
  uint32_t top_k;
  uint32_t shards;
  uint32_t row_scratch_bytes;
  uint32_t lengths[SPARSE_MAX_BATCH_ROWS];
  uint32_t dst_rows[SPARSE_MAX_BATCH_ROWS];
};

#define SPARSE_LITETOPK_MIN_STRIDE 8192u
#define SPARSE_LITETOPK_MIN_ROWS 16u
#define SPARSE_LITETOPK_MAX_ROWS 256u
#define SPARSE_LITETOPK_SAMPLES 4096u
#define SPARSE_LITETOPK_TILE_KEYS 64u
#define SPARSE_LITETOPK_SAMPLE_ROWS 64u
#define SPARSE_LITETOPK_SCORE_THREADS 128u
#define SPARSE_LITETOPK_MAX_CANDS SPARSE_SELECT_MAX_CANDS
#define SPARSE_LITETOPK_MAX_WAVES 16u

struct SparseLiteParams {
  uint32_t first_position;
  uint32_t rows;
  uint32_t score_stride;
  uint32_t top_k;
  uint32_t slot_bias;
  uint32_t fallback_cap;
};

struct SparseLiteFallbackWave {
  uint32_t score_grid[3];
  uint32_t shard_grid[3];
  uint32_t row_grid[3];
  uint32_t shards;
  uint32_t row_scratch_bytes;
  uint32_t wave_base;
  uint32_t wave_rows;
  uint32_t pad;
};
