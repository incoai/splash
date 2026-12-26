#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

// An entry of a lane's page table: the page and, above it, one more than the
// slot that refines the page's INT4 keys and values, or 0.
#define SPARSE_PAGE_BITS 20u
#define SPARSE_MAX_FINE_PAGES 4095u

#ifdef __METAL_VERSION__
inline uint sparse_address(device const uint *pages, uint position) {
  constexpr uint size = SPLASH_TARGET_KV_BLOCK_TOKENS;
  return (pages[position / size] & ((1u << SPARSE_PAGE_BITS) - 1u)) * size + position % size;
}

// The position's row in the refining buffers, or ~0.
inline uint sparse_fine_address(device const uint *pages, uint position) {
  constexpr uint size = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint fine = pages[position / size] >> SPARSE_PAGE_BITS;
  return fine ? (fine - 1u) * size + position % size : ~0u;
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
