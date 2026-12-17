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

struct SparseSelectParams {
  uint32_t first_position;
  uint32_t score_stride;
  uint32_t top_k;
};

#define SPARSE_INDEX_WIDTH 128u
#define SPARSE_INDEX_HEADS 4u
#define SPARSE_QUERY_HEADS 16u
#define SPARSE_MQA_WIDTH 256u
#define SPARSE_KEYS 2048u

struct SparseRows {
  uint32_t first_position;
  uint32_t rows;
  uint32_t score_stride;
};
