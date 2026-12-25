#pragma once

#include "metal/abi/Hy4Forward.h"

#define HY4_INDEX_HEADS 16u
#define HY4_INDEX_WIDTH 128u
#define HY4_INDEX_GROUP 4u
#define HY4_INDEX_PENDING (HY4_INDEX_GROUP - 1u)
#define HY4_INDEX_TOP 511u
#define HY4_INDEX_MMA_ROWS 4u
#define HY4_INDEX_MMA_GROUPS 16u
#define HY4_INDEX_MMA_THREADS 128u
#define HY4_INDEX_DECODE_GROUPS 4u

// The row span and logical position of each sequence match the latent
// cache list. Each sequence has its own page table, index and pending rows.
struct Hy4IndexerParams {
  Hy4CacheSequence sequences[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t sequence_count, rows, index_offset, score_stride, mask_words, use_retained, use_lane_rows, group_offset;
  float theta, epsilon;
};

static_assert(sizeof(Hy4IndexerParams) ==
              sizeof(Hy4CacheSequence) * SPLASH_MAXIMUM_BATCH_WIDTH + 40);

struct Hy4SelectedCacheParams {
  Hy4CacheParams cache;
  uint32_t mask_words;
};
