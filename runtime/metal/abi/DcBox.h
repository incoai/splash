#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"
#include "metal/abi/PagedAttention.h"

// Universal DC-Box: per-page (32 tokens) sound outward-rounded int8 [lo, hi] + float32 scale
// bounding box for dense GQA KV spilling.

#define DC_BOX_PAGE_TOKENS SPLASH_TARGET_KV_BLOCK_TOKENS
#define DC_BOX_BLOCKS_PER_PAGE (DC_BOX_PAGE_TOKENS / SPLASH_ATTENTION_BLOCK_TOKENS)
#define DC_BOX_SINK_PAGES 4u
#define DC_BOX_LOCAL_PAGES 16u
#define DC_BOX_SELECT_THREADS 512u
#define DC_BOX_MAX_DIM 256u

struct DcBox128 {
  int8_t lo[128];
  int8_t hi[128];
  float scale;
  uint32_t pad[3];
};
static_assert(sizeof(DcBox128) == 272, "DcBox128 is 272 bytes on both sides");

struct DcBox256 {
  int8_t lo[256];
  int8_t hi[256];
  float scale;
  uint32_t pad[3];
};
static_assert(sizeof(DcBox256) == 528, "DcBox256 is 528 bytes on both sides");

struct DcBoxBuildParams {
  SplashKvLayer kv;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t first_page;
  uint32_t page_count;
  uint32_t box_stride; // in DcBox elements per logical page (typically kv_heads)
};
static_assert(sizeof(DcBoxBuildParams) == 28, "DcBoxBuildParams is 28 bytes on both sides");

struct DcBoxScoreParams {
  uint32_t kv_heads;
  uint32_t query_group;
  uint32_t head_dim;
  uint32_t rows;
  uint32_t pages;
  uint32_t score_stride;
  uint32_t box_stride;
};
static_assert(sizeof(DcBoxScoreParams) == 28, "DcBoxScoreParams is 28 bytes on both sides");

struct DcBoxSelectParams {
  uint32_t rows;
  uint32_t pages;
  uint32_t score_stride;
  uint32_t mask_words;
  uint32_t top_ub_pages;
  uint32_t top_mid_pages;
  uint32_t sink_pages;
  uint32_t local_pages;
};
static_assert(sizeof(DcBoxSelectParams) == 32, "DcBoxSelectParams is 32 bytes on both sides");
