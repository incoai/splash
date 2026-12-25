#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The head pairs compiled, as X(query heads, KV heads, kernel suffix, context writers' suffix); the first pair's
// kernels that compute q/k norms also come with epsilon 1e-5 (_e5).
#define SPLASH_DRAFT_HEAD_PAIRS(X) X(32u, 8u, , ) X(16u, 2u, _q16kv2, _kv2)
#define SPLASH_DRAFT_QUERY_HEADS 32u
#define SPLASH_DRAFT_KV_HEADS 8u
#define SPLASH_DRAFT_HEAD_DIMENSION 128u
#define SPLASH_DRAFT_ATTENTION_ROWS 32u
// TensorFold's NemoChonk drafters, compiled besides the pairs: 24 query heads over 8 KV heads in blocks of 16 rows
// only, a query group of 3 heads over 48 attention rows. Their context writers are the first pair's.
#define SPLASH_DRAFT_TENSORFOLD_QUERY_HEADS 24u
#define SPLASH_DRAFT_TENSORFOLD_ATTENTION_ROWS 48u
// The attention rows of a query group of a draft of `query_heads`.
inline constexpr uint32_t draft_attention_rows(uint32_t query_heads) {
  return query_heads == SPLASH_DRAFT_TENSORFOLD_QUERY_HEADS ? SPLASH_DRAFT_TENSORFOLD_ATTENTION_ROWS
                                                            : SPLASH_DRAFT_ATTENTION_ROWS;
}
inline constexpr uint32_t draft_attention_width(uint32_t query_heads) {
  return query_heads * SPLASH_DRAFT_HEAD_DIMENSION;
}
inline constexpr uint32_t draft_qkv_width(uint32_t query_heads, uint32_t kv_heads) {
  return (query_heads + 2u * kv_heads) * SPLASH_DRAFT_HEAD_DIMENSION;
}
inline constexpr uint32_t draft_query_groups(uint32_t query_heads, uint32_t rows) {
  return query_heads * rows / draft_attention_rows(query_heads);
}
inline constexpr bool draft_heads_compiled(uint32_t query_heads, uint32_t kv_heads,
                                           uint32_t rows = SPLASH_DRAFT_QUERY_ROWS) {
  if (query_heads == SPLASH_DRAFT_TENSORFOLD_QUERY_HEADS)
    return kv_heads == 8u && rows == SPLASH_DRAFT_LONG_QUERY_ROWS;
  if (rows != SPLASH_DRAFT_QUERY_ROWS && rows != SPLASH_DRAFT_LONG_QUERY_ROWS) return false;
#define SPLASH_DRAFT_HEADS_MATCH(q, kv, suffix, kv_suffix) (query_heads == q && kv_heads == kv) ||
  return SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_MATCH) false;
#undef SPLASH_DRAFT_HEADS_MATCH
}

// Each stage of draft_conv weighs a channel's row and the rows before it (the taps, 2 or for TensorFold's drafters
// 4) by a base weight plus the dynamic weight of its group of channels.
#define SPLASH_DRAFT_CONVOLUTION_STAGES 2u
#define SPLASH_DRAFT_CONVOLUTION_TAPS 2u
#define SPLASH_DRAFT_CONVOLUTION_MAX_TAPS 4u
#define SPLASH_DRAFT_CONVOLUTION_GROUP 16u
inline constexpr uint32_t draft_dynamic_width(uint32_t hidden, uint32_t taps = SPLASH_DRAFT_CONVOLUTION_TAPS) {
  return SPLASH_DRAFT_CONVOLUTION_STAGES * taps * (hidden / SPLASH_DRAFT_CONVOLUTION_GROUP);
}

// Per-lane arrays hold the dispatch's lanes; entries past them are unread.

// `finish` is the second stage, with the residual; `hidden` is a whole number of convolution groups.
struct DraftConvBatchParams {
  uint32_t finish;
  uint32_t hidden;
  uint32_t rows;
  uint32_t taps;
};

static_assert(sizeof(DraftConvBatchParams) == 16,
              "Draft convolution parameters are 16 bytes on both sides");

// The last of a query group's `splits` also attends the current rows. value_stride stays a run-time value:
// compiled in, the split kernel returns wrong rows under full MTL_SHADER_VALIDATION.
#define SPLASH_DRAFT_ATTENTION_TILE 128u
#define SPLASH_DRAFT_ATTENTION_MOST_SPLITS (SPLASH_DRAFT_SLIDING_WINDOW / SPLASH_DRAFT_ATTENTION_TILE)
// The fp32 values a split leaves: each attention row's sums, then every row's maximum and weight.
#define SPLASH_DRAFT_ATTENTION_PARTIAL_FLOATS (SPLASH_DRAFT_ATTENTION_ROWS * (SPLASH_DRAFT_HEAD_DIMENSION + 2u))
struct DraftAttentionBatchParams {
  uint32_t value_stride;
  uint32_t lanes;
  uint32_t splits;
  uint32_t cache_length[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAttentionBatchParams) == 12 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft attention parameters are the same size on both sides");

// Lane l's step starts at position[l] plus the rows its verify retained; its anchor is the last token retained,
// the rest of its draft block mask_token.
struct DraftAheadParams {
  uint32_t lanes;
  uint32_t rows;
  uint32_t mask_token;
  uint32_t value_stride;
  uint32_t splits;
  uint32_t output_rows;
  uint32_t position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAheadParams) == 24 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft ahead parameters are the same size on both sides");

struct DraftContextParams {
  uint32_t tokens;
  uint32_t start_position;
};

static_assert(sizeof(DraftContextParams) == 8,
              "Draft context prefill parameters are 8 bytes on both sides");

// The lane's i-th retained row is at position start_position[l] + i, rotated by its RoPE row i.
struct DraftContextBatchParams {
  uint32_t start_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftContextBatchParams) == 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft context commit parameters are the same size on both sides");

// A context window holds all slots' 4-bit codes, then the fp16 scale and minimum of each group of values.
#define SPLASH_DRAFT_CONTEXT_GROUP 64u
#define SPLASH_DRAFT_CONTEXT_SIMDGROUPS 8u
inline constexpr uint64_t draft_context_codes_bytes(uint32_t width) {
  return uint64_t(SPLASH_DRAFT_SLIDING_WINDOW) * (width / 2);
}
inline constexpr uint64_t draft_context_window_bytes(uint32_t width) {
  return draft_context_codes_bytes(width) +
         uint64_t(SPLASH_DRAFT_SLIDING_WINDOW) * (width / SPLASH_DRAFT_CONTEXT_GROUP) * 4;
}

struct DraftContextWindowParams {
  uint32_t rows;
  uint32_t start_position;
  uint32_t width;
};

static_assert(sizeof(DraftContextWindowParams) == 12,
              "Draft context window parameters are 12 bytes on both sides");
