#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The draft attentions the kernels are compiled for, the only ones
// ops::DraftAttention accepts, each of 128-dimension heads, as
// X(query heads, KV heads, suffix, KV suffix): the suffix ends the names of a
// pair's kernels and the KV suffix those of its context writers, which read
// the KV heads alone. 32 query heads over 8 KV heads (a q|k|v row of 6144
// values, an attention row of 4096) and 16 over 2 (2560 and 2048). The
// attention core runs four query heads of one KV head over the eight query
// rows together, as 32 attention rows, a query group: a KV head of 32/8 is
// one group, one of 16/2 two. The first pair is SPLASH_DRAFT_QUERY_HEADS over
// SPLASH_DRAFT_KV_HEADS, a draft's unless its config states others; its
// kernels that compute the q/k norms, the prepare and the context writers,
// are compiled for norms of epsilon 1e-5 as well as SPLASH_RMS_EPSILON (_e5
// after their names, metal/abi/ExecutionGeometry.h), for a draft whose family
// states it.
#define SPLASH_DRAFT_HEAD_PAIRS(X) X(32u, 8u, , ) X(16u, 2u, _q16kv2, _kv2)
#define SPLASH_DRAFT_QUERY_HEADS 32u
#define SPLASH_DRAFT_KV_HEADS 8u
#define SPLASH_DRAFT_HEAD_DIMENSION 128u
#define SPLASH_DRAFT_GROUP_QUERY_HEADS 4u
#define SPLASH_DRAFT_ATTENTION_ROWS                                            \
  (SPLASH_DRAFT_GROUP_QUERY_HEADS * SPLASH_DRAFT_QUERY_ROWS)
// A draft of `query_heads` over `kv_heads`: its attention row's values, its
// q|k|v row's, and the attention core's query groups.
inline constexpr uint32_t draft_attention_width(uint32_t query_heads) {
  return query_heads * SPLASH_DRAFT_HEAD_DIMENSION;
}
inline constexpr uint32_t draft_qkv_width(uint32_t query_heads, uint32_t kv_heads) {
  return (query_heads + 2u * kv_heads) * SPLASH_DRAFT_HEAD_DIMENSION;
}
inline constexpr uint32_t draft_query_groups(uint32_t query_heads) {
  return query_heads / SPLASH_DRAFT_GROUP_QUERY_HEADS;
}
// Whether the kernels are compiled for the pair (SPLASH_DRAFT_HEAD_PAIRS).
inline constexpr bool draft_heads_compiled(uint32_t query_heads, uint32_t kv_heads) {
#define SPLASH_DRAFT_HEADS_MATCH(q, kv, suffix, kv_suffix) (query_heads == q && kv_heads == kv) ||
  return SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_MATCH) false;
#undef SPLASH_DRAFT_HEADS_MATCH
}

// The dynamic convolutions of a draft layer (draft_conv), each run in two
// stages, before its attention or MLP and after it with the residual: a
// stage weighs a channel's row and the row before it, its two taps, each by
// a base weight plus the dynamic weight of the channel's group of 16
// channels. The draft projects every row's dynamic weights, for each stage,
// tap and group of a `hidden`-wide layer.
#define SPLASH_DRAFT_CONVOLUTION_STAGES 2u
#define SPLASH_DRAFT_CONVOLUTION_TAPS 2u
#define SPLASH_DRAFT_CONVOLUTION_GROUP 16u
inline constexpr uint32_t draft_dynamic_width(uint32_t hidden) {
  return SPLASH_DRAFT_CONVOLUTION_STAGES * SPLASH_DRAFT_CONVOLUTION_TAPS *
         (hidden / SPLASH_DRAFT_CONVOLUTION_GROUP);
}

// The batched draft kernels' grids cover exactly the dispatch's lanes:
// per-lane arrays hold those lanes, and entries past them are unread.

// A convolution stage (finish: the second, with the residual) of a draft
// `hidden` wide, a whole number of convolution groups.
struct DraftConvBatchParams {
  uint32_t finish;
  uint32_t hidden;
};

static_assert(sizeof(DraftConvBatchParams) == 8,
              "Draft convolution parameters are 8 bytes on both sides");

// The attention core deals the live ring tiles of one (lane, query group)
// round-robin to `splits` groups, the last of which also attends the eight
// current rows; a group's partial waits behind the grouped queries for the
// reduce, which combines the splits in order. The split count is the plan's
// (ops::DraftAttentionPlan), at most one a ring tile. The rings' slots
// per KV head (SPLASH_DRAFT_SLIDING_WINDOW) are compiled in. value_stride,
// the values ring's stride between head dimensions, is the window too (the
// op passes nothing else) but stays a run-time value: with it compiled into
// the value tiles, the split kernel returns wrong rows at random, and reports
// no error, on an M5 Max under full MTL_SHADER_VALIDATION; without validation
// its output is bitwise that of the run-time stride.
#define SPLASH_DRAFT_ATTENTION_TILE 128u
#define SPLASH_DRAFT_ATTENTION_MOST_SPLITS (SPLASH_DRAFT_SLIDING_WINDOW / SPLASH_DRAFT_ATTENTION_TILE)
struct DraftAttentionBatchParams {
  uint32_t value_stride;
  uint32_t lanes;
  uint32_t splits;
  uint32_t cache_length[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAttentionBatchParams) == 12 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft attention parameters are the same size on both sides");

// Per-layer KV geometry threaded from host to draft kernels:
// window == 0 means full attention (whole context [0, cache_length),
// linear KV with no ring wrap and no sliding window mask); window > 0
// keeps the compiled sliding-window ring path unchanged. kv_stride is
// the allocated slots per KV head (multiple of SPLASH_DRAFT_ATTENTION_TILE).
struct DraftLayerWindowParams {
  uint32_t window;
  uint32_t kv_stride;
};

static_assert(sizeof(DraftLayerWindowParams) == 8,
              "Draft layer window parameters are 8 bytes on both sides");

// The draft's inputs of the step after a verify (draft_ahead,
// ops::DraftAttention::addAhead), from what the verify left: lane l's step
// starts at position[l] plus the rows it retained (its retained count), its
// anchor the last token it retained (of `output_rows` output rows, at its
// lane rows' first row plus its count less one), the rest of its draft block
// `mask_token`; the attention's parameters (DraftAttentionBatchParams) take
// value_stride, the first `lanes` lanes and splits.
struct DraftAheadParams {
  uint32_t lanes;
  uint32_t mask_token;
  uint32_t value_stride;
  uint32_t splits;
  uint32_t output_rows;
  uint32_t position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAheadParams) == 20 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft ahead parameters are the same size on both sides");

struct DraftContextParams {
  uint32_t tokens;
  uint32_t start_position;
  uint32_t window;
  uint32_t kv_stride;
};

static_assert(sizeof(DraftContextParams) == 16,
              "Draft context prefill parameters are 16 bytes on both sides");

// The context commit of each lane's retained rows (the mask acceptance
// writes, AcceptBatchParams) of its lane rows (SplashLaneRows): the context
// rows among the block's target rows, the path's i-th at position
// start_position[l] + i, rotated by the lane's RoPE row i (a lane's RoPE rows
// are its verify block's positions, SPLASH_TARGET_VERIFY_ROWS a lane).
struct DraftContextBatchParams {
  uint32_t start_position[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t window;
  uint32_t kv_stride;
};

static_assert(sizeof(DraftContextBatchParams) == 8 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Draft context commit parameters are the same size on both sides");

// A context window holds, per ring slot, the draft's context row, from which
// every layer's ring keys and values are computed: 4-bit codes over groups of
// SPLASH_DRAFT_CONTEXT_GROUP values, all slots' codes first, then each
// group's fp16 scale and minimum. Its kernels run one simdgroup per row and
// group, SPLASH_DRAFT_CONTEXT_SIMDGROUPS to a threadgroup.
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
