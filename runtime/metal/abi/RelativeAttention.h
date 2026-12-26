#pragma once

#include "metal/abi/Gguf.h"
#include "metal/abi/PagedAttention.h"

#define SPLASH_RELATIVE_ATTENTION_KV_HEADS 8u
#define SPLASH_RELATIVE_ATTENTION_HEAD_DIM 128u
#define SPLASH_RELATIVE_ATTENTION_GROUP 3u
#define SPLASH_RELATIVE_ATTENTION_QUERY_HEADS (SPLASH_RELATIVE_ATTENTION_GROUP * SPLASH_RELATIVE_ATTENTION_KV_HEADS)

// A key at backward distance d below the extent adds states . bias[d] to its score, a key past it nothing; the
// table is [distance][state].
#define SPLASH_RELATIVE_ATTENTION_STATES 16u
#define SPLASH_RELATIVE_ATTENTION_EXTENT 1024u

// A projection row: the queries, then the gates, states and sinks of every head from their offsets on, padded to
// whole tiles of GGUF_TILE_COLUMNS.
#define SPLASH_RELATIVE_ATTENTION_GATE_OFFSET \
  (SPLASH_RELATIVE_ATTENTION_QUERY_HEADS * SPLASH_RELATIVE_ATTENTION_HEAD_DIM)
#define SPLASH_RELATIVE_ATTENTION_STATE_OFFSET (2u * SPLASH_RELATIVE_ATTENTION_GATE_OFFSET)
#define SPLASH_RELATIVE_ATTENTION_SINK_OFFSET \
  (SPLASH_RELATIVE_ATTENTION_STATE_OFFSET + SPLASH_RELATIVE_ATTENTION_QUERY_HEADS * SPLASH_RELATIVE_ATTENTION_STATES)
#define SPLASH_RELATIVE_ATTENTION_PROJECTION_WIDTH \
  (SPLASH_RELATIVE_ATTENTION_SINK_OFFSET + SPLASH_RELATIVE_ATTENTION_QUERY_HEADS)
#define SPLASH_RELATIVE_ATTENTION_PROJECTION_STRIDE \
  ((SPLASH_RELATIVE_ATTENTION_PROJECTION_WIDTH + GGUF_TILE_COLUMNS - 1u) / GGUF_TILE_COLUMNS * GGUF_TILE_COLUMNS)

// Heads are clipped to an L2 norm: x min(1, clip / (|x| + epsilon)). Position-scaled layers also multiply queries
// and states by 1 + alpha ln(max((position + 1) / floor, 1)).
#define SPLASH_RELATIVE_ATTENTION_QK_CLIP 22.627416997969522f
#define SPLASH_RELATIVE_ATTENTION_STATE_CLIP 8.0f
#define SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON 1e-6f
#define SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA 0.1f
#define SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR 8192.0f

// The table's bf16 rows: entry e is distance TABLE_TOP - e, between TABLE_PAD rows of zeros; then as many rows of
// what bf16 left of each value.
#define SPLASH_RELATIVE_ATTENTION_TABLE_PAD 64u
#define SPLASH_RELATIVE_ATTENTION_TABLE_TOP \
  (SPLASH_RELATIVE_ATTENTION_EXTENT - 1u + SPLASH_RELATIVE_ATTENTION_TABLE_PAD)
#define SPLASH_RELATIVE_ATTENTION_TABLE_ROWS \
  (SPLASH_RELATIVE_ATTENTION_EXTENT + 2u * SPLASH_RELATIVE_ATTENTION_TABLE_PAD)

// Rows of a KV head's query heads run fused, in parts of this many, a threadgroup for each split of the history.
#define SPLASH_RELATIVE_ATTENTION_PART_ROWS 32u
#define SPLASH_RELATIVE_ATTENTION_PARTS(rows)                                        \
  (((rows) * SPLASH_RELATIVE_ATTENTION_GROUP + SPLASH_RELATIVE_ATTENTION_PART_ROWS - 1u) / \
   SPLASH_RELATIVE_ATTENTION_PART_ROWS)
#define SPLASH_RELATIVE_ATTENTION_SPLITS 32u
#define SPLASH_RELATIVE_ATTENTION_STEP_PAGES 2u

// low_table: the bias table's second rows hold something. Sequence d reads its history in passes[d] dispatches,
// pass p the pages [p, p + 1) x pass_pages, leaving its state in the part's slot for the next.
struct SplashRelativeAttentionParams {
  SplashAttentionParams attention;
  uint32_t writes_table;
  uint32_t low_table;
  uint32_t pass;
  uint32_t pass_pages;
  uint8_t passes[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SplashRelativeAttentionParams) ==
                  sizeof(SplashAttentionParams) + 16 + SPLASH_MAXIMUM_BATCH_WIDTH,
              "relative attention parameters are the same size on both sides");
static_assert(sizeof(SplashRelativeAttentionParams) <= 4096, "a dispatch binds its parameters inline");

// Threadgroup `within` of a sequence's, by KV head, split and part, so that those reading the same pages run side
// by side.
struct SplashRelativeAttentionPlace {
  uint32_t kv_head;
  uint32_t split;
  uint32_t part;
};
inline SplashRelativeAttentionPlace splash_relative_attention_place(uint32_t within, uint32_t parts, uint32_t splits) {
  const uint32_t head = parts * splits, rest = within % head;
  return {within / head, rest / parts, rest % parts};
}

// The pages [begin, end) a split, or a pass of an unsplit part, reads; no page is in two splits' runs.
struct SplashRelativeAttentionRun {
  uint32_t begin;
  uint32_t end;
  uint32_t written;
  bool resumes;
  bool pauses;
};
inline SplashRelativeAttentionRun splash_relative_attention_run(uint32_t first, uint32_t pages, uint32_t splits,
                                                                uint32_t split, uint32_t pass, uint32_t pass_pages,
                                                                uint32_t passes) {
  if (pass >= passes) return {pages, pages, 0, false, false};
  if (passes > 1) {
    const uint32_t start = pass * pass_pages, stop = start + pass_pages;
    const uint32_t from = first > start ? first : start, to = pass + 1 < passes && stop < pages ? stop : pages;
    return {from, to, 1, from > first, to < pages};
  }
  const uint32_t each = (pages - first + splits - 1) / splits, begin = first + split * each, end = begin + each;
  return {begin, end < pages ? end : pages, (pages - first + each - 1) / each, false, false};
}
// Only the pages it reads, so that no threadgroup reads a page another one writes in the dispatch.
inline bool splash_relative_attention_stores(SplashRelativeAttentionRun run, uint32_t page) {
  return page >= run.begin && page < run.end;
}
