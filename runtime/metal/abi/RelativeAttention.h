#pragma once

// Constants of relative attention (ops::RelativeAttention, kernels/shared/
// relative_attention.metal), shared by host dispatch code and Metal kernels:
// Inkling-2-Mini's attention, whose kernels take SplashAttentionParams
// (metal/abi/PagedAttention.h) as the paged attention's do.
#include "metal/abi/Gguf.h"
#include "metal/abi/PagedAttention.h"

// The kernels' one geometry, Inkling-2-Mini's: each of
// SPLASH_RELATIVE_ATTENTION_KV_HEADS KV heads of
// SPLASH_RELATIVE_ATTENTION_HEAD_DIM dimensions serves
// SPLASH_RELATIVE_ATTENTION_GROUP query heads.
#define SPLASH_RELATIVE_ATTENTION_KV_HEADS 8u
#define SPLASH_RELATIVE_ATTENTION_HEAD_DIM 128u
#define SPLASH_RELATIVE_ATTENTION_GROUP 3u
#define SPLASH_RELATIVE_ATTENTION_QUERY_HEADS (SPLASH_RELATIVE_ATTENTION_GROUP * SPLASH_RELATIVE_ATTENTION_KV_HEADS)

// Each query head of a row carries SPLASH_RELATIVE_ATTENTION_STATES relative
// states s. A key at backward distance d (the row's position less the key's)
// below SPLASH_RELATIVE_ATTENTION_EXTENT adds s . bias[d] to its score, a
// key past it nothing (the source's d_rel and rel_extent). The layer's bias
// table holds a row of as many states for each distance: [distance][state].
#define SPLASH_RELATIVE_ATTENTION_STATES 16u
#define SPLASH_RELATIVE_ATTENTION_EXTENT 1024u

// A projection row of relative attention, a row each of a command's packed
// rows: every query head's queries, then from the _GATE_OFFSET, _STATE_OFFSET
// and _SINK_OFFSET columns on their output gates, their relative states and
// their sinks, one a head, SPLASH_RELATIVE_ATTENTION_PROJECTION_WIDTH columns
// in all. The projection writing them has whole tiles of GGUF_TILE_COLUMNS
// outputs (ops::Linear), so its rows are _PROJECTION_STRIDE apart, the width
// rounded up to a tile; the columns past the width are padding, which nothing
// reads.
#define SPLASH_RELATIVE_ATTENTION_GATE_OFFSET \
  (SPLASH_RELATIVE_ATTENTION_QUERY_HEADS * SPLASH_RELATIVE_ATTENTION_HEAD_DIM)
#define SPLASH_RELATIVE_ATTENTION_STATE_OFFSET (2u * SPLASH_RELATIVE_ATTENTION_GATE_OFFSET)
#define SPLASH_RELATIVE_ATTENTION_SINK_OFFSET \
  (SPLASH_RELATIVE_ATTENTION_STATE_OFFSET + SPLASH_RELATIVE_ATTENTION_QUERY_HEADS * SPLASH_RELATIVE_ATTENTION_STATES)
#define SPLASH_RELATIVE_ATTENTION_PROJECTION_WIDTH \
  (SPLASH_RELATIVE_ATTENTION_SINK_OFFSET + SPLASH_RELATIVE_ATTENTION_QUERY_HEADS)
#define SPLASH_RELATIVE_ATTENTION_PROJECTION_STRIDE \
  ((SPLASH_RELATIVE_ATTENTION_PROJECTION_WIDTH + GGUF_TILE_COLUMNS - 1u) / GGUF_TILE_COLUMNS * GGUF_TILE_COLUMNS)

// The prepare clips each head of the queries and keys to an L2 norm of at
// most SPLASH_RELATIVE_ATTENTION_QK_CLIP (sqrt(512), qk_l2_clip_threshold),
// and of the relative states to SPLASH_RELATIVE_ATTENTION_STATE_CLIP
// (rel_l2_clip_threshold): x min(1, clip / (|x| + epsilon)), the source's
// epsilon. A position-scaled layer's (the full layers') queries and states
// are scaled by 1 + alpha ln(max((position + 1) / floor, 1))
// (log_scaling_alpha, log_scaling_n_floor), which grows their logits past
// the floor's positions.
#define SPLASH_RELATIVE_ATTENTION_QK_CLIP 22.627416997969522f
#define SPLASH_RELATIVE_ATTENTION_STATE_CLIP 8.0f
#define SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON 1e-6f
#define SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA 0.1f
#define SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR 8192.0f

// The kernels multiply the states by the table as a product of bf16 operands:
// its rows bf16, in descending distance between
// SPLASH_RELATIVE_ATTENTION_TABLE_PAD rows of zeros, the distances a page's
// product reaches past either end, entry e the distance
// SPLASH_RELATIVE_ATTENTION_TABLE_TOP - e; then as many rows of what bf16 left
// of each value, which a table of BF16's values, as Inkling-2-Mini's is, has
// none of (ops::RelativeAttention::writeBiasTable,
// SplashRelativeAttentionParams::low_table).
#define SPLASH_RELATIVE_ATTENTION_TABLE_PAD 64u
#define SPLASH_RELATIVE_ATTENTION_TABLE_TOP \
  (SPLASH_RELATIVE_ATTENTION_EXTENT - 1u + SPLASH_RELATIVE_ATTENTION_TABLE_PAD)
#define SPLASH_RELATIVE_ATTENTION_TABLE_ROWS \
  (SPLASH_RELATIVE_ATTENTION_EXTENT + 2u * SPLASH_RELATIVE_ATTENTION_TABLE_PAD)

// A sequence's fused rows, a row of each of a KV head's
// SPLASH_RELATIVE_ATTENTION_GROUP query heads after another, run in parts of
// SPLASH_RELATIVE_ATTENTION_PART_ROWS a KV head, a threadgroup each split of
// its history (kernels/common/relative_attention_part.h), wherever its rows'
// bounds fall: a decode lane's of up to ten rows in one, which stores the
// lane's K/V as it reads their pages, and a longer verify block's in two,
// after a dispatch that stores them as a prompt chunk's.
#define SPLASH_RELATIVE_ATTENTION_PART_ROWS 32u
#define SPLASH_RELATIVE_ATTENTION_PARTS(rows)                                        \
  (((rows) * SPLASH_RELATIVE_ATTENTION_GROUP + SPLASH_RELATIVE_ATTENTION_PART_ROWS - 1u) / \
   SPLASH_RELATIVE_ATTENTION_PART_ROWS)
// The most splits of a part, whose last to finish combines them.
#define SPLASH_RELATIVE_ATTENTION_SPLITS 32u
// The fewest pages a step of a part takes, of every form the kernels run in
// (relative_attention.metal): a split of one page takes as long.
#define SPLASH_RELATIVE_ATTENTION_STEP_PAGES 2u

// A dispatch of relative attention: `attention` with each sequence's slots
// from first_slot on, as many as its KV heads' parts have splits: a slot is a
// threadgroup of the grid, which has one dimension, and the partials and
// statistics of a part's rows. tile_sequence names the sequence of every eight
// of them, a KV head's share. writes_table: the out-projection reads a Table16
// of the rows, which the kernel writes too; low_table: the bias table's second
// rows hold something. A prompt chunk's sequence of one split may read its
// history in passes, a dispatch each, sequence d in passes[d] of them: pass
// `pass` reads pages [pass, pass + 1) x pass_pages, the last what is left, and
// a part leaves its state, the running output and its rows' references and
// sums, in its slot for the next.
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

// Which threadgroup reads and stores what, by functions the kernel and a test
// without a GPU (execution_plans_test.cc) both run. Threadgroup `within` of a
// sequence's: KV head by KV head, of each its splits, and of each all its
// `parts`, so that those that read the same pages run side by side and find
// them in the last level of cache.
struct SplashRelativeAttentionPlace {
  uint32_t kv_head;
  uint32_t split;
  uint32_t part;
};
inline SplashRelativeAttentionPlace splash_relative_attention_place(uint32_t within, uint32_t parts, uint32_t splits) {
  const uint32_t head = parts * splits, rest = within % head;
  return {within / head, rest / parts, rest % parts};
}

// The pages [begin, end) that split `split` of a part's `splits` reads of
// those its rows see, [first, pages): an even share, empty past them, and the
// splits that hold any (written); or, of a part alone that reads them in
// `passes`, those of pass `pass`, and whether an earlier pass holds any of them
// (resumes) and a later one (pauses). No page is in two splits' runs.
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
// Whether the split of a decode step's lane of one part that reads `run`
// stores the lane's rows on page `page`: on the pages it reads, so that no
// threadgroup reads a page that another one writes in the dispatch.
inline bool splash_relative_attention_stores(SplashRelativeAttentionRun run, uint32_t page) {
  return page >= run.begin && page < run.end;
}
