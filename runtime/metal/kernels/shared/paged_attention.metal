#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/paged_attention_tile.h"

// The page loop (splash_paged_attention_tile) over the tiles of a dispatch's
// sequences (SplashAttentionParams), each tile SPLASH_ATTENTION_TILE_ROWS
// query rows of one KV head: a decode step's lanes and a prompt chunk's
// sequences alike, every sequence in one dispatch, its rows those of its
// entry of the command's layout (`layout`). A decode step's split binds its
// tree rows (SplashAttentionParams::trees); a prompt's binds another buffer
// of the dispatch in their place, of which it reads nothing.

// Split: KV heads vary first, then the places of the dispatch's list
// (SplashAttentionSplits), each a history split of a tile's part
// (splash_attention_tile_part). A place's sequence names its page table among
// the command's (splash_attention_page_table).
// Parts and ScoreScaleBits default to every existing
// kernel's: the head dimension's parts (SPLASH_ATTENTION_TILE_PARTS_D) and
// 1/sqrt(HeadDim) (splash_attention_score_scale).
// PageKVHeads and PageHeadDim: a view's pages (SplashKvAddressing).
// LiveRows: the rows of a part the kernel computes, all of them by default;
// of fewer it takes steps of no more rows a lane (the host's choice).
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, typename CacheElement,
          bool Int8Queries, uint Parts = SPLASH_ATTENTION_TILE_PARTS_D(QueryHeadsPerKVHead, HeadDim),
          uint ScoreScaleBits = 0, uint PageKVHeads = KVHeads, uint PageHeadDim = HeadDim,
          uint LiveRows = SPLASH_ATTENTION_TILE_ROWS / Parts>
inline void splash_attention_split_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashAttentionParams &params,
    constant SplashAttentionSplits &splits, constant ulong *page_tables,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, uint3 group, uint thread_index, threadgroup bfloat *stage) {
  static_assert(QueryHeadsPerKVHead <= 16, "a dense tile's parts take a group of at most sixteen");
  static_assert(Parts <= SPLASH_ATTENTION_DENSE_PARTS, "a list holds a place for every part of a dispatch's splits");
  const uint split = splash_attention_split_index(splits, group.y);
  const uint kv_head = group.x;
  const uint s = splits.sequence[group.y], part = splits.part[group.y], split_count = splits.split_count[s];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS, Parts, HeadDim>(
          splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(
              params, sequence, rows, kv_head, part / Parts, splits.first_slot[s], split_count),
          part % Parts, split_count);
  if (!tile.active || split >= tile.splits)
    return;
  // A verify step of 4n + 1 rows leaves its last part one row, a quarter of
  // the part's work where the rows' scores and values are most of it.
  if constexpr (HeadDim == 512 && LiveRows == 4 && !Int8Queries) {
    if (tile.active_rows == 1) {
      splash_paged_attention_tile<KVHeads, QueryHeadsPerKVHead, 1, HeadDim, Window, CacheElement, Int8Queries,
                                  ScoreScaleBits, PageKVHeads, PageHeadDim, SPLASH_ATTENTION_TILE_ROWS / Parts>(
          queries + tile.offset, splash_attention_page_table(page_tables, params, s),
          params.kv, kv_head, tile.first_position, tile.active_rows, tile.splits, split, partials, statistics,
          tile.first_slot + split, scores, probabilities, row_max, row_sum, previous_scale, rescale,
          splash_attention_tree(params, sequence, rows, tree, tile.first_position), thread_index, stage);
      return;
    }
  }
  splash_paged_attention_tile<KVHeads, QueryHeadsPerKVHead, LiveRows, HeadDim, Window, CacheElement, Int8Queries,
                              ScoreScaleBits, PageKVHeads, PageHeadDim, SPLASH_ATTENTION_TILE_ROWS / Parts>(
      queries + tile.offset, splash_attention_page_table(page_tables, params, s),
      params.kv, kv_head, tile.first_position, tile.active_rows, tile.splits, split, partials, statistics,
      tile.first_slot + split, scores, probabilities, row_max, row_sum, previous_scale, rescale,
      splash_attention_tree(params, sequence, rows, tree, tile.first_position), thread_index, stage);
}

// Reduce: a threadgroup of HeadDim threads per fused row of a tile, group.z
// the dispatch's tile, which writes the row as the out-projection's input
// (splash_attention_output_row): Gated by its query head's gate in its
// packed row (after every head's queries with GatesAfterQueries), at its
// output row (splash_attention_output), and with Table
// into the out-projection's table too. A reduce that adds learned sinks
// passes the layer's, one per query head, last.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, bool Table,
          bool GatesAfterQueries = false, uint Parts = SPLASH_ATTENTION_TILE_PARTS_D(QueryHeadsPerKVHead, HeadDim),
          class... Sinks>
inline void splash_attention_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device bfloat *table, device float *sums, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, constant SplashAttentionSplits &splits, uint3 group, uint thread_index,
    threadgroup float2 *weights, threadgroup float *group_values, threadgroup bfloat *pairs, Sinks... sinks) {
  constexpr ushort M = SPLASH_ATTENTION_TILE_ROWS * QueryHeadsPerKVHead;
  constexpr ushort D = HeadDim;
  const uint fused_row = group.y;
  const uint s = splash_attention_sequence_of_tile(params, group.z), split_count = splits.split_count[s];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile = splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(
      params, sequence, rows, group.x, group.z - sequence.first_tile, splits.first_slot[s], split_count);
  if (!tile.active || fused_row >= M || thread_index >= D)
    return;
  const bfloat value = splash_attention_reduce_row<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS,
                                                   Parts, HeadDim, Window>(
      partials, statistics, tile, split_count, params.trees != 0, sequence.committed_tokens, fused_row,
      thread_index, weights, group_values, splash_group_sinks<QueryHeadsPerKVHead>(group.x, sinks)...);
  const SplashAttentionOutput place = splash_attention_output(
      params, s, rows, tile.first_position - sequence.committed_tokens + fused_row / QueryHeadsPerKVHead);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, Table, GatesAfterQueries>(
      value, packed_qkv, hidden, table, sums, place.packed, place.output,
      group.x * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead, thread_index, place.writes, pairs);
}

// A split of Parts parts a tile, its scores scaled by ScoreScaleBits, over
// pages laid out as PageHeads heads of PageHeadDim (a view,
// kv::Layout::baseView, or the geometry's own), which computes LiveRows rows
// of each part.
#define PAGED_ATTENTION_SPLIT_ROWS(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries, Parts,       \
                                   ScoreScaleBits, PageHeads, PageHeadDim, LiveRows)                          \
  kernel void Name(                                                                                        \
      device bfloat *queries [[buffer(0)]],                                                                   \
      device float *partials [[buffer(1)]],                                                                   \
      device float *statistics [[buffer(2)]],                                                                 \
      device const SplashTreeRow *tree [[buffer(3)]],                                                         \
      device const SplashLaneRows *layout [[buffer(4)]],                                                      \
      constant SplashAttentionParams &params [[buffer(5)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(6)]],                                                   \
      constant ulong *page_tables [[buffer(7)]],                                                              \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    constexpr uint M = Group * (LiveRows);                                                                    \
    constexpr uint N = SplashKvPageTokens;                                                                    \
    alignas(16) threadgroup float scores[M * N];                                                              \
    alignas(16) threadgroup bfloat probabilities[M * N];                                                      \
    threadgroup float row_max[M];                                                                             \
    threadgroup float row_sum[M];                                                                             \
    threadgroup float previous_scale[M];                                                                      \
    constexpr bool packed = is_same<CacheElement, SplashKvQ4>::value;                                         \
    alignas(16) threadgroup bfloat stage[packed ? N * HeadDim : 1];                                           \
    threadgroup atomic_uint rescale;                                                                          \
    splash_attention_split_phase<Heads, Group, HeadDim, Window, CacheElement, Int8Queries, (Parts),           \
                                 (ScoreScaleBits), (PageHeads), (PageHeadDim), (LiveRows)>(                   \
        queries, partials, statistics, tree, layout, params, splits, page_tables, scores, probabilities,      \
        row_max, row_sum, previous_scale, &rescale, group, thread_index, stage);                              \
  }
#define PAGED_ATTENTION_SPLIT_PAGES(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries, Parts,      \
                                    ScoreScaleBits, PageHeads, PageHeadDim)                                   \
  PAGED_ATTENTION_SPLIT_ROWS(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries, Parts,           \
                             ScoreScaleBits, PageHeads, PageHeadDim, SPLASH_ATTENTION_TILE_ROWS / (Parts))
#define PAGED_ATTENTION_SPLIT(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                 \
  PAGED_ATTENTION_SPLIT_PAGES(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries,                \
                              SPLASH_ATTENTION_TILE_PARTS_D(Group, HeadDim), 0, Heads, HeadDim)

// A geometry's splits (SPLASH_ATTENTION_DENSE_GEOMETRIES): INT8 pages; INT8
// query codes against the INT8 keys, where a split reads enough pages
// (AttentionCalibration::int8QueriesFromPages); and BF16 pages, which share
// the page loop and reduction, without quantization scales.
#define PAGED_ATTENTION_SPLITS(Suffix, Heads, Group, HeadDim, Window, Output)                                 \
  PAGED_ATTENTION_SPLIT(attention_q8_split##Suffix, Heads, Group, HeadDim, Window, int8_t, false)             \
  PAGED_ATTENTION_SPLIT(attention_q8q_split##Suffix, Heads, Group, HeadDim, Window, int8_t, true)             \
  PAGED_ATTENTION_SPLIT(attention_bf16_split##Suffix, Heads, Group, HeadDim, Window, bfloat, false)
SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_SPLITS)
#undef PAGED_ATTENTION_SPLITS
// Gemma 4 26B-A4B's full layers: 16 query heads over 2 KV
// heads of 512 dimensions (a group of eight), the whole history, scores
// scaled by 1.0. Two parts of 32 fused rows (SPLASH_ATTENTION_TILE_PARTS_D),
// for the pipeline check. No host row selects them yet.
#define GEMMA_D512_SPLIT(Name, CacheElement, Int8Queries)                                                       \
  PAGED_ATTENTION_SPLIT_PAGES(Name, 2, 8, 512, 0, CacheElement, Int8Queries,                                   \
                              SPLASH_ATTENTION_TILE_PARTS_D(8u, 512u), SPLASH_ATTENTION_SCORE_SCALE_ONE, 2, 512)
static_assert(SPLASH_ATTENTION_TILE_PARTS_D(8u, 512u) == 2, "a d512 group of eight runs two parts");
GEMMA_D512_SPLIT(attention_q8_split_kv2_g8_d512, int8_t, false)
GEMMA_D512_SPLIT(attention_q8q_split_kv2_g8_d512, int8_t, true)
GEMMA_D512_SPLIT(attention_bf16_split_kv2_g8_d512, bfloat, false)
#undef GEMMA_D512_SPLIT
// Gemma 4 26B-A4B, every score scaled by
// 1.0 (its q and k norms carry the scale). Its pages hold 8 KV heads of 256:
// - the sliding layers' (_kv8_g2_w1023): 16 query heads over the 8 (a group
//   of two, one part of 16 fused rows), the window of the 1023 keys before
//   each row (sliding_window 1024 with the row's own, llama.cpp's
//   LLAMA_SWA_TYPE_STANDARD: masked at p1 - p0 >= 1024);
// - the full layers' (_kv2_g8_d512_view): 16 query heads over 2 KV heads of
//   512 stored as a view in the same pages, the whole history; two parts of
//   32 fused rows (SPLASH_ATTENTION_TILE_PARTS_D), at most a dispatch's list
//   holds (SPLASH_ATTENTION_DENSE_PARTS).
#define GEMMA_SPLITS(Format, CacheElement, Int8Queries)                                                         \
  PAGED_ATTENTION_SPLIT_PAGES(attention_##Format##_split_kv8_g2_w1023, 8, 2, 256, 1023, CacheElement,          \
                              Int8Queries, SPLASH_ATTENTION_TILE_PARTS_D(2u, 256u),                            \
                              SPLASH_ATTENTION_SCORE_SCALE_ONE, 8, 256)                                         \
  PAGED_ATTENTION_SPLIT_PAGES(attention_##Format##_split_kv2_g8_d512_view, 2, 8, 512, 0, CacheElement,         \
                              Int8Queries, SPLASH_ATTENTION_TILE_PARTS_D(8u, 512u),                            \
                              SPLASH_ATTENTION_SCORE_SCALE_ONE, 8, 256)
static_assert(SPLASH_ATTENTION_TILE_PARTS_D(2u, 256u) == 1, "a group of two runs one part");
GEMMA_SPLITS(q8, int8_t, false)
GEMMA_SPLITS(q8q, int8_t, true)
GEMMA_SPLITS(bf16, bfloat, false)
#undef GEMMA_SPLITS
// The full layers' split of one row a step (_r1), a plain step's and each of
// the MTP drafter's: a part of four computed three rows nobody reads.
#define GEMMA_ONE_ROW_SPLIT(Format, CacheElement)                                                               \
  PAGED_ATTENTION_SPLIT_ROWS(attention_##Format##_split_kv2_g8_d512_view_r1, 2, 8, 512, 0, CacheElement, false, \
                             SPLASH_ATTENTION_TILE_PARTS_D(8u, 512u), SPLASH_ATTENTION_SCORE_SCALE_ONE, 8, 256, 1)
GEMMA_ONE_ROW_SPLIT(q8, int8_t)
GEMMA_ONE_ROW_SPLIT(bf16, bfloat)
#undef GEMMA_ONE_ROW_SPLIT
PAGED_ATTENTION_SPLIT(attention_q4_split_kv2_g16_d128, 2, 16, 128, 0, SplashKvQ4, false)
#undef PAGED_ATTENTION_SPLIT
#undef PAGED_ATTENTION_SPLIT_PAGES
#undef PAGED_ATTENTION_SPLIT_ROWS

// Bindings: the partials and statistics, the projection's packed rows (a
// gated geometry's gates, another buffer of the dispatch for an ungated one),
// the out-projection's input rows, its table and the table's sums (other
// buffers of the dispatch without a table), the command's layout, then the
// parameters and the splits; a reduce that adds learned sinks binds the
// layer's, an F32 per query head, before them. Each is compiled plain and,
// _table16, writing the out-projection's Table16 input too. A SINKS
// geometry's reduce has no output gate (Flint's layers have none), nor has
// Gemma 4's (Gated false).
#define PAGED_ATTENTION_REDUCE_KERNEL_GATE(Name, Heads, Group, HeadDim, Window, Gated, Table, GatesAfterQueries) \
  kernel void Name(                                                                                         \
      device const float *partials [[buffer(0)]],                                                             \
      device const float *statistics [[buffer(1)]],                                                           \
      device const bfloat *packed_qkv [[buffer(2)]],                                                          \
      device bfloat *hidden [[buffer(3)]],                                                                    \
      device bfloat *table [[buffer(4)]],                                                                     \
      device float *sums [[buffer(5)]],                                                                       \
      device const SplashLaneRows *layout [[buffer(6)]],                                                      \
      constant SplashAttentionParams &params [[buffer(7)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(8)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                 \
    threadgroup float group_values[HeadDim / 32];                                                             \
    threadgroup bfloat pairs[HeadDim];                                                                        \
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, (Gated), Table, GatesAfterQueries>(          \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, splits, group, thread_index,   \
        weights, group_values, pairs);                                                                        \
  }
#define PAGED_ATTENTION_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Table, GatesAfterQueries)          \
  PAGED_ATTENTION_REDUCE_KERNEL_GATE(Name, Heads, Group, HeadDim, Window, true, Table, GatesAfterQueries)
#define PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Table)                        \
  kernel void Name(                                                                                           \
      device const float *partials [[buffer(0)]],                                                             \
      device const float *statistics [[buffer(1)]],                                                           \
      device const bfloat *packed_qkv [[buffer(2)]],                                                          \
      device bfloat *hidden [[buffer(3)]],                                                                    \
      device bfloat *table [[buffer(4)]],                                                                     \
      device float *sums [[buffer(5)]],                                                                       \
      device const SplashLaneRows *layout [[buffer(6)]],                                                      \
      device const float *sinks [[buffer(7)]],                                                                \
      constant SplashAttentionParams &params [[buffer(8)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(9)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                 \
    threadgroup float group_values[HeadDim / 32];                                                             \
    threadgroup bfloat pairs[HeadDim];                                                                        \
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, false, Table>(                               \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, splits, group, thread_index,   \
        weights, group_values, pairs, sinks);                                                                 \
  }
#define PAGED_ATTENTION_REDUCE_GATED(Suffix, Heads, Group, HeadDim, Window)                                   \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix, Heads, Group, HeadDim, Window, false, false)        \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix##_table16, Heads, Group, HeadDim, Window, true, false)
#define PAGED_ATTENTION_REDUCE_GATES_AFTER_QUERIES(Suffix, Heads, Group, HeadDim, Window)                     \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix, Heads, Group, HeadDim, Window, false, true)         \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix##_table16, Heads, Group, HeadDim, Window, true, true)
#define PAGED_ATTENTION_REDUCE_SINKS(Suffix, Heads, Group, HeadDim, Window)                                   \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(attention_reduce##Suffix##_sinks, Heads, Group, HeadDim, Window, false)  \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(attention_reduce##Suffix##_sinks_table16, Heads, Group, HeadDim, Window, true)
#define PAGED_ATTENTION_REDUCES(Suffix, Heads, Group, HeadDim, Window, Output)                                \
  PAGED_ATTENTION_REDUCE_##Output(Suffix, Heads, Group, HeadDim, Window)
SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_REDUCES)
#undef PAGED_ATTENTION_REDUCES
#undef PAGED_ATTENTION_REDUCE_SINKS
#undef PAGED_ATTENTION_REDUCE_GATES_AFTER_QUERIES
#undef PAGED_ATTENTION_REDUCE_GATED
// Gemma 4's reduces of its splits above, named as they are
// (ops::PagedAttention plans a split and its reduce by one suffix): no output
// gate, no sinks. A reduce reads only partials, so a view's is the reduce of
// its own geometry.
#define GEMMA_REDUCE(Name, Heads, Group, HeadDim, Window)                                                       \
  PAGED_ATTENTION_REDUCE_KERNEL_GATE(Name, Heads, Group, HeadDim, Window, false, false, false)                \
  PAGED_ATTENTION_REDUCE_KERNEL_GATE(Name##_table16, Heads, Group, HeadDim, Window, false, true, false)
GEMMA_REDUCE(attention_reduce_kv2_g8_d512, 2, 8, 512, 0)
GEMMA_REDUCE(attention_reduce_kv8_g2_w1023, 8, 2, 256, 1023)
GEMMA_REDUCE(attention_reduce_kv2_g8_d512_view, 2, 8, 512, 0)
#undef GEMMA_REDUCE
#undef PAGED_ATTENTION_SINK_REDUCE_KERNEL
#undef PAGED_ATTENTION_REDUCE_KERNEL
#undef PAGED_ATTENTION_REDUCE_KERNEL_GATE
