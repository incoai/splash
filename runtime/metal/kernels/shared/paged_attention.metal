#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/paged_attention_tile.h"

// A decode step's split binds its tree rows; a prompt's binds any buffer in their place, unread.

// KV heads vary first, then the places of the dispatch's list (SplashAttentionSplits).
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, typename CacheElement,
          bool Int8Queries>
inline void splash_attention_split_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashAttentionParams &params,
    constant SplashAttentionSplits &splits, constant ulong *page_tables,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, uint3 group, uint thread_index, threadgroup bfloat *stage) {
  constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
  static_assert(QueryHeadsPerKVHead <= 16, "a dense tile's parts take a group of at most sixteen");
  static_assert(Parts * SPLASH_ATTENTION_DISPATCH_SPLITS <= SPLASH_ATTENTION_LISTED_SPLITS,
                "a list holds a place for every part of a dispatch's splits");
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
  splash_paged_attention_tile<KVHeads, QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS / Parts, HeadDim, Window,
                              CacheElement, Int8Queries>(
      queries + tile.offset, splash_attention_page_table(page_tables, params, s),
      params.kv, kv_head, tile.first_position, tile.active_rows, tile.splits, split, partials, statistics,
      tile.first_slot + split, scores, probabilities, row_max, row_sum, previous_scale, rescale,
      splash_attention_tree(params, sequence, rows, tree, tile.first_position), thread_index, stage);
}

// A threadgroup of HeadDim threads writes one fused row of tile group.z.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, bool Table,
          bool GatesAfterQueries = false, bool Rotated = false, class... Sinks>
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
                                                   SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead), HeadDim, Window,
                                                   Rotated>(
      partials, statistics, tile, split_count, params.trees != 0, sequence.committed_tokens, fused_row,
      thread_index, weights, group_values, splash_group_sinks<QueryHeadsPerKVHead>(group.x, sinks)...);
  const SplashAttentionOutput place = splash_attention_output(
      params, s, rows, tile.first_position - sequence.committed_tokens + fused_row / QueryHeadsPerKVHead);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, Table, GatesAfterQueries>(
      value, packed_qkv, hidden, table, sums, place.packed, place.output,
      group.x * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead, thread_index, place.writes, pairs);
}

#define PAGED_ATTENTION_SPLIT(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                 \
  kernel void Name(                                                                                           \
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
    constexpr uint M = Group * SPLASH_ATTENTION_TILE_ROWS / SPLASH_ATTENTION_TILE_PARTS(Group);               \
    constexpr uint N = SplashKvPageTokens;                                                                    \
    alignas(16) threadgroup float scores[M * N];                                                              \
    alignas(16) threadgroup bfloat probabilities[M * N];                                                      \
    threadgroup float row_max[M];                                                                             \
    threadgroup float row_sum[M];                                                                             \
    threadgroup float previous_scale[M];                                                                      \
    alignas(16) threadgroup bfloat stage[splash_kv_stage_elements<CacheElement, HeadDim>()];                  \
    threadgroup atomic_uint rescale;                                                                          \
    splash_attention_split_phase<Heads, Group, HeadDim, Window, CacheElement, Int8Queries>(                   \
        queries, partials, statistics, tree, layout, params, splits, page_tables, scores, probabilities,      \
        row_max, row_sum, previous_scale, &rescale, group, thread_index, stage);                              \
  }

// q8q: INT8 pages with INT8 queries, as r8q, rk8v4q and r4q are of the rotated formats, which Muse Glimmer's geometry
// (GATES_AFTER_QUERIES) does not take.
#define PAGED_ATTENTION_ROTATED_SPLIT(Format, CacheElement, Suffix, Heads, Group, HeadDim, Window)            \
  PAGED_ATTENTION_SPLIT(attention_##Format##_split##Suffix, Heads, Group, HeadDim, Window, CacheElement, false) \
  PAGED_ATTENTION_SPLIT(attention_##Format##q_split##Suffix, Heads, Group, HeadDim, Window, CacheElement, true)
#define PAGED_ATTENTION_ROTATED_GATED(...) SPLASH_KV_ROTATED_FORMATS(PAGED_ATTENTION_ROTATED_SPLIT, __VA_ARGS__)
#define PAGED_ATTENTION_ROTATED_SINKS(...) SPLASH_KV_ROTATED_FORMATS(PAGED_ATTENTION_ROTATED_SPLIT, __VA_ARGS__)
#define PAGED_ATTENTION_ROTATED_GATES_AFTER_QUERIES(...)
#define PAGED_ATTENTION_SPLITS(Suffix, Heads, Group, HeadDim, Window, Output)                                 \
  PAGED_ATTENTION_SPLIT(attention_q8_split##Suffix, Heads, Group, HeadDim, Window, int8_t, false)             \
  PAGED_ATTENTION_SPLIT(attention_q8q_split##Suffix, Heads, Group, HeadDim, Window, int8_t, true)             \
  PAGED_ATTENTION_SPLIT(attention_bf16_split##Suffix, Heads, Group, HeadDim, Window, bfloat, false)           \
  PAGED_ATTENTION_ROTATED_##Output(Suffix, Heads, Group, HeadDim, Window)
SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_SPLITS)
#undef PAGED_ATTENTION_SPLITS
#undef PAGED_ATTENTION_ROTATED_GATES_AFTER_QUERIES
#undef PAGED_ATTENTION_ROTATED_SINKS
#undef PAGED_ATTENTION_ROTATED_GATED
#undef PAGED_ATTENTION_ROTATED_SPLIT
PAGED_ATTENTION_SPLIT(attention_q4_split_kv2_g16_d128, 2, 16, 128, 0, SplashKvQ4, false)
#undef PAGED_ATTENTION_SPLIT

// Without a gate or a table, their buffers may be any of the dispatch's. _table16 also writes the out-projection's
// Table16 input.
#define PAGED_ATTENTION_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Table, GatesAfterQueries, Rotated) \
  kernel void Name(                                                                                           \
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
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, true, Table, GatesAfterQueries, Rotated>(    \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, splits, group, thread_index,   \
        weights, group_values, pairs);                                                                        \
  }
#define PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Table, Rotated)               \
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
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, false, Table, false, Rotated>(               \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, splits, group, thread_index,   \
        weights, group_values, pairs, sinks);                                                                 \
  }
#define PAGED_ATTENTION_REDUCE_PAIR(Name, Heads, Group, HeadDim, Window, GatesAfterQueries, Rotated)          \
  PAGED_ATTENTION_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, false, GatesAfterQueries, Rotated)       \
  PAGED_ATTENTION_REDUCE_KERNEL(Name##_table16, Heads, Group, HeadDim, Window, true, GatesAfterQueries, Rotated)
#define PAGED_ATTENTION_SINK_REDUCE_PAIR(Name, Heads, Group, HeadDim, Window, Rotated)                        \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, false, Rotated)                     \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name##_table16, Heads, Group, HeadDim, Window, true, Rotated)
#define PAGED_ATTENTION_REDUCE_GATED(Suffix, Heads, Group, HeadDim, Window)                                   \
  PAGED_ATTENTION_REDUCE_PAIR(attention_reduce##Suffix, Heads, Group, HeadDim, Window, false, false)          \
  PAGED_ATTENTION_REDUCE_PAIR(attention_rotated_reduce##Suffix, Heads, Group, HeadDim, Window, false, true)
#define PAGED_ATTENTION_REDUCE_GATES_AFTER_QUERIES(Suffix, Heads, Group, HeadDim, Window)                     \
  PAGED_ATTENTION_REDUCE_PAIR(attention_reduce##Suffix, Heads, Group, HeadDim, Window, true, false)
#define PAGED_ATTENTION_REDUCE_SINKS(Suffix, Heads, Group, HeadDim, Window)                                   \
  PAGED_ATTENTION_SINK_REDUCE_PAIR(attention_reduce##Suffix##_sinks, Heads, Group, HeadDim, Window, false)    \
  PAGED_ATTENTION_SINK_REDUCE_PAIR(attention_rotated_reduce##Suffix##_sinks, Heads, Group, HeadDim, Window, true)
#define PAGED_ATTENTION_REDUCES(Suffix, Heads, Group, HeadDim, Window, Output)                                \
  PAGED_ATTENTION_REDUCE_##Output(Suffix, Heads, Group, HeadDim, Window)
SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_REDUCES)
#undef PAGED_ATTENTION_REDUCES
#undef PAGED_ATTENTION_REDUCE_SINKS
#undef PAGED_ATTENTION_REDUCE_GATES_AFTER_QUERIES
#undef PAGED_ATTENTION_REDUCE_GATED
#undef PAGED_ATTENTION_SINK_REDUCE_PAIR
#undef PAGED_ATTENTION_REDUCE_PAIR
#undef PAGED_ATTENTION_SINK_REDUCE_KERNEL
#undef PAGED_ATTENTION_REDUCE_KERNEL
