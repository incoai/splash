#include "metal/kernels/common/chunk_attention_tile.h"

// A chunk's part over half a decode tile's part, in its split's pages and partials, which the tile's reduce combines.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, typename CacheElement, bool Int8Queries>
inline void splash_attention_lane_split(
    device bfloat *queries, device float *partials, device float *statistics, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashAttentionParams &params, constant SplashAttentionSplits &splits,
    constant ulong *page_tables, threadgroup SplashChunkScratch<HeadDim> &scratch, uint3 group, ushort lane,
    ushort simd_group) {
  constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
  constexpr uint Halves = SPLASH_ATTENTION_LANE_PARTS(QueryHeadsPerKVHead) / Parts;
  constexpr uint Rows = SPLASH_ATTENTION_TILE_ROWS / Parts / Halves;
  static_assert(Rows * QueryHeadsPerKVHead == SplashChunkRows, "half a tile's part is one of a chunk's");
  const uint split = splash_attention_split_index(splits, group.y), place = splits.part[group.y];
  const uint s = splits.sequence[group.y], split_count = splits.split_count[s], side = place % Halves;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS, Parts, HeadDim>(
          splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(
              params, sequence, rows, group.x, place / (Halves * Parts), splits.first_slot[s], split_count),
          place / Halves % Parts, split_count);
  const uint first = side * Rows;
  if (!tile.active || split >= tile.splits || tile.active_rows <= first)
    return;
  const uint anchor = sequence.committed_tokens;
  SplashChunkPart part{};
  part.slot = (tile.first_slot * Halves + split * (Halves - 1) + side) * SPLASH_ATTENTION_CHUNK_CODE_SLOTS;
  part.first_position = tile.first_position + first;
  part.last_position = tile.first_position + tile.active_rows - 1;
  part.first = (part.first_position - anchor) * QueryHeadsPerKVHead;
  part.active = min(Rows, tile.active_rows - first) * QueryHeadsPerKVHead;
  part.page_begin = splash_attention_first_page<Window>(
      splash_attention_window_position(params.trees, anchor, tile.first_position));
  part.page_end = splash_attention_pages(part.last_position + 1);
  part.pages_per_split = splash_attention_pages_per_split(part.page_end - part.page_begin, tile.splits);
  if (part.page_begin + split * part.pages_per_split >= part.page_end)
    return;
  splash_attention_chunk_split<KVHeads, QueryHeadsPerKVHead, HeadDim, Window, false, CacheElement, Int8Queries, false,
                               true>(queries, partials, statistics, nullptr, nullptr, params, page_tables, s, rows,
                                     group.x, part, split, {params.trees ? tree + rows.first : nullptr, anchor, 0, false},
                                     scratch, lane, simd_group);
}

#define LANE_ATTENTION_SPLIT(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                         \
  kernel void Name(device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                       \
                   device float *statistics [[buffer(2)]], device const SplashTreeRow *tree [[buffer(3)]],           \
                   device const SplashLaneRows *layout [[buffer(4)]],                                                \
                   constant SplashAttentionParams &params [[buffer(5)]],                                             \
                   constant SplashAttentionSplits &splits [[buffer(6)]],                                             \
                   constant ulong *page_tables [[buffer(7)]], uint3 group [[threadgroup_position_in_grid]],          \
                   ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup SplashChunkScratch<HeadDim> scratch;                                                                 \
    splash_attention_lane_split<Heads, Group, HeadDim, Window, CacheElement, Int8Queries>(                           \
        queries, partials, statistics, tree, layout, params, splits, page_tables, scratch, group, lane, simd_group); \
  }
#define LANE_ATTENTION_SPLITS(Suffix, Heads, Group, HeadDim, Window, Output)                        \
  LANE_ATTENTION_SPLIT(attention_q8_lanes##Suffix, Heads, Group, HeadDim, Window, int8_t, false)    \
  LANE_ATTENTION_SPLIT(attention_q8q_lanes##Suffix, Heads, Group, HeadDim, Window, int8_t, true)    \
  LANE_ATTENTION_SPLIT(attention_bf16_lanes##Suffix, Heads, Group, HeadDim, Window, bfloat, false)
SPLASH_ATTENTION_LANE_GEOMETRIES(LANE_ATTENTION_SPLITS)
#undef LANE_ATTENTION_SPLITS
LANE_ATTENTION_SPLIT(attention_q4_lanes_kv2_g16_d128, 2, 16, 128, 0, SplashKvQ4, false)
#undef LANE_ATTENTION_SPLIT
