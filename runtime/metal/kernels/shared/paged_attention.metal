#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/paged_attention_tile.h"

// The page loop (splash_paged_attention_tile) over the tiles of a dispatch's
// sequences (SplashAttentionParams), each tile SPLASH_ATTENTION_TILE_ROWS
// query rows of one KV head: a decode step's lanes and a prompt chunk's
// sequences alike, every sequence in one dispatch, its rows those of its
// entry of the command's layout (`layout`). A decode step's split binds its
// tree rows (SplashAttentionParams::trees); a prompt's binds another buffer
// of the dispatch in their place, of which it reads nothing.

// Split: KV heads (and each one's tile parts, splash_attention_tile_part)
// vary first, then the dispatch's tiles, then history splits. A tile's
// sequence names its page table among the bindings.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, typename CacheElement,
          bool Int8Queries>
inline void splash_attention_split_phase(
    device bfloat *queries, device float *partials, device float *statistics,
    device const SplashKvPage *page_table0, device const SplashKvPage *page_table1,
    device const SplashKvPage *page_table2, device const SplashKvPage *page_table3,
    device const SplashKvPage *page_table4, device const SplashKvPage *page_table5,
    device const SplashKvPage *page_table6, device const SplashKvPage *page_table7,
    device const SplashTreeRow *tree, device const SplashLaneRows *layout, constant SplashAttentionParams &params,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, uint3 group, uint thread_index) {
  constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
  const uint split = group.z;
  const uint kv_head = group.x / Parts;
  const uint s = splash_attention_sequence_of_tile(params, group.y);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS, Parts, HeadDim>(
          splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(params, sequence, rows, kv_head,
                                                                      group.y - sequence.first_tile),
          group.x % Parts, sequence.split_count);
  if (!tile.active || split >= tile.splits)
    return;
  splash_paged_attention_tile<KVHeads, QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS / Parts, HeadDim, Window,
                              CacheElement, Int8Queries>(
      queries + tile.offset, SPLASH_LANE_BINDING(s, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7),
      params.kv, kv_head, tile.first_position, tile.active_rows, tile.splits, split, partials, statistics,
      tile.first_slot + split, scores, probabilities, row_max, row_sum, previous_scale, rescale,
      splash_attention_tree(params, sequence, rows, tree, tile.first_position), thread_index);
}

// Quantizes one tile part's bf16 queries to INT8 codes in place, once for
// every split of the tile: the codes take the first half of the tile's
// staging region and each fused row's scale the first M floats of its
// second half, where splash_paged_attention_tile's Int8Queries path reads
// them. A lane holds its quarter in registers across a barrier, so every
// lane has read all bf16 before any lane writes codes over it (in place,
// a lane's code bytes alias an earlier quarter's bf16 bytes). Same codes
// and scales (splash_attention_query_codes' math) the splits computed per
// split before, now computed once; their partials slots are untouched.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline void attention_q8q_codes_phase(device bfloat *queries, device const SplashLaneRows *layout,
                                      constant SplashAttentionParams &params, uint3 group, uint thread_index) {
  constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
  constexpr uint M = SPLASH_ATTENTION_TILE_ROWS / Parts * QueryHeadsPerKVHead;
  const uint kv_head = group.x / Parts;
  const uint s = splash_attention_sequence_of_tile(params, group.y);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS, Parts, HeadDim>(
          splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(params, sequence, rows, kv_head,
                                                                      group.y - sequence.first_tile),
          group.x % Parts, sequence.split_count);
  if (!tile.active)
    return;
  constexpr uint LanesPerRow = SplashAttentionLanesPerRow;
  constexpr uint Quarter = HeadDim / LanesPerRow;
  static_assert(LanesPerRow == 4, "two xor shuffles reduce each row's four lanes");
  static_assert(HeadDim >= sizeof(float) && Quarter % 4 == 0,
                "codes and a scale fit the bf16 tile, with whole float4 quarters");
  device bfloat *tile_queries = queries + tile.offset;
  const uint first =
      thread_index < LanesPerRow * M ? thread_index / LanesPerRow * HeadDim + thread_index % LanesPerRow * Quarter : 0;
  float4 values[Quarter / 4];
  float maximum = 0.0f;
  uint finite = 1;
  Int8Block block{};
  if (thread_index < LanesPerRow * M) {
    device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(tile_queries + first);
#pragma unroll
    for (uint i = 0; i < Quarter / 4; ++i) {
      const bfloat4 query = source[i];
      values[i] = float4(query);
      finite &= !int8_activation_not_finite(query);
      const float4 value = abs(values[i]);
      maximum = max(maximum, max(max(value.x, value.y), max(value.z, value.w)));
    }
    maximum = max(maximum, simd_shuffle_xor(maximum, 1));
    maximum = max(maximum, simd_shuffle_xor(maximum, 2));
    finite &= simd_shuffle_xor(finite, 1);
    finite &= simd_shuffle_xor(finite, 2);
    block = int8_activation_block(maximum);
  }
  // The aliased input is device memory: complete every lane's loads before
  // another lane overwrites those bytes with codes or scales.
  threadgroup_barrier(mem_flags::mem_device);
  if (thread_index < LanesPerRow * M) {
    device char4 *target =
        reinterpret_cast<device char4 *>(reinterpret_cast<device int8_t *>(tile_queries) + first);
#pragma unroll
    for (uint i = 0; i < Quarter / 4; ++i)
      target[i] = char4(int8_activation_code(values[i], block.inverse));
    if (thread_index % LanesPerRow == 0)
      reinterpret_cast<device float *>(reinterpret_cast<device uchar *>(tile_queries) +
                                       uint64_t{M} * HeadDim)[thread_index / LanesPerRow] =
          as_type<float>(int8_activation_bits(block.scale, finite != 0));
  }
}

// Reduce: a threadgroup of HeadDim threads per fused row of a tile, group.z
// the dispatch's tile, which writes the row as the out-projection's input
// (splash_attention_output_row): Gated by its query head's gate in its
// packed row, at its output row (splash_attention_output), and with Table
// into the out-projection's table too. A reduce that adds learned sinks
// passes the layer's, one per query head, last.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, bool Table, class... Sinks>
inline void splash_attention_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device bfloat *table, device float *sums, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, uint3 group, uint thread_index, threadgroup float *weights,
    threadgroup float *group_values, threadgroup bfloat *pairs, Sinks... sinks) {
  constexpr ushort M = SPLASH_ATTENTION_TILE_ROWS * QueryHeadsPerKVHead;
  constexpr ushort D = HeadDim;
  const uint fused_row = group.y;
  const uint s = splash_attention_sequence_of_tile(params, group.z);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile = splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(
      params, sequence, rows, group.x, group.z - sequence.first_tile);
  if (!tile.active || fused_row >= M || thread_index >= D)
    return;
  const bfloat value = splash_attention_reduce_row<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS,
                                                   SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead), HeadDim, Window>(
      partials, statistics, tile, sequence.split_count, params.trees != 0, sequence.committed_tokens, fused_row,
      thread_index, weights, group_values, splash_group_sinks<QueryHeadsPerKVHead>(group.x, sinks)...);
  const SplashAttentionOutput place = splash_attention_output(
      params, s, rows, tile.first_position - sequence.committed_tokens + fused_row / QueryHeadsPerKVHead);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, Table>(
      value, packed_qkv, hidden, table, sums, place.packed, place.output,
      group.x * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead, thread_index, place.writes, pairs);
}

#define PAGED_ATTENTION_SPLIT(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                   \
  kernel void Name(                                                                                           \
      device bfloat *queries [[buffer(0)]],                                                                   \
      device float *partials [[buffer(1)]],                                                                   \
      device float *statistics [[buffer(2)]],                                                                 \
      device const SplashKvPage *page_table0 [[buffer(3)]],                                                   \
      device const SplashKvPage *page_table1 [[buffer(4)]],                                                   \
      device const SplashKvPage *page_table2 [[buffer(5)]],                                                   \
      device const SplashKvPage *page_table3 [[buffer(6)]], device const SplashKvPage *page_table4 [[buffer(7)]], device const SplashKvPage *page_table5 [[buffer(8)]], device const SplashKvPage *page_table6 [[buffer(9)]], device const SplashKvPage *page_table7 [[buffer(10)]],                                                   \
      device const SplashTreeRow *tree [[buffer(11)]],                                                         \
      device const SplashLaneRows *layout [[buffer(12)]],                                                      \
      constant SplashAttentionParams &params [[buffer(13)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    constexpr uint M = Group * SPLASH_ATTENTION_TILE_ROWS / SPLASH_ATTENTION_TILE_PARTS(Group);               \
    constexpr uint N = SplashKvPageTokens;                                                                    \
    alignas(16) threadgroup float scores[M * N];                                                              \
    alignas(16) threadgroup bfloat probabilities[M * N];                                                      \
    threadgroup float row_max[M];                                                                             \
    threadgroup float row_sum[M];                                                                             \
    threadgroup float previous_scale[M];                                                                      \
    threadgroup atomic_uint rescale;                                                                          \
    splash_attention_split_phase<Heads, Group, HeadDim, Window, CacheElement, Int8Queries>(                   \
        queries, partials, statistics, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7, tree, layout,     \
        params, scores, probabilities, row_max, row_sum, previous_scale, &rescale, group, thread_index);      \
  }

PAGED_ATTENTION_SPLIT(attention_q8_split, 4, 6, 256, 0, int8_t, false)
PAGED_ATTENTION_SPLIT(attention_q8_split_kv2_g8, 2, 8, 256, 0, int8_t, false)
PAGED_ATTENTION_SPLIT(attention_q8_split_kv2_g16, 2, 16, 256, 0, int8_t, false)
// Four KV heads of 128 dimensions over the whole history, and over a window
// of the 512 keys before each row.
PAGED_ATTENTION_SPLIT(attention_q8_split_kv4_g8_d128, 4, 8, 128, 0, int8_t, false)
PAGED_ATTENTION_SPLIT(attention_q8_split_kv4_g8_d128_w512, 4, 8, 128, 512, int8_t, false)
// INT8 query codes against the INT8 keys, where a split reads enough pages
// (AttentionCalibration::int8QueriesFromPages).
PAGED_ATTENTION_SPLIT(attention_q8q_split, 4, 6, 256, 0, int8_t, true)
PAGED_ATTENTION_SPLIT(attention_q8q_split_kv2_g8, 2, 8, 256, 0, int8_t, true)
PAGED_ATTENTION_SPLIT(attention_q8q_split_kv2_g16, 2, 16, 256, 0, int8_t, true)
PAGED_ATTENTION_SPLIT(attention_q8q_split_kv4_g8_d128, 4, 8, 128, 0, int8_t, true)
PAGED_ATTENTION_SPLIT(attention_q8q_split_kv4_g8_d128_w512, 4, 8, 128, 512, int8_t, true)

// The one-time quantization of a q8q split dispatch's queries (above):
// threadgroup (kv head * parts + part, tile, sequence) like the split's,
// without its split dimension.
#define PAGED_ATTENTION_CODES(Name, Heads, Group, HeadDim)                                                     \
  kernel void Name(                                                                                           \
      device bfloat *queries [[buffer(0)]], device const SplashLaneRows *layout [[buffer(1)]],               \
      constant SplashAttentionParams &params [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]],     \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    attention_q8q_codes_phase<Heads, Group, HeadDim>(queries, layout, params, group, thread_index);            \
  }
PAGED_ATTENTION_CODES(attention_q8q_codes, 4, 6, 256)
PAGED_ATTENTION_CODES(attention_q8q_codes_kv2_g8, 2, 8, 256)
PAGED_ATTENTION_CODES(attention_q8q_codes_kv2_g16, 2, 16, 256)
PAGED_ATTENTION_CODES(attention_q8q_codes_kv4_g8_d128, 4, 8, 128)
PAGED_ATTENTION_CODES(attention_q8q_codes_kv4_g8_d128_w512, 4, 8, 128)
#undef PAGED_ATTENTION_CODES
// BF16 shares the page loop and reduction, without quantization scales.
PAGED_ATTENTION_SPLIT(attention_bf16_split, 4, 6, 256, 0, bfloat, false)
PAGED_ATTENTION_SPLIT(attention_bf16_split_kv2_g8, 2, 8, 256, 0, bfloat, false)
PAGED_ATTENTION_SPLIT(attention_bf16_split_kv2_g16, 2, 16, 256, 0, bfloat, false)
PAGED_ATTENTION_SPLIT(attention_bf16_split_kv4_g8_d128, 4, 8, 128, 0, bfloat, false)
PAGED_ATTENTION_SPLIT(attention_bf16_split_kv4_g8_d128_w512, 4, 8, 128, 512, bfloat, false)
#undef PAGED_ATTENTION_SPLIT

// Bindings: the partials and statistics, the projection's packed rows (a
// gated geometry's gates, another buffer of the dispatch for an ungated one),
// the out-projection's input rows, its table and the table's sums (other
// buffers of the dispatch without a table), the command's layout, then the
// parameters; a reduce that adds learned sinks binds the layer's, an F32 per
// query head, before them. Each is compiled plain and, _table16, writing
// the out-projection's Table16 input too.
#define PAGED_ATTENTION_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Gated, Table)                       \
  kernel void Name(                                                                                           \
      device const float *partials [[buffer(0)]],                                                             \
      device const float *statistics [[buffer(1)]],                                                           \
      device const bfloat *packed_qkv [[buffer(2)]],                                                          \
      device bfloat *hidden [[buffer(3)]],                                                                    \
      device bfloat *table [[buffer(4)]],                                                                     \
      device float *sums [[buffer(5)]],                                                                       \
      device const SplashLaneRows *layout [[buffer(6)]],                                                      \
      constant SplashAttentionParams &params [[buffer(7)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float weights[SplashAttentionMaximumSplits];                                                  \
    threadgroup float group_values[HeadDim / 32];                                                             \
    threadgroup bfloat pairs[HeadDim];                                                                        \
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, Gated, Table>(                               \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, group, thread_index, weights,   \
        group_values, pairs);                                                                                 \
  }
#define PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Gated, Table)                  \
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
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float weights[SplashAttentionMaximumSplits];                                                  \
    threadgroup float group_values[HeadDim / 32];                                                             \
    threadgroup bfloat pairs[HeadDim];                                                                        \
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, Gated, Table>(                               \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, group, thread_index, weights,   \
        group_values, pairs, sinks);                                                                          \
  }
#define PAGED_ATTENTION_REDUCE(Name, Heads, Group, HeadDim, Window, Gated)                                     \
  PAGED_ATTENTION_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Gated, false)                             \
  PAGED_ATTENTION_REDUCE_KERNEL(Name##_table16, Heads, Group, HeadDim, Window, Gated, true)
#define PAGED_ATTENTION_SINK_REDUCE(Name, Heads, Group, HeadDim, Window, Gated)                                \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Gated, false)                        \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name##_table16, Heads, Group, HeadDim, Window, Gated, true)
PAGED_ATTENTION_REDUCE(attention_reduce, 4, 6, 256, 0, true)
PAGED_ATTENTION_REDUCE(attention_reduce_kv2_g8, 2, 8, 256, 0, true)
PAGED_ATTENTION_REDUCE(attention_reduce_kv2_g16, 2, 16, 256, 0, true)
// Flint's layers have no output gate.
PAGED_ATTENTION_SINK_REDUCE(attention_reduce_kv4_g8_d128_sinks, 4, 8, 128, 0, false)
PAGED_ATTENTION_SINK_REDUCE(attention_reduce_kv4_g8_d128_w512_sinks, 4, 8, 128, 512, false)
#undef PAGED_ATTENTION_SINK_REDUCE
#undef PAGED_ATTENTION_REDUCE
#undef PAGED_ATTENTION_SINK_REDUCE_KERNEL
#undef PAGED_ATTENTION_REDUCE_KERNEL
