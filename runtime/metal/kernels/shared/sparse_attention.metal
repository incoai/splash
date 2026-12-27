#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/sparse_attention_tile.h"
#ifdef SPLASH_DIRECT_CHAIN_8
// The strict decode variant packs one independent list per verify row.
#undef SPLASH_SPARSE_PARTS
#define SPLASH_SPARSE_PARTS 8u
#define attention_block_lists spine_attention_block_lists
#endif

// Attention over token-major values through block lists.

constant constexpr uint kBlockListThreads = SPLASH_ATTENTION_BLOCK_LIST_THREADS;

// The bits of mask word `w` that name one of the first `blocks` blocks.
inline uint splash_history_word_bits(uint blocks, uint w) {
  const uint remaining = blocks - w * 32;
  return remaining >= 32 ? ~0u : (1u << remaining) - 1u;
}

// group.x is the list and group.y the sequence. Every thread takes a contiguous run of mask words, so the entries keep
// block order, a pair's within each of its three runs. A list never passes its stride, whatever the masks hold.
kernel void attention_block_lists(device const uint *mask [[buffer(0)]],
                                  device uint *lists [[buffer(1)]],
                                  device uint *counts [[buffer(2)]],
                                  device const SplashLaneRows *layout [[buffer(3)]],
#ifdef SPLASH_DIRECT_CHAIN_8
                                  device const SplashTreeRow *tree [[buffer(4)]],
                                  device const uint *row_masks [[buffer(5)]],
                                  constant SplashAttentionBlockListParams &p [[buffer(6)]],
#else
                                  constant SplashAttentionBlockListParams &p [[buffer(4)]],
#endif
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint3 simd_counts[kBlockListThreads / 32];
  if (group.y >= min(p.sequences, uint(SPLASH_MAXIMUM_BATCH_WIDTH)))
    return;
  const SplashAttentionBlockListSequence s = p.sequence[group.y];
  const SplashLaneRows entry = layout[s.sequence];
  const uint sequence_rows =
      entry.rows <= s.row_bound && ulong(entry.first) + entry.rows <= p.rows ? entry.rows : 0;
  constexpr uint Rows = SPLASH_ATTENTION_LIST_ROWS;
  const uint index = group.x, first_row = index * p.list_rows;
  if (first_row >= sequence_rows) {
    // A list past the sequence's rows but within its bound's tiles is read with the others, so it must be empty.
    if (tid == 0 && first_row / SPLASH_ATTENTION_TILE_ROWS * SPLASH_ATTENTION_TILE_ROWS < s.row_bound)
      counts[s.list + index] = 0;
    return;
  }
  const uint rows = min(min(Rows, p.list_rows), sequence_rows - first_row);
  const uint blocks = splash_sparse_history_blocks(s.first_position + first_row, rows);
  const uint words = min((blocks + 31) / 32, p.mask_words);
  const uint per = (words + kBlockListThreads - 1) / kBlockListThreads;
  const uint w0 = min(tid * per, words), w1 = min(w0 + per, words);
  device const uint *bits = mask + (ulong(entry.first) + first_row) * p.mask_words;
  auto word = [&](uint r,uint w){
    uint value=bits[ulong(r)*p.mask_words+w];
#ifdef SPLASH_DIRECT_CHAIN_8
    uint first=s.first_position/4;
    if(w>=first/32){
      value &= w==first/32?(1u<<(first%32))-1u:0u;
      uint id=entry.first+first_row+r,depth=0;
      for(uint path=tree[id].ancestors;path;path&=path-1,++depth){
        uint b=(s.first_position+depth)/4;
        if(b/32==w && (row_masks[id]&(1u<<ctz(path))))value|=1u<<(b%32);
      }
    }
#endif
    return value;
  };
  device uint *list = lists + ulong(s.list + index) * p.stride;
  const bool pair = p.list_rows == SPLASH_ATTENTION_PAIR_ROWS;
  // The blocks of each run in word `w`, all in the first unless the list is a pair's. Unrolled, so that each row's word
  // stays in a register; a short last list's missing rows read as zero.
  const auto run_bits = [&](uint w, thread uint *row_bits) __attribute__((always_inline)) {
    uint any = 0;
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
      row_bits[r] = r < rows ? word(r,w) : 0u;
      any |= row_bits[r];
    }
    const uint3 runs = pair ? uint3(row_bits[0] & row_bits[1], row_bits[0] & ~row_bits[1], row_bits[1] & ~row_bits[0])
                            : uint3(any, 0u, 0u);
    return runs & splash_history_word_bits(blocks, w);
  };
  uint row_bits[Rows];
  uint3 attended = 0u;
  for (uint w = w0; w < w1; ++w)
    attended += popcount(run_bits(w, row_bits));
  const uint3 inclusive = simd_prefix_inclusive_sum(attended);
  if (lane == 31)
    simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint3 before = inclusive - attended, total = 0u;
  for (uint g = 0; g < kBlockListThreads / 32; ++g) {
    before += g < sg ? simd_counts[g] : uint3(0u);
    total += simd_counts[g];
  }
  before += uint3(0u, total.x, total.x + total.y);
  for (uint w = w0; w < w1; ++w) {
    const uint3 runs = run_bits(w, row_bits);
#pragma unroll
    for (uint run = 0; run < 3; ++run) {
      uint any = runs[run];
      while (any) {
        const uint b = ctz(any);
        any &= any - 1;
        uint entry = (w * 32 + b) << SPLASH_ATTENTION_BLOCK_ROW_BITS;
#pragma unroll
        for (uint r = 0; r < Rows; ++r)
          entry |= (row_bits[r] >> b & 1u) << r;
        if (before[run] < p.stride)
          list[before[run]] = entry;
        ++before[run];
      }
    }
  }
  if (tid == 0)
    counts[s.list + index] = min(total.x + total.y + total.z, p.stride);
}

// Entries are null without a stride, and locations where the split binds none.
struct SplashSparseList {
  device const uint *entries;
  device const uint *locations;
  uint count;
};

inline SplashSparseList splash_sparse_list(device const uint *lists, device const uint *counts,
                                           uint stride, uint index, uint first_position,
                                           uint active_rows, device const uint *locations = nullptr) {
  const ulong offset = ulong(index) * stride;
  return {stride ? lists + offset : nullptr, locations ? locations + offset : nullptr,
          splash_sparse_list_count(counts, stride, index, first_position, active_rows)};
}

// group.x = (split * Parts + part) * Heads + head, and group.y is the dispatch's tile. One dimension, as a grid of KV
// heads by splits is slower at most counts.
#define SPARSE_SPLIT_BODY(Heads, Group, HeadDim, CacheElement, Located,        \
                          Locations, LocationPages)                            \
    constexpr uint Parts = SPLASH_SPARSE_PARTS;                                \
    constexpr uint Rows = SPLASH_ATTENTION_LIST_ROWS;                          \
    threadgroup SplashSparseScratch<CacheElement, Group, Rows, HeadDim>        \
        scratch;                                                               \
    const uint s = splash_attention_sequence_of_tile(params, group.y);         \
    constant SplashAttentionSequence &sequence = params.sequence[s];           \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s); \
    const uint kv_head = group.x % Heads, split = group.x / Heads / Parts;     \
    const uint first_row = group.x / Heads % Parts * Rows;                     \
    const uint tile_index = group.y - sequence.first_tile;                     \
    const SplashAttentionTile tile =                                           \
        splash_attention_tile<Heads, Group, HeadDim>(params, sequence, rows,   \
                                                     kv_head, tile_index);     \
    if (!tile.active || split >= tile.splits || first_row >= tile.active_rows) \
      return;                                                                  \
    const uint first_position = tile.first_position + first_row;               \
    const uint part_rows = min(Rows, tile.active_rows - first_row);            \
    const SplashSparseList list = splash_sparse_list(                          \
        lists, counts, sequence.block_stride,                                  \
        sequence.block_list + tile_index * Parts + first_row / Rows,           \
        first_position, part_rows, Locations);                                 \
    splash_sparse_attention_tile<Heads, Group, Rows, HeadDim, CacheElement,    \
                                 Located>(                                     \
        queries + tile.offset + ulong(first_row) * Group * HeadDim,            \
        splash_attention_page_table(page_tables, params, s),                   \
        params.kv, kv_head, first_position, first_row, part_rows,              \
        list.entries, list.count, list.locations, LocationPages,               \
        tile.splits, split, partials, statistics, tile.first_slot + split,     \
        scratch, splash_attention_tree(params, sequence, rows, tree,           \
                                       first_position),                        \
        params.trees && list.entries                                           \
            ? row_masks + rows.first +                                         \
                  (first_position - sequence.committed_tokens)                 \
            : nullptr,                                                         \
        thread_index);

#define SPARSE_SPLIT(Name, Heads, Group, HeadDim, CacheElement)                \
  kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const SplashTreeRow *tree [[buffer(3)]],                          \
      device const SplashLaneRows *layout [[buffer(4)]],                       \
      device const uint *lists [[buffer(5)]],                                  \
      device const uint *counts [[buffer(6)]],                                 \
      device const uint *row_masks [[buffer(7)]],                              \
      constant SplashAttentionParams &params [[buffer(8)]],                    \
      constant ulong *page_tables [[buffer(9)]],                               \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    SPARSE_SPLIT_BODY(Heads, Group, HeadDim, CacheElement, false,              \
                      nullptr, nullptr)                                        \
  }

#define SPARSE_LOCATED_SPLIT(Name, Heads, Group, HeadDim, CacheElement)        \
  kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const SplashTreeRow *tree [[buffer(3)]],                          \
      device const SplashLaneRows *layout [[buffer(4)]],                       \
      device const uint *lists [[buffer(5)]],                                  \
      device const uint *counts [[buffer(6)]],                                 \
      device const uint *row_masks [[buffer(7)]],                              \
      device const uint *locations [[buffer(8)]],                              \
      device const SplashKvPage *location_pages [[buffer(9)]],                 \
      constant SplashAttentionParams &params [[buffer(10)]],                   \
      constant ulong *page_tables [[buffer(11)]],                              \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    SPARSE_SPLIT_BODY(Heads, Group, HeadDim, CacheElement, true,               \
                      locations, location_pages)                               \
  }
#define SPARSE_SPLITS(Format, Suffix, Heads, Group, HeadDim, CacheElement)                            \
  SPARSE_SPLIT(attention_##Format##_sparse##Suffix, Heads, Group, HeadDim, CacheElement)               \
  SPARSE_LOCATED_SPLIT(attention_##Format##_sparse_located##Suffix, Heads, Group, HeadDim, CacheElement)
#ifndef SPLASH_DIRECT_CHAIN_8
SPARSE_SPLITS(q8, _kv2_g12_vt, 2, 12, 256, int8_t)
SPARSE_SPLITS(bf16, _kv2_g12_vt, 2, 12, 256, bfloat)
#endif
// Qwen4-35B-A3B's group of eight over the same two KV heads (_kv2_g8_vt).
SPARSE_SPLITS(q8, _kv2_g8_vt, 2, 8, 256, int8_t)
SPARSE_SPLITS(bf16, _kv2_g8_vt, 2, 8, 256, bfloat)
// The KV format Qwen4-35B-A3B was trained with.
SPARSE_SPLITS(nvfp4, _kv2_g8_vt, 2, 8, 256, SplashKvNvfp4)
#undef SPARSE_SPLITS
#undef SPARSE_LOCATED_SPLIT
#undef SPARSE_SPLIT
#undef SPARSE_SPLIT_BODY

// Also writes the out-projection's Table16 input with Table.
#define SPARSE_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Table)                 \
  kernel void Name(                                                            \
      device const float *partials [[buffer(0)]],                              \
      device const float *statistics [[buffer(1)]],                            \
      device const bfloat *packed_qkv [[buffer(2)]],                           \
      device bfloat *hidden [[buffer(3)]],                                     \
      device bfloat *table [[buffer(4)]],                                      \
      device float *sums [[buffer(5)]],                                        \
      device const SplashLaneRows *layout [[buffer(6)]],                       \
      device const uint *counts [[buffer(7)]],                                 \
      constant SplashAttentionParams &params [[buffer(8)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    constexpr uint Rows = SPLASH_ATTENTION_TILE_ROWS;                          \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                  \
    threadgroup float group_values[HeadDim / 32];                              \
    threadgroup bfloat pairs[HeadDim];                                         \
    const uint s = splash_attention_sequence_of_tile(params, group.z);         \
    constant SplashAttentionSequence &sequence = params.sequence[s];           \
    const uint fused_row = group.y, tile_index = group.z - sequence.first_tile; \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s); \
    const SplashAttentionTile tile = splash_attention_tile<Heads, Group,       \
        HeadDim>(params, sequence, rows, group.x, tile_index);                 \
    if (!tile.active || fused_row >= Rows * Group || thread_index >= HeadDim)  \
      return;                                                                  \
    const uint part = min(fused_row / Group, tile.active_rows - 1) /           \
                      SPLASH_ATTENTION_LIST_ROWS;                              \
    const uint part_row = part * SPLASH_ATTENTION_LIST_ROWS;                   \
    const uint count = splash_sparse_list_count(                               \
        counts, sequence.block_stride,                                         \
        sequence.block_list + tile_index * SPLASH_SPARSE_PARTS + part,         \
        tile.first_position + part_row,                                        \
        min(SPLASH_ATTENTION_LIST_ROWS, tile.active_rows - part_row));         \
    const bfloat value = splash_attention_combine_splits<Group, Rows, HeadDim>( \
        partials, statistics, tile.active_rows,                                \
        splash_sparse_written_splits(count, tile.splits), tile.first_slot,     \
        fused_row, thread_index, weights, group_values);                       \
    const SplashAttentionOutput place = splash_attention_output(               \
        params, s, rows,                                                       \
        tile.first_position - sequence.committed_tokens + fused_row / Group);  \
    splash_attention_output_row<Heads * Group, Heads, HeadDim, true, Table>(   \
        value, packed_qkv, hidden, table, sums, place.packed, place.output,    \
        group.x * Group + fused_row % Group, thread_index, place.writes,       \
        pairs);                                                                \
  }
#define SPARSE_REDUCE(Name, Heads, Group, HeadDim)                             \
  SPARSE_REDUCE_KERNEL(Name, Heads, Group, HeadDim, false)                     \
  SPARSE_REDUCE_KERNEL(Name##_table16, Heads, Group, HeadDim, true)
SPARSE_REDUCE(attention_sparse_reduce_kv2_g12_vt, 2, 12, 256)
SPARSE_REDUCE(attention_sparse_reduce_kv2_g8_vt, 2, 8, 256)
#undef SPARSE_REDUCE
#undef SPARSE_REDUCE_KERNEL
