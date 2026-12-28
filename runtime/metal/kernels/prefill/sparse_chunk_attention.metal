#include "metal/kernels/common/sparse_chunk_tile.h"

// chunk_attention.metal's split and reduce over listed rows.

// Binds as a dense chunk's split, then the lists and their counts after the command's layout.
#define SPARSE_CHUNK(Name, Heads, Group, HeadDim, Rows, CacheElement, ...)                                            \
  kernel void Name(device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                       \
                   device float *statistics [[buffer(2)]], device const bfloat *packed_qkv [[buffer(3)]],            \
                   device bfloat *hidden [[buffer(4)]], device const SplashLaneRows *layout [[buffer(5)]],           \
                   device const uint *lists [[buffer(6)]], device const uint *counts [[buffer(7)]],                  \
                   constant SplashAttentionChunkParams &params [[buffer(8)]],                                        \
                   constant ulong *page_tables [[buffer(9)]], uint group [[threadgroup_position_in_grid]],           \
                   ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup __VA_ARGS__ scratch;                                                                                 \
    splash_sparse_chunk_phase<Heads, Group, HeadDim, Rows, CacheElement>(                                            \
        queries, partials, statistics, packed_qkv, hidden, layout, lists, counts, params, page_tables, scratch,      \
        group, lane, simd_group);                                                                                    \
  }
#define SPARSE_CHUNK_LOCATED(Name, Heads, Group, HeadDim, Rows, CacheElement, ...)                                     \
  kernel void Name(device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                         \
                   device float *statistics [[buffer(2)]], device const bfloat *packed_qkv [[buffer(3)]],              \
                   device bfloat *hidden [[buffer(4)]], device const SplashLaneRows *layout [[buffer(5)]],             \
                   device const uint *lists [[buffer(6)]], device const uint *counts [[buffer(7)]],                    \
                   device const uint *locations [[buffer(8)]], device const SplashKvPage *location_pages [[buffer(9)]],\
                   constant SplashAttentionChunkParams &params [[buffer(10)]],                                         \
                   constant ulong *page_tables [[buffer(11)]], uint group [[threadgroup_position_in_grid]],            \
                   ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {  \
    threadgroup __VA_ARGS__ scratch;                                                                                   \
    splash_sparse_chunk_phase<Heads, Group, HeadDim, Rows, CacheElement, __VA_ARGS__, true>(                           \
        queries, partials, statistics, packed_qkv, hidden, layout, lists, counts, params, page_tables, scratch, group, \
        lane, simd_group, locations, location_pages);                                                                  \
  }
#define SPARSE_CHUNK_LISTS(Format, Suffix, Heads, Group, HeadDim, CacheElement)                                       \
  SPARSE_CHUNK(attention_##Format##_sparse_chunk##Suffix, Heads, Group, HeadDim, SPLASH_ATTENTION_LIST_ROWS,          \
               CacheElement, SplashSparseChunkScratch<CacheElement, SPLASH_ATTENTION_LIST_ROWS * Group, HeadDim>)     \
  SPARSE_CHUNK_LOCATED(attention_##Format##_sparse_chunk_located##Suffix, Heads, Group, HeadDim,                      \
                       SPLASH_ATTENTION_LIST_ROWS, CacheElement,                                                      \
                       SplashSparseChunkScratch<CacheElement, SPLASH_ATTENTION_LIST_ROWS * Group, HeadDim>)
SPARSE_CHUNK_LISTS(q8, _kv2_g12_vt, 2, 12, 256, int8_t)
SPARSE_CHUNK_LISTS(bf16, _kv2_g12_vt, 2, 12, 256, bfloat)
SPARSE_CHUNK_LISTS(q8, _kv2_g8_vt, 2, 8, 256, int8_t)
SPARSE_CHUNK_LISTS(bf16, _kv2_g8_vt, 2, 8, 256, bfloat)
SPARSE_CHUNK_LISTS(nvfp4, _kv2_g8_vt, 2, 8, 256, SplashKvNvfp4)
SPARSE_CHUNK(attention_q8_sparse_chunk_pairs_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_PAIR_ROWS, int8_t,
             SplashSparsePairScratch<8, 256, false>)
SPARSE_CHUNK_LOCATED(attention_q8_sparse_chunk_pairs_located_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_PAIR_ROWS, int8_t,
                     SplashSparsePairScratch<8, 256, false>)
SPARSE_CHUNK(attention_q8q_sparse_chunk_pairs_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_PAIR_ROWS, int8_t,
             SplashSparsePairScratch<8, 256, true>)
SPARSE_CHUNK_LOCATED(attention_q8q_sparse_chunk_pairs_located_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_PAIR_ROWS, int8_t,
                     SplashSparsePairScratch<8, 256, true>)
#undef SPARSE_CHUNK_LISTS
#undef SPARSE_CHUNK_LOCATED
#undef SPARSE_CHUNK

// Binds as a dense chunk's reduce, then the lists' counts after the command's layout.
#define SPARSE_CHUNK_REDUCE(Name, Heads, Group, HeadDim, Rows, Step)                                                  \
  kernel void Name(device const float *partials [[buffer(0)]], device const float *statistics [[buffer(1)]],         \
                   device const bfloat *packed_qkv [[buffer(2)]], device bfloat *hidden [[buffer(3)]],               \
                   device const SplashLaneRows *layout [[buffer(4)]], device const uint *counts [[buffer(5)]],       \
                   constant SplashAttentionChunkParams &params [[buffer(6)]],                                        \
                   uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) { \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                        \
    threadgroup float group_values[HeadDim / 32];                                                                    \
    splash_sparse_chunk_reduce_phase<Heads, Group, HeadDim, Rows, Step>(partials, statistics, packed_qkv, hidden,   \
                                                                        layout, counts, params, group, thread_index,  \
                                                                        weights, group_values);                       \
  }
SPARSE_CHUNK_REDUCE(attention_sparse_chunk_reduce_kv2_g12_vt, 2, 12, 256, SPLASH_ATTENTION_LIST_ROWS,
                    SPLASH_ATTENTION_CHUNK_LIST_STEP)
SPARSE_CHUNK_REDUCE(attention_sparse_chunk_reduce_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_LIST_ROWS,
                    SPLASH_ATTENTION_CHUNK_LIST_STEP)
SPARSE_CHUNK_REDUCE(attention_sparse_chunk_pairs_reduce_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_PAIR_ROWS,
                    SPLASH_ATTENTION_PAIR_LIST_STEP)
SPARSE_CHUNK_REDUCE(attention_sparse_chunk_int8_reduce_kv2_g8_vt, 2, 8, 256, SPLASH_ATTENTION_PAIR_ROWS,
                    SPLASH_ATTENTION_INT8_LIST_STEP)
#undef SPARSE_CHUNK_REDUCE
