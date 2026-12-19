#include "metal/kernels/common/sparse_chunk_tile.h"

// A prompt chunk's attention through block lists (ops::PagedAttention, a plan
// of StepKind::Prefill), for the geometries and page formats of the decode
// step's sparse splits (kernels/shared/sparse_attention.metal): the split and
// the reduce of a dense chunk (chunk_attention.metal), whose parts are the rows
// of a list each.

// Binds as a dense chunk's split, and the lists and their counts after the
// command's layout.
#define SPARSE_CHUNK(Name, Heads, Group, HeadDim, CacheElement)                                                       \
  kernel void Name(device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                       \
                   device float *statistics [[buffer(2)]], device const bfloat *packed_qkv [[buffer(3)]],            \
                   device bfloat *hidden [[buffer(4)]], device const SplashLaneRows *layout [[buffer(5)]],           \
                   device const uint *lists [[buffer(6)]], device const uint *counts [[buffer(7)]],                  \
                   constant SplashAttentionChunkParams &params [[buffer(8)]],                                        \
                   constant ulong *page_tables [[buffer(9)]], uint group [[threadgroup_position_in_grid]],           \
                   ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup SplashSparseChunkScratch<CacheElement, SPLASH_ATTENTION_LIST_ROWS * Group, HeadDim> scratch;         \
    splash_sparse_chunk_phase<Heads, Group, HeadDim, CacheElement>(                                                  \
        queries, partials, statistics, packed_qkv, hidden, layout, lists, counts, params, page_tables, scratch,      \
        group, lane, simd_group);                                                                                    \
  }
SPARSE_CHUNK(attention_q8_sparse_chunk_kv2_g12_vt, 2, 12, 256, int8_t)
SPARSE_CHUNK(attention_bf16_sparse_chunk_kv2_g12_vt, 2, 12, 256, bfloat)
SPARSE_CHUNK(attention_q8_sparse_chunk_kv2_g8_vt, 2, 8, 256, int8_t)
SPARSE_CHUNK(attention_bf16_sparse_chunk_kv2_g8_vt, 2, 8, 256, bfloat)
SPARSE_CHUNK(attention_nvfp4_sparse_chunk_kv2_g8_vt, 2, 8, 256, SplashKvNvfp4)
#undef SPARSE_CHUNK

// Binds as a dense chunk's reduce, and the lists' counts after the command's
// layout.
#define SPARSE_CHUNK_REDUCE(Name, Heads, Group, HeadDim)                                                              \
  kernel void Name(device const float *partials [[buffer(0)]], device const float *statistics [[buffer(1)]],         \
                   device const bfloat *packed_qkv [[buffer(2)]], device bfloat *hidden [[buffer(3)]],               \
                   device const SplashLaneRows *layout [[buffer(4)]], device const uint *counts [[buffer(5)]],       \
                   constant SplashAttentionChunkParams &params [[buffer(6)]],                                        \
                   uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) { \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                        \
    threadgroup float group_values[HeadDim / 32];                                                                    \
    splash_sparse_chunk_reduce_phase<Heads, Group, HeadDim>(partials, statistics, packed_qkv, hidden, layout,        \
                                                            counts, params, group, thread_index, weights,            \
                                                            group_values);                                           \
  }
SPARSE_CHUNK_REDUCE(attention_sparse_chunk_reduce_kv2_g12_vt, 2, 12, 256)
SPARSE_CHUNK_REDUCE(attention_sparse_chunk_reduce_kv2_g8_vt, 2, 8, 256)
#undef SPARSE_CHUNK_REDUCE
