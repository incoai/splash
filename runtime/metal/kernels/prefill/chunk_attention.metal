#include "metal/kernels/common/chunk_attention_tile.h"

// A prompt chunk's attention over every page of its history
// (ops::PagedAttention, a plan of StepKind::Prefill), for the geometries and
// page formats of the decode step's dense splits
// (kernels/shared/paged_attention.metal): the split, a threadgroup of a
// simdgroup per 32 dimensions of a head per KV head, part and split of the
// dispatch's sequences, which writes the rows of a sequence of one split
// itself, and the reduce of one other sequence's splits.

// Bindings: the staged queries, the partials and statistics (of a split that
// writes its rows, its INT8 query codes and, between its passes, its state),
// the packed rows, from which a gated geometry's gates are read, the
// out-projection's input rows, the command's layout, a layer's sinks where its
// geometry has them, then the parameters and the command's page tables.
#define ATTENTION_CHUNK_GATE(Name, Heads, Group, HeadDim, Window, Gated, CacheElement, Int8Queries, GatesAfterQueries) \
  kernel void Name(device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                       \
                   device float *statistics [[buffer(2)]], device const bfloat *packed_qkv [[buffer(3)]],            \
                   device bfloat *hidden [[buffer(4)]], device const SplashLaneRows *layout [[buffer(5)]],           \
                   constant SplashAttentionChunkParams &params [[buffer(6)]],                                        \
                   constant ulong *page_tables [[buffer(7)]], uint group [[threadgroup_position_in_grid]],           \
                   ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup SplashChunkScratch<HeadDim> scratch;                                                                 \
    splash_attention_chunk_phase<Heads, Group, HeadDim, Window, Gated, CacheElement, Int8Queries, GatesAfterQueries>( \
        queries, partials, statistics, packed_qkv, hidden, layout, params, page_tables, scratch, group, lane,        \
        simd_group);                                                                                                 \
  }
#define ATTENTION_CHUNK_GATED(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                        \
  ATTENTION_CHUNK_GATE(Name, Heads, Group, HeadDim, Window, true, CacheElement, Int8Queries, false)
#define ATTENTION_CHUNK_GATES_AFTER_QUERIES(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)          \
  ATTENTION_CHUNK_GATE(Name, Heads, Group, HeadDim, Window, true, CacheElement, Int8Queries, true)
#define ATTENTION_CHUNK_UNGATED(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                      \
  ATTENTION_CHUNK_GATE(Name, Heads, Group, HeadDim, Window, false, CacheElement, Int8Queries, false)
#define ATTENTION_CHUNK_SINKS(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                        \
  kernel void Name(device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                       \
                   device float *statistics [[buffer(2)]], device const bfloat *packed_qkv [[buffer(3)]],            \
                   device bfloat *hidden [[buffer(4)]], device const SplashLaneRows *layout [[buffer(5)]],           \
                   device const float *sinks [[buffer(6)]], constant SplashAttentionChunkParams &params [[buffer(7)]], \
                   constant ulong *page_tables [[buffer(8)]], uint group [[threadgroup_position_in_grid]],           \
                   ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup SplashChunkScratch<HeadDim> scratch;                                                                 \
    splash_attention_chunk_phase<Heads, Group, HeadDim, Window, false, CacheElement, Int8Queries>(                   \
        queries, partials, statistics, packed_qkv, hidden, layout, params, page_tables, scratch, group, lane,        \
        simd_group, sinks);                                                                                          \
  }
// A geometry's splits (SPLASH_ATTENTION_DENSE_GEOMETRIES): INT8 and BF16
// pages, and INT8 pages with INT8 queries.
#define ATTENTION_CHUNKS(Suffix, Heads, Group, HeadDim, Window, Output)                                              \
  ATTENTION_CHUNK_##Output(attention_q8_chunk##Suffix, Heads, Group, HeadDim, Window, int8_t, false)                 \
  ATTENTION_CHUNK_##Output(attention_q8q_chunk##Suffix, Heads, Group, HeadDim, Window, int8_t, true)                 \
  ATTENTION_CHUNK_##Output(attention_bf16_chunk##Suffix, Heads, Group, HeadDim, Window, bfloat, false)
SPLASH_ATTENTION_DENSE_GEOMETRIES(ATTENTION_CHUNKS)
#undef ATTENTION_CHUNKS
ATTENTION_CHUNK_GATES_AFTER_QUERIES(attention_q4_chunk_kv2_g16_d128, 2, 16, 128, 0, SplashKvQ4, false)
#undef ATTENTION_CHUNK_SINKS
#undef ATTENTION_CHUNK_UNGATED
#undef ATTENTION_CHUNK_GATES_AFTER_QUERIES
#undef ATTENTION_CHUNK_GATED
#undef ATTENTION_CHUNK_GATE

// Bindings: the partials and statistics, the packed rows, the
// out-projection's input rows, the command's layout, a layer's sinks where its
// geometry has them, then the parameters. A projection that reads a table
// prepares it of these rows.
#define ATTENTION_CHUNK_REDUCE_GATE(Suffix, Heads, Group, HeadDim, Window, Gated, GatesAfterQueries)                \
  kernel void attention_chunk_reduce##Suffix(                                                                        \
      device const float *partials [[buffer(0)]], device const float *statistics [[buffer(1)]],                      \
      device const bfloat *packed_qkv [[buffer(2)]], device bfloat *hidden [[buffer(3)]],                            \
      device const SplashLaneRows *layout [[buffer(4)]],                                                             \
      constant SplashAttentionChunkParams &params [[buffer(5)]],                                                     \
      uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {             \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                        \
    threadgroup float group_values[HeadDim / 32];                                                                    \
    splash_attention_chunk_reduce_phase<Heads, Group, HeadDim, Window, Gated, GatesAfterQueries>(                    \
        partials, statistics, packed_qkv, hidden, layout, params, group, thread_index, weights, group_values);       \
  }
#define ATTENTION_CHUNK_REDUCE_GATED(Suffix, Heads, Group, HeadDim, Window)                                          \
  ATTENTION_CHUNK_REDUCE_GATE(Suffix, Heads, Group, HeadDim, Window, true, false)
#define ATTENTION_CHUNK_REDUCE_GATES_AFTER_QUERIES(Suffix, Heads, Group, HeadDim, Window)                            \
  ATTENTION_CHUNK_REDUCE_GATE(Suffix, Heads, Group, HeadDim, Window, true, true)
#define ATTENTION_CHUNK_REDUCE_UNGATED(Suffix, Heads, Group, HeadDim, Window)                                        \
  ATTENTION_CHUNK_REDUCE_GATE(Suffix, Heads, Group, HeadDim, Window, false, false)
#define ATTENTION_CHUNK_REDUCE_SINKS(Suffix, Heads, Group, HeadDim, Window)                                          \
  kernel void attention_chunk_reduce##Suffix##_sinks(                                                                \
      device const float *partials [[buffer(0)]], device const float *statistics [[buffer(1)]],                      \
      device const bfloat *packed_qkv [[buffer(2)]], device bfloat *hidden [[buffer(3)]],                            \
      device const SplashLaneRows *layout [[buffer(4)]], device const float *sinks [[buffer(5)]],                    \
      constant SplashAttentionChunkParams &params [[buffer(6)]],                                                     \
      uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {             \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                        \
    threadgroup float group_values[HeadDim / 32];                                                                    \
    splash_attention_chunk_reduce_phase<Heads, Group, HeadDim, Window, false>(                                       \
        partials, statistics, packed_qkv, hidden, layout, params, group, thread_index, weights, group_values,        \
        sinks);                                                                                                      \
  }
#define ATTENTION_CHUNK_REDUCES(Suffix, Heads, Group, HeadDim, Window, Output)                                       \
  ATTENTION_CHUNK_REDUCE_##Output(Suffix, Heads, Group, HeadDim, Window)
SPLASH_ATTENTION_DENSE_GEOMETRIES(ATTENTION_CHUNK_REDUCES)
#undef ATTENTION_CHUNK_REDUCES
#undef ATTENTION_CHUNK_REDUCE_SINKS
#undef ATTENTION_CHUNK_REDUCE_UNGATED
#undef ATTENTION_CHUNK_REDUCE_GATES_AFTER_QUERIES
#undef ATTENTION_CHUNK_REDUCE_GATED
#undef ATTENTION_CHUNK_REDUCE_GATE
