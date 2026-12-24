#include "metal/abi/AneAttention.h"
#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/paged_attention_tile.h"

// The GPU side of ops::AneAttention: the queries and the history's oldest
// pages as the surfaces the Neural Engine reads, and the reduce that joins
// its outputs with the GPU's splits of the rest of the history.

constant constexpr uint AneHeads = ANE_ATTENTION_KV_HEADS;
constant constexpr uint AneGroup = ANE_ATTENTION_GROUP;
constant constexpr uint AneDim = ANE_ATTENTION_HEAD_DIMENSION;

// 32 columns (4 rows' 8 query heads) of one KV head a threadgroup, a thread a
// dimension, which writes its channel's columns.
kernel void ane_attention_queries(device const bfloat *queries [[buffer(0)]],
                                  device half *packed [[buffer(1)]],
                                  constant AneAttentionQueryParams &params [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint dimension [[thread_index_in_threadgroup]]) {
  const uint first = group.y * 32, limit = params.rows * AneGroup;
  device const bfloat *head = queries + ulong(group.x) * params.chunk_stride * AneGroup * AneDim + dimension;
  device half *channel = packed + ulong(group.x * AneDim + dimension) * params.stride;
  for (uint column = first; column < first + 32; ++column)
    channel[column] = column < limit ? half(float(head[ulong(column) * AneDim])) : 0.0h;
}

// A page of one KV head a threadgroup, a thread a dimension: its keys and
// values times their tokens' scales.
kernel void ane_attention_piece(device half *keys [[buffer(0)]],
                                device half *values [[buffer(1)]],
                                constant AneAttentionPieceParams &params [[buffer(2)]],
                                constant ulong *page_tables [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint dimension [[thread_index_in_threadgroup]]) {
  constexpr uint N = SplashKvPageTokens;
  const SplashKvAddressing<AneHeads, AneDim, int8_t, 8, 256> addressing(params.kv, group.x);
  device const SplashKvPage *table = reinterpret_cast<device const SplashKvPage *>(page_tables[0]);
  const auto page = addressing.page(table[params.first_page + group.y]);
  const ulong first = ulong(group.x * AneDim + dimension) * params.stride + group.y * N;
  for (uint token = 0; token < N; ++token) {
    keys[first + token] = half(float(page.keys[token * AneDim + dimension]) * page.key_scales[token]);
    values[first + token] = half(float(page.values[dimension * N + token]) * page.value_scales[token]);
  }
}

// By its exponent bits: fast math may fold isfinite() to true.
inline bool ane_attention_not_finite(half value) { return (as_type<ushort>(value) & 0x7c00) == 0x7c00; }

// Gemma 4's reduce of a full layer (attention_reduce_kv2_g8_d512_view,
// splash_attention_combine_splits) with the Neural Engine's pieces after the
// GPU's splits. A piece's output is its probabilities' sum of the values, 1 /
// (its largest probability) the sum its exponents had over its largest score,
// so exp(its maximum - the row's) over that probability weighs it. A maximum
// and a probability keep fp16's relative step, where a logarithm of the sum
// would keep 1/64 near 16.
template <bool Table>
inline void ane_attention_reduce(device const float *partials, device const float *statistics,
                                 device const bfloat *packed_qkv, device bfloat *hidden, device bfloat *table,
                                 device float *sums, device const SplashLaneRows *layout,
                                 const thread array<device const half *, ANE_ATTENTION_PIECES> &outputs,
                                 device atomic_uint *status, constant SplashAttentionParams &params,
                                 constant SplashAttentionSplits &splits, constant AneAttentionJoinParams &join,
                                 uint3 group, uint thread_index, threadgroup float2 *weights,
                                 threadgroup float *group_values, threadgroup bfloat *pairs) {
  constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS_D(AneGroup, AneDim);
  constexpr uint M = SPLASH_ATTENTION_TILE_ROWS / Parts * AneGroup;
  const uint fused_row = group.y, s = splash_attention_sequence_of_tile(params, group.z);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile whole = splash_attention_tile<AneHeads, AneGroup, AneDim>(
      params, sequence, rows, group.x, group.z - sequence.first_tile, splits.first_slot[s], splits.split_count[s]);
  if (!whole.active || fused_row >= M * Parts || thread_index >= AneDim) return;
  const SplashAttentionTile tile =
      splash_attention_tile_part<AneGroup, SPLASH_ATTENTION_TILE_ROWS, Parts, AneDim>(whole, fused_row / M,
                                                                                    splits.split_count[s]);
  const uint row = fused_row % M;
  bfloat value = bfloat(0.0f);
  if (tile.active && row / AneGroup < tile.active_rows) {
    const uint pages = splash_attention_pages(tile.first_position + tile.active_rows),
               per_split = splash_attention_pages_per_split(pages, tile.splits),
               written = (pages + per_split - 1) / per_split, terms = written + join.pieces;
    const uint column = (whole.first_position - sequence.committed_tokens) * AneGroup + fused_row;
    device const float2 *split_statistics = reinterpret_cast<device const float2 *>(statistics);
    float2 statistic = float2(-INFINITY, 0.0f);
    bool finite = true;
    if (thread_index < written) {
      statistic = split_statistics[(tile.first_slot + thread_index) * M + row];
    } else if (thread_index < terms) {
      device const half *output = outputs[thread_index - written] + column;
      const half largest = output[ulong(ANE_ATTENTION_CHANNELS + group.x) * join.stride],
                 probability = output[ulong(ANE_ATTENTION_CHANNELS + AneHeads + group.x) * join.stride];
      finite = !ane_attention_not_finite(largest) && !ane_attention_not_finite(probability) && probability > 0.0h;
      statistic = float2(float(largest), finite ? 1.0f / float(probability) : 0.0f);
    }
    const float group_maximum = simd_max(statistic.x);
    if (thread_index % 32 == 0) group_values[thread_index / 32] = group_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_maximum = simd_max(thread_index % 32 < AneDim / 32 ? group_values[thread_index % 32] : -INFINITY);
    if (thread_index < terms) {
      const float weight = fast::exp(statistic.x - row_maximum);
      weights[thread_index] = thread_index < written ? float2(weight, weight * statistic.y) : float2(weight * statistic.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float numerator = 0.0f, denominator = 0.0f;
    for (uint split = 0; split < written; ++split) {
      numerator += weights[split].x * partials[((tile.first_slot + split) * M + row) * AneDim + thread_index];
      denominator += weights[split].y;
    }
    for (uint piece = 0; piece < join.pieces; ++piece) {
      const half part = outputs[piece][ulong(group.x * AneDim + thread_index) * join.stride + column];
      finite &= !ane_attention_not_finite(part);
      numerator += weights[written + piece].x * float(part);
      denominator += weights[written + piece].y;
    }
    if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
    value = bfloat(denominator > 0.0f ? numerator / denominator : 0.0f);
  }
  const SplashAttentionOutput place = splash_attention_output(
      params, s, rows, whole.first_position - sequence.committed_tokens + fused_row / AneGroup);
  splash_attention_output_row<AneHeads * AneGroup, AneHeads, AneDim, false, Table, false>(
      value, packed_qkv, hidden, table, sums, place.packed, place.output,
      group.x * AneGroup + fused_row % AneGroup, thread_index, place.writes, pairs);
}

// The bindings of attention_reduce_kv2_g8_d512_view, the outputs and the
// status after its buffers and the join after its splits.
#define ANE_ATTENTION_REDUCE(Name, Table)                                                                      \
  kernel void Name(                                                                                           \
      device const float *partials [[buffer(0)]],                                                             \
      device const float *statistics [[buffer(1)]],                                                           \
      device const bfloat *packed_qkv [[buffer(2)]],                                                          \
      device bfloat *hidden [[buffer(3)]],                                                                    \
      device bfloat *table [[buffer(4)]],                                                                     \
      device float *sums [[buffer(5)]],                                                                       \
      device const SplashLaneRows *layout [[buffer(6)]],                                                      \
      device const half *output0 [[buffer(7)]],                                                               \
      device const half *output1 [[buffer(8)]],                                                               \
      device const half *output2 [[buffer(9)]],                                                               \
      device const half *output3 [[buffer(10)]],                                                              \
      device atomic_uint *status [[buffer(11)]],                                                              \
      constant SplashAttentionParams &params [[buffer(12)]],                                                  \
      constant SplashAttentionSplits &splits [[buffer(13)]],                                                  \
      constant AneAttentionJoinParams &join [[buffer(14)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float2 weights[SplashAttentionMaximumSplits + ANE_ATTENTION_PIECES];                          \
    threadgroup float group_values[AneDim / 32];                                                              \
    threadgroup bfloat pairs[AneDim];                                                                         \
    const array<device const half *, ANE_ATTENTION_PIECES> outputs = {output0, output1, output2, output3};    \
    ane_attention_reduce<Table>(partials, statistics, packed_qkv, hidden, table, sums, layout, outputs,       \
                                status, params, splits, join, group, thread_index, weights, group_values,     \
                                pairs);                                                                       \
  }
ANE_ATTENTION_REDUCE(attention_reduce_kv2_g8_d512_view_ane, false)
ANE_ATTENTION_REDUCE(attention_reduce_kv2_g8_d512_view_ane_table16, true)
#undef ANE_ATTENTION_REDUCE
static_assert(ANE_ATTENTION_PIECES == 4, "the reduce binds an output a piece");
static_assert(SplashAttentionMaximumSplits + ANE_ATTENTION_PIECES <= AneDim, "a thread a split and a piece");
