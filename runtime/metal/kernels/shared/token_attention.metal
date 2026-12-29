#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/kv_path_commit.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/token_attention_tile.h"

// A packed row holds the queries of every head, then the key and the value of the one K/V head.
constant constexpr uint kTokenWidth = uint(kTokenHeads) * kTokenDimension;
constant constexpr uint kTokenPacked = kTokenWidth + 2 * kTokenDimension;

#define TOKEN_ATTENTION_STORE(Name, CacheElement)                                                              \
  kernel void Name(device const bfloat *packed [[buffer(0)]], device const SplashLaneRows *layout [[buffer(1)]], \
                   constant SplashAttentionParams &params [[buffer(2)]], constant ulong *tables [[buffer(3)]], \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {      \
    SPLASH_STORE_MAXIMA_##CacheElement(TOKEN_ATTENTION_HEAD_DIMENSION)                                         \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, group.y);                           \
    if (group.x >= rows.rows) return;                                                                          \
    device const bfloat *row = packed + (ulong(rows.first) + group.x) * kTokenPacked + kTokenWidth + tid;      \
    splash_store_kv_slot<1, kTokenDimension, CacheElement, true, false>(                                       \
        splash_store_page(splash_attention_page_table(tables, params, group.y), params.sequence[group.y], group.x), \
        params.sequence[group.y], params.kv, maxima, 0, group.x, row[0], row[kTokenDimension], tid, lane, sg); \
  }
TOKEN_ATTENTION_STORE(token_attention_store_q8, int8_t)
TOKEN_ATTENTION_STORE(token_attention_store_bf16, bfloat)
#undef TOKEN_ATTENTION_STORE

// Row `at` of the command over its tokens [begin, end).
template <typename CacheElement>
inline TokenAttentionSource<CacheElement> token_attention_source(device bfloat *packed, device const uint *positions,
                                                                 constant TokenAttentionParams &p,
                                                                 constant ulong *tables, uint sequence, ulong at,
                                                                 SplashTokenRow row, uint begin, uint end) {
  return {packed + at * kTokenPacked,
          splash_lane_buffer<const SplashKvPage>(tables, sequence),
          SplashKvAddressing<1, kTokenDimension, CacheElement>(p.kv, 0),
          row,
          row.count() > p.selected ? positions + at * p.selected : nullptr,
          begin,
          end};
}

// A prompt's row. _pairs: for Apple9's lane layout.
#define TOKEN_ATTENTION_ROWS(Name, CacheElement, Tile)                                                         \
  kernel void Name(device bfloat *packed [[buffer(0)]], device const uint *positions [[buffer(1)]],            \
                   device const SplashLaneRows *layout [[buffer(2)]], device bfloat *hidden [[buffer(3)]],     \
                   constant TokenAttentionParams &p [[buffer(4)]], constant ulong *tables [[buffer(5)]],       \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {  \
    threadgroup Tile::Scratch<CacheElement> x;                                                                 \
    const SplashLaneRows rows = layout[group.y];                                                               \
    if (group.x >= rows.rows) return;                                                                          \
    const ulong at = ulong(rows.first) + group.x;                                                              \
    const SplashTokenRow row = splash_token_row(p.first_position[group.y], group.x, nullptr);                  \
    device bfloat *out = hidden + at * kTokenWidth;                                                            \
    Tile::run(token_attention_source<CacheElement>(packed, positions, p, tables, group.y, at, row, 0,          \
                                                   min(row.count(), p.selected)),                              \
              x, tid, lane, sg, [&](float value, float sum, uint head, uint dimension) {                       \
                out[head * kTokenDimension + dimension] = bfloat(value / sum);                                 \
              });                                                                                              \
  }
TOKEN_ATTENTION_ROWS(token_attention_rows_q8, int8_t, TokenAttentionRegisters)
TOKEN_ATTENTION_ROWS(token_attention_rows_bf16, bfloat, TokenAttentionRegisters)
TOKEN_ATTENTION_ROWS(token_attention_rows_q8_pairs, int8_t, TokenAttentionStaged)
TOKEN_ATTENTION_ROWS(token_attention_rows_bf16_pairs, bfloat, TokenAttentionStaged)
#undef TOKEN_ATTENTION_ROWS

// Partials are [row][part][head][dimension], statistics [row][part][head] a softmax's reference and sum.
#define TOKEN_ATTENTION_SPLIT(Name, CacheElement)                                                              \
  kernel void Name(device bfloat *packed [[buffer(0)]], device const uint *positions [[buffer(1)]],            \
                   device const SplashLaneRows *layout [[buffer(2)]], device const SplashTreeRow *tree [[buffer(3)]], \
                   device float *partials [[buffer(4)]], device float2 *statistics [[buffer(5)]],              \
                   constant TokenAttentionParams &p [[buffer(6)]], constant ulong *tables [[buffer(7)]],       \
                   uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {  \
    threadgroup TokenAttentionStaged::Scratch<CacheElement> x;                                                 \
    const SplashLaneRows rows = layout[group.z];                                                               \
    if (group.y >= rows.rows) return;                                                                          \
    const ulong at = ulong(rows.first) + group.y, slot = (at * p.parts + group.x) * kTokenHeads;               \
    const SplashTokenRow row = splash_token_row(p.first_position[group.z], group.y, tree + rows.first);        \
    const uint first = group.x * TOKEN_ATTENTION_PART_TOKENS, count = min(row.count(), p.selected);            \
    if (first >= count) return;                                                                                \
    TokenAttentionStaged::run(                                                                                 \
        token_attention_source<CacheElement>(packed, positions, p, tables, group.z, at, row, first,            \
                                             min(first + TOKEN_ATTENTION_PART_TOKENS, count)),                 \
        x, tid, lane, sg, [&](float value, float, uint head, uint dimension) {                                 \
          partials[(slot + head) * kTokenDimension + dimension] = value;                                       \
        });                                                                                                    \
    if (tid < kTokenHeads) statistics[slot + tid] = float2(x.softmax.reference[tid], x.softmax.sums[tid]);     \
  }
TOKEN_ATTENTION_SPLIT(token_attention_split_q8, int8_t)
TOKEN_ATTENTION_SPLIT(token_attention_split_bf16, bfloat)
#undef TOKEN_ATTENTION_SPLIT

// Adds a row's parts in their order. With writes_table also the register tile's table of its output and that table's
// sums; when unused, bind any other buffer of the dispatch.
kernel void token_attention_reduce(device const float *partials [[buffer(0)]],
                                   device const float2 *statistics [[buffer(1)]],
                                   device const SplashLaneRows *layout [[buffer(2)]],
                                   device const SplashTreeRow *tree [[buffer(3)]],
                                   device bfloat *hidden [[buffer(4)]],
                                   device bfloat *table [[buffer(5)]],
                                   device float *table_sums [[buffer(6)]],
                                   constant TokenAttentionParams &p [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  constexpr uint Simdgroups = TOKEN_ATTENTION_THREADS / 32, Spans = kTokenWidth / 64;
  threadgroup float weights[kTokenHeads][TOKEN_ATTENTION_PARTS];
  const SplashLaneRows rows = layout[group.y];
  if (group.x >= rows.rows) return;
  const ulong at = ulong(rows.first) + group.x;
  const SplashTokenRow row = splash_token_row(p.first_position[group.y], group.x, tree + rows.first);
  const uint count = min(row.count(), p.selected);
  const uint parts = (count + TOKEN_ATTENTION_PART_TOKENS - 1) / TOKEN_ATTENTION_PART_TOKENS;
  const ulong slot = at * p.parts * kTokenHeads;
  if (tid < kTokenHeads) {
    float reference = -INFINITY, sum = 0.0f;
    for (uint part = 0; part < parts; ++part) reference = max(reference, statistics[slot + part * kTokenHeads + tid].x);
    for (uint part = 0; part < parts; ++part) {
      const float2 own = statistics[slot + part * kTokenHeads + tid];
      weights[tid][part] = fast::exp2(own.x - reference);
      sum += weights[tid][part] * own.y;
    }
    for (uint part = 0; part < parts; ++part) weights[tid][part] /= sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A simdgroup writes 64 columns at a time, two a lane.
  for (uint span = sg; span < Spans; span += Simdgroups) {
    const uint column = span * 64 + 2 * lane, head = column / kTokenDimension;
    device const float *from = partials + slot * kTokenDimension + column;
    float2 sum = 0.0f;
    for (uint part = 0; part < parts; ++part)
      sum += weights[head][part] * *reinterpret_cast<device const float2 *>(from + ulong(part) * kTokenWidth);
    const bfloat2 value = bfloat2(sum);
    *reinterpret_cast<device bfloat2 *>(hidden + at * kTokenWidth + column) = value;
    if (p.writes_table)
      gguf_sg::Table16::write(table + at / 8 * kTokenWidth * 8,
                              table_sums + at / 8 * gguf_sg::Table16::sums_per_tile(kTokenWidth), kTokenWidth, span,
                              at % 8, lane, value.x, value.y);
  }
}

PAGED_ATTENTION_PATH_COMMIT(token_attention_commit_q8, 1, kTokenDimension, int8_t, true, false)
PAGED_ATTENTION_PATH_COMMIT(token_attention_commit_bf16, 1, kTokenDimension, bfloat, true, false)
#undef PAGED_ATTENTION_PATH_COMMIT
