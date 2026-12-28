#include "metal/abi/TokenIndexer.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/radix_select.h"
#include "metal/kernels/common/token_rows.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// A row attends the `selected` tokens it sees of the highest scores, sum_h g_h relu(q_h . k), of equal ones the
// earliest. Queries and keys are int8, each with a scale; scores are fp32 in a unit of the row's own.

constant constexpr uint kDimension = TOKEN_INDEXER_DIMENSION, kHeads = TOKEN_INDEXER_HEADS;
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kProjected = TOKEN_INDEXER_PROJECTED, kProjectedBytes = kProjected * sizeof(float);
// Over this a sum of products is at most 127 x 127 x 128 / 4096, which leaves a sampled token's fp16 score the keys'
// scales on either side.
constant constexpr float kScoreUnit = 0x1p12f;

// The keys of table entry `page`; `offset` is in bytes, the layer's within each entry's plane.
struct TokenIndexPage {
  device int8_t *codes;
  device float *scales;
};
inline TokenIndexPage token_index_page(device const SplashKvPage *table, uint offset, uint page) {
  const SplashKvPage entry = table[page];
  const uint index = splash_kv_page_index(entry);
  device uchar *keys = splash_kv_extent(entry, index) + offset + ulong(index) * TOKEN_INDEXER_PAGE_BYTES;
  return {reinterpret_cast<device int8_t *>(keys), reinterpret_cast<device float *>(keys + kPageTokens * kDimension)};
}

// Over a threadgroup of kDimension threads.
template <class Value> inline Value token_index_sum(Value value, threadgroup float4 *sums, uint lane, uint sg) {
#pragma clang fp reassociate(off)
  value = simd_sum(value);
  if (lane == 0) sums[sg] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float4 sum = sums[0] + sums[1] + sums[2] + sums[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (is_same_v<Value, float>) return sum.x; else return sum;
}
inline float4 token_index_largest(float4 value, threadgroup float4 *largest, uint lane, uint sg) {
  value = simd_max(fabs(value));
  if (lane == 0) largest[sg] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  value = max(max(largest[0], largest[1]), max(largest[2], largest[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return value;
}

// Stores the layer norm of a row's raw key in its slot of the index and, where a row selects, the row's query heads and
// their weights.
kernel void token_index_project(device const bfloat *input [[buffer(0)]],
                                device const float *head_weights [[buffer(1)]],
                                device const bfloat *weight [[buffer(2)]],
                                device const bfloat *bias [[buffer(3)]],
                                device const float *queries [[buffer(4)]],
                                device float *projected [[buffer(5)]],
                                device const SplashLaneRows *layout [[buffer(6)]],
                                constant TokenIndexerParams &p [[buffer(7)]],
                                constant ulong *tables [[buffer(8)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 shared[kDimension / 32];
  const SplashLaneRows rows = layout[group.y];
  if (group.x >= rows.rows) return;
  const ulong row = ulong(rows.first) + group.x;
  device float *own = projected + row * kProjected;
  const float raw = own[tid], centered = raw - token_index_sum(raw, shared, lane, sg) / kDimension;
  const float variance = token_index_sum(centered * centered, shared, lane, sg) / kDimension;
  const float key = centered * rsqrt(variance + TOKEN_INDEXER_EPSILON) * float(weight[tid]) + float(bias[tid]);
  const Int8Block block = int8_activation_block(token_index_largest(key, shared, lane, sg).x);
  const uint slot = p.first_position[group.y] + group.x, place = slot % kPageTokens;
  const TokenIndexPage page = token_index_page(splash_lane_buffer<const SplashKvPage>(tables, group.y), p.index_offset,
                                               slot / kPageTokens);
  page.codes[place * kDimension + tid] = int8_t(int8_activation_code(key, block.inverse));
  if (tid == 0) page.scales[place] = block.scale;
  if (!p.selects) return;
  device const float *heads = queries + row * kHeads * kDimension + tid;
  const float4 query(heads[0], heads[kDimension], heads[2 * kDimension], heads[3 * kDimension]);
  const float4 largest = token_index_largest(query, shared, lane, sg);
  float4 mixed = 0.0f;
  for (uint i = tid; i < p.hidden; i += kDimension)
    mixed += float(input[row * p.hidden + i]) * float4(head_weights[i], head_weights[p.hidden + i],
                                                       head_weights[2 * p.hidden + i], head_weights[3 * p.hidden + i]);
  mixed = token_index_sum(mixed, shared, lane, sg);
  // Every thread has read the raw key.
  threadgroup_barrier(mem_flags::mem_device);
#pragma unroll
  for (uint h = 0; h < kHeads; ++h) {
    const Int8Block head = int8_activation_block(largest[h]);
    reinterpret_cast<device int8_t *>(own)[h * kDimension + tid] = int8_t(int8_activation_code(query[h], head.inverse));
    mixed[h] *= head.scale;
  }
  const float unit = dot(fabs(mixed), 1.0f) * kScoreUnit;
  if (tid < kHeads) own[kDimension + tid] = unit > 0.0f ? mixed[tid] / unit : 0.0f;
}

// The place of a page's sampled token, another in every page so that no period of a text meets the sample's.
inline uint token_index_sampled(uint page) { return page * 0x9e3779b9u >> 27; }
static_assert(kPageTokens == 32, "five bits name a page's token");
// A score's order in as many bits as it has, in which 0 and -0 tie, and the sampled score of one.
inline uint token_index_rank(float score) {
  const int bits = as_type<int>(score), magnitude = bits & 0x7fffffff;
  return uint(bits < 0 ? -magnitude : magnitude) ^ 0x80000000u;
}
inline uint token_index_rank(half score) {
  const int bits = as_type<short>(score), magnitude = bits & 0x7fff;
  return uint((bits < 0 ? -magnitude : magnitude) + 0x8000);
}
inline half token_index_ranked(uint rank) {
  const int order = int(rank) - 0x8000;
  return as_type<half>(short(order < 0 ? -order | 0x8000 : order));
}

constant constexpr uint kSampledPages = TOKEN_INDEXER_SAMPLED_PAGES;
constant constexpr ushort kTileRows = TOKEN_INDEXER_SCORE_ROWS, kTileScores = kTileRows * kPageTokens / 32;

// Each simdgroup scores tiles of a sequence's rows against page `step` or the sampled tokens of 32 pages, a head a
// product, and calls store(score, cell, row, end, step): a lane's score e is of the tile's column cell(e).x and row
// cell(e).y, `row` its first. A tile reads the projections past its sequence's last row.
template <bool Sampled, class Store>
inline void token_index_tiles(device float *projected, device const SplashLaneRows *layout,
                              constant TokenIndexerParams &p, constant ulong *tables, uint3 group, uint3 groups,
                              uint sg, Store store) {
#pragma clang fp reassociate(off)
  constexpr ushort R = kTileRows, N = kPageTokens, D = kDimension;
  constexpr uint Simdgroups = TOKEN_INDEXER_SCORE_THREADS / 32;
  constexpr auto descriptor = matmul2d_descriptor(R, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> product;
  const uint first = p.first_position[group.z], row0 = group.y * TOKEN_INDEXER_GROUP_ROWS;
  const SplashLaneRows lane = layout[group.z];
  const uint end = min(row0 + TOKEN_INDEXER_GROUP_ROWS, lane.rows);
  if (row0 >= end || first + end <= p.selected) return;
  device const SplashKvPage *table = splash_lane_buffer<const SplashKvPage>(tables, group.z);
  const uint tiles = (end - row0 + R - 1) / R, pages = (first + end + N - 1) / N;
  const uint steps = Sampled ? min((pages + N - 1) / N, kSampledPages / N) : pages;
  const uint per = (steps + groups.x - 1) / groups.x;
  for (uint at = group.x * per * tiles + sg; at < min(steps, (group.x + 1) * per) * tiles; at += Simdgroups) {
    const uint step = at / tiles, row = row0 + at % tiles * R;
    device float *own = projected + (ulong(lane.first) + row) * kProjected;
    const auto head = [&](ushort h) {
      return tensor(reinterpret_cast<device int8_t *>(own) + h * D, extents<int, D, R>(),
                    array<int, 2>{1, int(kProjectedBytes)});
    };
    auto keys = product.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    auto dots = product.template get_destination_cooperative_tensor<decltype(head(0)), decltype(keys), int>();
    // The page of a column, whose token is the sampled one there.
    const auto page_of = [=](uint column) { return Sampled ? min(step * N + column, pages - 1) : step; };
    if constexpr (Sampled) {
      int8_t codes[D * N / 32];
#pragma unroll
      for (ushort e = 0; e < D * N / 32; ++e) {
        const auto index = keys.get_multidimensional_index(e);
        const uint page = page_of(uint(index[1]));
        codes[e] = token_index_page(table, p.index_offset, page).codes[token_index_sampled(page) * D + uint(index[0])];
      }
      // Apart from the loads: beside them, shader validation loses the keys.
#pragma unroll
      for (ushort e = 0; e < D * N / 32; ++e) keys[e] = codes[e];
    } else {
      keys.load(tensor(token_index_page(table, p.index_offset, step).codes, extents<int, D, N>(), array<int, 2>{1, D}));
    }
    float sums[kTileScores] = {};
#pragma clang loop unroll(disable)
    for (ushort h = 0; h < kHeads; ++h) {
      auto rows = head(h);
      product.run(rows, keys, dots);
#pragma unroll
      for (ushort e = 0; e < kTileScores; ++e)
        sums[e] = fma(max(float(dots[e]), 0.0f), own[uint(dots.get_multidimensional_index(e)[1]) * kProjected + D + h],
                      sums[e]);
    }
    const auto cell = [&](ushort e) {
      const auto index = dots.get_multidimensional_index(e);
      return uint2(index[0], index[1]);
    };
    float score[kTileScores];
    // Two sums side by side in a lane are of tokens side by side.
#pragma unroll
    for (ushort e = 0; e < kTileScores; e += 2) {
      const uint column = cell(e).x;
      float2 scales;
      if constexpr (Sampled)
#pragma unroll
        for (ushort i = 0; i < 2; ++i) {
          const uint page = page_of(column + i);
          scales[i] = token_index_page(table, p.index_offset, page).scales[token_index_sampled(page)];
        }
      else
        scales = *reinterpret_cast<device const float2 *>(token_index_page(table, p.index_offset, step).scales + column);
      const float2 pair = float2(sums[e], sums[e + 1]) * scales;
      score[e] = pair.x;
      score[e + 1] = pair.y;
    }
    store(score, cell, row, end, step);
  }
}

// Scores every token of a row or the sampled ones, those it does not see too.
#define TOKEN_INDEX_SCORE(Name, Sampled, Score)                                                                  \
  kernel void Name(device float *projected [[buffer(0)]], device const SplashLaneRows *layout [[buffer(1)]],     \
                   device TokenIndexScores *scores [[buffer(2)]], constant TokenIndexerParams &p [[buffer(3)]],  \
                   constant ulong *tables [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],           \
                   uint3 groups [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {         \
    device TokenIndexScores *lane = scores + layout[group.z].first;                                              \
    const auto store = [&](thread const float (&score)[kTileScores], auto cell, uint row, uint end, uint step) { \
      _Pragma("unroll") for (ushort e = 0; e < kTileScores; e += 2) {                                            \
        const uint2 at = cell(e) + uint2(step * kPageTokens, row);                                               \
        if (at.y < end)                                                                                          \
          reinterpret_cast<device vec<Score, 2> *>(lane[at.y].candidates)[at.x / 2] =                            \
              vec<Score, 2>(score[e], score[e + 1]);                                                             \
      }                                                                                                          \
    };                                                                                                           \
    token_index_tiles<Sampled>(projected, layout, p, tables, group, groups, sg, store);                          \
  }
TOKEN_INDEX_SCORE(token_index_score, false, float)
TOKEN_INDEX_SCORE(token_index_sample, true, half)
#undef TOKEN_INDEX_SCORE

// Lists the tokens of a row that pass its bound, in no order.
kernel void token_index_shortlist(device float *projected [[buffer(0)]],
                                  device const SplashLaneRows *layout [[buffer(1)]],
                                  device const SplashTreeRow *tree [[buffer(2)]],
                                  device TokenIndexScores *scores [[buffer(3)]],
                                  constant TokenIndexerParams &p [[buffer(4)]],
                                  constant ulong *tables [[buffer(5)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint3 groups [[threadgroups_per_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint first = p.first_position[group.z], lane = layout[group.z].first;
  device const SplashTreeRow *trees = p.trees ? tree + lane : nullptr;
  token_index_tiles<false>(
      projected, layout, p, tables, group, groups, sg,
      [&](thread const float (&score)[kTileScores], auto cell, uint row, uint end, uint step) {
        // A lane holds scores of rows y and y + 8.
        const uint x = cell(0).x, y = row + cell(0).y % 8;
        device TokenIndexScores *own[2] = {scores + lane + y, scores + lane + y + 8};
        float2 least = 0.0f;
        uint2 seen = 0, equals = 0, passed = 0;
#pragma unroll
        for (ushort r = 0; r < 2; ++r) {
          if (y + 8 * r >= end) continue;
          least[r] = own[r]->least;
          equals[r] = radix_word_bits(own[r]->latest + 1, step);
          seen[r] = splash_token_row(first, y + 8 * r, trees).seen(step);
        }
        uint passing = 0;
#pragma unroll
        for (ushort e = 0; e < kTileScores; ++e) {
          const uint r = cell(e).y / 8, column = cell(e).x;
          const bool passes = score[e] > least[r] || (score[e] == least[r] && (equals[r] >> column & 1));
          const uint bit = uint(passes) & seen[r] >> column;
          passing |= bit << e;
          passed[r] |= bit << column;
        }
        passed = matmul_row_sum(passed);
        uint2 place = 0;
#pragma unroll
        for (ushort r = 0; r < 2; ++r)
          if (x == 0 && passed[r])
            place[r] = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(&own[r]->passed),
                                                 popcount(passed[r]), memory_order_relaxed);
        place = matmul_row_sum(place);
        for (; passing; passing &= passing - 1) {
          const uint e = ctz(passing), r = cell(e).y / 8, column = cell(e).x;
          const uint to = place[r] + popcount(passed[r] & ((1u << column) - 1));
          if (to < TOKEN_INDEXER_CANDIDATES)
            reinterpret_cast<device uint2 *>(own[r]->candidates)[to] =
                uint2(token_index_rank(score[e]), step * kPageTokens + column);
        }
      });
}

constant constexpr uint kSelectThreads = TOKEN_INDEXER_SELECT_THREADS;
constant constexpr uint kMostSlot = (1u << TOKEN_INDEXER_SLOT_BITS) - 1;

struct TokenSelectScratch {
  atomic_uint histogram[1u << kRadixBits];  // at last a bit a slot
  uint simd_counts[kSelectThreads / 32];
  RadixThreshold threshold;
};

// Token i of a selection, uint2(rank, slot), from a function.
template <class Token> struct TokenIndexSource {
  Token token;
  uint2 operator[](uint i) const { return token(i); }
};
template <class Token> TokenIndexSource(Token) -> TokenIndexSource<Token>;

// The rank, of `bits`, and slot of the last of the `wanted` best tokens, or others that bound the same ones.
template <class Source>
inline uint2 token_index_last(Source source, uint count, int bits, uint wanted, threadgroup TokenSelectScratch &x,
                              uint tid, uint lane, uint sg) {
  // Of equal ranks the passes order keys of this less the slot.
  constexpr uint Key = 0x7fffffffu, Bits = 11;
  uint rank = 0, rank_mask = 0, key = Key - kMostSlot, key_mask = key;
  bool all = false;
  radix_candidate_passes<kSelectThreads, false, Bits>(source, count, bits - 1, 0u, 0u, rank, rank_mask, wanted, all, x,
                                                      tid, lane, sg);
  if (!all)
    radix_candidate_passes<kSelectThreads, true, Bits>(source, count, int(TOKEN_INDEXER_SLOT_BITS) - 1, rank, rank_mask,
                                                       key, key_mask, wanted, all, x, tid, lane, sg);
  return uint2(rank, Key - key);
}

// Writes the slots below `end` of the tokens that reach the bound, in order.
template <class Source>
inline void token_index_list(Source source, uint count, uint2 bound, uint end, device uint *slots,
                             threadgroup TokenSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint Simdgroups = kSelectThreads / 32, Words = 1u << kRadixBits;
  for (uint first = 0; first < end; first += Words * 32) {
    const uint words = min((end - first + 31) / 32, Words), per = (words + Simdgroups - 1) / Simdgroups;
    for (uint w = tid; w < words; w += kSelectThreads)
      atomic_store_explicit(&x.histogram[w], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += kSelectThreads) {
      const uint2 token = source[i];
      const uint bit = token.y - first;
      if (bit < Words * 32 && (token.x > bound.x || (token.x == bound.x && token.y <= bound.y)))
        atomic_fetch_or_explicit(&x.histogram[bit / 32], 1u << bit % 32, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto word = [&](uint w) {
      w += w < per ? sg * per : words;
      return w < words ? atomic_load_explicit(&x.histogram[w], memory_order_relaxed) : 0u;
    };
    uint marked = 0;
    for (uint w = lane; w < per; w += 32) marked += popcount(word(w));
    marked = simd_sum(marked);
    if (lane == 0) x.simd_counts[sg] = marked;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *to = slots + radix_offset<kSelectThreads>(x.simd_counts, lane, sg);
    for (uint w = 0; w < per; w += 32) {
      const uint bits = word(w + lane), held = popcount(bits);
      device uint *own = to + simd_prefix_exclusive_sum(held);
      for (uint rest = bits; rest; rest &= rest - 1) *own++ = first + (sg * per + w + lane) * 32 + ctz(rest);
      to += simd_sum(held);
    }
    slots += simd_sum(lane < Simdgroups ? x.simd_counts[lane] : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Bounds what a row lists by the scores of its sampled tokens. Whatever the bound, enough tokens past it hold the best.
kernel void token_index_bound(device const SplashLaneRows *layout [[buffer(0)]],
                              device TokenIndexScores *scores [[buffer(1)]],
                              constant TokenIndexerParams &p [[buffer(2)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup TokenSelectScratch x;
  const SplashLaneRows rows = layout[group.y];
  if (group.x >= rows.rows) return;
  device TokenIndexScores &own = scores[rows.first + group.x];
  device const half *sampled = reinterpret_cast<device const half *>(own.candidates);
  const TokenIndexSource source{[&](uint page) {
    return uint2(token_index_rank(sampled[page]), page * kPageTokens + token_index_sampled(page));
  }};
  // Those of which the row sees every token.
  const uint pages = min((p.first_position[group.y] + (p.trees ? 0 : group.x + 1)) / kPageTokens, kSampledPages);
  uint2 bound(token_index_rank(half(-INFINITY)), kMostSlot);
  if (pages >= p.bounding) bound = token_index_last(source, pages, 16, p.bounding, x, tid, lane, sg);
  if (tid) return;
  own.least = token_index_ranked(bound.x);
  own.latest = bound.y;
  own.passed = 0;
}

// Writes the slots of a row's best tokens, in order.
kernel void token_index_select(device const float *projected [[buffer(0)]],
                               device const SplashLaneRows *layout [[buffer(1)]],
                               device const SplashTreeRow *tree [[buffer(2)]],
                               device const TokenIndexScores *scores [[buffer(3)]],
                               device uint *positions [[buffer(4)]],
                               constant TokenIndexerParams &p [[buffer(5)]],
                               constant ulong *tables [[buffer(6)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup TokenSelectScratch x;
  const SplashLaneRows rows = layout[group.y];
  if (group.x >= rows.rows) return;
  const uint first = p.first_position[group.y];
  const SplashTokenRow row = splash_token_row(first, group.x, p.trees ? tree + rows.first : nullptr);
  if (row.count() <= p.selected) return;
  const ulong at = ulong(rows.first) + group.x;
  device const TokenIndexScores &own = scores[at];
  const auto select = [&](auto source, uint count) {
    token_index_list(source, count, token_index_last(source, count, 32, p.selected, x, tid, lane, sg),
                     first + group.x + 1, positions + at * p.selected, x, tid, lane, sg);
  };
  if (!p.bounded) {
    device const float *scored = reinterpret_cast<device const float *>(own.candidates);
    return select(TokenIndexSource{[&](uint i) {
                    const uint slot = row.slot(i);
                    return uint2(token_index_rank(scored[slot]), slot);
                  }},
                  row.count());
  }
  if (own.passed >= p.selected && own.passed <= TOKEN_INDEXER_CANDIDATES)
    return select(reinterpret_cast<device const uint2 *>(own.candidates), own.passed);
  // The sample misled: from every score, made again as token_index_tiles makes them.
  device const SplashKvPage *table = splash_lane_buffer<const SplashKvPage>(tables, group.y);
  device const float *weights = projected + at * kProjected + kDimension;
  device const char4 *queries = reinterpret_cast<device const char4 *>(projected + at * kProjected);
  select(TokenIndexSource{[&](uint i) {
           const uint slot = row.slot(i), place = slot % kPageTokens;
           const TokenIndexPage page = token_index_page(table, p.index_offset, slot / kPageTokens);
           device const char4 *key = reinterpret_cast<device const char4 *>(page.codes + place * kDimension);
           float sum = 0.0f;
           for (uint h = 0; h < kHeads; ++h) {
             int4 dots = 0;
             for (uint c = 0; c < kDimension / 4; ++c)
               dots += int4(short4(queries[h * (kDimension / 4) + c]) * short4(key[c]));
             sum = fma(max(float(dots.x + dots.y + dots.z + dots.w), 0.0f), weights[h], sum);
           }
           return uint2(token_index_rank(sum * page.scales[place]), slot);
         }},
         row.count());
}

// Moves each accepted row's key from the slot of its row to that of its depth, in order of depth: a target is a slot
// only an earlier row read.
kernel void token_index_commit(device const uint *paths [[buffer(0)]],
                               constant TokenIndexCommitParams &p [[buffer(1)]],
                               constant ulong *tables [[buffer(2)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  device const SplashKvPage *table = splash_lane_buffer<const SplashKvPage>(tables, group.y);
  const uint first = p.first_position[group.y];
  uint depth = 0;
  for (uint rest = paths[group.y]; rest; rest &= rest - 1, ++depth) {
    const uint from = first + ctz(rest), to = first + depth;
    if (from == to) continue;
    const TokenIndexPage source = token_index_page(table, group.x * p.index_layer_bytes, from / kPageTokens),
                         target = token_index_page(table, group.x * p.index_layer_bytes, to / kPageTokens);
    target.codes[to % kPageTokens * kDimension + tid] = source.codes[from % kPageTokens * kDimension + tid];
    if (tid == 0) target.scales[to % kPageTokens] = source.scales[from % kPageTokens];
  }
}
