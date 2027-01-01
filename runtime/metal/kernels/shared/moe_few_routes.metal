// A decode step's routing of its few live rows (ops::MoE::addFewRoutes): the router's scores, the selection and the
// grouping, which gguf_float_bf16_f32, moe_route_select_f32_e512_sqrtsoftplus_biased_s1 and
// moe_group_routes_verified_e512 run one after the other, in one dispatch (moe_few_routes_*). Every value the expert
// passes and the combine read has their bits: each sum below adds the same products in the same order, each function is
// theirs on the same values.
//
// Scores. A score is eight parts of 640 inputs, each two chains of 8x8 products (even and odd inputs) and their sum,
// then the parts' sums added in part order (gguf_float::project). There one simdgroup a part walks ten steps of 64
// inputs, one weight load ahead of its products and its inputs loaded inside the step, so that a dispatch is about
// eleven round trips to memory one after the other. Here a threadgroup holds one part of a few column tiles, a
// simdgroup a tile: every lane asks for its weights of the whole part at once, and the threadgroup reads the part's
// inputs once, beside them, into threadgroup memory, so that one round trip brings all operands. The parts' sums go to
// `partials`, [part][live row][expert].
//
// Hand-off. The last threadgroup to arrive (kernels/common/split_reduce.h) adds the parts, selects and groups. No
// threadgroup waits for another.
//
// Selection and grouping. Rows past the live ones lie in no lane, so nothing reads their routed experts: they take the
// shared expert's route alone, and their other routes' rows are ~0u, as the verified grouping leaves them. The live
// rows' few routes are ordered by expert, then by route, by counting the routes before each one.
#include "metal/abi/MoeFewRoutes.h"
#include "metal/kernels/common/params_space.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

namespace moe_few {

constant constexpr uint kExperts = MOE_FEW_EXPERTS;
constant constexpr uint kParts = MOE_FEW_PARTS;
// A row's runs of 8 bf16 values, a uint4 each; a part's steps of eight runs and its runs.
constant constexpr uint kRowRuns = MOE_FEW_INPUTS / 8;
constant constexpr uint kSteps = kRowRuns / 8 / kParts;
constant constexpr uint kRuns = kSteps * 8;
// A row's experts in fours, and a lane's experts of a row.
constant constexpr uint kQuads = kExperts / 4;
constant constexpr uint kLaneExperts = kExperts / 32;
static_assert(kSteps * 8 * kParts == kRowRuns, "the parts hold whole steps");
static_assert(kRuns <= kQuads, "a row's scores take the threadgroup words of its staged inputs");
static_assert(kExperts % 32 == 0 && kExperts <= SPLASH_MOE_WIDE_EXPERT_SLOTS, "a row of scores is a wide routing's");

// Value i of a run, widened exactly (gguf_float::Eight<bfloat>).
inline float run_value(uint4 run, uint i) { return float(as_type<bfloat2>(run[i / 2])[i % 2]); }

// The part's inputs of rows [0, Rows) in `words`, kRuns a row, each read once for the threadgroup; zeros for rows past
// the live ones.
template <uint Rows, uint Threads>
inline void stage_inputs(device const bfloat *input, uint live, uint part, uint thread_index,
                         threadgroup uint4 *words) {
  constexpr uint Words = Rows * kRuns, Loads = (Words + Threads - 1) / Threads;
  device const uint4 *runs = reinterpret_cast<device const uint4 *>(input) + part * kRuns;
  uint4 loaded[Loads];
#pragma unroll
  for (uint i = 0; i < Loads; ++i) {
    const uint word = thread_index + i * Threads, row = word / kRuns;
    loaded[i] = row < live ? runs[row * kRowRuns + word % kRuns] : uint4(0);
  }
#pragma unroll
  for (uint i = 0; i < Loads; ++i) {
    const uint word = thread_index + i * Threads;
    if (word < Words) words[word] = loaded[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One threadgroup's part (group.y) of the scores of columns [8 t, 8 t + 8), t = group.x * Simdgroups + simd_group. The
// products are gguf_float::project's: product j of a step from input k takes inputs k + 8 i + j over its index i, lane
// (fm, fn) holds W[column fn, fn + 1][k + 8 fm, + 8) and x[row fm][k + 8 fn, + 16) and the sum of [row fm][column fn,
// fn + 1] (sgmatrix::lane_map), even and odd products add up apart. Held steps' weights load at once.
template <uint Rows, uint Simdgroups, uint Held>
inline void score_part(device const bfloat *input, device const bfloat *router,
                       device coherent(device) float *partials, PARAMS_SPACE MoeFewRoutesParams &params, uint2 group,
                       uint simd_group, uint lane, threadgroup uint4 *words) {
#pragma clang fp reassociate(off)
  static_assert(kSteps % Held == 0 && kExperts / MOE_FEW_COLUMNS % Simdgroups == 0, "whole batches and column tiles");
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint live = params.live, part = group.y;
  const uint column = (group.x * Simdgroups + simd_group) * MOE_FEW_COLUMNS + l.fn;
  device const uint4 *weights =
      reinterpret_cast<device const uint4 *>(router) + column * kRowRuns + part * kRuns + l.fm;
  float2 acc[2] = {float2(0), float2(0)};
#pragma unroll
  for (uint first = 0; first < kSteps; first += Held) {
    uint4 b0[Held], b1[Held];
#pragma unroll
    for (uint i = 0; i < Held; ++i) {
      b0[i] = weights[(first + i) * 8];
      b1[i] = weights[(first + i) * 8 + kRowRuns];
    }
    if (first == 0) stage_inputs<Rows, Simdgroups * 32>(input, live, part, simd_group * 32 + lane, words);
#pragma unroll
    for (uint i = 0; i < Held; ++i) {
      const uint run = (first + i) * 8 + l.fn;
      uint4 a0 = uint4(0), a1 = uint4(0);
      if (l.fm < Rows) {
        a0 = words[l.fm * kRuns + run];
        a1 = words[l.fm * kRuns + run + 1];
      }
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<float>(acc[j % 2], float2(run_value(a0, j), run_value(a1, j)),
                                 float2(run_value(b0[i], j), run_value(b1[i], j)));
    }
  }
  const float2 sum = acc[0] + acc[1];
  if (l.fm >= live) return;
  device coherent(device) float *out = partials + (part * live + l.fm) * kExperts + column;
  out[0] = sum.x;
  out[1] = sum.y;
}

// Four scores: their parts' sums added in part order.
inline float4 add_parts(thread const float4 (&sums)[kParts]) {
#pragma clang fp reassociate(off)
  float4 total = float4(0);
#pragma unroll
  for (uint s = 0; s < kParts; ++s) total += sums[s];
  return total;
}

// moe.metal's moe_softplus and moe_biased_weight<MoeRouter::SqrtSoftplusNormalized>.
inline float softplus(float x) {
  const float tail = exp(-fabs(x));
  return max(x, 0.0f) + (tail < 1e-4f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail));
}
inline float route_weight(float logit) { return sqrt(softplus(logit)); }

// The threads that still run after the keys: one row's selection and grouping are simdgroup 0's alone.
template <uint Rows> inline void routing_barrier() {
  if constexpr (Rows == 1)
    simdgroup_barrier(mem_flags::mem_threadgroup);
  else
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Whether row `row` lies in a lane's rows (moe_unverified_route).
inline bool verified_row(threadgroup const uint2 *lanes, uint count, uint row) {
  for (uint lane = 0; lane < count; ++lane)
    // Wraps past the rows for a row before the lane's.
    if (row - lanes[lane].x < lanes[lane].y) return true;
  return false;
}

// The threadgroup's memory from the parts' sums on: the live rows' scores (four a word), their experts' keys, and of
// each live route its weight, its expert (~0u in no lane's row) and whether it is its expert's first; the lanes' first
// rows and row counts.
struct Routes {
  threadgroup uint4 *scores;
  threadgroup float *keys;
  threadgroup float *weights;
  threadgroup uint *experts;
  threadgroup uint *heads;
  threadgroup uint2 *lanes;
};
// What the dispatch writes for the expert passes and the combine.
struct Outputs {
  device float *scores;
  device uint *selected;
  device float *routing_weights;
  device MoeTileDescriptor *tiles;
  device MoeTileCount *tile_count;
  device uint *grouped_routes;
  device uint *route_rows;
};

// The live rows' scores from their parts' sums, and every expert's key: its weight plus its bias.
template <uint Rows, uint Simdgroups>
inline void add_scores(device coherent(device) const float *partials, device const float *bias,
                       device const SplashLaneRows *lane_rows, PARAMS_SPACE MoeFewRoutesParams &params,
                       uint thread_index, Routes routes, device float *scores) {
  constexpr uint Threads = Simdgroups * 32, Batch = Rows * kQuads <= Threads ? 1 : 2;
  const uint lanes = params.group.lanes, quads = params.live * kQuads;
  uint2 rows = uint2(0);
  if (thread_index < lanes) rows = uint2(lane_rows[thread_index].first, lane_rows[thread_index].rows);
  for (uint at = thread_index; at < quads; at += Batch * Threads) {
    float4 sums[Batch][kParts], biases[Batch];
#pragma unroll
    for (uint b = 0; b < Batch; ++b) {
      const uint quad = at + b * Threads;
      const bool inside = quad < quads;
#pragma unroll
      for (uint s = 0; s < kParts; ++s)
        sums[b][s] = inside ? *reinterpret_cast<device coherent(device) const float4 *>(partials +
                                                                                       (s * quads + quad) * 4)
                            : float4(0);
      biases[b] = inside ? float4(reinterpret_cast<device const packed_float4 *>(bias)[quad % kQuads]) : float4(0);
    }
#pragma unroll
    for (uint b = 0; b < Batch; ++b) {
      const uint quad = at + b * Threads;
      if (quad < quads) {
        const float4 logits = add_parts(sums[b]);
        routes.scores[quad] = as_type<uint4>(logits);
        *reinterpret_cast<device float4 *>(scores + quad / kQuads * SPLASH_MOE_WIDE_EXPERT_SLOTS +
                                           quad % kQuads * 4) = logits;
#pragma unroll
        for (uint i = 0; i < 4; ++i) routes.keys[quad * 4 + i] = route_weight(logits[i]) + biases[b][i];
      }
    }
  }
  if (thread_index < lanes) routes.lanes[thread_index] = rows;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Row `row`'s top_k experts, highest key first and the lowest expert id among equal ones, and their routing weights
// (moe_route_selection), on one simdgroup: lane l holds experts l, l + 32, ... A taken slot is a bit and the search
// starts below every key, so that no comparison meets an infinity, which fast math may take for impossible.
inline void select_row(PARAMS_SPACE MoeFewRoutesParams &params, uint row, uint lane, Routes routes, Outputs out) {
  const uint top_k = params.group.top_k, row_routes = row * (top_k + 1);
  float lane_keys[kLaneExperts];
#pragma unroll
  for (uint slot = 0; slot < kLaneExperts; ++slot)
    lane_keys[slot] = routes.keys[row * kExperts + slot * 32 + lane];
  uint taken = 0, expert = 0;
  for (uint rank = 0; rank < top_k; ++rank) {
    float best = numeric_limits<float>::lowest();
    uint best_slot = 0;
#pragma unroll
    for (uint slot = 0; slot < kLaneExperts; ++slot)
      if (!(taken & (1u << slot)) && lane_keys[slot] > best) {
        best = lane_keys[slot];
        best_slot = slot;
      }
    const float row_best = simd_max(best);
    const uint candidate = best == row_best ? lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner) taken |= 1u << best_slot;
    if (lane == rank) expert = winner;
  }
  threadgroup float *ordered = routes.weights + row * MOE_FEW_TOP_K;
  if (lane < top_k) {
    ordered[lane] = route_weight(as_type<float4>(routes.scores[row * kQuads + expert / 4])[expert % 4]);
    routes.experts[row * top_k + lane] = verified_row(routes.lanes, params.group.lanes, row) ? expert : ~0u;
    out.selected[row_routes + lane] = expert;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rank = lane; rank < top_k; rank += 32) {
    float denominator = 0.0f;
    for (uint other = 0; other < top_k; ++other)
      denominator += ordered[other];
    out.routing_weights[row_routes + rank] = ordered[rank] / (denominator + 1e-20f) * params.scale;
  }
}

// The tiles of the live rows' routes, a tile an expert in ascending order, each tile's rows in route order, then the
// shared expert's of every row of the step (moe_group_routes_phase; the step's rows fit a tile). Threads [0, Width)
// run.
template <uint Rows, uint Width>
inline void group_routes(PARAMS_SPACE MoeFewRoutesParams &params, uint thread_index, Routes routes, Outputs out) {
  const uint top_k = params.group.top_k, routes_per_row = top_k + 1, rows = params.group.rows;
  const uint live_routes = params.live * top_k;
  // The route's expert and its rows in the step, the routes grouped before it, and whether it is its expert's first.
  uint expert = ~0u, count = 0, before = 0;
  bool head = false;
  if (thread_index < live_routes) {
    expert = routes.experts[thread_index];
    head = expert != ~0u;
    for (uint other = 0; other < live_routes; ++other) {
      const uint its = routes.experts[other];
      const bool earlier = its == expert && other < thread_index;
      before += uint(its < expert || earlier);
      count += uint(its == expert);
      head = head && !earlier;
    }
    routes.heads[thread_index] = uint(head);
  }
  routing_barrier<Rows>();
  uint tile = 0, routed_tiles = 0, grouped = 0;
  for (uint other = 0; other < live_routes; ++other) {
    const uint its = routes.experts[other], first = routes.heads[other];
    tile += its < expert ? first : 0u;
    routed_tiles += first;
    grouped += uint(its != ~0u);
  }
  if (expert != ~0u) {
    const uint route = thread_index / top_k * routes_per_row + thread_index % top_k;
    out.grouped_routes[before] = route;
    out.route_rows[route] = before;
    if (head) out.tiles[tile] = MoeTileDescriptor{expert, count, before};
  }
  // The routes of rows in no lane, past the live ones or among them.
  for (uint i = thread_index; i < rows * top_k; i += Width)
    if (i >= live_routes || expert == ~0u) out.route_rows[i / top_k * routes_per_row + i % top_k] = ~0u;
  for (uint row = thread_index; row < rows; row += Width) {
    const uint route = row * routes_per_row + top_k;
    out.selected[route] = params.group.experts;
    out.routing_weights[route] = 1.0f;
    out.grouped_routes[grouped + row] = route;
    out.route_rows[route] = grouped + row;
  }
  const uint live = routed_tiles + 1, gate_up = params.group.gate_up_columns, down = params.group.down_columns;
  if (thread_index == 0) {
    out.tiles[routed_tiles] = MoeTileDescriptor{params.group.experts, rows, grouped};
    *out.tile_count = MoeTileCount{live, live, {gate_up, live, 1}, {down, live, 1}, {gate_up, live, 1},
                                   {down, live, 1}, {gate_up, 0, 1}, {down, 0, 1}, {live * (gate_up + down), 1, 1}};
  }
  if (params.group.chained) {
    device uint *counters = reinterpret_cast<device uint *>(out.tile_count + 1);
    for (uint word = thread_index; word < live * moe_chained_tile_words(down); word += Width) counters[word] = 0;
  }
}

// The scores' sums, the selection and the grouping, on one threadgroup.
template <uint Rows, uint Simdgroups>
inline void route_step(device coherent(device) const float *partials, device const float *bias,
                       device const SplashLaneRows *lane_rows, PARAMS_SPACE MoeFewRoutesParams &params, uint simd_group,
                       uint lane, Routes routes, Outputs out) {
  const uint thread_index = simd_group * 32 + lane;
  add_scores<Rows, Simdgroups>(partials, bias, lane_rows, params, thread_index, routes, out.scores);
  if (Rows == 1 && simd_group != 0) return;
  for (uint row = simd_group; row < params.live; row += Simdgroups) select_row(params, row, lane, routes, out);
  routing_barrier<Rows>();
  group_routes<Rows, Rows == 1 ? 32 : Simdgroups * 32>(params, thread_index, routes, out);
}

} // namespace moe_few

// The threadgroup memory of a step of at most Rows live rows, and what it writes.
#define MOE_FEW_MEMORY(Rows)                                                                                   \
  threadgroup uint4 words[Rows * moe_few::kQuads];                                                             \
  threadgroup float keys[Rows * moe_few::kExperts];                                                            \
  threadgroup float weights[Rows * MOE_FEW_TOP_K];                                                             \
  threadgroup uint experts[Rows * MOE_FEW_TOP_K];                                                              \
  threadgroup uint heads[Rows * MOE_FEW_TOP_K];                                                                \
  threadgroup uint2 lanes[SPLASH_MAXIMUM_BATCH_WIDTH];                                                         \
  const moe_few::Routes routes{words, keys, weights, experts, heads, lanes};                                   \
  const moe_few::Outputs out{scores, selected, routing_weights, tiles, tile_count, grouped_routes, route_rows};

#ifndef FIXED_SHAPES
// Scores, selection and grouping in one dispatch, grid (48 / Simdgroups, MOE_FEW_PARTS), 32 Simdgroups threads:
// `arrivals` is one counter, zero before and after.
#define MOE_FEW_ROUTES_ENTRY(Name, Rows, Simdgroups, Held)                                                     \
  [[max_total_threads_per_threadgroup(32 * Simdgroups)]] kernel void Name(                                     \
      device const bfloat *input [[buffer(0)]], device const bfloat *router [[buffer(1)]],                     \
      device coherent(device) float *partials [[buffer(2)]], device atomic_uint *arrivals [[buffer(3)]],       \
      device const float *bias [[buffer(4)]], device float *scores [[buffer(5)]],                              \
      device uint *selected [[buffer(6)]], device float *routing_weights [[buffer(7)]],                        \
      device MoeTileDescriptor *tiles [[buffer(8)]], device MoeTileCount *tile_count [[buffer(9)]],            \
      device uint *grouped_routes [[buffer(10)]], device uint *route_rows [[buffer(11)]],                      \
      device const SplashLaneRows *lane_rows [[buffer(12)]], constant MoeFewRoutesParams &params [[buffer(13)]], \
      uint2 group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],        \
      uint lane [[thread_index_in_simdgroup]]) {                                                               \
    threadgroup uint arrival;                                                                                  \
    MOE_FEW_MEMORY(Rows)                                                                                       \
    moe_few::score_part<Rows, Simdgroups, Held>(input, router, partials, params, group, simd_group, lane,      \
                                                words);                                                        \
    constexpr uint Groups = MOE_FEW_EXPERTS / MOE_FEW_COLUMNS / Simdgroups * MOE_FEW_PARTS;                    \
    if (!split_arrive_last(arrivals, Groups, simd_group * 32 + lane, &arrival)) return;                        \
    split_release(arrivals, simd_group * 32 + lane);                                                           \
    moe_few::route_step<Rows, Simdgroups>(partials, bias, lane_rows, params, simd_group, lane, routes, out);   \
  }
// Up to MOE_FEW_ROWS live rows, on threadgroups of 4 simdgroups whose lanes load their weights in two halves.
MOE_FEW_ROUTES_ENTRY(moe_few_routes_rows, 8, 4, moe_few::kSteps / 2)
#undef MOE_FEW_ROUTES_ENTRY
#undef MOE_FEW_MEMORY
#endif
