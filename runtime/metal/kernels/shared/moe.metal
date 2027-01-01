#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/short_convolution_row.h"

// Selects each row's top_k experts, by descending score then ascending id, and their fp32 weights, one row per
// threadgroup. A biased selection ranks by sigmoid(score) + bias but weighs by the sigmoid alone; the sqrt-softplus
// router, always biased, takes sqrt(softplus(score)) for the sigmoid. A prior selection (MoePriorRouteParams) is a
// biased one whose ranks from protected_ranks on also add the prior to the experts the block's slot table holds.
enum class MoeRouter : uint { Softmax, SigmoidNormalized, SqrtSoftplusNormalized };
// log(1 + e^x) without overflow, by its series where 1 + e^-|x| would round its tail away.
inline float moe_softplus(float x) {
  const float tail = exp(-fabs(x));
  return max(x, 0.0f) + (tail < 1e-4f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail));
}
// A biased selection's weight of a logit.
template <MoeRouter Router> inline float moe_biased_weight(float logit) {
  if constexpr (Router == MoeRouter::SqrtSoftplusNormalized)
    return sqrt(moe_softplus(logit));
  else
    return splash_sigmoid(logit);
}
inline uint moe_route_rows(constant MoeRouteParams &params) { return params.rows; }
inline uint moe_route_rows(constant MoeBiasedRouteParams &params) { return params.route.rows; }
inline uint moe_route_rows(constant MoePriorRouteParams &params) { return params.biased.route.rows; }
inline uint moe_route_top_k(constant MoeRouteParams &params) { return params.top_k; }
inline uint moe_route_top_k(constant MoeBiasedRouteParams &params) { return params.route.top_k; }
inline uint moe_route_top_k(constant MoePriorRouteParams &params) { return params.biased.route.top_k; }
inline uint moe_route_experts(constant MoeRouteParams &params) { return params.experts; }
inline uint moe_route_experts(constant MoeBiasedRouteParams &params) { return params.route.experts; }
inline uint moe_route_experts(constant MoePriorRouteParams &params) { return params.biased.route.experts; }
inline float moe_route_scale(constant MoeRouteParams &) { return 1.0f; }
inline float moe_route_scale(constant MoeBiasedRouteParams &params) { return params.scale; }
inline float moe_route_scale(constant MoePriorRouteParams &params) { return params.biased.scale; }
// slots: the block's slot table, which a prior selection alone reads.
template <uint Slots, MoeRouter Router, uint Shared, bool SharedGate, class Params>
inline void moe_route_selection(device const float *scores, device const float *bias, device const uint *slots,
                                device bfloat *input, device const float *shared_gate, device uint *selected,
                                device float *routing_weights, constant Params &params, uint row, uint thread_index,
                                uint simd_lane, uint simd_group, threadgroup float *row_scores,
                                threadgroup float *ordered, threadgroup float *scalar_partials) {
  constexpr bool Prior = is_same<Params, MoePriorRouteParams>::value;
  constexpr bool Biased = is_same<Params, MoeBiasedRouteParams>::value || Prior;
  static_assert(Biased || Router != MoeRouter::SqrtSoftplusNormalized, "a sqrt-softplus router is biased");
  constexpr uint Simdgroups = Slots / 32;
  constexpr uint ExpertsPerLane = Slots / 32;
  if (row >= moe_route_rows(params))
    return;
  device const float *row_logits = Biased ? scores + ulong(row) * Slots : nullptr;
  if constexpr (Biased)
    row_scores[thread_index] = thread_index < moe_route_experts(params)
                                   ? moe_biased_weight<Router>(row_logits[thread_index]) + bias[thread_index]
                                   : -numeric_limits<float>::infinity();
  else
    row_scores[thread_index] =
        thread_index < params.experts
            ? scores[ulong(row) * Slots + thread_index]
            : -numeric_limits<float>::infinity();

  if constexpr (SharedGate) {
    device bfloat *row_input = input + ulong(row) * params.input_size;
    float scalar = 0.0f;
    for (uint dimension = thread_index; dimension < params.input_size;
         dimension += Slots) {
      scalar += float(row_input[dimension]) *
                shared_gate[dimension];
    }
    scalar = simd_sum(scalar);
    if (simd_lane == 0)
      scalar_partials[simd_group] = scalar;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong row_routes;
  if constexpr (Shared > 0) {
    row_routes = ulong(row) * (moe_route_top_k(params) + Shared);
    // Thread s routes shared slice s, the row's route top_k + s.
    if (thread_index < Shared) {
      const uint route = moe_route_top_k(params) + thread_index;
      float total = 0.0f;
      if constexpr (SharedGate)
        for (uint partial = 0; partial < Simdgroups; ++partial)
          total += scalar_partials[partial];
      selected[row_routes + route] = moe_route_experts(params) + thread_index;
      routing_weights[row_routes + route] = SharedGate ? splash_sigmoid(total) : 1.0f;
    }
  }
  if (simd_group != 0)
    return;
  if constexpr (Shared == 0)
    row_routes = ulong(row) * moe_route_top_k(params);
  // Lane l holds experts l, l + 32, ... and, in a prior selection, each one's prior.
  float lane_scores[ExpertsPerLane];
  float lane_priors[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
    const uint expert = simd_lane + 32 * slot;
    lane_scores[slot] = row_scores[expert];
    lane_priors[slot] = 0.0f;
    if constexpr (Prior)
      if (expert < moe_route_experts(params) && !(slots[expert] & MOE_SLOT_ABSENT))
        lane_priors[slot] = params.prior;
  }
  for (uint rank = 0; rank < moe_route_top_k(params); ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    bool favoured = false;
    if constexpr (Prior)
      favoured = rank >= params.protected_ranks;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      const float key = favoured ? lane_scores[slot] + lane_priors[slot] : lane_scores[slot];
      if (key > best) {
        best = key;
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_scores[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      // The bias only ranked it.
      ordered[rank] = Biased ? moe_biased_weight<Router>(row_logits[winner]) : row_best;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rank = simd_lane; rank < moe_route_top_k(params); rank += 32) {
    float denominator = 0.0f;
    if constexpr (Router == MoeRouter::Softmax) {
      for (uint other = 0; other < moe_route_top_k(params); ++other) {
        denominator +=
            fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
      }
      routing_weights[row_routes + rank] =
          fast::exp2((ordered[rank] - ordered[0]) * 1.44269504089f) /
          denominator;
    } else {
      // A biased selection's `ordered` holds the weights.
      for (uint other = 0; other < moe_route_top_k(params); ++other)
        denominator += Biased ? ordered[other] : splash_sigmoid(ordered[other]);
      routing_weights[row_routes + rank] = (Biased ? ordered[rank] : splash_sigmoid(ordered[rank])) /
                                           (denominator + 1e-20f) * moe_route_scale(params);
    }
  }
}

// One kernel per compiled routing (ops::kCompiledMoeRoutings), named by its select suffix.
#define MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, SharedGate, input, shared_gate) \
    threadgroup float row_scores[Slots];                                       \
    threadgroup float ordered[Slots];                                          \
    threadgroup float scalar_partials[Slots / 32];                             \
    moe_route_selection<Slots, Router, Shared, SharedGate>(                    \
        scores, nullptr, nullptr, input, shared_gate, selected,                \
        routing_weights,                                                       \
        params, group, thread_index, simd_lane, simd_group, row_scores,        \
        ordered, scalar_partials);
#define MOE_ROUTE_SELECT_ENTRY(Name, Slots, Router, Shared)                    \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device bfloat *input [[buffer(1)]],                                      \
      device const float *shared_gate [[buffer(2)]],                           \
      device uint *selected [[buffer(3)]],                                     \
      device float *routing_weights [[buffer(4)]],                             \
      constant MoeRouteParams &params [[buffer(5)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, true, input, shared_gate)     \
  }
#define MOE_ROUTE_SELECT_UNGATED_ENTRY(Name, Slots, Router, Shared)            \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device uint *selected [[buffer(1)]],                                     \
      device float *routing_weights [[buffer(2)]],                             \
      constant MoeRouteParams &params [[buffer(3)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, false, nullptr, nullptr)      \
  }
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32, SPLASH_MOE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_UNGATED_ENTRY(moe_route_select_f32_sigmoid_s2, SPLASH_MOE_EXPERT_SLOTS,
                               MoeRouter::SigmoidNormalized, 2)
#undef MOE_ROUTE_SELECT_UNGATED_ENTRY
#undef MOE_ROUTE_SELECT_ENTRY
#undef MOE_ROUTE_SELECT_BODY

// The biased selections: the sigmoid router's without a shared expert, and the sqrt-softplus router's with one
// ungated shared slice.
#define MOE_ROUTE_SELECT_BIASED_ENTRY(Name, Slots, Router, Shared)             \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device const float *bias [[buffer(1)]],                                  \
      device uint *selected [[buffer(2)]],                                     \
      device float *routing_weights [[buffer(3)]],                             \
      constant MoeBiasedRouteParams &p [[buffer(4)]],                          \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float row_scores[Slots];                                       \
    threadgroup float ordered[Slots];                                          \
    moe_route_selection<Slots, Router, Shared, false>(                         \
        scores, bias, nullptr, nullptr, nullptr, selected, routing_weights, p, \
        group, thread_index, simd_lane, simd_group, row_scores, ordered,       \
        nullptr);                                                              \
  }
// As those, over the block's slot table too.
#define MOE_ROUTE_SELECT_PRIOR_ENTRY(Name, Slots, Router, Shared)              \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device const float *bias [[buffer(1)]],                                  \
      device const uint *slots [[buffer(2)]],                                  \
      device uint *selected [[buffer(3)]],                                     \
      device float *routing_weights [[buffer(4)]],                             \
      constant MoePriorRouteParams &p [[buffer(5)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float row_scores[Slots];                                       \
    threadgroup float ordered[Slots];                                          \
    moe_route_selection<Slots, Router, Shared, false>(                         \
        scores, bias, slots, nullptr, nullptr, selected, routing_weights, p,   \
        group, thread_index, simd_lane, simd_group, row_scores, ordered,       \
        nullptr);                                                              \
  }
MOE_ROUTE_SELECT_BIASED_ENTRY(moe_route_select_f32_sigmoid_biased_s0, SPLASH_MOE_EXPERT_SLOTS,
    MoeRouter::SigmoidNormalized, 0)
MOE_ROUTE_SELECT_PRIOR_ENTRY(moe_route_select_f32_sigmoid_biased_s0_prior, SPLASH_MOE_EXPERT_SLOTS,
    MoeRouter::SigmoidNormalized, 0)
MOE_ROUTE_SELECT_BIASED_ENTRY(moe_route_select_f32_e512_sigmoid_biased_s0, SPLASH_MOE_WIDE_EXPERT_SLOTS,
    MoeRouter::SigmoidNormalized, 0)
MOE_ROUTE_SELECT_PRIOR_ENTRY(moe_route_select_f32_e512_sigmoid_biased_s0_prior, SPLASH_MOE_WIDE_EXPERT_SLOTS,
    MoeRouter::SigmoidNormalized, 0)
MOE_ROUTE_SELECT_BIASED_ENTRY(moe_route_select_f32_sqrtsoftplus_biased_s1, SPLASH_MOE_EXPERT_SLOTS,
    MoeRouter::SqrtSoftplusNormalized, 1)
MOE_ROUTE_SELECT_PRIOR_ENTRY(moe_route_select_f32_sqrtsoftplus_biased_s1_prior, SPLASH_MOE_EXPERT_SLOTS,
    MoeRouter::SqrtSoftplusNormalized, 1)
MOE_ROUTE_SELECT_BIASED_ENTRY(moe_route_select_f32_e512_sqrtsoftplus_biased_s1, SPLASH_MOE_WIDE_EXPERT_SLOTS,
    MoeRouter::SqrtSoftplusNormalized, 1)
MOE_ROUTE_SELECT_PRIOR_ENTRY(moe_route_select_f32_e512_sqrtsoftplus_biased_s1_prior, SPLASH_MOE_WIDE_EXPERT_SLOTS,
    MoeRouter::SqrtSoftplusNormalized, 1)
#undef MOE_ROUTE_SELECT_PRIOR_ENTRY
#undef MOE_ROUTE_SELECT_BIASED_ENTRY

// Whether the route's row lies past the last lane's rows, which no lane verifies.
template <uint Shared, bool Verified>
inline bool moe_unverified_route(device const SplashLaneRows *lane_rows, constant MoeGroupParams &params,
                                 uint route) {
  if (!Verified)
    return false;
  const SplashLaneRows last = lane_rows[params.lanes - 1];
  return route / (params.top_k + Shared) >= last.first + last.rows;
}

// Sorts a command's routes by expert into tiles of at most tile_rows: resident experts, then the shared slices, then
// experts marked MOE_SLOT_ABSENT. One threadgroup, whose first threads take an expert slot each.
template <uint Slots, uint Shared, bool Verified>
inline void moe_group_routes_phase(
    device const uint *selected, device MoeTileDescriptor *tiles, device MoeTileCount *tile_count,
    device uint *grouped_routes, device uint *route_rows, device const uint *slots, device uint *expert_slots,
    device const SplashLaneRows *lane_rows,
    constant MoeGroupParams &params, uint thread_index, uint threads, uint simd_lane, uint simd_group,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors, threadgroup uint *first_rows,
    threadgroup uint4 *simd_totals) {
  const bool slot_thread = Verified || thread_index < Slots;   // uniform per simdgroup
  const uint routes_per_row = params.top_k + Shared;
  const uint routes = params.rows * routes_per_row;
  // Loaded before the counting; its absent bit waits in first_rows until the counts are in.
  uint slot = 0;
  if (params.streamed && thread_index < params.experts) {
    slot = slots[thread_index];
    expert_slots[thread_index] = slot;
  }
  if (slot_thread) {
    first_rows[thread_index] = slot & MOE_SLOT_ABSENT;
    atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += threads) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) >= Shared &&
        !moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      atomic_fetch_add_explicit(&counts[selected[route]], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = slot_thread ? atomic_load_explicit(&counts[thread_index], memory_order_relaxed) : 0;
  const uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  const bool absent = slot_thread && first_rows[thread_index];
  // Tiles and rows of the experts before this one: (x, z) resident, (y, w) absent.
  const uint4 own = absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);
  uint4 prefix = simd_prefix_exclusive_sum(own);
  if (simd_lane == 31 && slot_thread)
    simd_totals[simd_group] = prefix + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 total = 0;
  for (uint group = 0; group < Slots / 32; ++group) {
    if (group < simd_group)
      prefix += simd_totals[group];
    total += simd_totals[group];
  }
  const uint shared_tiles =
      (params.rows + params.tile_rows - 1) / params.tile_rows;
  const uint resident = total.x + Shared * shared_tiles;
  const uint shared_first_row = total.z;
  const uint tile_offset = absent ? resident + prefix.y : prefix.x;
  const uint first_row = absent ? shared_first_row + Shared * params.rows + prefix.w : prefix.z;
  if (slot_thread)
    first_rows[thread_index] = first_row;
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{
        thread_index, min(params.tile_rows, count - tile * params.tile_rows),
        first_row + tile * params.tile_rows};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += threads) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) < Shared)
      continue;
    if (moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      route_rows[route] = ~0u;
      continue;
    }
    const uint expert = selected[route];
    const uint row = first_rows[expert] +
                     atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    grouped_routes[row] = route;
    route_rows[route] = row;
  }

  for (uint tile = thread_index; tile < shared_tiles; tile += threads) {
    for (uint slice = 0; slice < Shared; ++slice)
      tiles[total.x + slice * shared_tiles + tile] = MoeTileDescriptor{
          params.experts + slice,
          min(params.tile_rows, params.rows - tile * params.tile_rows),
          shared_first_row + slice * params.rows + tile * params.tile_rows};
  }
  for (uint row = thread_index; row < params.rows; row += threads) {
    for (uint slice = 0; slice < Shared; ++slice) {
      const uint route = row * routes_per_row + params.top_k + slice;
      const uint grouped = shared_first_row + slice * params.rows + row;
      grouped_routes[grouped] = route;
      route_rows[route] = grouped;
    }
  }
  const uint live = resident + total.y, apart = params.shared_apart ? Shared * shared_tiles : 0;
  if (thread_index == 0) {
    *tile_count = MoeTileCount{live, resident,
                               {params.gate_up_columns, live, 1}, {params.down_columns, live - apart, 1},
                               {params.gate_up_columns, resident, 1}, {params.down_columns, resident - apart, 1},
                               {params.gate_up_columns, total.y, 1},
                               {params.down_columns, total.y, 1},
                               {live * (params.gate_up_columns + params.down_columns), 1, 1}};
  }
  if (params.chained) {
    device uint *counters = reinterpret_cast<device uint *>(tile_count + 1);
    for (uint word = thread_index; word < live * moe_chained_tile_words(params.down_columns); word += threads)
      counters[word] = 0;
  }
}

#define MOE_GROUP_ROUTES_BODY(Slots, Shared, Verified, lane_rows)              \
    threadgroup atomic_uint counts[Slots];                                     \
    threadgroup atomic_uint cursors[Slots];                                    \
    threadgroup uint first_rows[Slots];                                        \
    threadgroup uint4 simd_totals[Slots / 32];                                 \
    moe_group_routes_phase<Slots, Shared, Verified>(                           \
        selected, tiles, tile_count, grouped_routes, route_rows, slots,        \
        expert_slots, lane_rows, params, thread_index, threads, simd_lane,     \
        simd_group, counts, cursors, first_rows, simd_totals);
#define MOE_GROUP_ROUTES_ENTRY(Name, Slots, Shared)                            \
  [[max_total_threads_per_threadgroup(MOE_GROUP_THREADS)]] kernel void Name(   \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      constant MoeGroupParams &params [[buffer(7)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint threads [[threads_per_threadgroup]],                                \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, false, nullptr)                       \
  }
#define MOE_GROUP_ROUTES_VERIFIED_ENTRY(Name, Slots, Shared)                   \
  kernel void Name(                                                            \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      device const SplashLaneRows *lane_rows [[buffer(7)]],                    \
      constant MoeGroupParams &params [[buffer(8)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    constexpr uint threads = Slots;                                            \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, true, lane_rows)                      \
  }
MOE_GROUP_ROUTES_ENTRY(moe_group_routes, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_e512_s0, SPLASH_MOE_WIDE_EXPERT_SLOTS, 0)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_e512_s0, SPLASH_MOE_WIDE_EXPERT_SLOTS, 0)
#undef MOE_GROUP_ROUTES_VERIFIED_ENTRY
#undef MOE_GROUP_ROUTES_ENTRY
#undef MOE_GROUP_ROUTES_BODY

// Copies each grouped row's input so every expert tile is dense. Threadgroup (tile, part) copies 256 columns.
kernel void moe_gather_rows(device const bfloat *input [[buffer(0)]],
                            device const uint *grouped_routes [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]],
                            device bfloat *grouped_input [[buffer(4)]],
                            constant MoeGatherParams &params [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint column = group.y * 256 + (thread_index % 32) * 8;
  for (uint row = tile.first_row + thread_index / 32; row < tile.first_row + tile.rows; row += 8) {
    const uint route = grouped_routes[row];
    *reinterpret_cast<device uint4 *>(grouped_input + ulong(row) * params.input_size + column) =
        *reinterpret_cast<device const uint4 *>(input + ulong(route / params.routes_per_row) * params.input_size +
                                                column);
  }
}

// The residual plus the weighted expert outputs, in route order, in fp32.
inline float moe_combine_value(device const bfloat *expert_output, device const uint *route_rows,
                               device const float *routing_weights, device const bfloat *residual,
                               constant MoeCombineParams &params, uint row, uint dimension) {
  float value = params.residual ? float(residual[ulong(row) * params.hidden_size + dimension]) : 0.0f;
  ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    // A route the verified grouping left out.
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    value += routing_weights[route + slot] *
             float(expert_output[ulong(grouped) * params.hidden_size +
                                 dimension]);
  }
  return value;
}

kernel void moe_combine(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  uint row = group.x;
  uint dimension = group.y * 256 + thread_index;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  output[ulong(row) * params.hidden_size + dimension] =
      bfloat(moe_combine_value(expert_output, route_rows, routing_weights, residual, params, row, dimension));
}

// moe_combine on one simdgroup per 256 values, with the same accumulation order.
kernel void moe_combine_vec(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x;
  const uint dimension = group.y * 256 + lane * 8;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  const ulong base = ulong(row) * params.hidden_size + dimension;
  const uint4 res = params.residual ? *reinterpret_cast<device const uint4 *>(residual + base) : uint4(0);
  float4 lo = float4(as_type<bfloat4>(res.xy));
  float4 hi = float4(as_type<bfloat4>(res.zw));
  const ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    const float weight = routing_weights[route + slot];
    const uint4 exp = *reinterpret_cast<device const uint4 *>(
        expert_output + ulong(grouped) * params.hidden_size + dimension);
    lo += weight * float4(as_type<bfloat4>(exp.xy));
    hi += weight * float4(as_type<bfloat4>(exp.zw));
  }
  *reinterpret_cast<device uint4 *>(output + base) =
      uint4(as_type<uint2>(bfloat4(lo)), as_type<uint2>(bfloat4(hi)));
}

// moe_combine and then short_convolution of a verify step's rows in one dispatch; only the tape gets the
// combined rows. Threadgroup (channel group, lane).
kernel void moe_combine_convolution(
    device const bfloat *expert_output [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]], device const bfloat *combine_residual [[buffer(3)]],
    device const float *taps [[buffer(4)]], device const float *residual [[buffer(5)]],
    device bfloat *output [[buffer(6)]], device const SplashLaneRows *layout [[buffer(7)]],
    device const SplashTreeRow *tree [[buffer(8)]], device bfloat *tape [[buffer(9)]],
    constant MoeCombineConvolutionParams &params [[buffer(10)]], constant ulong *lanes [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint2 position [[thread_position_in_threadgroup]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  threadgroup bfloat combined[MOE_COMBINE_CONVOLUTION_ROWS][MOE_COMBINE_CONVOLUTION_CHANNELS];
  constant ShortConvolutionParams &p = params.convolution;
  const uint lane = group.y, row = position.y, c = group.x * MOE_COMBINE_CONVOLUTION_CHANNELS + position.x;
  if (lane >= p.sequences) return;
  const SplashLaneRows rows = layout[lane];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const bool live = row < rows.rows && c < p.channels;
  const uint packed = rows.first + row;
  const ulong column = p.state_column + c;
  if (live) {
    const bfloat value = bfloat(moe_combine_value(expert_output, route_rows, routing_weights, combine_residual,
                                                  params.combine, packed, c));
    combined[row][position.x] = value;
    tape[ulong(packed) * p.state_stride + column] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  device const bfloat *state_in = splash_lane_buffer<const bfloat>(lanes, lane);
  const auto at = [&](int t) -> bfloat {
    return t >= 0 ? combined[t][position.x] : state_in[ulong(kStateRows + t) * p.state_stride + column];
  };
  const uint path = tree[packed].ancestors;
  const int depth = int(tree[packed].depth);
  const auto back = [&](int k) { return at(short_convolution_back(path, depth, k)); };
  const bfloat own = combined[row][position.x];
  const float y = short_convolution_y(ShortConvolutionTaps<float>(taps, c), float4(0.0f), own, back(1), back(2),
                                      back(3), p.divisor);
  const ulong i = ulong(packed) * p.channels + c;
  output[i] = bfloat((p.residual ? residual[i] : 0.0f) + y);
}
