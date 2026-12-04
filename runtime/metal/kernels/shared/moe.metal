#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/short_convolution_row.h"

// Routes group rows by expert so each tile streams its weights once. Each row
// carries top_k routed experts plus the Shared slices of the shared expert
// (ids `experts` on, moe_shared_slice), weighted by the sigmoid of the
// block's scalar gate (SharedGate) or by 1.
//
// One row per threadgroup: thread e holds expert e's score, the threadgroup
// reduces the shared expert's F32 scalar gate with a fixed partial-sum order,
// and simdgroup 0 orders the experts, descending score then ascending id,
// which is the order the shape's routing and tie-break contract requires.
// Scores and routing weights are fp32: on real 35B router rows, top-8 sets
// chosen from bf16-rounded scores differ from the fp64 choice on 12-15% of
// rows (fp32: at most 0.0024%), and bf16 weights round a fifth of the
// combine's outputs away from bf16 of its exact sum. The router
// (ops::MoeRouter) then weights the top_k experts by the softmax of their
// scores, or by each one's sigmoid over the sum of theirs
// (SigmoidNormalized), summed in rank order. A biased selection
// (ops::MoeShape::selectionBias) of a sigmoid router without a shared expert
// ranks expert e by sigmoid(score) + bias[e] instead, and weights the top_k
// by their sigmoids, which its biases only ranked, times its routing's scale.
// SqrtSoftplusNormalized (DeepSeek-V4.1's) selects by sqrt(softplus(score))
// plus the block's selection bias and weights each expert by its
// sqrt(softplus(score)) over the sum of theirs, times the route scale.
enum class MoeRouter : uint { Softmax, SigmoidNormalized, SqrtSoftplusNormalized };

// log(1 + e^x) without overflow: e^-|x| past fp32's 1 + e^-|x| by its series.
inline float moe_softplus(float x) {
  const float tail = exp(-fabs(x));
  return max(x, 0.0f) + (tail < 1e-4f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail));
}

// A selection's rows, top_k, experts and weights' scale, of its parameters:
// MoeRouteParams, or a biased selection's MoeBiasedRouteParams.
inline uint moe_route_rows(constant MoeRouteParams &params) { return params.rows; }
inline uint moe_route_rows(constant MoeBiasedRouteParams &params) { return params.route.rows; }
inline uint moe_route_experts(constant MoeRouteParams &params) { return params.experts; }
inline uint moe_route_experts(constant MoeBiasedRouteParams &params) { return params.route.experts; }
inline uint moe_route_top_k(constant MoeRouteParams &params) { return params.top_k; }
inline uint moe_route_top_k(constant MoeBiasedRouteParams &params) { return params.route.top_k; }
inline float moe_route_scale(constant MoeRouteParams &params) { return params.route_scale; }
inline float moe_route_scale(constant MoeBiasedRouteParams &params) { return params.scale; }
// Row `group`'s selection of Slots expert slots, one per thread, biased with
// MoeBiasedRouteParams (Params) or SqrtSoftplusNormalized with selection_bias.
template <uint Slots, MoeRouter Router, uint Shared, bool SharedGate, class Params>
__attribute__((always_inline)) inline void
moe_route_selection(device const float *scores, device const float *bias, device bfloat *input,
                    device const float *shared_gate, device uint *selected, device float *routing_weights,
                    constant Params &params, uint group, uint thread_index, uint simd_lane, uint simd_group,
                    threadgroup float *row_scores, threadgroup float *ordered, threadgroup float *scalar_partials,
                    threadgroup float *row_weights) {
  constexpr bool Biased = is_same<Params, MoeBiasedRouteParams>::value;
  constexpr uint Simdgroups = Slots / 32;
  constexpr uint ExpertsPerLane = Slots / 32;
  const uint row = group;
  if (row >= moe_route_rows(params))
    return;
  // A biased selection's logits, whose sigmoids weigh its experts.
  device const float *row_logits = Biased ? scores + ulong(row) * Slots : nullptr;
  if constexpr (Biased) {
    row_scores[thread_index] = thread_index < moe_route_experts(params)
                                   ? splash_sigmoid(row_logits[thread_index]) + bias[thread_index]
                                   : -numeric_limits<float>::infinity();
  } else if constexpr (Router == MoeRouter::SqrtSoftplusNormalized) {
    float score = -numeric_limits<float>::infinity();
    if (thread_index < moe_route_experts(params)) {
      score = scores[ulong(row) * Slots + thread_index];
      // Rank by the biased weight; keep the weight.
      const float weight = sqrt(moe_softplus(score));
      row_weights[thread_index] = weight;
      score = weight + bias[thread_index];
    }
    row_scores[thread_index] = score;
  } else {
    row_scores[thread_index] =
        thread_index < moe_route_experts(params)
            ? scores[ulong(row) * Slots + thread_index]
            : -numeric_limits<float>::infinity();
  }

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
  // The row's first route: the shared slices' threads route theirs first.
  ulong row_routes;
  if constexpr (Shared > 0) {
    row_routes = ulong(row) * (params.top_k + Shared);
    // Thread s routes shared slice s, the row's route top_k + s.
    if (thread_index < Shared) {
      const uint route = params.top_k + thread_index;
      float total = 0.0f;
      if constexpr (SharedGate)
        for (uint partial = 0; partial < Simdgroups; ++partial)
          total += scalar_partials[partial];
      selected[row_routes + route] = params.experts + thread_index;
      routing_weights[row_routes + route] = SharedGate ? splash_sigmoid(total) : 1.0f;
    }
  }
  if (simd_group != 0)
    return;
  if constexpr (Shared == 0)
    row_routes = ulong(row) * moe_route_top_k(params);
  // Lane l holds experts l, l + 32, ... Each rank takes the highest remaining
  // score and the lowest expert id among ties.
  float lane_scores[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_scores[slot] = row_scores[simd_lane + 32 * slot];
  for (uint rank = 0; rank < moe_route_top_k(params); ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_scores[slot] > best) {
        best = lane_scores[slot];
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
      if constexpr (Router == MoeRouter::SqrtSoftplusNormalized)
        ordered[rank] = row_weights[winner];
      else
        // A biased selection's winner's sigmoid weighs it; its bias only ranked it.
        ordered[rank] = Biased ? splash_sigmoid(row_logits[winner]) : row_best;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rank = simd_lane; rank < moe_route_top_k(params); rank += 32) {
    float denominator = 0.0f;
    if constexpr (Router == MoeRouter::SqrtSoftplusNormalized) {
      for (uint other = 0; other < moe_route_top_k(params); ++other)
        denominator += ordered[other];
      routing_weights[row_routes + rank] =
          ordered[rank] / (denominator + 1e-20f) * moe_route_scale(params);
    } else if constexpr (Router == MoeRouter::Softmax) {
      for (uint other = 0; other < moe_route_top_k(params); ++other) {
        denominator +=
            fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
      }
      routing_weights[row_routes + rank] =
          fast::exp2((ordered[rank] - ordered[0]) * 1.44269504089f) /
          denominator;
    } else {
      // A biased selection's ordered holds the sigmoids.
      for (uint other = 0; other < moe_route_top_k(params); ++other)
        denominator += Biased ? ordered[other] : splash_sigmoid(ordered[other]);
      routing_weights[row_routes + rank] = (Biased ? ordered[rank] : splash_sigmoid(ordered[rank])) /
                                           (denominator + 1e-20f) * moe_route_scale(params);
    }
  }
}
template <uint Slots, MoeRouter Router, uint Shared, bool SharedGate>
inline void moe_route_select(device const float *scores, device bfloat *input,
                             device const float *shared_gate, device uint *selected,
                             device float *routing_weights,
                             constant MoeRouteParams &params, uint group,
                             uint thread_index, uint simd_lane,
                             uint simd_group, threadgroup float *row_scores,
                             threadgroup float *ordered,
                             threadgroup float *scalar_partials,
                             device const float *selection_bias,
                             threadgroup float *row_weights) {
  moe_route_selection<Slots, Router, Shared, SharedGate>(scores, selection_bias, input, shared_gate, selected,
                                                         routing_weights, params, group, thread_index, simd_lane,
                                                         simd_group, row_scores, ordered, scalar_partials,
                                                         row_weights);
}
template <uint Slots>
inline void moe_route_select_biased(device const float *scores, device const float *bias, device uint *selected,
                                    device float *routing_weights, constant MoeBiasedRouteParams &p, uint row,
                                    uint thread_index, uint simd_lane, uint simd_group,
                                    threadgroup float *row_scores, threadgroup float *ordered) {
  moe_route_selection<Slots, MoeRouter::SigmoidNormalized, 0, false>(scores, bias, nullptr, nullptr, selected,
                                                                     routing_weights, p, row, thread_index,
                                                                     simd_lane, simd_group, row_scores, ordered,
                                                                     nullptr, nullptr);
}

// The router's fp32 scores (kernels/shared/gguf_float.metal) in rows of
// Slots expert slots and, with a gated shared expert, the F32 shared-expert
// scalar gate, each routing a compiled routing (ops::kCompiledMoeRoutings)
// under its select suffix: the softmax one on SPLASH_MOE_EXPERT_SLOTS slots
// or (_e512) SPLASH_MOE_WIDE_EXPERT_SLOTS, Qwen3.8-Flash-Next's 512 experts,
// Flint's on SPLASH_MOE_EXPERT_SLOTS, its 256, and DeepSeek-V4.1's on either,
// the wide one for its 384.
#define MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, SharedGate, input, shared_gate, \
                              selection_bias, row_weights)                     \
    threadgroup float row_scores[Slots];                                       \
    threadgroup float ordered[Slots];                                          \
    threadgroup float scalar_partials[Slots / 32];                             \
    moe_route_select<Slots, Router, Shared, SharedGate>(                       \
        scores, input, shared_gate, selected, routing_weights, params, group,  \
        thread_index, simd_lane, simd_group, row_scores, ordered,              \
        scalar_partials, selection_bias, row_weights);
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
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, true, input, shared_gate,     \
                          nullptr, row_scores)                                 \
  }
// A shared expert without the gate, which reads neither the input nor a gate.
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
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, false, nullptr, nullptr,      \
                          nullptr, row_scores)                                 \
  }
// A router that ranks by a weight plus the block's selection bias, F32 per
// expert, and an ungated shared expert.
#define MOE_ROUTE_SELECT_BIASED_ENTRY(Name, Slots, Router, Shared)             \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device const float *selection_bias [[buffer(1)]],                        \
      device uint *selected [[buffer(2)]],                                     \
      device float *routing_weights [[buffer(3)]],                             \
      constant MoeRouteParams &params [[buffer(4)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float row_weights[Slots];                                      \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, false, nullptr, nullptr,      \
                          selection_bias, row_weights)                         \
  }
// 支持逐行视觉掩码切换偏置（bias_vl）的 SqrtSoftplus 路由选择入口。
#define MOE_ROUTE_SELECT_BIASED_VL_ENTRY(Name, Slots, Router, Shared)          \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device const float *selection_bias [[buffer(1)]],                        \
      device const float *visual_bias [[buffer(2)]],                           \
      device const uchar *visual_mask [[buffer(3)]],                           \
      device uint *selected [[buffer(4)]],                                     \
      device float *routing_weights [[buffer(5)]],                             \
      constant MoeRouteParams &params [[buffer(6)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float row_weights[Slots];                                      \
    device const float *bias =                                                 \
        (group < params.rows && visual_mask[group]) ? visual_bias : selection_bias; \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, false, nullptr, nullptr,      \
                          bias, row_weights)                                   \
  }
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32, SPLASH_MOE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_UNGATED_ENTRY(moe_route_select_f32_sigmoid_s2, SPLASH_MOE_EXPERT_SLOTS,
                               MoeRouter::SigmoidNormalized, 2)
MOE_ROUTE_SELECT_BIASED_ENTRY(moe_route_select_f32_sqrtsoftplus_s1, SPLASH_MOE_EXPERT_SLOTS,
                              MoeRouter::SqrtSoftplusNormalized, 1)
MOE_ROUTE_SELECT_BIASED_ENTRY(moe_route_select_f32_e512_sqrtsoftplus_s1, SPLASH_MOE_WIDE_EXPERT_SLOTS,
                              MoeRouter::SqrtSoftplusNormalized, 1)
MOE_ROUTE_SELECT_BIASED_VL_ENTRY(moe_route_select_f32_sqrtsoftplus_s1_vl, SPLASH_MOE_EXPERT_SLOTS,
                                 MoeRouter::SqrtSoftplusNormalized, 1)
MOE_ROUTE_SELECT_BIASED_VL_ENTRY(moe_route_select_f32_e512_sqrtsoftplus_s1_vl, SPLASH_MOE_WIDE_EXPERT_SLOTS,
                                 MoeRouter::SqrtSoftplusNormalized, 1)
#undef MOE_ROUTE_SELECT_BIASED_VL_ENTRY
#undef MOE_ROUTE_SELECT_BIASED_ENTRY
#undef MOE_ROUTE_SELECT_UNGATED_ENTRY
#undef MOE_ROUTE_SELECT_ENTRY
#undef MOE_ROUTE_SELECT_BODY

// The biased selection on SPLASH_MOE_EXPERT_SLOTS slots.
kernel void moe_route_select_f32_sigmoid_biased_s0(device const float *scores [[buffer(0)]],
                                                   device const float *bias [[buffer(1)]],
                                                   device uint *selected [[buffer(2)]],
                                                   device float *routing_weights [[buffer(3)]],
                                                   constant MoeBiasedRouteParams &p [[buffer(4)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint thread_index [[thread_index_in_threadgroup]],
                                                   uint simd_lane [[thread_index_in_simdgroup]],
                                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float row_scores[SPLASH_MOE_EXPERT_SLOTS];
  threadgroup float ordered[SPLASH_MOE_EXPERT_SLOTS];
  moe_route_select_biased<SPLASH_MOE_EXPERT_SLOTS>(scores, bias, selected, routing_weights, p, group, thread_index,
                                                   simd_lane, simd_group, row_scores, ordered);
}

// 功能：判断指定行是否落入多道验证步的活跃行范围（与 moe_unverified_route 语义一致）。
// 参数：lane_rows 各道活跃行区间；lanes 道数；row 待检行号。
// 返回值：活跃返回 true，未验证返回 false。
inline bool moe_oea_row_verified(device const SplashLaneRows *lane_rows, uint lanes, uint row) {
  if (!lanes) return true;
  for (uint l = 0; l < lanes; ++l)
    if (row - lane_rows[l].first < lane_rows[l].rows) return true;
  return false;
}

// 功能：吸收自 Pico（DSGB10_OEA=K0,KP,MINROWS）的批感知专家重路由内核主体（SqrtSoftplusNormalized + 1 共享切片）。
//      两阶段单线程组（256 线程 = 8 simdgroup）零额外全局缓冲：先汇聚全部活跃行前 k0 专家构成批核心位图，
//      再在各活跃行的 top-kp 候选内优先吸收核心专家并按原公式重归一化权重，共享切片路由保持不变。
// 参数：Slots 专家槽宽（256 或 512）；scores 路由 FP32 打分；selection_bias 选择偏置；selected/routing_weights 原地读写路由输出；
//      lane_rows 各道活跃行；p OEA 参数；tid/simd_lane/simd_group 线程坐标。
// 返回值：无。
template <uint Slots>
inline void moe_route_oea_sqrtsoftplus_s1_body(device const float *scores, device const float *selection_bias,
                                               device uint *selected, device float *routing_weights,
                                               device const SplashLaneRows *lane_rows,
                                               constant MoeOeaRouteParams &p, uint tid, uint simd_lane,
                                               uint simd_group, threadgroup atomic_uint *cmask,
                                               threadgroup atomic_uint *active_rows, threadgroup uint *core_mask) {
  constexpr uint kMaskWords = Slots / 32u;
  constexpr uint kExpertsPerLane = Slots / 32u;
  constexpr uint kMaxKp = 16u;

  if (tid < kMaskWords) atomic_store_explicit(&cmask[tid], 0u, memory_order_relaxed);
  if (tid == 0u) atomic_store_explicit(active_rows, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint routes_per_row = p.top_k + 1u;
  for (uint row = tid; row < p.rows; row += 256u) {
    if (!moe_oea_row_verified(lane_rows, p.lanes, row)) continue;
    atomic_fetch_add_explicit(active_rows, 1u, memory_order_relaxed);
    const ulong base = ulong(row) * routes_per_row;
    for (uint k = 0; k < p.k0; ++k) {
      const uint e = selected[base + k];
      if (e < p.experts) atomic_fetch_or_explicit(&cmask[e >> 5], 1u << (e & 31u), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(active_rows, memory_order_relaxed) < p.min_rows) return;
  if (tid < kMaskWords) core_mask[tid] = atomic_load_explicit(&cmask[tid], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint row = simd_group; row < p.rows; row += 8u) {
    if (!moe_oea_row_verified(lane_rows, p.lanes, row)) continue;
    float sc[kExpertsPerLane];
    float key[kExpertsPerLane];
    device const float *row_scores = scores + ulong(row) * Slots;
    for (uint slot = 0; slot < kExpertsPerLane; ++slot) {
      const uint e = simd_lane + 32u * slot;
      if (e < p.experts) {
        const float w = sqrt(moe_softplus(row_scores[e]));
        sc[slot] = w;
        key[slot] = w + selection_bias[e];
      } else {
        sc[slot] = 0.0f;
        key[slot] = -numeric_limits<float>::infinity();
      }
    }
    uint ids[kMaxKp];
    float scs[kMaxKp];
    for (uint rank = 0; rank < p.kp; ++rank) {
      float best = -numeric_limits<float>::infinity();
      uint best_slot = 0u;
      for (uint slot = 0; slot < kExpertsPerLane; ++slot) {
        if (key[slot] > best) {
          best = key[slot];
          best_slot = slot;
        }
      }
      const float row_best = simd_max(best);
      const uint candidate = best == row_best ? (simd_lane + 32u * best_slot) : 0xFFFFFFFFu;
      const uint winner = simd_min(candidate);
      float win_sc = 0.0f;
      if (candidate == winner) {
        win_sc = sc[best_slot];
        key[best_slot] = -numeric_limits<float>::infinity();
      }
      ids[rank] = winner;
      scs[rank] = simd_broadcast(win_sc, ushort(winner & 31u));
    }
    uint cid[kMaxKp];
    float cs[kMaxKp];
    uint n = 0u;
    uint used = 0u;
    for (uint k = 0; k < p.k0; ++k) {
      cid[n] = ids[k];
      cs[n] = scs[k];
      ++n;
      used |= 1u << k;
    }
    for (uint k = p.k0; k < p.kp && n < p.top_k; ++k) {
      const uint e = ids[k];
      if (e < p.experts && ((core_mask[e >> 5] >> (e & 31u)) & 1u)) {
        cid[n] = e;
        cs[n] = scs[k];
        ++n;
        used |= 1u << k;
      }
    }
    for (uint k = p.k0; k < p.kp && n < p.top_k; ++k) {
      if (!(used & (1u << k))) {
        cid[n] = ids[k];
        cs[n] = scs[k];
        ++n;
      }
    }
    float denom = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) denom += cs[k];
    if (simd_lane < p.top_k) {
      const ulong base = ulong(row) * routes_per_row;
      selected[base + simd_lane] = cid[simd_lane];
      routing_weights[base + simd_lane] = cs[simd_lane] / (denom + 1e-20f) * p.route_scale;
    }
  }
}

kernel void moe_route_oea_sqrtsoftplus_s1(device const float *scores [[buffer(0)]],
                                          device const float *selection_bias [[buffer(1)]],
                                          device uint *selected [[buffer(2)]],
                                          device float *routing_weights [[buffer(3)]],
                                          device const SplashLaneRows *lane_rows [[buffer(4)]],
                                          constant MoeOeaRouteParams &p [[buffer(5)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simd_lane [[thread_index_in_simdgroup]],
                                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint cmask[SPLASH_MOE_EXPERT_SLOTS / 32u];
  threadgroup atomic_uint active_rows;
  threadgroup uint core_mask[SPLASH_MOE_EXPERT_SLOTS / 32u];
  moe_route_oea_sqrtsoftplus_s1_body<SPLASH_MOE_EXPERT_SLOTS>(scores, selection_bias, selected, routing_weights,
                                                              lane_rows, p, tid, simd_lane, simd_group, cmask,
                                                              &active_rows, core_mask);
}

kernel void moe_route_oea_e512_sqrtsoftplus_s1(device const float *scores [[buffer(0)]],
                                               device const float *selection_bias [[buffer(1)]],
                                               device uint *selected [[buffer(2)]],
                                               device float *routing_weights [[buffer(3)]],
                                               device const SplashLaneRows *lane_rows [[buffer(4)]],
                                               constant MoeOeaRouteParams &p [[buffer(5)]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint simd_lane [[thread_index_in_simdgroup]],
                                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint cmask[SPLASH_MOE_WIDE_EXPERT_SLOTS / 32u];
  threadgroup atomic_uint active_rows;
  threadgroup uint core_mask[SPLASH_MOE_WIDE_EXPERT_SLOTS / 32u];
  moe_route_oea_sqrtsoftplus_s1_body<SPLASH_MOE_WIDE_EXPERT_SLOTS>(scores, selection_bias, selected, routing_weights,
                                                                   lane_rows, p, tid, simd_lane, simd_group, cmask,
                                                                   &active_rows, core_mask);
}

// Whether a verified grouping leaves routed route `route` out: its row lies
// in no lane's rows, which no lane verifies (MoeGroupParams).
template <uint Shared, bool Verified>
inline bool moe_unverified_route(device const SplashLaneRows *lane_rows, constant MoeGroupParams &params,
                                 uint route) {
  if (!Verified)
    return false;
  const uint row = route / (params.top_k + Shared);
  for (uint lane = 0; lane < params.lanes; ++lane)
    // Wraps past the rows for a row before the lane's.
    if (row - lane_rows[lane].first < lane_rows[lane].rows)
      return false;
  return true;
}

// Sorts one command's routes by expert into tiles of at most tile_rows routes
// of one expert, a grouped row per route, each tile's rows following the tile
// before it's (MoeTileDescriptor). One threadgroup covers all routes and
// thread e owns expert e's count, tiles and first grouped row. The tiles of
// experts the slot table holds come first, then the shared slices', slice
// after slice, each slice's holding every row in order, then those of
// experts it marks MOE_SLOT_ABSENT. It writes the tile count with the expert
// passes' grids (MoeTileCount) and a streamed block's slot table into
// expert_slots (ops::MoeScratch::expertSlots). Slots threads, one per expert
// slot. A Verified grouping routes its lanes' rows alone (MoeGroupParams).
template <uint Slots, uint Shared, bool Verified>
inline void moe_group_routes_phase(
    device const uint *selected, device MoeTileDescriptor *tiles, device MoeTileCount *tile_count,
    device uint *grouped_routes, device uint *route_rows, device const uint *slots, device uint *expert_slots,
    device const SplashLaneRows *lane_rows,
    constant MoeGroupParams &params, uint thread_index, uint simd_lane, uint simd_group,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors, threadgroup uint *first_rows,
    threadgroup uint4 *simd_totals) {
  const uint routes_per_row = params.top_k + Shared;
  const uint routes = params.rows * routes_per_row;
  // A streamed grouping's slot, loaded before the counting: copied for the
  // passes beside the load, its absent bit parked in first_rows until the
  // counts are in.
  uint slot = 0;
  if (params.streamed && thread_index < params.experts) {
    slot = slots[thread_index];
    expert_slots[thread_index] = slot;
  }
  first_rows[thread_index] = slot & MOE_SLOT_ABSENT;
  atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) >= Shared &&
        !moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      atomic_fetch_add_explicit(&counts[selected[route]], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
  const uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  const bool absent = first_rows[thread_index];
  // The tiles and rows of the experts before this one: the resident
  // experts' (x, z) and the absent ones' (y, w).
  const uint4 own = absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);
  uint4 prefix = simd_prefix_exclusive_sum(own);
  if (simd_lane == 31)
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
  // The shared slices' rows follow the resident experts', and the absent
  // experts' theirs.
  const uint shared_first_row = total.z;
  const uint tile_offset = absent ? resident + prefix.y : prefix.x;
  const uint first_row = absent ? shared_first_row + Shared * params.rows + prefix.w : prefix.z;
  first_rows[thread_index] = first_row;
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{
        thread_index, min(params.tile_rows, count - tile * params.tile_rows),
        first_row + tile * params.tile_rows};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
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

  // Slice s's tiles and grouped rows follow slice s - 1's.
  for (uint tile = thread_index; tile < shared_tiles; tile += Slots) {
    for (uint slice = 0; slice < Shared; ++slice)
      tiles[total.x + slice * shared_tiles + tile] = MoeTileDescriptor{
          params.experts + slice,
          min(params.tile_rows, params.rows - tile * params.tile_rows),
          shared_first_row + slice * params.rows + tile * params.tile_rows};
  }
  for (uint row = thread_index; row < params.rows; row += Slots) {
    for (uint slice = 0; slice < Shared; ++slice) {
      const uint route = row * routes_per_row + params.top_k + slice;
      const uint grouped = shared_first_row + slice * params.rows + row;
      grouped_routes[grouped] = route;
      route_rows[route] = grouped;
    }
  }
  if (thread_index == 0) {
    const uint live = resident + total.y;
    *tile_count = MoeTileCount{live, resident,
                               {params.gate_up_columns, live, 1}, {params.down_columns, live, 1},
                               {params.gate_up_columns, resident, 1}, {params.down_columns, resident, 1},
                               {params.gate_up_columns, total.y, 1},
                               {params.down_columns, total.y, 1}};
  }
}

#define MOE_GROUP_ROUTES_BODY(Slots, Shared, Verified, lane_rows)             \
    threadgroup atomic_uint counts[Slots];                                     \
    threadgroup atomic_uint cursors[Slots];                                    \
    threadgroup uint first_rows[Slots];                                        \
    threadgroup uint4 simd_totals[Slots / 32];                                 \
    moe_group_routes_phase<Slots, Shared, Verified>(                           \
        selected, tiles, tile_count, grouped_routes, route_rows, slots,        \
        expert_slots, lane_rows, params, thread_index, simd_lane, simd_group,  \
        counts, cursors, first_rows, simd_totals);
#define MOE_GROUP_ROUTES_ENTRY(Name, Slots, Shared)                            \
  kernel void Name(                                                            \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      constant MoeGroupParams &params [[buffer(7)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, false, nullptr)                       \
  }
// A grouping of a decode step, which routes its lanes' rows alone
// (MoeGroupParams), as the draft selector laid them out.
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
    MOE_GROUP_ROUTES_BODY(Slots, Shared, true, lane_rows)                      \
  }
// Each for the shared slices of a compiled routing, under its slices suffix
// (ops::kCompiledMoeRoutings), on the expert slots of its selection.
MOE_GROUP_ROUTES_ENTRY(moe_group_routes, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
#undef MOE_GROUP_ROUTES_VERIFIED_ENTRY
#undef MOE_GROUP_ROUTES_ENTRY
#undef MOE_GROUP_ROUTES_BODY

// Copies each grouped row's input so every expert tile is a dense matrix of
// its live rows. Threadgroup (tile, part) copies the part's 256 columns of
// the tile's rows, eight rows at once, each thread eight columns (16 bytes,
// rows of whole 256 columns starting 16-byte aligned) of one row.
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

// 功能：仅将单共享切片专家（route % routes_per_row == routes_per_row - 1）对应的输入行聚拢到 grouped_input，
//      供 MXFP4(INT8 路由) + MXFP8(BF16 共享) 混合预填充路径跳过路由专家的 BF16 拷贝。
// 参数：input 输入隐状态；grouped_routes 分组路由表；tiles 瓦片描述；tile_count 活跃瓦片数；
//      grouped_input 分组输出缓冲；params 聚拢参数；group/thread_index 线程坐标。
// 返回值：无。
kernel void moe_gather_shared_rows(device const bfloat *input [[buffer(0)]],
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
  if (tile.rows == 0 || grouped_routes[tile.first_row] % params.routes_per_row != params.routes_per_row - 1)
    return;
  const uint column = group.y * 256 + (thread_index % 32) * 8;
  for (uint row = tile.first_row + thread_index / 32; row < tile.first_row + tile.rows; row += 8) {
    const uint route = grouped_routes[row];
    *reinterpret_cast<device uint4 *>(grouped_input + ulong(row) * params.input_size + column) =
        *reinterpret_cast<device const uint4 *>(input + ulong(route / params.routes_per_row) * params.input_size +
                                                column);
  }
}

// Row `row`'s combined value at `dimension`: its residual plus each route's
// expert output times its routing weight, in route order, in fp32.
inline float moe_combine_value(device const bfloat *expert_output, device const uint *route_rows,
                               device const float *routing_weights, device const bfloat *residual,
                               constant MoeCombineParams &params, uint row, uint dimension) {
  float value = float(residual[ulong(row) * params.hidden_size + dimension]);
  ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    // A route a verified grouping left out (MoeGroupParams) adds nothing.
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

// 功能：四路向量化（bfloat4 / 8 字节合并读写）MoE 专家输出加权合并核，共享内存缓存本行路由索引与权重，
//      消除每通道重复元数据读取与 2 字节标量读写，与 moe_combine 逐比特等价。
// 参数：expert_output 分组专家输出；route_rows 路由映射；routing_weights 路由权重；residual 残差；output 合并输出；
//      params 合并参数；group/thread_index 线程坐标。
// 返回值：无。
kernel void moe_combine_vec4(
    device const bfloat4 *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat4 *residual [[buffer(3)]],
    device bfloat4 *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint kMaxCachedRoutes = 32u;
  threadgroup uint tg_rows[kMaxCachedRoutes];
  threadgroup float tg_weights[kMaxCachedRoutes];
  const uint row = group.x;
  if (row >= params.rows) return;
  const ulong route_base = ulong(row) * params.routes_per_row;
  if (thread_index < params.routes_per_row && thread_index < kMaxCachedRoutes) {
    tg_rows[thread_index] = route_rows[route_base + thread_index];
    tg_weights[thread_index] = routing_weights[route_base + thread_index];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint hidden4 = params.hidden_size >> 2;
  const uint d4 = group.y * 256u + thread_index;
  if (d4 >= hidden4) return;
  float4 value = float4(residual[ulong(row) * hidden4 + d4]);
  for (uint slot = 0u; slot < params.routes_per_row; ++slot) {
    const uint grouped = slot < kMaxCachedRoutes ? tg_rows[slot] : route_rows[route_base + slot];
    if (grouped == ~0u) continue;
    const float weight = slot < kMaxCachedRoutes ? tg_weights[slot] : routing_weights[route_base + slot];
    value += weight * float4(expert_output[ulong(grouped) * hidden4 + d4]);
  }
  output[ulong(row) * hidden4 + d4] = bfloat4(value);
}

// A verify step's combine and the short convolution of its rows
// (MoeCombineConvolutionParams, ops::MoeCombineConvolution), what moe_combine
// and then short_convolution's ROUNDED_SUM of its rows write, in one
// dispatch: threadgroup (channel group, lane) runs the lane's rows of
// MOE_COMBINE_CONVOLUTION_CHANNELS channels, thread (x, y) the lane's row y
// at the group's channel x. Each combines its row's channel as moe_combine
// does into the threadgroup's rows and the tape; then each convolves it along
// its row's path from those rows (and before the lane's anchor its state,
// state_in lane) onto the residual. No combined row reaches memory but the
// tape. A lane whose rows run past the step's writes nothing.
kernel void moe_combine_convolution(
    device const bfloat *expert_output [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]], device const bfloat *combine_residual [[buffer(3)]],
    device const bfloat *state_in0 [[buffer(4)]], device const bfloat *state_in1 [[buffer(5)]],
    device const bfloat *state_in2 [[buffer(6)]], device const bfloat *state_in3 [[buffer(7)]],
    device const bfloat *state_in4 [[buffer(8)]], device const bfloat *state_in5 [[buffer(9)]],
    device const bfloat *state_in6 [[buffer(10)]], device const bfloat *state_in7 [[buffer(11)]],
    device const float *taps [[buffer(12)]], device const float *residual [[buffer(13)]],
    device bfloat *output [[buffer(14)]], device const SplashLaneRows *layout [[buffer(15)]],
    device const SplashTreeRow *tree [[buffer(16)]], device bfloat *tape [[buffer(17)]],
    constant MoeCombineConvolutionParams &params [[buffer(18)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 position [[thread_position_in_threadgroup]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  threadgroup bfloat combined[MOE_COMBINE_CONVOLUTION_ROWS][MOE_COMBINE_CONVOLUTION_CHANNELS];
  constant ShortConvolutionParams &p = params.convolution;
  const uint lane = group.y, row = position.y, c = group.x * MOE_COMBINE_CONVOLUTION_CHANNELS + position.x;
  if (lane >= min(p.sequences, SPLASH_MAXIMUM_BATCH_WIDTH)) return;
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
  device const bfloat *state_in = SPLASH_LANE_BINDING(lane, state_in0, state_in1, state_in2, state_in3, state_in4,
                                                      state_in5, state_in6, state_in7);
  const auto at = [&](int t) -> bfloat {
    return t >= 0 ? combined[t][position.x] : state_in[ulong(kStateRows + t) * p.state_stride + column];
  };
  // The convolution's taps are static (p.heads 0): it reads no dynamic tap.
  short_convolution_output(at, taps, state_in, residual, output, p, c, packed, tree[packed].ancestors,
                           int(tree[packed].depth), combined[row][position.x]);
}
