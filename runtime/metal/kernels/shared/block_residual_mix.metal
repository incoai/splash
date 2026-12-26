#pragma clang fp reassociate(off)
// Contraction is spelled (fma): the compiler's own choice differs between kernels of the same sums on Apple11.
#pragma clang fp contract(off)
#include "metal/abi/BlockResidualMix.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/MessageGate.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/short_convolution_row.h"
#include "metal/kernels/common/verify_tree.h"

#include <metal_stdlib>

using namespace metal;

// Block residual mixes (metal/abi/BlockResidualMix.h): a threadgroup a row, a thread a quad of its columns. The quads
// are named fields, not arrays: shader validation loses thread memory that lives across a barrier.
#define MIX_INLINE __attribute__((always_inline)) inline
constant constexpr uint kMixSimdgroups = BLOCK_RESIDUAL_MIX_THREADS / 32;
constant constexpr uint kStates = BLOCK_RESIDUAL_MIX_MAXIMUM_STATES;
constant constexpr uint kQueries = BLOCK_RESIDUAL_MIX_MAXIMUM_QUERIES;
constant constexpr uint kMessages = MESSAGE_GATE_MESSAGES, kMessageStates = MESSAGE_GATE_MESSAGE_STATES;
static_assert(4 * BLOCK_RESIDUAL_MIX_THREADS >= BLOCK_RESIDUAL_MIX_MAXIMUM_HIDDEN, "a thread a quad of columns");
static_assert(kMixSimdgroups <= 32, "a slot's partials are a lane's each");
static_assert(kQueries + kMessages <= kMixSimdgroups, "a query's softmax is a simdgroup's");

// The current row sits in the last slot whatever the stack's size.
static_assert(kStates == 5, "a mix's states are the fields of MixStates");
constant constexpr uint kCurrent = kStates - 1;
struct MixStates {
  float4 stack0, stack1, stack2, stack3, current;
  uint stack;
  template <class State> __attribute__((always_inline)) void each(State state) const thread {
    if (stack > 0) state(0u, stack0);
    if (stack > 1) state(1u, stack1);
    if (stack > 2) state(2u, stack2);
    if (stack > 3) state(3u, stack3);
    state(kCurrent, current);
  }
};
// Zeros for a thread past the row's columns.
template <class Value>
MIX_INLINE float4 mix_quad(device const Value *row, constant BlockResidualMixParams &p, uint quad) {
  return quad < p.hidden / 4 ? float4(*reinterpret_cast<device const vec<Value, 4> *>(row + 4 * quad)) : float4(0.0f);
}
MIX_INLINE MixStates mix_states(device const bfloat *stack, float4 current, constant BlockResidualMixParams &p,
                                uint quad) {
  const auto plane = [&](uint s) __attribute__((always_inline)) {
    return s < p.stack ? mix_quad(stack + ulong(s) * p.stack_plane, p, quad) : float4(0.0f);
  };
  return {plane(0), plane(1), plane(2), plane(3), current, p.stack};
}

// The previous pass's states, which a gated layer's messages mix.
static_assert(kMessageStates == 2, "a message's states are the fields of MessageStates");
struct MessageStates {
  float4 earlier, later;
  template <class State> __attribute__((always_inline)) void each(State state) const thread {
    state(0u, earlier);
    state(1u, later);
  }
};

static_assert(kQueries == 3, "a mix's outputs are the fields of MixOutputs");
struct MixOutputs {
  float4 output0, output1, output2;
  template <class Output> __attribute__((always_inline)) void each(uint queries, Output output) thread {
    output(0u, output0);
    if (queries > 1) output(1u, output1);
    if (queries > 2) output(2u, output2);
  }
};

// partials: each state's squares, then query q's dot with state s at States (1 + q) + s, a partial a simdgroup.
// coefficients: softmax weight times the state's inverse RMS.
template <uint States, uint Queries> struct MixShared {
  float partials[States * (1 + Queries)][kMixSimdgroups];
  float coefficients[Queries][States];
};
// mix_total is valid past the barrier after the partials, a simdgroup's partial a lane.
MIX_INLINE void mix_partial(threadgroup float *slot, float value, uint lane, uint sg) {
  const float partial = simd_sum(value);
  if (lane == 0) slot[sg] = partial;
}
MIX_INLINE float mix_total(threadgroup const float *slot, uint lane) {
  return simd_sum(lane < kMixSimdgroups ? slot[lane] : 0.0f);
}
MIX_INLINE float mix_inverse(threadgroup const float *slot, uint hidden, uint lane) {
  return rsqrt(fma(mix_total(slot, lane), 1.0f / hidden, kRmsEpsilon));
}

template <uint Slots, uint Queries, class States>
MIX_INLINE void mix_sums(thread const States &states, device const float *weights, uint queries,
                         constant BlockResidualMixParams &p, uint quad, uint lane, uint sg,
                         threadgroup MixShared<Slots, Queries> &shared) {
  states.each([&](uint s, float4 x) __attribute__((always_inline)) {
    mix_partial(shared.partials[s], dot(x, x), lane, sg);
  });
#pragma unroll
  for (uint q = 0; q < Queries; ++q)
    if (q < queries) {
      const float4 w = mix_quad(weights + ulong(q) * p.hidden, p, quad);
      states.each([&](uint s, float4 x) __attribute__((always_inline)) {
        mix_partial(shared.partials[Slots * (1 + q) + s], dot(w, x), lane, sg);
      });
    }
}
// Past the barrier after mix_sums: the softmax of the scaled scores, a score a state's dot times its inverse RMS.
template <uint Slots, uint Queries, class States>
MIX_INLINE void mix_coefficients(thread const States &states, uint q, constant BlockResidualMixParams &p, uint lane,
                                 threadgroup MixShared<Slots, Queries> &shared) {
  float inverse[Slots], weight[Slots], maximum = -INFINITY, total = 0.0f;
  states.each([&](uint s, float4) __attribute__((always_inline)) {
    inverse[s] = mix_inverse(shared.partials[s], p.hidden, lane);
    weight[s] = mix_total(shared.partials[Slots * (1 + q) + s], lane) * inverse[s] * p.scale;
    maximum = max(maximum, weight[s]);
  });
  states.each([&](uint s, float4) __attribute__((always_inline)) {
    weight[s] = exp(weight[s] - maximum);
    total += weight[s];
  });
  states.each([&](uint s, float4) __attribute__((always_inline)) {
    if (lane == s) shared.coefficients[q][s] = weight[s] / total * inverse[s];
  });
}
// Past the barrier after the coefficients.
template <uint Slots, uint Queries, class States>
MIX_INLINE float4 mix_output(thread const States &states, uint q, threadgroup const MixShared<Slots, Queries> &shared) {
  float4 sum = 0.0f;
  states.each([&](uint s, float4 x) __attribute__((always_inline)) { sum = fma(shared.coefficients[q][s], x, sum); });
  return sum;
}

using MixRow = MixShared<kStates, kQueries>;
using MessageRow = MixShared<kMessageStates, kMessages>;

MIX_INLINE void mix_norm_row(thread const MixStates &states, device const float *queries, device const float *norm0,
                             device const float *norm1, device const float *norm2, device bfloat *row0,
                             device bfloat *row1, device bfloat *row2, constant BlockResidualMixParams &p, uint quad,
                             uint lane, uint sg, threadgroup MixRow &shared) {
  mix_sums(states, queries, p.queries, p, quad, lane, sg, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.queries) mix_coefficients(states, sg, p, lane, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  MixOutputs outputs{};
  outputs.each(p.queries, [&](uint q, thread float4 &output) __attribute__((always_inline)) {
    output = mix_output(states, q, shared);
    mix_partial(shared.partials[q], dot(output, output), lane, sg);
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  outputs.each(p.queries, [&](uint q, thread float4 &output) __attribute__((always_inline)) {
    const float inverse = mix_inverse(shared.partials[q], p.hidden, lane);
    if (quad >= p.hidden / 4) return;
    device const float *norm = q == 0 ? norm0 : q == 1 ? norm1 : norm2;
    device bfloat *row = q == 0 ? row0 : q == 1 ? row1 : row2;
    *reinterpret_cast<device bfloat4 *>(row + 4 * quad) =
        bfloat4((output * inverse) * *reinterpret_cast<device const float4 *>(norm + 4 * quad));
  });
}

// Outputs as fp32 rows [queries][hidden], their squares' partials in the query's slot.
MIX_INLINE void mix_gate_outputs(thread const MixStates &states, device float *output, constant BlockResidualMixParams &p,
                                 uint quad, uint lane, uint sg, threadgroup MixRow &shared) {
#pragma unroll
  for (uint q = 0; q < kQueries; ++q)
    if (q < p.queries) {
      const float4 value = mix_output(states, q, shared);
      if (quad < p.hidden / 4) *reinterpret_cast<device float4 *>(output + q * p.hidden + 4 * quad) = value;
      mix_partial(shared.partials[q], dot(value, value), lane, sg);
    }
}
// Past the barrier after mix_gate_outputs: a simdgroup a query.
MIX_INLINE void mix_gate_inverse(device MessageGateRow &row, constant BlockResidualMixParams &p, uint lane, uint sg,
                                 threadgroup const MixRow &shared) {
  if (sg >= p.queries) return;
  const float inverse = mix_inverse(shared.partials[sg], p.hidden, lane);
  if (lane == 0) row.input_inverse[sg] = inverse;
}
MIX_INLINE void mix_gate_row(thread const MixStates &states, device const float *queries, device float *output,
                             device MessageGateRow &row, constant BlockResidualMixParams &p, uint quad, uint lane,
                             uint sg, threadgroup MixRow &shared) {
  mix_sums(states, queries, p.queries, p, quad, lane, sg, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.queries) mix_coefficients(states, sg, p, lane, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_outputs(states, output, p, quad, lane, sg, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_inverse(row, p, lane, sg, shared);
}

// Each query's output through its weighted RMS norm into bf16 rows. Unused norm and output slots bind the first.
template <class Current>
kernel void block_residual_mix_norm(device const bfloat *stack [[buffer(0)]],
                                    device const Current *current [[buffer(1)]],
                                    device const float *queries [[buffer(2)]], device const float *norm0 [[buffer(3)]],
                                    device const float *norm1 [[buffer(4)]], device const float *norm2 [[buffer(5)]],
                                    device bfloat *output0 [[buffer(6)]], device bfloat *output1 [[buffer(7)]],
                                    device bfloat *output2 [[buffer(8)]], constant BlockResidualMixParams &p [[buffer(9)]],
                                    uint row [[threadgroup_position_in_grid]], uint quad [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const MixStates states = mix_states(stack + at, mix_quad(current + at, p, quad), p, quad);
  mix_norm_row(states, queries, norm0, norm1, norm2, output0 + at, output1 + at, output2 + at, p, quad, lane, sg, shared);
}

// Each query's output as fp32 rows [rows][queries][hidden] and its inverse RMS, both read by the layer's message gates.
kernel void block_residual_mix(device const bfloat *stack [[buffer(0)]], device const float *current [[buffer(1)]],
                               device const float *queries [[buffer(2)]], device float *output [[buffer(3)]],
                               device MessageGateRow *gates [[buffer(4)]], constant BlockResidualMixParams &p [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]], uint quad [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const MixStates states = mix_states(stack + at, mix_quad(current + at, p, quad), p, quad);
  mix_gate_row(states, queries, output + at * p.queries, gates[row], p, quad, lane, sg, shared);
}

// block_residual_mix, and in the same passes the messages: the previous pass's two states (planes p.message_plane
// values apart) mixed by each of `message_queries`.
kernel void block_residual_mix_messages(
    device const bfloat *stack [[buffer(0)]], device const bfloat *current [[buffer(1)]],
    device const float *queries [[buffer(2)]], device float *output [[buffer(3)]],
    device MessageGateRow *gates [[buffer(4)]], device const bfloat *previous [[buffer(5)]],
    device const float *message_queries [[buffer(6)]], constant BlockResidualMixParams &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint quad [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  threadgroup MessageRow messages;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const MixStates states = mix_states(stack + at, mix_quad(current + at, p, quad), p, quad);
  const MessageStates sources{mix_quad(previous + at, p, quad), mix_quad(previous + p.message_plane + at, p, quad)};
  // The simdgroups past the mix's queries' take a message each.
  const uint message = sg - kQueries;
  mix_sums(states, queries, p.queries, p, quad, lane, sg, shared);
  mix_sums(sources, message_queries, kMessages, p, quad, lane, sg, messages);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.queries) mix_coefficients(states, sg, p, lane, shared);
  if (message < kMessages) mix_coefficients(sources, message, p, lane, messages);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_outputs(states, output + at * p.queries, p, quad, lane, sg, shared);
#pragma unroll
  for (uint m = 0; m < kMessages; ++m) {
    const float4 value = mix_output(sources, m, messages);
    mix_partial(messages.partials[m], dot(value, value), lane, sg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mix_gate_inverse(gates[row], p, lane, sg, shared);
  if (message >= kMessages) return;
  const float inverse = mix_inverse(messages.partials[message], p.hidden, lane);
  if (lane != 0) return;
  gates[row].message_inverse[message] = inverse;
#pragma unroll
  for (uint s = 0; s < kMessageStates; ++s) gates[row].coefficients[message][s] = messages.coefficients[message][s];
}

// The quad of a current row the kernel convolves itself (as short_convolution_sum) and mixes at once, so no barrier
// follows; a row of no lane is read from `current`.
MIX_INLINE float4 mix_convolved_quad(device const bfloat *input, device const float *taps,
                                     device const bfloat *residual, device float *current,
                                     device const SplashLaneRows *layout, device const SplashTreeRow *tree,
                                     device bfloat *tape, constant ulong *lanes,
                                     constant BlockResidualMixConvolutionParams &params, uint row, uint quad) {
  constant ShortConvolutionParams &c = params.convolution;
  const uint s = splash_lane_of_row(layout, c.sequences, row);
  if (s == ~0u || quad >= params.mix.hidden / 4)
    return mix_quad(current + ulong(row) * params.mix.hidden, params.mix, quad);
  const uint first = layout[s].first;
  const ulong column = c.state_column + 4 * quad;
  device const bfloat *sequence = input + c.input_column + ulong(first) * c.input_stride + 4 * quad;
  device const bfloat *state = splash_lane_buffer<const bfloat>(lanes, s) + column;
  const int depth = int(tree[row].depth);
  const auto back = [&](int k) __attribute__((always_inline)) {
    const int t = short_convolution_back(tree[row].ancestors, depth, k);
    return *reinterpret_cast<device const bfloat4 *>(
        t >= 0 ? sequence + ulong(t) * c.input_stride
               : state + ulong(int(SHORT_CONVOLUTION_STATE_ROWS) + t) * c.state_stride);
  };
  const bfloat4 own = *reinterpret_cast<device const bfloat4 *>(sequence + ulong(row - first) * c.input_stride);
  const float4 y = short_convolution_y(ShortConvolutionTaps<float4>(taps, 4 * quad), 0.0f, own, back(1), back(2),
                                       back(3), c.divisor);
  const ulong at = ulong(row) * params.mix.hidden + 4 * quad;
  const float4 value =
      (c.residual ? float4(*reinterpret_cast<device const bfloat4 *>(residual + at)) : float4(0.0f)) + y;
  *reinterpret_cast<device float4 *>(current + at) = value;
  *reinterpret_cast<device bfloat4 *>(tape + ulong(row) * c.state_stride + column) = own;
  return value;
}

kernel void block_residual_mix_norm_convolved(
    device const bfloat *stack [[buffer(0)]], device float *current [[buffer(1)]],
    device const float *queries [[buffer(2)]], device const float *norm [[buffer(3)]],
    device bfloat *output [[buffer(4)]], device const bfloat *input [[buffer(5)]],
    device const float *taps [[buffer(6)]], device const bfloat *residual [[buffer(7)]],
    device const SplashLaneRows *layout [[buffer(8)]], device const SplashTreeRow *tree [[buffer(9)]],
    device bfloat *tape [[buffer(10)]], constant BlockResidualMixConvolutionParams &params [[buffer(11)]],
    constant ulong *lanes [[buffer(12)]], uint row [[threadgroup_position_in_grid]],
    uint quad [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  constant BlockResidualMixParams &p = params.mix;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const float4 own = mix_convolved_quad(input, taps, residual, current, layout, tree, tape, lanes, params, row, quad);
  const MixStates states = mix_states(stack + at, own, p, quad);
  mix_norm_row(states, queries, norm, norm, norm, output + at, output + at, output + at, p, quad, lane, sg, shared);
}
kernel void block_residual_mix_convolved(
    device const bfloat *stack [[buffer(0)]], device float *current [[buffer(1)]],
    device const float *queries [[buffer(2)]], device float *output [[buffer(3)]],
    device MessageGateRow *gates [[buffer(4)]], device const bfloat *input [[buffer(5)]],
    device const float *taps [[buffer(6)]], device const bfloat *residual [[buffer(7)]],
    device const SplashLaneRows *layout [[buffer(8)]], device const SplashTreeRow *tree [[buffer(9)]],
    device bfloat *tape [[buffer(10)]], constant BlockResidualMixConvolutionParams &params [[buffer(11)]],
    constant ulong *lanes [[buffer(12)]], uint row [[threadgroup_position_in_grid]],
    uint quad [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MixRow shared;
  constant BlockResidualMixParams &p = params.mix;
  if (row >= p.rows) return;
  const ulong at = ulong(row) * p.hidden;
  const float4 own = mix_convolved_quad(input, taps, residual, current, layout, tree, tape, lanes, params, row, quad);
  const MixStates states = mix_states(stack + at, own, p, quad);
  mix_gate_row(states, queries, output + at, gates[row], p, quad, lane, sg, shared);
}

#define BLOCK_RESIDUAL_MIX_NORM_INSTANCE(Current, suffix)                                                             \
  template [[host_name("block_residual_mix_norm" suffix)]] kernel void block_residual_mix_norm<Current>(              \
      device const bfloat *, device const Current *, device const float *, device const float *, device const float *, \
      device const float *, device bfloat *, device bfloat *, device bfloat *, constant BlockResidualMixParams &,     \
      uint, uint, uint, uint);
BLOCK_RESIDUAL_MIX_NORM_INSTANCE(bfloat, "")
BLOCK_RESIDUAL_MIX_NORM_INSTANCE(float, "_f32")
#undef BLOCK_RESIDUAL_MIX_NORM_INSTANCE
#undef MIX_INLINE
