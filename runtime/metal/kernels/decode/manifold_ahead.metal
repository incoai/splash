#include "metal/abi/ManifoldAhead.h"
#include "metal/kernels/common/activation.h"

#include <metal_stdlib>

using namespace metal;

// The end of a decode sublayer's mix and its pre-norm (mhc_mix_finish and mhc_pre_norm of
// kernels/shared/manifold_hyper_connection.metal) at one width, with every load of a thread in flight at once. There a
// thread's loops have counts known only at run time, so each of its turns waits for its loads: twenty turns read the
// streams and twenty more the norm, a round trip to memory each. Here the counts are fixed and the loads stand in loops
// of their own before the arithmetic: one round trip.
//
// The bits are those of the plain kernels: the same values pass through the same chains of operations in the same
// order. What that leaves free is which thread loads a value, and which lane carries a chain on. Every value a division
// or an epsilon takes comes from the parameters, as before: a divisor known at compile time would turn the division
// into a product with its rounded reciprocal. So no kernel here compares p.mix.hidden or p.mix.iterations with a
// constant, from which the compiler would learn them.

constant constexpr uint kStreams = MHC_STREAMS;
constant constexpr uint kMixes = MHC_MIXES;
constant constexpr uint kThreads = MHC_THREADS;
constant constexpr uint kSimdgroups = kThreads / 32;
constant constexpr uint kRowPartials = MHC_MIX_ROW_PARTIALS;
constant constexpr uint kComb = 2 * kStreams;
constant constexpr uint kHidden = MHC_AHEAD_HIDDEN;
constant constexpr uint kWidth = kStreams * kHidden;
constant constexpr uint kChunks = kWidth / MHC_MIX_CHUNK;
static_assert(kChunks * MHC_MIX_CHUNK == kWidth, "whole chunks");

// `x`, which no regrouping of a sum or product crosses, as `zero` is 0 (ManifoldAheadParams::zero): Metal's default
// math orders plain sums and products by where their terms are loaded, and these kernels load ahead.
inline float mhc_pinned(float x, uint zero) { return as_type<float>(as_type<uint>(x) ^ zero); }
inline float4 mhc_pinned(float4 x, uint zero) { return as_type<float4>(as_type<uint4>(x) ^ zero); }

// The lanes of a mix's simdgroup, as mhc_mix_finish's: lane s < 2 * MHC_STREAMS takes the pre or post weight s, lane
// kSquaresLane the row's sum of squares, and lane kCombLane + i * MHC_STREAMS + j the comb matrix's row i, column j.
constant constexpr uint kSquaresLane = kComb;
constant constexpr uint kCombLane = 32 - kStreams * kStreams;
static_assert(kStreams == 4 && kCombLane == 16, "a quad holds a comb row, lanes 4 and 8 apart its column");
static_assert(kSquaresLane == kMixes - kStreams * kStreams && kRowPartials == kMixes + 1, "a row's partial sums");

// A sublayer's mix: each row's MHC_MIXES weights from its chunks' partial sums, added in chunk order, its dots over the
// RMS of all its streams, each weight on its own lane. A lane loads its forty partials, its scale and its base at once,
// straight into registers: no stage, no barrier. The group's other simdgroups have nothing to do.
inline void finish_mix_row_ahead(device const float *chunks, device const float *scale, device const float *base,
                                 device float *mixes, constant ManifoldAheadParams &ahead, uint row, uint lane,
                                 uint sg) {
  constant ManifoldHyperParams &p = ahead.mix;
  if (row >= p.rows || sg != 0) return;
  const bool comb = lane >= kCombLane;
  const uint k = comb ? kComb + lane - kCombLane : lane == kSquaresLane ? kMixes : lane;
  // The lanes past the squares' sum a partial too, which nothing reads.
  device const float *row_chunks = chunks + ulong(row) * kChunks * kRowPartials + k;
  const float gain = scale[comb ? 2 : lane < kStreams ? 0 : 1], bias = base[comb || lane < kComb ? k : 0];
  float partials[kChunks];
#pragma unroll
  for (uint c = 0; c < kChunks; ++c) partials[c] = row_chunks[c * kRowPartials];
  float m = 0.0f;
#pragma unroll
  for (uint c = 0; c < kChunks; ++c) m = mhc_pinned(m + partials[c], ahead.zero);
  const uint width = kStreams * p.hidden;
  m = mhc_pinned(m * rsqrt(simd_shuffle(m, kSquaresLane) / float(width) + p.norm_epsilon), ahead.zero);
  float v = m * gain + bias;
  device float *out = mixes + ulong(row) * kMixes;
  if (lane < kStreams) out[lane] = splash_sigmoid(v) + p.hc_epsilon;
  else if (lane < kComb) out[lane] = 2.0f * splash_sigmoid(v);
  // Each comb row's softmax plus eps, then its columns and rows in turn; the first iteration's rows are the softmax's.
  // Every lane computes, so that the quads and shuffles see all of them; the comb lanes write. Word for word
  // mhc_mix_finish's: the compiler regroups the sum of three terms below, and does so alike for the same text.
  v = exp(v - quad_max(v));
  v = v / quad_sum(v) + p.hc_epsilon;
  for (uint iteration = 0; iteration < p.iterations; ++iteration) {
    if (iteration > 0) v /= quad_sum(v) + p.hc_epsilon;
    float column = v + simd_shuffle_xor(v, kStreams);
    column += simd_shuffle_xor(column, 2 * kStreams);
    v /= column + p.hc_epsilon;
  }
  if (comb) out[k] = v;
}

// The reciprocal RMS of a row's kHidden values from its simdgroups' sums of squares, added in their order.
inline float inverse_rms(threadgroup const float *partials, constant ManifoldHyperParams &p) {
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += partials[g];
  return rsqrt(total / float(p.hidden) + p.norm_epsilon);
}

// `Count` stretches of four columns of a row, `stride` columns apart: the norm's weights and the streams summed by the
// pre weights, all loaded before the first sum. The norm's go first, since no kernel of the step has read them yet.
template <uint Count>
inline void load_columns(device const float *x, device const float *pre_weights, device const float *norm, uint stride,
                         thread float4 (&weights)[Count], thread float4 (&values)[Count]) {
#pragma unroll
  for (uint i = 0; i < Count; ++i) weights[i] = *reinterpret_cast<device const float4 *>(norm + i * stride);
  const float4 pre = *reinterpret_cast<device const float4 *>(pre_weights);
  float4 reads[Count][kStreams];
#pragma unroll
  for (uint i = 0; i < Count; ++i)
#pragma unroll
    for (uint s = 0; s < kStreams; ++s)
      reads[i][s] = *reinterpret_cast<device const float4 *>(x + s * kHidden + i * stride);
#pragma unroll
  for (uint i = 0; i < Count; ++i) {
    float4 v = 0.0f;
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) v = fma(float4(pre[s]), reads[i][s], v);
    values[i] = v;
  }
}
// Four chains of squares, on over the stretches' values.
template <uint Count> inline float4 add_squares(float4 squares, thread const float4 (&values)[Count]) {
#pragma unroll
  for (uint i = 0; i < Count; ++i) squares = fma(values[i], values[i], squares);
  return squares;
}
// The stretches' normalized values as bf16.
template <uint Count>
inline void store_columns(device bfloat *out, thread const float4 (&weights)[Count],
                          thread const float4 (&values)[Count], float inverse, uint stride, uint zero) {
#pragma unroll
  for (uint i = 0; i < Count; ++i)
    *reinterpret_cast<device bfloat4 *>(out + i * stride) = bfloat4(mhc_pinned(values[i] * inverse, zero) * weights[i]);
}

// A pre-norm adds its row's squares in kThreads chains: column d belongs to chain d % kThreads, which takes its columns
// in ascending order, and simdgroup g adds its 32 chains' sums, chain 32 g + l from lane l.
//
// A group of kThreads threads, five vectors of each stream a thread, a hundred values in registers. Lanes 8 q .. 8 q +
// 7 of simdgroup g read the columns of its chains in the q-th quarter of the row.
constant constexpr uint kQuarterBlocks = kHidden / (4 * kThreads);
static_assert(kQuarterBlocks * 4 * kThreads == kHidden, "whole quarters of the row");
inline void pre_norm_row_ahead(device const float *streams, device const float *mixes, device const float *norm,
                               device bfloat *output, constant ManifoldAheadParams &p, uint row, uint lane, uint sg,
                               threadgroup float4 *chains, threadgroup float *partials) {
  if (row >= p.mix.rows) return;
  const uint quarter = lane / 8, first = quarter * kQuarterBlocks * kThreads + sg * 32 + (lane % 8) * 4;
  float4 weights[kQuarterBlocks], values[kQuarterBlocks];
  load_columns(streams + ulong(row) * kWidth + first, mixes + ulong(row) * kMixes, norm + first, kThreads, weights,
               values);
  // A quarter's lanes carry the chains on from the lanes of the quarter before, eight down. Every lane computes in
  // every step; in step q quarter q's hold the sums of the columns so far.
  float4 squares = add_squares(float4(0.0f), values);
  squares = add_squares(simd_shuffle_xor(squares, 8), values);
  squares = add_squares(simd_shuffle_xor(squares, 24), values);
  squares = add_squares(simd_shuffle_xor(squares, 8), values);
  // Chain 32 g + l to lane l of simdgroup g, for the same simd_sum.
  if (quarter == 3) chains[sg * 8 + lane % 8] = squares;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const float sum = simd_sum(reinterpret_cast<threadgroup const float *>(chains)[sg * 32 + lane]);
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  store_columns(output + ulong(row) * kHidden + first, weights, values, inverse_rms(partials, p.mix), kThreads, p.zero);
}

// A sublayer's input: the streams summed by a mix's pre weights, then RMS normalized and scaled by the sublayer's norm,
// as bf16. A threadgroup per row. The limits on a group's threads tell the compiler how many registers a thread may
// take.
[[max_total_threads_per_threadgroup(MHC_THREADS)]] kernel void mhc_pre_norm_ahead(
    device const float *streams [[buffer(0)]], device const float *mixes [[buffer(1)]],
    device const float *norm [[buffer(2)]], device bfloat *output [[buffer(3)]],
    constant ManifoldAheadParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 chains[kThreads / 4];
  threadgroup float partials[kSimdgroups];
  pre_norm_row_ahead(streams, mixes, norm, output, p, row, lane, sg, chains, partials);
}
// Two independent threadgroups per row: the pre-norm reads the preceding sublayer's mix.
[[max_total_threads_per_threadgroup(MHC_THREADS)]] kernel void mhc_finish_pre_norm_ahead(
    device const float *chunks [[buffer(0)]], device const float *scale [[buffer(1)]],
    device const float *base [[buffer(2)]], device float *mixes [[buffer(3)]],
    device const float *streams [[buffer(4)]], device const float *previous [[buffer(5)]],
    device const float *norm [[buffer(6)]], device bfloat *output [[buffer(7)]],
    constant ManifoldAheadParams &p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 chains[kThreads / 4];
  threadgroup float partials[kSimdgroups];
  if (group.x == 0)
    finish_mix_row_ahead(chunks, scale, base, mixes, p, group.y, lane, sg);
  else
    pre_norm_row_ahead(streams, previous, norm, output, p, group.y, lane, sg, chains, partials);
}
