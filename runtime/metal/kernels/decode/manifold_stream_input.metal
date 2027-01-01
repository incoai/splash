#include "metal/abi/ManifoldHyperStreams.h"
#include "metal/abi/ManifoldStreamInput.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/params_space.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>

using namespace metal;

// Everything between two sublayers of a decode step in one dispatch, with the bits of the two separate passes:
// - mhc_post_mix_input_*: mhc_post, mhc_mix_partial, then mhc_finish_pre_norm_ahead;
// - mhc_combine_post_mix_input_*: moe_combine, then the same.
//
// The dispatch has two kinds of threadgroups, which need nothing of each other:
// - The sums, the threadgroups of the pass before: each adds the sublayer's
//   output to its chunk of the streams and forms its partial sums of the next
//   mix. Then it arrives at its row tile's count, and the last one there ends
//   the mix of the tile's rows from all the partial sums.
// - The inputs, a few more threadgroups for each row: each computes its columns
//   of the row's four new streams once more, from the same old ones, and leaves
//   their sum by the pre weights of the mix before. Then it arrives at the
//   row's count, and the last one there norms the row's sum into the next
//   sublayer's input.
// A threadgroup may start only after others ended, so none waits for another: what is left to do falls to the last to
// arrive (common/split_reduce.h), which also returns the count to zero.
//
// The arithmetic is that of the kernels replaced, word for word, in the order the GPU gives theirs (`pinned`). What
// differs is which thread runs a chain, and that a new stream's values reach the input's sum from the registers that
// stored them, `pinned` as if they were loaded.
namespace stream_input {

constant constexpr uint kStreams = MHC_STREAMS;
constant constexpr uint kMixes = MHC_MIXES;
constant constexpr uint kRowPartials = MHC_MIX_ROW_PARTIALS;
constant constexpr uint kChunk = MHC_MIX_CHUNK;
constant constexpr uint kComb = 2 * kStreams;
constant constexpr uint kRoutes = MHC_STREAM_ROUTES;
constant constexpr uint kHidden = MHC_AHEAD_HIDDEN;
constant constexpr uint kWidth = kStreams * kHidden;
// The chunks of a stream, and those of a row.
constant constexpr uint kStreamChunks = kHidden / kChunk;
constant constexpr uint kChunks = kStreams * kStreamChunks;
static_assert(kStreamChunks * kChunk == kHidden, "whole chunks");
// A chunk's vectors of four values, and those of a lane.
constant constexpr uint kVectors = kChunk / 4;
constant constexpr uint kSteps = kVectors / 32;
// The mix's rows a simdgroup sums, as many as mhc_mix_partial's.
constant constexpr uint kSimdgroupMixes = kMixes / (MHC_THREADS / 32);
static_assert(kSimdgroupMixes * (MHC_THREADS / 32) == kMixes, "the simdgroups take the mixes evenly");
static_assert(kSteps * 128 == kChunk, "a lane takes four columns a step");

// `x`, which no regrouping of a sum or product crosses, as `zero` is 0 (ManifoldAheadParams::zero): Metal's default
// math orders plain sums and products by where their terms are loaded, and these kernels load ahead.
inline float pinned(float x, uint zero) { return as_type<float>(as_type<uint>(x) ^ zero); }
inline float4 pinned(float4 x, uint zero) { return as_type<float4>(as_type<uint4>(x) ^ zero); }

// Values of a bf16 vector, and the values of `v` rounded to bf16, one by one as the scalar kernels convert them.
inline float4 widened(bfloat4 b) { return float4(float(b.x), float(b.y), float(b.z), float(b.w)); }
inline float4 rounded(float4 v, uint zero) {
  const bfloat4 b = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
  return widened(as_type<bfloat4>(as_type<ushort4>(b) ^ ushort(zero)));
}

// The four parts of a lane's sum in the order the GPU adds mhc_mix_partial's
// (kernels/decode/manifold_hyper_streams.metal).
inline float pinned_sum(float4 d, uint zero) {
  const float4 part = pinned(d, zero);
  return pinned(pinned(part.x + part.y, zero) + part.z, zero) + part.w;
}

// Four old values of each stream from value `d` of row `row` on.
struct Residual {
  float4 streams[kStreams];
};
inline Residual load_residual(device const float *streams, uint row, uint d) {
  Residual residual;
  device const float *x = streams + ulong(row) * kWidth + d;
#pragma unroll
  for (uint i = 0; i < kStreams; ++i) residual.streams[i] = *reinterpret_cast<device const float4 *>(x + i * kHidden);
  return residual;
}
// A row's weights of one stream after a sublayer: its post weight and its column of the comb matrix.
struct PostWeights {
  float post, comb[kStreams];
};
inline PostWeights load_post(device const float *mixes, uint row, uint stream) {
  PostWeights weights;
  device const float *m = mixes + ulong(row) * kMixes;
  weights.post = m[kStreams + stream];
#pragma unroll
  for (uint i = 0; i < kStreams; ++i) weights.comb[i] = m[kComb + i * kStreams + stream];
  return weights;
}
// That stream's four new values, as mhc_post computes each: the sublayer's output `b` by the post weight, then each old
// stream by its comb weight.
inline float4 posted(float4 b, thread const PostWeights &weights, thread const Residual &residual) {
  float4 v = weights.post * b;
#pragma unroll
  for (uint i = 0; i < kStreams; ++i) v = fma(float4(weights.comb[i]), residual.streams[i], v);
  return v;
}

// A sublayer's output, and what a thread loads for four values of it. An attention's are its projection's.
struct Attention {
  device const bfloat *branch;
};
struct AttentionLoads {
  bfloat4 output;
};
inline AttentionLoads load_output(Attention from, uint row, uint d) {
  return {*reinterpret_cast<device const bfloat4 *>(from.branch + ulong(row) * kHidden + d)};
}
inline float4 output_of(Attention, thread const AttentionLoads &loads, uint, uint) { return widened(loads.output); }

// The experts' are the combined ones of the row's routes: each one's grouped row and weight, and the residual they are
// added to.
struct Experts {
  device const bfloat *output;
  device const uint *route_rows;
  device const float *routing_weights;
  device const bfloat *residual;
};
struct ExpertsLoads {
  uint grouped[kRoutes];
  float weight[kRoutes];
  bfloat4 own;
};
inline ExpertsLoads load_output(Experts from, uint row, uint d) {
  ExpertsLoads loads;
  const ulong route = ulong(row) * kRoutes;
#pragma unroll
  for (uint slot = 0; slot < kRoutes; ++slot) loads.grouped[slot] = from.route_rows[route + slot];
#pragma unroll
  for (uint slot = 0; slot < kRoutes; ++slot) loads.weight[slot] = from.routing_weights[route + slot];
  loads.own = *reinterpret_cast<device const bfloat4 *>(from.residual + ulong(row) * kHidden + d);
  return loads;
}
// Four values of a row's combined output from value `d` on, rounded to bf16, as moe_combine computes each: its residual
// plus each route's output times its weight, in route order, but for the routes a verified grouping left out. The
// routes' values are all loaded before the first is added.
inline float4 output_of(Experts from, thread const ExpertsLoads &loads, uint d, uint zero) {
  bfloat4 expert[kRoutes];
#pragma unroll
  for (uint slot = 0; slot < kRoutes; ++slot) {
    const ulong row = loads.grouped[slot] == ~0u ? 0u : loads.grouped[slot];
    expert[slot] = *reinterpret_cast<device const bfloat4 *>(from.output + row * kHidden + d);
  }
  float4 value = widened(loads.own);
#pragma unroll
  for (uint slot = 0; slot < kRoutes; ++slot) {
    if (loads.grouped[slot] == ~0u) continue;
    value = pinned(value + loads.weight[slot] * widened(expert[slot]), zero);
  }
  return rounded(value, zero);
}

// The sums, by rows of a threadgroup and the parts of the mix's rows that share a chunk, as mhc_init_mix's: its place
// in the grid is its row tile, its chunk of a stream, and the streams of each part in turn.
struct Place {
  uint first; // its first row
  uint rows;  // the step's rows it holds
  uint stream, part;
  uint d;     // its chunk's first value of the stream
  uint begin; // and that value's column of the mix, all streams in turn
  uint chunk; // the chunk's place among a row's
};
template <uint Rows> inline Place place(uint3 group, uint rows) {
  Place at;
  at.first = group.x * Rows;
  at.rows = min(Rows, rows - at.first);
  at.stream = group.z % kStreams;
  at.part = group.z / kStreams;
  at.d = group.y * kChunk;
  at.begin = at.stream * kHidden + at.d;
  at.chunk = at.stream * kStreamChunks + group.y;
  return at;
}

// The threads of a threadgroup, and the vectors of its rows' chunks that one of them computes.
constexpr uint group_threads(uint parts) { return MHC_THREADS / parts; }
constexpr uint mix_items(uint rows, uint parts) { return rows * kVectors / group_threads(parts); }
// Item `item` of thread `tid`: its vector among the threadgroup's, the row it reads (of rows past the step's its last
// one, whose values nothing keeps) and its first value of a stream.
struct Item {
  uint vector, row, d;
};
template <uint Rows, uint Parts> inline Item item_of(thread const Place &at, uint tid, uint item) {
  static_assert(mix_items(Rows, Parts) * group_threads(Parts) == Rows * kVectors, "every thread computes vectors");
  const uint vector = tid + item * group_threads(Parts);
  return {vector, at.first + min(vector / kVectors, at.rows - 1), at.d + vector % kVectors * 4};
}

// A lane's columns of its simdgroup's rows of the projection, all in flight.
inline void load_projection(device const float *fn, thread const Place &at, uint mix, uint lane,
                            thread float4 (&w)[kSimdgroupMixes][kSteps]) {
#pragma unroll
  for (uint k = 0; k < kSimdgroupMixes; ++k)
#pragma unroll
    for (uint step = 0; step < kSteps; ++step)
      w[k][step] =
          *reinterpret_cast<device const float4 *>(fn + ulong(mix + k) * kWidth + at.begin + step * 128 + lane * 4);
}

// A vector of a chunk's new values, where the threadgroup's simdgroups read it and in part 0 where the next passes do.
inline void keep(float4 v, uint vector, thread const Place &at, threadgroup float4 *staged, device float *next) {
  staged[vector] = v;
  const uint r = vector / kVectors;
  if (at.part == 0 && r < at.rows)
    *reinterpret_cast<device float4 *>(next + ulong(at.first + r) * kWidth + at.begin + vector % kVectors * 4) = v;
}

// The partial sums of a simdgroup's mixes, `mix` on, over the staged chunk of each row, and in part 0 simdgroup r's sum
// of row r's squares: the chains and the sums of mhc_mix_partial.
template <uint Rows>
inline void sum_partials(threadgroup const float4 *staged, thread const float4 (&w)[kSimdgroupMixes][kSteps],
                         device coherent(device) float *chunks, thread const Place &at, uint mix, uint lane, uint sg,
                         uint zero) {
  const uint squared = at.part == 0 ? sg : Rows; // the row whose squares it sums, if any
  float4 dots[Rows][kSimdgroupMixes];
  float4 squares = 0.0f;
#pragma unroll
  for (uint r = 0; r < Rows; ++r)
#pragma unroll
    for (uint k = 0; k < kSimdgroupMixes; ++k) dots[r][k] = 0.0f;
#pragma unroll
  for (uint step = 0; step < kSteps; ++step) {
    float4 x[Rows];
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
      x[r] = staged[r * kVectors + step * 32 + lane];
      if (r == squared) squares = fma(x[r], x[r], squares);
    }
#pragma unroll
    for (uint k = 0; k < kSimdgroupMixes; ++k)
#pragma unroll
      for (uint r = 0; r < Rows; ++r) dots[r][k] = fma(x[r], w[k][step], dots[r][k]);
  }
  device coherent(device) float *row_chunks = chunks + (ulong(at.first) * kChunks + at.chunk) * kRowPartials;
  const ulong stride = ulong(kChunks) * kRowPartials;
#pragma unroll
  for (uint r = 0; r < Rows; ++r)
#pragma unroll
    for (uint k = 0; k < kSimdgroupMixes; ++k) {
      const float sum = simd_sum(pinned_sum(dots[r][k], zero));
      if (lane == 0 && r < at.rows) row_chunks[ulong(r) * stride + mix + k] = sum;
    }
  if (squared >= at.rows) return;
  const float sum = simd_sum(pinned_sum(squares, zero));
  if (lane == 0) row_chunks[ulong(squared) * stride + kMixes] = sum;
}

// The lanes of a mix's simdgroup, as mhc_mix_finish's: lane s < 2 * MHC_STREAMS takes the pre or post weight s, lane
// kSquaresLane the row's sum of squares, and lane kCombLane + i * MHC_STREAMS + j the comb matrix's row i, column j.
constant constexpr uint kSquaresLane = kComb;
constant constexpr uint kCombLane = 32 - kStreams * kStreams;
static_assert(kStreams == 4 && kCombLane == 16, "a quad holds a comb row, lanes 4 and 8 apart its column");
static_assert(kSquaresLane == kMixes - kStreams * kStreams && kRowPartials == kMixes + 1, "a row's partial sums");

// What a lane of a mix's end needs of the mix's weights. No kernel of the step has read them, so every threadgroup that
// may come last loads them with its first loads.
struct MixEnd {
  float gain, bias;
};
inline MixEnd load_mix_end(device const float *scale, device const float *base, uint lane) {
  const bool comb = lane >= kCombLane;
  const uint k = comb ? kComb + lane - kCombLane : lane == kSquaresLane ? kMixes : lane;
  return {scale[comb ? 2 : lane < kStreams ? 0 : 1], base[comb || lane < kComb ? k : 0]};
}

// A sublayer's mix, as finish_mix_row_ahead of kernels/decode/manifold_ahead.metal has it: row `row`'s MHC_MIXES
// weights from its chunks' partial sums, added in chunk order, its dots over the RMS of all its streams, each weight on
// its own lane, which loads its forty partials at once.
inline void end_mix(device coherent(device) const float *chunks, MixEnd weights, device float *mixes,
                    PARAMS_SPACE ManifoldAheadParams &ahead, uint row, uint lane) {
  PARAMS_SPACE ManifoldHyperParams &p = ahead.mix;
  const bool comb = lane >= kCombLane;
  const uint k = comb ? kComb + lane - kCombLane : lane == kSquaresLane ? kMixes : lane;
  // The lanes past the squares' sum a partial too, which nothing reads.
  device coherent(device) const float *row_chunks = chunks + ulong(row) * kChunks * kRowPartials + k;
  const float gain = weights.gain, bias = weights.bias;
  float partials[kChunks];
#pragma unroll
  for (uint c = 0; c < kChunks; ++c) partials[c] = row_chunks[c * kRowPartials];
  float m = 0.0f;
#pragma unroll
  for (uint c = 0; c < kChunks; ++c) m = pinned(m + partials[c], ahead.zero);
  const uint width = kStreams * p.hidden;
  m = pinned(m * rsqrt(simd_shuffle(m, kSquaresLane) / float(width) + p.norm_epsilon), ahead.zero);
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

// The inputs' threadgroups of a row, each thread four of its columns, and the row's four vectors of columns: a vector's
// sum, then its weights of the norm.
constexpr uint input_groups(uint parts) { return kHidden / 4 / group_threads(parts); }
inline device coherent(device) float4 *input_at(device coherent(device) float *inputs, uint row, uint column) {
  return reinterpret_cast<device coherent(device) float4 *>(inputs + ulong(row) * MHC_INPUT_ROW_VALUES + column * 2);
}

// Four columns of a row's next input before its norm, from column `d` on: the new streams, as the sums' threadgroups
// compute them, by the pre weights of the mix before. The norm's weights go along, which no kernel of the step has read
// yet: the last of the row's threadgroups then reads this buffer alone.
template <class Source>
inline void start_input(Source source, device const float *streams, device const float *mixes, device const float *norm,
                        device coherent(device) float *inputs, uint row, uint d, uint zero) {
  const float4 weights = *reinterpret_cast<device const float4 *>(norm + d);
  const auto loads = load_output(source, row, d);
  const Residual residual = load_residual(streams, row, d);
  const float4 pre = *reinterpret_cast<device const float4 *>(mixes + ulong(row) * kMixes);
  PostWeights post[kStreams];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) post[s] = load_post(mixes, row, s);
  const float4 output = output_of(source, loads, d, zero);
  float4 reads[kStreams];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) reads[s] = pinned(posted(output, post[s], residual), zero);
  float4 v = 0.0f;
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) v = fma(float4(pre[s]), reads[s], v);
  device coherent(device) float4 *out = input_at(inputs, row, d);
  out[0] = v;
  out[1] = weights;
}

// A pre-norm adds its row's squares in MHC_THREADS chains: column d belongs to
// chain d % MHC_THREADS, which takes its columns in ascending order, and sum g
// of kSums adds 32 chains, chain 32 g + l from lane l
// (kernels/decode/manifold_ahead.metal).
constant constexpr uint kSums = MHC_THREADS / 32;
constant constexpr uint kQuarterBlocks = kHidden / (4 * MHC_THREADS);
static_assert(kQuarterBlocks * 4 * MHC_THREADS == kHidden, "whole quarters of the row");

// The reciprocal RMS of a row's kHidden values from its simdgroups' sums of squares, added in their order.
inline float inverse_rms(threadgroup const float *partials, PARAMS_SPACE ManifoldHyperParams &p) {
  float total = 0.0f;
  for (uint g = 0; g < kSums; ++g) total += partials[g];
  return rsqrt(total / float(p.hidden) + p.norm_epsilon);
}
// Four chains of squares, on over the stretches' values.
inline float4 add_squares(float4 squares, thread const float4 (&values)[kQuarterBlocks]) {
#pragma unroll
  for (uint i = 0; i < kQuarterBlocks; ++i) squares = fma(values[i], values[i], squares);
  return squares;
}
// The stretches' normalized values as bf16.
inline void store_columns(device bfloat *out, thread const float4 (&weights)[kQuarterBlocks],
                          thread const float4 (&values)[kQuarterBlocks], float inverse, uint stride, uint zero) {
#pragma unroll
  for (uint i = 0; i < kQuarterBlocks; ++i)
    *reinterpret_cast<device bfloat4 *>(out + i * stride) = bfloat4(pinned(values[i] * inverse, zero) * weights[i]);
}

// A row's next input from its values before the norm, as pre_norm_row_ahead has it, by the last threadgroup of the
// row's inputs. Simdgroup g takes the chains of sums g, g + Simdgroups, ... below kSums, and of each its lanes 8 q .. 8
// q + 7 the columns in the q-th quarter of the row.
template <uint Simdgroups>
inline void end_input(device coherent(device) float *inputs, device bfloat *output, PARAMS_SPACE ManifoldAheadParams &p,
                      uint row, uint lane, uint sg, threadgroup float4 *chains, threadgroup float *partials) {
  constexpr uint kSets = kSums / Simdgroups;
  static_assert(kSets * Simdgroups == kSums, "the simdgroups take the sums evenly");
  const uint quarter = lane / 8, first = quarter * kQuarterBlocks * MHC_THREADS + sg * 32 + (lane % 8) * 4;
  float4 weights[kSets][kQuarterBlocks], values[kSets][kQuarterBlocks];
#pragma unroll
  for (uint set = 0; set < kSets; ++set)
#pragma unroll
    for (uint i = 0; i < kQuarterBlocks; ++i) {
      device coherent(device) const float4 *from =
          input_at(inputs, row, first + set * Simdgroups * 32 + i * MHC_THREADS);
      values[set][i] = from[0];
      weights[set][i] = from[1];
    }
#pragma unroll
  for (uint set = 0; set < kSets; ++set) {
    // A quarter's lanes carry the chains on from the lanes of the quarter before, eight down. Every lane computes in
    // every step; in step q quarter q's hold the sums of the columns so far.
    float4 squares = add_squares(float4(0.0f), values[set]);
    squares = add_squares(simd_shuffle_xor(squares, 8), values[set]);
    squares = add_squares(simd_shuffle_xor(squares, 24), values[set]);
    squares = add_squares(simd_shuffle_xor(squares, 8), values[set]);
    // Chain 32 g + l to lane l of the simdgroup, for the same simd_sum.
    if (quarter == 3) chains[(sg + set * Simdgroups) * 8 + lane % 8] = squares;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint set = 0; set < kSets; ++set) {
    const uint g = sg + set * Simdgroups;
    const float sum = simd_sum(reinterpret_cast<threadgroup const float *>(chains)[g * 32 + lane]);
    if (lane == 0) partials[g] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = inverse_rms(partials, p.mix);
#pragma unroll
  for (uint set = 0; set < kSets; ++set)
    store_columns(output + ulong(row) * kHidden + first + set * Simdgroups * 32, weights[set], values[set], inverse,
                  MHC_THREADS, p.zero);
}

// The buffers of a pass, but for the sublayer's output.
struct Buffers {
  device const float *streams, *mixes, *fn;
  device float *next;
  device coherent(device) float *chunks;
  device const float *scale, *base;
  device float *next_mixes;
  device const float *norm;
  device bfloat *output;
  device coherent(device) float *inputs;
  device atomic_uint *counts;
};
// The threadgroup memory of either kind of threadgroup.
template <uint Rows> struct Stage {
  float4 chunk[Rows * kVectors];
  float4 chains[MHC_THREADS / 4];
  float partials[kSums];
  uint arrival;
};

template <uint Rows, uint Parts, class Source>
inline void sum(Source source, Buffers b, PARAMS_SPACE ManifoldAheadParams &p, uint3 group, uint tid, uint lane,
                uint sg,
                threadgroup Stage<Rows> &stage) {
  constexpr uint kItems = mix_items(Rows, Parts);
  const Place at = place<Rows>(group, p.mix.rows);
  const uint mix = at.part * (kMixes / Parts) + sg * kSimdgroupMixes;
  const MixEnd end = load_mix_end(b.scale, b.base, lane);
  Residual residual[kItems];
  PostWeights weights[kItems];
  decltype(load_output(source, 0, 0)) loads[kItems];
  float4 w[kSimdgroupMixes][kSteps];
#pragma unroll
  for (uint i = 0; i < kItems; ++i) {
    const Item item = item_of<Rows, Parts>(at, tid, i);
    loads[i] = load_output(source, item.row, item.d);
    residual[i] = load_residual(b.streams, item.row, item.d);
    weights[i] = load_post(b.mixes, item.row, at.stream);
  }
  if (kItems == 1) load_projection(b.fn, at, mix, lane, w);
#pragma unroll
  for (uint i = 0; i < kItems; ++i) {
    const Item item = item_of<Rows, Parts>(at, tid, i);
    keep(posted(output_of(source, loads[i], item.d, p.zero), weights[i], residual[i]), item.vector, at, stage.chunk,
         b.next);
  }
  if (kItems != 1) load_projection(b.fn, at, mix, lane, w);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum_partials<Rows>(stage.chunk, w, b.chunks, at, mix, lane, sg, p.zero);
  device atomic_uint *count = b.counts + (MHC_INPUT_ROWS + group.x) * MHC_INPUT_COUNT_WORDS;
  if (!split_arrive_last(count, kChunks * Parts, tid, &stage.arrival)) return;
  split_release(count, tid);
  if (sg < at.rows) end_mix(b.chunks, end, b.next_mixes, p, at.first + sg, lane);
}

template <uint Rows, uint Parts, class Source>
inline void input(Source source, Buffers b, PARAMS_SPACE ManifoldAheadParams &p, uint index, uint tid, uint lane,
                  uint sg,
                  threadgroup Stage<Rows> &stage) {
  constexpr uint kGroups = input_groups(Parts);
  const uint row = index / kGroups;
  if (row >= p.mix.rows) return;
  start_input(source, b.streams, b.mixes, b.norm, b.inputs, row, (index % kGroups * group_threads(Parts) + tid) * 4,
              p.zero);
  device atomic_uint *count = b.counts + row * MHC_INPUT_COUNT_WORDS;
  if (!split_arrive_last(count, kGroups, tid, &stage.arrival)) return;
  split_release(count, tid);
  end_input<group_threads(Parts) / 32>(b.inputs, b.output, p, row, lane, sg, stage.chains, stage.partials);
}

// A pass's grid: the row tiles, the chunks of a stream, then the streams of each part, which are the sums, and past
// those as many layers as the inputs take, which start behind the sums: these have the longer way.
template <uint Rows, uint Parts, class Source>
inline void pass(Source source, Buffers b, PARAMS_SPACE ManifoldAheadParams &p, uint3 group, uint tid, uint lane,
                 uint sg,
                 threadgroup Stage<Rows> &stage) {
  constexpr uint kLayers = kStreams * Parts;
  if (group.z < kLayers) {
    sum<Rows, Parts>(source, b, p, group, tid, lane, sg, stage);
  } else {
    const uint tiles = (p.mix.rows + Rows - 1) / Rows;
    input<Rows, Parts>(source, b, p, ((group.z - kLayers) * kStreamChunks + group.y) * tiles + group.x, tid, lane, sg,
                       stage);
  }
}

} // namespace stream_input

#ifndef FIXED_SHAPES
// By the rows of a threadgroup and the parts of a chunk, as the passes they replace (ops::ManifoldHyperConnection's
// mixTile). The limit on a group's threads tells the compiler how many registers a thread may take.
#define MHC_INPUT_ARGUMENTS(First)                                                                                     \
  constant ManifoldAheadParams &p [[buffer(First)]], uint3 group [[threadgroup_position_in_grid]],                     \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                               \
      uint sg [[simdgroup_index_in_threadgroup]]
#define MHC_POST_MIX_INPUT(Rows, Parts)                                                                                \
  [[max_total_threads_per_threadgroup(MHC_THREADS / Parts)]] kernel void mhc_post_mix_input_r##Rows##_p##Parts(        \
      device const float *streams [[buffer(0)]], device const bfloat *branch [[buffer(1)]],                            \
      device const float *mixes [[buffer(2)]], device const float *fn [[buffer(3)]], device float *next [[buffer(4)]], \
      device coherent(device) float *chunks [[buffer(5)]], device const float *scale [[buffer(6)]],                    \
      device const float *base [[buffer(7)]], device float *next_mixes [[buffer(8)]],                                  \
      device const float *norm [[buffer(9)]], device bfloat *output [[buffer(10)]],                                    \
      device coherent(device) float *inputs [[buffer(11)]], device atomic_uint *counts [[buffer(12)]],                 \
      MHC_INPUT_ARGUMENTS(13)) {                                                                                       \
    threadgroup stream_input::Stage<Rows> stage;                                                                       \
    stream_input::pass<Rows, Parts>(stream_input::Attention{branch},                                                   \
                                    stream_input::Buffers{streams, mixes, fn, next, chunks, scale, base, next_mixes,   \
                                                          norm, output, inputs, counts},                               \
                                    p, group, tid, lane, sg, stage);                                                   \
  }
#define MHC_COMBINE_POST_MIX_INPUT(Rows, Parts)                                                                        \
  [[max_total_threads_per_threadgroup(MHC_THREADS / Parts)]] kernel void                                               \
      mhc_combine_post_mix_input_r##Rows##_p##Parts(                                                                   \
          device const float *streams [[buffer(0)]], device const bfloat *expert_output [[buffer(1)]],                 \
          device const uint *route_rows [[buffer(2)]], device const float *routing_weights [[buffer(3)]],              \
          device const bfloat *combine_residual [[buffer(4)]], device const float *mixes [[buffer(5)]],                \
          device const float *fn [[buffer(6)]], device float *next [[buffer(7)]],                                      \
          device coherent(device) float *chunks [[buffer(8)]], device const float *scale [[buffer(9)]],                \
          device const float *base [[buffer(10)]], device float *next_mixes [[buffer(11)]],                            \
          device const float *norm [[buffer(12)]], device bfloat *output [[buffer(13)]],                               \
          device coherent(device) float *inputs [[buffer(14)]], device atomic_uint *counts [[buffer(15)]],             \
          MHC_INPUT_ARGUMENTS(16)) {                                                                                   \
    threadgroup stream_input::Stage<Rows> stage;                                                                       \
    stream_input::pass<Rows, Parts>(                                                                                   \
        stream_input::Experts{expert_output, route_rows, routing_weights, combine_residual},                           \
        stream_input::Buffers{streams, mixes, fn, next, chunks, scale, base, next_mixes, norm, output, inputs, counts},\
        p, group, tid, lane, sg, stage);                                                                               \
  }
#define MHC_INPUT_KERNELS(Rows, Parts)                                                                                 \
  MHC_POST_MIX_INPUT(Rows, Parts)                                                                                      \
  MHC_COMBINE_POST_MIX_INPUT(Rows, Parts)
MHC_INPUT_KERNELS(1, 2)
MHC_INPUT_KERNELS(2, 2)
MHC_INPUT_KERNELS(4, 1)
#undef MHC_INPUT_KERNELS
#undef MHC_COMBINE_POST_MIX_INPUT
#undef MHC_POST_MIX_INPUT
#undef MHC_INPUT_ARGUMENTS
#endif
