#include "metal/abi/ManifoldHyperConnection.h"
#include "metal/abi/ManifoldHyperStreams.h"

#include <metal_stdlib>

using namespace metal;

// The passes over DeepSeek-V4.1's residual streams between two sublayers of a
// decode step in one dispatch, with the bits of the separate kernels:
// - mhc_init_mix_*: mhc_init, then mhc_mix_partial of the first mix;
// - mhc_combine_post: moe_combine, then mhc_post, where the next mix has to
//   wait (an Engram layer's gate, the last layer).
// The new streams go to a buffer of their own, `next`: a chunk of the mix's columns is MHC_MIX_CHUNK values of one
// stream, whose new values need the old ones of all four, so that in place one threadgroup would have to take the four
// streams' chunks, and 10 threadgroups read the projection's 2 MB.
//
// A mix's threadgroup takes one chunk of Rows rows and, of the Parts that share the chunk, its part of the mix's rows:
// 40 chunks of two parts are one threadgroup a core of 80. Its threads compute the chunk's new values, four each, into
// threadgroup memory, part 0 also into `next`; then each simdgroup sums its rows of the mix over them as
// mhc_mix_partial's does, lane l columns 4 l to 4 l + 3 of each 128 in ascending order. Every load of a stretch is
// issued before its first use, and where a thread computes one vector alone the projection's columns are too, so that
// they travel meanwhile.

constant constexpr uint kStreams = MHC_STREAMS;
constant constexpr uint kMixes = MHC_MIXES;
constant constexpr uint kRowPartials = MHC_MIX_ROW_PARTIALS;
constant constexpr uint kChunk = MHC_MIX_CHUNK;
constant constexpr uint kComb = 2 * kStreams;
constant constexpr uint kRoutes = MHC_STREAM_ROUTES;
// A chunk's vectors of four values, and those of a lane.
constant constexpr uint kVectors = kChunk / 4;
constant constexpr uint kSteps = kVectors / 32;
// The mix's rows a simdgroup sums, as many as mhc_mix_partial's.
constant constexpr uint kSimdgroupMixes = kMixes / (MHC_THREADS / 32);
static_assert(kSimdgroupMixes * (MHC_THREADS / 32) == kMixes, "the simdgroups take the mixes evenly");
static_assert(kSteps * 128 == kChunk, "a lane takes four columns a step");

// `x`, which no regrouping of a sum or product crosses, as `zero` is 0 (ManifoldHyperStreamParams::zero): Metal's
// default math orders plain sums by where their terms are loaded, and these kernels load ahead.
inline float pinned(float x, uint zero) { return as_type<float>(as_type<uint>(x) ^ zero); }
inline float4 pinned(float4 x, uint zero) { return as_type<float4>(as_type<uint4>(x) ^ zero); }

// Values of a bf16 vector, and the values of `v` rounded to bf16, one by one as the scalar kernels convert them.
inline float4 widened(bfloat4 b) { return float4(float(b.x), float(b.y), float(b.z), float(b.w)); }
inline float4 rounded(float4 v, uint zero) {
  const bfloat4 b = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
  return widened(as_type<bfloat4>(as_type<ushort4>(b) ^ ushort(zero)));
}

// The four parts of a lane's sum, in the order the GPU gives mhc_mix_partial's (x + y) + (z + w): ((x + y) + z) + w,
// each step pinned, as its compiler orders the same words in another way in another kernel. On an M5 Ultra 255 mixes
// have the same bits.
inline float dot_sum(float4 d, uint zero) {
  const float4 part = pinned(d, zero);
  return pinned(pinned(part.x + part.y, zero) + part.z, zero) + part.w;
}

// Where a mix's threadgroup lies: its grid is groups of Rows rows, chunks of a stream, and the streams of each part in
// turn.
struct Place {
  uint first;  // its first row
  uint rows;   // the step's rows it holds, 0 past them
  uint stream, part;
  uint d;      // its chunk's first value of the stream
  uint begin;  // and that value's column of the mix, all streams in turn
  uint chunk;  // the chunk's place among a row's
  uint chunks; // a row's chunks
  ulong width; // a row's columns
};
template <uint Rows>
inline Place place(uint3 group, constant ManifoldHyperStreamParams &p) {
  Place at;
  at.first = group.x * Rows;
  at.rows = at.first < p.rows ? min(Rows, p.rows - at.first) : 0;
  at.stream = group.z % kStreams;
  at.part = group.z / kStreams;
  at.d = group.y * kChunk;
  at.begin = at.stream * p.hidden + at.d;
  at.chunk = at.stream * (p.hidden / kChunk) + group.y;
  at.chunks = kStreams * (p.hidden / kChunk);
  at.width = ulong(kStreams) * p.hidden;
  return at;
}

// The threads of a mix's threadgroup, and the vectors of its rows' chunks that one of them computes.
constexpr uint mix_threads(uint parts) { return MHC_THREADS / parts; }
constexpr uint mix_items(uint rows, uint parts) {
  return rows * kVectors > mix_threads(parts) ? rows * kVectors / mix_threads(parts) : 1;
}
// Whether a tile has threads that compute no vector, which only sum.
constexpr bool mix_idles(uint rows, uint parts) { return rows * kVectors < mix_threads(parts); }
// Item `item` of thread `tid`: its vector among the threadgroup's, the row it reads (of rows past the step's its last
// one, whose values nothing keeps) and its first value of a stream.
struct Item {
  uint vector, row, d;
};
template <uint Rows, uint Parts>
inline Item item_of(thread const Place &at, uint tid, uint item) {
  const uint vector = tid + item * mix_threads(Parts), wrapped = vector % (Rows * kVectors);
  return {vector, at.first + min(wrapped / kVectors, at.rows - 1), at.d + wrapped % kVectors * 4};
}

// Four old values of each stream from value `d` of row `row` on.
struct Residual {
  float4 streams[kStreams];
};
inline Residual load_residual(device const float *streams, uint row, uint d, ulong width, uint hidden) {
  Residual residual;
  device const float *x = streams + ulong(row) * width + d;
  for (uint i = 0; i < kStreams; ++i) residual.streams[i] = *reinterpret_cast<device const float4 *>(x + i * hidden);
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
  for (uint i = 0; i < kStreams; ++i) weights.comb[i] = m[kComb + i * kStreams + stream];
  return weights;
}
// That stream's four new values, as mhc_post computes each: the sublayer's output `b` by the post weight, then each old
// stream by its comb weight.
inline float4 posted(float4 b, thread const PostWeights &weights, thread const Residual &residual) {
  float4 v = weights.post * b;
  for (uint i = 0; i < kStreams; ++i) v = fma(float4(weights.comb[i]), residual.streams[i], v);
  return v;
}

// A row's routes: each one's grouped row and weight.
struct Routes {
  uint grouped[kRoutes];
  float weight[kRoutes];
};
inline Routes load_routes(device const uint *route_rows, device const float *routing_weights, uint row) {
  Routes routes;
  const ulong route = ulong(row) * kRoutes;
  for (uint slot = 0; slot < kRoutes; ++slot) routes.grouped[slot] = route_rows[route + slot];
  for (uint slot = 0; slot < kRoutes; ++slot) routes.weight[slot] = routing_weights[route + slot];
  return routes;
}
// Four values of a row's combined output from value `d` on, rounded to bf16, as moe_combine computes each: its residual
// plus each route's output times its weight, in route order, but for the routes a verified grouping left out. The
// routes' values are all loaded before the first is added.
inline float4 combined(device const bfloat *expert_output, bfloat4 residual, thread const Routes &routes, ulong hidden,
                       uint d, uint zero) {
  bfloat4 expert[kRoutes];
  for (uint slot = 0; slot < kRoutes; ++slot) {
    const ulong from = routes.grouped[slot] == ~0u ? 0u : routes.grouped[slot];
    expert[slot] = *reinterpret_cast<device const bfloat4 *>(expert_output + from * hidden + d);
  }
  float4 value = widened(residual);
  for (uint slot = 0; slot < kRoutes; ++slot) {
    if (routes.grouped[slot] == ~0u) continue;
    value = pinned(value + routes.weight[slot] * widened(expert[slot]), zero);
  }
  return rounded(value, zero);
}

// A lane's columns of its simdgroup's rows of the projection, all in flight.
inline void load_projection(device const float *fn, thread const Place &at, uint mix, uint lane,
                            thread float4 (&w)[kSimdgroupMixes][kSteps]) {
  for (uint k = 0; k < kSimdgroupMixes; ++k)
    for (uint step = 0; step < kSteps; ++step)
      w[k][step] =
          *reinterpret_cast<device const float4 *>(fn + ulong(mix + k) * at.width + at.begin + step * 128 + lane * 4);
}

// A vector of a chunk's new values, where the threadgroup's simdgroups read it and in part 0 where the next passes do.
inline void keep(float4 v, uint vector, thread const Place &at, threadgroup float4 *staged, device float *next) {
  staged[vector] = v;
  const uint r = vector / kVectors;
  if (at.part == 0 && r < at.rows)
    *reinterpret_cast<device float4 *>(next + ulong(at.first + r) * at.width + at.begin + vector % kVectors * 4) = v;
}

// The partial sums of a simdgroup's mixes, `mix` on, over the staged chunk of each row, and in part 0 simdgroup r's sum
// of row r's squares: the chains and the sums of mhc_mix_partial.
template <uint Rows>
inline void sum_partials(threadgroup const float4 *staged, thread const float4 (&w)[kSimdgroupMixes][kSteps],
                         device float *chunks, thread const Place &at, uint mix, uint lane, uint sg, uint zero) {
  const uint squared = at.part == 0 ? sg : Rows;  // the row whose squares it sums, if any
  float4 dots[Rows][kSimdgroupMixes];
  float4 squares = 0.0f;
  for (uint r = 0; r < Rows; ++r)
    for (uint k = 0; k < kSimdgroupMixes; ++k) dots[r][k] = 0.0f;
  for (uint step = 0; step < kSteps; ++step) {
    float4 x[Rows];
    for (uint r = 0; r < Rows; ++r) {
      x[r] = staged[r * kVectors + step * 32 + lane];
      if (r == squared) squares = fma(x[r], x[r], squares);
    }
    for (uint k = 0; k < kSimdgroupMixes; ++k)
      for (uint r = 0; r < Rows; ++r) dots[r][k] = fma(x[r], w[k][step], dots[r][k]);
  }
  device float *row_chunks = chunks + (ulong(at.first) * at.chunks + at.chunk) * kRowPartials;
  const ulong stride = ulong(at.chunks) * kRowPartials;
  for (uint r = 0; r < Rows; ++r)
    for (uint k = 0; k < kSimdgroupMixes; ++k) {
      const float sum = simd_sum(dot_sum(dots[r][k], zero));
      if (lane == 0 && r < at.rows) row_chunks[ulong(r) * stride + mix + k] = sum;
    }
  if (squared >= at.rows) return;
  const float sum = simd_sum(dot_sum(squares, zero));
  if (lane == 0) row_chunks[ulong(squared) * stride + kMixes] = sum;
}

template <uint Rows, uint Parts>
kernel void mhc_init_mix(device const bfloat *embedding [[buffer(0)]],
                         device const float *fn [[buffer(1)]],
                         device float *next [[buffer(2)]],
                         device float *chunks [[buffer(3)]],
                         constant ManifoldHyperStreamParams &p [[buffer(4)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kItems = mix_items(Rows, Parts);
  threadgroup float4 staged[Rows * kVectors];
  const Place at = place<Rows>(group, p);
  if (at.rows == 0) return;
  const uint mix = at.part * (kMixes / Parts) + sg * kSimdgroupMixes;
  bfloat4 output[kItems];
  float4 w[kSimdgroupMixes][kSteps];
  for (uint i = 0; i < kItems; ++i) {
    const Item item = item_of<Rows, Parts>(at, tid, i);
    output[i] = *reinterpret_cast<device const bfloat4 *>(embedding + ulong(item.row) * p.hidden + item.d);
  }
  load_projection(fn, at, mix, lane, w);
  for (uint i = 0; i < kItems; ++i) {
    const Item item = item_of<Rows, Parts>(at, tid, i);
    if (mix_idles(Rows, Parts) && item.vector >= Rows * kVectors) break;
    keep(widened(output[i]), item.vector, at, staged, next);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum_partials<Rows>(staged, w, chunks, at, mix, lane, sg, p.zero);
}

// By the rows of a threadgroup and the parts of a chunk (ops::ManifoldHyperConnection's mixTile): a step's one row or
// two on 80 threadgroups, more in fours on 40 each, as mhc_mix_partial takes them. The
#define MHC_MIX_KERNELS(Rows, Parts)                                                                                  \
  template [[host_name("mhc_init_mix_r" #Rows "_p" #Parts)]] kernel void mhc_init_mix<Rows, Parts>(            \
      device const bfloat *, device const float *, device float *, device float *,                                    \
      constant ManifoldHyperStreamParams &, uint3, uint, uint, uint);
MHC_MIX_KERNELS(1, 2)
MHC_MIX_KERNELS(2, 2)
MHC_MIX_KERNELS(4, 1)
#undef MHC_MIX_KERNELS

// A row's combined experts into its streams: moe_combine, then mhc_post. A threadgroup per row and 4 *
// MHC_COMBINE_POST_THREADS values, a thread four values of every stream.
kernel void mhc_combine_post(device const float *streams [[buffer(0)]],
                             device const bfloat *expert_output [[buffer(1)]],
                             device const uint *route_rows [[buffer(2)]],
                             device const float *routing_weights [[buffer(3)]],
                             device const bfloat *combine_residual [[buffer(4)]],
                             device const float *mixes [[buffer(5)]],
                             device float *next [[buffer(6)]],
                             constant ManifoldHyperStreamParams &p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = (group.y * MHC_COMBINE_POST_THREADS + tid) * 4;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong width = ulong(kStreams) * p.hidden;
  const Routes routes = load_routes(route_rows, routing_weights, row);
  const Residual residual = load_residual(streams, row, d, width, p.hidden);
  PostWeights weights[kStreams];
  for (uint j = 0; j < kStreams; ++j) weights[j] = load_post(mixes, row, j);
  const bfloat4 own = *reinterpret_cast<device const bfloat4 *>(combine_residual + ulong(row) * p.hidden + d);
  const float4 output = combined(expert_output, own, routes, p.hidden, d, p.zero);
  device float *out = next + ulong(row) * width + d;
  for (uint j = 0; j < kStreams; ++j)
    *reinterpret_cast<device float4 *>(out + j * p.hidden) = posted(output, weights[j], residual);
}
