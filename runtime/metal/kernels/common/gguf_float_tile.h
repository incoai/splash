#pragma once
// The fp32 simdgroup tile of the float projections (kernels/shared/gguf_float.metal), in a header so that a fused
// dispatch (kernels/decode/linear_gguf_column.metal gguf_column_fused_float_*) runs a projection's threadgroups as
// gguf_float_<w>_<t> runs them, bit for bit. Its includer sets `#pragma clang fp reassociate(off)` first.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/sgmatrix.h"

// The weights' rows, one of K values per output column, of type W: float or bfloat, the F32 or BF16 values as stored,
// or Native<F>, the native blocks of quantized format F (kernels/common/gguf_embedding_formats.h), each value the fp32
// its decode gives, as the token gathers and the F32 values load-time widening writes have it.
template <typename F> struct Native {};
template <typename W> struct FloatRows {
  static ulong bytes(uint K) { return ulong(K) * sizeof(W); }
};
template <typename F> struct FloatRows<Native<F>> {
  static ulong bytes(uint K) { return ulong(K / F::Weights) * F::Bytes; }
};
// The row of output column `column`.
template <typename W> inline device const uchar *float_row(device const uchar *weights, uint column, uint K) {
  return weights + ulong(column) * FloatRows<W>::bytes(K);
}

// One projection of a dispatch (GgufFloatParams) and the column tile of a threadgroup within it: a dispatch's column
// tiles are its projections' in projection order.
template <typename T> struct FloatProjection {
  device const uchar *weights;
  device T *output;
  uint output_size, out_stride, out_offset, tile;
};
static_assert(GGUF_FLOAT_PROJECTIONS == 2, "a dispatch binds two projections");
// The projection of dispatch column tile `tile`, of `columns` columns.
template <typename T>
inline FloatProjection<T> float_projection(constant GgufFloatParams &p, uint tile, uint columns,
                                           device const uchar *weights0, device T *output0,
                                           device const uchar *weights1, device T *output1) {
  const uint tiles = (p.output_size[0] + columns - 1) / columns;
  return tile < tiles
             ? FloatProjection<T>{weights0, output0, p.output_size[0], p.out_stride[0], p.out_offset[0], tile}
             : FloatProjection<T>{weights1, output1, p.output_size[1], p.out_stride[1], p.out_offset[1], tile - tiles};
}

namespace gguf_float {

constant constexpr uint kFragments = 4;          // 8-row fragments per threadgroup: 32 rows
constant constexpr uint kStep = 64;              // inputs per step: eight runs of 8
// K parts, one per simdgroup: a router's decode dispatch has few threadgroups (32 to 64), and 8 parts are the
// fastest there, where 16 take up to 29% longer.
constant constexpr uint kSplits = 8;

// The eight consecutive values of a row from input k (a multiple of 8): 16 bytes of bf16 or 32 of fp32 as stored,
// each widened exactly to fp32 where read, or a quantized format's from the one block that holds them; zeros past
// the row's last run. values() gives them as a step's products read them.
template <typename W> struct Eight;
template <> struct Eight<bfloat> {
  uint4 pairs;
  static Eight load(device const uchar *row, uint k, bool inside) {
    return {inside ? *reinterpret_cast<device const uint4 *>(row + ulong(k) * 2) : uint4(0)};
  }
  float operator[](uint i) const { return float(as_type<bfloat2>(pairs[i / 2])[i % 2]); }
  Eight values() const { return *this; }
};
template <> struct Eight<float> {
  float4 low, high;
  static Eight load(device const uchar *row, uint k, bool inside) {
    device const float4 *quads = reinterpret_cast<device const float4 *>(row + ulong(k) * 4);
    return inside ? Eight{quads[0], quads[1]} : Eight{float4(0), float4(0)};
  }
  float operator[](uint i) const { return i < 4 ? low[i] : high[i - 4]; }
  Eight values() const { return *this; }
};
// A quantized format's 8 values: each its decode, read from the block as decoded, or, for an MLX affine format, the
// run's codes, scale and bias, read together and decoded only where the next step uses them (values()), so that
// the read of a step's weights stays in flight while the step before runs its products.
template <typename F> struct DecodedRun {
  float v[8];
  static DecodedRun fetch(device const uchar *block, uint k) {
    DecodedRun r;
#pragma unroll
    for (uint i = 0; i < 8; ++i) r.v[i] = F::decode(block, k + i);
    return r;
  }
  float operator[](uint i) const { return v[i]; }
};
template <typename F> struct RunOf {
  typedef DecodedRun<F> type;
};
template <uint Bits, uint Group> struct RunOf<GgufEmbedAffine<Bits, Group>> {
  typedef typename GgufEmbedAffine<Bits, Group>::Run type;
};
template <typename F> struct Eight<Native<F>> {
  typedef typename RunOf<F>::type Run;
  Run run;
  static Eight load(device const uchar *row, uint k, bool inside) {
    return {inside ? Run::fetch(row + ulong(k / F::Weights) * F::Bytes, k) : Run{}};
  }
  float operator[](uint i) const { return run[i]; }
  // The fp32 values, decoded once for every product of a step.
  Eight<float> values() const {
    return {float4(run[0], run[1], run[2], run[3]), float4(run[4], run[5], run[6], run[7])};
  }
};

// One threadgroup: output columns [8 tile, 8 tile + 8) of the projection's rows [32 y, 32 y + 32). K runs in steps of
// kStep inputs, simdgroup s taking part s of the steps for every fragment; simdgroup f then adds fragment f's parts in
// order, so a result depends neither on the grid nor on the row count. MMA j of the step from input k multiplies
// inputs k + 8 i + j over its index i, so each lane's operands are whole runs of 8 inputs: lane (fm, fn) loads
// W[column fn, fn + 1][k + 8 fm, + 8) as B and x[row fm][k + 8 fn, + 16) as A, a column's runs 128 contiguous bytes
// of bf16 over its eight lanes, and holds the destination [row fm][column fn, fn + 1] (sgmatrix::lane_map). The
// weights load a step ahead. Even and odd MMAs accumulate apart, which halves each chain of fp32 sums at no cost in
// time: at the router's K = 2048 the mean error stays 5.5e-9 of sum |x w| (7.4e-9 with one chain per part). Rows of
// K (a multiple of 8) start 16-byte aligned in page-aligned buffers.
// Fragments and Splits are the threadgroup's 8-row fragments and K parts: kFragments and kSplits, or one fragment in
// more parts for a decode step's few rows (gguf_float_few_*). A threadgroup takes rows [8 Fragments y, + 8 Fragments)
// and Fragments * Splits * 256 bytes of `parts`. One fragment in kSplits parts (gguf_column_fused_float_*) keeps that
// fragment's sums and their order as gguf_float_<w>_<t> has them.
template <typename W, typename T, uint Fragments = kFragments, uint Splits = kSplits>
inline void project(device const bfloat *input, FloatProjection<T> projection, constant GgufFloatParams &p, uint y,
                    uint sg, uint lane, threadgroup float2 *parts) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint K = p.input_size, runs = K / 8, column = projection.tile * 8 + l.fn, row0 = y * (8 * Fragments);
  const uint live = min(8 * Fragments, p.rows - row0);
  const uint steps = (K + kStep - 1) / kStep, first = sg * steps / Splits, last = (sg + 1) * steps / Splits;
  device const uchar *w0 = float_row<W>(projection.weights, column, K),
                     *w1 = float_row<W>(projection.weights, column + 1, K);
  const auto load = [&](uint step, thread Eight<W> (&b)[2]) {
    const uint run = step * 8 + l.fm;
    b[0] = Eight<W>::load(w0, run * 8, run < runs);
    b[1] = Eight<W>::load(w1, run * 8, run < runs);
  };
  float2 acc[Fragments][2];
#pragma unroll
  for (uint f = 0; f < Fragments; ++f) acc[f][0] = acc[f][1] = float2(0);
  Eight<W> next[2];
  load(first, next);
  for (uint step = first; step < last; ++step) {
    const auto b0 = next[0].values(), b1 = next[1].values();
    if (step + 1 < last) load(step + 1, next);
    const uint run = step * 8 + l.fn;
    // Fragments past the live rows are skipped with continue, not ended with break: after a break the later fragments'
    // MMAs sit under a loop exit the compiler cannot prove uniform (live is the same across the threadgroup, which it
    // cannot know), and there one of a simdgroup's sums for the last fragment came out zero or another fragment's under
    // shader validation (gguf-moe float-stress).
#pragma unroll
    for (uint f = 0; f < Fragments; ++f) {
      if (f * 8 >= live) continue;
      const uint row = f * 8 + l.fm;
      device const uchar *x = reinterpret_cast<device const uchar *>(input + ulong(row0 + row) * K);
      const Eight<bfloat> a0 = Eight<bfloat>::load(x, run * 8, row < live && run < runs);
      const Eight<bfloat> a1 = Eight<bfloat>::load(x, run * 8 + 8, row < live && run + 1 < runs);
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<float>(acc[f][j % 2], float2(a0[j], a1[j]), float2(b0[j], b1[j]));
    }
  }
#pragma unroll
  for (uint f = 0; f < Fragments; ++f) parts[(sg * Fragments + f) * 32 + lane] = acc[f][0] + acc[f][1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint f = sg, row = f * 8 + l.fm;
  if (f >= Fragments || row >= live) return;
  float2 total = float2(0);
  for (uint s = 0; s < Splits; ++s) total += parts[(s * Fragments + f) * 32 + lane];
  device T *out = projection.output + ulong(row0 + row) * projection.out_stride + projection.out_offset + column;
  out[0] = T(total.x);
  out[1] = T(total.y);
}

} // namespace gguf_float

static_assert(gguf_float::kSplits >= gguf_float::kFragments, "simdgroup f reduces fragment f");
