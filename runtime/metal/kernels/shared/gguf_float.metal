// fp32 projections out[r][n] = sum_k x[r][k] W[n][k] of the tensors kept as rows (ops/Linear.hpp float segments).
// Operands are exact, bf16 and quantized ones widened to fp32, so only the accumulation rounds.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufInputs.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/sgmatrix.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// W is float or bfloat, the values as stored, or Native<F>, the native blocks of quantized format F.
template <typename F> struct Native {};
template <typename W> struct FloatRows {
  static ulong bytes(uint K) { return ulong(K) * sizeof(W); }
};
template <typename F> struct FloatRows<Native<F>> {
  static ulong bytes(uint K) { return ulong(K / F::Weights) * F::Bytes; }
};
template <typename W> inline device const uchar *float_row(device const uchar *weights, uint column, uint K) {
  return weights + ulong(column) * FloatRows<W>::bytes(K);
}

// A dispatch's column tiles are its projections' in projection order.
template <typename T> struct FloatProjection {
  device const uchar *weights;
  device T *output;
  uint output_size, out_stride, out_offset, tile;
};
static_assert(GGUF_FLOAT_PROJECTIONS == 2, "a dispatch binds two projections");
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

constant constexpr uint kFragments = GGUF_FLOAT_ROWS / 8;   // 8-row fragments per threadgroup
constant constexpr uint kStep = 64;                         // inputs per step: eight runs of 8

// Eight consecutive values of a row from input k (a multiple of 8) as fp32; zeros past the row's last run.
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
// An MLX affine run is decoded only in values(), so that its read stays in flight while the step before runs.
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
  Eight<float> values() const {
    return {float4(run[0], run[1], run[2], run[3]), float4(run[4], run[5], run[6], run[7])};
  }
};

// Output columns [8 tile, 8 tile + 8) of rows [32 y, 32 y + 32). Simdgroup s takes part s of the K steps, then
// simdgroup f adds fragment f's parts in order, so a result depends neither on the grid nor on the row count.
template <typename W, typename T, uint Fragments = kFragments, uint Splits = GGUF_FLOAT_SPLITS>
inline void project(device const bfloat *input, FloatProjection<T> projection, constant GgufFloatParams &p, uint y,
                    uint sg, uint lane, threadgroup float2 *parts) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint K = p.input_size, runs = K / 8, column = projection.tile * GGUF_FLOAT_COLUMNS + l.fn,
             row0 = y * (8 * Fragments);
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
    // `continue`, not `break`: after a loop exit the compiler cannot prove uniform, the last fragment's sums came out
    // wrong under shader validation.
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

static_assert(GGUF_FLOAT_SPLITS >= gguf_float::kFragments, "simdgroup f reduces fragment f");

// Grid (column tiles, row tiles), or with p.rows_first its transpose (ops::selectFloatPlan).
#define GGUF_FLOAT_KERNEL(Name, W, T)                                                                          \
  kernel void Name(device const bfloat *input [[buffer(0)]], device const uchar *weights0 [[buffer(1)]],      \
                   device T *output0 [[buffer(2)]], device const uchar *weights1 [[buffer(3)]],               \
                   device T *output1 [[buffer(4)]], constant GgufFloatParams &p [[buffer(5)]],                \
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],     \
                   uint lane [[thread_index_in_simdgroup]]) {                                                 \
    threadgroup float2 parts[GGUF_FLOAT_SPLITS * gguf_float::kFragments * 32];                                \
    const uint2 at = p.rows_first ? tg.yx : tg;                                                               \
    gguf_float::project<W, T>(input,                                                                          \
                              float_projection(p, at.x, GGUF_FLOAT_COLUMNS, weights0, output0, weights1,      \
                                               output1),                                                      \
                              p, at.y, sg, lane, parts);                                                      \
  }
GGUF_FLOAT_KERNEL(gguf_float_f32_bf16, float, bfloat)
GGUF_FLOAT_KERNEL(gguf_float_f32_f32, float, float)
GGUF_FLOAT_KERNEL(gguf_float_bf16_bf16, bfloat, bfloat)
GGUF_FLOAT_KERNEL(gguf_float_bf16_f32, bfloat, float)
// Two projections of an input each in one dispatch (ops::addGgufFloatPair), neither reading what the other writes: a
// threadgroup is the one it would be in its projection's own dispatch. Grid (the projections' output_size / 8 summed,
// ceil(rows / 32)), GGUF_FLOAT_THREADS threads. Bindings: each projection's input, weights and output; then
// GgufFloatPairParams.
kernel void gguf_float_pair_bf16_f32(
    device const bfloat *input0 [[buffer(0)]], device const uchar *weights0 [[buffer(1)]],
    device float *output0 [[buffer(2)]], device const bfloat *input1 [[buffer(3)]],
    device const uchar *weights1 [[buffer(4)]], device float *output1 [[buffer(5)]],
    constant GgufFloatPairParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 parts[GGUF_FLOAT_SPLITS * gguf_float::kFragments * 32];
  const uint tiles0 = p.each[0].output_size[0] / 8, s = tg.x < tiles0 ? 0 : 1;
  constant GgufFloatParams &one = p.each[s];
  const FloatProjection<float> projection{s ? weights1 : weights0, s ? output1 : output0, one.output_size[0],
                                          one.out_stride[0],       one.out_offset[0],     tg.x - (s ? tiles0 : 0)};
  gguf_float::project<bfloat, float>(s ? input1 : input0, projection, one, tg.y, sg, lane, parts);
}
// A decode step's few rows (ops/Lora.hpp): one 8-row fragment a threadgroup, one K part a simdgroup.
#define GGUF_FLOAT_FEW_KERNEL(Name, W, T)                                                                      \
  [[max_total_threads_per_threadgroup(32 * GGUF_FLOAT_FEW_SPLITS)]] kernel void Name(                          \
      device const bfloat *input [[buffer(0)]], device const uchar *weights0 [[buffer(1)]],                    \
      device T *output0 [[buffer(2)]], device const uchar *weights1 [[buffer(3)]],                             \
      device T *output1 [[buffer(4)]], constant GgufFloatParams &p [[buffer(5)]],                              \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                   \
      uint lane [[thread_index_in_simdgroup]]) {                                                               \
    threadgroup float2 parts[GGUF_FLOAT_FEW_SPLITS * 32];                                                      \
    gguf_float::project<W, T, GGUF_FLOAT_FEW_ROWS / 8, GGUF_FLOAT_FEW_SPLITS>(                                 \
        input, float_projection(p, tg.x, GGUF_FLOAT_COLUMNS, weights0, output0, weights1, output1), p, tg.y,   \
        sg, lane, parts);                                                                                      \
  }
GGUF_FLOAT_FEW_KERNEL(gguf_float_few_bf16_bf16, bfloat, bfloat)
#undef GGUF_FLOAT_FEW_KERNEL
#define GGUF_FLOAT_NATIVE(f, F) GGUF_FLOAT_KERNEL(gguf_float_##f##_f32, Native<F>, float)
GGUF_QUANTIZED_EMBEDDING_FORMATS(GGUF_FLOAT_NATIVE)
#undef GGUF_FLOAT_NATIVE
#undef GGUF_FLOAT_KERNEL

// The same on the neural accelerator, whose matmul takes bf16: an F32 weight splits into three bf16 parts that sum
// to it exactly. The hi part accumulates apart, as the accelerator's sums are a few ulps off.
namespace gguf_float_na {

constant constexpr ushort kRowsPerSimdgroup = GGUF_FRAGMENT_ROWS;   // the accelerator's row unit
constant constexpr ushort kSimdgroups = GGUF_FLOAT_NA_SIMDGROUPS;
constant constexpr ushort kRows = GGUF_FLOAT_NA_ROWS;
constant constexpr ushort kColumns = GGUF_FLOAT_NA_COLUMNS;
constant constexpr ushort kStep = GGUF_FLOAT_NA_STEP;   // inputs per stage
constant constexpr ushort kPerThread = kColumns * kStep / (kSimdgroups * 32);
constant constexpr uint kPlane = kColumns * kStep;
// The bf16 parts of a weight, and the stage of one K step's; two stages alternate.
constant constexpr ushort kParts = 3;
constant constexpr uint kBuffer = kParts * kPlane;
using gguf_float::Eight;
static_assert(kPerThread == 8, "a thread stages one run of 8 weights of a step");
// The sums a lane holds of a fragment. Loops up to get_capacity(), which the compiler does not see as a constant, cost
// the bf16 tile a quarter of its speed.
constant constexpr ushort kElements = kRowsPerSimdgroup * kColumns / 32;

// Each part truncates the remainder to its leading 8 significant bits, so every subtraction is exact (Sterbenz).
inline ushort3 split(float w) {
  const uint hi = as_type<uint>(w) & 0xFFFF0000u;
  const float r = w - as_type<float>(hi);
  const uint mid = as_type<uint>(r) & 0xFFFF0000u;
  const float lo = r - as_type<float>(mid);
  return ushort3(ushort(hi >> 16), ushort(mid >> 16), ushort(as_type<uint>(lo) >> 16));
}

// A simdgroup whose rows cross p.rows computes the 16 rows ending there and stores its own, so no row past the
// input is read (p.rows >= 16).
template <typename W, typename T>
inline void project(device bfloat *input, FloatProjection<T> projection, constant GgufFloatParams &p, uint y,
                    ushort sg, ushort lane, threadgroup bfloat *stage) {
  const uint K = p.input_size, steps = K / kStep;
  const uint row0 = y * kRows + sg * kRowsPerSimdgroup, first_row = min(row0, p.rows - kRowsPerSimdgroup);
  const uint col0 = projection.tile * kColumns;
  const ushort t = sg * 32 + lane, column = t / (kStep / kPerThread), first = t % (kStep / kPerThread) * kPerThread;
  const bool live_column = col0 + column < projection.output_size;
  device const uchar *w = float_row<W>(projection.weights, live_column ? col0 + column : 0, K);
  auto a = tensor(input + ulong(first_row) * K, dextents<int, 2>{int(K), kRowsPerSimdgroup}, array<int, 2>{1, int(K)});
  constexpr auto descriptor = matmul2d_descriptor(kRowsPerSimdgroup, kColumns, kStep, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  const auto plane = [&](uint buffer, uint part) {
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> b(
        stage + buffer * kBuffer + part * kPlane, dextents<int, 2>{kStep, kColumns}, array<int, 2>{1, kStep});
    return b.template slice<kStep, kColumns>(0, 0);
  };
  auto h0 = plane(0, 0), m0 = plane(0, 1), l0 = plane(0, 2), h1 = plane(1, 0), m1 = plane(1, 1), l1 = plane(1, 2);
  auto a0 = a.template slice<kStep, kRowsPerSimdgroup>(0, 0);
  auto high = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(h0), float>();
  auto low = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(h0), float>();
#pragma unroll
  for (ushort i = 0; i < kElements; ++i) high[i] = low[i] = 0.0f;
  Eight<W> next = Eight<W>::load(w, first, live_column);
  const bool owns_rows = row0 < p.rows;   // uniform per simdgroup
  for (uint step = 0; step < steps; ++step) {
    threadgroup ushort *parts =
        reinterpret_cast<threadgroup ushort *>(stage + (step & 1) * kBuffer) + column * kStep + first;
#pragma unroll
    for (ushort j = 0; j < kPerThread / 4; ++j) {
      const ushort3 x = split(next[4 * j]), y = split(next[4 * j + 1]), z = split(next[4 * j + 2]),
                    v = split(next[4 * j + 3]);
#pragma unroll
      for (ushort part = 0; part < kParts; ++part)
        *reinterpret_cast<threadgroup ushort4 *>(parts + part * kPlane + 4 * j) =
            ushort4(x[part], y[part], z[part], v[part]);
    }
    if (step + 1 < steps && live_column) next = Eight<W>::load(w, (step + 1) * kStep + first, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owns_rows) {
      auto slice = a.template slice<kStep, kRowsPerSimdgroup>(step * kStep, 0);
      if (step & 1) {
        operation.run(slice, h1, high);
        operation.run(slice, m1, low);
        operation.run(slice, l1, low);
      } else {
        operation.run(slice, h0, high);
        operation.run(slice, m0, low);
        operation.run(slice, l0, low);
      }
    }
  }
  if (!owns_rows) return;
#pragma unroll
  for (ushort i = 0; i < kElements; ++i) {
    const auto index = high.get_multidimensional_index(i);
    const uint row = first_row + index[1], column_out = col0 + index[0];
    if (row >= row0 && column_out < projection.output_size)
      projection.output[ulong(row) * projection.out_stride + projection.out_offset + column_out] = T(high[i] + low[i]);
  }
}

// bf16 weights need no parts and no stage: each lane holds its own in registers, where matmul2d reads them on Apple10
// and Apple11 (MatmulLaneQuads). A simdgroup computes two fragments; the last one ends at p.rows, as above.
template <typename T>
inline void project_bf16(device bfloat *input, FloatProjection<T> projection, constant GgufFloatParams &p, uint y,
                         ushort sg, ushort lane) {
  const uint K = p.input_size, col0 = projection.tile * kColumns, row0 = (y * 2 + sg) * 2 * kRowsPerSimdgroup;
  if (row0 >= p.rows) return;
  constexpr auto descriptor = matmul2d_descriptor(kRowsPerSimdgroup, kColumns, kStep, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> operation;
  const uint last = p.rows - kRowsPerSimdgroup, first0 = min(row0, last), first1 = min(row0 + kRowsPerSimdgroup, last);
  device bfloat *x0 = input + ulong(first0) * K, *x1 = input + ulong(first1) * K;
  const auto step = [K](device bfloat *x) __attribute__((always_inline)) {
    return tensor(x, extents<int, kStep, kRowsPerSimdgroup>(), array<int, 2>{1, int(K)});
  };
  auto a = step(x0);
  auto b = operation.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  // Two variables because cooperative tensors cannot be array elements.
  auto s0 = operation.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  auto s1 = operation.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
#pragma unroll
  for (ushort e = 0; e < kElements; ++e) s0[e] = s1[e] = 0.0f;
  // Element 16 h + 4 j + i of the weights is column y + 8 j, input 16 h + x + i of the step. Columns past the
  // projection's last read its first.
  const ushort2 at = MatmulLaneQuads::at(lane);
  device const bfloat4 *w[4];
#pragma unroll
  for (ushort j = 0; j < 4; ++j) {
    const uint column = col0 + at.y + 8 * j;
    w[j] = reinterpret_cast<device const bfloat4 *>(
        float_row<bfloat>(projection.weights, column < projection.output_size ? column : 0, K)) + at.x / 4;
  }
  for (uint k = 0; k < K; k += kStep) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const bfloat4 low = w[j][k / 4], high = w[j][k / 4 + 4];
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        b[4 * j + i] = low[i];
        b[16 + 4 * j + i] = high[i];
      }
    }
    // Both run even where the second stores nothing: a branch here is slower.
    auto a0 = step(x0 + k), a1 = step(x1 + k);
    operation.run(a0, b, s0);
    operation.run(a1, b, s1);
  }
  const auto store = [&](uint first, uint own, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < kElements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kColumns / MatmulLaneQuads::Stride);
      const uint row = first + at.y + offset.y, column = col0 + at.x + offset.x;
      if (row >= own && column < projection.output_size)
        projection.output[ulong(row) * projection.out_stride + projection.out_offset + column] = T(sums[e]);
    }
  };
  store(first0, row0, s0);
  store(first1, row0 + kRowsPerSimdgroup, s1);
}

} // namespace gguf_float_na

static_assert(gguf_float_na::kStep % gguf_float_na::kPerThread == 0, "a thread stages whole runs of one column");

// Grid (column tiles, row tiles), or with p.rows_first its transpose; rows >= GGUF_FRAGMENT_ROWS and input_size a
// multiple of GGUF_FLOAT_NA_STEP (ops::floatAcceleratorRuns).
#define GGUF_FLOAT_NA_KERNEL(Name, W, T)                                                                       \
  kernel void Name(device bfloat *input [[buffer(0)]], device const uchar *weights0 [[buffer(1)]],            \
                   device T *output0 [[buffer(2)]], device const uchar *weights1 [[buffer(3)]],               \
                   device T *output1 [[buffer(4)]], constant GgufFloatParams &p [[buffer(5)]],                \
                   uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],   \
                   ushort lane [[thread_index_in_simdgroup]]) {                                               \
    threadgroup bfloat stage[2 * gguf_float_na::kBuffer];                                                      \
    const uint2 at = p.rows_first ? tg.yx : tg;                                                               \
    gguf_float_na::project<W, T>(input,                                                                       \
                                 float_projection(p, at.x, gguf_float_na::kColumns, weights0, output0,        \
                                                  weights1, output1),                                         \
                                 p, at.y, sg, lane, stage);                                                   \
  }
GGUF_FLOAT_NA_KERNEL(gguf_float_na_f32_bf16, float, bfloat)
GGUF_FLOAT_NA_KERNEL(gguf_float_na_f32_f32, float, float)
#define GGUF_FLOAT_NA_BF16_KERNEL(Name, T)                                                                     \
  kernel void Name(device bfloat *input [[buffer(0)]], device const uchar *weights0 [[buffer(1)]],            \
                   device T *output0 [[buffer(2)]], device const uchar *weights1 [[buffer(3)]],               \
                   device T *output1 [[buffer(4)]], constant GgufFloatParams &p [[buffer(5)]],                \
                   uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],   \
                   ushort lane [[thread_index_in_simdgroup]]) {                                               \
    const uint2 at = p.rows_first ? tg.yx : tg;                                                               \
    gguf_float_na::project_bf16<T>(input,                                                                     \
                                   float_projection(p, at.x, gguf_float_na::kColumns, weights0, output0,      \
                                                    weights1, output1),                                       \
                                   p, at.y, sg, lane);                                                        \
  }
GGUF_FLOAT_NA_BF16_KERNEL(gguf_float_na_bf16_bf16, bfloat)
GGUF_FLOAT_NA_BF16_KERNEL(gguf_float_na_bf16_f32, float)
#undef GGUF_FLOAT_NA_BF16_KERNEL
#define GGUF_FLOAT_NA_NATIVE(f, F) GGUF_FLOAT_NA_KERNEL(gguf_float_na_##f##_f32, Native<F>, float)
GGUF_QUANTIZED_EMBEDDING_FORMATS(GGUF_FLOAT_NA_NATIVE)
#undef GGUF_FLOAT_NA_NATIVE
#undef GGUF_FLOAT_NA_KERNEL
