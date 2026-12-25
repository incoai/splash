// fp32 projections out[r][n] = sum_k x[r][k] W[n][k] of the tensors kept as rows (ops/Linear.hpp float segments).
// Operands are exact, bf16 and quantized ones widened to fp32, so only the accumulation rounds.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/gguf_float_tile.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/sgmatrix.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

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
