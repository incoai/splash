// fp32 projections of the tensors kept as rows (ops/Linear.hpp float segments): the MoE router, in the format its
// checkpoint holds it (a GGUF's F32, or BF16 as some store it; an MLX checkpoint's quantized rows), the QSA indexer's
// query and key, which share their input and, on one tile, a dispatch, and, when a GGUF stores them as F32, the GDN
// alpha/beta gates. out[r][n] = sum_k x[r][k] W[n][k] on simdgroup float 8x8 MMA with exact operands (bf16
// activations widen to fp32, the weights as stored, BF16 ones widened, a quantized format's each the fp32 value its
// decode gives), so a result differs from the fp64 product only by fp32 accumulation, and the rows of a BF16 or
// quantized tensor give the outputs of the F32 tensor of their values bit for bit. The reference GGUF
// implementation's Metal matrix multiply stages F32 weights as half above eight rows; no phase here rounds them.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/sgmatrix.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#include "metal/kernels/common/gguf_float_tile.h"

// Grid (the projections' output_size / GGUF_FLOAT_COLUMNS summed, ceil(rows / GGUF_FLOAT_ROWS)), or with p.rows_first
// its transpose (ops::selectFloatPlan), GGUF_FLOAT_THREADS threads; named by the weights' and the output's types.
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
// The projections of a decode step's few rows (a LoRA update's t = A x, ops/Lora.hpp): GGUF_FLOAT_FEW_ROWS rows, one
// 8-row fragment, a threadgroup and GGUF_FLOAT_FEW_SPLITS K parts, a simdgroup each, so that the few steps of a part
// are the dispatch's latency. Grid (the projections' output_size / GGUF_FLOAT_COLUMNS summed,
// ceil(rows / GGUF_FLOAT_FEW_ROWS)), 32 GGUF_FLOAT_FEW_SPLITS threads.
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
// A quantized format's rows into fp32 (the MoE router's scores), by its kQuantFormats token: gguf_float_<token>_f32.
#define GGUF_FLOAT_NATIVE(f, F) GGUF_FLOAT_KERNEL(gguf_float_##f##_f32, Native<F>, float)
GGUF_QUANTIZED_EMBEDDING_FORMATS(GGUF_FLOAT_NATIVE)
#undef GGUF_FLOAT_NATIVE
#undef GGUF_FLOAT_KERNEL

// The same projections on the neural accelerator (ops::FloatTile::NeuralAccelerator), whose matmul takes bf16 operands:
// each F32 weight is split into three bf16 parts, its leading 8 significant bits, the next 8 and the last 8, so
// hi + mid + lo == w exactly (fp32 has 24) and each part's product with a bf16 activation is exact in fp32; a BF16
// weight is its own one part (the F32 tensor of its values splits into it and two zero parts, whose products add
// zeros, so the two give the same bits). The results again differ from the fp64 products only by fp32 accumulation.
// The accelerator adds a matmul's products to a destination with a few ulps of error, so the hi part accumulates apart
// from the mid and lo parts: that cuts the error against fp64 2.2x (to 6.6e-9 of sum |x w| at the router's K = 2048,
// near this file's fp32 kernel's 5.5e-9) for 3-6% of the kernel's time.
namespace gguf_float_na {

constant constexpr ushort kRowsPerSimdgroup = GGUF_FRAGMENT_ROWS;   // the accelerator's row unit
constant constexpr ushort kSimdgroups = GGUF_FLOAT_NA_SIMDGROUPS;
constant constexpr ushort kRows = GGUF_FLOAT_NA_ROWS;
constant constexpr ushort kColumns = GGUF_FLOAT_NA_COLUMNS;
constant constexpr ushort kStep = GGUF_FLOAT_NA_STEP;   // inputs per stage
constant constexpr ushort kPerThread = kColumns * kStep / (kSimdgroups * 32);
constant constexpr uint kPlane = kColumns * kStep;
// The bf16 parts of a weight of type W, one for BF16 values and three for fp32 ones (F32 values, a quantized format's
// decoded), and the stage of a K step's (two such stages alternate).
template <typename W> constant constexpr ushort kParts = is_same_v<W, bfloat> ? 1 : 3;
template <typename W> constant constexpr uint kBuffer = kParts<W> * kPlane;
using gguf_float::Eight;
static_assert(kPerThread == 8, "a thread stages one run of 8 weights of a step");

// The parts of w as bf16 bits: each truncates the remainder to its leading 8 significant bits, so every subtraction
// is exact (Sterbenz) and the last remainder has at most 8 significant bits left.
inline ushort3 split(float w) {
  const uint hi = as_type<uint>(w) & 0xFFFF0000u;
  const float r = w - as_type<float>(hi);
  const uint mid = as_type<uint>(r) & 0xFFFF0000u;
  const float lo = r - as_type<float>(mid);
  return ushort3(ushort(hi >> 16), ushort(mid >> 16), ushort(as_type<uint>(lo) >> 16));
}

// One threadgroup: kColumns output columns of kRows rows, kRowsPerSimdgroup per simdgroup. Every thread splits
// kPerThread weights of a K step into the stage's bf16 planes [part][column][input] (columns past the output stay
// zero); after the barrier each simdgroup with live rows runs a matmul per part, and one past the rows only stages. A
// simdgroup whose rows cross p.rows computes the 16 rows ending at p.rows instead and stores its own, so no row past
// the input is read (p.rows >= 16).
template <typename W, typename T>
inline void project(device bfloat *input, FloatProjection<T> projection, constant GgufFloatParams &p, uint y,
                    ushort sg, ushort lane, threadgroup bfloat *stage) {
  constexpr ushort Parts = kParts<W>;
  constexpr uint Buffer = kBuffer<W>;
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
        stage + buffer * Buffer + part * kPlane, dextents<int, 2>{kStep, kColumns}, array<int, 2>{1, kStep});
    return b.template slice<kStep, kColumns>(0, 0);
  };
  // A weight of one part has no mid and lo planes: their views alias its one, and no matmul runs them. Its products
  // never reach `low`, which keeps the +0 that the F32 tensor of its values sums from its zero parts.
  constexpr uint mid = Parts == 3 ? 1 : 0, lo = Parts == 3 ? 2 : 0;
  auto h0 = plane(0, 0), m0 = plane(0, mid), l0 = plane(0, lo), h1 = plane(1, 0), m1 = plane(1, mid), l1 = plane(1, lo);
  auto a0 = a.template slice<kStep, kRowsPerSimdgroup>(0, 0);
  auto high = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(h0), float>();
  auto low = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(h0), float>();
#pragma unroll
  for (ushort i = 0; i < high.get_capacity(); ++i) high[i] = low[i] = 0.0f;
  Eight<W> next = Eight<W>::load(w, first, live_column);
  const bool owns_rows = row0 < p.rows;   // uniform per simdgroup
  for (uint step = 0; step < steps; ++step) {
    threadgroup ushort *parts =
        reinterpret_cast<threadgroup ushort *>(stage + (step & 1) * Buffer) + column * kStep + first;
    if constexpr (Parts == 1) {
      *reinterpret_cast<threadgroup uint2 *>(parts) = next.pairs.xy;
      *reinterpret_cast<threadgroup uint2 *>(parts + 4) = next.pairs.zw;
    } else {
#pragma unroll
      for (ushort j = 0; j < kPerThread / 4; ++j) {
        const ushort3 x = split(next[4 * j]), y = split(next[4 * j + 1]), z = split(next[4 * j + 2]),
                      v = split(next[4 * j + 3]);
#pragma unroll
        for (ushort part = 0; part < Parts; ++part)
          *reinterpret_cast<threadgroup ushort4 *>(parts + part * kPlane + 4 * j) =
              ushort4(x[part], y[part], z[part], v[part]);
      }
    }
    if (step + 1 < steps && live_column) next = Eight<W>::load(w, (step + 1) * kStep + first, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owns_rows) {
      auto slice = a.template slice<kStep, kRowsPerSimdgroup>(step * kStep, 0);
      if (step & 1) {
        operation.run(slice, h1, high);
        if constexpr (Parts == 3) {
          operation.run(slice, m1, low);
          operation.run(slice, l1, low);
        }
      } else {
        operation.run(slice, h0, high);
        if constexpr (Parts == 3) {
          operation.run(slice, m0, low);
          operation.run(slice, l0, low);
        }
      }
    }
  }
  if (!owns_rows) return;
#pragma unroll
  for (ushort i = 0; i < high.get_capacity(); ++i) {
    if (!high.is_valid_element(i)) continue;
    const auto index = high.get_multidimensional_index(i);
    const uint row = first_row + index[1], column_out = col0 + index[0];
    if (row >= row0 && column_out < projection.output_size)
      projection.output[ulong(row) * projection.out_stride + projection.out_offset + column_out] = T(high[i] + low[i]);
  }
}

} // namespace gguf_float_na

static_assert(gguf_float_na::kStep % gguf_float_na::kPerThread == 0, "a thread stages whole runs of one column");

// Grid (the projections' ceil(output_size / GGUF_FLOAT_NA_COLUMNS) summed, ceil(rows / GGUF_FLOAT_NA_ROWS)), or with
// p.rows_first its transpose (ops::selectFloatPlan), GGUF_FLOAT_NA_THREADS threads; rows >= GGUF_FRAGMENT_ROWS,
// input_size a multiple of GGUF_FLOAT_NA_STEP (ops::floatAcceleratorRuns); named by the weights' and the output's
// types.
#define GGUF_FLOAT_NA_KERNEL(Name, W, T)                                                                       \
  kernel void Name(device bfloat *input [[buffer(0)]], device const uchar *weights0 [[buffer(1)]],            \
                   device T *output0 [[buffer(2)]], device const uchar *weights1 [[buffer(3)]],               \
                   device T *output1 [[buffer(4)]], constant GgufFloatParams &p [[buffer(5)]],                \
                   uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],   \
                   ushort lane [[thread_index_in_simdgroup]]) {                                               \
    threadgroup bfloat stage[2 * gguf_float_na::kBuffer<W>];                                                   \
    const uint2 at = p.rows_first ? tg.yx : tg;                                                               \
    gguf_float_na::project<W, T>(input,                                                                       \
                                 float_projection(p, at.x, gguf_float_na::kColumns, weights0, output0,        \
                                                  weights1, output1),                                         \
                                 p, at.y, sg, lane, stage);                                                   \
  }
GGUF_FLOAT_NA_KERNEL(gguf_float_na_f32_bf16, float, bfloat)
GGUF_FLOAT_NA_KERNEL(gguf_float_na_f32_f32, float, float)
GGUF_FLOAT_NA_KERNEL(gguf_float_na_bf16_bf16, bfloat, bfloat)
GGUF_FLOAT_NA_KERNEL(gguf_float_na_bf16_f32, bfloat, float)
// A quantized format's rows into fp32: gguf_float_na_<token>_f32.
#define GGUF_FLOAT_NA_NATIVE(f, F) GGUF_FLOAT_NA_KERNEL(gguf_float_na_##f##_f32, Native<F>, float)
GGUF_QUANTIZED_EMBEDDING_FORMATS(GGUF_FLOAT_NA_NATIVE)
#undef GGUF_FLOAT_NA_NATIVE
#undef GGUF_FLOAT_NA_KERNEL
