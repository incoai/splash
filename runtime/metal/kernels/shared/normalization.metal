#include "metal/abi/KernelABI.h"
#include "metal/abi/Normalization.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/rms_inverse.h"

// Every norm reads its weights in their stored type W: bfloat for an MLX
// target's and the draft's, float for a GGUF's F32 norms (the _f32 entry
// points). Both widen to fp32 exactly, so W changes only the loads. Its
// epsilon is a value of its entry point too (Epsilon, rms_inverse.h):
// kRmsEpsilon, or that of an entry named for another (_e5, _e8). Its rows are
// bf16, or for a target whose residual stream is fp32 (Muse Glimmer's), fp32
// rows of that stream: an entry named _f32_input reads them into bf16 normed
// rows, one named _f32_rows writes fp32 rows too (the token norm, in place).
//
// Wide decode norms hold their row in registers, kNormChunk columns at a time:
// 256 threads of kNormColumns columns each, one chunk for every hidden size
// in use. The first chunk's input and weight loads are all issued before the
// reduction instead of per output iteration, so the (cold) weights arrive in
// one round trip: a chain of eight-row norms of 5120 runs up to 3.3x faster
// with the same bits.
constant constexpr uint kNormColumns = 32;
constant constexpr uint kNormVecs = kNormColumns / 4;
constant constexpr uint kNormThreads = 256;
constant constexpr uint kNormChunk = kNormThreads * kNormColumns;
constant constexpr uint kNormChunkVecs = kNormThreads * kNormVecs;
// Rows of at most eight values per thread stream instead: a chunk would leave
// most of the 256 threads idle (a 2048-wide row fills 64): ~25% slower on the
// 35B's MoE-input norms. Both paths give the same bits.
constant constexpr uint kNormStreamingWidth = kNormThreads * 8;

// Columns begin + tid + 256 i of a row, zero past its end.
template <class T>
inline void load_norm_chunk(device const T *row, uint width, uint begin,
                            uint tid, thread T (&x)[kNormColumns]) {
  for (uint i = 0; i < kNormColumns; ++i) {
    const uint column = begin + tid + kNormThreads * i;
    x[i] = column < width ? row[column] : T(0.0f);
  }
}

template <class T>
struct NormWeightVec {
  using Type = vec<T, 4>;
};
template <>
struct NormWeightVec<float> {
  using Type = packed_float4;
};

template <class T, class Src>
inline void load_norm_chunk4(device const Src *row, uint vecs, uint begin,
                             uint tid, thread vec<T, 4> (&x)[kNormVecs]) {
  for (uint i = 0; i < kNormVecs; ++i) {
    const uint v = begin + tid + kNormThreads * i;
    x[i] = v < vecs ? vec<T, 4>(row[v]) : vec<T, 4>(T(0.0f));
  }
}

// The thread's squares in column order, as rms_inverse adds them (zeros past
// the row's end add nothing).
template <class T>
inline float add_squares(thread const T (&x)[kNormColumns], float sum) {
#pragma clang fp reassociate(off)
  for (uint i = 0; i < kNormColumns; ++i) {
    const float value = float(x[i]);
    sum += value * value;
  }
  return sum;
}

template <class T>
inline float add_squares4(thread const vec<T, 4> (&x)[kNormVecs], float sum) {
#pragma clang fp reassociate(off)
  for (uint i = 0; i < kNormVecs; ++i) {
    const float4 v = float4(x[i]);
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  return sum;
}

// The row's inverse RMS from its first chunk (in registers) and the rest.
template <class Epsilon = RmsEpsilon, class T>
inline float rms_inverse_of(thread const T (&first)[kNormColumns],
                            device const T *row, uint width,
                            threadgroup float *reductions, uint tid, uint lane,
                            uint sg) {
  float sum = add_squares(first, 0.0f);
  for (uint begin = kNormChunk; begin < width; begin += kNormChunk) {
    T x[kNormColumns];
    load_norm_chunk(row, width, begin, tid, x);
    sum = add_squares(x, sum);
  }
  return rms_inverse_of_sums<8, Epsilon>(sum, width, reductions, tid, lane, sg);
}

template <class Epsilon = RmsEpsilon, class T>
inline float rms_inverse_of4(thread const vec<T, 4> (&first)[kNormVecs],
                             device const vec<T, 4> *row, uint width, uint vecs,
                             threadgroup float *reductions, uint tid, uint lane,
                             uint sg) {
  float sum = add_squares4(first, 0.0f);
  for (uint begin = kNormChunkVecs; begin < vecs; begin += kNormChunkVecs) {
    vec<T, 4> x[kNormVecs];
    load_norm_chunk4(row, vecs, begin, tid, x);
    sum = add_squares4(x, sum);
  }
  return rms_inverse_of_sums<8, Epsilon>(sum, width, reductions, tid, lane, sg);
}

// A row's norm by pairs of each simdgroup's 64-column spans into its output
// and its consumer's table (Table): norm_rms_table's streaming path, and the
// fused norm's (norm_rms_residual_rms_row).
template <class Table, class In, class W>
inline void store_norm_spans(device const In *row_input, device const W *weight, device bfloat *output,
                             device bfloat *table, device float *sums, float inverse, uint width, uint row,
                             uint lane, uint sg) {
#pragma clang fp reassociate(off)
  for (uint g = sg; g < width / 64; g += 8) {
    const uint k = g * 64 + lane * 2;
    const bfloat a = bfloat((float(row_input[k]) * inverse) * float(weight[k]));
    const bfloat b = bfloat((float(row_input[k + 1]) * inverse) * float(weight[k + 1]));
    output[row * width + k] = a;
    output[row * width + k + 1] = b;
    Table::write(table + ulong(row / 8) * width * 8,
                 sums + ulong(row / 8) * Table::sums_per_tile(width),
                 width, g, row % 8, lane, a, b);
  }
}

template <class In, class Out, class W, class Epsilon = RmsEpsilon>
inline void norm_rms_row(device const In *input, device const W *weight,
                         device Out *output, uint width, uint row,
                         uint thread_index, uint lane, uint simd_group,
                         threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  if (width <= kNormStreamingWidth) {
    if ((width & 3u) == 0) {
      constexpr uint kStreamVecs = kNormStreamingWidth / (kNormThreads * 4);
      const uint vecs = width >> 2;
      using WV = typename NormWeightVec<W>::Type;
      device const vec<In, 4> *row_in4 = reinterpret_cast<device const vec<In, 4> *>(input + ulong(row) * width);
      device const WV *weight4 = reinterpret_cast<device const WV *>(weight);
      device vec<Out, 4> *row_out4 = reinterpret_cast<device vec<Out, 4> *>(output + ulong(row) * width);
      vec<In, 4> x[kStreamVecs];
      vec<W, 4> w[kStreamVecs];
      float sum = 0.0f;
      for (uint i = 0; i < kStreamVecs; ++i) {
        const uint v = thread_index + kNormThreads * i;
        x[i] = v < vecs ? row_in4[v] : vec<In, 4>(In(0.0f));
        w[i] = v < vecs ? vec<W, 4>(weight4[v]) : vec<W, 4>(W(0.0f));
        const float4 xf = float4(x[i]);
        sum += xf.x * xf.x + xf.y * xf.y + xf.z * xf.z + xf.w * xf.w;
      }
      const float inverse = rms_inverse_of_sums<8, Epsilon>(sum, width, reductions, thread_index, lane, simd_group);
      for (uint i = 0; i < kStreamVecs; ++i) {
        const uint v = thread_index + kNormThreads * i;
        if (v < vecs)
          row_out4[v] = vec<Out, 4>((float4(x[i]) * inverse) * float4(w[i]));
      }
      return;
    }
    const float inverse = rms_inverse<Epsilon>(input + row * width, width, reductions,
                                               thread_index, lane, simd_group);
    for (uint column = thread_index; column < width; column += kNormThreads)
      output[row * width + column] =
          Out((float(input[row * width + column]) * inverse) * float(weight[column]));
    return;
  }
  if ((width & 3u) == 0) {
    const uint vecs = width >> 2;
    using WV = typename NormWeightVec<W>::Type;
    device const vec<In, 4> *row_in4 = reinterpret_cast<device const vec<In, 4> *>(input + ulong(row) * width);
    device const WV *weight4 = reinterpret_cast<device const WV *>(weight);
    device vec<Out, 4> *row_out4 = reinterpret_cast<device vec<Out, 4> *>(output + ulong(row) * width);
    vec<In, 4> x[kNormVecs];
    vec<W, 4> w[kNormVecs];
    load_norm_chunk4(row_in4, vecs, 0, thread_index, x);
    load_norm_chunk4(weight4, vecs, 0, thread_index, w);
    const float inverse_rms = rms_inverse_of4<Epsilon>(x, row_in4, width, vecs, reductions,
                                                       thread_index, lane, simd_group);
    for (uint begin = 0; begin < vecs; begin += kNormChunkVecs) {
      if (begin) {
        load_norm_chunk4(row_in4, vecs, begin, thread_index, x);
        load_norm_chunk4(weight4, vecs, begin, thread_index, w);
      }
      for (uint i = 0; i < kNormVecs; ++i) {
        const uint v = begin + thread_index + kNormThreads * i;
        if (v < vecs)
          row_out4[v] = vec<Out, 4>((float4(x[i]) * inverse_rms) * float4(w[i]));
      }
    }
    return;
  }
  device const In *row_input = input + row * width;
  In x[kNormColumns];
  W w[kNormColumns];
  load_norm_chunk(row_input, width, 0, thread_index, x);
  load_norm_chunk(weight, width, 0, thread_index, w);
  const float inverse_rms = rms_inverse_of<Epsilon>(x, row_input, width, reductions,
                                                    thread_index, lane, simd_group);
  for (uint begin = 0; begin < width; begin += kNormChunk) {
    if (begin) {
      load_norm_chunk(row_input, width, begin, thread_index, x);
      load_norm_chunk(weight, width, begin, thread_index, w);
    }
    for (uint i = 0; i < kNormColumns; ++i) {
      const uint column = begin + thread_index + kNormThreads * i;
      if (column < width)
        output[row * width + column] =
            Out((float(x[i]) * inverse_rms) * float(w[i]));
    }
  }
}
// An entry of another epsilon than RmsEpsilon names it last.
#define NORM_RMS(Name, In, Out, W, ...) \
  kernel void Name(device const In *input [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device Out *output [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[8]; \
    norm_rms_row<In, Out, W, ##__VA_ARGS__>(input, weight, output, width, row, tid, lane, sg, reductions); \
  }
NORM_RMS(norm_rms, bfloat, bfloat, bfloat)
NORM_RMS(norm_rms_f32, bfloat, bfloat, float)
NORM_RMS(norm_rms_e5, bfloat, bfloat, bfloat, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_input_e5_f32, float, bfloat, float, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_rows_e5_f32, float, float, float, RmsEpsilonE5)
#undef NORM_RMS

// The norm that ends a sublayer on its residual (ops/Normalization.hpp,
// addRmsResidual): a row of `rows`, a projection's bf16 output, normed and
// weighted, added to its row of `stream`, the fp32 residual stream, in place:
// the stream is never rounded. Every width takes the register path: a thread
// holds its columns of a chunk of the row, of the weights and of the stream
// before the reduction, as norm_rms_row does, and stores those columns alone,
// so each value a thread reads of the stream is one that no thread has
// written. Returns the thread's squares of the stream's new values in
// norm_rms_row's order, which `r` holds the last chunk of: the fused norm's
// (norm_rms_residual_rms_row); norm_rms_residual_row reads neither.
template <class W, class Epsilon>
inline float add_norm_to_stream(device const bfloat *row_values, device const W *weight, device float *row_stream,
                                uint width, uint thread_index, uint lane, uint simd_group,
                                threadgroup float *reductions, thread float (&r)[kNormColumns]) {
#pragma clang fp reassociate(off)
  bfloat x[kNormColumns];
  W w[kNormColumns];
  load_norm_chunk(row_values, width, 0, thread_index, x);
  load_norm_chunk(weight, width, 0, thread_index, w);
  load_norm_chunk(row_stream, width, 0, thread_index, r);
  const float inverse_rms = rms_inverse_of<Epsilon>(x, row_values, width, reductions,
                                                    thread_index, lane, simd_group);
  float sum = 0.0f;
  for (uint begin = 0; begin < width; begin += kNormChunk) {
    if (begin) {
      load_norm_chunk(row_values, width, begin, thread_index, x);
      load_norm_chunk(weight, width, begin, thread_index, w);
      load_norm_chunk(row_stream, width, begin, thread_index, r);
    }
    // Past the row's end every operand is zero, and so is the sum.
    for (uint i = 0; i < kNormColumns; ++i) {
      r[i] = r[i] + (float(x[i]) * inverse_rms) * float(w[i]);
      const uint column = begin + thread_index + kNormThreads * i;
      if (column < width)
        row_stream[column] = r[i];
    }
    sum = add_squares(r, sum);
  }
  return sum;
}
template <class W, class Epsilon>
inline float add_norm_to_stream4(device const bfloat4 *row_values, device const typename NormWeightVec<W>::Type *weight,
                                 device float4 *row_stream, uint width, uint vecs, uint thread_index, uint lane,
                                 uint simd_group, threadgroup float *reductions, thread float4 (&r)[kNormVecs]) {
#pragma clang fp reassociate(off)
  bfloat4 x[kNormVecs];
  vec<W, 4> w[kNormVecs];
  load_norm_chunk4(row_values, vecs, 0, thread_index, x);
  load_norm_chunk4(weight, vecs, 0, thread_index, w);
  load_norm_chunk4(row_stream, vecs, 0, thread_index, r);
  const float inverse_rms = rms_inverse_of4<Epsilon>(x, row_values, width, vecs, reductions,
                                                     thread_index, lane, simd_group);
  float sum = 0.0f;
  for (uint begin = 0; begin < vecs; begin += kNormChunkVecs) {
    if (begin) {
      load_norm_chunk4(row_values, vecs, begin, thread_index, x);
      load_norm_chunk4(weight, vecs, begin, thread_index, w);
      load_norm_chunk4(row_stream, vecs, begin, thread_index, r);
    }
    for (uint i = 0; i < kNormVecs; ++i) {
      r[i] = r[i] + (float4(x[i]) * inverse_rms) * float4(w[i]);
      const uint v = begin + thread_index + kNormThreads * i;
      if (v < vecs)
        row_stream[v] = r[i];
    }
    sum = add_squares4(r, sum);
  }
  return sum;
}
template <class W, class Epsilon>
inline void norm_rms_residual_row(device const bfloat *rows, device const W *weight, device float *stream,
                                  uint width, uint row, uint thread_index, uint lane, uint simd_group,
                                  threadgroup float *reductions) {
  if ((width & 3u) == 0) {
    float4 r4[kNormVecs];
    static_cast<void>(add_norm_to_stream4<W, Epsilon>(
        reinterpret_cast<device const bfloat4 *>(rows + ulong(row) * width),
        reinterpret_cast<device const typename NormWeightVec<W>::Type *>(weight),
        reinterpret_cast<device float4 *>(stream + ulong(row) * width), width, width >> 2,
        thread_index, lane, simd_group, reductions, r4));
    return;
  }
  float r[kNormColumns];
  static_cast<void>(add_norm_to_stream<W, Epsilon>(rows + row * width, weight, stream + row * width, width,
                                                   thread_index, lane, simd_group, reductions, r));
}
#define NORM_RMS_RESIDUAL(Name, W, Epsilon) \
  kernel void Name(device const bfloat *rows [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device float *stream [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[8]; \
    norm_rms_residual_row<W, Epsilon>(rows, weight, stream, width, row, tid, lane, sg, reductions); \
  }
NORM_RMS_RESIDUAL(norm_rms_residual_e8_f32, float, RmsEpsilonE8)
#undef NORM_RMS_RESIDUAL

// The norm that ends a sublayer on the fp32 stream and the norm the next
// sublayer reads of it, in one dispatch that reads the row once
// (ops/Normalization.hpp, addRmsResidualRms), the two kernels it fuses'
// expressions in their order (the same bits but where the compiler contracts
// them otherwise): the row's post norm (Post) added to the stream in
// place, as norm_rms_residual_row adds it, each thread its columns of the
// register path, whose new values it squares in norm_rms_row's order; then
// the stream's weighted RMS norm (Next) into bf16 rows, as norm_rms_row's
// register path stores them, from those registers, or with a Table through
// norm_rms_table's streaming path's stores (store_norm_spans): by
// pairs of each simdgroup's 64-column spans, which read back the stream the
// threadgroup wrote once a device barrier of the threadgroup orders it. A
// chunk past the first is read again from the stream. Widths of whole spans.
struct NoTable {};
template <class Table, class W, class Post, class Next>
inline void norm_rms_residual_rms_row(device const bfloat *rows, device const W *post, device float *stream,
                                      device const W *next, device bfloat *output, device bfloat *table,
                                      device float *sums, uint width, uint row, uint tid, uint lane, uint sg,
                                      threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  device float *row_stream = stream + ulong(row) * width;
  if ((width & 3u) == 0) {
    const uint vecs = width >> 2;
    using WV = typename NormWeightVec<W>::Type;
    device float4 *row_stream4 = reinterpret_cast<device float4 *>(row_stream);
    float4 r4[kNormVecs];
    const float sum = add_norm_to_stream4<W, Post>(
        reinterpret_cast<device const bfloat4 *>(rows + ulong(row) * width),
        reinterpret_cast<device const WV *>(post), row_stream4, width, vecs, tid, lane, sg, reductions, r4);
    const float inverse_next = rms_inverse_of_sums<8, Next>(sum, width, reductions + 8, tid, lane, sg);
    if constexpr (metal::is_same<Table, NoTable>::value) {
      device const WV *next4 = reinterpret_cast<device const WV *>(next);
      device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(output + ulong(row) * width);
      for (uint begin = 0; begin < vecs; begin += kNormChunkVecs) {
        if (vecs > kNormChunkVecs)
          load_norm_chunk4(row_stream4, vecs, begin, tid, r4);
        vec<W, 4> w4[kNormVecs];
        load_norm_chunk4(next4, vecs, begin, tid, w4);
        for (uint i = 0; i < kNormVecs; ++i) {
          const uint v = begin + tid + kNormThreads * i;
          if (v < vecs)
            out4[v] = bfloat4((r4[i] * inverse_next) * float4(w4[i]));
        }
      }
    } else {
      threadgroup_barrier(mem_flags::mem_device);
      store_norm_spans<Table>(row_stream, next, output, table, sums, inverse_next, width, row, lane, sg);
    }
    return;
  }
  float r[kNormColumns];
  W w[kNormColumns];
  const float sum = add_norm_to_stream<W, Post>(rows + ulong(row) * width, post, row_stream, width, tid, lane, sg,
                                                reductions, r);
  const float inverse_next = rms_inverse_of_sums<8, Next>(sum, width, reductions + 8, tid, lane, sg);
  if constexpr (metal::is_same<Table, NoTable>::value) {
    for (uint begin = 0; begin < width; begin += kNormChunk) {
      if (width > kNormChunk)
        load_norm_chunk(row_stream, width, begin, tid, r);
      load_norm_chunk(next, width, begin, tid, w);
      // norm_rms_row's register path's stores, as they are there: an inline
      // function of them both would reorder norm_rms_row's blocks, every
      // family's.
      for (uint i = 0; i < kNormColumns; ++i) {
        const uint column = begin + tid + kNormThreads * i;
        if (column < width)
          output[row * width + column] = bfloat((r[i] * inverse_next) * float(w[i]));
      }
    }
  } else {
    threadgroup_barrier(mem_flags::mem_device);
    store_norm_spans<Table>(row_stream, next, output, table, sums, inverse_next, width, row, lane, sg);
  }
}
#define NORM_RMS_RESIDUAL_RMS_ARGUMENTS(W) \
  device const bfloat *rows [[buffer(0)]], device const W *post [[buffer(1)]], device float *stream [[buffer(2)]], \
      device const W *next [[buffer(3)]], device bfloat *output [[buffer(4)]]
#define NORM_RMS_RESIDUAL_RMS_THREADS \
  uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
#define NORM_RMS_RESIDUAL_RMS(Name, W, Post, Next) \
  kernel void Name(NORM_RMS_RESIDUAL_RMS_ARGUMENTS(W), constant uint &width [[buffer(5)]], \
                   NORM_RMS_RESIDUAL_RMS_THREADS) { \
    threadgroup float reductions[16]; \
    norm_rms_residual_rms_row<NoTable, W, Post, Next>(rows, post, stream, next, output, nullptr, nullptr, width, row, \
                                                      tid, lane, sg, reductions); \
  }
#define NORM_RMS_RESIDUAL_RMS_TABLE(Name, Table, W, Post, Next) \
  kernel void Name(NORM_RMS_RESIDUAL_RMS_ARGUMENTS(W), device bfloat *table [[buffer(5)]], \
                   device float *sums [[buffer(6)]], constant uint &width [[buffer(7)]], \
                   NORM_RMS_RESIDUAL_RMS_THREADS) { \
    threadgroup float reductions[16]; \
    norm_rms_residual_rms_row<Table, W, Post, Next>(rows, post, stream, next, output, table, sums, width, row, tid, \
                                                    lane, sg, reductions); \
  }
// Muse Glimmer's: post norms of 1e-8, norms of 1e-5, F32 weights.
NORM_RMS_RESIDUAL_RMS(norm_rms_residual_e8_rms_e5_f32, float, RmsEpsilonE8, RmsEpsilonE5)
NORM_RMS_RESIDUAL_RMS_TABLE(norm_rms_residual_e8_rms_table16_decode_e5_f32, gguf_sg::Table16, float, RmsEpsilonE8,
                            RmsEpsilonE5)
#undef NORM_RMS_RESIDUAL_RMS_TABLE
#undef NORM_RMS_RESIDUAL_RMS
#undef NORM_RMS_RESIDUAL_RMS_THREADS
#undef NORM_RMS_RESIDUAL_RMS_ARGUMENTS

// LayerNorm with bias of an fp32 row, a tower's residual stream
// (ops/Normalization.hpp, addLayer): fp32 mean and variance over the row,
// one threadgroup of 256 threads per row, into bf16 rows (norm_layer), or
// into fp32 rows (norm_layer_f32) that may be its input's: each thread
// writes only the values it reads after the row's statistics (Inkling 2's
// LayerNorm before its tower's blocks, which starts its residual stream).
template <typename Output>
inline void norm_layer_row(
    device const float *input,
    device const bfloat *weight,
    device const bfloat *bias,
    device Output *output,
    constant LayerNormParams &params,
    uint group,
    uint thread_index,
    uint simd_lane,
    uint simd_group,
    threadgroup float *reductions)
{
    device const float *row = input + ulong(group) * params.width;
    device Output *out = output + ulong(group) * params.width;

    float sum = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256) {
        sum += row[column];
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) reductions[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) total += reductions[i];
    float mean = total / float(params.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float squares = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256) {
        float centered = row[column] - mean;
        squares += centered * centered;
    }
    squares = simd_sum(squares);
    if (simd_lane == 0) reductions[simd_group] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float variance = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) variance += reductions[i];
    variance /= float(params.width);
    float inverse = rsqrt(variance + params.epsilon);

    for (uint column = thread_index; column < params.width; column += 256) {
        float normalized = (row[column] - mean) * inverse;
        out[column] = Output(normalized * float(weight[column]) +
                             float(bias[column]));
    }
}

#define NORM_LAYER(Name, Output)                                              \
  kernel void Name(                                                           \
      device const float *input [[buffer(0)]],                                \
      device const bfloat *weight [[buffer(1)]],                              \
      device const bfloat *bias [[buffer(2)]],                                \
      device Output *output [[buffer(3)]],                                    \
      constant LayerNormParams &params [[buffer(4)]],                         \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint simd_lane [[thread_index_in_simdgroup]],                           \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[8];                                          \
    norm_layer_row(input, weight, bias, output, params, group, thread_index,  \
                   simd_lane, simd_group, reductions);                        \
  }
NORM_LAYER(norm_layer, bfloat)
NORM_LAYER(norm_layer_f32, float)
#undef NORM_LAYER
// Plain norms of few rows of at most 2048 columns (ops/Normalization.cpp)
// load each row once into threadgroup memory, a vector per thread of a
// 1024-thread group, and scale it from there instead of reading it from
// device memory twice as norm_rms does. The reduction is rms_inverse's over
// the first 256 threads, so the bits match every other norm. On 2048-column
// rows, up to 64 rows (SPLASH_STAGED_NORM_ROWS), that is 1.3-2.6x faster than
// norm_rms on chains of dependent norms with DRAM-cold weights; from 128 rows
// on, norm_rms's 256-thread groups overlap and match or beat it, and on
// 5120-column rows it does not beat the register path. WV is the weights'
// vector type: bfloat4, or packed_float4 for a GGUF's F32 norms, which assume
// no more than scalar alignment.
static_assert(SPLASH_STAGED_NORM_WIDTH % 4 == 0, "the staged row is a whole number of vectors");
static_assert(SPLASH_STAGED_NORM_THREADS % 256 == 0, "rms_inverse's 256 threads are whole simdgroups");
template <class WV>
inline void norm_rms_staged_row(device const bfloat4 *input, device const WV *weight,
                                device bfloat4 *output, uint width, uint row, uint tid,
                                uint lane, uint sg, threadgroup bfloat4 *stage,
                                threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  const uint vectors = width / 4;
  for (uint column = tid; column < vectors; column += SPLASH_STAGED_NORM_THREADS)
    stage[column] = input[row * vectors + column];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The first 256 threads reduce the row as rms_inverse does; the other
  // simdgroups' partials are zero and unread.
  const float sum = tid < 256 ? row_squares((threadgroup const bfloat *)stage, width, tid) : 0.0f;
  const float inverse = rms_inverse_of_sums(sum, width, reductions, tid, lane, sg);
  for (uint column = tid; column < vectors; column += SPLASH_STAGED_NORM_THREADS)
    output[row * vectors + column] = bfloat4((float4(stage[column]) * inverse) * float4(weight[column]));
}
#define NORM_RMS_STAGED(Name, WV) \
  kernel void Name(device const bfloat4 *input [[buffer(0)]], \
      device const WV *weight [[buffer(1)]], device bfloat4 *output [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup bfloat4 stage[SPLASH_STAGED_NORM_WIDTH / 4]; \
    threadgroup float reductions[SPLASH_STAGED_NORM_THREADS / 32]; \
    norm_rms_staged_row(input, weight, output, width, row, tid, lane, sg, stage, reductions); \
  }
NORM_RMS_STAGED(norm_rms_staged, bfloat4)
NORM_RMS_STAGED(norm_rms_staged_f32, packed_float4)
#undef NORM_RMS_STAGED

// Keep the ordinary output for non-matrix consumers, and emit the consumer's
// matrix operand table (Table: gguf_sg::Table16) from the same rounded bfloat
// values. No additional dispatch is needed. The table takes a simdgroup per
// 64-column span, so the first chunk's span pairs are loaded (L2-hot input,
// weights) alongside the reduction's columns.
template <class Table, class Epsilon = RmsEpsilon, class W, class In>
inline void norm_rms_table(device const In *input, device const W *weight,
                           device bfloat *output, device bfloat *table, device float *sums,
                           uint width, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  if (width <= kNormStreamingWidth) {
    device const In *row_input = input + row * width;
    const float inverse = rms_inverse<Epsilon>(row_input, width, reductions, tid, lane, sg);
    store_norm_spans<Table>(row_input, weight, output, table, sums, inverse, width, row, lane, sg);
    return;
  }
  constexpr uint Spans = kNormChunk / 64 / 8;  // per simdgroup and chunk
  device const In *row_input = input + row * width;
  In x[kNormColumns];
  load_norm_chunk(row_input, width, 0, tid, x);
  vec<In, 2> in[Spans];
  vec<W, 2> w[Spans];
  const auto load_spans = [&](uint begin) {
    for (uint j = 0; j < Spans; ++j) {
      const uint k = begin + (sg + 8 * j) * 64 + lane * 2;
      in[j] = k < width ? vec<In, 2>(row_input[k], row_input[k + 1]) : vec<In, 2>(In(0.0f));
      w[j] = k < width ? vec<W, 2>(weight[k], weight[k + 1]) : vec<W, 2>(W(0.0f));
    }
  };
  load_spans(0);
  const float inverse = rms_inverse_of<Epsilon>(x, row_input, width, reductions, tid, lane, sg);
  for (uint begin = 0; begin < width; begin += kNormChunk) {
    if (begin)
      load_spans(begin);
    for (uint j = 0; j < Spans; ++j) {
      const uint k = begin + (sg + 8 * j) * 64 + lane * 2;
      if (k >= width)
        break;
      const bfloat a = bfloat((float(in[j].x) * inverse) * float(w[j].x));
      const bfloat b = bfloat((float(in[j].y) * inverse) * float(w[j].y));
      output[row * width + k] = a;
      output[row * width + k + 1] = b;
      Table::write(table + ulong(row / 8) * width * 8,
                   sums + ulong(row / 8) * Table::sums_per_tile(width), width, k / 64, row % 8, lane,
                   a, b);
    }
  }
}
#define NORM_RMS_TABLE(Name, Table, In, W, ...) \
  kernel void Name(device const In *input [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device bfloat *output [[buffer(2)]], \
      device bfloat *table [[buffer(3)]], device float *sums [[buffer(4)]], \
      constant uint &width [[buffer(5)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[8]; \
    norm_rms_table<Table, ##__VA_ARGS__>(input, weight, output, table, sums, width, row, tid, lane, sg, \
                                         reductions); \
  }
// Table16 feeds the register-tile projections, from a GGUF target's F32 norms and from an MLX target's and the
// draft's bf16 norms.
NORM_RMS_TABLE(norm_rms_table16_decode, gguf_sg::Table16, bfloat, bfloat)
NORM_RMS_TABLE(norm_rms_table16_decode_f32, gguf_sg::Table16, bfloat, float)
NORM_RMS_TABLE(norm_rms_table16_decode_e5, gguf_sg::Table16, bfloat, bfloat, RmsEpsilonE5)
NORM_RMS_TABLE(norm_rms_table16_decode_f32_input_e5_f32, gguf_sg::Table16, float, float, RmsEpsilonE5)
#undef NORM_RMS_TABLE
