#include "metal/abi/KernelABI.h"
#include "metal/abi/Normalization.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/rms_inverse.h"

// Suffixes: _f32 weights, _e5/_e8 epsilon, _f32_input reads an fp32 residual stream, _f32_rows writes fp32 too.
// Wide rows load a register chunk per thread before the reduction, so cold weights arrive in one round trip.
constant constexpr uint kNormColumns = 32;
constant constexpr uint kNormVecs = kNormColumns / 4;
constant constexpr uint kNormThreads = 256;
constant constexpr uint kNormChunk = kNormThreads * kNormColumns;
constant constexpr uint kNormChunkVecs = kNormThreads * kNormVecs;
// Rows of at most eight values per thread stream instead: a chunk would leave most threads idle.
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

template <class V, class T>
inline bool norm_aligned(device T *p) {
  return (reinterpret_cast<ulong>(p) & (alignof(V) - 1ul)) == 0ul;
}

template <class T, class Src>
inline void load_norm_chunk4(device const Src *row, uint vecs, uint begin,
                             uint tid, thread vec<T, 4> (&x)[kNormVecs]) {
  for (uint i = 0; i < kNormVecs; ++i) {
    const uint v = begin + tid + kNormThreads * i;
    x[i] = v < vecs ? vec<T, 4>(row[v]) : vec<T, 4>(T(0.0f));
  }
}

// In column order, as rms_inverse adds them.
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

// `first` is the row's first chunk, already in registers.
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

// Each simdgroup writes pairs of 64-column spans into the output and its consumer's table.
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
  using InV = vec<In, 4>;
  using OutV = vec<Out, 4>;
  using WV = typename NormWeightVec<W>::Type;
  device const In *row_input = input + ulong(row) * width;
  device Out *row_output = output + ulong(row) * width;
  const bool vec4_ok = ((width & 3u) == 0u) && norm_aligned<InV>(row_input) &&
                       norm_aligned<WV>(weight) && norm_aligned<OutV>(row_output);
  if (width <= kNormStreamingWidth) {
    if (vec4_ok) {
      constexpr uint kStreamVecs = kNormStreamingWidth / (kNormThreads * 4);
      const uint vecs = width >> 2;
      device const InV *row_in4 = reinterpret_cast<device const InV *>(row_input);
      device const WV *weight4 = reinterpret_cast<device const WV *>(weight);
      device OutV *row_out4 = reinterpret_cast<device OutV *>(row_output);
      InV x[kStreamVecs];
      vec<W, 4> w[kStreamVecs];
      float sum = 0.0f;
      for (uint i = 0; i < kStreamVecs; ++i) {
        const uint v = thread_index + kNormThreads * i;
        x[i] = v < vecs ? row_in4[v] : InV(In(0.0f));
        w[i] = v < vecs ? vec<W, 4>(weight4[v]) : vec<W, 4>(W(0.0f));
        const float4 xf = float4(x[i]);
        sum += xf.x * xf.x + xf.y * xf.y + xf.z * xf.z + xf.w * xf.w;
      }
      const float inverse = rms_inverse_of_sums<8, Epsilon>(sum, width, reductions, thread_index, lane, simd_group);
      for (uint i = 0; i < kStreamVecs; ++i) {
        const uint v = thread_index + kNormThreads * i;
        if (v < vecs)
          row_out4[v] = OutV((float4(x[i]) * inverse) * float4(w[i]));
      }
      return;
    }
    const float inverse = rms_inverse<Epsilon>(row_input, width, reductions,
                                               thread_index, lane, simd_group);
    for (uint column = thread_index; column < width; column += kNormThreads)
      row_output[column] =
          Out((float(row_input[column]) * inverse) * float(weight[column]));
    return;
  }
  if (vec4_ok) {
    const uint vecs = width >> 2;
    device const InV *row_in4 = reinterpret_cast<device const InV *>(row_input);
    device const WV *weight4 = reinterpret_cast<device const WV *>(weight);
    device OutV *row_out4 = reinterpret_cast<device OutV *>(row_output);
    InV x[kNormVecs];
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
          row_out4[v] = OutV((float4(x[i]) * inverse_rms) * float4(w[i]));
      }
    }
    return;
  }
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
        row_output[column] =
            Out((float(x[i]) * inverse_rms) * float(w[i]));
    }
  }
}
// An epsilon other than RmsEpsilon comes last.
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
NORM_RMS(norm_rms_e5_f32, bfloat, bfloat, float, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_input_e5, float, bfloat, bfloat, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_input_e5_f32, float, bfloat, float, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_rows_e5, float, float, bfloat, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_rows_e5_f32, float, float, float, RmsEpsilonE5)
#undef NORM_RMS

// Adds the normed row to the fp32 residual stream in place; each thread stores only columns it alone reads.
// Returns its squares of the new values in norm_rms_row's order, `r` holding the last chunk.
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
template <class W>
inline bool norm_post_vec_ok(device const bfloat *row_values, device const W *weight,
                             device const float *row_stream, uint width) {
  using WV = typename NormWeightVec<W>::Type;
  return ((width & 3u) == 0u) && norm_aligned<bfloat4>(row_values) &&
         norm_aligned<WV>(weight) && norm_aligned<float4>(row_stream);
}

template <class W, class Epsilon>
inline void norm_rms_residual_row(device const bfloat *rows, device const W *weight, device float *stream,
                                  uint width, uint row, uint thread_index, uint lane, uint simd_group,
                                  threadgroup float *reductions) {
  using WV = typename NormWeightVec<W>::Type;
  device const bfloat *row_values = rows + ulong(row) * width;
  device float *row_stream = stream + ulong(row) * width;
  if (norm_post_vec_ok(row_values, weight, row_stream, width)) {
    float4 r4[kNormVecs];
    static_cast<void>(add_norm_to_stream4<W, Epsilon>(
        reinterpret_cast<device const bfloat4 *>(row_values),
        reinterpret_cast<device const WV *>(weight),
        reinterpret_cast<device float4 *>(row_stream), width, width >> 2,
        thread_index, lane, simd_group, reductions, r4));
    return;
  }
  float r[kNormColumns];
  static_cast<void>(add_norm_to_stream<W, Epsilon>(row_values, weight, row_stream, width,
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

// A sublayer's post norm onto the stream, then the next sublayer's norm of it, in one dispatch (addRmsResidualRms).
// Widths of whole 64-column spans.
struct NoTable {};
template <class Table, class W, class Post, class Next>
inline void norm_rms_residual_rms_row(device const bfloat *rows, device const W *post, device float *stream,
                                      device const W *next, device bfloat *output, device bfloat *table,
                                      device float *sums, uint width, uint row, uint tid, uint lane, uint sg,
                                      threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  using WV = typename NormWeightVec<W>::Type;
  device const bfloat *row_values = rows + ulong(row) * width;
  device float *row_stream = stream + ulong(row) * width;
  device bfloat *row_output = output + ulong(row) * width;
  const bool post_vec = norm_post_vec_ok(row_values, post, row_stream, width);
  const bool next_vec = metal::is_same<Table, NoTable>::value && ((width & 3u) == 0u) &&
                        norm_aligned<float4>(row_stream) && norm_aligned<WV>(next) &&
                        norm_aligned<bfloat4>(row_output);
  if (post_vec) {
    const uint vecs = width >> 2;
    device float4 *row_stream4 = reinterpret_cast<device float4 *>(row_stream);
    float4 r4[kNormVecs];
    const float sum = add_norm_to_stream4<W, Post>(
        reinterpret_cast<device const bfloat4 *>(row_values),
        reinterpret_cast<device const WV *>(post), row_stream4, width, vecs, tid, lane, sg, reductions, r4);
    if constexpr (metal::is_same<Table, NoTable>::value) {
      if (next_vec) {
        const float inverse_next = rms_inverse_of_sums<8, Next>(sum, width, reductions + 8, tid, lane, sg);
        device const WV *next4 = reinterpret_cast<device const WV *>(next);
        device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(row_output);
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
        return;
      }
      threadgroup_barrier(mem_flags::mem_device);
      float r[kNormColumns];
      W w[kNormColumns];
      load_norm_chunk(row_stream, width, 0, tid, r);
      const float inverse_next = rms_inverse_of<Next>(r, row_stream, width, reductions + 8, tid, lane, sg);
      for (uint begin = 0; begin < width; begin += kNormChunk) {
        if (begin)
          load_norm_chunk(row_stream, width, begin, tid, r);
        load_norm_chunk(next, width, begin, tid, w);
        for (uint i = 0; i < kNormColumns; ++i) {
          const uint column = begin + tid + kNormThreads * i;
          if (column < width)
            row_output[column] = bfloat((r[i] * inverse_next) * float(w[i]));
        }
      }
      return;
    } else {
      const float inverse_next = rms_inverse_of_sums<8, Next>(sum, width, reductions + 8, tid, lane, sg);
      threadgroup_barrier(mem_flags::mem_device);
      store_norm_spans<Table>(row_stream, next, output, table, sums, inverse_next, width, row, lane, sg);
      return;
    }
  }
  float r[kNormColumns];
  W w[kNormColumns];
  const float sum = add_norm_to_stream<W, Post>(row_values, post, row_stream, width, tid, lane, sg,
                                                reductions, r);
  if constexpr (metal::is_same<Table, NoTable>::value) {
    if (next_vec) {
      threadgroup_barrier(mem_flags::mem_device);
      const uint vecs = width >> 2;
      device const float4 *row_stream4 = reinterpret_cast<device const float4 *>(row_stream);
      device const WV *next4 = reinterpret_cast<device const WV *>(next);
      device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(row_output);
      float4 r4[kNormVecs];
      load_norm_chunk4(row_stream4, vecs, 0, tid, r4);
      const float inverse_next = rms_inverse_of4<Next>(r4, row_stream4, width, vecs, reductions + 8, tid, lane, sg);
      for (uint begin = 0; begin < vecs; begin += kNormChunkVecs) {
        if (begin)
          load_norm_chunk4(row_stream4, vecs, begin, tid, r4);
        vec<W, 4> w4[kNormVecs];
        load_norm_chunk4(next4, vecs, begin, tid, w4);
        for (uint i = 0; i < kNormVecs; ++i) {
          const uint v = begin + tid + kNormThreads * i;
          if (v < vecs)
            out4[v] = bfloat4((r4[i] * inverse_next) * float4(w4[i]));
        }
      }
      return;
    }
    const float inverse_next = rms_inverse_of_sums<8, Next>(sum, width, reductions + 8, tid, lane, sg);
    for (uint begin = 0; begin < width; begin += kNormChunk) {
      if (width > kNormChunk)
        load_norm_chunk(row_stream, width, begin, tid, r);
      load_norm_chunk(next, width, begin, tid, w);
      // Not shared with norm_rms_row: a common inline function would reorder that kernel's blocks.
      for (uint i = 0; i < kNormColumns; ++i) {
        const uint column = begin + tid + kNormThreads * i;
        if (column < width)
          row_output[column] = bfloat((r[i] * inverse_next) * float(w[i]));
      }
    }
  } else {
    const float inverse_next = rms_inverse_of_sums<8, Next>(sum, width, reductions + 8, tid, lane, sg);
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

// LayerNorm with bias of a row; the output may be the input.
template <typename Input, typename Output>
inline void norm_layer_row(
    device const Input *input,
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
    device const Input *row = input + ulong(group) * params.width;
    device Output *out = output + ulong(group) * params.width;

    float sum = 0.0f;
    for (uint column = thread_index; column < params.width; column += 256) {
        sum += float(row[column]);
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
        float centered = float(row[column]) - mean;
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
        float normalized = (float(row[column]) - mean) * inverse;
        out[column] = Output(normalized * float(weight[column]) +
                             float(bias[column]));
    }
}

#define NORM_LAYER(Name, Input, Output)                                       \
  kernel void Name(                                                           \
      device const Input *input [[buffer(0)]],                                \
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
NORM_LAYER(norm_layer, float, bfloat)
NORM_LAYER(norm_layer_f32, float, float)
NORM_LAYER(norm_layer_bf16_input, bfloat, bfloat)
#undef NORM_LAYER
// Loads each row once into threadgroup memory; the bits match every other norm. WV is bfloat4, or packed_float4
// for a GGUF's F32 weights, which may be only scalar-aligned; 4-byte-offset bf16 views fall back to scalar loads/stores.
static_assert(SPLASH_STAGED_NORM_WIDTH % 4 == 0, "the staged row is a whole number of vectors");
static_assert(SPLASH_STAGED_NORM_THREADS % 256 == 0, "rms_inverse's 256 threads are whole simdgroups");
template <class W>
inline void norm_rms_staged_row(device const bfloat *input, device const W *weight,
                                device bfloat *output, uint width, uint row, uint tid,
                                uint lane, uint sg, threadgroup bfloat4 *stage,
                                threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  using WV = typename NormWeightVec<W>::Type;
  const uint vectors = width / 4;
  device const bfloat *row_in = input + ulong(row) * width;
  device bfloat *row_out = output + ulong(row) * width;
  if (norm_aligned<bfloat4>(row_in) && norm_aligned<WV>(weight) && norm_aligned<bfloat4>(row_out)) {
    device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(row_in);
    device const WV *weight4 = reinterpret_cast<device const WV *>(weight);
    device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(row_out);
    for (uint column = tid; column < vectors; column += SPLASH_STAGED_NORM_THREADS)
      stage[column] = in4[column];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The first 256 threads reduce the row, as in rms_inverse.
    const float sum = tid < 256 ? row_squares((threadgroup const bfloat *)stage, width, tid) : 0.0f;
    const float inverse = rms_inverse_of_sums(sum, width, reductions, tid, lane, sg);
    for (uint column = tid; column < vectors; column += SPLASH_STAGED_NORM_THREADS)
      out4[column] = bfloat4((float4(stage[column]) * inverse) * float4(weight4[column]));
    return;
  }
  for (uint column = tid; column < vectors; column += SPLASH_STAGED_NORM_THREADS) {
    const uint k = column * 4;
    stage[column] = bfloat4(row_in[k], row_in[k + 1], row_in[k + 2], row_in[k + 3]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sum = tid < 256 ? row_squares((threadgroup const bfloat *)stage, width, tid) : 0.0f;
  const float inverse = rms_inverse_of_sums(sum, width, reductions, tid, lane, sg);
  for (uint column = tid; column < vectors; column += SPLASH_STAGED_NORM_THREADS) {
    const uint k = column * 4;
    const float4 wv = float4(float(weight[k]), float(weight[k + 1]), float(weight[k + 2]), float(weight[k + 3]));
    const bfloat4 outv = bfloat4((float4(stage[column]) * inverse) * wv);
    row_out[k] = outv.x;
    row_out[k + 1] = outv.y;
    row_out[k + 2] = outv.z;
    row_out[k + 3] = outv.w;
  }
}
#define NORM_RMS_STAGED(Name, W) \
  kernel void Name(device const bfloat *input [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device bfloat *output [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup bfloat4 stage[SPLASH_STAGED_NORM_WIDTH / 4]; \
    threadgroup float reductions[SPLASH_STAGED_NORM_THREADS / 32]; \
    norm_rms_staged_row(input, weight, output, width, row, tid, lane, sg, stage, reductions); \
  }
NORM_RMS_STAGED(norm_rms_staged, bfloat)
NORM_RMS_STAGED(norm_rms_staged_f32, float)
#undef NORM_RMS_STAGED

// Writes the plain output and, from the same rounded values, the consumer's matrix operand table.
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
NORM_RMS_TABLE(norm_rms_table16_decode, gguf_sg::Table16, bfloat, bfloat)
NORM_RMS_TABLE(norm_rms_table16_decode_f32, gguf_sg::Table16, bfloat, float)
NORM_RMS_TABLE(norm_rms_table16_decode_e5, gguf_sg::Table16, bfloat, bfloat, RmsEpsilonE5)
NORM_RMS_TABLE(norm_rms_table16_decode_e5_f32, gguf_sg::Table16, bfloat, float, RmsEpsilonE5)
NORM_RMS_TABLE(norm_rms_table16_decode_f32_input_e5_f32, gguf_sg::Table16, float, float, RmsEpsilonE5)
#undef NORM_RMS_TABLE
