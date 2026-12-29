#include "metal/abi/KernelABI.h"
#include "metal/abi/Normalization.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/rms_inverse.h"

// Suffixes: _f32 weights, _e5/_e8 epsilon, _f32_input reads an fp32 residual stream, _f32_rows writes fp32 too.
// Wide rows load a register chunk per thread before the reduction, so cold weights arrive in one round trip.
constant constexpr uint kNormColumns = 32;
constant constexpr uint kNormThreads = 256;
constant constexpr uint kNormChunk = kNormThreads * kNormColumns;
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
  if (width <= kNormStreamingWidth) {
    const float inverse = rms_inverse<Epsilon>(input + row * width, width, reductions,
                                               thread_index, lane, simd_group);
    for (uint column = thread_index; column < width; column += kNormThreads)
      output[row * width + column] =
          Out((float(input[row * width + column]) * inverse) * float(weight[column]));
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
inline void norm_rms_residual_row(device const bfloat *rows, device const W *weight, device float *stream,
                                  uint width, uint row, uint thread_index, uint lane, uint simd_group,
                                  threadgroup float *reductions) {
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

// A sublayer's post norm onto the stream, then the next sublayer's norm of it, in one dispatch (addRmsResidualRms).
// Widths of whole 64-column spans.
struct NoTable {};
template <class Table, class W, class Post, class Next>
inline void norm_rms_residual_rms_row(device const bfloat *rows, device const W *post, device float *stream,
                                      device const W *next, device bfloat *output, device bfloat *table,
                                      device float *sums, uint width, uint row, uint tid, uint lane, uint sg,
                                      threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  device float *row_stream = stream + ulong(row) * width;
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
      // Not shared with norm_rms_row: a common inline function would reorder that kernel's blocks.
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
// Staged vector path for norm_rms_residual_rms (width <= SPLASH_STAGED_RESIDUAL_NORM_WIDTH, whole 64-column spans).
// Keeps the exact 256-thread row_squares reduction order while replacing scalar register-spilling chunks with
// coalesced bfloat4/packed_float4 loads and optional fused int8 quantization directly from threadgroup memory.
static_assert(SPLASH_STAGED_RESIDUAL_NORM_WIDTH % 64 == 0, "the staged residual norm width is whole 64-column spans");
static_assert(SPLASH_STAGED_RESIDUAL_NORM_THREADS % 256 == 0, "rms_inverse's 256 threads are whole simdgroups");

union ResidualNormStage {
  bfloat4 x[SPLASH_STAGED_RESIDUAL_NORM_WIDTH / 4];
  float4 r[SPLASH_STAGED_RESIDUAL_NORM_WIDTH / 4];
};

enum class ResidualNormInt8 { None, Int8, Int8G32Pairs };

template <ResidualNormInt8 Mode, class WV, class Post, class Next>
inline void norm_rms_residual_rms_staged(device const bfloat *rows, device const float *post, device float *stream,
                                         device const float *next, device bfloat *output, device char *codes,
                                         device float2 *scales, uint width, uint row, uint row_count,
                                         uint storage_rows, uint tid, uint lane, uint sg,
                                         threadgroup ResidualNormStage &stage, threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  constexpr uint kThreads = SPLASH_STAGED_RESIDUAL_NORM_THREADS;
  constexpr uint kSimdgroups = kThreads / 32;
  constexpr uint kVecsPerThread = (SPLASH_STAGED_RESIDUAL_NORM_WIDTH / 4 + kThreads - 1) / kThreads;
  if constexpr (Mode == ResidualNormInt8::Int8G32Pairs) {
    if (row >= row_count) {
      const uint groups = width / GGUF_PREFILL_INT8_TILES_GROUP;
      const uint frags = storage_rows / GGUF_FRAGMENT_ROWS;
      const uint f = row >> 4, r = (row >> 3) & 1u, y = row & 7u;
      const uint grp = lane / 8, sub = lane % 8, x_slot = sub >> 1, odd = sub & 1u;
      device uint *codes_u = reinterpret_cast<device uint *>(codes);
      device uint2 *scales_u = reinterpret_cast<device uint2 *>(scales);
      for (uint span = sg; 4 * span < groups; span += kSimdgroups) {
        const uint g = 4 * span + grp;
        if (g >= groups) continue;
        codes_u[(((ulong(g) * frags + f) * 2u + r) * 32u + y * 4u + x_slot) * 2u + odd] = 0u;
        if (sub == 0) scales_u[((ulong(g) * frags + f) * 8u + y) * 2u + r] = uint2(0u);
      }
      return;
    }
  }
  const uint vectors = width / 4;
  device const bfloat4 *row_in = reinterpret_cast<device const bfloat4 *>(rows + ulong(row) * width);
  device packed_float4 *row_stream = reinterpret_cast<device packed_float4 *>(stream + ulong(row) * width);
  device const WV *post4 = reinterpret_cast<device const WV *>(post);
  device const WV *next4 = reinterpret_cast<device const WV *>(next);
  device bfloat4 *row_out = reinterpret_cast<device bfloat4 *>(output + ulong(row) * width);

#pragma unroll
  for (uint k = 0; k < kVecsPerThread; ++k) {
    const uint col = tid + kThreads * k;
    if (col < vectors) stage.x[col] = row_in[col];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float post_sum =
      tid < 256 ? row_squares(reinterpret_cast<threadgroup const bfloat *>(stage.x), width, tid) : 0.0f;
  const float inv_post = rms_inverse_of_sums<8, Post>(post_sum, width, reductions, tid, lane, sg);

  float4 sv[kVecsPerThread];
#pragma unroll
  for (uint k = 0; k < kVecsPerThread; ++k) {
    const uint col = tid + kThreads * k;
    if (col < vectors) {
      sv[k] = float4(row_stream[col]) + (float4(stage.x[col]) * inv_post) * float4(post4[col]);
      row_stream[col] = sv[k];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint k = 0; k < kVecsPerThread; ++k) {
    const uint col = tid + kThreads * k;
    if (col < vectors) stage.r[col] = sv[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float next_sum =
      tid < 256 ? row_squares(reinterpret_cast<threadgroup const float *>(stage.r), width, tid) : 0.0f;
  const float inv_next = rms_inverse_of_sums<8, Next>(next_sum, width, reductions, tid, lane, sg);

#pragma unroll
  for (uint k = 0; k < kVecsPerThread; ++k) {
    const uint col = tid + kThreads * k;
    if (col < vectors) {
      const bfloat4 ov = bfloat4((sv[k] * inv_next) * float4(next4[col]));
      row_out[col] = ov;
      if constexpr (Mode != ResidualNormInt8::None) stage.x[col] = ov;
    }
  }
  if constexpr (Mode == ResidualNormInt8::Int8) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint groups = width / GGUF_PREFILL_INT8_GROUP;
    threadgroup const bfloat *stage_bf = reinterpret_cast<threadgroup const bfloat *>(stage.x);
    for (uint span = sg; 2 * span < groups; span += kSimdgroups) {
      const uint g = 2 * span + lane / 16;
      threadgroup const bfloat *gx = stage_bf + g * GGUF_PREFILL_INT8_GROUP;
      const ulong dst_group = ulong(row) * width + g * GGUF_PREFILL_INT8_GROUP;
      Int8Rows::write([gx](uint i) { return gx[i]; }, g < groups,
                      reinterpret_cast<device uint *>(codes + dst_group),
                      reinterpret_cast<device uint2 *>(scales) + ulong(g) * storage_rows + row, lane);
    }
  } else if constexpr (Mode == ResidualNormInt8::Int8G32Pairs) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint groups = width / GGUF_PREFILL_INT8_TILES_GROUP;
    const uint frags = storage_rows / GGUF_FRAGMENT_ROWS;
    const uint f = row >> 4, r = (row >> 3) & 1u, y = row & 7u;
    const uint grp = lane / 8, sub = lane % 8, x_slot = sub >> 1, odd = sub & 1u;
    threadgroup const bfloat *stage_bf = reinterpret_cast<threadgroup const bfloat *>(stage.x);
    device uint *codes_u = reinterpret_cast<device uint *>(codes);
    device uint2 *scales_u = reinterpret_cast<device uint2 *>(scales);
    for (uint span = sg; 4 * span < groups; span += kSimdgroups) {
      const uint g = 4 * span + grp;
      const bool live = g < groups;
      bfloat4 x = bfloat4(0.0bf);
      if (live) {
        threadgroup const bfloat *in = stage_bf + g * GGUF_PREFILL_INT8_TILES_GROUP;
        const uint i = sub * 2;
        x = bfloat4(in[i], in[i + 16], in[i + 1], in[i + 17]);
      }
      ushort largest = int8_activation_largest(int8_activation_magnitudes(x));
      largest = max(largest, simd_shuffle_xor(largest, 1));
      largest = max(largest, simd_shuffle_xor(largest, 2));
      largest = max(largest, simd_shuffle_xor(largest, 4));
      const bool finite = int8_activation_finite(largest);
      const Int8Block block = int8_activation_block(largest);
      const int4 q = int8_activation_code(float4(x), block.inverse);
      int sum = q.x + q.y + q.z + q.w;
      sum += simd_shuffle_xor(sum, 1);
      sum += simd_shuffle_xor(sum, 2);
      sum += simd_shuffle_xor(sum, 4);
      if (!live) continue;
      codes_u[(((ulong(g) * frags + f) * 2u + r) * 32u + y * 4u + x_slot) * 2u + odd] = as_type<uint>(char4(q));
      if (sub == 0)
        scales_u[((ulong(g) * frags + f) * 8u + y) * 2u + r] =
            uint2(int8_activation_bits(block.scale, finite), int8_activation_bits(block.scale * float(sum), finite));
    }
  }
}

// 4-row coalesced fused post-norm + next-norm + Int8TilePairs / Int8TilePairs64 quantization.
// One threadgroup handles the 4 rows (tile*32 + r*8 + y, r=0..3) that pack into each uint4/float4 slot,
// using only 64 bytes of threadgroup memory (reductions) and simd_shuffle_xor(4) for nibble-pair reorder.
template <bool Wide, bool WritePlain, class WV, class Post, class Next>
inline void norm_rms_residual_rms_tile_pairs(device const bfloat *rows, device const float *post, device float *stream,
                                             device const float *next, device bfloat *output, device char *codes,
                                             device float2 *scales, uint width, uint tg, uint row_count,
                                             uint storage_rows, uint tid, uint lane, uint sg,
                                             threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  constexpr uint kSimdgroups = SPLASH_STAGED_RESIDUAL_NORM_THREADS / 32;
  const uint tile = tg >> 3u, y = tg & 7u;
  const uint row0 = tile * GGUF_PREFILL_INT8_ROWS + y;
  const uint vectors = width / 4u;
  const uint groups = width / GGUF_PREFILL_INT8_TILES_GROUP;
  const uint units = gguf_int8_tiles_units(width);
  const uint first = sg * kInt8TileSpans;
  const uint w = lane & 7u;

  device const WV *post4 = reinterpret_cast<device const WV *>(post);
  device const WV *next4 = reinterpret_cast<device const WV *>(next);
  uint4 q_pack[kInt8TileSpans];
  uint4 s_pack[kInt8TileSpans];
  half4 t_pack = half4(0.0h);
  float4 u_pack = float4(0.0f);

  for (uint r = 0; r < 4u; ++r) {
    const uint row = row0 + r * 8u;
    if (row >= row_count) {
#pragma unroll
      for (uint span = 0; span < kInt8TileSpans; ++span) {
        q_pack[span][r] = 0u;
        s_pack[span][r] = 0u;
      }
      if constexpr (!Wide) {
        t_pack[r] = half(0.0h);
        u_pack[r] = 0.0f;
      }
      continue;
    }
    device const bfloat4 *row_in = reinterpret_cast<device const bfloat4 *>(rows + ulong(row) * width);
    device packed_float4 *row_stream = reinterpret_cast<device packed_float4 *>(stream + ulong(row) * width);
    device bfloat4 *row_out = reinterpret_cast<device bfloat4 *>(output + ulong(row) * width);

    bfloat4 xv[kInt8TileSpans];
    float post_sum = 0.0f;
#pragma unroll
    for (uint span = 0; span < kInt8TileSpans; ++span) {
      const uint col = (first + span) * 32u + lane;
      if (col < vectors) {
        const bfloat4 x = row_in[col];
        xv[span] = x;
        const float4 f = float4(x);
        post_sum += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
      } else {
        xv[span] = bfloat4(0.0bf);
      }
    }
    const float inv_post = rms_inverse_of_sums<kSimdgroups, Post>(post_sum, width, reductions, tid, lane, sg);

    float4 sv[kInt8TileSpans];
    float next_sum = 0.0f;
#pragma unroll
    for (uint span = 0; span < kInt8TileSpans; ++span) {
      const uint col = (first + span) * 32u + lane;
      if (col < vectors) {
        const float4 v = float4(row_stream[col]) + (float4(xv[span]) * inv_post) * float4(post4[col]);
        sv[span] = v;
        row_stream[col] = v;
        next_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      } else {
        sv[span] = float4(0.0f);
      }
    }
    const float inv_next = rms_inverse_of_sums<kSimdgroups, Next>(next_sum, width, reductions, tid, lane, sg);

    float most = 0.0f, term = 0.0f;
#pragma unroll
    for (uint span = 0; span < kInt8TileSpans; ++span) {
      const uint col = (first + span) * 32u + lane;
      const uint group = col / 8u;
      bfloat4 ov = bfloat4(0.0bf);
      if (col < vectors) {
        ov = bfloat4((sv[span] * inv_next) * float4(next4[col]));
        if constexpr (WritePlain) row_out[col] = ov;
      }
      const bfloat4 mate = as_type<bfloat4>(simd_shuffle_xor(as_type<ushort4>(ov), 4));
      const bfloat4 x = (w & 4u) ? bfloat4(mate.z, ov.z, mate.w, ov.w) : bfloat4(ov.x, mate.x, ov.y, mate.y);
      ushort largest = int8_activation_largest(int8_activation_magnitudes(x));
      largest = max(largest, simd_shuffle_xor(largest, 1));
      largest = max(largest, simd_shuffle_xor(largest, 2));
      largest = max(largest, simd_shuffle_xor(largest, 4));
      if constexpr (Wide) largest = max(largest, simd_shuffle_xor(largest, 8));
      const bool finite = int8_activation_finite(largest);
      const Int8Block block = int8_activation_block(largest);
      const int4 q = int8_activation_code(float4(x), block.inverse);
      q_pack[span][r] = as_type<uint>(char4(q));
      int sum = q.x + q.y + q.z + q.w;
      sum += simd_shuffle_xor(sum, 1);
      sum += simd_shuffle_xor(sum, 2);
      sum += simd_shuffle_xor(sum, 4);
      if constexpr (Wide) sum += simd_shuffle_xor(sum, 8);
      if (w == 0)
        s_pack[span][r] = int8_activation_bits(Wide && (group & 1u) ? block.scale * float(sum) : block.scale, finite);
      if constexpr (!Wide) {
        most = max(most, block.scale);
        if (w == span) term = as_type<float>(int8_activation_bits(block.scale * float(sum), finite));
      }
    }
    if constexpr (!Wide) {
      const float unit = max(simd_max(most), 0x1p-120f);
      t_pack[r] = half(term / unit);
      u_pack[r] = unit;
    }
  }

  device uint4 *codes_u4 = reinterpret_cast<device uint4 *>(codes);
  device uint4 *scales_u4 = reinterpret_cast<device uint4 *>(scales);
#pragma unroll
  for (uint span = 0; span < kInt8TileSpans; ++span) {
    const uint col = (first + span) * 32u + lane;
    const uint group = col / 8u;
    if (group < groups) {
      codes_u4[gguf_int8_tiles_codes(groups, row0, 4u * col) / 16u] = q_pack[span];
      if (w == 0) scales_u4[gguf_int8_tiles_scale(groups, row0, group) / 4u] = s_pack[span];
    }
  }
  if constexpr (!Wide) {
    if (const uint group = 4u * (first + w) + lane / 8u; w < kInt8TileSpans && group < groups)
      reinterpret_cast<device half4 *>(reinterpret_cast<device uint *>(scales) +
                                       gguf_prefill_int8_scale_bytes(width, storage_rows) / 4u)
          [gguf_int8_tiles_scale(groups, row0, group) / 4u] = t_pack;
    if (lane == 0 && sg < units)
      reinterpret_cast<device float4 *>(reinterpret_cast<device uint *>(scales) +
                                        gguf_int8_tiles_units_offset(width, storage_rows) / 4u)
          [gguf_int8_tiles_scale(units, row0, sg) / 4u] = u_pack;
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
    threadgroup ResidualNormStage stage; \
    threadgroup float reductions[SPLASH_STAGED_RESIDUAL_NORM_THREADS / 32]; \
    if (width <= SPLASH_STAGED_RESIDUAL_NORM_WIDTH) { \
      norm_rms_residual_rms_staged<ResidualNormInt8::None, packed_float4, Post, Next>( \
          rows, post, stream, next, output, nullptr, nullptr, width, row, 0, 0, tid, lane, sg, stage, reductions); \
    } else { \
      norm_rms_residual_rms_row<NoTable, W, Post, Next>(rows, post, stream, next, output, nullptr, nullptr, width, \
                                                        row, tid, lane, sg, reductions); \
    } \
  }
#define NORM_RMS_RESIDUAL_RMS_INT8(Name, Mode, W, Post, Next) \
  kernel void Name(NORM_RMS_RESIDUAL_RMS_ARGUMENTS(W), device char *codes [[buffer(5)]], \
                   device float2 *scales [[buffer(6)]], constant RmsResidualInt8Params &p [[buffer(7)]], \
                   NORM_RMS_RESIDUAL_RMS_THREADS) { \
    threadgroup ResidualNormStage stage; \
    threadgroup float reductions[SPLASH_STAGED_RESIDUAL_NORM_THREADS / 32]; \
    norm_rms_residual_rms_staged<Mode, packed_float4, Post, Next>( \
        rows, post, stream, next, output, codes, scales, p.width, row, p.rows, p.storage_rows, tid, lane, sg, stage, \
        reductions); \
  }
#define NORM_RMS_RESIDUAL_RMS_TABLE(Name, Table, W, Post, Next) \
  kernel void Name(NORM_RMS_RESIDUAL_RMS_ARGUMENTS(W), device bfloat *table [[buffer(5)]], \
                   device float *sums [[buffer(6)]], constant uint &width [[buffer(7)]], \
                   NORM_RMS_RESIDUAL_RMS_THREADS) { \
    threadgroup float reductions[16]; \
    norm_rms_residual_rms_row<Table, W, Post, Next>(rows, post, stream, next, output, table, sums, width, row, tid, \
                                                    lane, sg, reductions); \
  }
#define NORM_RMS_RESIDUAL_RMS_TILE_PAIRS(Name, Wide, WritePlain, W, Post, Next) \
  kernel void Name(NORM_RMS_RESIDUAL_RMS_ARGUMENTS(W), device char *codes [[buffer(5)]], \
                   device float2 *scales [[buffer(6)]], constant RmsResidualInt8Params &p [[buffer(7)]], \
                   NORM_RMS_RESIDUAL_RMS_THREADS) { \
    threadgroup float reductions[SPLASH_STAGED_RESIDUAL_NORM_THREADS / 32]; \
    norm_rms_residual_rms_tile_pairs<Wide, WritePlain, packed_float4, Post, Next>( \
        rows, post, stream, next, output, codes, scales, p.width, row, p.rows, p.storage_rows, tid, lane, sg, \
        reductions); \
  }
// Muse Glimmer's: post norms of 1e-8, norms of 1e-5, F32 weights.
NORM_RMS_RESIDUAL_RMS(norm_rms_residual_e8_rms_e5_f32, float, RmsEpsilonE8, RmsEpsilonE5)
NORM_RMS_RESIDUAL_RMS_INT8(norm_rms_residual_e8_rms_int8_e5_f32, ResidualNormInt8::Int8, float, RmsEpsilonE8,
                           RmsEpsilonE5)
NORM_RMS_RESIDUAL_RMS_INT8(norm_rms_residual_e8_rms_int8_g32_pairs_e5_f32, ResidualNormInt8::Int8G32Pairs, float,
                           RmsEpsilonE8, RmsEpsilonE5)
NORM_RMS_RESIDUAL_RMS_TILE_PAIRS(norm_rms_residual_e8_rms_int8_tile_pairs_e5_f32, false, true, float, RmsEpsilonE8,
                                 RmsEpsilonE5)
NORM_RMS_RESIDUAL_RMS_TILE_PAIRS(norm_rms_residual_e8_rms_int8_tile_pairs_only_e5_f32, false, false, float,
                                 RmsEpsilonE8, RmsEpsilonE5)
NORM_RMS_RESIDUAL_RMS_TILE_PAIRS(norm_rms_residual_e8_rms_int8_tile_pairs64_e5_f32, true, false, float, RmsEpsilonE8,
                                 RmsEpsilonE5)
#undef NORM_RMS_RESIDUAL_RMS_TILE_PAIRS
NORM_RMS_RESIDUAL_RMS_TABLE(norm_rms_residual_e8_rms_table16_decode_e5_f32, gguf_sg::Table16, float, RmsEpsilonE8,
                            RmsEpsilonE5)
#undef NORM_RMS_RESIDUAL_RMS_TABLE
#undef NORM_RMS_RESIDUAL_RMS_INT8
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
// for a GGUF's F32 weights, which may be only scalar-aligned.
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
  // The first 256 threads reduce the row, as in rms_inverse.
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
