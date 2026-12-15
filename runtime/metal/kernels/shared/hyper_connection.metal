#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h, the Qwen4 architecture's:
// model/Qwen4Exp.hpp). The residual streams are fp32 [rows][streams][hidden];
// the projections between these kernels read and write bf16 rows.

// Writes the lane's two values of span `span` of row `row` into the row's
// 8-row tile of the Table16 table the register-tile projection reading the
// rows takes (gguf_sg::Table16, as decode_linear_gguf_prepare writes it).
inline void hyper_table16_write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                                uint lane, bfloat a, bfloat b) {
  gguf_sg::Table16::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
                          sums + ulong(row / gguf_sg::kRows) * gguf_sg::Table16::sums_per_tile(width), width,
                          span, row % gguf_sg::kRows, lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and, when
// it injects, the injection weights 2 sigmoid(inject(normalized) / streams) of
// the block's output into each stream. Its kernels are compiled for kStreams
// streams of kNormHidden values, a kernel pair for each width of
// HYPER_CONNECTION_NORM_WIDTHS, as a thread holds kNormValues of each stream.
// Each takes every load of a pass before the pass's arithmetic: at decode's few
// rows, a threadgroup that waits on each load in turn runs latency-bound. They
// write no table: a register-tile down projection prepares its own
// (decode_linear_gguf_prepare, a simdgroup per span and row over the whole
// GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one core,
// which costs 1.5 to 5.2 us per mix more than the plain norm and that
// preparation.
//
// A combining kernel (kCombines, hyper_connection_combine_norm_*) first adds
// the block output before the mix into the streams, as hyper_connection_combine
// does, by the injection weights the mix before wrote, and stores the streams
// it then normalizes: a combine of its own took 2.2 us a mix at 16 rows on a
// 16-core M5 Pro, nearly all of it its dispatch. A row's threads read those
// weights before any of them writes the mix's own.

// A stream value after the combine of a block's output `branch` by the
// stream's injection weight.
inline float hyper_combined(float x, float branch, float weight) { return x + branch * weight; }

// A mix of more than HYPER_CONNECTION_NORM_STREAM_ROWS rows (prefill's), one
// that injects nothing as well: a threadgroup of kRowThreads threads per row;
// each thread holds its values of every stream.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_loaded_row(device float *streams, device const float *norm, device const float *inject,
                                  device bfloat *normalized, device float *weights, device const bfloat *branch,
                                  constant HyperConnectionParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  float xs[kStreams][kNormValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) xs[s][i] = x[s * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues], w[kStreams];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s)
      for (uint i = 0; i < kNormValues; ++i) {
        xs[s][i] = hyper_combined(xs[s][i], b[i], w[s]);
        x[s * kNormHidden + tid + i * kRowThreads] = xs[s][i];
      }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) sums[s] += xs[s][i] * xs[s][i];
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    float ns[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[s * kNormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = s * kNormHidden + tid + i * kRowThreads;
      const float v = xs[s][i] * scale[s] * ns[i];
      out[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[j] += inject[ulong(j) * width + c] * v;
    }
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

// Decode's rows (at most HYPER_CONNECTION_NORM_STREAM_ROWS): a threadgroup of
// kRowThreads threads per stream and group of kRows rows, so that a row's
// streams load on kStreams cores where one threadgroup a row loads all of them
// on one (5.7 us a mix to 3.1 at one row on a 32-core M5 Max); two rows a
// threadgroup read the stream's norm and injection weights once for both,
// where the rows outnumber the GPU's cores (HyperConnection::normGroupRows). Each threadgroup combines, sums and
// normalizes its stream of each row as the loaded kernel's threadgroup does.
// Injecting, it stores its stream's part of each of its rows' injection dots
// to `partials` [row][stream][dot] and arrives at its group's counter
// (kernels/common/split_reduce.h, zero before and after); the group's last to
// arrive adds the streams' parts in stream order into the weights, after every
// threadgroup of the group read the weights before the mix. The loaded kernel
// adds each thread's values of every stream before the threadgroup's sum, so
// the weights differ from its by rounding. Both groups keep the source order of
// a row's float operations, and their rounding, which Metal's default fast math
// lets the compiler change (reassociating sums, fusing a product into a sum), so
// a row's values are the same bits in groups of one and two.
template <uint kNormHidden, bool kCombines, uint kRows>
inline void hyper_norm_stream_rows(device float *streams, device const float *norm, device const float *inject,
                                   device bfloat *normalized, device float *weights, device const bfloat *branch,
                                   device coherent(device) float *partials, device atomic_uint *counters,
                                   constant HyperConnectionParams &p, uint s, uint group, uint tid, uint lane,
                                   uint sg, threadgroup float *scratch, threadgroup uint *arrival) {
#pragma clang fp reassociate(off) contract(off)
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread, stream and row
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  const uint first_row = group * kRows;
  if (first_row >= p.rows) return;
  const uint rows = min(kRows, p.rows - first_row);
  const uint width = kStreams * kNormHidden, first = s * kNormHidden + tid;
  device float *x = streams + ulong(first_row) * width;
  float xs[kRows][kNormValues], ns[kNormValues], ws[kStreams][kNormValues];
  for (uint r = 0; r < rows; ++r)
    for (uint i = 0; i < kNormValues; ++i) xs[r][i] = x[ulong(r) * width + first + i * kRowThreads];
  for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[first + i * kRowThreads];
  if (p.inject)
    for (uint j = 0; j < kStreams; ++j)
      for (uint i = 0; i < kNormValues; ++i) ws[j][i] = inject[ulong(j) * width + first + i * kRowThreads];
  if (kCombines)
    for (uint r = 0; r < rows; ++r) {
      float b[kNormValues];
      for (uint i = 0; i < kNormValues; ++i)
        b[i] = float(branch[ulong(first_row + r) * kNormHidden + tid + i * kRowThreads]);
      const float w = weights[(first_row + r) * kStreams + s];
      for (uint i = 0; i < kNormValues; ++i) {
        xs[r][i] = hyper_combined(xs[r][i], b[i], w);
        x[ulong(r) * width + first + i * kRowThreads] = xs[r][i];
      }
    }
  for (uint r = 0; r < kRows; ++r) {
    float sum = 0.0f;
    if (r < rows)
      for (uint i = 0; i < kNormValues; ++i) sum += xs[r][i] * xs[r][i];
    sum = simd_sum(sum);
    if (lane == 0) scratch[sg * kRows + r] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dots[kRows][kStreams];
  for (uint r = 0; r < kRows; ++r) {
    for (uint j = 0; j < kStreams; ++j) dots[r][j] = 0.0f;
    if (r >= rows) continue;
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kRows + r];
    const float scale = rsqrt(total / kNormHidden + kRmsEpsilon);
    device bfloat *out = normalized + ulong(first_row + r) * width;
    for (uint i = 0; i < kNormValues; ++i) {
      const float v = xs[r][i] * scale * ns[i];
      out[first + i * kRowThreads] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[r][j] += ws[j][i] * v;
    }
  }
  if (!p.inject) return;
  // Every thread has read the sums: the dots' sums reuse their scratch, and
  // thread t below kRows * kStreams holds dot t % kStreams of the group's row
  // t / kStreams.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < kRows; ++r)
    for (uint j = 0; j < kStreams; ++j) {
      const float d = simd_sum(dots[r][j]);
      if (lane == 0) scratch[(sg * kRows + r) * kStreams + j] = d;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r = tid / kStreams, j = tid % kStreams;
  float own = 0.0f;
  if (tid < kRows * kStreams)
    for (uint g = 0; g < kSimdgroups; ++g) own += scratch[(g * kRows + r) * kStreams + j];
  device coherent(device) float *parts = partials + ulong(first_row) * kStreams * kStreams;
  if (tid < rows * kStreams) parts[(r * kStreams + s) * kStreams + j] = own;
  if (!split_arrive_last(counters + group, kStreams, tid, arrival)) return;
  if (tid < rows * kStreams) {
    const float dot = split_sum(own, s, kStreams, [&](uint t) { return parts[(r * kStreams + t) * kStreams + j]; });
    weights[(first_row + r) * kStreams + j] = 2.0f * splash_sigmoid(dot / kStreams);
  }
  split_release(counters + group, tid);
}

// Bindings: the streams, the norm, the injection weights, the normalized
// rows, the mix's weights (combining, the mix before's until it writes its
// own) and the branch a combining kernel adds (any buffer for the rest).
#define HYPER_NORM_ARGUMENTS                                                                                     \
  device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                  \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]]

// A pair's kernel of a threadgroup per stream and group of `rows` rows, which
// binds the dots' parts and the groups' counters after the six.
#define HYPER_NORM_STREAMS_KERNEL(name, hidden, combines, rows)                                                 \
  kernel void name##_streams##rows##_##hidden(                                                                  \
      HYPER_NORM_ARGUMENTS, device coherent(device) float *partials [[buffer(6)]],                                \
      device atomic_uint *counters [[buffer(7)]], constant HyperConnectionParams &p [[buffer(8)]],                \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams * rows];                                                     \
    threadgroup uint arrival[1];                                                                                  \
    hyper_norm_stream_rows<hidden, combines, rows>(streams, norm, inject, normalized, weights, branch, partials,  \
                                                   counters, p, group.x, group.y, tid, lane, sg, scratch,         \
                                                   arrival);                                                      \
  }

#define HYPER_NORM_KERNEL_PAIR(name, hidden, combines)                                                          \
  kernel void name##_loaded_##hidden(                                                                             \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    hyper_norm_loaded_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row, tid,      \
                                            lane, sg, scratch);                                                   \
  }                                                                                                               \
  HYPER_NORM_STREAMS_KERNEL(name, hidden, combines, 1)                                                          \
  HYPER_NORM_STREAMS_KERNEL(name, hidden, combines, 2)
#define HYPER_NORM_KERNELS(hidden)                                                                              \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_norm, hidden, false)                                                  \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_combine_norm, hidden, true)

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_KERNELS)

#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_KERNEL_PAIR
#undef HYPER_NORM_STREAMS_KERNEL
#undef HYPER_NORM_ARGUMENTS

// silu(low / streams) of the mix's low-rank projection, in place, where its
// down projection's tile did not apply it (gguf_epilogue's EpHyperLow).
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
kernel void hyper_connection_low_table16(device const bfloat *low [[buffer(0)]],
                                         device bfloat *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]],
                                         constant HyperConnectionParams &p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.rank, g, row, lane, bfloat(splash_silu(float(x[k]) / p.streams)),
                        bfloat(splash_silu(float(x[k + 1]) / p.streams)));
  }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  mixed[ulong(row) * p.hidden + d] = bfloat(sum / p.streams);
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void hyper_connection_mix_table16(device const bfloat *normalized [[buffer(0)]],
                                         device const bfloat *gate [[buffer(1)]],
                                         device bfloat *mixed [[buffer(2)]],
                                         device bfloat *table [[buffer(3)]],
                                         device float *sums [[buffer(4)]],
                                         constant HyperConnectionParams &p [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat values[kRowThreads];
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kRowThreads / 64) return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k],
                      values[k + 1]);
}

// Every stream plus the block's output scaled by the stream's injection weight.
kernel void hyper_connection_combine(device float *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = hyper_combined(x[s * p.hidden], b, weights[row * p.streams + s]);
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: Qwen3.8-Flash-Next's capture of a
// layer's output, which its DFlash2 draft reads (DFlashDraftLayout's
// target_hidden_reduction).
kernel void hyper_connection_stream_mean(device const float *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}

// A control vector after a steered layer (HyperSteerParams): a threadgroup per
// stream of a row. A projection sums the stream's dot with the direction in
// fp32 over the threadgroup, then takes scale times it along the direction
// off every value; an addition adds the scaled direction.
kernel void hyper_connection_steer(device float *streams [[buffer(0)]],
                                   device const float *directions [[buffer(1)]],
                                   constant HyperSteerParams &p [[buffer(2)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[kSimdgroups];
  const uint row = group.x, stream = group.y;
  if (row >= p.rows || stream >= p.streams) return;
  device float *x = streams + (ulong(row) * p.streams + stream) * p.hidden;
  device const float *v = directions + ulong(p.layer) * p.hidden;
  if (p.mode == HYPER_CONNECTION_STEER_ADD) {
    for (uint d = tid; d < p.hidden; d += kRowThreads) x[d] = fma(p.scale, v[d], x[d]);
    return;
  }
  float dot = 0.0f;
  for (uint d = tid; d < p.hidden; d += kRowThreads) dot = fma(x[d], v[d], dot);
  dot = simd_sum(dot);
  if (lane == 0) partial[sg] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += partial[g];
  const float along = p.scale * total;
  for (uint d = tid; d < p.hidden; d += kRowThreads) x[d] = fma(-along, v[d], x[d]);
}
