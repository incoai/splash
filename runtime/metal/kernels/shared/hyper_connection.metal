#include "metal/abi/HyperConnection.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h): residual streams [rows][streams][hidden].

// Writes a lane's two values of a span into the row's gguf_sg::Table16 tile.
inline void hyper_table16_write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                                uint lane, bfloat a, bfloat b) {
  gguf_sg::Table16::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
                          sums + ulong(row / gguf_sg::kRows) * gguf_sg::Table16::sums_per_tile(width), width,
                          span, row % gguf_sg::kRows, lane, a, b);
}

// The mix's first step: each stream's RMS norm times its weights (the GGUF stores 1 + w), and the injection weights
// 2 sigmoid(inject(normalized) / streams), of the streams plus kBranches block outputs, which they keep where kStores.

constant constexpr uint kLoadedSimdgroups = HYPER_CONNECTION_LOADED_THREADS / 32;

struct HyperBranches {
  device const bfloat *rows[2];
  device const float *weights[2];
};

// More than HYPER_CONNECTION_NORM_STREAM_ROWS rows: a threadgroup per row, whose simdgroups divide each stream.
// One reduction takes the norm's sums and the injection's dots. kCodes: the rows are int8 (hyper_code_scales).
template <uint kNormHidden, uint kBranches, bool kStores, bool kCodes, class Stream>
inline void hyper_norm_loaded_row(device Stream *streams, device const float *norm, device const float *inject,
                                  device bfloat *normalized, device float *weights, HyperBranches branches,
                                  constant HyperConnectionParams &p, uint row, uint lane, uint sg,
                                  threadgroup float *sums, threadgroup float4 *dots) {
  constexpr uint kSpan = 32 * 4, kParts = kLoadedSimdgroups / kStreams, kRuns = kNormHidden / (kParts * kSpan);
  static_assert(kNormHidden % (kParts * kSpan) == 0, "a thread's runs of four values are whole");
  static_assert(kStreams == 4, "a value's dots are a float4");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden, s = sg / kParts, d = sg % kParts * kSpan + 4 * lane,
             first = s * kNormHidden + d;
  const auto at = [](uint i) { return i * kParts * kSpan; };
  device Stream *x = streams + ulong(row) * width + first;
  float4 xs[kRuns];
  for (uint i = 0; i < kRuns; ++i) xs[i] = float4(*reinterpret_cast<device const vec<Stream, 4> *>(x + at(i)));
  for (uint b = 0; b < kBranches; ++b) {
    device const bfloat *branch = branches.rows[b] + ulong(row) * kNormHidden + d;
    const float w = branches.weights[b][row * kStreams + s];
    for (uint i = 0; i < kRuns; ++i)
      xs[i] = float4(vec<Stream, 4>(
          hyper_combined(xs[i], float4(*reinterpret_cast<device const bfloat4 *>(branch + at(i))), w)));
  }
  if (kStores)
    for (uint i = 0; i < kRuns; ++i) *reinterpret_cast<device vec<Stream, 4> *>(x + at(i)) = vec<Stream, 4>(xs[i]);
  float sum = 0.0f;
  for (uint i = 0; i < kRuns; ++i) sum += dot(xs[i], xs[i]);
  for (uint i = 0; i < kRuns; ++i) xs[i] *= *reinterpret_cast<device const float4 *>(norm + first + at(i));
  float4 part = 0.0f;
  if (p.inject)
    for (uint j = 0; j < kStreams; ++j)
      for (uint i = 0; i < kRuns; ++i)
        part[j] += dot(*reinterpret_cast<device const float4 *>(inject + ulong(j) * width + first + at(i)), xs[i]);
  sum = simd_sum(sum);
  part = simd_sum(part);
  if (lane == 0) {
    sums[sg] = sum;
    dots[sg] = part;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto scale = [&](uint stream) {
    float total = 0.0f;
    for (uint g = 0; g < kParts; ++g) total += sums[stream * kParts + g];
    return rsqrt(total / kNormHidden + kRmsEpsilon);
  };
  const float own = scale(s);
  if (kCodes) {
    device char *codes = reinterpret_cast<device char *>(normalized);
    device float *scales = reinterpret_cast<device float *>(codes + hyper_code_scales(width, p.rows));
    for (uint i = 0; i < kRuns; ++i) {
      const uint input = first + at(i);
      const float4 v = fabs(xs[i]);
      float largest = max(max(v.x, v.y), max(v.z, v.w));
      for (ushort step = 1; step < 8; step *= 2) largest = max(largest, simd_shuffle_xor(largest, step));
      const Int8Block block = int8_activation_block(largest);
      *reinterpret_cast<device char4 *>(codes + ulong(row) * width + gguf_int8_row_words(input)) =
          char4(int8_activation_code(xs[i], block.inverse));
      if (lane % 8 == 0) scales[(ulong(row) * width + input) / 32] = block.scale * own;
    }
    if (d == 0)
      reinterpret_cast<device float *>(codes + hyper_code_inverses(width, p.rows))[row * kStreams + s] = own;
  } else {
    device bfloat *out = normalized + ulong(row) * width + first;
    for (uint i = 0; i < kRuns; ++i) *reinterpret_cast<device bfloat4 *>(out + at(i)) = bfloat4(xs[i] * own);
  }
  if (!p.inject || sg || lane >= kStreams) return;
  float total = 0.0f;
  for (uint stream = 0; stream < kStreams; ++stream) {
    float dot = 0.0f;
    for (uint g = 0; g < kParts; ++g) dot += dots[stream * kParts + g][lane];
    total += scale(stream) * dot;
  }
  weights[row * kStreams + lane] = 2.0f * splash_sigmoid(total / kStreams);
}

// Decode's rows: a threadgroup per stream and group of kRows rows; the group's last to arrive adds
// the partial dots [row][stream][dot]. The fp pragma keeps a row's bits the same for any kRows.
template <uint kNormHidden, bool kCombines, uint kRows, class Stream>
inline void hyper_norm_stream_rows(device Stream *streams, device const float *norm, device const float *inject,
                                   device bfloat *normalized, device float *weights, device const bfloat *branch,
                                   device const float *branch_weights,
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
  device Stream *x = streams + ulong(first_row) * width;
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
      const float w = branch_weights[(first_row + r) * kStreams + s];
      for (uint i = 0; i < kNormValues; ++i) {
        xs[r][i] = float(Stream(hyper_combined(xs[r][i], b[i], w)));
        x[ulong(r) * width + first + i * kRowThreads] = Stream(xs[r][i]);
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
  // Every thread has read the sums, so the dots reuse their scratch.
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
  split_add<kStreams, kRows, kRowThreads>(kStreams, rows, tid, [&](uint t, uint row, uint of, uint) {
    return parts + (row * kStreams + t) * kStreams + of;
  }, [&](uint row, uint of, float dot) {
    weights[(first_row + row) * kStreams + of] = 2.0f * splash_sigmoid(dot / kStreams);
  });
  split_release(counters + group, tid);
}

// `weights` may be a branch's, whose threadgroups have all read theirs before the kernel writes it.
#define HYPER_NORM_ARGUMENTS(Stream)                                                                             \
  device Stream *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                 \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],                           \
      device const float *branch_weights [[buffer(6)]]

#define HYPER_NORM_STREAMS_KERNEL(name, hidden, combines, rows, Stream, suffix)                                 \
  kernel void name##_streams##rows##_##hidden##suffix(                                                          \
      HYPER_NORM_ARGUMENTS(Stream), device coherent(device) float *partials [[buffer(7)]],                        \
      device atomic_uint *counters [[buffer(8)]], constant HyperConnectionParams &p [[buffer(9)]],                \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams * rows];                                                     \
    threadgroup uint arrival[1];                                                                                  \
    hyper_norm_stream_rows<hidden, combines, rows>(streams, norm, inject, normalized, weights, branch,            \
                                                   branch_weights, partials, counters, p, group.x, group.y, tid,  \
                                                   lane, sg, scratch, arrival);                                   \
  }

#define HYPER_NORM_LOADED_KERNEL(name, hidden, branches, stores, codes, Stream, suffix)                         \
  kernel void name##_##hidden##suffix(                                                                            \
      HYPER_NORM_ARGUMENTS(Stream), device const bfloat *branch1 [[buffer(7)]],                                   \
      device const float *branch1_weights [[buffer(8)]], constant HyperConnectionParams &p [[buffer(9)]],         \
      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                               \
    threadgroup float sums[kLoadedSimdgroups];                                                                    \
    threadgroup float4 dots[kLoadedSimdgroups];                                                                   \
    hyper_norm_loaded_row<hidden, branches, stores, codes>(                                                       \
        streams, norm, inject, normalized, weights, {{branch, branch1}, {branch_weights, branch1_weights}}, p,    \
        row, lane, sg, sums, dots);                                                                               \
  }
#define HYPER_NORM_LOADED_KERNELS(form, hidden, codes, Stream, suffix)                                          \
  HYPER_NORM_LOADED_KERNEL(hyper_connection_norm_##form, hidden, 0, false, codes, Stream, suffix)               \
  HYPER_NORM_LOADED_KERNEL(hyper_connection_combine_norm_##form, hidden, 1, true, codes, Stream, suffix)        \
  HYPER_NORM_LOADED_KERNEL(hyper_connection_branch_norm_##form, hidden, 1, false, codes, Stream, suffix)        \
  HYPER_NORM_LOADED_KERNEL(hyper_connection_combine2_norm_##form, hidden, 2, true, codes, Stream, suffix)
#define HYPER_NORM_KERNELS(hidden, Stream, suffix)                                                              \
  HYPER_NORM_LOADED_KERNELS(loaded, hidden, false, Stream, suffix)                                              \
  HYPER_NORM_STREAMS_KERNEL(hyper_connection_norm, hidden, false, 1, Stream, suffix)                            \
  HYPER_NORM_STREAMS_KERNEL(hyper_connection_norm, hidden, false, 2, Stream, suffix)                            \
  HYPER_NORM_STREAMS_KERNEL(hyper_connection_combine_norm, hidden, true, 1, Stream, suffix)                     \
  HYPER_NORM_STREAMS_KERNEL(hyper_connection_combine_norm, hidden, true, 2, Stream, suffix)

// Streams are bf16 wherever a chunk's rows may be int8.
#define HYPER_NORM_WIDTH(hidden)                                                                                \
  HYPER_STREAM_KERNELS(HYPER_NORM_KERNELS, hidden) HYPER_NORM_LOADED_KERNELS(codes, hidden, true, bfloat, )

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_WIDTH)

#undef HYPER_NORM_WIDTH
#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_LOADED_KERNELS
#undef HYPER_NORM_LOADED_KERNEL
#undef HYPER_NORM_STREAMS_KERNEL
#undef HYPER_NORM_ARGUMENTS

// The first step of a mix whose down projection runs on the register tile and scales the streams (gguf_decode_sg_*_n):
// the combine, the norm weights' product without the RMS, into the bf16 rows and that projection's table at once, a
// simdgroup per 64-value span and row over the whole GPU. A row's RMS needs every span, so the norm of its own above
// waits for all of a stream and the table's step then reads its rows back: one step took 0.55 ms less of a 20.2 ms
// Qwen4-35B-A3B cycle of 8 rows and 81 mixes on an 80-core M3 Ultra. Each span leaves its part of the injection dots and
// its sum of squares in `parts` (HYPER_CONNECTION_SPAN_PARTS).
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_table16(device float *streams, device const float *norm, device const float *inject,
                               device bfloat *normalized, device const bfloat *branch, device const float *weights,
                               device bfloat *table, device float *sums, device float *parts,
                               constant HyperConnectionParams &p, uint2 group, uint sg, uint lane) {
#pragma clang fp reassociate(off) contract(off)
  constexpr uint kWidth = kStreams * kNormHidden, kSpans = kWidth / GGUF_TABLE16_SPAN_INPUTS;
  const uint index = group.x * 4 + sg, span = index / gguf_sg::kRows, row = group.y * gguf_sg::kRows + index % gguf_sg::kRows;
  if (row >= p.rows) return;
  const uint c = span * GGUF_TABLE16_SPAN_INPUTS + 2 * lane, s = c / kNormHidden;
  device float2 *x = reinterpret_cast<device float2 *>(streams + ulong(row) * kWidth + c);
  float2 v = *x, w[kStreams];
  const float2 n = *reinterpret_cast<device const float2 *>(norm + c);
  if (p.inject)
    for (uint j = 0; j < kStreams; ++j) w[j] = *reinterpret_cast<device const float2 *>(inject + ulong(j) * kWidth + c);
  if (kCombines) {
    const float2 b = float2(*reinterpret_cast<device const bfloat2 *>(branch + ulong(row) * kNormHidden + c % kNormHidden));
    const float weight = weights[row * kStreams + s];
    v = float2(hyper_combined(v.x, b.x, weight), hyper_combined(v.y, b.y, weight));
    *x = v;
  }
  const float square = simd_sum(dot(v, v));
  v *= n;
  const bfloat2 value = bfloat2(v);
  *reinterpret_cast<device bfloat2 *>(normalized + ulong(row) * kWidth + c) = value;
  hyper_table16_write(table, sums, kWidth, span, row, lane, value.x, value.y);
  device float4 *out = reinterpret_cast<device float4 *>(parts + (ulong(row) * kSpans + span) * HYPER_CONNECTION_SPAN_PARTS);
  if (p.inject) {
    const float4 dots = simd_sum(float4(dot(w[0], v), dot(w[1], v), dot(w[2], v), dot(w[3], v)));
    if (lane == 0) out[0] = dots;
  }
  if (lane == 0) out[1] = float4(square, 0.0f, 0.0f, 0.0f);
}
#define HYPER_NORM_TABLE16(name, hidden, combines)                                                                 \
  kernel void name##_table16_##hidden(                                                                             \
      device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                 \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                           \
      device const bfloat *branch [[buffer(4)]], device const float *weights [[buffer(5)]],                        \
      device bfloat *table [[buffer(6)]], device float *sums [[buffer(7)]], device float *parts [[buffer(8)]],     \
      constant HyperConnectionParams &p [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],               \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                       \
    hyper_norm_table16<hidden, combines>(streams, norm, inject, normalized, branch, weights, table, sums, parts, p, \
                                         group, sg, lane);                                                         \
  }
#define HYPER_NORM_TABLE16_PAIR(hidden)                                                                            \
  HYPER_NORM_TABLE16(hyper_connection_norm, hidden, false)                                                         \
  HYPER_NORM_TABLE16(hyper_connection_combine_norm, hidden, true)
HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_TABLE16_PAIR)
#undef HYPER_NORM_TABLE16_PAIR
#undef HYPER_NORM_TABLE16

// silu(low / streams) in place, where the down projection's tile did not apply it (EpHyperLow).
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table: a simdgroup per 64-value span.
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

// The mean over the streams of the normalized streams gated by sigmoid of the up projection.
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

// The mix with the next projection's table, for hidden a multiple of the threadgroup.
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

template <class Stream>
kernel void hyper_connection_combine(device Stream *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device Stream *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = Stream(hyper_combined(float(x[s * p.hidden]), b, weights[row * p.streams + s]));
}
HYPER_STREAM_KERNELS(HYPER_STREAM_INSTANCE, hyper_connection_combine)

template <class Stream>
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device Stream *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const Stream e = Stream(embedding[ulong(row) * p.hidden + d]);
  device Stream *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}
HYPER_STREAM_KERNELS(HYPER_STREAM_INSTANCE, hyper_connection_init)

// The mean of each row's streams, for a draft's capture of a layer's output.
template <class Stream>
kernel void hyper_connection_stream_mean(device const Stream *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const Stream *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}
HYPER_STREAM_KERNELS(HYPER_STREAM_INSTANCE, hyper_connection_stream_mean)
