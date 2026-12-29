#include "metal/abi/KernelABI.h"
#include "metal/abi/StreamMix.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/rms_inverse.h"

#pragma clang fp reassociate(off)

constant uint kHidden [[function_constant(STREAM_MIX_CONSTANT_HIDDEN)]];
constant uint kTables [[function_constant(STREAM_MIX_CONSTANT_TABLES)]];
constant uint kStreams [[function_constant(STREAM_MIX_CONSTANT_STREAMS)]];
constant uint kWrites [[function_constant(STREAM_MIX_CONSTANT_WRITES)]];
constant uint kReads [[function_constant(STREAM_MIX_CONSTANT_READS)]];
constant uint kStores [[function_constant(STREAM_MIX_CONSTANT_STORES)]];
constant uint kCodes [[function_constant(STREAM_MIX_CONSTANT_CODES)]];
constant uint kPlain [[function_constant(STREAM_MIX_CONSTANT_PLAIN)]];

// A simdgroup holds whole 64-value spans of a row, as a table takes them, or 512 values, as int8 rows do, and a thread
// pairs thread_pair(i) of it, in rising order.
constant constexpr uint kMostPairs = STREAM_MIX_MAXIMUM_HIDDEN / 2 / STREAM_MIX_THREADS;
constant constexpr uint kRoundPairs = 2 * kInt8TileSpans, kSimdgroups = STREAM_MIX_THREADS / 32;
constant uint kRounds = (kHidden - 1) / (GGUF_PREFILL_INT8_TERMS * 32 * kSimdgroups) + 1;
constant uint kThreadPairs =
    kCodes ? kRounds * kRoundPairs : (kHidden / 2 + STREAM_MIX_THREADS - 1) / STREAM_MIX_THREADS;
inline uint first_span(uint sg, uint round) { return (round * kSimdgroups + sg) * kInt8TileSpans; }
inline uint thread_pair(uint tid, uint i) {
  if (!kCodes) return tid + STREAM_MIX_THREADS * i;
  return ((first_span(tid / 32, i / kRoundPairs) + i % kRoundPairs / 2) * 32 + tid % 32) * 2 + i % 2;
}

// rms(x) * norm into row `row` of `rows`, and read `which`'s table or int8 rows where it has them.
inline void store_normed(thread const float2 (&x)[kMostPairs], device const packed_float2 *norm, device bfloat *rows,
                         device bfloat *table, device float *sums, constant StreamMixParams &p, uint which, uint row,
                         threadgroup float *reductions, uint tid, uint lane, uint sg) {
  const bool tabled = kTables >> which & 1, coded = kCodes >> which & 1, plain = kPlain >> which & 1;
  float sum = 0.0f;
#pragma unroll
  for (uint i = 0; i < kThreadPairs; ++i) {
    if (thread_pair(tid, i) >= kHidden / 2) break;
    sum += x[i].x * x[i].x;
    sum += x[i].y * x[i].y;
  }
  const float inverse = rms_inverse_of_sums<8, RmsEpsilonE5>(sum, kHidden, reductions, tid, lane, sg);
  device bfloat2 *out = reinterpret_cast<device bfloat2 *>(rows + ulong(row) * kHidden);
  bfloat4 coded_rows[kMostPairs / 2];
#pragma unroll
  for (uint i = 0; i < kThreadPairs; ++i) {
    const uint pair = thread_pair(tid, i);
    if (coded && i % 2 == 0) coded_rows[i / 2] = 0.0bf;
    if (pair >= kHidden / 2) continue;
    const bfloat2 v = bfloat2((x[i] * inverse) * float2(norm[pair]));
    if (plain) out[pair] = v;
    if (coded && i % 2) coded_rows[i / 2].zw = v;
    else if (coded) coded_rows[i / 2].xy = v;
    if (tabled)
      gguf_sg::Table16::write(table + ulong(row / 8) * kHidden * 8,
                              sums + ulong(row / 8) * gguf_sg::Table16::sums_per_tile(kHidden), kHidden, pair / 32,
                              row % 8, lane, v.x, v.y);
  }
  if (!coded) return;
  const Int8TileRows codes{reinterpret_cast<device uint *>(table), reinterpret_cast<device uint *>(sums), kHidden,
                           p.storage_rows, p.scale_inputs[which]};
#pragma unroll
  for (uint round = 0; round < kRounds; ++round) {
    if (first_span(sg, round) * 128 >= kHidden) break;  // a simdgroup past the row
    bfloat4 spans[kInt8TileSpans];
#pragma unroll
    for (uint span = 0; span < kInt8TileSpans; ++span) spans[span] = coded_rows[round * kInt8TileSpans + span];
    codes.write(spans, row, first_span(sg, round), lane);
  }
}

// h_s = keep_s h_s + sum_i gain_is u_i, then the weighted sums of the new streams, in fp32 until they are stored.
template <class Stream>
kernel void stream_mix(device Stream *streams [[buffer(0)]], device const bfloat2 *write0 [[buffer(1)]],
                       device const bfloat2 *write1 [[buffer(2)]], device const packed_float2 *norm0 [[buffer(3)]],
                       device bfloat *rows0 [[buffer(4)]], device bfloat *table0 [[buffer(5)]],
                       device float *sums0 [[buffer(6)]], device const packed_float2 *norm1 [[buffer(7)]],
                       device bfloat *rows1 [[buffer(8)]], device bfloat *table1 [[buffer(9)]],
                       device float *sums1 [[buffer(10)]], constant StreamMixParams &p [[buffer(11)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  // A read's own: a thread may still read the first's while another reduces the second's.
  threadgroup float reductions[STREAM_MIX_BRANCHES][STREAM_MIX_THREADS / 32];
  float2 x0[kMostPairs], x1[kMostPairs];
  const ulong first = ulong(row) * (kHidden / 2);
  device vec<Stream, 2> *own = reinterpret_cast<device vec<Stream, 2> *>(streams) + first * kStreams;
  // Every load comes before the first store, so that a row waits for its memory once.
  vec<Stream, 2> held[STREAM_MIX_MAXIMUM_STREAMS][kMostPairs];
  bfloat2 u0[kMostPairs], u1[kMostPairs];
#pragma unroll
  for (uint i = 0; i < kThreadPairs; ++i) {
    const uint pair = thread_pair(tid, i);
    if (pair >= kHidden / 2) break;
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) held[s][i] = own[s * (kHidden / 2) + pair];
    if (kWrites > 0) u0[i] = write0[first + pair];
    if (kWrites > 1) u1[i] = write1[first + pair];
  }
#pragma unroll
  for (uint i = 0; i < kThreadPairs; ++i) {
    const uint pair = thread_pair(tid, i);
    if (pair >= kHidden / 2) break;
    float2 read0 = 0.0f, read1 = 0.0f;
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
      float2 h = float2(held[s][i]);
      if (kWrites > 0) {
        h = h * p.keep[s] + float2(u0[i]) * p.gain[0][s];
        if (kWrites > 1) h = h + float2(u1[i]) * p.gain[1][s];
        if (kStores) own[s * (kHidden / 2) + pair] = vec<Stream, 2>(h);
      }
      if (kReads > 0) read0 = read0 + h * p.read[0][s];
      if (kReads > 1) read1 = read1 + h * p.read[1][s];
    }
    x0[i] = read0;
    x1[i] = read1;
  }
  if (kReads > 0) store_normed(x0, norm0, rows0, table0, sums0, p, 0, row, reductions[0], tid, lane, sg);
  if (kReads > 1) store_normed(x1, norm1, rows1, table1, sums1, p, 1, row, reductions[1], tid, lane, sg);
}
template [[host_name("stream_mix")]] kernel decltype(stream_mix<bfloat>) stream_mix<bfloat>;
template [[host_name("stream_mix_f32")]] kernel decltype(stream_mix<float>) stream_mix<float>;
