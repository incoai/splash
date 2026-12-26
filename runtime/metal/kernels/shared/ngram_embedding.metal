#include "metal/abi/KernelABI.h"
#include "metal/abi/NgramEmbedding.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/verify_tree.h"

#include <metal_stdlib>

using namespace metal;

// The n-gram embedding (metal/abi/NgramEmbedding.h) over a row's streams [rows][streams][hidden].

// Per stream: sigmoid of the signed square root of the scaled dot of the normalized key and stream gates the value.
// Writes the gated values (fp32) and their per-stream normalization (bf16), the dilated convolution's input.
constant constexpr float kNgramScoreFloor = 1e-6f;
template <class Stream>
kernel void ngram_embedding_gate(device const bfloat *key [[buffer(0)]],
                                 device const bfloat *value [[buffer(1)]],
                                 device const Stream *streams [[buffer(2)]],
                                 device const float *key_norm [[buffer(3)]],
                                 device const float *query_norm [[buffer(4)]],
                                 device const float *convolution_norm [[buffer(5)]],
                                 device float *gated [[buffer(6)]],
                                 device bfloat *convolution_input [[buffer(7)]],
                                 constant NgramEmbeddingParams &p [[buffer(8)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  if (row >= p.rows) return;
  const uint width = p.streams * p.hidden;
  device const bfloat *k = key + ulong(row) * width;
  device const Stream *x = streams + ulong(row) * width;
  device const bfloat *v = value + ulong(row) * p.hidden;
  float key_sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f}, query_sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < p.streams; ++s)
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const float kv = float(k[s * p.hidden + d]), qv = float(x[s * p.hidden + d]);
      key_sums[s] += kv * kv;
      query_sums[s] += qv * qv;
    }
  reduce_streams(key_sums, p.streams, scratch, lane, sg);
  reduce_streams(query_sums, p.streams, scratch, lane, sg);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < p.streams; ++s) {
    const float ks = rsqrt(key_sums[s] / p.hidden + kRmsEpsilon);
    const float qs = rsqrt(query_sums[s] / p.hidden + kRmsEpsilon);
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const uint c = s * p.hidden + d;
      dots[s] += (float(k[c]) * ks * key_norm[c]) * (float(x[c]) * qs * query_norm[c]);
    }
  }
  reduce_streams(dots, p.streams, scratch, lane, sg);
  float gate[kStreams];
  for (uint s = 0; s < p.streams; ++s) {
    const float score = dots[s] / sqrt(float(p.hidden));
    gate[s] = splash_sigmoid(sign(score) * sqrt(max(abs(score), kNgramScoreFloor)));
  }
  // Every stream holds the value times one gate, so one sum serves all norms.
  float value_sum = 0.0f;
  for (uint d = tid; d < p.hidden; d += kRowThreads) {
    const float vv = float(v[d]);
    value_sum += vv * vv;
  }
  float value_sums[kStreams] = {value_sum, 0.0f, 0.0f, 0.0f};
  reduce_streams(value_sums, 1, scratch, lane, sg);
  device float *g = gated + ulong(row) * width;
  device bfloat *out = convolution_input + ulong(row) * width;
  for (uint s = 0; s < p.streams; ++s) {
    const float cs = rsqrt(gate[s] * gate[s] * value_sums[0] / p.hidden + kRmsEpsilon);
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const uint c = s * p.hidden + d;
      const float gv = float(v[d]) * gate[s];
      g[c] = gv;
      out[c] = bfloat(gv * cs * convolution_norm[c]);
    }
  }
}
HYPER_STREAM_KERNELS(HYPER_STREAM_INSTANCE, ngram_embedding_gate)

// Depthwise: tap k reads the input (taps - 1 - k) * dilation rows back, before the sequence's first row from its
// history. A verify block's rows (p.tree) count back along their paths.
template <class Stream>
kernel void ngram_embedding_conv(device const bfloat *input [[buffer(0)]],
                                 device const float *taps [[buffer(1)]],
                                 device const float *gated [[buffer(2)]],
                                 device Stream *streams [[buffer(3)]],
                                 device const SplashLaneRows *layout [[buffer(4)]],
                                 device const SplashTreeRow *tree [[buffer(5)]],
                                 constant NgramEmbeddingParams &p [[buffer(6)]],
                                 constant ulong *lanes [[buffer(7)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint width = p.streams * p.hidden;
  const uint c = group.y * kRowThreads + tid, row = group.x, s = group.z;
  if (c >= width || s >= p.sequences) return;
  const SplashLaneRows rows = layout[s];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const uint sets = p.tree ? 1 : 2;
  device const bfloat *sequence = input + ulong(rows.first) * width;
  device const bfloat *history_in = splash_lane_buffer<const bfloat>(lanes, s, sets, 0);
  const int history = int((p.taps - 1) * p.dilation);
  const auto at = [&](int t) -> float {
    return t >= 0 ? float(sequence[ulong(t) * width + c]) : float(history_in[ulong(history + t) * width + c]);
  };
  if (row < rows.rows) {
    // A prompt's rows are a chain.
    const uint packed = rows.first + row;
    const uint path = p.tree ? tree[packed].ancestors : 0u;
    const int depth = p.tree ? int(tree[packed].depth) : int(row);
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
      const int back = depth - int((p.taps - 1 - k) * p.dilation);
      sum += taps[ulong(c) * p.taps + k] * at(back >= 0 && p.tree ? int(splash_path_row(path, uint(back))) : back);
    }
    const ulong i = ulong(packed) * width + c;
    streams[i] = Stream(float(streams[i]) + (gated[i] + splash_silu(sum)));
  } else if (!p.tree && row - rows.rows < uint(history)) {
    // Row rows + j writes history row j, input row rows - history + j.
    const int j = int(row - rows.rows);
    splash_lane_buffer<bfloat>(lanes, s, sets, 1)[ulong(j) * width + c] = bfloat(at(int(rows.rows) - history + j));
  }
}
HYPER_STREAM_KERNELS(HYPER_STREAM_INSTANCE, ngram_embedding_conv)

// The history after a sequence's first `rows` rows, or after the `rows` rows of a verify block's `path` (a row mask).
inline void ngram_history_rows(device const bfloat *input, device const bfloat *history_in,
                               device bfloat *history_out, constant NgramEmbeddingParams &p, uint rows,
                               uint path, uint2 group, uint tid) {
  const uint width = p.streams * p.hidden;
  const uint history = (p.taps - 1) * p.dilation;
  const uint c = group.y * kRowThreads + tid, j = group.x;
  if (c >= width || j >= history) return;
  const int source = int(rows) - int(history) + int(j);
  if (source < 0) {
    history_out[ulong(j) * width + c] = history_in[ulong(int(history) + source) * width + c];
    return;
  }
  const uint row = path ? splash_path_row(path, uint(source)) : uint(source);
  history_out[ulong(j) * width + c] = input[ulong(row) * width + c];
}

// For a state captured inside a prefill command.
kernel void ngram_embedding_history(device const bfloat *input [[buffer(0)]],
                                    device const bfloat *history_in [[buffer(1)]],
                                    device bfloat *history_out [[buffer(2)]],
                                    constant NgramEmbeddingParams &p [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  ngram_history_rows(input, history_in, history_out, p, p.rows, 0, group, tid);
}

// The history after each lane's accepted path (paths[l], a row mask the GPU wrote). A fold takes the path's first
// p.fold_rows rows alone, and a shorter path leaves its history after as it was.
kernel void ngram_embedding_commit(device const bfloat *input [[buffer(0)]],
                                   device const uint *paths [[buffer(1)]],
                                   device const SplashLaneRows *layout [[buffer(2)]],
                                   constant NgramEmbeddingParams &p [[buffer(3)]],
                                   constant ulong *lanes [[buffer(4)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  const uint lane = group.z;
  if (lane >= p.sequences) return;
  const SplashLaneRows rows = layout[lane];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const uint path = paths[lane], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained) return;
  ngram_history_rows(input + ulong(rows.first) * p.streams * p.hidden,
                     splash_lane_buffer<const bfloat>(lanes, lane, 2, 0), splash_lane_buffer<bfloat>(lanes, lane, 2, 1),
                     p, taken, path, group.xy, tid);
}

// The table rows of each verify row: heads of the 2- to ngram-gram hashes along its path, cut at EOS or the sequence's
// start, as qwen4PleRows computes them on the CPU. A row of no lane takes lane 0's anchor's.
kernel void ngram_embedding_hash(device const uint *tokens [[buffer(0)]],
                                 device const SplashTreeRow *tree [[buffer(1)]],
                                 device const SplashLaneRows *lane_rows [[buffer(2)]],
                                 device const uint *before [[buffer(3)]],
                                 device uint *indices [[buffer(4)]],
                                 constant NgramHashParams &p [[buffer(5)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows) return;
  uint lane = splash_lane_of_row(lane_rows, p.lanes, index), at = index;
  if (lane == ~0u) {
    lane = 0;
    at = lane_rows[0].first;
  }
  const uint first = lane_rows[lane].first;
  // The row's token, then its ancestors' up to the anchor, then those before the lane's first row; EOS from a cut on.
  ulong context[NGRAM_EMBEDDING_MAXIMUM_NGRAM] = {tokens[at]};
  bool cut = false;
  uint row = at - first;
  const uint depth = tree[at].depth;
  for (uint back = 1; back < p.ngram; ++back) {
    uint previous;
    if (back <= depth) {
      row = tree[first + row].parent;
      previous = tokens[first + row];
    } else {
      previous = before[lane * (p.ngram - 1) + (back - depth - 1)];
    }
    cut = cut || previous == NGRAM_EMBEDDING_NONE || previous == p.eos;
    context[back] = cut ? p.eos : previous;
  }
  const uint heads = (p.ngram - 1) * p.heads_per_ngram;
  for (uint gram = 2; gram <= p.ngram; ++gram) {
    ulong mixed = context[0] * p.multipliers[0];
    for (uint j = 1; j < gram; ++j) mixed ^= context[j] * p.multipliers[j];
    for (uint g = 0; g < p.heads_per_ngram; ++g) {
      const uint head = (gram - 2) * p.heads_per_ngram + g;
      indices[ulong(index) * heads + head] = uint(mixed % p.vocabularies[head] + p.offsets[head]);
    }
  }
}
