#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// A looped Qwen4's adapter on rows of streams [streams][hidden], with rms(x) = sqrt(mean(x^2) + eps) per stream.

// streams = anchor + gs (n rms(anchor) / rms(n) - anchor) + gm delta rms(anchor) / rms(delta), per stream, n being
// the RMS norm of the last pass's exit times `norm`; the exit is kept in `exits`.
template <uint Hidden, class Stream>
inline void loop_entry_row(device Stream *streams, device Stream *exits, device const Stream *anchor,
                           device const float *delta, device const float *norm, device const float *state_gate,
                           device const float *mix_gate, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float anchors[kStreams] = {}, exit_squares[kStreams] = {}, normed[kStreams] = {}, deltas[kStreams] = {};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float a = anchor[base + c], e = streams[base + c], w = norm[c], d = delta[base + c];
      anchors[s] += a * a;
      exit_squares[s] += e * e;
      normed[s] += e * e * w * w;
      deltas[s] += d * d;
    }
  reduce_streams(anchors, kStreams, scratch, lane, sg);
  reduce_streams(exit_squares, kStreams, scratch, lane, sg);
  reduce_streams(normed, kStreams, scratch, lane, sg);
  reduce_streams(deltas, kStreams, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float rms_anchor = sqrt(anchors[s] / Hidden + kRmsEpsilon);
    const float inverse = rsqrt(exit_squares[s] / Hidden + kRmsEpsilon);
    // n = e w inverse, whose RMS is inverse sqrt(mean(e^2 w^2)).
    const float state_scale = inverse * rms_anchor / sqrt(inverse * inverse * normed[s] / Hidden + kRmsEpsilon);
    const float delta_scale = rms_anchor / sqrt(deltas[s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float a = anchor[base + c], e = streams[base + c];
      exits[base + c] = streams[base + c];
      streams[base + c] = Stream(a + state_gate[c] * (e * norm[c] * state_scale - a) +
                                 mix_gate[c] * delta[base + c] * delta_scale);
    }
  }
}

// streams = kappa streams + gamma delta rms(streams) / rms(delta), per stream.
template <uint Hidden, class Stream>
inline void loop_mixer_row(device Stream *streams, device const float *delta, device const float *kappa,
                           device const float *gamma, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float squares[kStreams] = {}, deltas[kStreams] = {};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float x = streams[base + c], d = delta[base + c];
      squares[s] += x * x;
      deltas[s] += d * d;
    }
  reduce_streams(squares, kStreams, scratch, lane, sg);
  reduce_streams(deltas, kStreams, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float scale = sqrt(squares[s] / Hidden + kRmsEpsilon) / sqrt(deltas[s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      streams[base + c] = Stream(kappa[c] * float(streams[base + c]) + gamma[c] * delta[base + c] * scale);
    }
  }
}

#define LOOP_ADAPTER_KERNELS(hidden, Stream, suffix)                                                            \
  kernel void loop_adapter_entry_##hidden##suffix(                                                               \
      device Stream *streams [[buffer(0)]], device Stream *exits [[buffer(1)]],                                  \
      device const Stream *anchor [[buffer(2)]], device const float *delta [[buffer(3)]],                        \
      device const float *norm [[buffer(4)]], device const float *state_gate [[buffer(5)]],                      \
      device const float *mix_gate [[buffer(6)]], constant HyperConnectionParams &p [[buffer(7)]],               \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                     \
    threadgroup float scratch[kSimdgroups * kStreams];                                                           \
    if (row >= p.rows) return;                                                                                   \
    loop_entry_row<hidden>(streams, exits, anchor, delta, norm, state_gate, mix_gate, row, tid, lane, sg,        \
                           scratch);                                                                             \
  }                                                                                                              \
  kernel void loop_adapter_mixer_##hidden##suffix(                                                               \
      device Stream *streams [[buffer(0)]], device const float *delta [[buffer(1)]],                             \
      device const float *kappa [[buffer(2)]], device const float *gamma [[buffer(3)]],                          \
      constant HyperConnectionParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],                \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                              \
    threadgroup float scratch[kSimdgroups * kStreams];                                                           \
    if (row >= p.rows) return;                                                                                   \
    loop_mixer_row<hidden>(streams, delta, kappa, gamma, row, tid, lane, sg, scratch);                           \
  }

#define LOOP_ADAPTER_WIDTH(hidden) HYPER_STREAM_KERNELS(LOOP_ADAPTER_KERNELS, hidden)

HYPER_CONNECTION_NORM_WIDTHS(LOOP_ADAPTER_WIDTH)

#undef LOOP_ADAPTER_WIDTH
#undef LOOP_ADAPTER_KERNELS
