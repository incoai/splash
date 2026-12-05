#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// A looped Qwen4's adapter (model/Qwen4Loop.hpp), on rows of the fp32 streams
// [streams][hidden]: the entry into a pass after the first and the mixers
// inside it, each scaling a projection's values to a reference stream's RMS,
// rms(x) = sqrt(mean(x^2) + eps) per stream. A threadgroup of kRowThreads
// threads per row, kernels for each width of HYPER_CONNECTION_NORM_WIDTHS.

// streams = anchor + gs (n rms(anchor) / rms(n) - anchor)
//         + gm delta rms(anchor) / rms(delta), per stream,
// of streams the pass before's exit e, which it keeps in `exits`, and n its
// RMS norm times `norm`.
template <uint Hidden>
inline void loop_entry_row(device float *streams, device float *exits, device const float *anchor,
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
      exits[base + c] = e;
      streams[base + c] =
          a + state_gate[c] * (e * norm[c] * state_scale - a) + mix_gate[c] * delta[base + c] * delta_scale;
    }
  }
}

// streams = kappa streams + gamma delta rms(streams) / rms(delta), per stream.
template <uint Hidden>
inline void loop_mixer_row(device float *streams, device const float *delta, device const float *kappa,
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
      streams[base + c] = kappa[c] * streams[base + c] + gamma[c] * delta[base + c] * scale;
    }
  }
}

// streams = cd * rms(streams) / rms(cd), per stream, where
// cd = streams + omega * (streams - reference) and rms(x) = sqrt(mean(x^2) + eps).
// Both RMS terms include kRmsEpsilon so exact cancellation stays finite.
template <uint Hidden>
inline void loop_cd_row(device float *streams, device const float *reference, float omega, uint row, uint tid,
                        uint lane, uint sg, threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float final_squares[kStreams] = {}, cd_squares[kStreams] = {};
  float cd_values[kStreams][kValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float f = streams[base + c], r = reference[base + c];
      const float cd = f + omega * (f - r);
      cd_values[s][i] = cd;
      final_squares[s] += f * f;
      cd_squares[s] += cd * cd;
    }
  reduce_streams(final_squares, kStreams, scratch, lane, sg);
  reduce_streams(cd_squares, kStreams, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    // Exact equality guard prevents fast-math sqrt(x) / sqrt(x) != 1.0f at fixed points (f == r).
    const float scale = final_squares[s] == cd_squares[s]
                            ? 1.0f
                            : sqrt(final_squares[s] / Hidden + kRmsEpsilon) / sqrt(cd_squares[s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      streams[base + c] = cd_values[s][i] * scale;
    }
  }
}

#define LOOP_ADAPTER_KERNELS(hidden)                                                                            \
  kernel void loop_adapter_entry_##hidden(                                                                       \
      device float *streams [[buffer(0)]], device float *exits [[buffer(1)]],                                    \
      device const float *anchor [[buffer(2)]], device const float *delta [[buffer(3)]],                         \
      device const float *norm [[buffer(4)]], device const float *state_gate [[buffer(5)]],                      \
      device const float *mix_gate [[buffer(6)]], constant HyperConnectionParams &p [[buffer(7)]],               \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                     \
    threadgroup float scratch[kSimdgroups * kStreams];                                                           \
    if (row >= p.rows) return;                                                                                   \
    loop_entry_row<hidden>(streams, exits, anchor, delta, norm, state_gate, mix_gate, row, tid, lane, sg,        \
                           scratch);                                                                             \
  }                                                                                                              \
  kernel void loop_adapter_mixer_##hidden(                                                                       \
      device float *streams [[buffer(0)]], device const float *delta [[buffer(1)]],                              \
      device const float *kappa [[buffer(2)]], device const float *gamma [[buffer(3)]],                          \
      constant HyperConnectionParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],                \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                              \
    threadgroup float scratch[kSimdgroups * kStreams];                                                           \
    if (row >= p.rows) return;                                                                                   \
    loop_mixer_row<hidden>(streams, delta, kappa, gamma, row, tid, lane, sg, scratch);                           \
  }                                                                                                              \
  kernel void loop_adapter_cd_##hidden(                                                                          \
      device float *streams [[buffer(0)]], device const float *reference [[buffer(1)]],                          \
      constant HyperLoopCdParams &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],                    \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                              \
    threadgroup float scratch[kSimdgroups * kStreams];                                                           \
    if (row >= p.rows) return;                                                                                   \
    loop_cd_row<hidden>(streams, reference, p.omega, row, tid, lane, sg, scratch);                               \
  }

HYPER_CONNECTION_NORM_WIDTHS(LOOP_ADAPTER_KERNELS)

#undef LOOP_ADAPTER_KERNELS
