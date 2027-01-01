#include "metal/kernels/common/fixed_shapes.h"
#include "metal/kernels/decode/manifold_stream_input.metal"

// mhc_post_mix_input_r1_p2 and mhc_combine_post_mix_input_r1_p2 with the one
// row in their code : the text of
// manifold_stream_input.metal, whose first loads wait for no parameters. The
// buffer where these were holds the record of the rest
// (common/fixed_shapes.h): the width of the mean squares, the iterations and
// the two epsilons, then the zero.
inline ManifoldAheadParams stream_input_fixed(device const uint4 *words, uint simdgroup) {
  const FixedRecord w = fixed_record(words, simdgroup);
  return {{1, w.low.x, w.low.y, as_type<float>(w.low.z), as_type<float>(w.low.w)}, w.high.x};
}

[[max_total_threads_per_threadgroup(MHC_THREADS / 2)]] kernel void mhc_post_mix_input_fixed(
    device const float *streams [[buffer(0)]], device const bfloat *branch [[buffer(1)]],
    device const float *mixes [[buffer(2)]], device const float *fn [[buffer(3)]], device float *next [[buffer(4)]],
    device coherent(device) float *chunks [[buffer(5)]], device const float *scale [[buffer(6)]],
    device const float *base [[buffer(7)]], device float *next_mixes [[buffer(8)]],
    device const float *norm [[buffer(9)]], device bfloat *output [[buffer(10)]],
    device coherent(device) float *inputs [[buffer(11)]], device atomic_uint *counts [[buffer(12)]],
    device const uint4 *words [[buffer(13)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const ManifoldAheadParams p = stream_input_fixed(words, sg);
  threadgroup stream_input::Stage<1> stage;
  stream_input::pass<1, 2>(stream_input::Attention{branch},
                           stream_input::Buffers{streams, mixes, fn, next, chunks, scale, base, next_mixes, norm,
                                                 output, inputs, counts},
                           p, group, tid, lane, sg, stage);
}

[[max_total_threads_per_threadgroup(MHC_THREADS / 2)]] kernel void mhc_combine_post_mix_input_fixed(
    device const float *streams [[buffer(0)]], device const bfloat *expert_output [[buffer(1)]],
    device const uint *route_rows [[buffer(2)]], device const float *routing_weights [[buffer(3)]],
    device const bfloat *combine_residual [[buffer(4)]], device const float *mixes [[buffer(5)]],
    device const float *fn [[buffer(6)]], device float *next [[buffer(7)]],
    device coherent(device) float *chunks [[buffer(8)]], device const float *scale [[buffer(9)]],
    device const float *base [[buffer(10)]], device float *next_mixes [[buffer(11)]],
    device const float *norm [[buffer(12)]], device bfloat *output [[buffer(13)]],
    device coherent(device) float *inputs [[buffer(14)]], device atomic_uint *counts [[buffer(15)]],
    device const uint4 *words [[buffer(16)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const ManifoldAheadParams p = stream_input_fixed(words, sg);
  threadgroup stream_input::Stage<1> stage;
  stream_input::pass<1, 2>(stream_input::Experts{expert_output, route_rows, routing_weights, combine_residual},
                           stream_input::Buffers{streams, mixes, fn, next, chunks, scale, base, next_mixes, norm,
                                                 output, inputs, counts},
                           p, group, tid, lane, sg, stage);
}
