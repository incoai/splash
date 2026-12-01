#include "metal/abi/KernelABI.h"
#include "metal/abi/Normalization.h"
#include "metal/kernels/common/rms_inverse.h"

// RMS norms of an epsilon of their own (NormEpsilonParams), for Muse
// Glimmer's (model/MuseGlimmer.hpp): its post norms, whose output adds to the
// rows before the mixer or the FFN (norm_rms_add), and the norm without
// weight its token rows take (norm_rms_unweighted). One group of
// SPLASH_NORM_THREADS threads a row, which reduces its squares through
// rms_inverse at the given epsilon. Each
// thread writes only the columns it read, after the reduction, so the output
// may be the input or (norm_rms_add) the residual: the post norms run in
// place over the projection's rows.
// output = residual + rms(input) * weight, in fp32 and rounded once to bf16.
template <class W>
inline void norm_rms_add_row(device const bfloat *input, device const W *weight,
                             device const bfloat *residual, device bfloat *output,
                             NormEpsilonParams params, uint row, uint tid, uint lane, uint sg,
                             threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  const ulong base = ulong(row) * params.width;
  const float inverse =
      rms_inverse(input + base, params.width, reductions, tid, lane, sg, params.epsilon);
  for (uint column = tid; column < params.width; column += SPLASH_NORM_THREADS) {
    const float normalized = (float(input[base + column]) * inverse) * float(weight[column]);
    output[base + column] = bfloat(float(residual[base + column]) + normalized);
  }
}
#define NORM_RMS_ADD(Name, W) \
  kernel void Name(device const bfloat *input [[buffer(0)]], \
      device const W *weight [[buffer(1)]], device const bfloat *residual [[buffer(2)]], \
      device bfloat *output [[buffer(3)]], constant NormEpsilonParams &params [[buffer(4)]], \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[SPLASH_NORM_THREADS / 32]; \
    norm_rms_add_row(input, weight, residual, output, params, row, tid, lane, sg, reductions); \
  }
NORM_RMS_ADD(norm_rms_add, bfloat)
NORM_RMS_ADD(norm_rms_add_f32, float)
#undef NORM_RMS_ADD

// output = rms(input), without weight.
kernel void norm_rms_unweighted(device const bfloat *input [[buffer(0)]],
                                device bfloat *output [[buffer(1)]],
                                constant NormEpsilonParams &params [[buffer(2)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  threadgroup float reductions[SPLASH_NORM_THREADS / 32];
  const ulong base = ulong(row) * params.width;
  const float inverse =
      rms_inverse(input + base, params.width, reductions, tid, lane, sg, params.epsilon);
  for (uint column = tid; column < params.width; column += SPLASH_NORM_THREADS)
    output[base + column] = bfloat(float(input[base + column]) * inverse);
}
