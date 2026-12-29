// The block residual mix and the short convolution as 1.7.4 computed them, for
// their error against fp64 beside that of this tree's own kernels
// (convolution-mix-kernels, mixConvPrecisionTest). Compiled with the
// production flags and the mix's file-scope pragma; 1.7.4's convolution, whose
// file had none, turns reassociation back on in its own body.
#pragma clang fp reassociate(off)
#include "metal/abi/BlockResidualMix.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/ShortConvolution.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

namespace precision_test {

constant constexpr uint kThreads = 1024;
constant constexpr uint kSimdgroups = kThreads / 32;
constant constexpr uint kStates = BLOCK_RESIDUAL_MIX_MAXIMUM_STATES;

struct Shared {
  float partials[2 * kStates * kSimdgroups];
  float inverse[kStates];
  float weights[kStates];
};

// Thread i's sum i over the simdgroups' partials, in order.
inline float total_of(threadgroup const float *partials, uint slot) {
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += partials[slot * kSimdgroups + g];
  return total;
}

// A row's states: the stack's planes, then the fp32 current row.
struct Row {
  device const bfloat *stack;
  device const float *current;
  uint stack_states;
  uint plane;
  float state(uint s, uint d) const { return s < stack_states ? float(stack[ulong(s) * plane + d]) : current[d]; }
};

}  // namespace precision_test

// One query's mix of a row's states (fp32 current rows) to `output`
// [rows][hidden] as 1.7.4 ran it: each state's inverse RMS, a pass and a
// reduction, then the query's dot with each normalized state, another, each
// total a thread's in simdgroup order, and thread 0's softmax. Grid: rows.
kernel void mix_precision_test(device const bfloat *stack [[buffer(0)]], device const float *current [[buffer(1)]],
                               device const float *query [[buffer(2)]], device float *output [[buffer(3)]],
                               constant BlockResidualMixParams &p [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace precision_test;
  threadgroup Shared shared;
  const Row mix{stack + ulong(row) * p.hidden, current + ulong(row) * p.hidden, p.stack, p.stack_plane};
  const uint states = p.stack + 1;
  float squares[kStates];
  for (uint s = 0; s < kStates; ++s) squares[s] = 0.0f;
  for (uint d = tid; d < p.hidden; d += kThreads)
    for (uint s = 0; s < kStates; ++s)
      if (s < states) {
        const float x = mix.state(s, d);
        squares[s] += x * x;
      }
  for (uint s = 0; s < kStates; ++s) {
    const float sum = simd_sum(squares[s]);
    if (lane == 0) shared.partials[s * kSimdgroups + sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < states) shared.inverse[tid] = rsqrt(total_of(shared.partials, tid) / p.hidden + kRmsEpsilon);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dots[kStates];
  for (uint s = 0; s < kStates; ++s) dots[s] = 0.0f;
  for (uint d = tid; d < p.hidden; d += kThreads) {
    const float w = query[d];
    for (uint s = 0; s < kStates; ++s)
      if (s < states) dots[s] += w * (mix.state(s, d) * shared.inverse[s]);
  }
  for (uint s = 0; s < kStates; ++s) {
    const float sum = simd_sum(dots[s]);
    if (lane == 0) shared.partials[(kStates + s) * kSimdgroups + sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < states) shared.weights[tid] = total_of(shared.partials, kStates + tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float maximum = -INFINITY, total = 0.0f;
    for (uint s = 0; s < states; ++s) maximum = max(maximum, shared.weights[s] * p.scale);
    for (uint s = 0; s < states; ++s) total += shared.weights[s] = exp(shared.weights[s] * p.scale - maximum);
    for (uint s = 0; s < states; ++s) shared.weights[s] /= total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = tid; d < p.hidden; d += kThreads) {
    float sum = 0.0f;
    for (uint s = 0; s < states; ++s) sum += shared.weights[s] * (mix.state(s, d) * shared.inverse[s]);
    output[ulong(row) * p.hidden + d] = sum;
  }
}

// One row's short convolution of static taps along a chain (rows t - 3 ..
// t of `input`, the state before the first row zero) as 1.7.4 ran it, Sum onto
// a bf16 residual, at each channel: its sums as the compiler may order them
// (its short_convolution.metal had no pragma), its rounding to bf16 outside
// them, where no compiler takes it for nothing. Grid: (rows, channel groups of
// 256).
inline float convolve_reassociated(device const bfloat *input, device const float *taps, uint channels, uint row,
                                   uint c) {
#pragma clang fp reassociate(on)
  float sum = 0.0f;
  for (uint k = 0; k < SHORT_CONVOLUTION_TAPS; ++k) {
    const int back = int(row) - int(k);
    const float x = back >= 0 ? float(input[ulong(back) * channels + c]) : 0.0f;
    sum += taps[ulong(c) * SHORT_CONVOLUTION_TAPS + (SHORT_CONVOLUTION_TAPS - 1 - k)] * x;
  }
  return (sum + float(input[ulong(row) * channels + c])) / sqrt(float(SHORT_CONVOLUTION_TAPS + 1));
}
kernel void conv_precision_test(device const bfloat *input [[buffer(0)]], device const float *taps [[buffer(1)]],
                                device const bfloat *residual [[buffer(2)]], device float *output [[buffer(3)]],
                                constant uint &channels [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, c = group.y * 256 + tid;
  if (c >= channels) return;
  const ulong i = ulong(row) * channels + c;
  output[i] = float(residual[i]) + float(bfloat(convolve_reassociated(input, taps, channels, row, c)));
}
