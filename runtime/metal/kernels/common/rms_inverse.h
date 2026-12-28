#pragma once

#include "metal/abi/KernelABI.h"

constant constexpr float kRmsEpsilon = SPLASH_RMS_EPSILON;

// A type per epsilon, so that it stays a compile-time value in a function that is not inlined.
#define SPLASH_RMS_EPSILON_TYPE(epsilon, Type, suffix)                         \
  struct Type {                                                                \
    static constexpr constant float value = epsilon;                           \
  };
SPLASH_RMS_EPSILONS(SPLASH_RMS_EPSILON_TYPE)
#undef SPLASH_RMS_EPSILON_TYPE

// Reduced per simdgroup, then in simdgroup order by every thread (identical
// bits under reassociate(off), avoiding a second threadgroup barrier).
// Callers that invoke rms_inverse_of_sums twice on the same `reductions` slice
// must insert a threadgroup_barrier(mem_flags::mem_threadgroup) between calls
// or pass disjoint slices (as norm_rms_residual_rms_row does with reductions
// and reductions + 8).
template <ushort Simdgroups = 8, class Epsilon = RmsEpsilon>
inline float rms_inverse_of_sums(float sum, uint width, threadgroup float *reductions,
                                 uint /*thread_index*/, uint lane, uint simd_group) {
#pragma clang fp reassociate(off)
  sum = simd_sum(sum);
  if (lane == 0)
    reductions[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
#pragma unroll
  for (uint i = 0; i < Simdgroups; ++i)
    total += reductions[i];
  return rsqrt(total / width + Epsilon::value);
}

// A thread's columns thread_index + 256 i, in order.
template <class Row>
inline float row_squares(Row row, uint width, uint thread_index) {
#pragma clang fp reassociate(off)
  float sum = 0.0f;
  for (uint column = thread_index; column < width; column += 256) {
    float value = float(row[column]);
    sum += value * value;
  }
  return sum;
}

template <class Epsilon = RmsEpsilon, class T>
inline float rms_inverse(device const T *row_input, uint width,
                         threadgroup float *reductions, uint thread_index,
                         uint lane, uint simd_group) {
  return rms_inverse_of_sums<8, Epsilon>(row_squares(row_input, width, thread_index), width, reductions,
                                         thread_index, lane, simd_group);
}
