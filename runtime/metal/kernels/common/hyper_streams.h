#pragma once

#include "metal/abi/HyperConnection.h"

#include <metal_stdlib>

using namespace metal;

// A threadgroup of kRowThreads threads per row, of up to kStreams streams.
constant constexpr uint kRowThreads = HYPER_CONNECTION_ROW_THREADS;
constant constexpr uint kSimdgroups = kRowThreads / 32;
constant constexpr uint kStreams = HYPER_CONNECTION_MAXIMUM_STREAMS;

// Makes a kernel over bf16 residual streams and, as ..._f32, over fp32 ones.
#define HYPER_STREAM_KERNELS(Kernels, name) Kernels(name, bfloat, ) Kernels(name, float, _f32)
#define HYPER_STREAM_INSTANCE(name, Stream, suffix) \
  template [[host_name(#name #suffix)]] kernel decltype(name<Stream>) name<Stream>;

template <class T> inline T hyper_combined(T x, T branch, float weight) { return x + branch * weight; }

// Every thread gets the sums over the threadgroup, one per stream.
inline void reduce_streams(thread float (&values)[kStreams], uint streams, threadgroup float *scratch,
                           uint lane, uint sg) {
  for (uint s = 0; s < streams; ++s) {
    const float sum = simd_sum(values[s]);
    if (lane == 0) scratch[sg * kStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < streams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kStreams + s];
    values[s] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
