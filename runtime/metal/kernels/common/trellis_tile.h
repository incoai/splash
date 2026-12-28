#pragma once
// oQh tensors (metal/abi/Trellis.h) on the GGUF tiles: their input rotation, staged decode and output transform.
// Includers set `#pragma clang fp reassociate(off)` first.
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/trellis.h"

#include <metal_stdlib>
using namespace metal;

// H (D x) / sqrt(Block) of one block in fp32, stored as bf16; Split also stores the bf16 rounding remainder at `low`.
// Thread 0 returns the sum of the stored values. Thread tid = lane + 32 sg holds values tid + Threads i.
template <uint Block, bool Split, class Load>
inline float trellis_rotate_block(Load load, device const uint *signs, uint bit, device bfloat *output,
                                  device bfloat *low, uint tid, threadgroup float *values,
                                  threadgroup float *partial) {
  const auto store = [&](uint j, float v) __attribute__((always_inline)) {
    const bfloat high = bfloat(v);
    output[j] = high;
    if constexpr (Split) {
      const bfloat rest = bfloat(v - float(high));
      low[j] = rest;
      return float(high) + float(rest);
    }
    return float(high);
  };
  constexpr uint Threads = trellis_rotation_threads(Block), V = Block / Threads, S = Threads / 32;
  static_assert(trellis_rotation_block(Block) && V * Threads == Block, "a rotation block the kernels take");
  const uint lane = tid % 32, sg = tid / 32;
  const float scale = rsqrt(float(Block));
  float v[V];
#pragma unroll
  for (uint i = 0; i < V; ++i) {
    const uint j = tid + i * Threads, k = bit + j;
    const float x = load(j);
    v[i] = hadamard32((signs[k / 32] >> (k % 32)) & 1u ? -x : x, lane);
  }
#pragma unroll
  for (uint stride = 1; stride < V; stride *= 2)
#pragma unroll
    for (uint i = 0; i < V; ++i)
      if (!(i & stride)) {
        const float a = v[i], b = v[i + stride];
        v[i] = a + b;
        v[i + stride] = a - b;
      }
  float sum = 0.0f;
  if constexpr (S == 1) {
#pragma unroll
    for (uint i = 0; i < V; ++i) sum += store(tid + i * Threads, v[i] * scale);
    return simd_sum(sum);
  } else {
#pragma unroll
    for (uint i = 0; i < V; ++i) values[tid + i * Threads] = v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg; i < V; i += S) {
      float w[S];
#pragma unroll
      for (uint s = 0; s < S; ++s) w[s] = values[lane + 32 * s + Threads * i];
#pragma unroll
      for (uint stride = 1; stride < S; stride *= 2)
#pragma unroll
        for (uint s = 0; s < S; ++s)
          if (!(s & stride)) {
            const float a = w[s], b = w[s + stride];
            w[s] = a + b;
            w[s + stride] = a - b;
          }
#pragma unroll
      for (uint s = 0; s < S; ++s) sum += store(lane + 32 * s + Threads * i, w[s] * scale);
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (tid == 0)
      for (uint s = 0; s < S; ++s) total += partial[s];
    return total;
  }
}

// Codes up to T3 are staged as q - 126 (trellis_staged_centre): the rest of their centre times the row's input sum.
inline float trellis_correction(uint code, device const float *sums, uint blocks) {
  if (code > TrellisT3) return 0.0f;
  float sum = 0.0f;
  for (uint b = 0; b < blocks; ++b) sum += sums[b];
  return kTrellisCentreRest * sum;
}

// One row's output transform over an output block: v[j] the sum of block column 32 j + lane, `signs` a bit per column
// of the tensor. Columns' scales first, then H128 / sqrt(128), then the signs.
inline float4 trellis_output(float4 v, float correction, device const float *scales, device const uint *signs,
                             uint local0, uint lane) {
#pragma unroll
  for (uint j = 0; j < 4; ++j) v[j] = (v[j] + correction) * scales[local0 + j * 32 + lane];
  v = hadamard4(hadamard32(v, lane)) * rsqrt(float(TRELLIS_OUTPUT_BLOCK));
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    const uint c = local0 + j * 32 + lane;
    if ((signs[c / 32] >> (c % 32)) & 1u) v[j] = -v[j];
  }
  return v;
}

// Stores trellis_output, plus with Residual the residual, at at0 + 32 j + lane.
template <class Out, bool Residual>
inline void trellis_store_row(float4 v, float correction, device const float *scales, device const uint *signs,
                              uint local0, device const bfloat *residual, device Out *output, ulong at0, uint lane) {
  v = trellis_output(v, correction, scales, signs, local0, lane);
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    float value = v[j];
    const ulong at = at0 + j * 32 + lane;
    if constexpr (Residual) value += float(residual[at]);
    output[at] = Out(value);
  }
}
