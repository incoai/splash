#pragma once
#include "metal/abi/GyroTqLut.h"
#include "metal/abi/QuantFormat.h"
#include "metal/kernels/common/hadamard.h"
#include <metal_stdlib>

using namespace metal;

// 1 / sqrt(128) in exact IEEE-754 fp32, matching CPU 1.0f / std::sqrt(128.0f).
constant constexpr float kGyroHadamard128Scale = 0.088388346135616302490234375f;

// Cooperatively loads the 2048-entry fp16-pair Hyb codebook into threadgroup memory (128 threads -> 16 loads each).
inline void gyro_load_lut(threadgroup uint *lut, uint tid) {
#pragma unroll
  for (uint i = tid; i < 2048u; i += 128u) lut[i] = kGyroTqLut[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Normalized Sylvester Walsh-Hadamard transform of 128 values across 128 threads.
// Uses SIMD shuffles for strides 1..16 and `buf[128]` for strides 32 and 64.
inline float gyro_hadamard128(float v, threadgroup float *buf, uint tid) {
  v = hadamard32(v, tid & 31u);
  buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float peer = buf[tid ^ 32u];
  v = (tid & 32u) ? peer - v : v + peer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peer = buf[tid ^ 64u];
  v = (tid & 64u) ? peer - v : v + peer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return v * kGyroHadamard128Scale;
}

// Decodes one trellis step (4 unscaled weights) from its 15-bit circular state using the staged codebook.
inline half4 gyro_step_weights(uint state, threadgroup const uint *lut) {
  const uint x = state * 0x9e3779b1u;
  const half2 a = as_type<half2>(lut[x >> 21]);
  const half2 b = as_type<half2>(lut[(x >> 10) & 2047u]);
  return half4(a.x, a.y, b.x, b.y);
}

// One 128-weight Gyro trellis block loaded from Splash's tiled plane0 + meta layout.
template <uint Fmt> struct GyroBlock;

template <> struct GyroBlock<GGUF_FMT_TQ2T> {
  static constexpr constant uint P0 = 8u;
  half d;
  uint w[8];

  inline void load(device const uchar *tw0_b, device const uchar *tmeta_b) thread {
    d = as_type<half>(*(device const ushort *)tmeta_b);
    const uint2 g0 = *(device const uint2 *)(tw0_b);
    const uint2 g1 = *(device const uint2 *)(tw0_b + 1u * QUANT_TILE_ROWS * P0);
    const uint2 g2 = *(device const uint2 *)(tw0_b + 2u * QUANT_TILE_ROWS * P0);
    const uint2 g3 = *(device const uint2 *)(tw0_b + 3u * QUANT_TILE_ROWS * P0);
    w[0] = g0.x; w[1] = g0.y;
    w[2] = g1.x; w[3] = g1.y;
    w[4] = g2.x; w[5] = g2.y;
    w[6] = g3.x; w[7] = g3.y;
  }

  // Four consecutive trellis states for steps 4k..4k+3 (weights 16k..16k+15).
  inline void states4(uint k, thread uint (&s)[4]) const thread {
    const uint word = w[k];
    const uint prev = w[(k + 7u) & 7u] >> 24;
    const uint b0 = word & 0xFFu;
    const uint b1 = (word >> 8) & 0xFFu;
    const uint b2 = (word >> 16) & 0xFFu;
    const uint b3 = word >> 24;
    s[0] = ((prev << 8) | b0) & 0x7FFFu;
    s[1] = ((b0 << 8) | b1) & 0x7FFFu;
    s[2] = ((b1 << 8) | b2) & 0x7FFFu;
    s[3] = ((b2 << 8) | b3) & 0x7FFFu;
  }
};

template <> struct GyroBlock<GGUF_FMT_TQK6> {
  static constexpr constant uint P0 = 6u;
  half d;
  ushort qs16[12];

  inline void load(device const uchar *tw0_b, device const uchar *tmeta_b) thread {
    d = as_type<half>(*(device const ushort *)tmeta_b);
#pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      device const ushort *p = reinterpret_cast<device const ushort *>(tw0_b + j * QUANT_TILE_ROWS * P0);
      qs16[3u * j + 0u] = p[0];
      qs16[3u * j + 1u] = p[1];
      qs16[3u * j + 2u] = p[2];
    }
  }

  inline void states4(uint k, thread uint (&s)[4]) const thread {
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint t = 4u * k + i;
      const uint off = (31u - t) * 6u;
      const uint wb = off >> 4, r = off & 15u;
      const uint w0 = qs16[wb], w1 = qs16[wb + 1u < 12u ? wb + 1u : 0u];
      s[i] = ((w0 | (w1 << 16)) >> r) & 0x7FFFu;
    }
  }
};

template <> struct GyroBlock<GGUF_FMT_TQK7> {
  static constexpr constant uint P0 = 7u;
  half d;
  ushort qs16[14];

  inline void load(device const uchar *tw0_b, device const uchar *tmeta_b) thread {
    d = as_type<half>(*(device const ushort *)tmeta_b);
    uchar qb[28];
#pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      device const uchar *p = tw0_b + j * QUANT_TILE_ROWS * P0;
#pragma unroll
      for (uint i = 0; i < 7u; ++i) qb[7u * j + i] = p[i];
    }
#pragma unroll
    for (uint i = 0; i < 14u; ++i) qs16[i] = ushort(qb[2u * i]) | (ushort(qb[2u * i + 1u]) << 8);
  }

  inline void states4(uint k, thread uint (&s)[4]) const thread {
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint t = 4u * k + i;
      const uint off = (31u - t) * 7u;
      const uint wb = off >> 4, r = off & 15u;
      const uint w0 = qs16[wb], w1 = qs16[wb + 1u < 14u ? wb + 1u : 0u];
      s[i] = ((w0 | (w1 << 16)) >> r) & 0x7FFFu;
    }
  }
};
