#pragma once
// Core EXL3 Metal primitives: MUL1/MCG register codebooks, circular tail-biting 16x16 tile bit-stream readers
// (integer and fractional rates K = n / 16 for even n in [16, 128]), normalized block-128/256 Sylvester
// Walsh-Hadamard transforms, and EXL3 ngram_codec token embedding group decode.
#include "metal/abi/Exl3.h"
#include "metal/kernels/common/hadamard.h"
#include <metal_stdlib>

using namespace metal;

// 1 / sqrt(128) in exact IEEE-754 fp32, matching CPU 1.0f / std::sqrt(128.0f).
constant constexpr float kExl3Had128Scale = 0.088388346135616302490234375f;
// 1 / sqrt(256) = 1 / 16 (exact power of two).
constant constexpr float kExl3Had256Scale = 0.0625f;

// Exact fp16 MUL1 codebook constants: w = fma(half(1024 + byte_sum), alpha, beta).
constant constexpr float kExl3Mul1Alpha = 0.00676727294921875f; // half(0x1EEE)
constant constexpr float kExl3Mul1Beta = -10.3828125f;          // half(0xC931)

// Unscaled fp16 MUL1 decode: returns exact half2(1024 + byte_sum) so alpha*acc + beta*sum_x can be hoisted out of K-loops.
inline half2 exl3_decode_mul1_raw_2(uint2 cw) {
  const uint2 mixed = cw * uint2(0x83DCD12Du);
  const uint2 s = (mixed & uint2(0x00FF00FFu)) + ((mixed >> 8u) & uint2(0x00FF00FFu));
  const ushort2 sum = ushort2(s) + ushort2(s >> 16u) + ushort2(0x6400u);
  return as_type<half2>(sum);
}

// Exact fp16 MUL1 codebook decode of two 16-bit codewords (zero LUT, SWAR byte-sum, assumes cw in 0..0xFFFF).
inline half2 exl3_decode_mul1_2(uint2 cw) {
  return fma(exl3_decode_mul1_raw_2(cw), as_type<half2>(ushort2(0x1EEEu)), as_type<half2>(ushort2(0xC931u)));
}

// Exact fp16 MCG codebook decode of two 16-bit codewords (3 register ALU ops, zero LUT).
inline half2 exl3_decode_mcg_2(uint2 cw) {
  const uint2 r = ((cw * uint2(0xCBAC1FEDu)) & uint2(0x8FFF8FFFu)) ^ uint2(0x3B603B60u);
  const half4 h = as_type<half4>(r);
  return half2(h.x + h.y, h.z + h.w);
}

template <uint Codebook>
inline half2 exl3_decode2(uint2 cw) {
  if constexpr (Codebook == Exl3Mcg) return exl3_decode_mcg_2(cw);
  return exl3_decode_mul1_2(cw);
}

inline half exl3_decode_mul1(uint cw) { return exl3_decode_mul1_2(uint2(cw & 0xFFFFu, 0u)).x; }
inline half exl3_decode_mcg(uint cw) { return exl3_decode_mcg_2(uint2(cw & 0xFFFFu, 0u)).x; }

// One past the last bit of weight t's 16-bit codeword window inside a tile of `n` uint16 halfwords: floor((t+1)*n/16).
inline constexpr uint exl3_bit_end(uint n, uint t) { return ((t + 1u) * n) >> 4u; }

// Reads the 64 circular bitstream bits ending at bit `end` (1 <= end <= 16*n) from `words[0..nwords-1]`.
// Uses two 32-bit funnels of adjacent words so `s == 0` never shifts by 32.
inline ulong exl3_window64(device const uint *words, uint end, uint nwords) {
  const uint last = (end - 1u) >> 5u;
  const uint prev = last == 0u ? nwords - 1u : last - 1u;
  const uint third = prev == 0u ? nwords - 1u : prev - 1u;
  const uint s = (0u - end) & 31u;
  const uint a = words[last];
  const uint b = words[prev];
  const uint c = words[third];
  const uint lo = uint(((ulong(b) << 32u) | ulong(a)) >> s);
  const uint hi = uint(((ulong(c) << 32u) | ulong(b)) >> s);
  return (ulong(hi) << 32u) | ulong(lo);
}

// Extracts the 8 consecutive 16-bit codewords belonging to tile slot group `g` (0..31) of one 16x16 EXL3 tile.
// Direct L1-cached device loads (zero dynamic simd_shuffle, which stalls Apple9's crossbar).
// `fixed_n` is a Metal function constant (32, 40, 64, 96, or 0 for generic) so unused branches are dead-code-eliminated.
inline void exl3_lane_codewords_fc(device const uint *words, uint n, uint fixed_n, uint g, thread uint (&cw)[8]) {
  if (fixed_n == 32u) {
    const uint idx = g >> 1u;
    const uint a = words[idx];
    const uint b = words[(idx + 15u) & 15u];
    const uint lo = (g & 1u) ? a : ((b << 16u) | (a >> 16u));
    cw[0] = extract_bits(lo, 14u, 16u);
    cw[1] = extract_bits(lo, 12u, 16u);
    cw[2] = extract_bits(lo, 10u, 16u);
    cw[3] = extract_bits(lo, 8u, 16u);
    cw[4] = extract_bits(lo, 6u, 16u);
    cw[5] = extract_bits(lo, 4u, 16u);
    cw[6] = extract_bits(lo, 2u, 16u);
    cw[7] = lo & 0xFFFFu;
  } else if (fixed_n == 64u) {
    const uint a = words[g];
    const uint b = words[(g + 31u) & 31u];
    const uint hi = (a >> 16u) | (b << 16u);
    cw[0] = extract_bits(hi, 12u, 16u);
    cw[1] = extract_bits(hi, 8u, 16u);
    cw[2] = extract_bits(hi, 4u, 16u);
    cw[3] = hi & 0xFFFFu;
    cw[4] = extract_bits(a, 12u, 16u);
    cw[5] = extract_bits(a, 8u, 16u);
    cw[6] = extract_bits(a, 4u, 16u);
    cw[7] = a & 0xFFFFu;
  } else if (fixed_n == 40u) {
    const uint e7 = (g + 1u) * 20u;
    const uint last = (e7 - 1u) >> 5u;
    const uint prev = last == 0u ? 19u : last - 1u;
    const uint s = (0u - e7) & 31u;
    const ulong bits = ((ulong(words[prev]) << 32u) | ulong(words[last])) >> s;
    const uint lo = uint(bits);
    cw[0] = uint(bits >> 18u) & 0xFFFFu;
    cw[1] = extract_bits(lo, 15u, 16u);
    cw[2] = extract_bits(lo, 13u, 16u);
    cw[3] = extract_bits(lo, 10u, 16u);
    cw[4] = extract_bits(lo, 8u, 16u);
    cw[5] = extract_bits(lo, 5u, 16u);
    cw[6] = extract_bits(lo, 3u, 16u);
    cw[7] = lo & 0xFFFFu;
  } else if (fixed_n == 96u) {
    const uint last = (3u * g + 2u) >> 1u;
    const uint prev = last - 1u;
    const uint third = last == 1u ? 47u : last - 2u;
    const uint a = words[last];
    const uint b = words[prev];
    const uint c = words[third];
    const bool odd = (g & 1u) != 0u;
    const uint lo = odd ? a : ((b << 16u) | (a >> 16u));
    const uint hi = odd ? b : ((c << 16u) | (b >> 16u));
    cw[0] = extract_bits(hi, 10u, 16u);
    cw[1] = extract_bits(hi, 4u, 16u);
    cw[2] = ((lo >> 30u) | (hi << 2u)) & 0xFFFFu;
    cw[3] = ((lo >> 24u) | (hi << 8u)) & 0xFFFFu;
    cw[4] = ((lo >> 18u) | (hi << 14u)) & 0xFFFFu;
    cw[5] = extract_bits(lo, 12u, 16u);
    cw[6] = extract_bits(lo, 6u, 16u);
    cw[7] = lo & 0xFFFFu;
  } else {
    const uint nwords = n >> 1u;
    const uint t0 = g * 8u;
    if (n <= 96u) {
      const uint e7 = exl3_bit_end(n, t0 + 7u);
      const ulong bits = exl3_window64(words, e7, nwords);
#pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        const uint sh = e7 - exl3_bit_end(n, t0 + j);
        cw[j] = uint((bits >> sh) & 0xFFFFu);
      }
    } else {
      const uint e3 = exl3_bit_end(n, t0 + 3u);
      const ulong b0 = exl3_window64(words, e3, nwords);
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint sh = e3 - exl3_bit_end(n, t0 + j);
        cw[j] = uint((b0 >> sh) & 0xFFFFu);
      }
      const uint e7 = exl3_bit_end(n, t0 + 7u);
      const ulong b1 = exl3_window64(words, e7, nwords);
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint sh = e7 - exl3_bit_end(n, t0 + 4u + j);
        cw[4u + j] = uint((b1 >> sh) & 0xFFFFu);
      }
    }
  }
}

inline void exl3_lane_codewords(device const uint *words, uint n, uint lane, thread uint (&cw)[8]) {
  exl3_lane_codewords_fc(words, n, 0u, lane, cw);
}

// Normalized Sylvester Walsh-Hadamard transform of 128 values across 128 threads (`tid` in 0..127).
inline float exl3_hadamard128(float v, threadgroup float *buf, uint tid) {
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
  return v * kExl3Had128Scale;
}

// Normalized Sylvester Walsh-Hadamard transform of 256 values across 256 threads (`tid` in 0..255).
inline float exl3_hadamard256(float v, threadgroup float *buf, uint tid) {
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
  buf[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peer = buf[tid ^ 128u];
  v = (tid & 128u) ? peer - v : v + peer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return v * kExl3Had256Scale;
}

// Decodes one 256-dim EXL3 ngram_codec token embedding group across 256 threads (`tid` in 0..255):
//   group_words[0]         : fp16 scale
//   group_words[1..16*K]   : 256*K-bit little-endian ring bitstream (symbol i in low K bits of state i)
//   out[tid]               : hadamard256(decode_mul1(state[tid]) * scale) * group_signs[tid]
inline float exl3_embed_decode_group(device const ushort *group_words, uint k_bits, device const half *group_signs,
                                     threadgroup float *buf, uint tid) {
  const float scale = float(as_type<half>(group_words[0]));
  device const ushort *stream = group_words + 1u;
  const uint words = 16u * k_bits;
  const uint mask = (1u << k_bits) - 1u;
  const uint num_syms = (15u + k_bits) / k_bits;
  uint state = 0u;
  for (uint j = 0u; j < num_syms; ++j) {
    const uint pos = (tid - j) & 255u;
    const uint bit = pos * k_bits;
    const uint w = bit >> 4u;
    const uint r = bit & 15u;
    const uint w0 = uint(stream[w]);
    const uint w1 = uint(stream[w + 1u < words ? w + 1u : 0u]);
    const uint sym = ((w0 | (w1 << 16u)) >> r) & mask;
    state |= sym << (j * k_bits);
  }
  const float v = float(exl3_decode_mul1(state & 0xFFFFu)) * scale;
  return exl3_hadamard256(v, buf, tid) * float(group_signs[tid]);
}
