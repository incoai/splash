#include <metal_stdlib>
using namespace metal;
#include "metal/abi/Fv51.h"
#include "metal/kernels/common/message_gate.h"
#include "metal/kernels/common/softcapped_swiglu.h"

namespace {

constant constexpr half kNf4H[16] = {
    -2.73242h, -2.06836h, -1.61816h, -1.25586h, -0.942382h, -0.656738h, -0.387939h, -0.128418h,
     0.128418h, 0.387939h, 0.656738h, 0.942382h, 1.25586h,   1.61816h,   2.06836h,   2.73242h,
};

constant constexpr half kNf3H[8] = {
    -2.15234h, -1.34375h, -0.755859h, -0.245117h, 0.245117h, 0.755859h, 1.34375h, 2.15234h,
};

constant constexpr half kNf5H[32] = {
    -3.26172h, -2.69141h, -2.31836h, -2.02930h, -1.78809h, -1.57715h, -1.38770h, -1.21289h,
    -1.04980h, -0.895507h, -0.748046h, -0.605469h, -0.467285h, -0.331787h, -0.198364h, -0.065979h,
     0.065979h, 0.198364h, 0.331787h, 0.467285h, 0.605469h, 0.748046h, 0.895507h, 1.04980h,
     1.21289h,  1.38770h,  1.57715h,  1.78809h,  2.02930h,  2.31836h,  2.69141h,  3.26172h,
};

// Pairwise LUTs cut lookup count & shift/mask ALU 2x on ALU-bound NF3/NF4/NF5 kernels.
#define NF4_PAIR_ROW(h) \
  half2(kNf4H[0], kNf4H[h]),  half2(kNf4H[1], kNf4H[h]),  half2(kNf4H[2], kNf4H[h]),  half2(kNf4H[3], kNf4H[h]),  \
  half2(kNf4H[4], kNf4H[h]),  half2(kNf4H[5], kNf4H[h]),  half2(kNf4H[6], kNf4H[h]),  half2(kNf4H[7], kNf4H[h]),  \
  half2(kNf4H[8], kNf4H[h]),  half2(kNf4H[9], kNf4H[h]),  half2(kNf4H[10], kNf4H[h]), half2(kNf4H[11], kNf4H[h]), \
  half2(kNf4H[12], kNf4H[h]), half2(kNf4H[13], kNf4H[h]), half2(kNf4H[14], kNf4H[h]), half2(kNf4H[15], kNf4H[h])

constant constexpr half2 kNf4H2[256] = {
    NF4_PAIR_ROW(0),  NF4_PAIR_ROW(1),  NF4_PAIR_ROW(2),  NF4_PAIR_ROW(3),
    NF4_PAIR_ROW(4),  NF4_PAIR_ROW(5),  NF4_PAIR_ROW(6),  NF4_PAIR_ROW(7),
    NF4_PAIR_ROW(8),  NF4_PAIR_ROW(9),  NF4_PAIR_ROW(10), NF4_PAIR_ROW(11),
    NF4_PAIR_ROW(12), NF4_PAIR_ROW(13), NF4_PAIR_ROW(14), NF4_PAIR_ROW(15),
};
#undef NF4_PAIR_ROW

#define NF3_PAIR_ROW(h) \
  half2(kNf3H[0], kNf3H[h]), half2(kNf3H[1], kNf3H[h]), half2(kNf3H[2], kNf3H[h]), half2(kNf3H[3], kNf3H[h]), \
  half2(kNf3H[4], kNf3H[h]), half2(kNf3H[5], kNf3H[h]), half2(kNf3H[6], kNf3H[h]), half2(kNf3H[7], kNf3H[h])

constant constexpr half2 kNf3H2[64] = {
    NF3_PAIR_ROW(0), NF3_PAIR_ROW(1), NF3_PAIR_ROW(2), NF3_PAIR_ROW(3),
    NF3_PAIR_ROW(4), NF3_PAIR_ROW(5), NF3_PAIR_ROW(6), NF3_PAIR_ROW(7),
};
#undef NF3_PAIR_ROW


__attribute__((always_inline)) inline half2 nf3_pair(uint l4, uint h2) {
  return kNf3H2[(l4 & 3u) | ((h2 << 2) & 4u) | ((l4 << 1) & 24u) | ((h2 << 4) & 32u)];
}


__attribute__((always_inline)) inline void nf3_decode16_pl(uint lw, uint hw,
                                                           thread half4 &w0, thread half4 &w1,
                                                           thread half4 &w2, thread half4 &w3) {
  w0 = half4(nf3_pair(lw, hw),             nf3_pair(lw >> 4, hw >> 2));
  w1 = half4(nf3_pair(lw >> 8, hw >> 4),   nf3_pair(lw >> 12, hw >> 6));
  w2 = half4(nf3_pair(lw >> 16, hw >> 8),  nf3_pair(lw >> 20, hw >> 10));
  w3 = half4(nf3_pair(lw >> 24, hw >> 12), nf3_pair(lw >> 28, hw >> 14));
}

inline float4 nf4_g128_range_4r_pl(const device uint4 *pay, const device half *sc,
                                   const constant half4 *xr0, const constant half4 *xr1,
                                   const constant half4 *xr2, const constant half4 *xr3,
                                   uint row_blk, uint lane, uint groups, uint g0, uint g1) {
  float4 acc = float4(0.0f);
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * ulong(groups) + ulong(g);
    float scale = float(sc[idx_g * 32ul + ulong(lane)]);
    const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    uint xb = g * 32u;
    for (uint k = 0u; k < 4u; ++k) {
      uint4 w = wp[k * 32u];
      uint xk = xb + k * 8u;
      auto do_u32 = [&](uint word, uint off) __attribute__((always_inline)) {
        half4 w0 = half4(kNf4H2[word & 255u], kNf4H2[(word >> 8) & 255u]);
        half4 w1 = half4(kNf4H2[(word >> 16) & 255u], kNf4H2[word >> 24]);
        uint x = xk + off;
        a0 = fma(w0, xr0[x], a0); a0 = fma(w1, xr0[x + 1u], a0);
        a1 = fma(w0, xr1[x], a1); a1 = fma(w1, xr1[x + 1u], a1);
        a2 = fma(w0, xr2[x], a2); a2 = fma(w1, xr2[x + 1u], a2);
        a3 = fma(w0, xr3[x], a3); a3 = fma(w1, xr3[x + 1u], a3);
      };
      do_u32(w.x, 0u); do_u32(w.y, 2u); do_u32(w.z, 4u); do_u32(w.w, 6u);
    }
    float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
    acc = fma(float4(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w,
                     s2.x + s2.y + s2.z + s2.w, s3.x + s3.y + s3.z + s3.w),
              float4(scale), acc);
  }
  return acc;
}


constant constexpr float kEmbedNf4F[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f, -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,  1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

constant constexpr float kEmbedNf3F[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f, 0.2450942f, 0.7560053f, 1.3439093f, 2.1519456f,
};

constant constexpr float kTrellisScale = 8.0f / 9.0f;
constant constexpr float kEmbedTailScale = 1.0f / 36.0f;
constant constexpr float kInvSqrt128 = 0.08838834764831845f;
constant constexpr float kInvSqrt8 = 0.35355339059327373f;

inline float fwht32_lane(float v, uint lane) {
  for (ushort s = 1; s < 32; s <<= 1) {
    float other = simd_shuffle_xor(v, s);
    v = ((lane & s) == 0u) ? (v + other) : (other - v);
  }
  return v;
}

inline float fwht128_tg(float v, uint sg, uint lane, threadgroup float buf[4][32]) {
  v = fwht32_lane(v, lane);
  buf[sg][lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v0 = buf[0][lane], v1 = buf[1][lane], v2 = buf[2][lane], v3 = buf[3][lane];
  float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
  float r = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  return r * kInvSqrt128;
}

inline float fwht256_tg(float v, uint sg, uint lane, threadgroup float buf[8][32]) {
  v = fwht32_lane(v, lane);
  buf[sg][lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float x0 = buf[0][lane], x1 = buf[1][lane], x2 = buf[2][lane], x3 = buf[3][lane];
  float x4 = buf[4][lane], x5 = buf[5][lane], x6 = buf[6][lane], x7 = buf[7][lane];
  float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
  float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  float r;
  switch (sg) {
  case 0u: r = b0 + b4; break;
  case 1u: r = b1 + b5; break;
  case 2u: r = b2 + b6; break;
  case 3u: r = b3 + b7; break;
  case 4u: r = b0 - b4; break;
  case 5u: r = b1 - b5; break;
  case 6u: r = b2 - b6; break;
  default: r = b3 - b7; break;
  }
  return r * 0.0625f;
}

// 4-step trellis hash: maps 4 state indices to 128 KB codebook indices and returns sign bits in h0.
__attribute__((always_inline)) inline ushort4 trellis_hash4(ushort4 s0, thread ushort4 &h0) {
  h0 = (s0 ^ (s0 >> 8)) * ushort4(34997u);
  h0 = (h0 ^ (h0 >> 7)) * ushort4(56109u);
  ushort4 u0 = h0 ^ (h0 >> 9);
  return (u0 & ushort4(0x0FFFu)) | ((u0 >> 2) & ushort4(0x3000u));
}


// 1-row 4-step trellis decode; sign-flips x so the ALU overlaps with L2 codebook loads.
template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4(thread Acc4 &acc0, thread Acc4 &acc1, ushort4 s0,
                                                        XPtr x_chunk, CbPtr cb128k, uint x_base) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);

  half4 w0 = cb128k[i0.x], w1 = cb128k[i0.y], w2 = cb128k[i0.z], w3 = cb128k[i0.w];
  half4 x0 = x_chunk[x_base + 0u], x1 = x_chunk[x_base + 1u], x2 = x_chunk[x_base + 2u], x3 = x_chunk[x_base + 3u];
  x0 = as_type<half4>(as_type<ushort4>(x0) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  x1 = as_type<half4>(as_type<ushort4>(x1) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  x2 = as_type<half4>(as_type<ushort4>(x2) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  x3 = as_type<half4>(as_type<ushort4>(x3) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
  acc0 = fma(Acc4(w0), Acc4(x0), acc0); acc1 = fma(Acc4(w1), Acc4(x1), acc1);
  acc0 = fma(Acc4(w2), Acc4(x2), acc0); acc1 = fma(Acc4(w3), Acc4(x3), acc1);
}

// 8-wide prefetch: issue all 8 cb128k gathers before FMAs to overlap L2 latency.
template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc8_pf(thread Acc4 &acc0, thread Acc4 &acc1,
                                                           ushort4 s0, ushort4 s1,
                                                           XPtr x_chunk, CbPtr cb128k, uint x_base) {
  ushort4 h0, h1;
  ushort4 i0 = trellis_hash4(s0, h0);
  ushort4 i1 = trellis_hash4(s1, h1);
  half4 w0 = cb128k[i0.x], w1 = cb128k[i0.y], w2 = cb128k[i0.z], w3 = cb128k[i0.w];
  half4 w4 = cb128k[i1.x], w5 = cb128k[i1.y], w6 = cb128k[i1.z], w7 = cb128k[i1.w];
  half4 x0 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 0u]) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  half4 x1 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 1u]) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  half4 x2 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 2u]) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  half4 x3 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 3u]) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
  half4 x4 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 4u]) ^ ushort4(0u, 0u, (h1.x & 0x1000u) << 3, (h1.x & 0x2000u) << 2));
  half4 x5 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 5u]) ^ ushort4(0u, 0u, (h1.y & 0x1000u) << 3, (h1.y & 0x2000u) << 2));
  half4 x6 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 6u]) ^ ushort4(0u, 0u, (h1.z & 0x1000u) << 3, (h1.z & 0x2000u) << 2));
  half4 x7 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 7u]) ^ ushort4(0u, 0u, (h1.w & 0x1000u) << 3, (h1.w & 0x2000u) << 2));
  acc0 = fma(Acc4(w0), Acc4(x0), acc0); acc1 = fma(Acc4(w1), Acc4(x1), acc1);
  acc0 = fma(Acc4(w2), Acc4(x2), acc0); acc1 = fma(Acc4(w3), Acc4(x3), acc1);
  acc0 = fma(Acc4(w4), Acc4(x4), acc0); acc1 = fma(Acc4(w5), Acc4(x5), acc1);
  acc0 = fma(Acc4(w6), Acc4(x6), acc0); acc1 = fma(Acc4(w7), Acc4(x7), acc1);
}

inline uint fshl32(uint hi, uint lo, uint shift) {
  return (hi << shift) | (lo >> (32u - shift));
}

// Unpacks one 576-element trellis chunk (9 groups x 16 states) for bit-rate r in 4..8,
// invoking emit(s0, s1, x_base) for each 8-state half-group.
template <typename Emit>
__attribute__((always_inline)) inline void trellis_walk_chunk_576(const device uchar *chunk, uint r, uint lane,
                                                                  Emit emit) {
  if (r == 4u) {
    const device uint2 *p = reinterpret_cast<const device uint2 *>(chunk);
    uint prev = p[256u + lane].y;
    for (uint g = 0u; g < 9u; ++g) {
      uint2 v = p[g * 32u + lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 4u)), ushort(fshl32(prev, a, 8u)),
                           ushort(fshl32(prev, a, 12u)), ushort(a >> 16));
      ushort4 s1 = ushort4(ushort(a >> 12), ushort(a >> 8), ushort(a >> 4), ushort(a));
      emit(s0, s1, g * 16u);
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 4u)), ushort(fshl32(a, b, 8u)),
                           ushort(fshl32(a, b, 12u)), ushort(b >> 16));
      ushort4 s3 = ushort4(ushort(b >> 12), ushort(b >> 8), ushort(b >> 4), ushort(b));
      emit(s2, s3, g * 16u + 8u);
      prev = b;
    }
  } else if (r == 5u) {
    uint prev = uint(reinterpret_cast<const device ushort *>(chunk + 2816u)[lane]);
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 320u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      ushort w2s = reinterpret_cast<const device ushort *>(gp + 256u)[lane];
      uint a = v.x, b = v.y, c = uint(w2s);
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 5u)), ushort(fshl32(prev, a, 10u)),
                           ushort(fshl32(prev, a, 15u)), ushort(a >> 12));
      ushort4 s1 = ushort4(ushort(a >> 7), ushort(a >> 2),
                           ushort(fshl32(a, b, 3u)), ushort(fshl32(a, b, 8u)));
      emit(s0, s1, g * 16u);
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 13u)), ushort(b >> 14),
                           ushort(b >> 9), ushort(b >> 4));
      ushort4 s3 = ushort4(ushort((b << 1) | (c >> 15)), ushort((b << 6) | (c >> 10)),
                           ushort((b << 11) | (c >> 5)), w2s);
      emit(s2, s3, g * 16u + 8u);
      prev = c;
    }
  } else if (r == 6u) {
    uint prev = reinterpret_cast<const device uint *>(chunk + 3328u)[lane];
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 384u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      uint c = reinterpret_cast<const device uint *>(gp + 256u)[lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 6u)), ushort(fshl32(prev, a, 12u)),
                           ushort(a >> 14), ushort(a >> 8));
      ushort4 s1 = ushort4(ushort(a >> 2), ushort(fshl32(a, b, 4u)),
                           ushort(fshl32(a, b, 10u)), ushort(b >> 16));
      emit(s0, s1, g * 16u);
      ushort4 s2 = ushort4(ushort(b >> 10), ushort(b >> 4),
                           ushort(fshl32(b, c, 2u)), ushort(fshl32(b, c, 8u)));
      ushort4 s3 = ushort4(ushort(fshl32(b, c, 14u)), ushort(c >> 12),
                           ushort(c >> 6), ushort(c));
      emit(s2, s3, g * 16u + 8u);
      prev = c;
    }
  } else if (r == 7u) {
    uint prev = uint(reinterpret_cast<const device ushort *>(chunk + 3968u)[lane]);
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 448u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      uint c = reinterpret_cast<const device uint *>(gp + 256u)[lane];
      ushort d_s = reinterpret_cast<const device ushort *>(gp + 384u)[lane];
      uint a = v.x, b = v.y, d = uint(d_s);
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 7u)), ushort(fshl32(prev, a, 14u)),
                           ushort(a >> 11), ushort(a >> 4));
      ushort4 s1 = ushort4(ushort(fshl32(a, b, 3u)), ushort(fshl32(a, b, 10u)),
                           ushort(b >> 15), ushort(b >> 8));
      emit(s0, s1, g * 16u);
      ushort4 s2 = ushort4(ushort(b >> 1), ushort(fshl32(b, c, 6u)),
                           ushort(fshl32(b, c, 13u)), ushort(c >> 12));
      ushort4 s3 = ushort4(ushort(c >> 5), ushort((c << 2) | (d >> 14)),
                           ushort((c << 9) | (d >> 7)), d_s);
      emit(s2, s3, g * 16u + 8u);
      prev = d;
    }
  } else { // r == 8u
    const device uint4 *p = reinterpret_cast<const device uint4 *>(chunk);
    uint prev = p[256u + lane].w;
    for (uint g = 0u; g < 9u; ++g) {
      uint4 v = p[g * 32u + lane];
      uint a = v.x, b = v.y, c = v.z, d = v.w;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 8u)), ushort(a >> 16), ushort(a >> 8), ushort(a));
      ushort4 s1 = ushort4(ushort(fshl32(a, b, 8u)), ushort(b >> 16), ushort(b >> 8), ushort(b));
      emit(s0, s1, g * 16u);
      ushort4 s2 = ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c));
      ushort4 s3 = ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d));
      emit(s2, s3, g * 16u + 8u);
      prev = d;
    }
  }
}

template <typename Acc4 = half4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float trellis_chunk_576(const device uchar *chunk, uint r, uint lane,
                                                              XPtr x_chunk, CbPtr cb128k) {
  Acc4 acc0 = Acc4(0);
  Acc4 acc1 = Acc4(0);
  trellis_walk_chunk_576(chunk, r, lane, [&](ushort4 s0, ushort4 s1, uint x_base) __attribute__((always_inline)) {
    trellis_acc4<Acc4>(acc0, acc1, s0, x_chunk, cb128k, x_base);
    trellis_acc4<Acc4>(acc0, acc1, s1, x_chunk, cb128k, x_base + 4u);
  });
  float4 sum = float4(acc0) + float4(acc1);
  return sum.x + sum.y + sum.z + sum.w;
}

template <typename Acc4 = half4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float trellis_chunk_576_pf8(const device uchar *chunk, uint r, uint lane,
                                                                  XPtr x_chunk, CbPtr cb128k) {
  Acc4 acc0 = Acc4(0), acc1 = Acc4(0);
  trellis_walk_chunk_576(chunk, r, lane, [&](ushort4 s0, ushort4 s1, uint x_base) __attribute__((always_inline)) {
    trellis_acc8_pf<Acc4>(acc0, acc1, s0, s1, x_chunk, cb128k, x_base);
  });
  float4 sum = float4(acc0) + float4(acc1);
  return sum.x + sum.y + sum.z + sum.w;
}

inline float nf4_g128_range(const device uint4 *pay, const device half *sc, const constant half4 *xr,
                            uint row_blk, uint lane, uint groups, uint g0, uint g1) {
  float acc = 0.0f;
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * ulong(groups) + ulong(g);
    half scale = sc[idx_g * 32ul + ulong(lane)];
    const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    uint xb = g * 32u;
    for (uint k = 0u; k < 4u; ++k) {
      uint4 w = wp[k * 32u];
      uint xk = xb + k * 8u;
      auto do_u32 = [&](uint word, uint off) {
        half4 w0 = half4(kNf4H[word & 15u], kNf4H[(word >> 4) & 15u],
                         kNf4H[(word >> 8) & 15u], kNf4H[(word >> 12) & 15u]);
        half4 w1 = half4(kNf4H[(word >> 16) & 15u], kNf4H[(word >> 20) & 15u],
                         kNf4H[(word >> 24) & 15u], kNf4H[(word >> 28) & 15u]);
        a0 = fma(w0, xr[xk + off], a0);
        a1 = fma(w1, xr[xk + off + 1u], a1);
      };
      do_u32(w.x, 0u);
      do_u32(w.y, 2u);
      do_u32(w.z, 4u);
      do_u32(w.w, 6u);
    }
    float4 s = float4(a0) + float4(a1);
    acc = fma(s.x + s.y + s.z + s.w, float(scale), acc);
  }
  return acc;
}

inline float nf5_g64_range(const device uchar *pay, const device half *sc, const constant half4 *xr,
                           uint row_blk, uint lane, uint groups, uint g0, uint g1) {
  float acc = 0.0f;
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * ulong(groups) + ulong(g);
    half scale = sc[idx_g * 32ul + ulong(lane)];
    const device uchar *gp = pay + idx_g * 1280ul;
    uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
    uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
    uint2 hi = reinterpret_cast<const device uint2 *>(gp + 1024u)[lane];
    uint lo_words[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    uint xb = g * 16u;
    for (uint k = 0u; k < 8u; ++k) {
      uint lw = lo_words[k];
      uint hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
      half4 w0 = half4(kNf5H[(lw & 15u) | ((hw << 4) & 16u)],
                       kNf5H[((lw >> 4) & 15u) | ((hw << 3) & 16u)],
                       kNf5H[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                       kNf5H[((lw >> 12) & 15u) | ((hw << 1) & 16u)]);
      half4 w1 = half4(kNf5H[((lw >> 16) & 15u) | (hw & 16u)],
                       kNf5H[((lw >> 20) & 15u) | ((hw >> 1) & 16u)],
                       kNf5H[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                       kNf5H[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]);
      a0 = fma(w0, xr[xb + k * 2u], a0);
      a1 = fma(w1, xr[xb + k * 2u + 1u], a1);
    }
    float4 s = float4(a0) + float4(a1);
    acc = fma(s.x + s.y + s.z + s.w, float(scale), acc);
  }
  return acc;
}

inline float eora_a_dot(const device half4 *eora_a, const device float4 *t_in, uint row_blk, uint lane, uint row) {
  const device half4 *ap = eora_a + ulong(row_blk) * 256ul + ulong(lane);
  const device float4 *tp = t_in + ulong(row) * 8ul;
  float4 acc = float4(0.0f);
  for (uint k = 0u; k < 8u; ++k) {
    acc = fma(float4(ap[k * 32u]), tp[k], acc);
  }
  return acc.x + acc.y + acc.z + acc.w;
}

// Decodes 4 trellis weights with sign flips applied once to reuse across multiple rows.
template <typename CbPtr>
__attribute__((always_inline)) inline void trellis_load4_signed(ushort4 s0, CbPtr cb128k,
                                                                thread half4 &w0, thread half4 &w1,
                                                                thread half4 &w2, thread half4 &w3) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);
  w0 = cb128k[i0.x]; w1 = cb128k[i0.y]; w2 = cb128k[i0.z]; w3 = cb128k[i0.w];
  w0 = as_type<half4>(as_type<ushort4>(w0) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  w1 = as_type<half4>(as_type<ushort4>(w1) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  w2 = as_type<half4>(as_type<ushort4>(w2) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  w3 = as_type<half4>(as_type<ushort4>(w3) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
}

// 2-row trellis decode with 2 accumulators and 4 parallel codebook loads.
template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4_2r(thread Acc4 &a0, thread Acc4 &a1, ushort4 s0,
                                                           XPtr xr0, XPtr xr1, CbPtr cb128k, uint x_off) {
  half4 w0, w1, w2, w3;
  trellis_load4_signed(s0, cb128k, w0, w1, w2, w3);
  Acc4 fw0 = Acc4(w0), fw1 = Acc4(w1), fw2 = Acc4(w2), fw3 = Acc4(w3);
  a0 = fma(fw0, Acc4(xr0[x_off + 0u]), a0); a0 = fma(fw1, Acc4(xr0[x_off + 1u]), a0);
  a0 = fma(fw2, Acc4(xr0[x_off + 2u]), a0); a0 = fma(fw3, Acc4(xr0[x_off + 3u]), a0);
  a1 = fma(fw0, Acc4(xr1[x_off + 0u]), a1); a1 = fma(fw1, Acc4(xr1[x_off + 1u]), a1);
  a1 = fma(fw2, Acc4(xr1[x_off + 2u]), a1); a1 = fma(fw3, Acc4(xr1[x_off + 3u]), a1);
}

template <typename Acc4 = half4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float2 trellis_chunk_576_2r(const device uchar *chunk, uint rate, uint lane,
                                                                  XPtr xr0, XPtr xr1, CbPtr cb128k) {
  Acc4 a0 = Acc4(0), a1 = Acc4(0);
  trellis_walk_chunk_576(chunk, rate, lane, [&](ushort4 s0, ushort4 s1, uint x_base) __attribute__((always_inline)) {
    trellis_acc4_2r<Acc4>(a0, a1, s0, xr0, xr1, cb128k, x_base);
    trellis_acc4_2r<Acc4>(a0, a1, s1, xr0, xr1, cb128k, x_base + 4u);
  });
  float4 s0 = float4(a0), s1 = float4(a1);
  return float2(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w);
}

// 4-row parallel-load trellis helper for LM head (single rate r = 8).
template <typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4_4r(thread half4 &a0, thread half4 &a1, thread half4 &a2,
                                                           thread half4 &a3, ushort4 s0, XPtr xr0, XPtr xr1,
                                                           XPtr xr2, XPtr xr3, CbPtr cb128k, uint x_off) {
  half4 w0, w1, w2, w3;
  trellis_load4_signed(s0, cb128k, w0, w1, w2, w3);
  a0 = fma(w0, xr0[x_off + 0u], a0); a0 = fma(w1, xr0[x_off + 1u], a0);
  a0 = fma(w2, xr0[x_off + 2u], a0); a0 = fma(w3, xr0[x_off + 3u], a0);
  a1 = fma(w0, xr1[x_off + 0u], a1); a1 = fma(w1, xr1[x_off + 1u], a1);
  a1 = fma(w2, xr1[x_off + 2u], a1); a1 = fma(w3, xr1[x_off + 3u], a1);
  a2 = fma(w0, xr2[x_off + 0u], a2); a2 = fma(w1, xr2[x_off + 1u], a2);
  a2 = fma(w2, xr2[x_off + 2u], a2); a2 = fma(w3, xr2[x_off + 3u], a2);
  a3 = fma(w0, xr3[x_off + 0u], a3); a3 = fma(w1, xr3[x_off + 1u], a3);
  a3 = fma(w2, xr3[x_off + 2u], a3); a3 = fma(w3, xr3[x_off + 3u], a3);
}

template <typename XPtr, typename CbPtr>
inline float4 trellis_chunk_576_4r_r8(const device uchar *chunk, uint lane,
                                      XPtr xr0, XPtr xr1, XPtr xr2, XPtr xr3, CbPtr cb128k) {
  half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
  const device uint4 *p = reinterpret_cast<const device uint4 *>(chunk);
  uint prev = p[256u + lane].w;
  for (uint g = 0u; g < 9u; ++g) {
    uint4 v = p[g * 32u + lane];
    uint a = v.x, b = v.y, c = v.z, d = v.w;
    ushort4 s0 = ushort4(ushort(fshl32(prev, a, 8u)), ushort(a >> 16), ushort(a >> 8), ushort(a));
    ushort4 s1 = ushort4(ushort(fshl32(a, b, 8u)), ushort(b >> 16), ushort(b >> 8), ushort(b));
    trellis_acc4_4r(a0, a1, a2, a3, s0, xr0, xr1, xr2, xr3, cb128k, g * 16u + 0u);
    trellis_acc4_4r(a0, a1, a2, a3, s1, xr0, xr1, xr2, xr3, cb128k, g * 16u + 4u);
    ushort4 s2 = ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c));
    ushort4 s3 = ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d));
    trellis_acc4_4r(a0, a1, a2, a3, s2, xr0, xr1, xr2, xr3, cb128k, g * 16u + 8u);
    trellis_acc4_4r(a0, a1, a2, a3, s3, xr0, xr1, xr2, xr3, cb128k, g * 16u + 12u);
    prev = d;
  }
  float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
  return float4(s0.x + s0.y + s0.z + s0.w,
                s1.x + s1.y + s1.z + s1.w,
                s2.x + s2.y + s2.z + s2.w,
                s3.x + s3.y + s3.z + s3.w);
}

inline float4 nf4_g128_range_4r(const device uint4 *pay, const device half *sc,
                                const constant half4 *xr0, const constant half4 *xr1,
                                const constant half4 *xr2, const constant half4 *xr3,
                                uint row_blk, uint lane, uint groups, uint g0, uint g1) {
  float4 acc = float4(0.0f);
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * ulong(groups) + ulong(g);
    float scale = float(sc[idx_g * 32ul + ulong(lane)]);
    const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    uint xb = g * 32u;
    for (uint k = 0u; k < 4u; ++k) {
      uint4 w = wp[k * 32u];
      uint xk = xb + k * 8u;
      auto do_u32 = [&](uint word, uint off) {
        half4 w0 = half4(kNf4H[word & 15u], kNf4H[(word >> 4) & 15u],
                         kNf4H[(word >> 8) & 15u], kNf4H[(word >> 12) & 15u]);
        half4 w1 = half4(kNf4H[(word >> 16) & 15u], kNf4H[(word >> 20) & 15u],
                         kNf4H[(word >> 24) & 15u], kNf4H[(word >> 28) & 15u]);
        uint x = xk + off;
        a0 = fma(w0, xr0[x], a0); a0 = fma(w1, xr0[x + 1u], a0);
        a1 = fma(w0, xr1[x], a1); a1 = fma(w1, xr1[x + 1u], a1);
        a2 = fma(w0, xr2[x], a2); a2 = fma(w1, xr2[x + 1u], a2);
        a3 = fma(w0, xr3[x], a3); a3 = fma(w1, xr3[x + 1u], a3);
      };
      do_u32(w.x, 0u);
      do_u32(w.y, 2u);
      do_u32(w.z, 4u);
      do_u32(w.w, 6u);
    }
    float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
    acc = fma(float4(s0.x + s0.y + s0.z + s0.w,
                     s1.x + s1.y + s1.z + s1.w,
                     s2.x + s2.y + s2.z + s2.w,
                     s3.x + s3.y + s3.z + s3.w),
              float4(scale), acc);
  }
  return acc;
}

inline float4 nf5_g64_range_4r(const device uchar *pay, const device half *sc,
                               const constant half4 *xr0, const constant half4 *xr1,
                               const constant half4 *xr2, const constant half4 *xr3,
                               uint row_blk, uint lane, uint groups, uint g0, uint g1) {
  float4 acc = float4(0.0f);
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * ulong(groups) + ulong(g);
    float scale = float(sc[idx_g * 32ul + ulong(lane)]);
    const device uchar *gp = pay + idx_g * 1280ul;
    uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
    uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
    uint2 hi = reinterpret_cast<const device uint2 *>(gp + 1024u)[lane];
    uint lo_words[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    uint xb = g * 16u;
    for (uint k = 0u; k < 8u; ++k) {
      uint lw = lo_words[k];
      uint hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
      half4 w0 = half4(kNf5H[(lw & 15u) | ((hw << 4) & 16u)],
                       kNf5H[((lw >> 4) & 15u) | ((hw << 3) & 16u)],
                       kNf5H[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                       kNf5H[((lw >> 12) & 15u) | ((hw << 1) & 16u)]);
      half4 w1 = half4(kNf5H[((lw >> 16) & 15u) | (hw & 16u)],
                       kNf5H[((lw >> 20) & 15u) | ((hw >> 1) & 16u)],
                       kNf5H[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                       kNf5H[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]);
      uint x = xb + k * 2u;
      a0 = fma(w0, xr0[x], a0); a0 = fma(w1, xr0[x + 1u], a0);
      a1 = fma(w0, xr1[x], a1); a1 = fma(w1, xr1[x + 1u], a1);
      a2 = fma(w0, xr2[x], a2); a2 = fma(w1, xr2[x + 1u], a2);
      a3 = fma(w0, xr3[x], a3); a3 = fma(w1, xr3[x + 1u], a3);
    }
    float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
    acc = fma(float4(s0.x + s0.y + s0.z + s0.w,
                     s1.x + s1.y + s1.z + s1.w,
                     s2.x + s2.y + s2.z + s2.w,
                     s3.x + s3.y + s3.z + s3.w),
              float4(scale), acc);
  }
  return acc;
}


// Computes one 256-element R51-2304 output block: Q9 mixing, sign flip, and 256-pt FWHT.
__attribute__((always_inline)) inline half r51_block_2304(const device bfloat *xr, const device float *signs,
                                                          const device float *q9, uint blk, uint tid, uint sg,
                                                          uint lane, threadgroup float (&buf)[8][32]) {
  float acc = 0.0f;
  for (uint j = 0u; j < 9u; ++j) {
    uint idx = j * 256u + tid;
    acc = fma(q9[blk * 9u + j], signs[idx] * float(xr[idx]), acc);
  }
  return half(clamp(fwht256_tg(acc, sg, lane, buf), -65504.0f, 65504.0f));
}

// Unpacks 16 NF3 weights (4 half4 vectors) from one 32-bit low word and 16-bit high word.
__attribute__((always_inline)) inline void nf3_decode16(uint lw, uint hw,
                                                        thread half4 &w0, thread half4 &w1,
                                                        thread half4 &w2, thread half4 &w3) {
  w0 = half4(kNf3H[(lw & 3u) | ((hw << 2) & 4u)],
             kNf3H[((lw >> 2) & 3u) | ((hw << 1) & 4u)],
             kNf3H[((lw >> 4) & 3u) | (hw & 4u)],
             kNf3H[((lw >> 6) & 3u) | ((hw >> 1) & 4u)]);
  w1 = half4(kNf3H[((lw >> 8) & 3u) | ((hw >> 2) & 4u)],
             kNf3H[((lw >> 10) & 3u) | ((hw >> 3) & 4u)],
             kNf3H[((lw >> 12) & 3u) | ((hw >> 4) & 4u)],
             kNf3H[((lw >> 14) & 3u) | ((hw >> 5) & 4u)]);
  w2 = half4(kNf3H[((lw >> 16) & 3u) | ((hw >> 6) & 4u)],
             kNf3H[((lw >> 18) & 3u) | ((hw >> 7) & 4u)],
             kNf3H[((lw >> 20) & 3u) | ((hw >> 8) & 4u)],
             kNf3H[((lw >> 22) & 3u) | ((hw >> 9) & 4u)]);
  w3 = half4(kNf3H[((lw >> 24) & 3u) | ((hw >> 10) & 4u)],
             kNf3H[((lw >> 26) & 3u) | ((hw >> 11) & 4u)],
             kNf3H[((lw >> 28) & 3u) | ((hw >> 12) & 4u)],
             kNf3H[((lw >> 30) & 3u) | ((hw >> 13) & 4u)]);
}

// Single-route MoE gate+up trellis projection body shared by fv51_moe_gu and fv51_moe_gu_any.
__attribute__((always_inline)) inline void fv51_moe_gu_single(const device uchar *gu_pay, const device half *gu_al,
                                                              const device uint4 *meta, const constant half4 *x_rot,
                                                              const constant half4 *exp_cb128k, device float *gu_out,
                                                              uint row_blk, uint expert, uint route, uint row,
                                                              uint tid, threadgroup float *red) {
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint4 m = meta[expert];
  uint r = m.x;
  ulong off = ulong(m.z);
  ulong chunk_idx = ulong(row_blk) * 4ul + ulong(sg);
  const device uchar *chunk = gu_pay + off + chunk_idx * ulong(r * 576u);
  const constant half4 *x_chunk = x_rot + ulong(row) * 576ul + ulong(sg) * 144ul;

  red[tid] = trellis_chunk_576(chunk, r, lane, x_chunk, exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float sum = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u];
    uint col = row_blk * 32u + lane;
    float scale = float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    gu_out[ulong(route) * 2304ul + ulong(col)] = sum * scale;
  }
}

// Single-route MoE down trellis projection body shared by fv51_moe_dn and fv51_moe_dn_any.
__attribute__((always_inline)) inline void fv51_moe_dn_single(const device uchar *dn_pay, const device half *dn_al,
                                                              const device uint4 *meta, const device uint *route_rows,
                                                              const constant half4 *dn_rot,
                                                              const constant half4 *exp_cb128k,
                                                              device bfloat *expert_out, uint row_blk, uint expert,
                                                              uint route, uint tid, threadgroup float *red) {
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint4 m = meta[expert];
  uint r = m.y;
  ulong off = ulong(m.w);
  ulong chunk_idx = ulong(row_blk) * 2ul + ulong(sg);
  const device uchar *chunk = dn_pay + off + chunk_idx * ulong(r * 576u);
  const constant half4 *x_chunk = dn_rot + ulong(route) * 288ul + ulong(sg) * 144ul;

  // Accumulate in fp32: un-normed SoftcappedSwiglu<4, 25> outputs (up to +-100) can overflow fp16 sums.
  red[tid] = trellis_chunk_576<float4>(chunk, r, lane, x_chunk, exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float sum = red[lane] + red[lane + 32u];
    uint col = row_blk * 32u + lane;
    float scale = float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    expert_out[ulong(route_rows[route]) * 2304ul + ulong(col)] = bfloat(sum * scale);
  }
}

} // namespace

// R51 rotation for width 2304 (9 blocks x 256).
// Grid: (9, rows, 1), TG: (256, 1, 1).
kernel void fv51_r51_rotate_2304(const device bfloat *x [[buffer(0)]],
                                 const device float *signs [[buffer(1)]],
                                 const device float *q9 [[buffer(2)]],
                                 device half *x_rot [[buffer(3)]],
                                 constant Fv51R51Params &p [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows || blk >= 9u) return;
  threadgroup float buf[8][32];
  x_rot[ulong(row) * 2304ul + blk * 256u + tid] =
      r51_block_2304(x + ulong(row) * 2304ul, signs, q9, blk, tid, sg, lane, buf);
}

// Batched R51-2304 rotation for up to 3 distinct attention inputs (x0, x1, x2)
// + optional parallel EoRA-B (32 TGs) + parallel 24-row fp32 sink projection (24 TGs).
// p.width: bit 0 = rotate x1 -> slot 1, bit 1 = rotate x2 -> slot 2.
kernel void fv51_r51_qkv_2304(const device bfloat *x0 [[buffer(0)]],
                              const device bfloat *x1 [[buffer(1)]],
                              const device bfloat *x2 [[buffer(2)]],
                              const device float *signs [[buffer(3)]],
                              const device float *q9 [[buffer(4)]],
                              device half *x_rot [[buffer(5)]],
                              const device half *eora_b [[buffer(6)]],
                              device float *eora_t [[buffer(7)]],
                              const device float *sink_w [[buffer(8)]],
                              device bfloat *full_packed [[buffer(9)]],
                              constant Fv51R51Params &p [[buffer(10)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows) return;

  bool do1 = (p.width & 1u) != 0u;
  bool do2 = (p.width & 2u) != 0u;
  uint rot_tgs = 9u + (do1 ? 9u : 0u) + (do2 ? 9u : 0u);

  if (blk < rot_tgs) {
    uint slot = blk / 9u;
    uint sub = blk - slot * 9u;
    const device bfloat *src;
    uint dst_slot;
    if (slot == 0u) {
      src = x0; dst_slot = 0u;
    } else if (slot == 1u && do1) {
      src = x1; dst_slot = 1u;
    } else {
      src = x2; dst_slot = 2u;
    }
    threadgroup float buf[8][32];
    x_rot[ulong(dst_slot * p.rows + row) * 2304ul + sub * 256u + tid] =
        r51_block_2304(src + ulong(row) * 2304ul, signs, q9, sub, tid, sg, lane, buf);
    return;
  }

  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(x0 + ulong(row) * 2304ul);
  uint eora_end = rot_tgs + (p.has_eora ? 32u : 0u);
  if (blk < eora_end) {
    uint r = blk - rot_tgs;
    const device half4 *br4 = reinterpret_cast<const device half4 *>(eora_b + ulong(r) * 2304ul);
    float4 acc4 = float4(0.0f);
    for (uint k = tid; k < 576u; k += 256u) acc4 = fma(float4(br4[k]), float4(xr4[k]), acc4);
    float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      eora_t[ulong(row) * 32ul + ulong(r)] =
          red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    }
    return;
  }

  uint h = blk - eora_end;
  const device float4 *wr4 = reinterpret_cast<const device float4 *>(sink_w + ulong(h) * 2304ul);
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < 576u; k += 256u) acc4 = fma(wr4[k], float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  threadgroup float red[8];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    full_packed[ulong(row) * ulong(p.full_stride) + 6528ul + ulong(h)] = bfloat(total);
  }
}

// Single-dispatch Kronecker-commuted R51-3072:
// (Q3 x H_8 x I_128) commutes with (I_3 x I_8 x H_128), so 24 heads of 128 elements
// run in parallel (24 TGs x 128 threads, 1 barrier, 512 B TG mem) plus 32 EoRA-B TGs.
// Grid: (24 + (has_eora ? 32 : 0), rows, 1), TG: (128, 1, 1).
kernel void fv51_r51_3072_fused(const device bfloat *x [[buffer(0)]],
                                const device float *signs [[buffer(1)]],
                                const device float *q3 [[buffer(2)]],
                                device half *x_rot [[buffer(3)]],
                                const device half *eora_b [[buffer(4)]],
                                device float *eora_t [[buffer(5)]],
                                constant Fv51R51Params &p [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  uint row = tg.y;
  if (row >= p.rows) return;
  const device bfloat *xr = x + ulong(row) * 3072ul;

  if (tg.x < 24u) {
    uint g_out = tg.x >> 3;
    uint h_out = tg.x & 7u;
    float q0 = q3[g_out * 3u + 0u];
    float q1 = q3[g_out * 3u + 1u];
    float q2 = q3[g_out * 3u + 2u];

    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
    for (uint h = 0u; h < 8u; ++h) {
      float sgn = ((popcount(h_out & h) & 1u) != 0u) ? -kInvSqrt8 : kInvSqrt8;
      uint i0 = (0u * 8u + h) * 128u + tid;
      uint i1 = (1u * 8u + h) * 128u + tid;
      uint i2 = (2u * 8u + h) * 128u + tid;
      z0 = fma(sgn, float(xr[i0]) * signs[i0], z0);
      z1 = fma(sgn, float(xr[i1]) * signs[i1], z1);
      z2 = fma(sgn, float(xr[i2]) * signs[i2], z2);
    }
    float acc = fma(q0, z0, fma(q1, z1, q2 * z2));
    threadgroup float buf[4][32];
    float out_v = fwht128_tg(acc, sg, lane, buf);
    x_rot[ulong(row) * 3072ul + tg.x * 128u + tid] = half(clamp(out_v, -65504.0f, 65504.0f));
    return;
  }

  // Parallel EoRA-B: 32 TGs x 128 threads (6 vectorized half4/bfloat4 per thread)
  uint r = tg.x - 24u;
  const device half4 *br4 = reinterpret_cast<const device half4 *>(eora_b + ulong(r) * 3072ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < 768u; k += 128u) {
    acc4 = fma(float4(br4[k]), float4(xr4[k]), acc4);
  }
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  threadgroup float red[4];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    eora_t[ulong(row) * 32ul + ulong(r)] = red[0] + red[1] + red[2] + red[3];
  }
}

// Tiered embedding lookup + inverse R51 -> bfloat [rows, 2304].
// Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void fv51_embed(const device uchar *tier_of_tok [[buffer(0)]],
                       const device uint *row_of_tok [[buffer(1)]],
                       const device uchar *q4_q [[buffer(2)]],
                       const device half *q4_sc [[buffer(3)]],
                       const device uchar *q3_q [[buffer(4)]],
                       const device half *q3_sc [[buffer(5)]],
                       const device uchar *tail_p [[buffer(6)]],
                       const device half *tail_al [[buffer(7)]],
                       const device float *t0_w [[buffer(8)]],
                       const device float *embed_sg [[buffer(9)]],
                       const device float *embed_q9 [[buffer(10)]],
                       const device char *vocab_lut_i8 [[buffer(11)]],
                       const device uint *tokens [[buffer(12)]],
                       device bfloat *out [[buffer(13)]],
                       constant Fv51EmbedParams &p [[buffer(14)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint row [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  uint tok = tokens[row];
  if (tok >= p.vocab_size) tok = 0u;
  uchar tier = tier_of_tok[tok];
  uint trow = row_of_tok[tok];

  if (tier == 3u) {
    const device float *src = t0_w + ulong(trow) * 2304ul;
    for (uint b = 0u; b < 9u; ++b) {
      uint idx = b * 256u + tid;
      out[ulong(row) * 2304ul + idx] = bfloat(src[idx]);
    }
    return;
  }

  float vals[9];
  threadgroup float sh_q[2304];
  threadgroup ushort sh_bits[4][152];
  threadgroup float buf[8][32];

  if (tier == 0u) {
    const device uchar *qp = q4_q + ulong(trow) * 1152ul;
    const device half *sp = q4_sc + ulong(trow) * 18ul;
    for (uint b = 0u; b < 9u; ++b) {
      uint idx = b * 256u + tid;
      uchar byte = qp[idx >> 1];
      uint q = ((idx & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
      vals[b] = kEmbedNf4F[q] * float(sp[idx >> 7]);
    }
  } else if (tier == 1u) {
    const device uchar *qp = q3_q + ulong(trow) * 864ul;
    const device half *sp = q3_sc + ulong(trow) * 18ul;
    uint bit_off = (tid & 7u) * 3u;
    for (uint b = 0u; b < 9u; ++b) {
      uint idx = b * 256u + tid;
      uint grp = idx >> 7;
      uint oct = (idx >> 3) & 15u;
      uint bo = grp * 48u + oct * 3u;
      uint word = uint(qp[bo]) | (uint(qp[bo + 1u]) << 8) | (uint(qp[bo + 2u]) << 16);
      uint q = (word >> bit_off) & 7u;
      vals[b] = kEmbedNf3F[q] * float(sp[grp]);
    }
  } else {
    uint r = p.tail_r;
    uint pad = (r + 15u) / r;
    ulong mask = (1ul << r) - 1ul;
    if (tid < 72u) {
      uint ch = tid / 18u;
      uint g18 = tid % 18u;
      const device uchar *src = tail_p + ((ulong(trow) * 4ul + ch) * 18ul + g18) * ulong(r);
      ulong acc = 0ul;
      for (uint k = 0u; k < r; ++k) acc = (acc << 8) | ulong(src[k]);
      for (uint k = 0u; k < 8u; ++k) {
        uint sh = (7u - k) * r;
        sh_bits[ch][pad + g18 * 8u + k] = ushort((acc >> sh) & mask);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < pad * 4u) {
      uint ch = tid / pad;
      uint k = tid % pad;
      sh_bits[ch][k] = sh_bits[ch][144u + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float al = float(tail_al[trow]);
    for (uint pos = tid; pos < 576u; pos += 256u) {
      uint ch = pos / 144u;
      uint j = pos % 144u;
      uint state = 0u;
      for (uint k = 0u; k < pad; ++k) {
        state = (state << r) | uint(sh_bits[ch][j + k + 1u]);
      }
      uint h = (state ^ ((state >> 8) & 0xFFu)) * 34997u;
      h = (h ^ ((h >> 7) & 0x1FFu)) * 56109u;
      uint idx = ((h >> 9) & 0x7Fu) ^ (h & 0x3FFu);
      uint signs = (h >> 10) & 0xFu;
      uint rot = (h >> 14) & 3u;
      uint base = ch * 576u + j * 4u;
      for (uint lane4 = 0u; lane4 < 4u; ++lane4) {
        int8_t lv = vocab_lut_i8[idx * 4u + ((lane4 + rot) & 3u)];
        float fv = float(lv) * kEmbedTailScale;
        if (signs & (1u << lane4)) fv = -fv;
        sh_q[base + lane4] = fv * al;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < 9u; ++b) vals[b] = sh_q[b * 256u + tid];
  }

  for (uint b = 0u; b < 9u; ++b) {
    float acc = 0.0f;
    for (uint j = 0u; j < 9u; ++j) acc = fma(embed_q9[j * 9u + b], vals[j], acc);
    float res = fwht256_tg(acc, sg, lane, buf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx = b * 256u + tid;
    out[ulong(row) * 2304ul + idx] = bfloat(res * embed_sg[idx]);
  }
}

// Pure-NF4 fused attention Q, OG, REL, optional Q-EoRA-A, and NF4 K/V.
// Grid: (204 + (include_k ? 32 : 0) + (include_v ? 32 : 0), rows, 1), TG: (96, 1, 1).
// p.include_kv: bit 0 = include K, bit 1 = include V.
kernel void fv51_attn_qkv_nf4(const device uint4 *q_pay [[buffer(0)]],
                              const device half *q_sc [[buffer(1)]],
                              const device uint4 *og_pay [[buffer(2)]],
                              const device half *og_sc [[buffer(3)]],
                              const device uint4 *rel_pay [[buffer(4)]],
                              const device half *rel_sc [[buffer(5)]],
                              const device uint4 *k_pay [[buffer(6)]],
                              const device half *k_sc [[buffer(7)]],
                              const device uint4 *v_pay [[buffer(8)]],
                              const device half *v_sc [[buffer(9)]],
                              const device half4 *q_eora_a [[buffer(10)]],
                              const device float4 *q_eora_t [[buffer(11)]],
                              const constant half4 *x_rot [[buffer(12)]],
                              device bfloat *full_packed [[buffer(13)]],
                              device bfloat *keys_out [[buffer(14)]],
                              device bfloat *values_out [[buffer(15)]],
                              constant Fv51AttnQkvParams &p [[buffer(16)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  uint row = tg.y;
  if (row >= p.rows) return;
  uint blk = tg.x;
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  const device uint4 *pay;
  const device half *sc;
  const constant half4 *xr = x_rot + ulong(row) * 576ul;
  uint rb;
  uint kind; // 0=q, 1=og, 2=rel, 3=k, 4=v
  if (blk < 96u) {
    pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
  } else if (blk < 192u) {
    pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
  } else if (blk < 204u) {
    pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
  } else {
    bool inc_k = (p.include_kv & 1u) != 0u;
    if (inc_k && blk < 236u) {
      pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
      xr = x_rot + ulong(p.k_bits * p.rows + row) * 576ul;
    } else {
      pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
      xr = x_rot + ulong(p.v_bits * p.rows + row) * 576ul;
    }
  }

  float partial = nf4_g128_range(pay, sc, xr, rb, lane, 18u, sg * 6u, sg * 6u + 6u);

  threadgroup float red[96];
  red[tid] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u];
    uint col = rb * 32u + lane;
    if (kind == 0u) {
      if (p.has_eora) total += eora_a_dot(q_eora_a, q_eora_t, rb, lane, row);
      full_packed[ulong(row) * ulong(p.full_stride) + ulong(col)] = bfloat(total);
    } else if (kind == 1u) {
      full_packed[ulong(row) * ulong(p.full_stride) + 3072ul + ulong(col)] = bfloat(total);
    } else if (kind == 2u) {
      full_packed[ulong(row) * ulong(p.full_stride) + 6144ul + ulong(col)] = bfloat(total);
    } else if (kind == 3u) {
      keys_out[ulong(row) * 1024ul + ulong(col)] = bfloat(total);
    } else {
      values_out[ulong(row) * 1024ul + ulong(col)] = bfloat(total);
    }
  }
}

// Pure-NF5 K and/or V projection reading per-input x_rot slots (192 threads = 6 sgs x 6 groups = 36 exact).
// p.include_kv: bit 2 = do K, bit 3 = do V; p.k_bits/v_bits = x_rot slot index (0..2).
// Grid: ((do_k ? 32 : 0) + (do_v ? 32 : 0), rows, 1), TG: (192, 1, 1).
kernel void fv51_attn_kv_nf5(const device uchar *k_pay [[buffer(0)]],
                             const device half *k_sc [[buffer(1)]],
                             const device uchar *v_pay [[buffer(2)]],
                             const device half *v_sc [[buffer(3)]],
                             const constant half4 *x_rot [[buffer(4)]],
                             device bfloat *keys_out [[buffer(5)]],
                             device bfloat *values_out [[buffer(6)]],
                             constant Fv51AttnQkvParams &p [[buffer(7)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 tg [[threadgroup_position_in_grid]]) {
  uint row = tg.y;
  if (row >= p.rows) return;
  uint blk = tg.x;
  bool do_k = (p.include_kv & 4u) != 0u;
  bool is_v = !do_k || (blk >= 32u);
  uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint slot = is_v ? p.v_bits : p.k_bits;
  const constant half4 *xr = x_rot + ulong(slot * p.rows + row) * 576ul;

  float partial = nf5_g64_range(is_v ? v_pay : k_pay, is_v ? v_sc : k_sc, xr, rb, lane, 36u, sg * 6u, sg * 6u + 6u);

  threadgroup float red[192];
  red[tid] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u] +
                  red[lane + 96u] + red[lane + 128u] + red[lane + 160u];
    uint col = rb * 32u + lane;
    if (is_v) values_out[ulong(row) * 1024ul + ulong(col)] = bfloat(total);
    else keys_out[ulong(row) * 1024ul + ulong(col)] = bfloat(total);
  }
}

// NF4-g128 linear projection for in_cols=3072 (o_proj): 256 threads (8 sgs x 3 groups = 24 exact).
// Grid: (out_cols / 32, rows, 1), TG: (256, 1, 1).
kernel void fv51_nf4_g128_o(const device uint4 *pay [[buffer(0)]],
                            const device half *sc [[buffer(1)]],
                            const constant half4 *x [[buffer(2)]],
                            device bfloat *out [[buffer(3)]],
                            const device half4 *eora_a [[buffer(4)]],
                            const device float4 *eora_t [[buffer(5)]],
                            constant Fv51LinearParams &p [[buffer(6)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  const constant half4 *xr = x + ulong(row) * 768ul;
  float acc = nf4_g128_range(pay, sc, xr, row_blk, lane, 24u, sg * 3u, sg * 3u + 3u);

  threadgroup float red[256];
  red[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u] +
                  red[lane + 128u] + red[lane + 160u] + red[lane + 192u] + red[lane + 224u];
    uint col = row_blk * 32u + lane;
    if (col < p.out_cols) {
      if (p.has_eora) total += eora_a_dot(eora_a, eora_t, row_blk, lane, row);
      out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(total);
    }
  }
}

// Fused R51-2304 (9 TGs) + 128-expert BF16 router matvec (16 TGs x 8 sgs = 128 experts).
// Grid: (25, rows, 1), TG: (256, 1, 1).
kernel void fv51_moe_r51_and_router(const device bfloat *x [[buffer(0)]],
                                    const device float *signs [[buffer(1)]],
                                    const device float *q9 [[buffer(2)]],
                                    device half *x_rot [[buffer(3)]],
                                    const device bfloat *router_w [[buffer(4)]],
                                    device float *scores [[buffer(5)]],
                                    constant Fv51R51Params &p [[buffer(6)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  uint blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows) return;
  const device bfloat *xr = x + ulong(row) * 2304ul;

  if (blk < 9u) {
    threadgroup float buf[8][32];
    x_rot[ulong(row) * 2304ul + blk * 256u + tid] =
        r51_block_2304(xr, signs, q9, blk, tid, sg, lane, buf);
    return;
  }

  // 16 TGs x 8 simdgroups = 128 experts, 1 simdgroup per expert, bfloat4 loads.
  uint expert = (blk - 9u) * 8u + sg;
  const device bfloat4 *wr4 = reinterpret_cast<const device bfloat4 *>(router_w + ulong(expert) * 2304ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) {
    acc4 = fma(float4(wr4[k]), float4(xr4[k]), acc4);
  }
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  if (lane == 0u) scores[ulong(row) * 128ul + ulong(expert)] = acc;
}

// Fused top-8 biased sigmoid routing and identity routeRows.
// Grid: (rows, 1, 1), TG: (128, 1, 1).
kernel void fv51_moe_topk_route(const device float *scores [[buffer(0)]],
                                const device float *bias [[buffer(1)]],
                                device uint *selected [[buffer(2)]],
                                device float *routing_weights [[buffer(3)]],
                                device uint *route_rows [[buffer(4)]],
                                constant Fv51MoeParams &p [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint row [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const device float *row_logits = scores + ulong(row) * 128ul;
  threadgroup float sh_ranked[128];
  threadgroup float sh_sig[128];
  float logit = row_logits[tid];
  float sig = splash_sigmoid(logit);
  sh_sig[tid] = sig;
  sh_ranked[tid] = sig + bias[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg != 0u) return;
  float ls[4];
  for (uint s = 0u; s < 4u; ++s) ls[s] = sh_ranked[lane + s * 32u];

  threadgroup float ordered[8];
  ulong base = ulong(row) * 8ul;
  for (uint rank = 0u; rank < 8u; ++rank) {
    float best = -INFINITY;
    uint best_s = 0u;
    for (uint s = 0u; s < 4u; ++s) {
      if (ls[s] > best) {
        best = ls[s];
        best_s = s;
      }
    }
    float row_best = simd_max(best);
    uint cand = (best == row_best) ? (lane + best_s * 32u) : 0xFFFFFFFFu;
    uint winner = simd_min(cand);
    if (winner >= 128u) winner = rank;
    if (cand == winner) ls[best_s] = -INFINITY;
    if (lane == 0u) {
      ordered[rank] = sh_sig[winner];
      selected[base + rank] = winner;
      route_rows[base + rank] = uint(base + rank);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 8u) {
    float denom = ordered[0] + ordered[1] + ordered[2] + ordered[3] +
                  ordered[4] + ordered[5] + ordered[6] + ordered[7];
    routing_weights[base + lane] = (ordered[lane] / (denom + 1e-20f)) * 8.0f;
  }
}

// MoE gate+up trellis projection with constant x_rot and inline 4-wide SIMD hash.
// Grid: (72, rows * 8, 1), TG: (128, 1, 1).
kernel void fv51_moe_gu(const device uchar *gu_pay [[buffer(0)]],
                        const device half *gu_al [[buffer(1)]],
                        const device uint4 *meta [[buffer(2)]],
                        const device uint *selected_experts [[buffer(3)]],
                        const constant half4 *x_rot [[buffer(4)]],
                        const constant half4 *exp_cb128k [[buffer(5)]],
                        device float *gu_out [[buffer(6)]],
                        constant Fv51MoeParams &p [[buffer(7)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 tg [[threadgroup_position_in_grid]]) {
  uint route = tg.y;
  if (route >= p.rows * p.routes_per_row) return;
  threadgroup float red[128];
  fv51_moe_gu_single(gu_pay, gu_al, meta, x_rot, exp_cb128k, gu_out, tg.x, selected_experts[route], route,
                     route / p.routes_per_row, tid, red);
}

// Softcapped SwiGLU (gate cap 4, up cap 25) + single-barrier R51-1152 rotation for MoE down.
// Grid: (9, rows * 8, 1), TG: (128, 1, 1).
kernel void fv51_moe_swiglu_r51(const device float *gu_in [[buffer(0)]],
                                const device float *dn_signs [[buffer(1)]],
                                const device float *dn_q9 [[buffer(2)]],
                                device half *dn_rot [[buffer(3)]],
                                constant Fv51MoeParams &p [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  uint blk = tg.x;
  uint route = tg.y;
  if (route >= p.rows * p.routes_per_row) return;

  const device float *gr = gu_in + ulong(route) * 2304ul;
  float acc = 0.0f;
  for (uint j = 0u; j < 9u; ++j) {
    uint idx = j * 128u + tid;
    float g = gr[idx];
    float u = gr[idx + 1152u];
    float act = SoftcappedSwiglu<4, 25>::value(u, g);
    acc = fma(dn_q9[blk * 9u + j], dn_signs[idx] * act, acc);
  }
  threadgroup float buf[4][32];
  dn_rot[ulong(route) * 1152ul + blk * 128u + tid] = half(clamp(fwht128_tg(acc, sg, lane, buf), -65504.0f, 65504.0f));
}

// MoE down trellis projection: constant dn_rot + constant exp_cb128k, inline 4-wide SIMD hash.
// Grid: (72, rows * 8, 1), TG: (64, 1, 1).
kernel void fv51_moe_dn(const device uchar *dn_pay [[buffer(0)]],
                        const device half *dn_al [[buffer(1)]],
                        const device uint4 *meta [[buffer(2)]],
                        const device uint *selected_experts [[buffer(3)]],
                        const device uint *route_rows [[buffer(4)]],
                        const constant half4 *dn_rot [[buffer(5)]],
                        const constant half4 *exp_cb128k [[buffer(6)]],
                        device bfloat *expert_out [[buffer(7)]],
                        constant Fv51MoeParams &p [[buffer(8)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 tg [[threadgroup_position_in_grid]]) {
  uint route = tg.y;
  if (route >= p.rows * p.routes_per_row) return;
  threadgroup float red[64];
  fv51_moe_dn_single(dn_pay, dn_al, meta, route_rows, dn_rot, exp_cb128k, expert_out, tg.x, selected_experts[route],
                     route, tid, red);
}

// Batched LM Head tier 0 (fp16 rows) + zero padding rows: reads weights once for 4 rows.
// Grid: (tier_rows, (rows + 3) / 4, 1), TG: (256, 1, 1).
kernel void fv51_lmhead_t0_m(const device half4 *t0_w [[buffer(0)]],
                             const device bfloat4 *x_unrot [[buffer(1)]],
                             const device uint *inv_perm [[buffer(2)]],
                             device float *logits [[buffer(3)]],
                             constant Fv51LmHeadParams &p [[buffer(4)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint i = tg.x;
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows || i >= p.tier_rows) return;
  uint last = p.rows - 1u;
  const device half4 *wr = t0_w + ulong(i) * 576ul;
  const device bfloat4 *xr0 = x_unrot + ulong(row_base) * 576ul;
  const device bfloat4 *xr1 = x_unrot + ulong(min(row_base + 1u, last)) * 576ul;
  const device bfloat4 *xr2 = x_unrot + ulong(min(row_base + 2u, last)) * 576ul;
  const device bfloat4 *xr3 = x_unrot + ulong(min(row_base + 3u, last)) * 576ul;

  float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
  for (uint k = tid; k < 576u; k += 256u) {
    float4 w = float4(wr[k]);
    a0 = fma(w, float4(xr0[k]), a0);
    a1 = fma(w, float4(xr1[k]), a1);
    a2 = fma(w, float4(xr2[k]), a2);
    a3 = fma(w, float4(xr3[k]), a3);
  }
  float4 acc = float4(simd_sum(a0.x + a0.y + a0.z + a0.w),
                      simd_sum(a1.x + a1.y + a1.z + a1.w),
                      simd_sum(a2.x + a2.y + a2.z + a2.w),
                      simd_sum(a3.x + a3.y + a3.z + a3.w));
  threadgroup float4 red[8];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float4 sum = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    uint tok = inv_perm[p.perm_offset + i];
    logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = sum.x;
    if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = sum.y;
    if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = sum.z;
    if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = sum.w;
  }
  if (i == 0u) {
    for (uint r = row_base; r < min(row_base + 4u, p.rows); ++r) {
      for (uint c = p.vocab_tokens + tid; c < p.vocab_stride; c += 256u) {
        logits[ulong(r) * ulong(p.vocab_stride) + ulong(c)] = 0.0f;
      }
    }
  }
}

// LM Head tier 0 (58 fp16 rows) + zero padding rows.
// Grid: (tier_rows, rows, 1), TG: (256, 1, 1).
kernel void fv51_lmhead_t0(const device half *t0_w [[buffer(0)]],
                           const device bfloat *x_unrot [[buffer(1)]],
                           const device uint *inv_perm [[buffer(2)]],
                           device float *logits [[buffer(3)]],
                           constant Fv51LmHeadParams &p [[buffer(4)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  uint i = tg.x;
  uint row = tg.y;
  if (row >= p.rows || i >= p.tier_rows) return;
  const device half *wr = t0_w + ulong(i) * 2304ul;
  const device bfloat *xr = x_unrot + ulong(row) * 2304ul;
  float acc = 0.0f;
  for (uint k = tid; k < 2304u; k += 256u) acc = fma(float(wr[k]), float(xr[k]), acc);
  acc = simd_sum(acc);
  threadgroup float red[8];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float sum = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    uint tok = inv_perm[p.perm_offset + i];
    logits[ulong(row) * ulong(p.vocab_stride) + ulong(tok)] = sum;
  }
  if (i == 0u) {
    for (uint c = p.vocab_tokens + tid; c < p.vocab_stride; c += 256u) {
      logits[ulong(row) * ulong(p.vocab_stride) + ulong(c)] = 0.0f;
    }
  }
}

// LM Head tier 1 (NF4-g128, constant x_rot, direct kNf4H).
// Grid: (tier_rows / 32, rows, 1), TG: (192, 1, 1).
kernel void fv51_lmhead_t1_nf4(const device uint4 *pay [[buffer(0)]],
                               const device half *sc [[buffer(1)]],
                               const constant half4 *x_rot [[buffer(2)]],
                               const device uint *inv_perm [[buffer(3)]],
                               device float *logits [[buffer(4)]],
                               constant Fv51LmHeadParams &p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  const constant half4 *xr = x_rot + ulong(row) * 576ul;
  float acc = nf4_g128_range(pay, sc, xr, row_blk, lane, 18u, sg * 3u, sg * 3u + 3u);

  threadgroup float red[192];
  red[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u] +
                  red[lane + 96u] + red[lane + 128u] + red[lane + 160u];
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      uint tok = inv_perm[p.perm_offset + i];
      logits[ulong(row) * ulong(p.vocab_stride) + ulong(tok)] = total;
    }
  }
}

// LM Head tier 2 (NF3-g128, constant x_rot, direct kNf3H).
// Grid: (tier_rows / 32, rows, 1), TG: (192, 1, 1).
kernel void fv51_lmhead_t2_nf3(const device uchar *pay [[buffer(0)]],
                               const device half *sc [[buffer(1)]],
                               const constant half4 *x_rot [[buffer(2)]],
                               const device uint *inv_perm [[buffer(3)]],
                               device float *logits [[buffer(4)]],
                               constant Fv51LmHeadParams &p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint g0 = sg * 3u, g1 = g0 + 3u;
  const constant half4 *xr = x_rot + ulong(row) * 576ul;

  float acc = 0.0f;
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * 18ul + ulong(g);
    half scale = sc[idx_g * 32ul + ulong(lane)];
    const device uchar *gp = pay + idx_g * 1536ul;
    uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
    uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
    uint4 hi = reinterpret_cast<const device uint4 *>(gp + 1024u)[lane];
    uint lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    uint hi_w[4] = {hi.x, hi.y, hi.z, hi.w};
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    uint xb = g * 32u;
    for (uint k = 0u; k < 8u; ++k) {
      uint lw = lo_w[k];
      uint hw = hi_w[k >> 1] >> ((k & 1u) * 16u);
      uint xk = xb + k * 4u;
      half4 w0, w1, w2, w3;
      nf3_decode16(lw, hw, w0, w1, w2, w3);
      a0 = fma(w0, xr[xk + 0u], a0);
      a1 = fma(w1, xr[xk + 1u], a1);
      a0 = fma(w2, xr[xk + 2u], a0);
      a1 = fma(w3, xr[xk + 3u], a1);
    }
    float4 s = float4(a0) + float4(a1);
    acc = fma(s.x + s.y + s.z + s.w, float(scale), acc);
  }

  threadgroup float red[192];
  red[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u] +
                  red[lane + 96u] + red[lane + 128u] + red[lane + 160u];
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      uint tok = inv_perm[p.perm_offset + i];
      logits[ulong(row) * ulong(p.vocab_stride) + ulong(tok)] = total;
    }
  }
}

// LM Head tier 3 (Trellis r=8, constant x_rot, zero TG x-cache).
// Grid: (tier_rows / 32, rows, 1), TG: (128, 1, 1).
kernel void fv51_lmhead_t3_trellis(const device uchar *pay [[buffer(0)]],
                                   const device half *al [[buffer(1)]],
                                   const constant half4 *x_rot [[buffer(2)]],
                                   const device half4 *vocab_cb128k [[buffer(3)]],
                                   const device uint *inv_perm [[buffer(4)]],
                                   device float *logits [[buffer(5)]],
                                   constant Fv51LmHeadParams &p [[buffer(6)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row = tg.y;
  if (row >= p.rows) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  ulong chunk_idx = ulong(row_blk) * 4ul + ulong(sg);
  const device uchar *chunk = pay + chunk_idx * 4608ul;
  const constant half4 *x_chunk = x_rot + ulong(row) * 576ul + ulong(sg) * 144ul;

  float partial = trellis_chunk_576(chunk, 8u, lane, x_chunk, vocab_cb128k);
  threadgroup float red[128];
  red[tid] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float sum = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u];
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      float scale = float(al[i]) * kTrellisScale;
      uint tok = inv_perm[p.perm_offset + i];
      logits[ulong(row) * ulong(p.vocab_stride) + ulong(tok)] = sum * scale;
    }
  }
}

// Fast 1-row vectorized BF16 MessageGate down projection (16 TGs/gate x 128 threads = 4 ranks/TG).
// Grid: (gates * 16, 1, 1), TG: (128, 1, 1).
kernel void fv51_msg_gate_down(device const float *x [[buffer(0)]],
                               device const bfloat *states [[buffer(1)]],
                               device const MessageGateRow *rows [[buffer(2)]],
                               device const bfloat *down0 [[buffer(3)]],
                               device const bfloat *down1 [[buffer(4)]],
                               device const bfloat *down2 [[buffer(5)]],
                               device float *sums [[buffer(6)]],
                               constant MessageGateParams &p [[buffer(7)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tg [[threadgroup_position_in_grid]]) {
  uint g = tg >> 4;
  uint r = ((tg & 15u) << 2) + (tid >> 5); // 0..63
  uint lane = tid & 31u;
  if (g >= p.gates) return;

  MessageGateScales sc = message_gate_scales(rows, 0u, p, g);
  device const bfloat *down = message_gate_pick(g, down0, down1, down2);
  device const float4 *own = reinterpret_cast<device const float4 *>(x + ulong(p.inputs[g]) * 2304ul);
  device const bfloat4 *earlier = reinterpret_cast<device const bfloat4 *>(states);
  device const bfloat4 *later = reinterpret_cast<device const bfloat4 *>(states + p.state_plane);
  device const bfloat4 *w_x = reinterpret_cast<device const bfloat4 *>(down + ulong(r) * 4608ul);
  device const bfloat4 *w_m = w_x + 576ul;

  float4 acc = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) {
    float4 xv = float4(bfloat4(own[k] * sc.input));
    float4 mv = float4(bfloat4(message_gate_mix(sc.message, float4(earlier[k]), float4(later[k]))));
    acc = fma(float4(w_x[k]), xv, acc);
    acc = fma(float4(w_m[k]), mv, acc);
  }
  float total = simd_sum(acc.x + acc.y + acc.z + acc.w);
  if (lane == 0u) sums[ulong(g) * 64ul + ulong(r)] = float(bfloat(total));
}

// Fast 1-row vectorized BF16 MessageGate apply + RMSNorm (18 TGs/gate x 128 threads = 2304 cols/gate).
// Grid: (gates * 18, 1, 1), TG: (128, 1, 1).
kernel void fv51_msg_gate_apply(device const float *x [[buffer(0)]],
                                device const bfloat *states [[buffer(1)]],
                                device const MessageGateRow *rows [[buffer(2)]],
                                constant float4 *sums [[buffer(3)]],
                                device const bfloat *forget0 [[buffer(4)]],
                                device const bfloat *forget1 [[buffer(5)]],
                                device const bfloat *forget2 [[buffer(6)]],
                                device const bfloat *gain0 [[buffer(7)]],
                                device const bfloat *gain1 [[buffer(8)]],
                                device const bfloat *gain2 [[buffer(9)]],
                                device const float *norm0 [[buffer(10)]],
                                device const float *norm1 [[buffer(11)]],
                                device const float *norm2 [[buffer(12)]],
                                device bfloat *output0 [[buffer(13)]],
                                device bfloat *output1 [[buffer(14)]],
                                device bfloat *output2 [[buffer(15)]],
                                device coherent(device) float *gated [[buffer(16)]],
                                device coherent(device) float *squares [[buffer(17)]],
                                device atomic_uint *counters [[buffer(18)]],
                                constant MessageGateParams &p [[buffer(19)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint tg [[threadgroup_position_in_grid]]) {
  uint g = tg / 18u;
  uint blk = tg - g * 18u;
  uint c = blk * 128u + tid;
  if (g >= p.gates) return;

  device const bfloat4 *fw = reinterpret_cast<device const bfloat4 *>(
      message_gate_pick(g, forget0, forget1, forget2) + ulong(c) * 64ul);
  device const bfloat4 *gw = reinterpret_cast<device const bfloat4 *>(
      message_gate_pick(g, gain0, gain1, gain2) + ulong(c) * 64ul);
  constant float4 *rk = sums + ulong(g) * 16ul;

  float4 f_acc = float4(0.0f), g_acc = float4(0.0f);
  for (uint k = 0u; k < 16u; ++k) {
    float4 r4 = rk[k];
    f_acc = fma(float4(fw[k]), r4, f_acc);
    g_acc = fma(float4(gw[k]), r4, g_acc);
  }
  float f_val = (f_acc.x + f_acc.y) + (f_acc.z + f_acc.w);
  float g_val = (g_acc.x + g_acc.y) + (g_acc.z + g_acc.w);

  float xv = x[ulong(p.inputs[g]) * 2304ul + ulong(c)];
  float2 coeff = message_gate_coefficients(rows, 0u, p, g);
  float mv = message_gate_mix(coeff, float(states[c]), float(states[p.state_plane + c]));
  float v = message_gated(f_val, g_val, xv, mv);

  device coherent(device) float *g_out = gated + ulong(g) * 2304ul;
  g_out[c] = v;

  float sq = simd_sum(v * v);
  threadgroup float sh_sq[4];
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  if (lane == 0u) sh_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device coherent(device) float *sq_out = squares + ulong(g) * 24ul;
  if (tid == 0u) sq_out[blk] = (sh_sq[0] + sh_sq[1]) + (sh_sq[2] + sh_sq[3]);

  threadgroup uint arrival;
  if (!split_arrive_last(counters + g, 18u, tid, &arrival)) return;

  threadgroup float sh_inv[1];
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 18u; ++i) tot += sq_out[i];
    sh_inv[0] = rsqrt(fma(tot, 1.0f / 2304.0f, kRmsEpsilon));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sh_inv[0];
  device const float4 *nrm = reinterpret_cast<device const float4 *>(message_gate_pick(g, norm0, norm1, norm2));
  device bfloat4 *dst = reinterpret_cast<device bfloat4 *>(message_gate_pick(g, output0, output1, output2));
  for (uint q = tid; q < 576u; q += 128u) {
    float4 val = *reinterpret_cast<device coherent(device) float4 *>(g_out + ulong(q) * 4ul);
    dst[q] = bfloat4((val * inv) * nrm[q]);
  }
  split_release(counters + g, tid);
}

// 8-row batched LM Head tier 1 (NF4-g128): reads weights ONCE for up to 8 rows (cuts DFlash2/verify 2x).
// Grid: (tier_rows / 32, (rows + 7) / 8, 1), TG: (192, 1, 1).
kernel void fv51_lmhead_t1_nf4_m8(const device uint4 *pay [[buffer(0)]],
                                  const device half *sc [[buffer(1)]],
                                  const constant half4 *x_rot [[buffer(2)]],
                                  const device uint *inv_perm [[buffer(3)]],
                                  device float *logits [[buffer(4)]],
                                  constant Fv51LmHeadParams &p [[buffer(5)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x, row_base = tg.y * 8u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  const constant half4 *xr0 = x_rot + ulong(row_base + 0u) * 576ul;
  const constant half4 *xr1 = x_rot + ulong(min(row_base + 1u, last)) * 576ul;
  const constant half4 *xr2 = x_rot + ulong(min(row_base + 2u, last)) * 576ul;
  const constant half4 *xr3 = x_rot + ulong(min(row_base + 3u, last)) * 576ul;
  const constant half4 *xr4 = x_rot + ulong(min(row_base + 4u, last)) * 576ul;
  const constant half4 *xr5 = x_rot + ulong(min(row_base + 5u, last)) * 576ul;
  const constant half4 *xr6 = x_rot + ulong(min(row_base + 6u, last)) * 576ul;
  const constant half4 *xr7 = x_rot + ulong(min(row_base + 7u, last)) * 576ul;
  uint sg = tid >> 5, lane = tid & 31u;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  for (uint g = sg * 3u; g < sg * 3u + 3u; ++g) {
    ulong idx_g = ulong(row_blk) * 18ul + ulong(g);
    float scale = float(sc[idx_g * 32ul + ulong(lane)]);
    const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    half4 a4 = half4(0.0h), a5 = half4(0.0h), a6 = half4(0.0h), a7 = half4(0.0h);
    uint xb = g * 32u;
    for (uint k = 0u; k < 4u; ++k) {
      uint4 w = wp[k * 32u];
      uint xk = xb + k * 8u;
      auto do_u32 = [&](uint word, uint off) {
        half4 w0 = half4(kNf4H[word & 15u], kNf4H[(word >> 4) & 15u], kNf4H[(word >> 8) & 15u], kNf4H[(word >> 12) & 15u]);
        half4 w1 = half4(kNf4H[(word >> 16) & 15u], kNf4H[(word >> 20) & 15u], kNf4H[(word >> 24) & 15u], kNf4H[(word >> 28) & 15u]);
        uint x = xk + off;
        a0 = fma(w0, xr0[x], a0); a0 = fma(w1, xr0[x + 1u], a0);
        a1 = fma(w0, xr1[x], a1); a1 = fma(w1, xr1[x + 1u], a1);
        a2 = fma(w0, xr2[x], a2); a2 = fma(w1, xr2[x + 1u], a2);
        a3 = fma(w0, xr3[x], a3); a3 = fma(w1, xr3[x + 1u], a3);
        a4 = fma(w0, xr4[x], a4); a4 = fma(w1, xr4[x + 1u], a4);
        a5 = fma(w0, xr5[x], a5); a5 = fma(w1, xr5[x + 1u], a5);
        a6 = fma(w0, xr6[x], a6); a6 = fma(w1, xr6[x + 1u], a6);
        a7 = fma(w0, xr7[x], a7); a7 = fma(w1, xr7[x + 1u], a7);
      };
      do_u32(w.x, 0u); do_u32(w.y, 2u); do_u32(w.z, 4u); do_u32(w.w, 6u);
    }
    float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
    float4 s4 = float4(a4), s5 = float4(a5), s6 = float4(a6), s7 = float4(a7);
    acc0 = fma(float4(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w,
                      s2.x + s2.y + s2.z + s2.w, s3.x + s3.y + s3.z + s3.w), float4(scale), acc0);
    acc1 = fma(float4(s4.x + s4.y + s4.z + s4.w, s5.x + s5.y + s5.z + s5.w,
                      s6.x + s6.y + s6.z + s6.w, s7.x + s7.y + s7.z + s7.w), float4(scale), acc1);
  }
  threadgroup float4 red0[6][32], red1[6][32];
  red0[sg][lane] = acc0; red1[sg][lane] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      uint tok = inv_perm[p.perm_offset + i];
      float4 t0 = red0[0][lane] + red0[1][lane] + red0[2][lane] + red0[3][lane] + red0[4][lane] + red0[5][lane];
      float4 t1 = red1[0][lane] + red1[1][lane] + red1[2][lane] + red1[3][lane] + red1[4][lane] + red1[5][lane];
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = t0.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = t0.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = t0.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = t0.w;
      if (row_base + 4u < p.rows) logits[ulong(row_base + 4u) * ulong(p.vocab_stride) + ulong(tok)] = t1.x;
      if (row_base + 5u < p.rows) logits[ulong(row_base + 5u) * ulong(p.vocab_stride) + ulong(tok)] = t1.y;
      if (row_base + 6u < p.rows) logits[ulong(row_base + 6u) * ulong(p.vocab_stride) + ulong(tok)] = t1.z;
      if (row_base + 7u < p.rows) logits[ulong(row_base + 7u) * ulong(p.vocab_stride) + ulong(tok)] = t1.w;
    }
  }
}


// Batched NF4 Q/OG/REL(+K/V) projection: reads NF4 weights once for 4 rows.
// Grid: (nf4Tgs, (rows + 3) / 4, 1), TG: (96, 1, 1).
kernel void fv51_attn_qkv_nf4_m(const device uint4 *q_pay [[buffer(0)]],
                                const device half *q_sc [[buffer(1)]],
                                const device uint4 *og_pay [[buffer(2)]],
                                const device half *og_sc [[buffer(3)]],
                                const device uint4 *rel_pay [[buffer(4)]],
                                const device half *rel_sc [[buffer(5)]],
                                const device uint4 *k_pay [[buffer(6)]],
                                const device half *k_sc [[buffer(7)]],
                                const device uint4 *v_pay [[buffer(8)]],
                                const device half *v_sc [[buffer(9)]],
                                const device half4 *q_eora_a [[buffer(10)]],
                                const device float4 *q_eora_t [[buffer(11)]],
                                const constant half4 *x_rot [[buffer(12)]],
                                device bfloat *full_packed [[buffer(13)]],
                                device bfloat *keys_out [[buffer(14)]],
                                device bfloat *values_out [[buffer(15)]],
                                constant Fv51AttnQkvParams &p [[buffer(16)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint r0 = row_base;
  uint r1 = min(row_base + 1u, last);
  uint r2 = min(row_base + 2u, last);
  uint r3 = min(row_base + 3u, last);
  uint blk = tg.x;
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  const device uint4 *pay;
  const device half *sc;
  ulong slot_off = 0ul;
  uint rb;
  uint kind;
  if (blk < 96u) {
    pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
  } else if (blk < 192u) {
    pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
  } else if (blk < 204u) {
    pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
  } else {
    bool inc_k = (p.include_kv & 1u) != 0u;
    if (inc_k && blk < 236u) {
      pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
      slot_off = ulong(p.k_bits * p.rows);
    } else {
      pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
      slot_off = ulong(p.v_bits * p.rows);
    }
  }

  float4 partial = nf4_g128_range_4r(pay, sc,
                                     x_rot + (slot_off + ulong(r0)) * 576ul,
                                     x_rot + (slot_off + ulong(r1)) * 576ul,
                                     x_rot + (slot_off + ulong(r2)) * 576ul,
                                     x_rot + (slot_off + ulong(r3)) * 576ul,
                                     rb, lane, 18u, sg * 6u, sg * 6u + 6u);

  threadgroup float4 red[3][32];
  red[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float4 tot = red[0][lane] + red[1][lane] + red[2][lane];
    uint col = rb * 32u + lane;
    auto write_row = [&](uint row, float val) {
      if (row >= p.rows) return;
      if (kind == 0u) {
        if (p.has_eora) val += eora_a_dot(q_eora_a, q_eora_t, rb, lane, row);
        full_packed[ulong(row) * ulong(p.full_stride) + ulong(col)] = bfloat(val);
      } else if (kind == 1u) {
        full_packed[ulong(row) * ulong(p.full_stride) + 3072ul + ulong(col)] = bfloat(val);
      } else if (kind == 2u) {
        full_packed[ulong(row) * ulong(p.full_stride) + 6144ul + ulong(col)] = bfloat(val);
      } else if (kind == 3u) {
        keys_out[ulong(row) * 1024ul + ulong(col)] = bfloat(val);
      } else {
        values_out[ulong(row) * 1024ul + ulong(col)] = bfloat(val);
      }
    };
    write_row(row_base + 0u, tot.x);
    write_row(row_base + 1u, tot.y);
    write_row(row_base + 2u, tot.z);
    write_row(row_base + 3u, tot.w);
  }
}

// Batched NF5 K/V projection: reads NF5 weights once for 4 rows.
// Grid: (nf5Tgs, (rows + 3) / 4, 1), TG: (192, 1, 1).
kernel void fv51_attn_kv_nf5_m(const device uchar *k_pay [[buffer(0)]],
                               const device half *k_sc [[buffer(1)]],
                               const device uchar *v_pay [[buffer(2)]],
                               const device half *v_sc [[buffer(3)]],
                               const constant half4 *x_rot [[buffer(4)]],
                               device bfloat *keys_out [[buffer(5)]],
                               device bfloat *values_out [[buffer(6)]],
                               constant Fv51AttnQkvParams &p [[buffer(7)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint r0 = row_base;
  uint r1 = min(row_base + 1u, last);
  uint r2 = min(row_base + 2u, last);
  uint r3 = min(row_base + 3u, last);
  uint blk = tg.x;
  bool do_k = (p.include_kv & 4u) != 0u;
  bool is_v = !do_k || (blk >= 32u);
  uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  ulong slot_off = ulong((is_v ? p.v_bits : p.k_bits) * p.rows);

  float4 partial = nf5_g64_range_4r(is_v ? v_pay : k_pay, is_v ? v_sc : k_sc,
                                    x_rot + (slot_off + ulong(r0)) * 576ul,
                                    x_rot + (slot_off + ulong(r1)) * 576ul,
                                    x_rot + (slot_off + ulong(r2)) * 576ul,
                                    x_rot + (slot_off + ulong(r3)) * 576ul,
                                    rb, lane, 36u, sg * 6u, sg * 6u + 6u);

  threadgroup float4 red[6][32];
  red[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float4 tot = red[0][lane] + red[1][lane] + red[2][lane] +
                 red[3][lane] + red[4][lane] + red[5][lane];
    uint col = rb * 32u + lane;
    device bfloat *dst = is_v ? values_out : keys_out;
    dst[ulong(row_base + 0u) * 1024ul + ulong(col)] = bfloat(tot.x);
    if (row_base + 1u < p.rows) dst[ulong(row_base + 1u) * 1024ul + ulong(col)] = bfloat(tot.y);
    if (row_base + 2u < p.rows) dst[ulong(row_base + 2u) * 1024ul + ulong(col)] = bfloat(tot.z);
    if (row_base + 3u < p.rows) dst[ulong(row_base + 3u) * 1024ul + ulong(col)] = bfloat(tot.w);
  }
}

// Batched NF4-g128 o_proj (in_cols=3072): reads NF4 weights once for 4 rows.
// Grid: (out_cols / 32, (rows + 3) / 4, 1), TG: (256, 1, 1).
kernel void fv51_nf4_g128_o_m(const device uint4 *pay [[buffer(0)]],
                              const device half *sc [[buffer(1)]],
                              const constant half4 *x [[buffer(2)]],
                              device bfloat *out [[buffer(3)]],
                              const device half4 *eora_a [[buffer(4)]],
                              const device float4 *eora_t [[buffer(5)]],
                              constant Fv51LinearParams &p [[buffer(6)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint r0 = row_base;
  uint r1 = min(row_base + 1u, last);
  uint r2 = min(row_base + 2u, last);
  uint r3 = min(row_base + 3u, last);

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  float4 partial = nf4_g128_range_4r_pl(pay, sc,
                                     x + ulong(r0) * 768ul, x + ulong(r1) * 768ul,
                                     x + ulong(r2) * 768ul, x + ulong(r3) * 768ul,
                                     row_blk, lane, 24u, sg * 3u, sg * 3u + 3u);

  threadgroup float4 red[8][32];
  red[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint col = row_blk * 32u + lane;
    if (col < p.out_cols) {
      float4 tot = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane] +
                   red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
      auto write_row = [&](uint row, float val) {
        if (row >= p.rows) return;
        if (p.has_eora) val += eora_a_dot(eora_a, eora_t, row_blk, lane, row);
        out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(val);
      };
      write_row(row_base + 0u, tot.x);
      write_row(row_base + 1u, tot.y);
      write_row(row_base + 2u, tot.z);
      write_row(row_base + 3u, tot.w);
    }
  }
}

// Batched LM Head tier 1 (NF4-g128): reads weights once for 4 rows.
// Grid: (tier_rows / 32, (rows + 3) / 4, 1), TG: (192, 1, 1).
kernel void fv51_lmhead_t1_nf4_m(const device uint4 *pay [[buffer(0)]],
                                 const device half *sc [[buffer(1)]],
                                 const constant half4 *x_rot [[buffer(2)]],
                                 const device uint *inv_perm [[buffer(3)]],
                                 device float *logits [[buffer(4)]],
                                 constant Fv51LmHeadParams &p [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint r0 = row_base;
  uint r1 = min(row_base + 1u, last);
  uint r2 = min(row_base + 2u, last);
  uint r3 = min(row_base + 3u, last);

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  float4 partial = nf4_g128_range_4r(pay, sc,
                                     x_rot + ulong(r0) * 576ul, x_rot + ulong(r1) * 576ul,
                                     x_rot + ulong(r2) * 576ul, x_rot + ulong(r3) * 576ul,
                                     row_blk, lane, 18u, sg * 3u, sg * 3u + 3u);

  threadgroup float4 red[6][32];
  red[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      uint tok = inv_perm[p.perm_offset + i];
      float4 tot = red[0][lane] + red[1][lane] + red[2][lane] +
                   red[3][lane] + red[4][lane] + red[5][lane];
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = tot.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = tot.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = tot.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = tot.w;
    }
  }
}

// Batched LM Head tier 2 (NF3-g128): reads weights once for 4 rows.
// Grid: (tier_rows / 32, (rows + 3) / 4, 1), TG: (192, 1, 1).
kernel void fv51_lmhead_t2_nf3_m(const device uchar *pay [[buffer(0)]],
                                 const device half *sc [[buffer(1)]],
                                 const constant half4 *x_rot [[buffer(2)]],
                                 const device uint *inv_perm [[buffer(3)]],
                                 device float *logits [[buffer(4)]],
                                 constant Fv51LmHeadParams &p [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  const constant half4 *xr0 = x_rot + ulong(row_base) * 576ul;
  const constant half4 *xr1 = x_rot + ulong(min(row_base + 1u, last)) * 576ul;
  const constant half4 *xr2 = x_rot + ulong(min(row_base + 2u, last)) * 576ul;
  const constant half4 *xr3 = x_rot + ulong(min(row_base + 3u, last)) * 576ul;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint g0 = sg * 3u, g1 = g0 + 3u;

  float4 acc = float4(0.0f);
  for (uint g = g0; g < g1; ++g) {
    ulong idx_g = ulong(row_blk) * 18ul + ulong(g);
    float scale = float(sc[idx_g * 32ul + ulong(lane)]);
    const device uchar *gp = pay + idx_g * 1536ul;
    uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
    uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
    uint4 hi = reinterpret_cast<const device uint4 *>(gp + 1024u)[lane];
    uint lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    uint hi_w[4] = {hi.x, hi.y, hi.z, hi.w};
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    uint xb = g * 32u;
    for (uint k = 0u; k < 8u; ++k) {
      uint lw = lo_w[k];
      uint hw = hi_w[k >> 1] >> ((k & 1u) * 16u);
      uint xk = xb + k * 4u;
      half4 w0, w1, w2, w3;
      nf3_decode16(lw, hw, w0, w1, w2, w3);
      a0 = fma(w0, xr0[xk + 0u], a0); a0 = fma(w1, xr0[xk + 1u], a0);
      a0 = fma(w2, xr0[xk + 2u], a0); a0 = fma(w3, xr0[xk + 3u], a0);
      a1 = fma(w0, xr1[xk + 0u], a1); a1 = fma(w1, xr1[xk + 1u], a1);
      a1 = fma(w2, xr1[xk + 2u], a1); a1 = fma(w3, xr1[xk + 3u], a1);
      a2 = fma(w0, xr2[xk + 0u], a2); a2 = fma(w1, xr2[xk + 1u], a2);
      a2 = fma(w2, xr2[xk + 2u], a2); a2 = fma(w3, xr2[xk + 3u], a2);
      a3 = fma(w0, xr3[xk + 0u], a3); a3 = fma(w1, xr3[xk + 1u], a3);
      a3 = fma(w2, xr3[xk + 2u], a3); a3 = fma(w3, xr3[xk + 3u], a3);
    }
    float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
    acc = fma(float4(s0.x + s0.y + s0.z + s0.w,
                     s1.x + s1.y + s1.z + s1.w,
                     s2.x + s2.y + s2.z + s2.w,
                     s3.x + s3.y + s3.z + s3.w),
              float4(scale), acc);
  }

  threadgroup float4 red[6][32];
  red[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      uint tok = inv_perm[p.perm_offset + i];
      float4 tot = red[0][lane] + red[1][lane] + red[2][lane] +
                   red[3][lane] + red[4][lane] + red[5][lane];
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = tot.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = tot.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = tot.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = tot.w;
    }
  }
}

// Batched LM Head tier 3 (Trellis r=8): reads trellis payload & codebook once for 4 rows.
// Grid: (tier_rows / 32, (rows + 3) / 4, 1), TG: (128, 1, 1).
kernel void fv51_lmhead_t3_trellis_m(const device uchar *pay [[buffer(0)]],
                                     const device half *al [[buffer(1)]],
                                     const constant half4 *x_rot [[buffer(2)]],
                                     const device half4 *vocab_cb128k [[buffer(3)]],
                                     const device uint *inv_perm [[buffer(4)]],
                                     device float *logits [[buffer(5)]],
                                     constant Fv51LmHeadParams &p [[buffer(6)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x;
  uint row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  ulong chunk_idx = ulong(row_blk) * 4ul + ulong(sg);
  const device uchar *chunk = pay + chunk_idx * 4608ul;
  ulong sg_off = ulong(sg) * 144ul;

  float4 partial = trellis_chunk_576_4r_r8(chunk, lane,
                                           x_rot + ulong(row_base) * 576ul + sg_off,
                                           x_rot + ulong(min(row_base + 1u, last)) * 576ul + sg_off,
                                           x_rot + ulong(min(row_base + 2u, last)) * 576ul + sg_off,
                                           x_rot + ulong(min(row_base + 3u, last)) * 576ul + sg_off,
                                           vocab_cb128k);

  threadgroup float4 red[4][32];
  red[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      float scale = float(al[i]) * kTrellisScale;
      uint tok = inv_perm[p.perm_offset + i];
      float4 sum = (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) * scale;
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = sum.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = sum.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = sum.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = sum.w;
    }
  }
}


// Low-register LM Head tier 2 (NF3-g128) m8: single x_rot base ptr + lo0/lo1 streaming + kNf3H2.
kernel void fv51_lmhead_t2_nf3_m8(const device uchar *pay [[buffer(0)]],
                                     const device half *sc [[buffer(1)]],
                                     const constant half4 *x_rot [[buffer(2)]],
                                     const device uint *inv_perm [[buffer(3)]],
                                     device float *logits [[buffer(4)]],
                                     constant Fv51LmHeadParams &p [[buffer(5)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x, row_base = tg.y * 8u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint o0 = row_base * 576u, o1 = min(row_base + 1u, last) * 576u;
  uint o2 = min(row_base + 2u, last) * 576u, o3 = min(row_base + 3u, last) * 576u;
  uint o4 = min(row_base + 4u, last) * 576u, o5 = min(row_base + 5u, last) * 576u;
  uint o6 = min(row_base + 6u, last) * 576u, o7 = min(row_base + 7u, last) * 576u;
  uint sg = tid >> 5, lane = tid & 31u;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  for (uint g = sg * 3u; g < sg * 3u + 3u; ++g) {
    ulong idx_g = ulong(row_blk) * 18ul + ulong(g);
    float scale = float(sc[idx_g * 32ul + ulong(lane)]);
    const device uchar *gp = pay + idx_g * 1536ul;
    uint4 hi = reinterpret_cast<const device uint4 *>(gp + 1024u)[lane];
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    half4 a4 = half4(0.0h), a5 = half4(0.0h), a6 = half4(0.0h), a7 = half4(0.0h);
    uint xb = g * 32u;
    auto do_word = [&](uint lw, uint hw, uint xk) __attribute__((always_inline)) {
      half4 w0, w1, w2, w3;
      nf3_decode16_pl(lw, hw, w0, w1, w2, w3);
      auto mac = [&](half4 w, uint x) __attribute__((always_inline)) {
        a0 = fma(w, x_rot[o0 + x], a0); a1 = fma(w, x_rot[o1 + x], a1);
        a2 = fma(w, x_rot[o2 + x], a2); a3 = fma(w, x_rot[o3 + x], a3);
        a4 = fma(w, x_rot[o4 + x], a4); a5 = fma(w, x_rot[o5 + x], a5);
        a6 = fma(w, x_rot[o6 + x], a6); a7 = fma(w, x_rot[o7 + x], a7);
      };
      mac(w0, xk + 0u); mac(w1, xk + 1u); mac(w2, xk + 2u); mac(w3, xk + 3u);
    };
    {
      uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
      do_word(lo0.x, hi.x, xb + 0u); do_word(lo0.y, hi.x >> 16, xb + 4u);
      do_word(lo0.z, hi.y, xb + 8u); do_word(lo0.w, hi.y >> 16, xb + 12u);
    }
    {
      uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
      do_word(lo1.x, hi.z, xb + 16u); do_word(lo1.y, hi.z >> 16, xb + 20u);
      do_word(lo1.z, hi.w, xb + 24u); do_word(lo1.w, hi.w >> 16, xb + 28u);
    }
    auto add_r = [&](half4 a) __attribute__((always_inline)) { return (float(a.x) + float(a.y)) + (float(a.z) + float(a.w)); };
    acc0 = fma(float4(add_r(a0), add_r(a1), add_r(a2), add_r(a3)), float4(scale), acc0);
    acc1 = fma(float4(add_r(a4), add_r(a5), add_r(a6), add_r(a7)), float4(scale), acc1);
  }
  threadgroup float4 red0[6][32], red1[6][32];
  red0[sg][lane] = acc0; red1[sg][lane] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      uint tok = inv_perm[p.perm_offset + i];
      float4 t0 = red0[0][lane] + red0[1][lane] + red0[2][lane] + red0[3][lane] + red0[4][lane] + red0[5][lane];
      float4 t1 = red1[0][lane] + red1[1][lane] + red1[2][lane] + red1[3][lane] + red1[4][lane] + red1[5][lane];
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = t0.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = t0.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = t0.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = t0.w;
      if (row_base + 4u < p.rows) logits[ulong(row_base + 4u) * ulong(p.vocab_stride) + ulong(tok)] = t1.x;
      if (row_base + 5u < p.rows) logits[ulong(row_base + 5u) * ulong(p.vocab_stride) + ulong(tok)] = t1.y;
      if (row_base + 6u < p.rows) logits[ulong(row_base + 6u) * ulong(p.vocab_stride) + ulong(tok)] = t1.z;
      if (row_base + 7u < p.rows) logits[ulong(row_base + 7u) * ulong(p.vocab_stride) + ulong(tok)] = t1.w;
    }
  }
}

// 8-row batched LM Head tier 3 (Trellis r=8): reads vocab_t3 & vocab_cb128k ONCE for 8 rows!
// Grid: (tier_rows / 32, (rows + 7) / 8, 1), TG: (128, 1, 1).
kernel void fv51_lmhead_t3_trellis_m8(const device uchar *pay [[buffer(0)]],
                                      const device half *al [[buffer(1)]],
                                      const constant half4 *x_rot [[buffer(2)]],
                                      const constant half4 *vocab_cb128k [[buffer(3)]],
                                      const device uint *inv_perm [[buffer(4)]],
                                      device float *logits [[buffer(5)]],
                                      constant Fv51LmHeadParams &p [[buffer(6)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x, row_base = tg.y * 8u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint sg = tid >> 5, lane = tid & 31u;
  const device uchar *chunk = pay + (ulong(row_blk) * 4ul + ulong(sg)) * 4608ul;
  const constant half4 *x_base = x_rot + ulong(sg) * 144ul;
  uint o0 = row_base * 576u, o1 = min(row_base + 1u, last) * 576u;
  uint o2 = min(row_base + 2u, last) * 576u, o3 = min(row_base + 3u, last) * 576u;
  uint o4 = min(row_base + 4u, last) * 576u, o5 = min(row_base + 5u, last) * 576u;
  uint o6 = min(row_base + 6u, last) * 576u, o7 = min(row_base + 7u, last) * 576u;
  half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
  half4 a4 = half4(0.0h), a5 = half4(0.0h), a6 = half4(0.0h), a7 = half4(0.0h);
  auto acc4_8r = [&](ushort4 s, uint x_off) __attribute__((always_inline)) {
    half4 w0, w1, w2, w3;
    trellis_load4_signed(s, vocab_cb128k, w0, w1, w2, w3);
    auto mac = [&](half4 w, uint x) __attribute__((always_inline)) {
      a0 = fma(w, x_base[o0 + x], a0); a1 = fma(w, x_base[o1 + x], a1);
      a2 = fma(w, x_base[o2 + x], a2); a3 = fma(w, x_base[o3 + x], a3);
      a4 = fma(w, x_base[o4 + x], a4); a5 = fma(w, x_base[o5 + x], a5);
      a6 = fma(w, x_base[o6 + x], a6); a7 = fma(w, x_base[o7 + x], a7);
    };
    mac(w0, x_off + 0u); mac(w1, x_off + 1u); mac(w2, x_off + 2u); mac(w3, x_off + 3u);
  };
  const device uint4 *ptr = reinterpret_cast<const device uint4 *>(chunk);
  uint prev = ptr[256u + lane].w;
  for (uint g = 0u; g < 9u; ++g) {
    uint4 v = ptr[g * 32u + lane];
    uint a = v.x, b = v.y, c = v.z, d = v.w;
    acc4_8r(ushort4(ushort(fshl32(prev, a, 8u)), ushort(a >> 16), ushort(a >> 8), ushort(a)), g * 16u + 0u);
    acc4_8r(ushort4(ushort(fshl32(a, b, 8u)), ushort(b >> 16), ushort(b >> 8), ushort(b)), g * 16u + 4u);
    acc4_8r(ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c)), g * 16u + 8u);
    acc4_8r(ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d)), g * 16u + 12u);
    prev = d;
  }
  auto add_r = [&](half4 a) __attribute__((always_inline)) { return (float(a.x) + float(a.y)) + (float(a.z) + float(a.w)); };
  threadgroup float4 red0[4][32], red1[4][32];
  red0[sg][lane] = float4(add_r(a0), add_r(a1), add_r(a2), add_r(a3));
  red1[sg][lane] = float4(add_r(a4), add_r(a5), add_r(a6), add_r(a7));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      float scale = float(al[i]) * kTrellisScale;
      uint tok = inv_perm[p.perm_offset + i];
      float4 s0 = ((red0[0][lane] + red0[1][lane]) + (red0[2][lane] + red0[3][lane])) * scale;
      float4 s1 = ((red1[0][lane] + red1[1][lane]) + (red1[2][lane] + red1[3][lane])) * scale;
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = s0.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = s0.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = s0.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = s0.w;
      if (row_base + 4u < p.rows) logits[ulong(row_base + 4u) * ulong(p.vocab_stride) + ulong(tok)] = s1.x;
      if (row_base + 5u < p.rows) logits[ulong(row_base + 5u) * ulong(p.vocab_stride) + ulong(tok)] = s1.y;
      if (row_base + 6u < p.rows) logits[ulong(row_base + 6u) * ulong(p.vocab_stride) + ulong(tok)] = s1.z;
      if (row_base + 7u < p.rows) logits[ulong(row_base + 7u) * ulong(p.vocab_stride) + ulong(tok)] = s1.w;
    }
  }
}

// Mask LM Head tier 3 (rare tail tokens) to -INFINITY for draft proposal shortlist.
// Grid: ((tier_rows + 255) / 256, 1, 1), TG: (256, 1, 1).
kernel void fv51_lmhead_t3_mask(const device uint *inv_perm [[buffer(0)]],
                                device float *logits [[buffer(1)]],
                                constant Fv51LmHeadParams &p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
  if (gid >= p.tier_rows) return;
  uint tok = inv_perm[p.perm_offset + gid];
  for (uint r = 0u; r < p.rows; ++r) {
    logits[ulong(r) * ulong(p.vocab_stride) + ulong(tok)] = -INFINITY;
  }
}

namespace {


template <typename Acc4, typename XPtr>
__attribute__((always_inline)) inline void trellis_acc4_4r_off(thread Acc4 &a0, thread Acc4 &a1,
                                                               thread Acc4 &a2, thread Acc4 &a3,
                                                               ushort4 s0, XPtr x_base,
                                                               uint o0, uint o1, uint o2, uint o3,
                                                               const constant half4 *cb128k, uint x_off) {
  half4 w0, w1, w2, w3;
  trellis_load4_signed(s0, cb128k, w0, w1, w2, w3);
  Acc4 fw0 = Acc4(w0), fw1 = Acc4(w1), fw2 = Acc4(w2), fw3 = Acc4(w3);
  a0 = fma(fw0, Acc4(x_base[o0 + x_off + 0u]), a0); a0 = fma(fw1, Acc4(x_base[o0 + x_off + 1u]), a0);
  a0 = fma(fw2, Acc4(x_base[o0 + x_off + 2u]), a0); a0 = fma(fw3, Acc4(x_base[o0 + x_off + 3u]), a0);
  a1 = fma(fw0, Acc4(x_base[o1 + x_off + 0u]), a1); a1 = fma(fw1, Acc4(x_base[o1 + x_off + 1u]), a1);
  a1 = fma(fw2, Acc4(x_base[o1 + x_off + 2u]), a1); a1 = fma(fw3, Acc4(x_base[o1 + x_off + 3u]), a1);
  a2 = fma(fw0, Acc4(x_base[o2 + x_off + 0u]), a2); a2 = fma(fw1, Acc4(x_base[o2 + x_off + 1u]), a2);
  a2 = fma(fw2, Acc4(x_base[o2 + x_off + 2u]), a2); a2 = fma(fw3, Acc4(x_base[o2 + x_off + 3u]), a2);
  a3 = fma(fw0, Acc4(x_base[o3 + x_off + 0u]), a3); a3 = fma(fw1, Acc4(x_base[o3 + x_off + 1u]), a3);
  a3 = fma(fw2, Acc4(x_base[o3 + x_off + 2u]), a3); a3 = fma(fw3, Acc4(x_base[o3 + x_off + 3u]), a3);
}

} // namespace


// Single-wave LPT MoE routing and grouping: emits 4r -> 2r -> 1r tiles into one indirect list,
// removing 96 separate 2r indirect dispatches per verify step.
//   moe_tiles[0]   = uint4(72, nTiles, 1, 0)
//   4r (live=3..4) = uint4(expert, sidx_start, live, 0)
//   2r (live=2)    = uint4(expert, rt0, 2, rt1)
//   1r (live=1)    = uint4(expert, rt0, 1, 0)
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void fv51_moe_topk_group_v8_any(const device float *scores [[buffer(0)]],
                                       const device float *bias [[buffer(1)]],
                                       device uint *selected [[buffer(2)]],
                                       device float *routing_weights [[buffer(3)]],
                                       device uint *route_rows [[buffer(4)]],
                                       device uint4 *moe_tiles [[buffer(5)]],
                                       device uint *sorted_routes [[buffer(6)]],
                                       constant Fv51MoeParams &p [[buffer(7)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_cnt[128], tg_cursor[128];
  threadgroup uint tg_selected[128], tg_sorted[128];
  threadgroup uint sg_cnt[4], sg_1[4], sg_2[4], sg_4[4];
  const uint total_routes = p.rows * p.routes_per_row;
  if (total_routes > 128u) return;
  atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint row = sg; row < p.rows; row += 4u) {
    const device float *row_logits = scores + ulong(row) * 128ul;
    float ls[4];
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint e = lane + s * 32u;
      ls[s] = splash_sigmoid(row_logits[e]) + bias[e];
    }
    float sig_sel[8];
    const ulong base = ulong(row) * 8ul;
    for (uint rank = 0u; rank < 8u; ++rank) {
      float best = -INFINITY;
      uint best_s = 0u;
#pragma unroll
      for (uint s = 0u; s < 4u; ++s) {
        if (ls[s] > best) { best = ls[s]; best_s = s; }
      }
      const float row_best = simd_max(best);
      const uint cand = (best == row_best) ? (lane + best_s * 32u) : 0xFFFFFFFFu;
      uint winner = simd_min(cand);
      if (winner >= 128u) winner = rank;
      if (cand == winner) ls[best_s] = -INFINITY;
      sig_sel[rank] = splash_sigmoid(row_logits[winner]);
      if (lane == 0u) {
        tg_selected[base + rank] = winner;
        selected[base + rank] = winner;
        route_rows[base + rank] = uint(base + rank);
        atomic_fetch_add_explicit(&tg_cnt[winner], 1u, memory_order_relaxed);
      }
    }
    if (lane < 8u) {
      const float denom = (sig_sel[0] + sig_sel[1]) + (sig_sel[2] + sig_sel[3]) +
                          (sig_sel[4] + sig_sel[5]) + (sig_sel[6] + sig_sel[7]);
      routing_weights[base + lane] = (sig_sel[lane] / (denom + 1e-20f)) * 8.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cnt = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
  const uint n4_full = cnt >> 2;
  const uint rem = cnt & 3u;
  const uint my_n4 = n4_full + ((rem == 3u) ? 1u : 0u);
  const uint my_n2 = (rem == 2u) ? 1u : 0u;
  const uint my_n1 = (rem == 1u) ? 1u : 0u;

  const uint excl_cnt = simd_prefix_exclusive_sum(cnt), sum_cnt = simd_sum(cnt);
  const uint excl1 = simd_prefix_exclusive_sum(my_n1), sum1 = simd_sum(my_n1);
  const uint excl2 = simd_prefix_exclusive_sum(my_n2), sum2 = simd_sum(my_n2);
  const uint excl4 = simd_prefix_exclusive_sum(my_n4), sum4 = simd_sum(my_n4);
  if (lane == 0u) {
    sg_cnt[sg] = sum_cnt; sg_1[sg] = sum1; sg_2[sg] = sum2; sg_4[sg] = sum4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint off_cnt = 0u, off1 = 0u, off2 = 0u, off4 = 0u;
  for (uint s = 0u; s < sg; ++s) {
    off_cnt += sg_cnt[s]; off1 += sg_1[s]; off2 += sg_2[s]; off4 += sg_4[s];
  }
  const uint tot4 = sg_4[0] + sg_4[1] + sg_4[2] + sg_4[3];
  const uint tot2 = sg_2[0] + sg_2[1] + sg_2[2] + sg_2[3];
  const uint tot1 = sg_1[0] + sg_1[1] + sg_1[2] + sg_1[3];
  const uint base_off = off_cnt + excl_cnt;
  const uint base4 = off4 + excl4;
  const uint base2 = off2 + excl2;
  const uint base1 = off1 + excl1;
  atomic_store_explicit(&tg_cursor[tid], base_off, memory_order_relaxed);
  if (tid == 0u) {
    moe_tiles[0] = uint4(72u, tot4 + tot2 + tot1, 1u, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < total_routes; r += 128u) {
    const uint e = tg_selected[r];
    if (e < 128u) {
      const uint dst = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
      tg_sorted[dst] = r;
      sorted_routes[dst] = r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 0u) return;
  const uint kOff4 = 1u;
  const uint kOff2 = 1u + tot4;
  const uint kOff1 = 1u + tot4 + tot2;
  uint cur = base_off;
  for (uint t = 0u; t < n4_full; ++t) {
    moe_tiles[kOff4 + base4 + t] = uint4(tid, cur, 4u, 0u);
    cur += 4u;
  }
  if (rem == 3u) {
    moe_tiles[kOff4 + base4 + n4_full] = uint4(tid, cur, 3u, 0u);
  } else if (rem == 2u) {
    moe_tiles[kOff2 + base2] = uint4(tid, tg_sorted[cur], 2u, tg_sorted[cur + 1u]);
  } else if (rem == 1u) {
    moe_tiles[kOff1 + base1] = uint4(tid, tg_sorted[cur], 1u, 0u);
  }
}

// Single-wave LPT MoE gate+up trellis projection (cb128k). Indirect grid: (72, nTiles, 1), TG: (128, 1, 1).
kernel void fv51_moe_gu_any(const device uchar *gu_pay [[buffer(0)]],
                            const device half *gu_al [[buffer(1)]],
                            const device uint4 *meta [[buffer(2)]],
                            const device uint4 *moe_tiles [[buffer(3)]],
                            const device uint *sorted_routes [[buffer(4)]],
                            const constant half4 *x_rot [[buffer(5)]],
                            const constant half4 *exp_cb128k [[buffer(6)]],
                            device float *gu_out [[buffer(7)]],
                            constant Fv51MoeParams &p [[buffer(8)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tg [[threadgroup_position_in_grid]]) {
  uint4 tile = moe_tiles[1u + tg.y];
  uint expert = tile.x, live = tile.z;
  uint sg = tid >> 5, lane = tid & 31u;
  uint4 m = meta[expert];
  const device uchar *chunk = gu_pay + ulong(m.z) + (ulong(tg.x) * 4ul + ulong(sg)) * ulong(m.x * 576u);
  const constant half4 *x_base = x_rot + ulong(sg) * 144ul;
  threadgroup float4 red4[4][32];
  if (live == 1u) {
    uint rt0 = tile.y;
    float partial = trellis_chunk_576(chunk, m.x, lane, x_base + ulong(rt0 / p.routes_per_row) * 576ul, exp_cb128k);
    red4[sg][lane].x = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      uint col = tg.x * 32u + lane;
      float sum = ((red4[0][lane].x + red4[1][lane].x) + (red4[2][lane].x + red4[3][lane].x)) *
                  (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
      gu_out[ulong(rt0) * 2304ul + ulong(col)] = sum;
    }
  } else if (live == 2u) {
    uint rt0 = tile.y, rt1 = tile.w;
    float2 partial = trellis_chunk_576_2r(chunk, m.x, lane,
                                          x_base + ulong(rt0 / p.routes_per_row) * 576ul,
                                          x_base + ulong(rt1 / p.routes_per_row) * 576ul, exp_cb128k);
    red4[sg][lane].xy = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      uint col = tg.x * 32u + lane;
      float2 sum = ((red4[0][lane].xy + red4[1][lane].xy) + (red4[2][lane].xy + red4[3][lane].xy)) *
                   (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
      gu_out[ulong(rt0) * 2304ul + ulong(col)] = sum.x;
      gu_out[ulong(rt1) * 2304ul + ulong(col)] = sum.y;
    }
  } else {
    uint s_start = tile.y;
    uint rt0 = sorted_routes[s_start + 0u];
    uint rt1 = sorted_routes[s_start + 1u];
    uint rt2 = sorted_routes[s_start + 2u];
    uint rt3 = sorted_routes[s_start + min(3u, live - 1u)];
    uint o0 = (rt0 / p.routes_per_row) * 576u;
    uint o1 = (rt1 / p.routes_per_row) * 576u;
    uint o2 = (rt2 / p.routes_per_row) * 576u;
    uint o3 = (rt3 / p.routes_per_row) * 576u;
    half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
    trellis_walk_chunk_576(chunk, m.x, lane, [&](ushort4 s0, ushort4 s1, uint xb) __attribute__((always_inline)) {
      trellis_acc4_4r_off(a0, a1, a2, a3, s0, x_base, o0, o1, o2, o3, exp_cb128k, xb);
      trellis_acc4_4r_off(a0, a1, a2, a3, s1, x_base, o0, o1, o2, o3, exp_cb128k, xb + 4u);
    });
    float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
    red4[sg][lane] = float4((s0.x + s0.y) + (s0.z + s0.w), (s1.x + s1.y) + (s1.z + s1.w),
                            (s2.x + s2.y) + (s2.z + s2.w), (s3.x + s3.y) + (s3.z + s3.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      uint col = tg.x * 32u + lane;
      float4 sum = ((red4[0][lane] + red4[1][lane]) + (red4[2][lane] + red4[3][lane])) *
                   (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
      gu_out[ulong(rt0) * 2304ul + ulong(col)] = sum.x;
      gu_out[ulong(rt1) * 2304ul + ulong(col)] = sum.y;
      gu_out[ulong(rt2) * 2304ul + ulong(col)] = sum.z;
      if (live >= 4u) gu_out[ulong(rt3) * 2304ul + ulong(col)] = sum.w;
    }
  }
}

// Single-wave LPT MoE down trellis projection (cb128k, FP32 accum mandatory). Indirect grid: (72, nTiles, 1), TG: (64, 1, 1).
kernel void fv51_moe_dn_any(const device uchar *dn_pay [[buffer(0)]],
                            const device half *dn_al [[buffer(1)]],
                            const device uint4 *meta [[buffer(2)]],
                            const device uint4 *moe_tiles [[buffer(3)]],
                            const device uint *sorted_routes [[buffer(4)]],
                            const device uint *route_rows [[buffer(5)]],
                            const constant half4 *dn_rot [[buffer(6)]],
                            const constant half4 *exp_cb128k [[buffer(7)]],
                            device bfloat *expert_out [[buffer(8)]],
                            constant Fv51MoeParams &p [[buffer(9)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  uint4 tile = moe_tiles[1u + tg.y];
  uint expert = tile.x, live = tile.z;
  uint sg = tid >> 5, lane = tid & 31u;
  uint4 m = meta[expert];
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(tg.x) * 2ul + ulong(sg)) * ulong(m.y * 576u);
  const constant half4 *x_base = dn_rot + ulong(sg) * 144ul;
  threadgroup float4 red4[2][32];
  if (live == 1u) {
    uint rt0 = tile.y;
    float partial = trellis_chunk_576<float4>(chunk, m.y, lane, x_base + ulong(rt0) * 288ul, exp_cb128k);
    red4[sg][lane].x = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      uint col = tg.x * 32u + lane;
      float sum = (red4[0][lane].x + red4[1][lane].x) *
                  (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
      expert_out[ulong(route_rows[rt0]) * 2304ul + ulong(col)] = bfloat(sum);
    }
  } else if (live == 2u) {
    uint rt0 = tile.y, rt1 = tile.w;
    float2 partial = trellis_chunk_576_2r<float4>(chunk, m.y, lane,
                                                  x_base + ulong(rt0) * 288ul,
                                                  x_base + ulong(rt1) * 288ul, exp_cb128k);
    red4[sg][lane].xy = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      uint col = tg.x * 32u + lane;
      float2 sum = (red4[0][lane].xy + red4[1][lane].xy) *
                   (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
      expert_out[ulong(route_rows[rt0]) * 2304ul + ulong(col)] = bfloat(sum.x);
      expert_out[ulong(route_rows[rt1]) * 2304ul + ulong(col)] = bfloat(sum.y);
    }
  } else {
    uint s_start = tile.y;
    uint rt0 = sorted_routes[s_start + 0u];
    uint rt1 = sorted_routes[s_start + 1u];
    uint rt2 = sorted_routes[s_start + 2u];
    uint rt3 = sorted_routes[s_start + min(3u, live - 1u)];
    uint o0 = rt0 * 288u, o1 = rt1 * 288u, o2 = rt2 * 288u, o3 = rt3 * 288u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    trellis_walk_chunk_576(chunk, m.y, lane, [&](ushort4 s0, ushort4 s1, uint xb) __attribute__((always_inline)) {
      trellis_acc4_4r_off(a0, a1, a2, a3, s0, x_base, o0, o1, o2, o3, exp_cb128k, xb);
      trellis_acc4_4r_off(a0, a1, a2, a3, s1, x_base, o0, o1, o2, o3, exp_cb128k, xb + 4u);
    });
    red4[sg][lane] = float4((a0.x + a0.y) + (a0.z + a0.w), (a1.x + a1.y) + (a1.z + a1.w),
                            (a2.x + a2.y) + (a2.z + a2.w), (a3.x + a3.y) + (a3.z + a3.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      uint col = tg.x * 32u + lane;
      float4 sum = (red4[0][lane] + red4[1][lane]) *
                   (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
      expert_out[ulong(route_rows[rt0]) * 2304ul + ulong(col)] = bfloat(sum.x);
      expert_out[ulong(route_rows[rt1]) * 2304ul + ulong(col)] = bfloat(sum.y);
      expert_out[ulong(route_rows[rt2]) * 2304ul + ulong(col)] = bfloat(sum.z);
      if (live >= 4u) expert_out[ulong(route_rows[rt3]) * 2304ul + ulong(col)] = bfloat(sum.w);
    }
  }
}

