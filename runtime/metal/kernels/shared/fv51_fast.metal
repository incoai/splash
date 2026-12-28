// Winning FV51 rotation and M=1 routing kernels for Neutrino-2 on Apple Silicon:
//   - Single-read multi-block SwiGLU+R51 and R51-2304/3072 rotations (8x-9x less traffic)
//   - Fused M=1 R51 + router + top-k (-48 dispatches per token)

#include <metal_stdlib>
using namespace metal;

#include "metal/abi/Fv51.h"
#include "metal/kernels/common/softcapped_swiglu.h"
#include "metal/kernels/common/split_reduce.h"

namespace {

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

__attribute__((always_inline)) inline void r51_2304_all9(const device bfloat *xr, const device float *signs,
                                                         const device float *q9, device half *dst, uint tid, uint sg,
                                                         uint lane, threadgroup float *sh_q9,
                                                         threadgroup float (&buf)[2][8][32]) {
  if (tid < 81u) sh_q9[tid] = q9[tid];
  float v[9];
#pragma unroll
  for (uint j = 0u; j < 9u; ++j) {
    const uint idx = j * 256u + tid;
    v[j] = signs[idx] * float(xr[idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint blk = 0u; blk < 9u; ++blk) {
    float acc = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) acc = fma(sh_q9[blk * 9u + j], v[j], acc);
    dst[blk * 256u + tid] = half(clamp(fwht256_tg(acc, sg, lane, buf[blk & 1u]), -65504.0f, 65504.0f));
  }
}

} // namespace

// Single-read multi-block SwiGLU + R51 rotation (routes >= 32).
kernel void fv51_moe_swiglu_r51_v2(const device float *gu_in [[buffer(0)]],
                                   const device float *dn_signs [[buffer(1)]],
                                   const device float *dn_q9 [[buffer(2)]],
                                   device half *dn_rot [[buffer(3)]],
                                   constant Fv51MoeParams &p [[buffer(4)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint route [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  if (route >= p.rows * p.routes_per_row) return;
  threadgroup float sh_q9[81];
  threadgroup float buf[2][4][32];
  if (tid < 81u) sh_q9[tid] = dn_q9[tid];
  const device float *gr = gu_in + ulong(route) * 2304ul;
  float act[9];
#pragma unroll
  for (uint j = 0u; j < 9u; ++j) {
    const uint idx = j * 128u + tid;
    act[j] = dn_signs[idx] * SoftcappedSwiglu<4, 25>::value(gr[idx + 1152u], gr[idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint blk = 0u; blk < 9u; ++blk) {
    float acc = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) acc = fma(sh_q9[blk * 9u + j], act[j], acc);
    dn_rot[ulong(route) * 1152ul + blk * 128u + tid] =
        half(clamp(fwht128_tg(acc, sg, lane, buf[blk & 1u]), -65504.0f, 65504.0f));
  }
}

kernel void fv51_r51_qkv_2304_v2(const device bfloat *x0 [[buffer(0)]],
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
  const uint row = tg.y;
  if (row >= p.rows) return;
  const bool do1 = (p.width & 1u) != 0u;
  const bool do2 = (p.width & 2u) != 0u;
  const uint num_slots = 1u + (do1 ? 1u : 0u) + (do2 ? 1u : 0u);
  if (tg.x < num_slots) {
    const device bfloat *src = (tg.x == 0u) ? x0 : ((tg.x == 1u && do1) ? x1 : x2);
    const uint dst_slot = (tg.x == 0u) ? 0u : ((tg.x == 1u && do1) ? 1u : 2u);
    threadgroup float sh_q9[81];
    threadgroup float buf[2][8][32];
    r51_2304_all9(src + ulong(row) * 2304ul, signs, q9,
                  x_rot + ulong(dst_slot * p.rows + row) * 2304ul, tid, sg, lane, sh_q9, buf);
    return;
  }

  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(x0 + ulong(row) * 2304ul);
  const uint eora_end = num_slots + (p.has_eora ? 32u : 0u);
  if (tg.x < eora_end) {
    const uint r = tg.x - num_slots;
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

  const uint h = tg.x - eora_end;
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

kernel void fv51_moe_r51_and_router_v2(const device bfloat *x [[buffer(0)]],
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
  const uint row = tg.y;
  if (row >= p.rows) return;
  const device bfloat *xr = x + ulong(row) * 2304ul;
  if (tg.x == 0u) {
    threadgroup float sh_q9[81];
    threadgroup float buf[2][8][32];
    r51_2304_all9(xr, signs, q9, x_rot + ulong(row) * 2304ul, tid, sg, lane, sh_q9, buf);
    return;
  }
  const uint expert = (tg.x - 1u) * 8u + sg;
  const device bfloat4 *wr4 = reinterpret_cast<const device bfloat4 *>(router_w + ulong(expert) * 2304ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) acc4 = fma(float4(wr4[k]), float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  if (lane == 0u) scores[ulong(row) * 128ul + ulong(expert)] = acc;
}

kernel void fv51_r51_3072_v2(const device bfloat *x [[buffer(0)]],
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
  const uint row = tg.y;
  if (row >= p.rows) return;
  const device bfloat *xr = x + ulong(row) * 3072ul;
  if (tg.x < 3u) {
    const uint g_out = tg.x;
    const float q0 = q3[g_out * 3u + 0u];
    const float q1 = q3[g_out * 3u + 1u];
    const float q2 = q3[g_out * 3u + 2u];
    float w[8];
#pragma unroll
    for (uint h = 0u; h < 8u; ++h) {
      const uint i0 = (0u * 8u + h) * 128u + tid;
      const uint i1 = (1u * 8u + h) * 128u + tid;
      const uint i2 = (2u * 8u + h) * 128u + tid;
      w[h] = fma(q0, float(xr[i0]) * signs[i0],
                 fma(q1, float(xr[i1]) * signs[i1], q2 * float(xr[i2]) * signs[i2]));
    }
    // Exact 8-point FWHT in registers (matches (-1)^popcount(h_out & h) * kInvSqrt8).
    float a0 = w[0] + w[1], a1 = w[0] - w[1], a2 = w[2] + w[3], a3 = w[2] - w[3];
    float a4 = w[4] + w[5], a5 = w[4] - w[5], a6 = w[6] + w[7], a7 = w[6] - w[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    w[0] = (b0 + b4) * kInvSqrt8; w[1] = (b1 + b5) * kInvSqrt8;
    w[2] = (b2 + b6) * kInvSqrt8; w[3] = (b3 + b7) * kInvSqrt8;
    w[4] = (b0 - b4) * kInvSqrt8; w[5] = (b1 - b5) * kInvSqrt8;
    w[6] = (b2 - b6) * kInvSqrt8; w[7] = (b3 - b7) * kInvSqrt8;

    threadgroup float buf[2][4][32];
#pragma unroll
    for (uint h_out = 0u; h_out < 8u; ++h_out) {
      const float out_v = fwht128_tg(w[h_out], sg, lane, buf[h_out & 1u]);
      x_rot[ulong(row) * 3072ul + (g_out * 8u + h_out) * 128u + tid] =
          half(clamp(out_v, -65504.0f, 65504.0f));
    }
    return;
  }

  const uint r = tg.x - 3u;
  const device half4 *br4 = reinterpret_cast<const device half4 *>(eora_b + ulong(r) * 3072ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < 768u; k += 128u) acc4 = fma(float4(br4[k]), float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  threadgroup float red[4];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) eora_t[ulong(row) * 32ul + ulong(r)] = red[0] + red[1] + red[2] + red[3];
}

// Fused M=1 R51 + router logits + top-8 selection via coherent device arrival barrier.
kernel void fv51_moe_r51_router_topk_m1(const device bfloat *x [[buffer(0)]],
                                        const device float *signs [[buffer(1)]],
                                        const device float *q9 [[buffer(2)]],
                                        device half *x_rot [[buffer(3)]],
                                        const device bfloat *router_w [[buffer(4)]],
                                        device coherent(device) float *scores [[buffer(5)]],
                                        const device float *bias [[buffer(6)]],
                                        device uint *selected [[buffer(7)]],
                                        device float *routing_weights [[buffer(8)]],
                                        device uint *route_rows [[buffer(9)]],
                                        device atomic_uint *counter [[buffer(10)]],
                                        constant Fv51R51Params &p [[buffer(11)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  (void)p;
  if (tg < 9u) {
    threadgroup float buf[8][32];
    float acc = 0.0f;
    for (uint j = 0u; j < 9u; ++j) {
      const uint idx = j * 256u + tid;
      acc = fma(q9[tg * 9u + j], signs[idx] * float(x[idx]), acc);
    }
    x_rot[tg * 256u + tid] = half(clamp(fwht256_tg(acc, sg, lane, buf), -65504.0f, 65504.0f));
    return;
  }

  const uint expert = (tg - 9u) * 8u + sg;
  const device bfloat4 *wr4 = reinterpret_cast<const device bfloat4 *>(router_w + ulong(expert) * 2304ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(x);
  float4 acc4 = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) acc4 = fma(float4(wr4[k]), float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  if (lane == 0u) scores[expert] = acc;

  threadgroup uint arrival;
  if (!split_arrive_last(counter, 16u, tid, &arrival)) return;

  threadgroup float sh_ranked[128];
  threadgroup float sh_sig[128];
  if (tid < 128u) {
    const float logit = scores[tid];
    const float sig = splash_sigmoid(logit);
    sh_sig[tid] = sig;
    sh_ranked[tid] = sig + bias[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float ls[4];
    for (uint s = 0u; s < 4u; ++s) ls[s] = sh_ranked[lane + s * 32u];
    threadgroup float ordered[8];
    for (uint rank = 0u; rank < 8u; ++rank) {
      float best = -INFINITY;
      uint best_s = 0u;
      for (uint s = 0u; s < 4u; ++s) {
        if (ls[s] > best) { best = ls[s]; best_s = s; }
      }
      const float row_best = simd_max(best);
      const uint cand = (best == row_best) ? (lane + best_s * 32u) : 0xFFFFFFFFu;
      uint winner = simd_min(cand);
      if (winner >= 128u) winner = rank;
      if (cand == winner) ls[best_s] = -INFINITY;
      if (lane == 0u) {
        ordered[rank] = sh_sig[winner];
        selected[rank] = winner;
        route_rows[rank] = rank;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8u) {
      const float denom = ordered[0] + ordered[1] + ordered[2] + ordered[3] +
                          ordered[4] + ordered[5] + ordered[6] + ordered[7];
      routing_weights[lane] = (ordered[lane] / (denom + 1e-20f)) * 8.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  split_release(counter, tid);
}
