// DiT W8A8 GEMMs (MPP matmul2d i8 x i8 -> i32, one 64 x 128 tile per threadgroup) with fused epilogues. The
// destination stays a cooperative tensor; lanes hold runs of 4 consecutive columns of one row (checked at run time),
// which are dequantized and stored as one 8-byte write.
//   dit_qkv            dequant -> bf16 -> per-head RMS QK-norm -> 3D RoPE (96 of 128 dims) -> fp16 head-major
//                      Q, K, V [H][Spad][128] (a 128-wide tile is one head of q, k or v); also the pre-norm q / k
//                      (bf16-rounded linear output, stored fp16) of text and inner video rows for the linear branch;
//                      FastH3: a fourth part, the VSA compression gate, stored fp16 row-major [M][ldg]
//   dit_gated_residual X[row] += gate[mod[row]] * dequant(acc), bf16 in place (out, to_out_linear, fc2)
//   dit_fc1_swiglu     two matmuls per tile (gate rows [n0, n0 + 128), value rows [F + n0, ...)), h = silu(g) * v,
//                      bf16 h; barrier before the K loop and tile swizzle 4
// Each has a _lora_post variant (dit_qkv_lora_post, dit_gated_residual_lora_post, dit_fc1_swiglu_lora_post): the
// runtime LoRA's up-projection T B^T (common/lora.h), computed after the K loop, element i of its destination added to
// element i of the GEMM's dequantized output before the epilogue; the plain kernels are the same templates without it.
// dit_fc1_swiglu_lora_run computes fc1 + SwiGLU with a LoRA as one matmul over gate / value interleaved weight rows.
// The 16-bit family (a step on the original bf16 weights): the gated residual and fc1 + SwiGLU on bf16 x and W
// (bf16 x bf16 -> fp32, no row or column scales), the same templates by their operands' element E:
//   dit16_gated_residual(_lora), dit16_fc1_swiglu(_lora)   at 64 x 128 x 4, and _32x128x4 instances
// Their q / k / v GEMM is the QKFIX path's (dit/qkfix.metal dit16_qkv).
#include "metal/abi/video/ImageDitABI.h"
#include "metal/abi/video/LinearABI.h"
#include "metal/kernels/video/common/lora.h"
#include "metal/kernels/video/common/quant.h"

using namespace h3;

// ---------------------------------------------------------------------------------------------------- QKV
template <bool LORA, int TM, int TN, class C, class CL>
inline void qkv_epi(thread C &c, int m0, int n0, device const float *sa, device const float *sw,
                    device const bfloat *qnw, device const bfloat *knw, device const bfloat *rope, device half *Qh,
                    device half *Kh, device half *Vh, device half *Rq, device half *Rk, device half *G,
                    constant QkvParams &p, threadgroup bfloat *tile, ushort sg, ushort lane, ushort nsg, thread CL &cl,
                    bool lora) {
  const ushort cap = c.get_capacity();
  // Pass 1: dequant -> bf16 (the linear's output dtype) into threadgroup memory [TM][128].
  const int head = n0 / 128, hq = head / p.H, part = p.part0 + hq, hh = head - hq * p.H;
#pragma unroll
  for (ushort i0 = 0; i0 < cap; i0 += 4) {
    bool run4 = (cap % 4 == 0) && c.is_valid_element(i0) && c.is_valid_element(i0 + 3);
    int r = 0, cc = 0;
    if (run4) {
      auto a0 = c.get_multidimensional_index(i0);
      auto a3 = c.get_multidimensional_index(i0 + 3);
      r = a0[1];
      cc = a0[0];
      run4 = a3[1] == a0[1] && a3[0] == a0[0] + 3 && (cc & 3) == 0;
    }
    if (run4) {
      int row = m0 + r;
      float4 v = float4(float(c[i0]), float(c[i0 + 1]), float(c[i0 + 2]), float(c[i0 + 3]));
      if (row < p.M) v *= sa[row] * *(device const float4 *)(sw + n0 + cc);
      if constexpr (LORA)
        if (lora) v += float4(cl[i0], cl[i0 + 1], cl[i0 + 2], cl[i0 + 3]);
      *(threadgroup vec<bfloat, 4> *)(tile + r * 128 + cc) = vec<bfloat, 4>(v);
    } else {
      for (ushort i = i0; i < i0 + 4 && i < cap; ++i) {
        if (!c.is_valid_element(i)) continue;
        auto idx = c.get_multidimensional_index(i);
        int row = m0 + idx[1];
        float y = row < p.M ? float(c[i]) * sa[row] * sw[n0 + idx[0]] : 0.0f;
        if constexpr (LORA)
          if (lora && row < p.M) y += float(cl[i]);
        tile[idx[1] * 128 + idx[0]] = bfloat(y);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Pass 2: one simdgroup per row, lane holds dims 4 lane .. 4 lane + 3:
  //   q/k: y = bf16(x * rsqrt(mean(x^2) + eps) * w)   (norm rounded before RoPE)
  //        d < 48      : y[d] cos[d]    - y[d+48] sin[d]
  //        48 <= d < 96: y[d] cos[d-48] + y[d-48] sin[d-48]   (neox rotate_half on 96 dims)
  //        d >= 96     : pass through
  //   v  : copy.
  //   gate (part 3): copy to G [M][ldg] (row-major, head hh at column 128 hh).
  if (part == 3) {
    for (int r = sg; r < TM; r += nsg) {
      const int row = m0 + r;
      if (row >= p.M) break;
      const float4 y = float4(*(threadgroup vec<bfloat, 4> *)(tile + r * 128 + 4 * lane));
      *(device vec<half, 4> *)(G + ulong(p.row0 + row) * p.ldg + hh * 128 + 4 * lane) =
          vec<half, 4>(clamp(y, -65504.0f, 65504.0f));
    }
    return;
  }
  device half *dstb = part == 0 ? Qh : (part == 1 ? Kh : Vh);
  device half *rawb = part == 0 ? Rq : Rk;
  device const bfloat *nw = part == 0 ? qnw : knw;
  const float4 w4 = part < 2 ? ld4(nw + 4 * lane) : float4(1.0f);
  const bool raw = (p.flags & 1) && part < 2;
  for (int r = sg; r < TM; r += nsg) {
    int row = m0 + r;
    if (row >= p.M) break;
    float4 y = float4(*(threadgroup vec<bfloat, 4> *)(tile + r * 128 + 4 * lane));
    const int grow = p.row0 + row;
    device half *dst = dstb + (ulong(hh) * p.Spad + grow) * 128 + 4 * lane;
    if (raw) {
      int rr = grow;
      bool keep = true;
      if (p.flags & 2) {
        keep = grow < p.rtext || (grow >= p.rv0 && grow < p.rv1);
        rr = grow < p.rtext ? grow : p.rtext + (grow - p.rv0);
      }
      if (keep) {
        *(device vec<half, 4> *)(rawb + (ulong(hh) * p.rspad + rr) * 128 + 4 * lane) =
            vec<half, 4>(clamp(y, -65504.0f, 65504.0f));
      }
    }
    if (part < 2) {
      float ss = simd_sum(dot(y, y));
      y = float4(vec<bfloat, 4>(y * rsqrt(ss / 128.0f + p.eps) * w4));
      float4 up = simd_shuffle_down(y, ushort(12)), dn = simd_shuffle_up(y, ushort(12));
      if (lane < 24) {
        int jj = lane < 12 ? 4 * lane : 4 * lane - 48;
        device const bfloat *rr = rope + ulong(row) * 96;
        float4 cs = ld4(rr + jj), sn = ld4(rr + 48 + jj);
        y = lane < 12 ? y * cs - up * sn : y * cs + dn * sn;
      }
    }
    *(device vec<half, 4> *)dst = vec<half, 4>(y);
  }
}

// The GEMM tile, then its epilogue. POST: the LoRA's up-projection tile computed after the K loop (la), not before.
template <bool LORA, bool POST, int TM, int TN, int NSG, class Op, class TA, class TB, class CL>
inline void qkv_tile(thread Op &op, thread TA &a, thread TB &b, int m0, int n0, device const float *sa,
                     device const float *sw, device const bfloat *qnw, device const bfloat *knw,
                     device const bfloat *rope, device half *Qh, device half *Kh, device half *Vh, device half *Rq,
                     device half *Rk, device half *G, constant QkvParams &p, threadgroup bfloat *tile, ushort sg,
                     ushort lane, ushort nsg, thread CL &cl, bool lora, LoraArgs la) {
  auto c = op.template get_destination_cooperative_tensor<TA, TB, int>();
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i)
    if (c.is_valid_element(i)) c[i] = 0;
  op.run(a, b, c);
  if constexpr (POST) {
    if (lora) {
      auto cp = lora_up<TM, TN, NSG>(la.LT, la.LB, la.lp, m0, la.col0, la.brow);
      qkv_epi<true, TM, TN>(c, m0, n0, sa, sw, qnw, knw, rope, Qh, Kh, Vh, Rq, Rk, G, p, tile, sg, lane, nsg, cp, true);
    } else {
      int none = 0;
      qkv_epi<false, TM, TN>(c, m0, n0, sa, sw, qnw, knw, rope, Qh, Kh, Vh, Rq, Rk, G, p, tile, sg, lane, nsg, none,
                             false);
    }
  } else {
    qkv_epi<LORA, TM, TN>(c, m0, n0, sa, sw, qnw, knw, rope, Qh, Kh, Vh, Rq, Rk, G, p, tile, sg, lane, nsg, cl, lora);
  }
}

template <bool LORA, int TM, int TN, int NSG, class CL, bool POST = false>
inline void qkv_kernel(device int8_t *A, device int8_t *W, device const float *sa, device const float *sw,
                       device const bfloat *rope, device const bfloat *qnw, device const bfloat *knw, device half *Qh,
                       device half *Kh, device half *Vh, device half *Rq, device half *Rk, constant QkvParams &p,
                       device half *G, uint2 tg, ushort sg, ushort lane, threadgroup bfloat *tile, thread CL &cl,
                       bool lora, LoraArgs la = {}) {
  auto tA = mk<int8_t>(A, p.K, p.M);
  auto tW = mk<int8_t>(W, p.K, p.N);
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  int m0 = tg.y * TM, n0 = int(tg.x) * TN;
  if (m0 + TM <= p.M && n0 + TN <= p.N) {
    auto a = tA.template slice<dynamic_extent, TM>(0, m0);
    auto b = tW.template slice<dynamic_extent, TN>(0, n0);
    qkv_tile<LORA, POST, TM, TN, NSG>(op, a, b, m0, n0, sa, sw, qnw, knw, rope, Qh, Kh, Vh, Rq, Rk, G, p, tile, sg,
                                      lane, NSG, cl, lora, la);
  } else {
    auto a = tA.slice(0, m0);
    auto b = tW.slice(0, n0);
    qkv_tile<LORA, POST, TM, TN, NSG>(op, a, b, m0, n0, sa, sw, qnw, knw, rope, Qh, Kh, Vh, Rq, Rk, G, p, tile, sg,
                                      lane, NSG, cl, lora, la);
  }
}

template <int TM, int TN, int NSG>
kernel void dit_qkv(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]], device const float *sa [[buffer(2)]],
                    device const float *sw [[buffer(3)]], device const bfloat *rope [[buffer(4)]],
                    device const bfloat *qnw [[buffer(5)]], device const bfloat *knw [[buffer(6)]],
                    device half *Qh [[buffer(7)]], device half *Kh [[buffer(8)]], device half *Vh [[buffer(9)]],
                    device half *Rq [[buffer(10)]], device half *Rk [[buffer(11)]],
                    constant QkvParams &p [[buffer(12)]], device half *G [[buffer(13)]],
                    uint2 tg0 [[threadgroup_position_in_grid]],
                    uint2 ng [[threadgroups_per_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  threadgroup bfloat tile[TM * 128];
  int none = 0;
  qkv_kernel<false, TM, TN, NSG>(A, W, sa, sw, rope, qnw, knw, Qh, Kh, Vh, Rq, Rk, p, G, tg, sg, lane, tile, none,
                                 false);
}
template [[host_name("dit_qkv")]] [[kernel]] void dit_qkv<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG>(
    device int8_t *, device int8_t *, device const float *, device const float *, device const bfloat *,
    device const bfloat *, device const bfloat *, device half *, device half *, device half *, device half *,
    device half *, constant QkvParams &, device half *, uint2, uint2, ushort, ushort);

// LT fp16 [Mpad][ldt] (T = scale A x, segments q | k | v), LB bf16 [N][128]: q / k / v tiles (part < nsegs) add
// T[:, part 128 ..] LB[n0 ..]^T; the VSA gate's (part 3) add nothing.
// The LoRA tile is computed after the K loop (its accumulators not live through it).
template <int TM, int TN, int NSG>
kernel void dit_qkv_lora_post(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                              device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                              device const bfloat *rope [[buffer(4)]], device const bfloat *qnw [[buffer(5)]],
                              device const bfloat *knw [[buffer(6)]], device half *Qh [[buffer(7)]],
                              device half *Kh [[buffer(8)]], device half *Vh [[buffer(9)]],
                              device half *Rq [[buffer(10)]], device half *Rk [[buffer(11)]],
                              constant QkvParams &p [[buffer(12)]], device half *G [[buffer(13)]],
                              device const half *LT [[buffer(14)]], device const bfloat *LB [[buffer(15)]],
                              constant LoraUpParams &lp [[buffer(16)]], uint2 tg0 [[threadgroup_position_in_grid]],
                              uint2 ng [[threadgroups_per_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  threadgroup bfloat tile[TM * 128];
  const int n0 = int(tg.x) * TN, part = p.part0 + n0 / 128 / p.H;
  int none = 0;
  qkv_kernel<true, TM, TN, NSG, int, true>(A, W, sa, sw, rope, qnw, knw, Qh, Kh, Vh, Rq, Rk, p, G, tg, sg, lane, tile,
                                           none, part < lp.nsegs, LoraArgs{LT, LB, lp, part * H3_LORA_RANK, n0});
}
template [[host_name("dit_qkv_lora_post")]] [[kernel]] void dit_qkv_lora_post<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG>(
    device int8_t *, device int8_t *, device const float *, device const float *, device const bfloat *,
    device const bfloat *, device const bfloat *, device half *, device half *, device half *, device half *,
    device half *, constant QkvParams &, device half *, device const half *, device const bfloat *,
    constant LoraUpParams &, uint2, uint2, ushort, ushort);

// ---------------------------------------------------------------------------------------------------- gated residual
template <bool LORA, class E, int TM, int TN, class C, class CL>
inline void gated_residual_epi(thread C &c, int m0, int n0, device const float *sa, device const float *sw,
                               device bfloat *Y, device const uchar *mod, device const bfloat *ada,
                               constant GatedResidualParams &p, thread CL &cl) {
  const ushort cap = c.get_capacity();
  auto deq = [&](ushort i, int row, int col) {
    float v = float(c[i]);
    if constexpr ((gemm_element<E>::quantized != 0)) v *= sa[row] * sw[col];
    if constexpr (LORA) v += float(cl[i]);
    return v;
  };
  // out = residual + gate[mod[row]][col] * dequant(acc); residual and out are the same buffer
#pragma unroll
  for (ushort i0 = 0; i0 < cap; i0 += 4) {
    bool run4 = (cap % 4 == 0) && c.is_valid_element(i0) && c.is_valid_element(i0 + 3);
    int row = 0, col = 0;
    if (run4) {
      auto a0 = c.get_multidimensional_index(i0);
      auto a3 = c.get_multidimensional_index(i0 + 3);
      row = m0 + a0[1];
      col = n0 + a0[0];
      run4 = a3[1] == a0[1] && a3[0] == a0[0] + 3 && row < p.M && col + 3 < p.N && (col & 3) == 0 && (p.ldo & 3) == 0;
    }
    if (run4) {
      float4 v = float4(float(c[i0]), float(c[i0 + 1]), float(c[i0 + 2]), float(c[i0 + 3]));
      if constexpr ((gemm_element<E>::quantized != 0)) v *= sa[row] * *(device const float4 *)(sw + col);
      if constexpr (LORA) v += float4(cl[i0], cl[i0 + 1], cl[i0 + 2], cl[i0 + 3]);
      device const bfloat *g = ada + int(mod[row]) * p.ada_stride + p.gate_off;
      device bfloat *y = Y + ulong(row) * p.ldo + col;
      float4 r = ld4(y) + ld4(g + col) * v;
      *(device vec<bfloat, 4> *)y = vec<bfloat, 4>(r);
    } else {
      for (ushort i = i0; i < i0 + 4 && i < cap; ++i) {
        if (!c.is_valid_element(i)) continue;
        auto idx = c.get_multidimensional_index(i);
        int r = m0 + idx[1], cc = n0 + idx[0];
        if (r >= p.M || cc >= p.N) continue;
        float v = deq(i, r, cc);
        device const bfloat *g = ada + int(mod[r]) * p.ada_stride + p.gate_off;
        device bfloat *y = Y + ulong(r) * p.ldo + cc;
        *y = bfloat(float(*y) + float(g[cc]) * v);
      }
    }
  }
}

// The GEMM tile, then its epilogue; POST: the LoRA tile after the K loop.
template <bool LORA, bool POST, class E, int TM, int TN, int NSG, class Op, class TA, class TB, class CL>
inline void gated_residual_tile(thread Op &op, thread TA &a, thread TB &b, int m0, int n0, device const float *sa,
                                device const float *sw, device bfloat *Y, device const uchar *mod,
                                device const bfloat *ada, constant GatedResidualParams &p, thread CL &cl,
                                LoraArgs la) {
  using Acc = typename gemm_element<E>::acc;
  auto c = op.template get_destination_cooperative_tensor<TA, TB, Acc>();
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i)
    if (c.is_valid_element(i)) c[i] = Acc(0);
  op.run(a, b, c);
  if constexpr (POST) {
    auto cp = lora_up<TM, TN, NSG>(la.LT, la.LB, la.lp, m0, la.col0, la.brow);
    gated_residual_epi<true, E, TM, TN>(c, m0, n0, sa, sw, Y, mod, ada, p, cp);
  } else {
    gated_residual_epi<LORA, E, TM, TN>(c, m0, n0, sa, sw, Y, mod, ada, p, cl);
  }
}

template <bool LORA, int TM, int TN, int NSG, class CL, bool POST = false, class E = int8_t>
inline void gated_residual_kernel(device E *A, device E *W, device const float *sa, device const float *sw,
                                  device bfloat *Y, device const uchar *mod, device const bfloat *ada,
                                  constant GatedResidualParams &p, uint2 tg, thread CL &cl, LoraArgs la = {}) {
  auto tA = mk<E>(A, p.K, p.M);
  auto tW = mk<E>(W, p.K, p.N);
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  int m0 = tg.y * TM, n0 = tg.x * TN;
  if (m0 + TM <= p.M && n0 + TN <= p.N) {
    auto a = tA.template slice<dynamic_extent, TM>(0, m0);
    auto b = tW.template slice<dynamic_extent, TN>(0, n0);
    gated_residual_tile<LORA, POST, E, TM, TN, NSG>(op, a, b, m0, n0, sa, sw, Y, mod, ada, p, cl, la);
  } else {
    auto a = tA.slice(0, m0);
    auto b = tW.slice(0, n0);
    gated_residual_tile<LORA, POST, E, TM, TN, NSG>(op, a, b, m0, n0, sa, sw, Y, mod, ada, p, cl, la);
  }
}

template <int TM, int TN, int NSG>
kernel void dit_gated_residual(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                               device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                               device bfloat *Y [[buffer(4)]], device const uchar *mod [[buffer(5)]],
                               device const bfloat *ada [[buffer(6)]], constant GatedResidualParams &p [[buffer(7)]],
                               uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  int none = 0;
  gated_residual_kernel<false, TM, TN, NSG>(A, W, sa, sw, Y, mod, ada, p, tg, none);
}
template [[host_name("dit_gated_residual")]] [[kernel]] void
dit_gated_residual<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG>(device int8_t *, device int8_t *, device const float *,
                                                              device const float *, device bfloat *,
                                                              device const uchar *, device const bfloat *,
                                                              constant GatedResidualParams &, uint2, uint2);

// LT fp16 [Mpad][ldt] (T = scale A x), LB bf16 [N][128]: X[row] += gate (dequant(acc) + T LB^T).
template <int TM, int TN, int NSG>
kernel void dit_gated_residual_lora_post(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                                         device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                                         device bfloat *Y [[buffer(4)]], device const uchar *mod [[buffer(5)]],
                                         device const bfloat *ada [[buffer(6)]],
                                         constant GatedResidualParams &p [[buffer(7)]],
                                         device const half *LT [[buffer(8)]], device const bfloat *LB [[buffer(9)]],
                                         constant LoraUpParams &lp [[buffer(10)]],
                                         uint2 tg0 [[threadgroup_position_in_grid]],
                                         uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  int none = 0;
  gated_residual_kernel<true, TM, TN, NSG, int, true>(A, W, sa, sw, Y, mod, ada, p, tg, none,
                                                      LoraArgs{LT, LB, lp, 0, int(tg.x) * TN});
}
template [[host_name("dit_gated_residual_lora_post")]] [[kernel]] void
dit_gated_residual_lora_post<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG>(device int8_t *, device int8_t *,
                                                                        device const float *, device const float *,
                                                                        device bfloat *, device const uchar *,
                                                                        device const bfloat *,
                                                                        constant GatedResidualParams &,
                                                                        device const half *, device const bfloat *,
                                                                        constant LoraUpParams &, uint2, uint2);

// The 16-bit gated residual: A bf16 [M][K] (the producer's x, the SwiGLU output h or the branch readout as they
// are), W bf16 [N][K]; X[row] += gate (A W^T), with the LoRA's T LB^T added before the gate. Bindings as the int8
// kernels', without the scales (2, 3).
template <int TM, int TN, int NSG>
kernel void dit16_gated_residual(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]],
                                 device bfloat *Y [[buffer(4)]], device const uchar *mod [[buffer(5)]],
                                 device const bfloat *ada [[buffer(6)]], constant GatedResidualParams &p [[buffer(7)]],
                                 uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  int none = 0;
  device const float *unused = (device const float *)ada;
  gated_residual_kernel<false, TM, TN, NSG, int, false, bfloat>(A, W, unused, unused, Y, mod, ada, p, tg, none);
}
template <int TM, int TN, int NSG>
kernel void dit16_gated_residual_lora(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]],
                                      device bfloat *Y [[buffer(4)]], device const uchar *mod [[buffer(5)]],
                                      device const bfloat *ada [[buffer(6)]],
                                      constant GatedResidualParams &p [[buffer(7)]],
                                      device const half *LT [[buffer(8)]], device const bfloat *LB [[buffer(9)]],
                                      constant LoraUpParams &lp [[buffer(10)]],
                                      uint2 tg0 [[threadgroup_position_in_grid]],
                                      uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  int none = 0;
  device const float *unused = (device const float *)ada;
  gated_residual_kernel<true, TM, TN, NSG, int, true, bfloat>(A, W, unused, unused, Y, mod, ada, p, tg, none,
                                                              LoraArgs{LT, LB, lp, 0, int(tg.x) * TN});
}
#define RESIDUAL16_ARGS                                                                                            \
  device bfloat *, device bfloat *, device bfloat *, device const uchar *, device const bfloat *,                 \
      constant GatedResidualParams &, uint2, uint2
#define RESIDUAL16_LORA_ARGS                                                                                       \
  device bfloat *, device bfloat *, device bfloat *, device const uchar *, device const bfloat *,                 \
      constant GatedResidualParams &, device const half *, device const bfloat *, constant LoraUpParams &, uint2,  \
      uint2
template [[host_name("dit16_gated_residual")]] [[kernel]] void
dit16_gated_residual<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG>(RESIDUAL16_ARGS);
template [[host_name("dit16_gated_residual_32x128x4")]] [[kernel]] void
dit16_gated_residual<32, H3_LINEAR_TN, 4>(RESIDUAL16_ARGS);
template [[host_name("dit16_gated_residual_lora")]] [[kernel]] void
dit16_gated_residual_lora<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG>(RESIDUAL16_LORA_ARGS);
template [[host_name("dit16_gated_residual_lora_32x128x4")]] [[kernel]] void
dit16_gated_residual_lora<32, H3_LINEAR_TN, 4>(RESIDUAL16_LORA_ARGS);

// ---------------------------------------------------------------------------------------------------- fc1 + SwiGLU
// A threadgroup owns TM rows x TNH hidden channels: two matmuls with the same descriptor, element i of both
// destinations has the same (row, col), so silu(g) * v is thread-local.
template <bool LORA, class E, int TM, class Op, class TA, class TB, class CL>
inline void swiglu_tile(thread Op &op, thread TA &a, thread TB &bg, thread TB &bv, int m0, int n0,
                        device const float *sa, device const float *sw, device bfloat *Hb, constant SwiGluParams &p,
                        thread CL &clg, thread CL &clv) {
  using Acc = typename gemm_element<E>::acc;
  auto cg = op.template get_destination_cooperative_tensor<TA, TB, Acc>();
  auto cv = op.template get_destination_cooperative_tensor<TA, TB, Acc>();
#pragma unroll
  for (ushort i = 0; i < cg.get_capacity(); ++i)
    if (cg.is_valid_element(i)) { cg[i] = Acc(0); cv[i] = Acc(0); }
  op.run(a, bg, cg);
  op.run(a, bv, cv);
  auto scalar = [&](ushort i) {
    if (!cg.is_valid_element(i)) return;
    auto idx = cg.get_multidimensional_index(i);
    int r = idx[1];
    int row = m0 + r, col = n0 + idx[0];
    float h = 0.0f;
    if (row < p.M && col < p.F) {
      float g = float(cg[i]), v = float(cv[i]);
      if constexpr ((gemm_element<E>::quantized != 0)) {
        float s = sa[row];
        g *= s * sw[col];
        v *= s * sw[p.F + col];
      }
      if constexpr (LORA) {
        g += float(clg[i]);
        v += float(clv[i]);
      }
      h = silu_mul(g, v);
      bfloat hb = bfloat(h);
      Hb[ulong(row) * p.F + col] = hb;
    }
  };
  const ushort cap = cg.get_capacity();
#pragma unroll
  for (ushort i0 = 0; i0 < cap; i0 += 4) {
    bool run4 = (cap % 4 == 0) && cg.is_valid_element(i0) && cg.is_valid_element(i0 + 3);
    int row = 0, col = 0;
    if (run4) {
      auto a0 = cg.get_multidimensional_index(i0);
      auto a3 = cg.get_multidimensional_index(i0 + 3);
      row = m0 + a0[1];
      col = n0 + a0[0];
      run4 = a3[1] == a0[1] && a3[0] == a0[0] + 3 && row < p.M && col + 3 < p.F && (col & 3) == 0 && (p.F & 3) == 0;
    }
    if (!run4) {
      for (ushort i = i0; i < i0 + 4 && i < cap; ++i) scalar(i);
      continue;
    }
    float4 g = float4(float(cg[i0]), float(cg[i0 + 1]), float(cg[i0 + 2]), float(cg[i0 + 3]));
    float4 v = float4(float(cv[i0]), float(cv[i0 + 1]), float(cv[i0 + 2]), float(cv[i0 + 3]));
    if constexpr ((gemm_element<E>::quantized != 0)) {
      float s = sa[row];
      g *= s * *(device const float4 *)(sw + col);
      v *= s * *(device const float4 *)(sw + p.F + col);
    }
    if constexpr (LORA) {
      g += float4(clg[i0], clg[i0 + 1], clg[i0 + 2], clg[i0 + 3]);
      v += float4(clv[i0], clv[i0 + 1], clv[i0 + 2], clv[i0 + 3]);
    }
    float4 h = g * v / (1.0f + precise::exp(-g));
    vec<bfloat, 4> hb = vec<bfloat, 4>(h);
    *(device vec<bfloat, 4> *)(Hb + ulong(row) * p.F + col) = hb;
  }
}

// POST: after the K loops, the gate half's LoRA tile, g = dequant + LoRA kept in cg's registers (bit-cast into the
// int32 accumulators), then the value half's, so at most one LoRA tile is live with the two accumulators.
template <class E, int TM, int NSG, class Op, class TA, class TB>
inline void swiglu_tile_post(thread Op &op, thread TA &a, thread TB &bg, thread TB &bv, int m0, int n0,
                             device const float *sa, device const float *sw, device bfloat *Hb,
                             constant SwiGluParams &p, LoraArgs la) {
  constexpr int TNH = H3_LINEAR_TN;
  using Acc = typename gemm_element<E>::acc;
  auto cg = op.template get_destination_cooperative_tensor<TA, TB, Acc>();
  auto cv = op.template get_destination_cooperative_tensor<TA, TB, Acc>();
#pragma unroll
  for (ushort i = 0; i < cg.get_capacity(); ++i)
    if (cg.is_valid_element(i)) { cg[i] = Acc(0); cv[i] = Acc(0); }
  op.run(a, bg, cg);
  op.run(a, bv, cv);
  const ushort cap = cg.get_capacity();
  {
    auto clg = lora_up<TM, TNH, NSG>(la.LT, la.LB, la.lp, m0, 0, n0);
#pragma unroll
    for (ushort i = 0; i < cap; ++i) {
      if (!cg.is_valid_element(i)) continue;
      auto idx = cg.get_multidimensional_index(i);
      const int row = m0 + idx[1], col = n0 + idx[0];
      float g = 0.0f;
      if (row < p.M && col < p.F) {
        g = float(cg[i]);
        if constexpr ((gemm_element<E>::quantized != 0)) g *= sa[row] * sw[col];
        g += float(clg[i]);
      }
      if constexpr ((gemm_element<E>::quantized != 0)) cg[i] = as_type<int>(g);
      else cg[i] = g;
    }
  }
  auto clv = lora_up<TM, TNH, NSG>(la.LT, la.LB, la.lp, m0, 0, p.F + n0);
#pragma unroll
  for (ushort i = 0; i < cap; ++i) {
    if (!cg.is_valid_element(i)) continue;
    auto idx = cg.get_multidimensional_index(i);
    const int row = m0 + idx[1], col = n0 + idx[0];
    if (row >= p.M || col >= p.F) continue;
    float g;
    if constexpr ((gemm_element<E>::quantized != 0)) g = as_type<float>(int(cg[i]));
    else g = float(cg[i]);
    float v = float(cv[i]);
    if constexpr ((gemm_element<E>::quantized != 0)) v *= sa[row] * sw[p.F + col];
    v += float(clv[i]);
    Hb[ulong(row) * p.F + col] = bfloat(g * v / (1.0f + precise::exp(-g)));
  }
}

template <int TM, int NSG, class E = int8_t>
inline void fc1_swiglu_kernel_post(device E *A, device E *W, device const float *sa, device const float *sw,
                                   device bfloat *Hb, constant SwiGluParams &p, uint2 tg, LoraArgs la) {
  constexpr int TNH = H3_LINEAR_TN;
  auto tA = mk<E>(A, p.K, p.M);
  auto tW = mk<E>(W, p.K, 2 * p.F);
  constexpr auto desc = matmul2d_descriptor(TM, TNH, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  int m0 = tg.y * TM, n0 = tg.x * TNH;
  auto bg = tW.template slice<dynamic_extent, TNH>(0, n0);
  auto bv = tW.template slice<dynamic_extent, TNH>(0, p.F + n0);
  if (m0 + TM <= p.M) {
    auto a = tA.template slice<dynamic_extent, TM>(0, m0);
    swiglu_tile_post<E, TM, NSG>(op, a, bg, bv, m0, n0, sa, sw, Hb, p, la);
  } else {
    auto a = tA.slice(0, m0);
    swiglu_tile_post<E, TM, NSG>(op, a, bg, bv, m0, n0, sa, sw, Hb, p, la);
  }
}

template <bool LORA, int TM, int TNH, int NSG, class CL, class E = int8_t>
inline void fc1_swiglu_kernel(device E *A, device E *W, device const float *sa, device const float *sw,
                              device bfloat *Hb, constant SwiGluParams &p, uint2 tg, thread CL &clg,
                              thread CL &clv) {
  auto tA = mk<E>(A, p.K, p.M);
  auto tW = mk<E>(W, p.K, 2 * p.F);
  constexpr auto desc = matmul2d_descriptor(TM, TNH, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  int m0 = tg.y * TM, n0 = tg.x * TNH;
  auto bg = tW.template slice<dynamic_extent, TNH>(0, n0);
  auto bv = tW.template slice<dynamic_extent, TNH>(0, p.F + n0);
  if (m0 + TM <= p.M) {
    auto a = tA.template slice<dynamic_extent, TM>(0, m0);
    swiglu_tile<LORA, E, TM, decltype(op), decltype(a), decltype(bg)>(op, a, bg, bv, m0, n0, sa, sw, Hb, p, clg, clv);
  } else {
    auto a = tA.slice(0, m0);
    swiglu_tile<LORA, E, TM, decltype(op), decltype(a), decltype(bg)>(op, a, bg, bv, m0, n0, sa, sw, Hb, p, clg, clv);
  }
}

template <int TM, int TNH, int NSG, int GM>
kernel void dit_fc1_swiglu(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                           device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                           device bfloat *Hb [[buffer(4)]], constant SwiGluParams &p [[buffer(5)]],
                           uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);  // simdgroups start the K loop together
  const uint2 tg = swz(tg0, ng, GM);
  int none = 0;
  fc1_swiglu_kernel<false, TM, TNH, NSG>(A, W, sa, sw, Hb, p, tg, none, none);
}
template [[host_name("dit_fc1_swiglu")]] [[kernel]] void
dit_fc1_swiglu<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG, 4>(device int8_t *, device int8_t *, device const float *,
                                                            device const float *, device bfloat *,
                                                            constant SwiGluParams &, uint2, uint2);

// LT fp16 [Mpad][ldt] (T = scale A x), LB bf16 [2F][128] rows [gate | value]: both halves add T LB^T before SwiGLU.
template <int TM, int TNH, int NSG, int GM>
kernel void dit_fc1_swiglu_lora_post(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                                     device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                                     device bfloat *Hb [[buffer(4)]], constant SwiGluParams &p [[buffer(5)]],
                                     device const half *LT [[buffer(6)]], device const bfloat *LB [[buffer(7)]],
                                     constant LoraUpParams &lp [[buffer(8)]],
                                     uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);  // simdgroups start the K loop together
  const uint2 tg = swz(tg0, ng, GM);
  fc1_swiglu_kernel_post<TM, NSG>(A, W, sa, sw, Hb, p, tg, LoraArgs{LT, LB, lp, 0, 0});
}
template [[host_name("dit_fc1_swiglu_lora_post")]] [[kernel]] void
dit_fc1_swiglu_lora_post<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG, 4>(device int8_t *, device int8_t *,
                                                                      device const float *, device const float *,
                                                                      device bfloat *, constant SwiGluParams &,
                                                                      device const half *, device const bfloat *,
                                                                      constant LoraUpParams &, uint2, uint2);

// One run: a TM x 2 TNH matmul over the W rows [2 n0, 2 n0 + 2 TNH) of W and LB laid out gate / value interleaved in
// runs of TNH (rows [2 n0, 2 n0 + TNH) the gate channels [n0, n0 + TNH), the next TNH their value channels; the video
// weight stream and Adapter::load order them so, video/model/DitWeights.hpp fc1Row), then one TM x 2 TNH LoRA tile;
// g = dequant + LoRA of a gate column goes through threadgroup memory (gt [TM][TNH]) to the value element of the same
// (row, channel). The expressions of swiglu_tile_post, integer sums: the same values. One run keeps the matmul at 64 x
// 128 while the accumulators stay those of one tile (M6, 832x480 5 s: fc1 8.23 -> 6.54 s per step against 32x128x4).
template <int TM, int TNH, int NSG, class TA, class TB>
inline void swiglu_tile_run(thread TA &a, thread TB &b, int m0, int n0, device const float *sa, device const float *sw,
                            device bfloat *Hb, constant SwiGluParams &p, threadgroup float *gt, LoraArgs la) {
  constexpr auto desc = matmul2d_descriptor(TM, 2 * TNH, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto c = op.template get_destination_cooperative_tensor<TA, TB, int>();
  const ushort cap = c.get_capacity();
#pragma unroll
  for (ushort i = 0; i < cap; ++i)
    if (c.is_valid_element(i)) c[i] = 0;
  op.run(a, b, c);
  auto cl = lora_up<TM, 2 * TNH, NSG>(la.LT, la.LB, la.lp, m0, 0, 2 * n0);
#pragma unroll
  for (ushort i = 0; i < cap; ++i) {
    if (!c.is_valid_element(i)) continue;
    auto idx = c.get_multidimensional_index(i);
    if (idx[0] >= TNH) continue;
    const int row = m0 + idx[1], col = n0 + idx[0];
    gt[idx[1] * TNH + idx[0]] = (row < p.M && col < p.F) ? float(c[i]) * sa[row] * sw[col] + float(cl[i]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < cap; ++i) {
    if (!c.is_valid_element(i)) continue;
    auto idx = c.get_multidimensional_index(i);
    if (idx[0] < TNH) continue;
    const int ch = idx[0] - TNH, row = m0 + idx[1], col = n0 + ch;
    if (row >= p.M || col >= p.F) continue;
    const float g = gt[idx[1] * TNH + ch];
    const float v = float(c[i]) * sa[row] * sw[p.F + col] + float(cl[i]);
    Hb[ulong(row) * p.F + col] = bfloat(g * v / (1.0f + precise::exp(-g)));
  }
}

// LT fp16 [Mpad][ldt] (T = scale A x); W [2F][K] and LB bf16 [2F][128] rows gate / value interleaved in runs of TNH
// (swiglu_tile_run). TNH hidden channels per tile.
template <int TM, int TNH, int NSG, int GM>
kernel void dit_fc1_swiglu_lora_run(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                                    device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                                    device bfloat *Hb [[buffer(4)]], constant SwiGluParams &p [[buffer(5)]],
                                    device const half *LT [[buffer(6)]], device const bfloat *LB [[buffer(7)]],
                                    constant LoraUpParams &lp [[buffer(8)]],
                                    uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);  // simdgroups start the K loop together
  const uint2 tg = swz(tg0, ng, GM);
  threadgroup float gt[TM * TNH];
  auto tA = mk<int8_t>(A, p.K, p.M);
  auto tW = mk<int8_t>(W, p.K, 2 * p.F);
  const int m0 = tg.y * TM, n0 = tg.x * TNH;
  auto b = tW.template slice<dynamic_extent, 2 * TNH>(0, 2 * n0);
  const LoraArgs la{LT, LB, lp, 0, 0};
  if (m0 + TM <= p.M) {
    auto a = tA.template slice<dynamic_extent, TM>(0, m0);
    swiglu_tile_run<TM, TNH, NSG>(a, b, m0, n0, sa, sw, Hb, p, gt, la);
  } else {
    auto a = tA.slice(0, m0);
    swiglu_tile_run<TM, TNH, NSG>(a, b, m0, n0, sa, sw, Hb, p, gt, la);
  }
}
template [[host_name("dit_fc1_swiglu_lora_run")]] [[kernel]] void
dit_fc1_swiglu_lora_run<H3_LINEAR_TM, H3_FC1_RUN_TN, H3_LINEAR_NSG, 4>(device int8_t *, device int8_t *,
                                                                      device const float *, device const float *,
                                                                      device bfloat *, constant SwiGluParams &,
                                                                      device const half *, device const bfloat *,
                                                                      constant LoraUpParams &, uint2, uint2);

// ---------------------------------------------------------------------------------------------------- K loops
// GEMMs in K blocks: the image DiT's own instances (metal/abi/video/ImageDitABI.h), dispatched only by the image DiT
// when its profile row names them (runtime/video/image/ImageProfile.hpp, ImageDit.mm), and the video fc2 with a LoRA
// of the M6 row (dit_fc2_lora_kloop, video/metal/DeviceProfile.hpp). The templates and instances above are unchanged.
//   image_dit_fc2_kloop         fc2: dit_gated_residual's GEMM in K blocks of BK (multiply_accumulate into the one
//                               int32 destination, exact integer sums), a threadgroup barrier before each block so the
//                               simdgroups stay together along K, then gated_residual_epi unchanged
//   dit_fc2_lora_kloop          the same with the LoRA tile after the K loop and its add before the epilogue, as
//                               dit_gated_residual_lora_post (M6, 832x480 5 s: fc2 4.25 -> 3.72 s per step against it)
//   image_dit_fc1_swiglu_kloop  fc1 + SwiGLU the same way (the gate and value products per block), then swiglu_epi,
//                               swiglu_tile's epilogue
// BK divides K (ImageDit.mm checks it at compile time). AM / BN: TM / TN for a full tile, dynamic_extent for a partial one
// (bounds-checked, as the plain kernels' dynamic slices).
// POST: the LoRA tile after the K loop.
template <int TM, int TN, int NSG, int BK, size_t AM, size_t BN, bool POST = false>
inline void gated_residual_tile_kloop(dmat<int8_t> tA, dmat<int8_t> tW, int m0, int n0, device const float *sa,
                                      device const float *sw, device bfloat *Y, device const uchar *mod,
                                      device const bfloat *ada, constant GatedResidualParams &p, LoraArgs la = {}) {
  constexpr auto desc =
      matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto a0 = tA.template slice<BK, AM>(0, m0);
  auto b0 = tW.template slice<BK, BN>(0, n0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i)
    if (c.is_valid_element(i)) c[i] = 0;
  for (int k0 = 0; k0 < p.K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_none);
    auto a = tA.template slice<BK, AM>(k0, m0);
    auto b = tW.template slice<BK, BN>(k0, n0);
    op.run(a, b, c);
  }
  if constexpr (POST) {
    auto cp = lora_up<TM, TN, NSG>(la.LT, la.LB, la.lp, m0, la.col0, la.brow);
    gated_residual_epi<true, int8_t, TM, TN>(c, m0, n0, sa, sw, Y, mod, ada, p, cp);
  } else {
    int none = 0;
    gated_residual_epi<false, int8_t, TM, TN>(c, m0, n0, sa, sw, Y, mod, ada, p, none);
  }
}

template <int TM, int TN, int NSG, int BK>
kernel void dit_gated_residual_kloop(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                                     device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                                     device bfloat *Y [[buffer(4)]], device const uchar *mod [[buffer(5)]],
                                     device const bfloat *ada [[buffer(6)]],
                                     constant GatedResidualParams &p [[buffer(7)]],
                                     uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  auto tA = mk<int8_t>(A, p.K, p.M);
  auto tW = mk<int8_t>(W, p.K, p.N);
  const int m0 = tg.y * TM, n0 = tg.x * TN;
  if (m0 + TM <= p.M && n0 + TN <= p.N)
    gated_residual_tile_kloop<TM, TN, NSG, BK, TM, TN>(tA, tW, m0, n0, sa, sw, Y, mod, ada, p);
  else
    gated_residual_tile_kloop<TM, TN, NSG, BK, dynamic_extent, dynamic_extent>(tA, tW, m0, n0, sa, sw, Y, mod, ada,
                                                                                p);
}
template [[host_name("image_dit_fc2_kloop")]] [[kernel]] void
dit_gated_residual_kloop<H3_IMAGE_FC2_TM, H3_IMAGE_FC2_TN, H3_IMAGE_FC2_NSG, H3_IMAGE_FC2_BK>(
    device int8_t *, device int8_t *, device const float *, device const float *, device bfloat *,
    device const uchar *, device const bfloat *, constant GatedResidualParams &, uint2, uint2);

// LT fp16 [Mpad][ldt] (T = scale A x), LB bf16 [N][128], as dit_gated_residual_lora_post.
template <int TM, int TN, int NSG, int BK>
kernel void dit_gated_residual_lora_post_kloop(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                                               device const float *sa [[buffer(2)]],
                                               device const float *sw [[buffer(3)]], device bfloat *Y [[buffer(4)]],
                                               device const uchar *mod [[buffer(5)]],
                                               device const bfloat *ada [[buffer(6)]],
                                               constant GatedResidualParams &p [[buffer(7)]],
                                               device const half *LT [[buffer(8)]],
                                               device const bfloat *LB [[buffer(9)]],
                                               constant LoraUpParams &lp [[buffer(10)]],
                                               uint2 tg0 [[threadgroup_position_in_grid]],
                                               uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, p.swizzle);
  auto tA = mk<int8_t>(A, p.K, p.M);
  auto tW = mk<int8_t>(W, p.K, p.N);
  const int m0 = tg.y * TM, n0 = tg.x * TN;
  const LoraArgs la{LT, LB, lp, 0, n0};
  if (m0 + TM <= p.M && n0 + TN <= p.N)
    gated_residual_tile_kloop<TM, TN, NSG, BK, TM, TN, true>(tA, tW, m0, n0, sa, sw, Y, mod, ada, p, la);
  else
    gated_residual_tile_kloop<TM, TN, NSG, BK, dynamic_extent, dynamic_extent, true>(tA, tW, m0, n0, sa, sw, Y, mod,
                                                                                      ada, p, la);
}
template [[host_name("dit_fc2_lora_kloop")]] [[kernel]] void
dit_gated_residual_lora_post_kloop<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG, H3_FC2_LORA_BK>(
    device int8_t *, device int8_t *, device const float *, device const float *, device bfloat *, device const uchar *,
    device const bfloat *, constant GatedResidualParams &, device const half *, device const bfloat *,
    constant LoraUpParams &, uint2, uint2);

// swiglu_tile's epilogue (above) on the two destinations of a finished K loop.
template <bool LORA, class C, class CL>
inline void swiglu_epi(thread C &cg, thread C &cv, int m0, int n0, device const float *sa, device const float *sw,
                       device bfloat *Hb, constant SwiGluParams &p, thread CL &clg, thread CL &clv) {
  auto scalar = [&](ushort i) {
    if (!cg.is_valid_element(i)) return;
    auto idx = cg.get_multidimensional_index(i);
    int r = idx[1];
    int row = m0 + r, col = n0 + idx[0];
    float h = 0.0f;
    if (row < p.M && col < p.F) {
      float g = float(cg[i]), v = float(cv[i]);
      float s = sa[row];
      g *= s * sw[col];
      v *= s * sw[p.F + col];
      if constexpr (LORA) {
        g += float(clg[i]);
        v += float(clv[i]);
      }
      h = silu_mul(g, v);
      bfloat hb = bfloat(h);
      Hb[ulong(row) * p.F + col] = hb;
    }
  };
  const ushort cap = cg.get_capacity();
#pragma unroll
  for (ushort i0 = 0; i0 < cap; i0 += 4) {
    bool run4 = (cap % 4 == 0) && cg.is_valid_element(i0) && cg.is_valid_element(i0 + 3);
    int row = 0, col = 0;
    if (run4) {
      auto a0 = cg.get_multidimensional_index(i0);
      auto a3 = cg.get_multidimensional_index(i0 + 3);
      row = m0 + a0[1];
      col = n0 + a0[0];
      run4 = a3[1] == a0[1] && a3[0] == a0[0] + 3 && row < p.M && col + 3 < p.F && (col & 3) == 0 && (p.F & 3) == 0;
    }
    if (!run4) {
      for (ushort i = i0; i < i0 + 4 && i < cap; ++i) scalar(i);
      continue;
    }
    float4 g = float4(float(cg[i0]), float(cg[i0 + 1]), float(cg[i0 + 2]), float(cg[i0 + 3]));
    float4 v = float4(float(cv[i0]), float(cv[i0 + 1]), float(cv[i0 + 2]), float(cv[i0 + 3]));
    float s = sa[row];
    g *= s * *(device const float4 *)(sw + col);
    v *= s * *(device const float4 *)(sw + p.F + col);
    if constexpr (LORA) {
      g += float4(clg[i0], clg[i0 + 1], clg[i0 + 2], clg[i0 + 3]);
      v += float4(clv[i0], clv[i0 + 1], clv[i0 + 2], clv[i0 + 3]);
    }
    float4 h = g * v / (1.0f + precise::exp(-g));
    vec<bfloat, 4> hb = vec<bfloat, 4>(h);
    *(device vec<bfloat, 4> *)(Hb + ulong(row) * p.F + col) = hb;
  }
}

template <int TM, int TNH, int NSG, int BK, size_t AM>
inline void swiglu_tile_kloop(dmat<int8_t> tA, dmat<int8_t> tW, int m0, int n0, device const float *sa,
                              device const float *sw, device bfloat *Hb, constant SwiGluParams &p) {
  constexpr auto desc =
      matmul2d_descriptor(TM, TNH, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto a0 = tA.template slice<BK, AM>(0, m0);
  auto b0 = tW.template slice<BK, TNH>(0, n0);
  auto cg = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();
  auto cv = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();
#pragma unroll
  for (ushort i = 0; i < cg.get_capacity(); ++i)
    if (cg.is_valid_element(i)) { cg[i] = 0; cv[i] = 0; }
  for (int k0 = 0; k0 < p.K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_none);
    auto a = tA.template slice<BK, AM>(k0, m0);
    auto bg = tW.template slice<BK, TNH>(k0, n0);
    auto bv = tW.template slice<BK, TNH>(k0, p.F + n0);
    op.run(a, bg, cg);
    op.run(a, bv, cv);
  }
  int none = 0;
  swiglu_epi<false>(cg, cv, m0, n0, sa, sw, Hb, p, none, none);
}

template <int TM, int TNH, int NSG, int GM, int BK>
kernel void dit_fc1_swiglu_kloop(device int8_t *A [[buffer(0)]], device int8_t *W [[buffer(1)]],
                                 device const float *sa [[buffer(2)]], device const float *sw [[buffer(3)]],
                                 device bfloat *Hb [[buffer(4)]], constant SwiGluParams &p [[buffer(5)]],
                                 uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  const uint2 tg = swz(tg0, ng, GM);
  auto tA = mk<int8_t>(A, p.K, p.M);
  auto tW = mk<int8_t>(W, p.K, 2 * p.F);
  const int m0 = tg.y * TM, n0 = tg.x * TNH;
  if (m0 + TM <= p.M)
    swiglu_tile_kloop<TM, TNH, NSG, BK, TM>(tA, tW, m0, n0, sa, sw, Hb, p);
  else
    swiglu_tile_kloop<TM, TNH, NSG, BK, dynamic_extent>(tA, tW, m0, n0, sa, sw, Hb, p);
}
template [[host_name("image_dit_fc1_swiglu_kloop")]] [[kernel]] void
dit_fc1_swiglu_kloop<H3_IMAGE_FC1_TM, H3_IMAGE_FC1_TN, H3_IMAGE_FC1_NSG, H3_IMAGE_FC1_GM, H3_IMAGE_FC1_BK>(
    device int8_t *, device int8_t *, device const float *, device const float *, device bfloat *,
    constant SwiGluParams &, uint2, uint2);

// The 16-bit fc1 + SwiGLU: A bf16 [M][K] (the producer's x), W bf16 [2F][K]; bindings as the int8 kernels', without
// the scales (2, 3). GM: the tile swizzle, compiled in as the int8 kernels'.
template <int TM, int TNH, int NSG, int GM>
kernel void dit16_fc1_swiglu(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]],
                             device bfloat *Hb [[buffer(4)]], constant SwiGluParams &p [[buffer(5)]],
                             uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);  // simdgroups start the K loop together
  const uint2 tg = swz(tg0, ng, GM);
  int none = 0;
  device const float *unused = (device const float *)Hb;
  fc1_swiglu_kernel<false, TM, TNH, NSG, int, bfloat>(A, W, unused, unused, Hb, p, tg, none, none);
}
template <int TM, int TNH, int NSG, int GM>
kernel void dit16_fc1_swiglu_lora(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]],
                                  device bfloat *Hb [[buffer(4)]], constant SwiGluParams &p [[buffer(5)]],
                                  device const half *LT [[buffer(6)]], device const bfloat *LB [[buffer(7)]],
                                  constant LoraUpParams &lp [[buffer(8)]],
                                  uint2 tg0 [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]]) {
  threadgroup_barrier(mem_flags::mem_threadgroup);  // simdgroups start the K loop together
  const uint2 tg = swz(tg0, ng, GM);
  device const float *unused = (device const float *)Hb;
  fc1_swiglu_kernel_post<TM, NSG, bfloat>(A, W, unused, unused, Hb, p, tg, LoraArgs{LT, LB, lp, 0, 0});
}
#define FC116_ARGS device bfloat *, device bfloat *, device bfloat *, constant SwiGluParams &, uint2, uint2
#define FC116_LORA_ARGS                                                                                      \
  device bfloat *, device bfloat *, device bfloat *, constant SwiGluParams &, device const half *,           \
      device const bfloat *, constant LoraUpParams &, uint2, uint2
template [[host_name("dit16_fc1_swiglu")]] [[kernel]] void
dit16_fc1_swiglu<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG, 4>(FC116_ARGS);
template [[host_name("dit16_fc1_swiglu_32x128x4")]] [[kernel]] void dit16_fc1_swiglu<32, H3_LINEAR_TN, 4, 4>(FC116_ARGS);
template [[host_name("dit16_fc1_swiglu_lora")]] [[kernel]] void
dit16_fc1_swiglu_lora<H3_LINEAR_TM, H3_LINEAR_TN, H3_LINEAR_NSG, 4>(FC116_LORA_ARGS);
template [[host_name("dit16_fc1_swiglu_lora_32x128x4")]] [[kernel]] void
dit16_fc1_swiglu_lora<32, H3_LINEAR_TN, 4, 4>(FC116_LORA_ARGS);
