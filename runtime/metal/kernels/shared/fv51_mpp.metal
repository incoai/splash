// Metal 4 mpp::tensor_ops::matmul2d (MPP) prefill, verify, and expert-bucketed
// grouped MoE kernels for FV51MAC1 weights (Neutrino-2 / Inkling-2-Mini).

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/abi/Fv51.h"

namespace {

constant constexpr half kNf4H[16] = {
    -2.73242h, -2.06836h, -1.61816h, -1.25586h, -0.942382h, -0.656738h, -0.387939h, -0.128418h,
     0.128418h, 0.387939h, 0.656738h, 0.942382h, 1.25586h,   1.61816h,   2.06836h,   2.73242h,
};

constant constexpr half kNf5H[32] = {
    -3.26172h, -2.69141h, -2.31836h, -2.02930h, -1.78809h, -1.57715h, -1.38770h, -1.21289h,
    -1.04980h, -0.895507h, -0.748046h, -0.605469h, -0.467285h, -0.331787h, -0.198364h, -0.065979h,
     0.065979h, 0.198364h, 0.331787h, 0.467285h, 0.605469h, 0.748046h, 0.895507h, 1.04980h,
     1.21289h,  1.38770h,  1.57715h,  1.78809h,  2.02930h,  2.31836h,  2.69141h,  3.26172h,
};

constant constexpr float kTrellisScale = 8.0f / 9.0f;

inline uint fshl32(uint hi, uint lo, uint shift) {
  return (hi << shift) | (lo >> (32u - shift));
}

__attribute__((always_inline)) inline ushort4 trellis_hash4(ushort4 s0, thread ushort4 &h0) {
  h0 = (s0 ^ (s0 >> 8)) * ushort4(34997u);
  h0 = (h0 ^ (h0 >> 7)) * ushort4(56109u);
  ushort4 u0 = h0 ^ (h0 >> 9);
  return (u0 & ushort4(0x0FFFu)) | ((u0 >> 2) & ushort4(0x3000u));
}

template <typename CbPtr>
__attribute__((always_inline)) inline void trellis_store4_signed(ushort4 s0, CbPtr cb128k,
                                                                 threadgroup half4 *dst) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);
  half4 w0 = cb128k[i0.x];
  half4 w1 = cb128k[i0.y];
  half4 w2 = cb128k[i0.z];
  half4 w3 = cb128k[i0.w];
  dst[0] = as_type<half4>(as_type<ushort4>(w0) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  dst[1] = as_type<half4>(as_type<ushort4>(w1) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  dst[2] = as_type<half4>(as_type<ushort4>(w2) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  dst[3] = as_type<half4>(as_type<ushort4>(w3) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
}

template <typename Emit>
__attribute__((always_inline)) inline void trellis_walk_chunk_576_grp(const device uchar *chunk, uint r, uint lane,
                                                                      Emit emit_group) {
  if (r == 4u) {
    const device uint2 *p = reinterpret_cast<const device uint2 *>(chunk);
    uint prev = p[256u + lane].y;
    for (uint g = 0u; g < 9u; ++g) {
      uint2 v = p[g * 32u + lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 4u)), ushort(fshl32(prev, a, 8u)),
                           ushort(fshl32(prev, a, 12u)), ushort(a >> 16));
      ushort4 s1 = ushort4(ushort(a >> 12), ushort(a >> 8), ushort(a >> 4), ushort(a));
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 4u)), ushort(fshl32(a, b, 8u)),
                           ushort(fshl32(a, b, 12u)), ushort(b >> 16));
      ushort4 s3 = ushort4(ushort(b >> 12), ushort(b >> 8), ushort(b >> 4), ushort(b));
      emit_group(g, s0, s1, s2, s3);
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
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 13u)), ushort(b >> 14),
                           ushort(b >> 9), ushort(b >> 4));
      ushort4 s3 = ushort4(ushort((b << 1) | (c >> 15)), ushort((b << 6) | (c >> 10)),
                           ushort((b << 11) | (c >> 5)), w2s);
      emit_group(g, s0, s1, s2, s3);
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
      ushort4 s2 = ushort4(ushort(b >> 10), ushort(b >> 4),
                           ushort(fshl32(b, c, 2u)), ushort(fshl32(b, c, 8u)));
      ushort4 s3 = ushort4(ushort(fshl32(b, c, 14u)), ushort(c >> 12),
                           ushort(c >> 6), ushort(c));
      emit_group(g, s0, s1, s2, s3);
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
      ushort4 s2 = ushort4(ushort(b >> 1), ushort(fshl32(b, c, 6u)),
                           ushort(fshl32(b, c, 13u)), ushort(c >> 12));
      ushort4 s3 = ushort4(ushort(c >> 5), ushort((c << 2) | (d >> 14)),
                           ushort((c << 9) | (d >> 7)), d_s);
      emit_group(g, s0, s1, s2, s3);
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
      ushort4 s2 = ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c));
      ushort4 s3 = ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d));
      emit_group(g, s0, s1, s2, s3);
      prev = d;
    }
  }
}

template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4_1r(thread Acc4 &acc0, thread Acc4 &acc1, ushort4 s0,
                                                           XPtr x_chunk, CbPtr cb128k, uint x_base) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);
  half4 w0 = cb128k[i0.x], w1 = cb128k[i0.y], w2 = cb128k[i0.z], w3 = cb128k[i0.w];
  half4 x0 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 0u]) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  half4 x1 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 1u]) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  half4 x2 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 2u]) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  half4 x3 = as_type<half4>(as_type<ushort4>(x_chunk[x_base + 3u]) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
  acc0 = fma(Acc4(w0), Acc4(x0), acc0);
  acc1 = fma(Acc4(w1), Acc4(x1), acc1);
  acc0 = fma(Acc4(w2), Acc4(x2), acc0);
  acc1 = fma(Acc4(w3), Acc4(x3), acc1);
}

template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float trellis_chunk_576_1r(const device uchar *chunk, uint r, uint lane,
                                                                 XPtr x_chunk, CbPtr cb128k) {
  Acc4 a0 = Acc4(0), a1 = Acc4(0);
  trellis_walk_chunk_576_grp(chunk, r, lane,
                             [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                 __attribute__((always_inline)) {
                               trellis_acc4_1r<Acc4>(a0, a1, s0, x_chunk, cb128k, g * 16u + 0u);
                               trellis_acc4_1r<Acc4>(a0, a1, s1, x_chunk, cb128k, g * 16u + 4u);
                               trellis_acc4_1r<Acc4>(a0, a1, s2, x_chunk, cb128k, g * 16u + 8u);
                               trellis_acc4_1r<Acc4>(a0, a1, s3, x_chunk, cb128k, g * 16u + 12u);
                             });
  float4 sum = float4(a0) + float4(a1);
  return sum.x + sum.y + sum.z + sum.w;
}

template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline void trellis_acc4_2r(thread Acc4 &a0, thread Acc4 &a1, ushort4 s0,
                                                           XPtr xr0, XPtr xr1, CbPtr cb128k, uint x_off) {
  ushort4 h0;
  ushort4 i0 = trellis_hash4(s0, h0);
  half4 w0 = as_type<half4>(as_type<ushort4>(cb128k[i0.x]) ^ ushort4(0u, 0u, (h0.x & 0x1000u) << 3, (h0.x & 0x2000u) << 2));
  half4 w1 = as_type<half4>(as_type<ushort4>(cb128k[i0.y]) ^ ushort4(0u, 0u, (h0.y & 0x1000u) << 3, (h0.y & 0x2000u) << 2));
  half4 w2 = as_type<half4>(as_type<ushort4>(cb128k[i0.z]) ^ ushort4(0u, 0u, (h0.z & 0x1000u) << 3, (h0.z & 0x2000u) << 2));
  half4 w3 = as_type<half4>(as_type<ushort4>(cb128k[i0.w]) ^ ushort4(0u, 0u, (h0.w & 0x1000u) << 3, (h0.w & 0x2000u) << 2));
  Acc4 fw0 = Acc4(w0), fw1 = Acc4(w1), fw2 = Acc4(w2), fw3 = Acc4(w3);
  a0 = fma(fw0, Acc4(xr0[x_off + 0u]), a0);
  a0 = fma(fw1, Acc4(xr0[x_off + 1u]), a0);
  a0 = fma(fw2, Acc4(xr0[x_off + 2u]), a0);
  a0 = fma(fw3, Acc4(xr0[x_off + 3u]), a0);
  a1 = fma(fw0, Acc4(xr1[x_off + 0u]), a1);
  a1 = fma(fw1, Acc4(xr1[x_off + 1u]), a1);
  a1 = fma(fw2, Acc4(xr1[x_off + 2u]), a1);
  a1 = fma(fw3, Acc4(xr1[x_off + 3u]), a1);
}

template <typename Acc4, typename XPtr, typename CbPtr>
__attribute__((always_inline)) inline float2 trellis_chunk_576_2r(const device uchar *chunk, uint r, uint lane,
                                                                  XPtr xr0, XPtr xr1, CbPtr cb128k) {
  Acc4 a0 = Acc4(0), a1 = Acc4(0);
  trellis_walk_chunk_576_grp(chunk, r, lane,
                             [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                 __attribute__((always_inline)) {
                               trellis_acc4_2r<Acc4>(a0, a1, s0, xr0, xr1, cb128k, g * 16u + 0u);
                               trellis_acc4_2r<Acc4>(a0, a1, s1, xr0, xr1, cb128k, g * 16u + 4u);
                               trellis_acc4_2r<Acc4>(a0, a1, s2, xr0, xr1, cb128k, g * 16u + 8u);
                               trellis_acc4_2r<Acc4>(a0, a1, s3, xr0, xr1, cb128k, g * 16u + 12u);
                             });
  float4 s0 = float4(a0), s1 = float4(a1);
  return float2(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w);
}

inline float eora_a_dot(const device half4 *eora_a, const device float4 *t_in, uint row_blk, uint col_in_32, uint row) {
  const device half4 *ap = eora_a + ulong(row_blk) * 256ul + ulong(col_in_32);
  const device float4 *tp = t_in + ulong(row) * 8ul;
  float4 acc = float4(0.0f);
  for (uint k = 0u; k < 8u; ++k) {
    acc = fma(float4(ap[k * 32u]), tp[k], acc);
  }
  return acc.x + acc.y + acc.z + acc.w;
}

__attribute__((always_inline)) inline void stage_nf4_half64(uint4 w0, uint4 w1, half scale,
                                                            threadgroup half4 *dst) {
  auto emit_u32 = [&](uint word, uint out_idx) __attribute__((always_inline)) {
    dst[out_idx + 0u] = half4(kNf4H[word & 15u], kNf4H[(word >> 4) & 15u],
                              kNf4H[(word >> 8) & 15u], kNf4H[(word >> 12) & 15u]) * scale;
    dst[out_idx + 1u] = half4(kNf4H[(word >> 16) & 15u], kNf4H[(word >> 20) & 15u],
                              kNf4H[(word >> 24) & 15u], kNf4H[(word >> 28) & 15u]) * scale;
  };
  emit_u32(w0.x, 0u);
  emit_u32(w0.y, 2u);
  emit_u32(w0.z, 4u);
  emit_u32(w0.w, 6u);
  emit_u32(w1.x, 8u);
  emit_u32(w1.y, 10u);
  emit_u32(w1.z, 12u);
  emit_u32(w1.w, 14u);
}

__attribute__((always_inline)) inline void stage_a_contiguous(const device half4 *x_base, uint row_stride_h4,
                                                              uint k_h4, uint live, uint tile_m, uint tid,
                                                              threadgroup half *a_stage) {
  threadgroup half4 *a4 = reinterpret_cast<threadgroup half4 *>(a_stage);
  const uint total_h4 = tile_m * 16u;
  for (uint idx = tid; idx < total_h4; idx += 128u) {
    uint m = idx >> 4;
    uint q = idx & 15u;
    a4[idx] = (m < live) ? x_base[ulong(m) * ulong(row_stride_h4) + ulong(k_h4 + q)] : half4(0.0h);
  }
}
template <ushort FragM, bool TwoFrags, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_tile(threadgroup half *a_stage,
                                                        threadgroup half *b_own,
                                                        StepFn step_fn,
                                                        EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      FragM, 32, 64, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a0_t(
      a_stage, dextents<int, 2>{64, FragM}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a1_t(
      a_stage + FragM * 64, dextents<int, 2>{64, FragM}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto a0_s = a0_t.template slice<64, FragM>(0, 0);
  auto a1_s = a1_t.template slice<64, FragM>(0, 0);
  auto b_s = b_t.template slice<64, 32>(0, 0);

  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_s), decltype(b_s), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a1_s), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = 0.0f;
    if constexpr (TwoFrags) acc1[e] = 0.0f;
  }

  step_fn([&]() __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a0_s, b_s, acc0);
    if constexpr (TwoFrags) op.run(a1_s, b_s, acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  });

#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    if (!acc0.is_valid_element(e)) continue;
    auto idx = acc0.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc0[e]));
  }
  if constexpr (TwoFrags) {
#pragma unroll
    for (ushort e = 0; e < acc1.get_capacity(); ++e) {
      if (!acc1.is_valid_element(e)) continue;
      auto idx = acc1.get_multidimensional_index(e);
      epilogue_fn(FragM + uint(idx[1]), uint(idx[0]), float(acc1[e]));
    }
  }
}

template <uint InCols, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_direct_a_32(const device half *x_base,
                                                               threadgroup half *b_own,
                                                               StepFn step_fn,
                                                               EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 64, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device half *rows0 = const_cast<device half *>(x_base);
  device half *rows1 = rows0 + ulong(16u) * ulong(InCols);
  auto a0 = tensor(rows0, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a1 = tensor(rows1, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto b_s = b_t.template slice<64, 32>(0, 0);
  auto a0_0 = a0.template slice<64, 16>(0, 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b_s), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = 0.0f;
    acc1[e] = 0.0f;
  }

  step_fn([&](uint k_off) __attribute__((always_inline)) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto s0 = a0.template slice<64, 16>(int(k_off), 0);
    auto s1 = a1.template slice<64, 16>(int(k_off), 0);
    op.run(s0, b_s, acc0);
    op.run(s1, b_s, acc1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  });

#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    if (!acc0.is_valid_element(e)) continue;
    auto idx = acc0.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc0[e]));
  }
#pragma unroll
  for (ushort e = 0; e < acc1.get_capacity(); ++e) {
    if (!acc1.is_valid_element(e)) continue;
    auto idx = acc1.get_multidimensional_index(e);
    epilogue_fn(16u + uint(idx[1]), uint(idx[0]), float(acc1[e]));
  }
}

template <uint InCols, ushort FragM, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_direct_a_small(const device half *x_base,
                                                                  threadgroup half *b_own,
                                                                  StepFn step_fn,
                                                                  EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      FragM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device half *rows0 = const_cast<device half *>(x_base);
  auto a0 = tensor(rows0, dextents<int, 2>{int(InCols), FragM}, array<int, 2>{1, int(InCols)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto b_s = b_t.template slice<64, 32>(0, 0);
  auto a0_0 = a0.template slice<64, FragM>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

  step_fn([&](uint k_off) __attribute__((always_inline)) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto s0 = a0.template slice<64, FragM>(int(k_off), 0);
    op.run(s0, b_s, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  });

#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    auto idx = acc.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc[e]));
  }
}

template <typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void dispatch_mpp_adaptive(uint live,
                                                                 threadgroup half *a_stage,
                                                                 threadgroup half *b_own,
                                                                 StepFn step_fn,
                                                                 EpilogueFn epilogue_fn) {
  if (live <= 8u) {
    run_mpp_tile<8, false>(a_stage, b_own, step_fn, epilogue_fn);
  } else if (live <= 16u) {
    run_mpp_tile<16, false>(a_stage, b_own, step_fn, epilogue_fn);
  } else {
    run_mpp_tile<16, true>(a_stage, b_own, step_fn, epilogue_fn);
  }
}

} // namespace

// ============================================================================
// 4. NF4-g128 Q/OG/REL(+K/V) MPP projection
//    Grid: (nf4Tgs / 4, (rows + 31) / 32, 1), TG: (128, 1, 1).
// ============================================================================
kernel void fv51_attn_qkv_nf4_mpp(const device uint4 *q_pay [[buffer(0)]],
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
                                  const device half4 *x_rot [[buffer(12)]],
                                  device bfloat *full_packed [[buffer(13)]],
                                  device bfloat *keys_out [[buffer(14)]],
                                  device bfloat *values_out [[buffer(15)]],
                                  constant Fv51AttnQkvParams &p [[buffer(16)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.y * 32u;
  if (row_base >= p.rows) return;
  const uint live = min(p.rows - row_base, 32u);
  const uint blk = tg.x * 4u + sg;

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
    const bool inc_k = (p.include_kv & 1u) != 0u;
    if (inc_k && blk < 236u) {
      pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
      slot_off = ulong(p.k_bits * p.rows);
    } else {
      pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
      slot_off = ulong(p.v_bits * p.rows);
    }
  }

  alignas(16) threadgroup half a_stage[32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    if (kind == 0u) {
      if (p.has_eora) val += eora_a_dot(q_eora_a, q_eora_t, rb, c_local, row);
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

  if (live == 32u) {
    auto step_direct = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 18u; ++g) {
        const ulong idx_g = ulong(rb) * 18ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step(g * 128u + h * 64u);
        }
      }
    };
    run_mpp_direct_a_32<2304u>(reinterpret_cast<const device half *>(x_base), b_own, step_direct, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 18u; ++g) {
        const ulong idx_g = ulong(rb) * 18ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_a_contiguous(x_base, 576u, g * 32u + h * 16u, live, tile_m, tid, a_stage);
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step();
        }
      }
    };
    dispatch_mpp_adaptive(live, a_stage, b_own, step_fn, epilogue);
  }
}

// ============================================================================
// 5. NF4-g128 o_proj MPP projection (in_cols = 3072, out_cols = 2304)
//    Grid: (18, (rows + 31) / 32, 1), TG: (128, 1, 1).
// ============================================================================
kernel void fv51_nf4_g128_o_mpp(const device uint4 *pay [[buffer(0)]],
                                const device half *sc [[buffer(1)]],
                                const device half4 *x [[buffer(2)]],
                                device bfloat *out [[buffer(3)]],
                                const device half4 *eora_a [[buffer(4)]],
                                const device float4 *eora_t [[buffer(5)]],
                                constant Fv51LinearParams &p [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.y * 32u;
  if (row_base >= p.rows) return;
  const uint live = min(p.rows - row_base, 32u);
  const uint rb = tg.x * 4u + sg;

  alignas(16) threadgroup half a_stage[32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half4 *x_base = x + ulong(row_base) * 768ul;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    if (col >= p.out_cols) return;
    if (p.has_eora) val += eora_a_dot(eora_a, eora_t, rb, c_local, row);
    out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(val);
  };

  if (live == 32u) {
    auto step_direct = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 24u; ++g) {
        const ulong idx_g = ulong(rb) * 24ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step(g * 128u + h * 64u);
        }
      }
    };
    run_mpp_direct_a_32<3072u>(reinterpret_cast<const device half *>(x_base), b_own, step_direct, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 24u; ++g) {
        const ulong idx_g = ulong(rb) * 24ul + ulong(g);
        const half scale = sc[idx_g * 32ul + ulong(lane)];
        const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
        for (uint h = 0u; h < 2u; ++h) {
          stage_a_contiguous(x_base, 768u, g * 32u + h * 16u, live, tile_m, tid, a_stage);
          stage_nf4_half64(wp[(h * 2u) * 32u], wp[(h * 2u + 1u) * 32u], scale, b4);
          matmul_step();
        }
      }
    };
    dispatch_mpp_adaptive(live, a_stage, b_own, step_fn, epilogue);
  }
}

// ============================================================================
// 6. NF5-g64 K/V MPP projection (in_cols = 2304, out_cols = 1024 each)
//    Grid: (nf5Tgs / 4, (rows + 31) / 32, 1), TG: (128, 1, 1).
// ============================================================================
kernel void fv51_attn_kv_nf5_mpp(const device uchar *k_pay [[buffer(0)]],
                                 const device half *k_sc [[buffer(1)]],
                                 const device uchar *v_pay [[buffer(2)]],
                                 const device half *v_sc [[buffer(3)]],
                                 const device half4 *x_rot [[buffer(4)]],
                                 device bfloat *keys_out [[buffer(5)]],
                                 device bfloat *values_out [[buffer(6)]],
                                 constant Fv51AttnQkvParams &p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_base = tg.y * 32u;
  if (row_base >= p.rows) return;
  const uint live = min(p.rows - row_base, 32u);
  const uint blk = tg.x * 4u + sg;
  const bool do_k = (p.include_kv & 4u) != 0u;
  const bool is_v = !do_k || (blk >= 32u);
  const uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  const ulong slot_off = ulong((is_v ? p.v_bits : p.k_bits) * p.rows);
  const device uchar *pay = is_v ? v_pay : k_pay;
  const device half *sc = is_v ? v_sc : k_sc;
  device bfloat *dst = is_v ? values_out : keys_out;

  alignas(16) threadgroup half a_stage[32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    dst[ulong(row) * 1024ul + ulong(col)] = bfloat(val);
  };

  auto stage_nf5 = [&](uint g) __attribute__((always_inline)) {
    const ulong idx_g = ulong(rb) * 36ul + ulong(g);
    const half scale = sc[idx_g * 32ul + ulong(lane)];
    const device uchar *gp = pay + idx_g * 1280ul;
    const uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
    const uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
    const uint2 hi = reinterpret_cast<const device uint2 *>(gp + 1024u)[lane];
    const uint lo_words[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      const uint lw = lo_words[k];
      const uint hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
      b4[k * 2u + 0u] = half4(kNf5H[(lw & 15u) | ((hw << 4) & 16u)],
                              kNf5H[((lw >> 4) & 15u) | ((hw << 3) & 16u)],
                              kNf5H[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                              kNf5H[((lw >> 12) & 15u) | ((hw << 1) & 16u)]) * scale;
      b4[k * 2u + 1u] = half4(kNf5H[((lw >> 16) & 15u) | (hw & 16u)],
                              kNf5H[((lw >> 20) & 15u) | ((hw >> 1) & 16u)],
                              kNf5H[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                              kNf5H[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]) * scale;
    }
  };

  if (live == 32u) {
    auto step_direct = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 36u; ++g) {
        stage_nf5(g);
        matmul_step(g * 64u);
      }
    };
    run_mpp_direct_a_32<2304u>(reinterpret_cast<const device half *>(x_base), b_own, step_direct, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint g = 0u; g < 36u; ++g) {
        stage_a_contiguous(x_base, 576u, g * 16u, live, tile_m, tid, a_stage);
        stage_nf5(g);
        matmul_step();
      }
    };
    dispatch_mpp_adaptive(live, a_stage, b_own, step_fn, epilogue);
  }
}

// ============================================================================
namespace {

template <uint InCols, typename AccT = float, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_direct_a_128(const device half *x_base, uint sg_m, uint sg_n,
                                                                threadgroup half (&b_stage)[2][2][32 * 64],
                                                                StepFn step_fn, EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device half *r0 = const_cast<device half *>(x_base) + ulong(sg_m * 64u) * ulong(InCols);
  device half *r1 = r0 + ulong(16u) * ulong(InCols);
  device half *r2 = r0 + ulong(32u) * ulong(InCols);
  device half *r3 = r0 + ulong(48u) * ulong(InCols);
  auto a0 = tensor(r0, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a1 = tensor(r1, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a2 = tensor(r2, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  auto a3 = tensor(r3, dextents<int, 2>{int(InCols), 16}, array<int, 2>{1, int(InCols)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b0_t(
      b_stage[sg_n][0], dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b1_t(
      b_stage[sg_n][1], dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto b0_s = b0_t.template slice<64, 32>(0, 0);
  auto b1_s = b1_t.template slice<64, 32>(0, 0);
  auto a0_0 = a0.template slice<64, 16>(0, 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
  auto acc2 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
  auto acc3 = op.template get_destination_cooperative_tensor<decltype(a0_0), decltype(b0_s), AccT>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = AccT(0); acc1[e] = AccT(0); acc2[e] = AccT(0); acc3[e] = AccT(0);
  }

  step_fn([&](uint k_off) __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto s0a = a0.template slice<64, 16>(int(k_off), 0);
    auto s1a = a1.template slice<64, 16>(int(k_off), 0);
    auto s2a = a2.template slice<64, 16>(int(k_off), 0);
    auto s3a = a3.template slice<64, 16>(int(k_off), 0);
    op.run(s0a, b0_s, acc0); op.run(s1a, b0_s, acc1);
    op.run(s2a, b0_s, acc2); op.run(s3a, b0_s, acc3);
    auto s0b = a0.template slice<64, 16>(int(k_off + 64u), 0);
    auto s1b = a1.template slice<64, 16>(int(k_off + 64u), 0);
    auto s2b = a2.template slice<64, 16>(int(k_off + 64u), 0);
    auto s3b = a3.template slice<64, 16>(int(k_off + 64u), 0);
    op.run(s0b, b1_s, acc0); op.run(s1b, b1_s, acc1);
    op.run(s2b, b1_s, acc2); op.run(s3b, b1_s, acc3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  });

  const uint base_m = sg_m * 64u;
  auto emit = [&](uint m_off, thread auto &acc) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      auto idx = acc.get_multidimensional_index(e);
      epilogue_fn(base_m + m_off + uint(idx[1]), uint(idx[0]), float(acc[e]));
    }
  };
  emit(0u, acc0); emit(16u, acc1); emit(32u, acc2); emit(48u, acc3);
}

} // namespace

// 8. 2x2 SG (M=128, N=64, K_step=128) Direct-A Attention Linear MPP kernels
//    Tail overlap guarantees live == 128 with zero a_stage and zero OOB reads.
// ============================================================================
kernel void fv51_attn_qkv_nf4_mpp128(const device uint4 *q_pay [[buffer(0)]],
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
                                     const device half4 *x_rot [[buffer(12)]],
                                     device bfloat *full_packed [[buffer(13)]],
                                     device bfloat *keys_out [[buffer(14)]],
                                     device bfloat *values_out [[buffer(15)]],
                                     constant Fv51AttnQkvParams &p [[buffer(16)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint out_start = tg.y * 128u;
  if (out_start >= p.rows || p.rows < 128u) return;
  const uint row_base = min(out_start, p.rows - 128u);
  const uint write_from = out_start - row_base;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const uint blk = tg.x * 2u + sg_n;

  const device uint4 *pay;
  const device half *sc;
  ulong slot_off = 0ul;
  uint rb, kind;
  if (blk < 96u) {
    pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
  } else if (blk < 192u) {
    pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
  } else if (blk < 204u) {
    pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
  } else {
    const bool inc_k = (p.include_kv & 1u) != 0u;
    if (inc_k && blk < 236u) {
      pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u; slot_off = ulong(p.k_bits * p.rows);
    } else {
      pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u; slot_off = ulong(p.v_bits * p.rows);
    }
  }

  alignas(16) threadgroup half b_stage[2][2][32 * 64];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_stage[sg_n][sg_m]) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx < write_from) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    if (kind == 0u) {
      if (p.has_eora) val += eora_a_dot(q_eora_a, q_eora_t, rb, c_local, row);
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

  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint g = 0u; g < 18u; ++g) {
      const ulong idx_g = ulong(rb) * 18ul + ulong(g);
      const half scale = sc[idx_g * 32ul + ulong(lane)];
      const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
      stage_nf4_half64(wp[(sg_m * 2u) * 32u], wp[(sg_m * 2u + 1u) * 32u], scale, b4);
      matmul_step(g * 128u);
    }
  };
  run_mpp_direct_a_128<2304u>(reinterpret_cast<const device half *>(x_base), sg_m, sg_n, b_stage, step_fn, epilogue);
}
kernel void fv51_nf4_g128_o_mpp128(const device uint4 *pay [[buffer(0)]],
                                   const device half *sc [[buffer(1)]],
                                   const device half4 *x [[buffer(2)]],
                                   device bfloat *out [[buffer(3)]],
                                   const device half4 *eora_a [[buffer(4)]],
                                   const device float4 *eora_t [[buffer(5)]],
                                   constant Fv51LinearParams &p [[buffer(6)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint out_start = tg.y * 128u;
  if (out_start >= p.rows || p.rows < 128u) return;
  const uint row_base = min(out_start, p.rows - 128u);
  const uint write_from = out_start - row_base;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const uint rb = tg.x * 2u + sg_n;

  alignas(16) threadgroup half b_stage[2][2][32 * 64];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_stage[sg_n][sg_m]) + lane * 16u;
  const device half4 *x_base = x + ulong(row_base) * 768ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx < write_from) return;
    const uint row = row_base + m_idx;
    const uint col = rb * 32u + c_local;
    if (col >= p.out_cols) return;
    if (p.has_eora) val += eora_a_dot(eora_a, eora_t, rb, c_local, row);
    out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(val);
  };

  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint g = 0u; g < 24u; ++g) {
      const ulong idx_g = ulong(rb) * 24ul + ulong(g);
      const half scale = sc[idx_g * 32ul + ulong(lane)];
      const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
      stage_nf4_half64(wp[(sg_m * 2u) * 32u], wp[(sg_m * 2u + 1u) * 32u], scale, b4);
      matmul_step(g * 128u);
    }
  };
  run_mpp_direct_a_128<3072u>(reinterpret_cast<const device half *>(x_base), sg_m, sg_n, b_stage, step_fn, epilogue);
}

kernel void fv51_attn_kv_nf5_mpp128(const device uchar *k_pay [[buffer(0)]],
                                    const device half *k_sc [[buffer(1)]],
                                    const device uchar *v_pay [[buffer(2)]],
                                    const device half *v_sc [[buffer(3)]],
                                    const device half4 *x_rot [[buffer(4)]],
                                    device bfloat *keys_out [[buffer(5)]],
                                    device bfloat *values_out [[buffer(6)]],
                                    constant Fv51AttnQkvParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint out_start = tg.y * 128u;
  if (out_start >= p.rows || p.rows < 128u) return;
  const uint row_base = min(out_start, p.rows - 128u);
  const uint write_from = out_start - row_base;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const uint blk = tg.x * 2u + sg_n;
  const bool do_k = (p.include_kv & 4u) != 0u;
  const bool is_v = !do_k || (blk >= 32u);
  const uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  const ulong slot_off = ulong((is_v ? p.v_bits : p.k_bits) * p.rows);
  const device uchar *pay = is_v ? v_pay : k_pay;
  const device half *sc = is_v ? v_sc : k_sc;
  device bfloat *dst = is_v ? values_out : keys_out;

  alignas(16) threadgroup half b_stage[2][2][32 * 64];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_stage[sg_n][sg_m]) + lane * 16u;
  const device half4 *x_base = x_rot + (slot_off + ulong(row_base)) * 576ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx < write_from) return;
    const uint row = row_base + m_idx;
    dst[ulong(row) * 1024ul + ulong(rb * 32u + c_local)] = bfloat(val);
  };

  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint gp = 0u; gp < 18u; ++gp) {
      const uint g = gp * 2u + sg_m;
      const ulong idx_g = ulong(rb) * 36ul + ulong(g);
      const half scale = sc[idx_g * 32ul + ulong(lane)];
      const device uchar *gp_ptr = pay + idx_g * 1280ul;
      const uint4 lo0 = reinterpret_cast<const device uint4 *>(gp_ptr)[lane];
      const uint4 lo1 = reinterpret_cast<const device uint4 *>(gp_ptr + 512u)[lane];
      const uint2 hi = reinterpret_cast<const device uint2 *>(gp_ptr + 1024u)[lane];
      const uint lo_words[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
#pragma unroll
      for (uint k = 0u; k < 8u; ++k) {
        const uint lw = lo_words[k];
        const uint hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
        b4[k * 2u + 0u] = half4(kNf5H[(lw & 15u) | ((hw << 4) & 16u)],
                                kNf5H[((lw >> 4) & 15u) | ((hw << 3) & 16u)],
                                kNf5H[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                                kNf5H[((lw >> 12) & 15u) | ((hw << 1) & 16u)]) * scale;
        b4[k * 2u + 1u] = half4(kNf5H[((lw >> 16) & 15u) | (hw & 16u)],
                                kNf5H[((lw >> 20) & 15u) | ((hw >> 1) & 16u)],
                                kNf5H[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                                kNf5H[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]) * scale;
      }
      matmul_step(gp * 128u);
    }
  };
  run_mpp_direct_a_128<2304u>(reinterpret_cast<const device half *>(x_base), sg_m, sg_n, b_stage, step_fn, epilogue);
}

// ============================================================================

// ============================================================================
// 9. V4 Contiguous Sorted-Route Direct-A MoE MPP (zero a_stage, 4-SG chunk pair)
//    Layout in moe_tiles:
//      [0]                             = uint4(72, total1, 1, 0)
//      [1]                             = uint4(72, total2, 1, 0)
//      [2]                             = uint4(18, total32, 1, 0)
//      [3]                             = uint4(36, totalBig, 1, 0)
//      [4 .. 4 + totalRoutes - 1]      = 1r: uint4(expert, sidx0, 0, 0)
//      [4 + totalRoutes ..]            = 2r: uint4(expert, sidx0, sidx1, 0)
//      [4 + 2 * totalRoutes ..]        = mpp32_direct (4..32 routes)
//      [4 + 3 * totalRoutes ..]        = mpp64/128_direct (33..MaxM routes)
// ============================================================================
namespace {

template <uint MaxM>
__attribute__((always_inline)) inline void fv51_moe_group_tiles_v4_impl(
    const device uint *selected, device uint4 *moe_tiles, device uint *sorted_routes,
    constant Fv51MoeParams &p, uint tid, uint sg, uint lane,
    threadgroup atomic_uint *tg_cnt, threadgroup atomic_uint *tg_cursor,
    threadgroup uint *sg_cnt, threadgroup uint *sg_1, threadgroup uint *sg_2,
    threadgroup uint *sg_32, threadgroup uint *sg_big) {
  const uint total_routes = p.rows * p.routes_per_row;
  atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = tid; r < total_routes; r += 128u) {
    const uint e = selected[r];
    if (e < 128u) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cnt = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
  const uint n_full = (MaxM >= 64u) ? (cnt / MaxM) : 0u;
  const uint rem = (MaxM >= 64u) ? (cnt - n_full * MaxM) : cnt;
  const uint my_nBig = (MaxM >= 64u) ? (n_full + ((rem >= 33u) ? 1u : 0u)) : 0u;
  const uint my_n32_full = (MaxM >= 64u) ? 0u : (rem >> 5);
  const uint rem32 = (MaxM >= 64u) ? rem : (rem & 31u);
  const uint my_n32 = (MaxM >= 64u) ? ((rem >= 4u && rem <= 32u) ? 1u : 0u)
                                    : (my_n32_full + ((rem32 >= 4u) ? 1u : 0u));
  const uint my_n2 = (rem32 >= 2u && rem32 < 4u) ? 1u : 0u;
  const uint my_n1 = (rem32 == 1u || rem32 == 3u) ? 1u : 0u;

  const uint excl_cnt = simd_prefix_exclusive_sum(cnt), sum_cnt = simd_sum(cnt);
  const uint excl1 = simd_prefix_exclusive_sum(my_n1), sum1 = simd_sum(my_n1);
  const uint excl2 = simd_prefix_exclusive_sum(my_n2), sum2 = simd_sum(my_n2);
  const uint excl32 = simd_prefix_exclusive_sum(my_n32), sum32 = simd_sum(my_n32);
  const uint exclBig = simd_prefix_exclusive_sum(my_nBig), sumBig = simd_sum(my_nBig);
  if (lane == 0u) {
    sg_cnt[sg] = sum_cnt; sg_1[sg] = sum1; sg_2[sg] = sum2; sg_32[sg] = sum32; sg_big[sg] = sumBig;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint off_cnt = 0u, off1 = 0u, off2 = 0u, off32 = 0u, offBig = 0u;
  for (uint s = 0u; s < sg; ++s) {
    off_cnt += sg_cnt[s]; off1 += sg_1[s]; off2 += sg_2[s]; off32 += sg_32[s]; offBig += sg_big[s];
  }
  const uint base_off = off_cnt + excl_cnt;
  const uint base1 = off1 + excl1, base2 = off2 + excl2, base32 = off32 + excl32, baseBig = offBig + exclBig;

  atomic_store_explicit(&tg_cursor[tid], base_off, memory_order_relaxed);
  if (tid == 0u) {
    moe_tiles[0] = uint4(72u, sg_1[0] + sg_1[1] + sg_1[2] + sg_1[3], 1u, 0u);
    moe_tiles[1] = uint4(72u, sg_2[0] + sg_2[1] + sg_2[2] + sg_2[3], 1u, 0u);
    moe_tiles[2] = uint4(18u, sg_32[0] + sg_32[1] + sg_32[2] + sg_32[3], 1u, 0u);
    moe_tiles[3] = uint4(36u, sg_big[0] + sg_big[1] + sg_big[2] + sg_big[3], 1u, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < total_routes; r += 128u) {
    const uint e = selected[r];
    if (e < 128u) {
      const uint dst = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
      sorted_routes[dst] = r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 0u) return;
  const uint kOff1 = 4u, kOff2 = 4u + total_routes;
  const uint kOff32 = 4u + 2u * total_routes, kOffBig = 4u + 3u * total_routes;
  uint cur = base_off;
  if constexpr (MaxM >= 64u) {
    for (uint t = 0u; t < n_full; ++t) {
      moe_tiles[kOffBig + baseBig + t] = uint4(tid, cur, MaxM, 0u);
      cur += MaxM;
    }
    if (rem >= 33u) {
      moe_tiles[kOffBig + baseBig + n_full] = uint4(tid, cur, rem, 0u);
      return;
    }
    if (rem >= 4u) {
      moe_tiles[kOff32 + base32] = uint4(tid, cur, rem, 0u);
      return;
    }
  } else {
    for (uint t = 0u; t < my_n32_full; ++t) {
      moe_tiles[kOff32 + base32 + t] = uint4(tid, cur, 32u, 0u);
      cur += 32u;
    }
    if (rem32 >= 4u) {
      moe_tiles[kOff32 + base32 + my_n32_full] = uint4(tid, cur, rem32, 0u);
      return;
    }
  }
  if (rem32 >= 2u) {
    moe_tiles[kOff2 + base2] = uint4(tid, cur, cur + 1u, 0u);
    cur += 2u;
  }
  if (rem32 == 1u || rem32 == 3u) {
    moe_tiles[kOff1 + base1] = uint4(tid, cur, 0u, 0u);
  }
}

} // namespace

kernel void fv51_moe_group_tiles_v4_m32(const device uint *selected [[buffer(0)]],
                                        device uint4 *moe_tiles [[buffer(1)]],
                                        device uint *sorted_routes [[buffer(2)]],
                                        constant Fv51MoeParams &p [[buffer(3)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_cnt[128], tg_cursor[128];
  threadgroup uint sg_cnt[4], sg_1[4], sg_2[4], sg_32[4], sg_big[4];
  fv51_moe_group_tiles_v4_impl<32u>(selected, moe_tiles, sorted_routes, p, tid, sg, lane,
                                    tg_cnt, tg_cursor, sg_cnt, sg_1, sg_2, sg_32, sg_big);
}

// Gather x_rot into contiguous sorted_x_rot + zero 128 padding rows in sorted_x_rot and moe_dn_rot.
// Grid: (totalRoutes + 128, 1, 1), TG: (128, 1, 1).
kernel void fv51_moe_gather_sorted_x(const device uint *sorted_routes [[buffer(0)]],
                                     const device half4 *x_rot [[buffer(1)]],
                                     device half4 *sorted_x_rot [[buffer(2)]],
                                     device half4 *dn_rot [[buffer(3)]],
                                     constant Fv51MoeParams &p [[buffer(4)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sidx [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  if (sidx < total_routes) {
    const uint src_row = sorted_routes[sidx] / p.routes_per_row;
    const device half4 *src = x_rot + ulong(src_row) * 576ul;
    device half4 *dst = sorted_x_rot + ulong(sidx) * 576ul;
    for (uint k = tid; k < 576u; k += 128u) dst[k] = src[k];
  } else if (sidx < total_routes + 128u) {
    device half4 *dst_x = sorted_x_rot + ulong(sidx) * 576ul;
    device half4 *dst_d = dn_rot + ulong(sidx) * 288ul;
    for (uint k = tid; k < 576u; k += 128u) dst_x[k] = half4(0.0h);
    for (uint k = tid; k < 288u; k += 128u) dst_d[k] = half4(0.0h);
  }
}

kernel void fv51_moe_gu_1r_v4(const device uchar *gu_pay [[buffer(0)]],
                              const device half *gu_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device half4 *sorted_x_rot [[buffer(4)]],
                              const constant half4 *exp_cb128k [[buffer(5)]],
                              device float *gu_out [[buffer(6)]],
                              constant Fv51MoeParams &p [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  const uint4 tile = moe_tiles[4u + tg.y];
  const uint expert = tile.x, sidx = tile.y;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = gu_pay + ulong(m.z) + (ulong(tg.x) * 4ul + ulong(sg)) * ulong(m.x * 576u);
  threadgroup float red[128];
  red[tid] = trellis_chunk_576_1r<half4>(chunk, m.x, lane, sorted_x_rot + ulong(sidx) * 576ul + ulong(sg) * 144ul,
                                         exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    gu_out[ulong(sidx) * 2304ul + ulong(col)] =
        (red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u]) *
        (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
  }
}

kernel void fv51_moe_gu_2r_v4(const device uchar *gu_pay [[buffer(0)]],
                              const device half *gu_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device half4 *sorted_x_rot [[buffer(4)]],
                              const constant half4 *exp_cb128k [[buffer(5)]],
                              device float *gu_out [[buffer(6)]],
                              constant Fv51MoeParams &p [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[4u + total_routes + tg.y];
  const uint expert = tile.x, s0 = tile.y, s1 = tile.z;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = gu_pay + ulong(m.z) + (ulong(tg.x) * 4ul + ulong(sg)) * ulong(m.x * 576u);
  const ulong sg_off = ulong(sg) * 144ul;
  const float2 partial = trellis_chunk_576_2r<half4>(chunk, m.x, lane,
                                                     sorted_x_rot + ulong(s0) * 576ul + sg_off,
                                                     sorted_x_rot + ulong(s1) * 576ul + sg_off, exp_cb128k);
  threadgroup float2 red2[4][32];
  red2[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    const float2 sum = (red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane]) *
                       (float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
    gu_out[ulong(s0) * 2304ul + ulong(col)] = sum.x;
    gu_out[ulong(s1) * 2304ul + ulong(col)] = sum.y;
  }
}

kernel void fv51_moe_dn_1r_v4(const device uchar *dn_pay [[buffer(0)]],
                              const device half *dn_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device uint *sorted_routes [[buffer(4)]],
                              const device uint *route_rows [[buffer(5)]],
                              const device half4 *dn_rot [[buffer(6)]],
                              const constant half4 *exp_cb128k [[buffer(7)]],
                              device bfloat *expert_out [[buffer(8)]],
                              constant Fv51MoeParams &p [[buffer(9)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  const uint4 tile = moe_tiles[4u + tg.y];
  const uint expert = tile.x, sidx = tile.y;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(tg.x) * 2ul + ulong(sg)) * ulong(m.y * 576u);
  threadgroup float red[64];
  red[tid] = trellis_chunk_576_1r<float4>(chunk, m.y, lane, dn_rot + ulong(sidx) * 288ul + ulong(sg) * 144ul,
                                          exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    const uint dst_row = route_rows[sorted_routes[sidx]];
    expert_out[ulong(dst_row) * 2304ul + ulong(col)] =
        bfloat((red[lane] + red[lane + 32u]) * (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale));
  }
}

kernel void fv51_moe_dn_2r_v4(const device uchar *dn_pay [[buffer(0)]],
                              const device half *dn_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint4 *moe_tiles [[buffer(3)]],
                              const device uint *sorted_routes [[buffer(4)]],
                              const device uint *route_rows [[buffer(5)]],
                              const device half4 *dn_rot [[buffer(6)]],
                              const constant half4 *exp_cb128k [[buffer(7)]],
                              device bfloat *expert_out [[buffer(8)]],
                              constant Fv51MoeParams &p [[buffer(9)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[4u + total_routes + tg.y];
  const uint expert = tile.x, s0 = tile.y, s1 = tile.z;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint4 m = meta[expert];
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(tg.x) * 2ul + ulong(sg)) * ulong(m.y * 576u);
  const ulong sg_off = ulong(sg) * 144ul;
  const float2 partial = trellis_chunk_576_2r<float4>(chunk, m.y, lane,
                                                      dn_rot + ulong(s0) * 288ul + sg_off,
                                                      dn_rot + ulong(s1) * 288ul + sg_off, exp_cb128k);
  threadgroup float2 red2[2][32];
  red2[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    const uint col = tg.x * 32u + lane;
    const float2 sum = (red2[0][lane] + red2[1][lane]) *
                       (float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale);
    expert_out[ulong(route_rows[sorted_routes[s0]]) * 2304ul + ulong(col)] = bfloat(sum.x);
    expert_out[ulong(route_rows[sorted_routes[s1]]) * 2304ul + ulong(col)] = bfloat(sum.y);
  }
}

// Zero-a_stage, zero-threadgroup_barrier direct-A MoE MPP32 (4..32 contiguous routes).
kernel void fv51_moe_gu_mpp32_direct(const device uchar *gu_pay [[buffer(0)]],
                                     const device half *gu_al [[buffer(1)]],
                                     const device uint4 *meta [[buffer(2)]],
                                     const device uint4 *moe_tiles [[buffer(3)]],
                                     const device half *sorted_x_rot [[buffer(4)]],
                                     const constant half4 *exp_cb128k [[buffer(5)]],
                                     device float *gu_out [[buffer(6)]],
                                     constant Fv51MoeParams &p [[buffer(7)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[4u + 2u * total_routes + tg.y];
  const uint expert = tile.x, sidx_start = tile.y, live = tile.z;
  const uint row_blk = tg.x * 4u + sg;
  if (row_blk >= 72u || live == 0u) return;
  const uint4 m = meta[expert];
  const uint r = m.x;
  const ulong off = ulong(m.z);

  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup float tg_scale[4][32];
  tg_scale[sg][lane] = float(gu_al[ulong(expert) * 2304ul + ulong(row_blk * 32u + lane)]) * kTrellisScale;
  simdgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half *x_base = sorted_x_rot + ulong(sidx_start) * 2304ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    gu_out[ulong(sidx_start + m_idx) * 2304ul + ulong(row_blk * 32u + c_local)] = val * tg_scale[sg][c_local];
  };
  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint c = 0u; c < 4u; ++c) {
      const device uchar *chunk = gu_pay + off + (ulong(row_blk) * 4ul + ulong(c)) * ulong(r * 576u);
      trellis_walk_chunk_576_grp(chunk, r, lane,
                                 [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                     __attribute__((always_inline)) {
                                   trellis_store4_signed(s0, exp_cb128k, b4 + 0u);
                                   trellis_store4_signed(s1, exp_cb128k, b4 + 4u);
                                   trellis_store4_signed(s2, exp_cb128k, b4 + 8u);
                                   trellis_store4_signed(s3, exp_cb128k, b4 + 12u);
                                   matmul_step(c * 576u + g * 64u);
                                 });
    }
  };
  if (live <= 8u) run_mpp_direct_a_small<2304u, 8>(x_base, b_own, step_fn, epilogue);
  else if (live <= 16u) run_mpp_direct_a_small<2304u, 16>(x_base, b_own, step_fn, epilogue);
  else run_mpp_direct_a_32<2304u>(x_base, b_own, step_fn, epilogue);
}

kernel void fv51_moe_dn_mpp32_direct(const device uchar *dn_pay [[buffer(0)]],
                                     const device half *dn_al [[buffer(1)]],
                                     const device uint4 *meta [[buffer(2)]],
                                     const device uint4 *moe_tiles [[buffer(3)]],
                                     const device uint *sorted_routes [[buffer(4)]],
                                     const device uint *route_rows [[buffer(5)]],
                                     const device half *dn_rot [[buffer(6)]],
                                     const constant half4 *exp_cb128k [[buffer(7)]],
                                     device bfloat *expert_out [[buffer(8)]],
                                     constant Fv51MoeParams &p [[buffer(9)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[4u + 2u * total_routes + tg.y];
  const uint expert = tile.x, sidx_start = tile.y, live = tile.z;
  const uint row_blk = tg.x * 4u + sg;
  if (row_blk >= 72u || live == 0u) return;
  const uint4 m = meta[expert];
  const uint r = m.y;
  const ulong off = ulong(m.w);

  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup uint tg_dst_row[32];
  threadgroup float tg_scale[4][32];
  if (tid < live) tg_dst_row[tid] = route_rows[sorted_routes[sidx_start + tid]];
  tg_scale[sg][lane] = float(dn_al[ulong(expert) * 2304ul + ulong(row_blk * 32u + lane)]) * kTrellisScale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const device half *x_base = dn_rot + ulong(sidx_start) * 1152ul;

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    expert_out[ulong(tg_dst_row[m_idx]) * 2304ul + ulong(row_blk * 32u + c_local)] =
        bfloat(val * tg_scale[sg][c_local]);
  };
  auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
    for (uint c = 0u; c < 2u; ++c) {
      const device uchar *chunk = dn_pay + off + (ulong(row_blk) * 2ul + ulong(c)) * ulong(r * 576u);
      trellis_walk_chunk_576_grp(chunk, r, lane,
                                 [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                     __attribute__((always_inline)) {
                                   trellis_store4_signed(s0, exp_cb128k, b4 + 0u);
                                   trellis_store4_signed(s1, exp_cb128k, b4 + 4u);
                                   trellis_store4_signed(s2, exp_cb128k, b4 + 8u);
                                   trellis_store4_signed(s3, exp_cb128k, b4 + 12u);
                                   matmul_step(c * 576u + g * 64u);
                                 });
    }
  };
  if (live <= 8u) run_mpp_direct_a_small<1152u, 8>(x_base, b_own, step_fn, epilogue);
  else if (live <= 16u) run_mpp_direct_a_small<1152u, 16>(x_base, b_own, step_fn, epilogue);
  else run_mpp_direct_a_32<1152u>(x_base, b_own, step_fn, epilogue);
}

