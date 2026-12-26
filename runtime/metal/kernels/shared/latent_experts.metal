#include "metal/abi/LatentExperts.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/latent_quant.h"
#include "metal/kernels/common/matmul_lanes.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float text_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float clamped_square(float x) {
  const float value = 16.0f * precise::tanh(max(0.0f, x) / 16.0f);
  return value * value;
}

inline uint text_stride(constant TextProjectionParams &p) { return p.stride ? p.stride : p.outputs; }

template<class OutT, uint Ep>
inline void text_store_ep(device OutT *dst, float s) {
  if constexpr (Ep == 1u) {
    *dst = OutT(clamped_square(float(bfloat(s))));
  } else if constexpr (Ep == 2u) {
    *dst = OutT(float(*dst) + float(bfloat(s)));
  } else {
    *dst = OutT(s);
  }
}

// High-bandwidth BF16/FP32 projection for decode/verify rows 1..4: each
// simdgroup evaluates 2 output columns simultaneously so input vectors
// x[0..Rows-1] are loaded once from L1 and reused in registers across both
// columns (455-498 GB/s).
template<uint Rows, class Store>
inline void text_project_dual_fn(device const bfloat *x, device const bfloat *weight, uint inputs, uint outputs,
                                 uint group, uint lane, uint sg, Store store) {
  const uint col0 = (group * 4u + sg) * 2u;
  if (col0 >= outputs) return;
  const bool has1 = (col0 + 1u) < outputs;
  const uint chunks = inputs / 8u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w0 = reinterpret_cast<device const uint4 *>(weight + ulong(col0) * inputs);
  device const uint4 *w1 = has1 ? reinterpret_cast<device const uint4 *>(weight + ulong(col0 + 1u) * inputs) : w0;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  for (uint j = lane; j < chunks; j += 32u) {
    const uint4 w0v = w0[j], w1v = w1[j];
    const float4 w0a = float4(as_type<bfloat4>(w0v.xy)), w0b = float4(as_type<bfloat4>(w0v.zw));
    const float4 w1a = float4(as_type<bfloat4>(w1v.xy)), w1b = float4(as_type<bfloat4>(w1v.zw));
    {
      const uint4 xv = xb[j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
      a0 += dot(xa, w0a) + dot(xb_, w0b);
      b0 += dot(xa, w1a) + dot(xb_, w1b);
    }
    if constexpr (Rows > 1u) {
      const uint4 xv = xb[chunks + j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
      a1 += dot(xa, w0a) + dot(xb_, w0b);
      b1 += dot(xa, w1a) + dot(xb_, w1b);
    }
    if constexpr (Rows > 2u) {
      const uint4 xv = xb[2u * chunks + j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
      a2 += dot(xa, w0a) + dot(xb_, w0b);
      b2 += dot(xa, w1a) + dot(xb_, w1b);
    }
    if constexpr (Rows > 3u) {
      const uint4 xv = xb[3u * chunks + j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
      a3 += dot(xa, w0a) + dot(xb_, w0b);
      b3 += dot(xa, w1a) + dot(xb_, w1b);
    }
  }
  {
    const float sa = simd_sum(a0), sb = simd_sum(b0);
    if (!lane) { store(0u, col0, sa); if (has1) store(0u, col0 + 1u, sb); }
  }
  if constexpr (Rows > 1u) {
    const float sa = simd_sum(a1), sb = simd_sum(b1);
    if (!lane) { store(1u, col0, sa); if (has1) store(1u, col0 + 1u, sb); }
  }
  if constexpr (Rows > 2u) {
    const float sa = simd_sum(a2), sb = simd_sum(b2);
    if (!lane) { store(2u, col0, sa); if (has1) store(2u, col0 + 1u, sb); }
  }
  if constexpr (Rows > 3u) {
    const float sa = simd_sum(a3), sb = simd_sum(b3);
    if (!lane) { store(3u, col0, sa); if (has1) store(3u, col0 + 1u, sb); }
  }
}

// High-bandwidth register GEMV for rows 5..8: 4 simdgroups x 1 output column
// per TG (grid = ceil(N/4)) keeps full 40-core occupancy even on narrow N=128..768
// and holds only Rows accumulators per thread (zero register spill).
template<uint Rows, class Store>
inline void text_project_single_fn(device const bfloat *x, device const bfloat *weight, uint inputs, uint outputs,
                                   uint group, uint lane, uint sg, Store store) {
  const uint col = group * 4u + sg;
  if (col >= outputs) return;
  const uint chunks = inputs / 8u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(col) * inputs);
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (uint j = lane; j < chunks; j += 32u) {
    const uint4 wv = w[j];
    const float4 wa = float4(as_type<bfloat4>(wv.xy)), wb = float4(as_type<bfloat4>(wv.zw));
    { const uint4 xv = xb[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    { const uint4 xv = xb[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    { const uint4 xv = xb[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    { const uint4 xv = xb[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    { const uint4 xv = xb[4u * chunks + j]; a4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    if constexpr (Rows > 5u) { const uint4 xv = xb[5u * chunks + j]; a5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    if constexpr (Rows > 6u) { const uint4 xv = xb[6u * chunks + j]; a6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    if constexpr (Rows > 7u) { const uint4 xv = xb[7u * chunks + j]; a7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
  }
  { const float s = simd_sum(a0); if (!lane) store(0u, col, s); }
  { const float s = simd_sum(a1); if (!lane) store(1u, col, s); }
  { const float s = simd_sum(a2); if (!lane) store(2u, col, s); }
  { const float s = simd_sum(a3); if (!lane) store(3u, col, s); }
  { const float s = simd_sum(a4); if (!lane) store(4u, col, s); }
  if constexpr (Rows > 5u) { const float s = simd_sum(a5); if (!lane) store(5u, col, s); }
  if constexpr (Rows > 6u) { const float s = simd_sum(a6); if (!lane) store(6u, col, s); }
  if constexpr (Rows > 7u) { const float s = simd_sum(a7); if (!lane) store(7u, col, s); }
}

template<uint Rows, class OutT, uint Ep>
inline void text_project_dual(device const bfloat *x, device const bfloat *weight, device OutT *y,
                              constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  text_project_dual_fn<Rows>(x, weight, p.inputs, p.outputs, group, lane, sg,
                             [&](uint r, uint c, float s) { text_store_ep<OutT, Ep>(y + ulong(r) * p.outputs + c, s); });
}

template<uint Rows, class OutT, uint Ep>
inline void text_project_single(device const bfloat *x, device const bfloat *weight, device OutT *y,
                                constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  text_project_single_fn<Rows>(x, weight, p.inputs, p.outputs, group, lane, sg,
                               [&](uint r, uint c, float s) { text_store_ep<OutT, Ep>(y + ulong(r) * p.outputs + c, s); });
}

template<uint Rows, class Out0, class Out1>
inline void text_project_split2(device const bfloat *x, device const bfloat *weight, device Out0 *y0, device Out1 *y1,
                                constant TextSplit2Params &p, uint group, uint lane, uint sg) {
  auto store = [&](uint r, uint c, float s) {
    if (c < p.out0) y0[ulong(r) * p.out0 + c] = Out0(s);
    else y1[ulong(r) * p.out1 + (c - p.out0)] = Out1(s);
  };
  if constexpr (Rows <= 4u) text_project_dual_fn<Rows>(x, weight, p.inputs, p.out0 + p.out1, group, lane, sg, store);
  else text_project_single_fn<Rows>(x, weight, p.inputs, p.out0 + p.out1, group, lane, sg, store);
}

template<uint Rows>
inline void text_project_split3(device const bfloat *x, device const bfloat *weight, device bfloat *y0,
                                device bfloat *y1, device bfloat *y2, constant TextSplit3Params &p, uint group,
                                uint lane, uint sg) {
  const uint split1 = p.out0 + p.out1;
  auto store = [&](uint r, uint c, float s) {
    if (c < p.out0) y0[ulong(r) * p.out0 + c] = bfloat(s);
    else if (c < split1) y1[ulong(r) * p.out1 + (c - p.out0)] = bfloat(s);
    else y2[ulong(r) * p.out2 + (c - split1)] = bfloat(s);
  };
  if constexpr (Rows <= 4u)
    text_project_dual_fn<Rows>(x, weight, p.inputs, split1 + p.out2, group, lane, sg, store);
  else
    text_project_single_fn<Rows>(x, weight, p.inputs, split1 + p.out2, group, lane, sg, store);
}

#define TEXT_PROJECT_DUAL(name, R, OutT, Ep) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device OutT *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project_dual<R, OutT, Ep>(x, weight, y, p, g, lane, sg); }
#define TEXT_PROJECT_SINGLE(name, R, OutT, Ep) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device OutT *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project_single<R, OutT, Ep>(x, weight, y, p, g, lane, sg); }
#define TEXT_PROJECT_SPLIT2(name, R, Out0, Out1) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device Out0 *y0 [[buffer(2)]], device Out1 *y1 [[buffer(3)]], \
                 constant TextSplit2Params &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_split2<R, Out0, Out1>(x, weight, y0, y1, p, g, lane, sg); }
#define TEXT_PROJECT_SPLIT3(name, R) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device bfloat *y0 [[buffer(2)]], device bfloat *y1 [[buffer(3)]], device bfloat *y2 [[buffer(4)]], \
                 constant TextSplit3Params &p [[buffer(5)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_split3<R>(x, weight, y0, y1, y2, p, g, lane, sg); }
TEXT_PROJECT_DUAL(text_project_bf16_r1, 1, bfloat, 0)
TEXT_PROJECT_DUAL(text_project_bf16_r2, 2, bfloat, 0)
TEXT_PROJECT_DUAL(text_project_bf16_r3, 3, bfloat, 0)
TEXT_PROJECT_DUAL(text_project_bf16_r4, 4, bfloat, 0)
TEXT_PROJECT_SINGLE(text_project_bf16_r5, 5, bfloat, 0)
TEXT_PROJECT_SINGLE(text_project_bf16_r6, 6, bfloat, 0)
TEXT_PROJECT_SINGLE(text_project_bf16_r7, 7, bfloat, 0)
TEXT_PROJECT_SINGLE(text_project_bf16_r8, 8, bfloat, 0)
TEXT_PROJECT_DUAL(text_project_bf16_relu2_r1, 1, bfloat, 1)
TEXT_PROJECT_DUAL(text_project_bf16_relu2_r2, 2, bfloat, 1)
TEXT_PROJECT_DUAL(text_project_bf16_relu2_r3, 3, bfloat, 1)
TEXT_PROJECT_DUAL(text_project_bf16_relu2_r4, 4, bfloat, 1)
TEXT_PROJECT_SINGLE(text_project_bf16_relu2_r5, 5, bfloat, 1)
TEXT_PROJECT_SINGLE(text_project_bf16_relu2_r6, 6, bfloat, 1)
TEXT_PROJECT_SINGLE(text_project_bf16_relu2_r7, 7, bfloat, 1)
TEXT_PROJECT_SINGLE(text_project_bf16_relu2_r8, 8, bfloat, 1)
TEXT_PROJECT_DUAL(text_project_bf16_add_r1, 1, bfloat, 2)
TEXT_PROJECT_DUAL(text_project_bf16_add_r2, 2, bfloat, 2)
TEXT_PROJECT_DUAL(text_project_bf16_add_r3, 3, bfloat, 2)
TEXT_PROJECT_DUAL(text_project_bf16_add_r4, 4, bfloat, 2)
TEXT_PROJECT_SINGLE(text_project_bf16_add_r5, 5, bfloat, 2)
TEXT_PROJECT_SINGLE(text_project_bf16_add_r6, 6, bfloat, 2)
TEXT_PROJECT_SINGLE(text_project_bf16_add_r7, 7, bfloat, 2)
TEXT_PROJECT_SINGLE(text_project_bf16_add_r8, 8, bfloat, 2)
TEXT_PROJECT_DUAL(text_project_f32_r1, 1, float, 0)
TEXT_PROJECT_DUAL(text_project_f32_r2, 2, float, 0)
TEXT_PROJECT_DUAL(text_project_f32_r3, 3, float, 0)
TEXT_PROJECT_DUAL(text_project_f32_r4, 4, float, 0)
TEXT_PROJECT_SINGLE(text_project_f32_r5, 5, float, 0)
TEXT_PROJECT_SINGLE(text_project_f32_r6, 6, float, 0)
TEXT_PROJECT_SINGLE(text_project_f32_r7, 7, float, 0)
TEXT_PROJECT_SINGLE(text_project_f32_r8, 8, float, 0)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r1, 1, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r2, 2, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r3, 3, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r4, 4, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r5, 5, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r6, 6, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r7, 7, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split_f32_bf16_r8, 8, float, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r1, 1, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r2, 2, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r3, 3, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r4, 4, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r5, 5, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r6, 6, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r7, 7, bfloat, bfloat)
TEXT_PROJECT_SPLIT2(text_project_bf16_split2_r8, 8, bfloat, bfloat)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r1, 1)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r2, 2)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r3, 3)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r4, 4)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r5, 5)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r6, 6)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r7, 7)
TEXT_PROJECT_SPLIT3(text_project_bf16_split3_r8, 8)

// ============================================================================
// Opt-in Q8_0 trunk projections (--weights auto): symmetric block-32 int8 codes
// with BF16 scales (1.0625 B/weight, <0.06% rel RMSE vs BF16).
// Unpacks 8 weights (2x char4) per step and reuses them in registers across all
// live rows (and loads each x quad once across dual columns) to avoid spill.
// ============================================================================

inline float q8_dot_block(device const uint4 *xq, uint4 w_lo, uint4 w_hi) {
  float s = 0.0f;
  { const uint4 xv = xq[0]; s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.x))) +
                                 dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.y))); }
  { const uint4 xv = xq[1]; s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.z))) +
                                 dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.w))); }
  { const uint4 xv = xq[2]; s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.x))) +
                                 dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.y))); }
  { const uint4 xv = xq[3]; s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.z))) +
                                 dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.w))); }
  return s;
}

template<uint Rows, class Store>
inline void text_project_q8_dual_fn(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                    uint inputs, uint outputs, uint group, uint lane, uint sg, Store store) {
  const uint col0 = (group * 4u + sg) * 2u;
  if (col0 >= outputs) return;
  const bool has1 = (col0 + 1u) < outputs;
  const uint blocks = inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w0 = reinterpret_cast<device const uint4 *>(codes + ulong(col0) * inputs);
  device const uint4 *w1 = has1 ? reinterpret_cast<device const uint4 *>(codes + ulong(col0 + 1u) * inputs) : w0;
  device const bfloat *s0 = scales + ulong(col0) * blocks;
  device const bfloat *s1 = has1 ? (scales + ulong(col0 + 1u) * blocks) : s0;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w0_lo = w0[j * 2u + 0u], w0_hi = w0[j * 2u + 1u];
    const uint4 w1_lo = w1[j * 2u + 0u], w1_hi = w1[j * 2u + 1u];
    const float sc0 = float(s0[j]), sc1 = float(s1[j]);
    float da0 = 0, da1 = 0, da2 = 0, da3 = 0;
    float db0 = 0, db1 = 0, db2 = 0, db3 = 0;
    const uint q0 = j * 4u;
    auto quad = [&](uint q, uint w0x, uint w0y, uint w1x, uint w1y) {
      const float4 w0a = float4(as_type<char4>(w0x)), w0b = float4(as_type<char4>(w0y));
      const float4 w1a = float4(as_type<char4>(w1x)), w1b = float4(as_type<char4>(w1y));
      {
        const uint4 xv = xb[q0 + q];
        const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
        da0 += dot(xa, w0a) + dot(xb_, w0b);
        db0 += dot(xa, w1a) + dot(xb_, w1b);
      }
      if constexpr (Rows > 1u) {
        const uint4 xv = xb[row_quads + q0 + q];
        const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
        da1 += dot(xa, w0a) + dot(xb_, w0b);
        db1 += dot(xa, w1a) + dot(xb_, w1b);
      }
      if constexpr (Rows > 2u) {
        const uint4 xv = xb[2u * row_quads + q0 + q];
        const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
        da2 += dot(xa, w0a) + dot(xb_, w0b);
        db2 += dot(xa, w1a) + dot(xb_, w1b);
      }
      if constexpr (Rows > 3u) {
        const uint4 xv = xb[3u * row_quads + q0 + q];
        const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb_ = float4(as_type<bfloat4>(xv.zw));
        da3 += dot(xa, w0a) + dot(xb_, w0b);
        db3 += dot(xa, w1a) + dot(xb_, w1b);
      }
    };
    quad(0u, w0_lo.x, w0_lo.y, w1_lo.x, w1_lo.y);
    quad(1u, w0_lo.z, w0_lo.w, w1_lo.z, w1_lo.w);
    quad(2u, w0_hi.x, w0_hi.y, w1_hi.x, w1_hi.y);
    quad(3u, w0_hi.z, w0_hi.w, w1_hi.z, w1_hi.w);
    a0 += da0 * sc0; b0 += db0 * sc1;
    if constexpr (Rows > 1u) { a1 += da1 * sc0; b1 += db1 * sc1; }
    if constexpr (Rows > 2u) { a2 += da2 * sc0; b2 += db2 * sc1; }
    if constexpr (Rows > 3u) { a3 += da3 * sc0; b3 += db3 * sc1; }
  }
  { const float sa = simd_sum(a0), sb = simd_sum(b0); if (!lane) { store(0u, col0, sa); if (has1) store(0u, col0 + 1u, sb); } }
  if constexpr (Rows > 1u) { const float sa = simd_sum(a1), sb = simd_sum(b1); if (!lane) { store(1u, col0, sa); if (has1) store(1u, col0 + 1u, sb); } }
  if constexpr (Rows > 2u) { const float sa = simd_sum(a2), sb = simd_sum(b2); if (!lane) { store(2u, col0, sa); if (has1) store(2u, col0 + 1u, sb); } }
  if constexpr (Rows > 3u) { const float sa = simd_sum(a3), sb = simd_sum(b3); if (!lane) { store(3u, col0, sa); if (has1) store(3u, col0 + 1u, sb); } }
}

template<uint Rows, class Store>
inline void text_project_q8_single_fn(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                      uint inputs, uint outputs, uint group, uint lane, uint sg, Store store) {
  const uint col = group * 4u + sg;
  if (col >= outputs) return;
  const uint blocks = inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(col) * inputs);
  device const bfloat *s = scales + ulong(col) * blocks;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
    const float sc = float(s[j]);
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
    const uint q0 = j * 4u;
    auto quad = [&](uint q, uint wx, uint wy) {
      const float4 wa = float4(as_type<char4>(wx)), wb = float4(as_type<char4>(wy));
      { const uint4 xv = xb[q0 + q]; d0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      { const uint4 xv = xb[row_quads + q0 + q]; d1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      { const uint4 xv = xb[2u * row_quads + q0 + q]; d2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      { const uint4 xv = xb[3u * row_quads + q0 + q]; d3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      { const uint4 xv = xb[4u * row_quads + q0 + q]; d4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if constexpr (Rows > 5u) { const uint4 xv = xb[5u * row_quads + q0 + q]; d5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if constexpr (Rows > 6u) { const uint4 xv = xb[6u * row_quads + q0 + q]; d6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if constexpr (Rows > 7u) { const uint4 xv = xb[7u * row_quads + q0 + q]; d7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    };
    quad(0u, w_lo.x, w_lo.y);
    quad(1u, w_lo.z, w_lo.w);
    quad(2u, w_hi.x, w_hi.y);
    quad(3u, w_hi.z, w_hi.w);
    a0 += d0 * sc; a1 += d1 * sc; a2 += d2 * sc; a3 += d3 * sc; a4 += d4 * sc;
    if constexpr (Rows > 5u) a5 += d5 * sc;
    if constexpr (Rows > 6u) a6 += d6 * sc;
    if constexpr (Rows > 7u) a7 += d7 * sc;
  }
  { const float v = simd_sum(a0); if (!lane) store(0u, col, v); }
  { const float v = simd_sum(a1); if (!lane) store(1u, col, v); }
  { const float v = simd_sum(a2); if (!lane) store(2u, col, v); }
  { const float v = simd_sum(a3); if (!lane) store(3u, col, v); }
  { const float v = simd_sum(a4); if (!lane) store(4u, col, v); }
  if constexpr (Rows > 5u) { const float v = simd_sum(a5); if (!lane) store(5u, col, v); }
  if constexpr (Rows > 6u) { const float v = simd_sum(a6); if (!lane) store(6u, col, v); }
  if constexpr (Rows > 7u) { const float v = simd_sum(a7); if (!lane) store(7u, col, v); }
}

template<uint Rows, class OutT, uint Ep>
inline void text_project_q8_ep(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                               device OutT *y, constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  auto store = [&](uint r, uint c, float s) { text_store_ep<OutT, Ep>(y + ulong(r) * text_stride(p) + c, s); };
  if constexpr (Rows <= 4u)
    text_project_q8_dual_fn<Rows>(x, codes, scales, p.inputs, p.outputs, group, lane, sg, store);
  else
    text_project_q8_single_fn<Rows>(x, codes, scales, p.inputs, p.outputs, group, lane, sg, store);
}

template<uint Rows>
inline void text_project_q8_split3_impl(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                        device bfloat *y0, device bfloat *y1, device bfloat *y2,
                                        constant TextSplit3Params &p, uint group, uint lane, uint sg) {
  const uint split1 = p.out0 + p.out1;
  auto store = [&](uint r, uint c, float s) {
    if (c < p.out0) y0[ulong(r) * p.out0 + c] = bfloat(s);
    else if (c < split1) y1[ulong(r) * p.out1 + (c - p.out0)] = bfloat(s);
    else y2[ulong(r) * p.out2 + (c - split1)] = bfloat(s);
  };
  if constexpr (Rows <= 4u)
    text_project_q8_dual_fn<Rows>(x, codes, scales, p.inputs, split1 + p.out2, group, lane, sg, store);
  else
    text_project_q8_single_fn<Rows>(x, codes, scales, p.inputs, split1 + p.out2, group, lane, sg, store);
}

#define TEXT_PROJECT_Q8(name, R, OutT, Ep) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const bfloat *scales [[buffer(2)]], device OutT *y [[buffer(3)]], \
                 constant TextProjectionParams &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_q8_ep<R, OutT, Ep>(x, codes, scales, y, p, g, lane, sg); }
#define TEXT_PROJECT_Q8_SPLIT3(name, R) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const bfloat *scales [[buffer(2)]], device bfloat *y0 [[buffer(3)]], \
                 device bfloat *y1 [[buffer(4)]], device bfloat *y2 [[buffer(5)]], \
                 constant TextSplit3Params &p [[buffer(6)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_q8_split3_impl<R>(x, codes, scales, y0, y1, y2, p, g, lane, sg); }
TEXT_PROJECT_Q8(text_project_q8_r1, 1, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_r2, 2, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_r3, 3, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_r4, 4, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r1, 1, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r2, 2, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r3, 3, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r4, 4, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r5, 5, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r6, 6, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r7, 7, float, 0)
TEXT_PROJECT_Q8(text_project_q8_f32_r8, 8, float, 0)
TEXT_PROJECT_Q8(text_project_q8_r5, 5, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_r6, 6, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_r7, 7, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_r8, 8, bfloat, 0)
TEXT_PROJECT_Q8(text_project_q8_relu2_r1, 1, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r2, 2, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r3, 3, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r4, 4, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r5, 5, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r6, 6, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r7, 7, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_relu2_r8, 8, bfloat, 1)
TEXT_PROJECT_Q8(text_project_q8_add_r1, 1, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r2, 2, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r3, 3, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r4, 4, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r5, 5, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r6, 6, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r7, 7, bfloat, 2)
TEXT_PROJECT_Q8(text_project_q8_add_r8, 8, bfloat, 2)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r1, 1)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r2, 2)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r3, 3)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r4, 4)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r5, 5)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r6, 6)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r7, 7)
TEXT_PROJECT_Q8_SPLIT3(text_project_q8_split3_r8, 8)

// Long prefills share one expansion across all row tiles. Match the tiled
// path's rounding to BF16 after multiplying by the block's scale.
kernel void text_unpack_q8(device const char4 *codes [[buffer(0)]], device const bfloat *scales [[buffer(1)]],
                           device bfloat4 *weights [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  weights[i] = bfloat4(float4(codes[i]) * float(scales[i / 8]));
}

// Q8_0 prefill MPP tile (M in {16, 64}, N=64, K=64, 4 SGs):
// 8 KiB single-buffered BF16 weight stage + software-pipelined prefetch.
template<ushort M, ushort N, ushort SGs, uint Ep = 0u, class OutT>
inline void text_project_q8_tile_impl(device bfloat *x, device const uchar *codes, device const bfloat *scales,
                                      device OutT *y, constant TextProjectionParams &p,
                                      threadgroup bfloat *w_stage, uint2 g, uint tid) {
  const uint c0 = g.x * uint(N);
  const uint r0 = g.y * M;
  if (r0 >= p.rows || c0 >= p.outputs) return;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), int(M)}, array<int, 2>{1, int(p.inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(w_stage, dextents<int, 2>{64, int(N)}, array<int, 2>{1, 64});
  auto b = bt.template slice<64, N>(0, 0);
  constexpr auto desc = matmul2d_descriptor(M, N, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(a.template slice<64, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const uint col_local = tid >> 1;
  const uint half_k = tid & 1u;
  const uint blocks = p.inputs / 32u;
  const ulong row_idx = ulong(c0 + col_local);
  device const uint4 *w_q = reinterpret_cast<device const uint4 *>(codes + row_idx * p.inputs);
  device const bfloat *s_row = scales + row_idx * blocks;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(w_stage + col_local * 64u + half_k * 32u);
  const uint steps = p.inputs / 64u;

  uint4 lo = w_q[half_k * 2u + 0u];
  uint4 hi = w_q[half_k * 2u + 1u];
  bfloat sc_bf = s_row[half_k];

  for (uint s = 0; s < steps; ++s) {
    const float fsc = float(sc_bf);
    dst[0] = bfloat4(float4(as_type<char4>(lo.x)) * fsc);
    dst[1] = bfloat4(float4(as_type<char4>(lo.y)) * fsc);
    dst[2] = bfloat4(float4(as_type<char4>(lo.z)) * fsc);
    dst[3] = bfloat4(float4(as_type<char4>(lo.w)) * fsc);
    dst[4] = bfloat4(float4(as_type<char4>(hi.x)) * fsc);
    dst[5] = bfloat4(float4(as_type<char4>(hi.y)) * fsc);
    dst[6] = bfloat4(float4(as_type<char4>(hi.z)) * fsc);
    dst[7] = bfloat4(float4(as_type<char4>(hi.w)) * fsc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) {
      const uint blk = (s + 1u) * 2u + half_k;
      lo = w_q[blk * 2u + 0u];
      hi = w_q[blk * 2u + 1u];
      sc_bf = s_row[blk];
    }
    auto as = a.template slice<64, M>(int(s * 64u), 0);
    op.run(as, b, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint row = r0 + uint(idx[1]);
    if (row < p.rows) text_store_ep<OutT, Ep>(y + ulong(row) * text_stride(p) + c0 + uint(idx[0]), acc[i]);
  }
}

kernel void text_project_q8_m16(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat w_stage[64 * 64]; // 8 KiB
  text_project_q8_tile_impl<16, 64, 4, 0>(x, codes, scales, y, p, w_stage, g, tid);
}

kernel void text_project_q8_m64(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat w_stage[64 * 64]; // 8 KiB
  text_project_q8_tile_impl<64, 64, 4, 0>(x, codes, scales, y, p, w_stage, g, tid);
}

// The router's logits of a prompt chunk.
kernel void text_project_q8_f32_m64(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                    device const bfloat *scales [[buffer(2)]], device float *y [[buffer(3)]],
                                    constant TextProjectionParams &p [[buffer(4)]],
                                    uint2 g [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat w_stage[64 * 64]; // 8 KiB
  text_project_q8_tile_impl<64, 64, 4, 0>(x, codes, scales, y, p, w_stage, g, tid);
}

template <class T>
__attribute__((always_inline)) inline void text_int8_put(thread T &ct, int base, uint word) {
  const char4 quad = as_type<char4>(word);
  ct[base] = quad.x;
  ct[base + 1] = quad.y;
  ct[base + 2] = quad.z;
  ct[base + 3] = quad.w;
}

inline uint2 text_int8_walk(uint at, uint2 grid, uint down) {
  const uint block = at / (down * grid.x);
  const uint height = min(down, grid.y - block * down);
  const uint i = at - block * down * grid.x;
  return uint2(i / height, block * down + i % height);
}

// Dynamic per-64 INT8 activation quantizer directly into the tiled NAX layout.
// Grid: { inputs / 128, storage_rows / 8, 1 }, Threadgroup: { 256, 1, 1 } (8 simdgroups).
kernel void text_quantize_x_per64(device const bfloat4 *input [[buffer(0)]],
                                  device uint *codes [[buffer(1)]],
                                  device float *scales [[buffer(2)]],
                                  constant TextInt8QuantParams &p [[buffer(3)]],
                                  uint2 tid [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tid.y * 8u + sg;
  if (row >= p.storage_rows) return;
  const uint word = tid.x * 32u + lane;
  const uint words = p.inputs / 4u;
  if (word >= words) return;

  const uint groups32 = p.inputs / 32u;
  const uint groups64 = p.inputs / 64u;
  if (row >= p.rows) {
    codes[text_int8_tiles_codes(groups32, row, 4u * word) / 4u] = 0u;
    if ((lane & 15u) == 0u) {
      scales[text_int8_tiles_scale64(groups64, row, (4u * word) / 64u)] = 0.0f;
    }
    return;
  }

  const bfloat4 x = input[ulong(row) * words + word];
  const float4 v = float4(x);
  const float4 mag = fabs(v);
  float largest = max(max(mag.x, mag.y), max(mag.z, mag.w));
  uint faulty = uint(int8_activation_not_finite(x));
#pragma unroll
  for (ushort step = 1; step < 16; step *= 2) {
    largest = max(largest, simd_shuffle_xor(largest, step));
    faulty |= simd_shuffle_xor(faulty, step);
  }
  const Int8Block block = int8_activation_block(largest);
  const int4 q = int8_activation_code(v, block.inverse);

  codes[text_int8_tiles_codes(groups32, row, 4u * word) / 4u] = as_type<uint>(char4(q));
  if ((lane & 15u) == 0u) {
    scales[text_int8_tiles_scale64(groups64, row, (4u * word) / 64u)] =
        as_type<float>(int8_activation_bits(block.scale, !faulty));
  }
}

// Direct INT8xINT8->INT32 NAX GEMM on split Q8_0 weights (int8 codes[N][K] + BF16
// scales[N][K/32]) with per-64 INT8 activations -> FP32 scale fold (Apple10/Apple11).
// Threadgroup: 8 simdgroups (256 threads) = stack=4 (128 rows) x across=2 (64 cols).
kernel void text_project_q8_int8(device const char *row_codes [[buffer(0)]],
                                 device const float *row_scales [[buffer(1)]],
                                 device const char *w_codes [[buffer(2)]],
                                 device const bfloat *w_scales [[buffer(3)]],
                                 device bfloat *output [[buffer(4)]],
                                 constant TextInt8GemmParams &p [[buffer(5)]],
                                 uint tg_id [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int kFragRows = int(TEXT_INT8_FRAG_ROWS);
  constexpr int kFragN = int(TEXT_INT8_FRAG_N);
  constexpr int kElements = 16;
  constexpr ushort kRuns = 2;
  constexpr int kStageGroups = 8; // 256 K per stage

  alignas(16) threadgroup float sw_stage[2][TEXT_INT8_ACROSS][kStageGroups][kFragN]; // 4 KiB

  const uint col_tiles = p.outputs / TEXT_INT8_TILE_N;
  const uint row_tiles = (p.rows + TEXT_INT8_TILE_M - 1u) / TEXT_INT8_TILE_M;
  if (tg_id >= col_tiles * row_tiles) return;

  const uint2 group = text_int8_walk(tg_id, uint2(col_tiles, row_tiles), p.walk_tgs);
  const uint sg_col = sg & 1u;
  const uint sg_row = sg >> 1;
  const uint col0 = (group.x * TEXT_INT8_ACROSS + sg_col) * TEXT_INT8_FRAG_N;
  const uint row0 = (group.y * TEXT_INT8_STACK + sg_row) * TEXT_INT8_ROWS;
  const bool live = row0 < p.rows;

  const int groups = int(p.inputs / 32u);
  const uint groups32 = p.inputs / 32u;
  const uint groups64 = p.inputs / 64u;
  const ushort2 coord = MatmulLaneQuads::at(lane);

  constexpr auto desc_set = matmul2d_descriptor(
      kFragRows, kFragN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op_set.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op_set.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  float sums0[kElements];
  float sums1[kElements];
#pragma unroll
  for (int e = 0; e < kElements; ++e) {
    sums0[e] = 0.0f;
    sums1[e] = 0.0f;
  }

  const uint safe_row = live ? row0 : 0u;
  device const uint4 *a_codes =
      reinterpret_cast<device const uint4 *>(row_codes) +
      text_int8_tiles_codes(groups32, safe_row + coord.y, coord.x) / 16u;
  device const float4 *a_scales =
      reinterpret_cast<device const float4 *>(row_scales) +
      text_int8_tiles_scale64(groups64, safe_row + coord.y, 0u) / 4u;

  const ulong stride_k = ulong(p.inputs);
  device const char *wc0 = w_codes + ulong(col0 + coord.y + 0u) * stride_k + coord.x;
  device const char *wc1 = w_codes + ulong(col0 + coord.y + 8u) * stride_k + coord.x;
  device const char *wc2 = w_codes + ulong(col0 + coord.y + 16u) * stride_k + coord.x;
  device const char *wc3 = w_codes + ulong(col0 + coord.y + 24u) * stride_k + coord.x;

  device const uint4 *ws_lane = reinterpret_cast<device const uint4 *>(w_scales + ulong(col0 + lane) * groups32);

  const auto stage_scales = [&](int stage_idx, int buf) __attribute__((always_inline)) {
    if (sg_row == 0u) {
      const uint4 raw = ws_lane[stage_idx];
      const bfloat2 p0 = as_type<bfloat2>(raw.x);
      const bfloat2 p1 = as_type<bfloat2>(raw.y);
      const bfloat2 p2 = as_type<bfloat2>(raw.z);
      const bfloat2 p3 = as_type<bfloat2>(raw.w);
      sw_stage[buf][sg_col][0][lane] = float(p0.x);
      sw_stage[buf][sg_col][1][lane] = float(p0.y);
      sw_stage[buf][sg_col][2][lane] = float(p1.x);
      sw_stage[buf][sg_col][3][lane] = float(p1.y);
      sw_stage[buf][sg_col][4][lane] = float(p2.x);
      sw_stage[buf][sg_col][5][lane] = float(p2.y);
      sw_stage[buf][sg_col][6][lane] = float(p3.x);
      sw_stage[buf][sg_col][7][lane] = float(p3.y);
    }
  };

  struct WeightTile {
    uint2 q0, q1, q2, q3;
  };
  struct ActTile {
    uint4 t0, t1;
  };

  const auto load_w = [&](int g) __attribute__((always_inline)) {
    const ulong off = ulong(g) * 32u;
    const auto pair_at = [&](device const char *base) __attribute__((always_inline)) {
      return uint2(*reinterpret_cast<device const uint *>(base + off),
                   *reinterpret_cast<device const uint *>(base + off + 16u));
    };
    return WeightTile{pair_at(wc0), pair_at(wc1), pair_at(wc2), pair_at(wc3)};
  };

  const auto load_a = [&](int g) __attribute__((always_inline)) {
    return ActTile{a_codes[g * 64], a_codes[g * 64 + 1]};
  };

  const int num_stages = groups / kStageGroups;
  stage_scales(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  WeightTile w_ahead = {};
  ActTile a_ahead = {};
  if (live) {
    w_ahead = load_w(0);
    a_ahead = load_a(0);
  }

#pragma clang loop unroll(disable)
  for (int st = 0; st < num_stages; ++st) {
    const int cur_buf = st & 1;
    const int next_buf = cur_buf ^ 1;
    if (st + 1 < num_stages) {
      stage_scales(st + 1, next_buf);
    }
    if (live) {
      const int g_base = st * kStageGroups;
#pragma clang loop unroll(disable)
      for (int gl = 0; gl < kStageGroups; gl += 2) {
        const int g0 = g_base + gl;
        const float4 own = a_scales[(g0 >> 1) * 8];

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int g = g0 + sub;
          const int next_g = min(g + 1, groups - 1);
          const ActTile a_cur = a_ahead;
          const WeightTile w_cur = w_ahead;
          a_ahead = load_a(next_g);
          w_ahead = load_w(next_g);

          const float4 s0 = *reinterpret_cast<const threadgroup float4 *>(&sw_stage[cur_buf][sg_col][gl + sub][coord.x]);
          const float4 s1 =
              *reinterpret_cast<const threadgroup float4 *>(&sw_stage[cur_buf][sg_col][gl + sub][coord.x + 16]);

          text_int8_put(ct_b, 0, w_cur.q0.x);
          text_int8_put(ct_b, 16, w_cur.q0.y);
          text_int8_put(ct_b, 4, w_cur.q1.x);
          text_int8_put(ct_b, 20, w_cur.q1.y);
          text_int8_put(ct_b, 8, w_cur.q2.x);
          text_int8_put(ct_b, 24, w_cur.q2.y);
          text_int8_put(ct_b, 12, w_cur.q3.x);
          text_int8_put(ct_b, 28, w_cur.q3.y);

          text_int8_put(ct_a, 0, a_cur.t0.x);
          text_int8_put(ct_a, 4, a_cur.t0.y);
          text_int8_put(ct_a, 8, a_cur.t1.x);
          text_int8_put(ct_a, 12, a_cur.t1.y);
          op_set.run(ct_a, ct_b, acc0);

          text_int8_put(ct_a, 0, a_cur.t0.z);
          text_int8_put(ct_a, 4, a_cur.t0.w);
          text_int8_put(ct_a, 8, a_cur.t1.z);
          text_int8_put(ct_a, 12, a_cur.t1.w);
          op_set.run(ct_a, ct_b, acc1);

#pragma unroll
          for (int e = 0; e < kElements; ++e) {
            const float col_s = (e < 8) ? s0[e & 3] : s1[e & 3];
            const int row_sub = (e >> 2) & 1;
            sums0[e] = fma(own[row_sub] * col_s, float(acc0[e]), sums0[e]);
            sums1[e] = fma(own[2 + row_sub] * col_s, float(acc1[e]), sums1[e]);
          }
        }
      }
    }
    if (st + 1 < num_stages) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!live) return;
#pragma unroll
  for (ushort e = 0; e < kElements; ++e) {
    const uint2 off = MatmulLaneQuads::offset(e, kRuns);
    const uint r0 = row0 + coord.y + off.y;
    const uint r1 = r0 + uint(kFragRows);
    const uint col = col0 + coord.x + off.x;
    if (r0 < p.rows) output[ulong(r0) * p.outputs + col] = bfloat(sums0[e]);
    if (r1 < p.rows) output[ulong(r1) * p.outputs + col] = bfloat(sums1[e]);
  }
}

// Generic Q8_0 projection fallback for unaligned outputs or unpadded inputs.
template<class OutT>
inline void text_project_q8_generic_impl(device const bfloat *x, device const uchar *codes, device const bfloat *scales,
                                         device OutT *y, constant TextProjectionParams &p, uint2 group, uint lane,
                                         uint sg) {
  const uint col = group.x * 8u + sg;
  if (col >= p.outputs) return;
  const uint row0 = group.y * 8u;
  if (row0 >= p.rows) return;
  const uint live = min(8u, p.rows - row0);
  const uint blocks = p.inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x + ulong(row0) * p.inputs);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(col) * p.inputs);
  device const bfloat *s = scales + ulong(col) * blocks;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
    const float sc = float(s[j]);
    const uint q0 = j * 4u;
    a0 += q8_dot_block(xb + q0, w_lo, w_hi) * sc;
    if (live > 1u) a1 += q8_dot_block(xb + row_quads + q0, w_lo, w_hi) * sc;
    if (live > 2u) a2 += q8_dot_block(xb + 2u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 3u) a3 += q8_dot_block(xb + 3u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 4u) a4 += q8_dot_block(xb + 4u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 5u) a5 += q8_dot_block(xb + 5u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 6u) a6 += q8_dot_block(xb + 6u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 7u) a7 += q8_dot_block(xb + 7u * row_quads + q0, w_lo, w_hi) * sc;
  }
  { const float v = simd_sum(a0); if (!lane) y[ulong(row0 + 0u) * text_stride(p) + col] = OutT(v); }
  if (live > 1u) { const float v = simd_sum(a1); if (!lane) y[ulong(row0 + 1u) * text_stride(p) + col] = OutT(v); }
  if (live > 2u) { const float v = simd_sum(a2); if (!lane) y[ulong(row0 + 2u) * text_stride(p) + col] = OutT(v); }
  if (live > 3u) { const float v = simd_sum(a3); if (!lane) y[ulong(row0 + 3u) * text_stride(p) + col] = OutT(v); }
  if (live > 4u) { const float v = simd_sum(a4); if (!lane) y[ulong(row0 + 4u) * text_stride(p) + col] = OutT(v); }
  if (live > 5u) { const float v = simd_sum(a5); if (!lane) y[ulong(row0 + 5u) * text_stride(p) + col] = OutT(v); }
  if (live > 6u) { const float v = simd_sum(a6); if (!lane) y[ulong(row0 + 6u) * text_stride(p) + col] = OutT(v); }
  if (live > 7u) { const float v = simd_sum(a7); if (!lane) y[ulong(row0 + 7u) * text_stride(p) + col] = OutT(v); }
}

kernel void text_project_q8_bf16(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                 device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                 constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_q8_generic_impl(x, codes, scales, y, p, g, lane, sg);
}

kernel void text_project_q8_f32(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device float *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_q8_generic_impl(x, codes, scales, y, p, g, lane, sg);
}

// ============================================================================
// Trunk projections over native GGUF Q4_K and Q5_K rows (4.5 and 5.5 bits a
// weight). A block of 256 weights is its header (d, dmin and eight 6-bit
// scales and minimums), Q5_K's fifth bits, then the low nibbles, whose bytes
// hold one group of 32 in their low halves and the next in their high ones: a
// group unpacks as Q8_0's int8 codes do.
// ============================================================================
struct TrunkQ4K {
  enum : uint { Bytes = 144 };
  static void codes(device const uint4 *b, uint k, thread uint4 &lo, thread uint4 &hi) {
    const uint at = 1u + 2u * (k >> 1), shift = 4u * (k & 1u);
    lo = (b[at] >> shift) & 0x0F0F0F0Fu;
    hi = (b[at + 1u] >> shift) & 0x0F0F0F0Fu;
  }
};
struct TrunkQ5K {
  enum : uint { Bytes = 176 };
  static void codes(device const uint4 *b, uint k, thread uint4 &lo, thread uint4 &hi) {
    const uint at = 3u + 2u * (k >> 1), shift = 4u * (k & 1u);
    lo = ((b[at] >> shift) & 0x0F0F0F0Fu) | ((b[1] >> k) & 0x01010101u) << 4;
    hi = ((b[at + 1u] >> shift) & 0x0F0F0F0Fu) | ((b[2] >> k) & 0x01010101u) << 4;
  }
};

// The 32 weights of group j of a row, elements 4i..4i+3 in w[i].
template <class F> inline void trunk_group(device const uchar *row, uint j, thread float4 *w) {
  device const uint4 *b = reinterpret_cast<device const uint4 *>(row + (j >> 3) * F::Bytes);
  const QuantCoef c = quant_k4_coef(b[0], ushort(j & 7u));
  uint4 lo, hi;
  F::codes(b, j & 7u, lo, hi);
#pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    w[i] = fma(float4(as_type<uchar4>(lo[i])), c.s.x, c.m.x);
    w[4u + i] = fma(float4(as_type<uchar4>(hi[i])), c.s.x, c.m.x);
  }
}

// Weight c of a row.
template <class F> inline float trunk_weight(device const uchar *row, uint c) {
  device const uint4 *b = reinterpret_cast<device const uint4 *>(row + (c >> 8) * F::Bytes);
  const uint j = (c >> 5) & 7u;
  const QuantCoef k = quant_k4_coef(b[0], ushort(j));
  uint4 lo, hi;
  F::codes(b, j, lo, hi);
  const uint word = (c & 16u ? hi : lo)[(c >> 2) & 3u];
  return fma(float((word >> (8u * (c & 3u))) & 0xFFu), k.s.x, k.m.x);
}

// `Cols` output columns a simdgroup over `Rows` inputs, each weight group and
// each input loaded once. A group's weights are scaled eight at a time beside
// the rows that use them: 32 of them held as floats over every row spill.
template <class F, uint Rows, uint Cols, class Store>
inline void text_project_k_fn(device const bfloat *x, device const uchar *weight, uint inputs, uint outputs,
                              uint col0, uint lane, Store store) {
  if (col0 >= outputs) return;
  const uint groups = inputs / 32u;
  const ulong stride = ulong(inputs / 256u) * F::Bytes;
  device const uint4 *xq = reinterpret_cast<device const uint4 *>(x);
  float sum[Cols][Rows];
#pragma unroll
  for (uint c = 0; c < Cols; ++c)
#pragma unroll
    for (uint r = 0; r < Rows; ++r) sum[c][r] = 0.0f;
  for (uint j = lane; j < groups; j += 32u) {
    uint4 lo[Cols], hi[Cols];
    float scale[Cols], least[Cols];
#pragma unroll
    for (uint c = 0; c < Cols; ++c) {
      device const uint4 *b = reinterpret_cast<device const uint4 *>(
          weight + ulong(min(col0 + c, outputs - 1u)) * stride + (j >> 3) * F::Bytes);
      const QuantCoef k = quant_k4_coef(b[0], ushort(j & 7u));
      scale[c] = k.s.x;
      least[c] = k.m.x;
      F::codes(b, j & 7u, lo[c], hi[c]);
    }
#pragma unroll
    for (uint q = 0; q < 4u; ++q) {
      float4 wa[Cols], wb[Cols];
#pragma unroll
      for (uint c = 0; c < Cols; ++c) {
        const uint4 codes = q < 2u ? lo[c] : hi[c];
        const uint at = 2u * (q & 1u);
        wa[c] = fma(float4(as_type<uchar4>(codes[at])), scale[c], least[c]);
        wb[c] = fma(float4(as_type<uchar4>(codes[at + 1u])), scale[c], least[c]);
      }
#pragma unroll
      for (uint r = 0; r < Rows; ++r) {
        const uint4 bits = xq[(ulong(r) * groups + j) * 4u + q];
        const float4 xa = float4(as_type<bfloat4>(bits.xy)), xb = float4(as_type<bfloat4>(bits.zw));
#pragma unroll
        for (uint c = 0; c < Cols; ++c) sum[c][r] += dot(xa, wa[c]) + dot(xb, wb[c]);
      }
    }
  }
#pragma unroll
  for (uint c = 0; c < Cols; ++c)
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
      const float v = simd_sum(sum[c][r]);
      if (!lane && col0 + c < outputs) store(r, col0 + c, v);
    }
}

template <class F, uint Rows, class OutT, uint Ep>
kernel void text_project_k(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                           device OutT *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]],
                           uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_k_fn<F, Rows, 2>(x, weight, p.inputs, p.outputs, (g * 4u + sg) * 2u, lane,
                                   [&](uint r, uint c, float v) {
                                     text_store_ep<OutT, Ep>(y + ulong(r) * text_stride(p) + c, v);
                                   });
}

// Rows 9 and more without a tile of their own (an output count that is not a
// whole tile, or fp32 results), eight at a time.
template <class F, class OutT>
kernel void text_project_k_any(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                               device OutT *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]],
                               uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row0 = g.y * 8u;
  if (row0 >= p.rows) return;
  auto run = [&](auto one) {
    for (uint r = row0; r < min(p.rows, row0 + 8u); ++r) one(r);
  };
  run([&](uint r) {
    text_project_k_fn<F, 1, 1>(x + ulong(r) * p.inputs, weight, p.inputs, p.outputs, g.x * 8u + sg, lane,
                               [&](uint, uint c, float v) { y[ulong(r) * text_stride(p) + c] = OutT(v); });
  });
}

// The unpacked matrix of text_unpack_q8, four weights a thread.
template <class F>
kernel void text_unpack_k(device const uchar *weight [[buffer(0)]], device bfloat4 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
  const uint j = i / 8u, at = i % 8u;
  device const uint4 *b = reinterpret_cast<device const uint4 *>(weight + ulong(j >> 3) * F::Bytes);
  const QuantCoef c = quant_k4_coef(b[0], ushort(j & 7u));
  uint4 lo, hi;
  F::codes(b, j & 7u, lo, hi);
  out[i] = bfloat4(fma(float4(as_type<uchar4>(at < 4u ? lo[at] : hi[at - 4u])), c.s.x, c.m.x));
}

// The delta projection on the Neural Engine (ops/AneDelta.cpp): its weights in
// fp16, four a thread, from the rows as text_unpack_k and text_unpack_q8 read
// them, and the transposes of its input and output.
template <class F>
kernel void ane_delta_stage_k(device const uchar *weight [[buffer(0)]], device half4 *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
  const uint j = i / 8u, at = i % 8u;
  device const uint4 *b = reinterpret_cast<device const uint4 *>(weight + ulong(j >> 3) * F::Bytes);
  const QuantCoef c = quant_k4_coef(b[0], ushort(j & 7u));
  uint4 lo, hi;
  F::codes(b, j & 7u, lo, hi);
  out[i] = half4(fma(float4(as_type<uchar4>(at < 4u ? lo[at] : hi[at - 4u])), c.s.x, c.m.x));
}

kernel void ane_delta_stage_q8(device const char4 *codes [[buffer(0)]], device const bfloat *scales [[buffer(1)]],
                               device half4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  out[i] = half4(float4(codes[i]) * float(scales[i / 8]));
}

// 32 x 32 tiles of rows x channels, 32 x 8 threads each, as ane_ffn_pack.
kernel void ane_delta_in(device const bfloat *input [[buffer(0)]], device half *out [[buffer(1)]],
                         constant AneDeltaParams &p [[buffer(2)]], uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup half staged[32][33];
  const uint row = tile.x * 32u, channel = tile.y * 32u;
  for (uint j = position.y; j < 32u; j += 8u)
    staged[j][position.x] = half(float(input[ulong(row + j) * p.width + channel + position.x]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < 32u; j += 8u)
    out[ulong(channel + j) * p.stride + row + position.x] = staged[position.x][j];
}

kernel void ane_delta_out(device const half *channels [[buffer(0)]], device bfloat *out [[buffer(1)]],
                          constant AneDeltaParams &p [[buffer(2)]], uint2 tile [[threadgroup_position_in_grid]],
                          uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup half staged[32][33];
  const uint row = tile.x * 32u, channel = tile.y * 32u;
  for (uint j = position.y; j < 32u; j += 8u)
    staged[j][position.x] = channels[ulong(channel + j) * p.stride + row + position.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < 32u; j += 8u)
    out[ulong(row + j) * p.width + p.first + channel + position.x] = bfloat(float(staged[position.x][j]));
}

#define ANE_DELTA_STAGE(F, f)                                                                                         \
  template [[host_name("ane_delta_stage_" f)]] kernel decltype(ane_delta_stage_k<F>) ane_delta_stage_k<F>;
ANE_DELTA_STAGE(TrunkQ4K, "q4k")
ANE_DELTA_STAGE(TrunkQ5K, "q5k")
#undef ANE_DELTA_STAGE

// text_project_q8_tile_impl over F's rows.
template <class F, ushort M>
kernel void text_project_k_tile(device bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                                device bfloat *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]],
                                uint2 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  constexpr ushort N = 64;
  alignas(16) threadgroup bfloat stage[64 * 64];
  const uint c0 = g.x * uint(N), r0 = g.y * M;
  if (r0 >= p.rows || c0 >= p.outputs) return;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), int(M)}, array<int, 2>{1, int(p.inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(stage, dextents<int, 2>{64, int(N)}, array<int, 2>{1, 64});
  auto b = bt.template slice<64, N>(0, 0);
  constexpr auto desc = matmul2d_descriptor(M, N, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(a.template slice<64, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  const uint col = tid >> 1, half_k = tid & 1u;
  device const uchar *row = weight + ulong(c0 + col) * (p.inputs / 256u) * F::Bytes;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(stage + col * 64u + half_k * 32u);
  for (uint s = 0; s < p.inputs / 64u; ++s) {
    float4 w[8];
    trunk_group<F>(row, s * 2u + half_k, w);
#pragma unroll
    for (uint i = 0; i < 8u; ++i) dst[i] = bfloat4(w[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto as = a.template slice<64, M>(int(s * 64u), 0);
    op.run(as, b, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint r = r0 + uint(idx[1]);
    if (r < p.rows) y[ulong(r) * text_stride(p) + c0 + uint(idx[0])] = bfloat(acc[i]);
  }
}

#define TEXT_K_ROWS(F, f, R)                                                                                        \
  template [[host_name("text_project_" f "_r" #R)]] kernel decltype(text_project_k<F, R, bfloat, 0>)                \
      text_project_k<F, R, bfloat, 0>;                                                                              \
  template [[host_name("text_project_" f "_f32_r" #R)]] kernel decltype(text_project_k<F, R, float, 0>)             \
      text_project_k<F, R, float, 0>;                                                                               \
  template [[host_name("text_project_" f "_relu2_r" #R)]] kernel decltype(text_project_k<F, R, bfloat, 1>)          \
      text_project_k<F, R, bfloat, 1>;                                                                              \
  template [[host_name("text_project_" f "_add_r" #R)]] kernel decltype(text_project_k<F, R, bfloat, 2>)            \
      text_project_k<F, R, bfloat, 2>;
#define TEXT_K(F, f)                                                                                                \
  TEXT_K_ROWS(F, f, 1) TEXT_K_ROWS(F, f, 2) TEXT_K_ROWS(F, f, 3) TEXT_K_ROWS(F, f, 4)                               \
  TEXT_K_ROWS(F, f, 5) TEXT_K_ROWS(F, f, 6) TEXT_K_ROWS(F, f, 7) TEXT_K_ROWS(F, f, 8)                               \
  template [[host_name("text_project_" f "_bf16")]] kernel decltype(text_project_k_any<F, bfloat>)                  \
      text_project_k_any<F, bfloat>;                                                                                \
  template [[host_name("text_project_" f "_f32")]] kernel decltype(text_project_k_any<F, float>)                    \
      text_project_k_any<F, float>;                                                                                 \
  template [[host_name("text_unpack_" f)]] kernel decltype(text_unpack_k<F>) text_unpack_k<F>;                      \
  template [[host_name("text_project_" f "_m16")]] kernel decltype(text_project_k_tile<F, 16>)                      \
      text_project_k_tile<F, 16>;                                                                                   \
  template [[host_name("text_project_" f "_m64")]] kernel decltype(text_project_k_tile<F, 64>)                      \
      text_project_k_tile<F, 64>;
TEXT_K(TrunkQ4K, "q4k")
TEXT_K(TrunkQ5K, "q5k")
#undef TEXT_K
#undef TEXT_K_ROWS

// MPP 8x64x128 tile for rows 5..15 (438 GB/s, single weight pass per 8 rows).
kernel void text_project_bf16_mpp8(device bfloat *x [[buffer(0)]], device bfloat *weight [[buffer(1)]],
                                   device bfloat *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]],
                                   uint2 g [[threadgroup_position_in_grid]]) {
  const uint r0 = g.y * 8u;
  const uint c0 = g.x * 64u;
  if (r0 >= p.rows || c0 >= p.outputs) return;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), 8}, array<int, 2>{1, int(p.inputs)});
  auto b = tensor(weight + ulong(c0) * p.inputs, dextents<int, 2>{int(p.inputs), 64}, array<int, 2>{1, int(p.inputs)});
  constexpr auto desc = matmul2d_descriptor(8, 64, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto a0 = a.template slice<128, 8>(0, 0);
  auto b0 = b.template slice<128, 64>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint k = 0; k < p.inputs; k += 128u) {
    auto as = a.template slice<128, 8>(int(k), 0);
    auto bs = b.template slice<128, 64>(int(k), 0);
    op.run(as, bs, acc);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint row = r0 + uint(idx[1]);
    if (row < p.rows) y[ulong(row) * p.outputs + c0 + uint(idx[0])] = bfloat(acc[i]);
  }
}

// Generic projection for unaligned inputs (e.g. Pixtral 588) or fp32 outputs.
template<class T>
inline void text_project(device const bfloat *x, device const bfloat *weight, device T *y,
                         constant TextProjectionParams &p, uint2 group, uint lane, uint sg) {
  const uint column = group.x * 8 + sg;
  if (column >= p.outputs) return;
  const uint row0 = group.y * 8;
  if (row0 >= p.rows) return;
  const uint live = min(8u, p.rows - row0);
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if ((p.inputs & 7u) == 0u) {
    const uint chunks = p.inputs / 8;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(column) * p.inputs);
    device const uint4 *xb = reinterpret_cast<device const uint4 *>(x + ulong(row0) * p.inputs);
    for (uint j = lane; j < chunks; j += 32) {
      const uint4 wv = w[j];
      const float4 wa = float4(as_type<bfloat4>(wv.xy));
      const float4 wb = float4(as_type<bfloat4>(wv.zw));
      { const uint4 xv = xb[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 1u) { const uint4 xv = xb[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 2u) { const uint4 xv = xb[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 3u) { const uint4 xv = xb[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 4u) { const uint4 xv = xb[4u * chunks + j]; a4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 5u) { const uint4 xv = xb[5u * chunks + j]; a5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 6u) { const uint4 xv = xb[6u * chunks + j]; a6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      if (live > 7u) { const uint4 xv = xb[7u * chunks + j]; a7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
    }
  } else {
    const uint width = p.inputs / 4;
    device const bfloat4 *w = reinterpret_cast<device const bfloat4 *>(weight + ulong(column) * p.inputs);
    device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x + ulong(row0) * p.inputs);
    for (uint j = lane; j < width; j += 32) {
      const float4 wv = float4(w[j]);
      a0 += dot(float4(x4[j]), wv);
      if (live > 1u) a1 += dot(float4(x4[width + j]), wv);
      if (live > 2u) a2 += dot(float4(x4[2u * width + j]), wv);
      if (live > 3u) a3 += dot(float4(x4[3u * width + j]), wv);
      if (live > 4u) a4 += dot(float4(x4[4u * width + j]), wv);
      if (live > 5u) a5 += dot(float4(x4[5u * width + j]), wv);
      if (live > 6u) a6 += dot(float4(x4[6u * width + j]), wv);
      if (live > 7u) a7 += dot(float4(x4[7u * width + j]), wv);
    }
  }
  { const float s = simd_sum(a0); if (!lane) y[ulong(row0 + 0u) * p.outputs + column] = T(s); }
  if (live > 1u) { const float s = simd_sum(a1); if (!lane) y[ulong(row0 + 1u) * p.outputs + column] = T(s); }
  if (live > 2u) { const float s = simd_sum(a2); if (!lane) y[ulong(row0 + 2u) * p.outputs + column] = T(s); }
  if (live > 3u) { const float s = simd_sum(a3); if (!lane) y[ulong(row0 + 3u) * p.outputs + column] = T(s); }
  if (live > 4u) { const float s = simd_sum(a4); if (!lane) y[ulong(row0 + 4u) * p.outputs + column] = T(s); }
  if (live > 5u) { const float s = simd_sum(a5); if (!lane) y[ulong(row0 + 5u) * p.outputs + column] = T(s); }
  if (live > 6u) { const float s = simd_sum(a6); if (!lane) y[ulong(row0 + 6u) * p.outputs + column] = T(s); }
  if (live > 7u) { const float s = simd_sum(a7); if (!lane) y[ulong(row0 + 7u) * p.outputs + column] = T(s); }
}

#define TEXT_PROJECT(name, type) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device type *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project(x, weight, y, p, g, lane, sg); }
TEXT_PROJECT(text_project_bf16, bfloat)
TEXT_PROJECT(text_project_f32, float)

inline bool text_token_allowed(uint col, uint allow_mask) {
  if (col >= 1000u || (allow_mask & TEXT_ALLOW_ALL)) return true;
  if (col == 2u) return (allow_mask & TEXT_ALLOW_END) != 0u;
  if (col == 35u) return (allow_mask & TEXT_ALLOW_END_THINK) != 0u;
  if (col == 9u) return (allow_mask & TEXT_ALLOW_CALL) != 0u;
  if (col == 32u) return (allow_mask & TEXT_ALLOW_ARGS) != 0u;
  return false;
}

inline float text_gumbel(ulong seed, uint col) {
  ulong z = seed ^ (ulong(col) * 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= (z >> 31);
  const float u = (float(uint(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
  return -log(-log(u));
}

// Up to eight rows share each BF16 weight load, fused with per-threadgroup argmax
// so greedy verification emits token IDs instead of materializing full logits.
kernel void text_project_argmax(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                                device float *best_values [[buffer(2)]], device uint *best_indices [[buffer(3)]],
                                constant TextArgmaxParams &p [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  const uint chunks = p.inputs / 8;
  const uint live = min(8u, p.rows);
  const uint groups = (p.outputs + 63u) / 64u;
  device const uint4 *x_base = reinterpret_cast<device const uint4 *>(x);
  if (!lane) {
    for (uint r = 0; r < live; ++r) {
      sg_val[r][sg] = -INFINITY;
      sg_idx[r][sg] = UINT_MAX;
    }
  }
  uint any_allow = p.allow_mask;
  if (!any_allow) {
    for (uint r = 0; r < live; ++r) any_allow |= p.row_masks[r];
  }
  auto update_row = [&](uint r, float val, uint column) {
    if (!lane) {
      const uint mask = p.allow_mask ? p.allow_mask : p.row_masks[r];
      if (!text_token_allowed(column, mask)) return;
      const float cur = sg_val[r][sg];
      if (!isfinite(val)) {
        sg_val[r][sg] = INFINITY;
        sg_idx[r][sg] = UINT_MAX;
      } else if (cur != INFINITY && (val > cur || (val == cur && column < sg_idx[r][sg]))) {
        sg_val[r][sg] = val;
        sg_idx[r][sg] = column;
      }
    }
  };
  for (uint k = 0; k < 8; ++k) {
    const uint column = group * 64 + k * 8 + sg;
    if (column >= p.outputs) break;
    if (!text_token_allowed(column, any_allow)) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(column) * p.inputs);
    if (live <= 4u) {
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (uint j = lane; j < chunks; j += 32) {
        const uint4 wv = w[j];
        const float4 wa = float4(as_type<bfloat4>(wv.xy));
        const float4 wb = float4(as_type<bfloat4>(wv.zw));
        { const uint4 xv = x_base[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 1u) { const uint4 xv = x_base[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 2u) { const uint4 xv = x_base[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 3u) { const uint4 xv = x_base[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      }
      update_row(0, simd_sum(a0), column);
      if (live > 1u) update_row(1, simd_sum(a1), column);
      if (live > 2u) update_row(2, simd_sum(a2), column);
      if (live > 3u) update_row(3, simd_sum(a3), column);
    } else {
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (uint j = lane; j < chunks; j += 32) {
        const uint4 wv = w[j];
        const float4 wa = float4(as_type<bfloat4>(wv.xy));
        const float4 wb = float4(as_type<bfloat4>(wv.zw));
        { const uint4 xv = x_base[j]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[chunks + j]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[2u * chunks + j]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[3u * chunks + j]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        { const uint4 xv = x_base[4u * chunks + j]; a4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 5u) { const uint4 xv = x_base[5u * chunks + j]; a5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 6u) { const uint4 xv = x_base[6u * chunks + j]; a6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 7u) { const uint4 xv = x_base[7u * chunks + j]; a7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      }
      update_row(0, simd_sum(a0), column);
      update_row(1, simd_sum(a1), column);
      update_row(2, simd_sum(a2), column);
      update_row(3, simd_sum(a3), column);
      update_row(4, simd_sum(a4), column);
      if (live > 5u) update_row(5, simd_sum(a5), column);
      if (live > 6u) update_row(6, simd_sum(a6), column);
      if (live > 7u) update_row(7, simd_sum(a7), column);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < live) {
    float v = sg_val[lane][0];
    uint idx = sg_idx[lane][0];
    for (uint s = 1; s < 8; ++s) {
      const float sv = sg_val[lane][s];
      const uint si = sg_idx[lane][s];
      if (sv == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sv > v || (sv == v && si < idx))) {
        v = sv;
        idx = si;
      }
    }
    best_values[lane * groups + group] = v;
    best_indices[lane * groups + group] = idx;
  }
}

template<uint Rows>
inline void text_project_q8_argmax_rows(device const uint4 *x_base, device const uchar *codes,
                                        device const bfloat *scales, uint inputs, uint outputs, uint blocks,
                                        uint row_quads, uint group, uint lane, uint sg, uint any_allow,
                                        constant TextArgmaxParams &p, threadgroup float (&sg_val)[8][8],
                                        threadgroup uint (&sg_idx)[8][8]) {
  auto update_row = [&](uint r, float val, uint column) {
    if (!lane) {
      const uint mask = p.allow_mask ? p.allow_mask : p.row_masks[r];
      if (!text_token_allowed(column, mask)) return;
      const float cur = sg_val[r][sg];
      if (!isfinite(val)) {
        sg_val[r][sg] = INFINITY;
        sg_idx[r][sg] = UINT_MAX;
      } else if (cur != INFINITY && (val > cur || (val == cur && column < sg_idx[r][sg]))) {
        sg_val[r][sg] = val;
        sg_idx[r][sg] = column;
      }
    }
  };
  for (uint k = 0; k < 8u; ++k) {
    const uint column = group * 64u + k * 8u + sg;
    if (column >= outputs) break;
    if (!text_token_allowed(column, any_allow)) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(column) * inputs);
    device const bfloat *s = scales + ulong(column) * blocks;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
      const float sc = float(s[j]);
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      const uint q0 = j * 4u;
      auto quad = [&](uint q, uint wx, uint wy) {
        const float4 wa = float4(as_type<char4>(wx)), wb = float4(as_type<char4>(wy));
        {
          const uint4 xv = x_base[q0 + q];
          d0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
        if constexpr (Rows > 1u) {
          const uint4 xv = x_base[row_quads + q0 + q];
          d1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
        if constexpr (Rows > 2u) {
          const uint4 xv = x_base[2u * row_quads + q0 + q];
          d2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
        if constexpr (Rows > 3u) {
          const uint4 xv = x_base[3u * row_quads + q0 + q];
          d3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
        }
      };
      quad(0u, w_lo.x, w_lo.y);
      quad(1u, w_lo.z, w_lo.w);
      quad(2u, w_hi.x, w_hi.y);
      quad(3u, w_hi.z, w_hi.w);
      a0 += d0 * sc;
      if constexpr (Rows > 1u) a1 += d1 * sc;
      if constexpr (Rows > 2u) a2 += d2 * sc;
      if constexpr (Rows > 3u) a3 += d3 * sc;
    }
    update_row(0, simd_sum(a0), column);
    if constexpr (Rows > 1u) update_row(1, simd_sum(a1), column);
    if constexpr (Rows > 2u) update_row(2, simd_sum(a2), column);
    if constexpr (Rows > 3u) update_row(3, simd_sum(a3), column);
  }
}

kernel void text_project_q8_argmax(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                   device const bfloat *scales [[buffer(2)]], device float *best_values [[buffer(3)]],
                                   device uint *best_indices [[buffer(4)]], constant TextArgmaxParams &p [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  const uint blocks = p.inputs / 32u;
  const uint row_quads = blocks * 4u;
  const uint live = min(8u, p.rows);
  const uint groups = (p.outputs + 63u) / 64u;
  device const uint4 *x_base = reinterpret_cast<device const uint4 *>(x);
  if (!lane) {
    for (uint r = 0; r < live; ++r) {
      sg_val[r][sg] = -INFINITY;
      sg_idx[r][sg] = UINT_MAX;
    }
  }
  uint any_allow = p.allow_mask;
  if (!any_allow) {
    for (uint r = 0; r < live; ++r) any_allow |= p.row_masks[r];
  }
  if (live == 1u) {
    text_project_q8_argmax_rows<1>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else if (live == 2u) {
    text_project_q8_argmax_rows<2>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else if (live == 3u) {
    text_project_q8_argmax_rows<3>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else if (live == 4u) {
    text_project_q8_argmax_rows<4>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, p, sg_val, sg_idx);
  } else {
    auto update_row = [&](uint r, float val, uint column) {
      if (!lane) {
        const uint mask = p.allow_mask ? p.allow_mask : p.row_masks[r];
        if (!text_token_allowed(column, mask)) return;
        const float cur = sg_val[r][sg];
        if (!isfinite(val)) {
          sg_val[r][sg] = INFINITY;
          sg_idx[r][sg] = UINT_MAX;
        } else if (cur != INFINITY && (val > cur || (val == cur && column < sg_idx[r][sg]))) {
          sg_val[r][sg] = val;
          sg_idx[r][sg] = column;
        }
      }
    };
    for (uint k = 0; k < 8; ++k) {
      const uint column = group * 64u + k * 8u + sg;
      if (column >= p.outputs) break;
      if (!text_token_allowed(column, any_allow)) continue;
      device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(column) * p.inputs);
      device const bfloat *s = scales + ulong(column) * blocks;
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (uint j = lane; j < blocks; j += 32u) {
        const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
        const float sc = float(s[j]);
        const uint q0 = j * 4u;
        a0 += q8_dot_block(x_base + q0, w_lo, w_hi) * sc;
        a1 += q8_dot_block(x_base + row_quads + q0, w_lo, w_hi) * sc;
        a2 += q8_dot_block(x_base + 2u * row_quads + q0, w_lo, w_hi) * sc;
        a3 += q8_dot_block(x_base + 3u * row_quads + q0, w_lo, w_hi) * sc;
        a4 += q8_dot_block(x_base + 4u * row_quads + q0, w_lo, w_hi) * sc;
        if (live > 5u) a5 += q8_dot_block(x_base + 5u * row_quads + q0, w_lo, w_hi) * sc;
        if (live > 6u) a6 += q8_dot_block(x_base + 6u * row_quads + q0, w_lo, w_hi) * sc;
        if (live > 7u) a7 += q8_dot_block(x_base + 7u * row_quads + q0, w_lo, w_hi) * sc;
      }
      update_row(0, simd_sum(a0), column);
      update_row(1, simd_sum(a1), column);
      update_row(2, simd_sum(a2), column);
      update_row(3, simd_sum(a3), column);
      update_row(4, simd_sum(a4), column);
      if (live > 5u) update_row(5, simd_sum(a5), column);
      if (live > 6u) update_row(6, simd_sum(a6), column);
      if (live > 7u) update_row(7, simd_sum(a7), column);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < live) {
    float v = sg_val[lane][0];
    uint idx = sg_idx[lane][0];
    for (uint s = 1; s < 8; ++s) {
      const float sv = sg_val[lane][s];
      const uint si = sg_idx[lane][s];
      if (sv == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sv > v || (sv == v && si < idx))) {
        v = sv;
        idx = si;
      }
    }
    best_values[lane * groups + group] = v;
    best_indices[lane * groups + group] = idx;
  }
}

// Draft-only symmetric Q4_0 shadow LM head (32-element blocks, signed offset +8,
// bfloat16 block scale): 3.7x smaller than BF16 for MTP draft proposals while
// target verification remains exact Q8/BF16. Supports both greedy argmax and
// GPU Gumbel-max sampling with optional float32 draft logits output.
kernel void text_project_q4_argmax(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                   device const bfloat *scales [[buffer(2)]], device float *best_values [[buffer(3)]],
                                   device uint *best_indices [[buffer(4)]], device float *logits_out [[buffer(5)]],
                                   constant TextArgmaxParams &p [[buffer(6)]],
                                   uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  const uint blocks = p.inputs / 32;
  device const uint4 *x_quads = reinterpret_cast<device const uint4 *>(x);
  const ulong seed = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32);
  float best = -INFINITY;
  uint best_col = UINT_MAX;
  auto update_col = [&](uint column, float val, bool allowed) {
    if (!lane) {
      if (p.write_logits) logits_out[column] = val;
      if (allowed) {
        const float score = p.inv_temperature > 0.0f ? (val * p.inv_temperature + text_gumbel(seed, column)) : val;
        if (score > best || (score == best && column < best_col)) {
          best = score;
          best_col = column;
        }
      }
    }
  };
  for (uint k = 0; k < 8u; k += 2u) {
    const uint c0 = group * 64u + k * 8u + sg;
    const uint c1 = c0 + 8u;
    const bool valid0 = c0 < p.outputs;
    const bool valid1 = c1 < p.outputs;
    if (!valid0) break;
    const bool allow0 = text_token_allowed(c0, p.allow_mask);
    const bool allow1 = valid1 && text_token_allowed(c1, p.allow_mask);
    const bool run0 = allow0 || p.write_logits;
    const bool run1 = valid1 && (allow1 || p.write_logits);
    if (!run0 && !run1) continue;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(codes + ulong(c0) * (p.inputs / 2u));
    device const bfloat *s0 = scales + ulong(c0) * blocks;
    if (run0 && run1) {
      device const uint4 *w1 = reinterpret_cast<device const uint4 *>(codes + ulong(c1) * (p.inputs / 2u));
      device const bfloat *s1 = scales + ulong(c1) * blocks;
      float acc0 = 0.0f, acc1 = 0.0f;
      for (uint j = lane; j < blocks; j += 32u) {
        const uint4 wq0 = w0[j], wq1 = w1[j];
        const float sc0 = float(s0[j]), sc1 = float(s1[j]);
        float bd0 = 0.0f, bd1 = 0.0f;
        float xsum = 0.0f;
#pragma unroll
        for (uint q = 0; q < 4u; ++q) {
          const uint4 xv = x_quads[j * 4u + q];
          const float4 xa = float4(as_type<bfloat4>(xv.xy));
          const float4 xb = float4(as_type<bfloat4>(xv.zw));
          xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
          const uint b0 = wq0[q];
          bd0 += dot(xa, float4(b0 & 15u, (b0 >> 4) & 15u, (b0 >> 8) & 15u, (b0 >> 12) & 15u)) +
                 dot(xb, float4((b0 >> 16) & 15u, (b0 >> 20) & 15u, (b0 >> 24) & 15u, (b0 >> 28) & 15u));
          const uint b1 = wq1[q];
          bd1 += dot(xa, float4(b1 & 15u, (b1 >> 4) & 15u, (b1 >> 8) & 15u, (b1 >> 12) & 15u)) +
                 dot(xb, float4((b1 >> 16) & 15u, (b1 >> 20) & 15u, (b1 >> 24) & 15u, (b1 >> 28) & 15u));
        }
        const float bias = 8.0f * xsum;
        acc0 += (bd0 - bias) * sc0;
        acc1 += (bd1 - bias) * sc1;
      }
      update_col(c0, simd_sum(acc0), allow0);
      update_col(c1, simd_sum(acc1), allow1);
    } else {
      const uint col = run0 ? c0 : c1;
      const bool allow = run0 ? allow0 : allow1;
      device const uint4 *w_blocks = reinterpret_cast<device const uint4 *>(codes + ulong(col) * (p.inputs / 2u));
      device const bfloat *s_blocks = scales + ulong(col) * blocks;
      float acc = 0.0f;
      for (uint j = lane; j < blocks; j += 32u) {
        const uint4 wq = w_blocks[j];
        const float sc = float(s_blocks[j]);
        float bd = 0.0f, xsum = 0.0f;
#pragma unroll
        for (uint q = 0; q < 4u; ++q) {
          const uint4 xv = x_quads[j * 4u + q];
          const float4 xa = float4(as_type<bfloat4>(xv.xy));
          const float4 xb = float4(as_type<bfloat4>(xv.zw));
          xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
          const uint bits = wq[q];
          bd += dot(xa, float4(bits & 15u, (bits >> 4) & 15u, (bits >> 8) & 15u, (bits >> 12) & 15u)) +
                dot(xb, float4((bits >> 16) & 15u, (bits >> 20) & 15u, (bits >> 24) & 15u, (bits >> 28) & 15u));
        }
        acc += (bd - 8.0f * xsum) * sc;
      }
      update_col(col, simd_sum(acc), allow);
    }
  }
  if (!lane) {
    sg_val[sg] = best;
    sg_idx[sg] = best_col;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane) {
    float v = sg_val[0];
    uint idx = sg_idx[0];
    for (uint s = 1; s < 8; ++s) {
      if (sg_val[s] > v || (sg_val[s] == v && sg_idx[s] < idx)) {
        v = sg_val[s];
        idx = sg_idx[s];
      }
    }
    best_values[group] = v;
    best_indices[group] = idx;
  }
}

// Batched draft-only Q4_0 shadow LM head: up to 8 concurrent lanes share a single
// Q4 weight pass with per-row allow masks, temperatures, seeds, and optional logits.
// Specializes 2..4 rows (zero inner branches, factored block scale) vs 5..8 rows.
template<uint Live>
inline void q4_batch_column(device const uint4 *x_quads, device const uint4 *w_blocks,
                            device const bfloat *s_blocks, uint blocks, uint row_quads,
                            uint lane, thread float (&vals)[Live]) {
#pragma unroll
  for (uint r = 0; r < Live; ++r) vals[r] = 0.0f;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 wq = w_blocks[j];
    const float sc = float(s_blocks[j]);
    float bd[Live];
#pragma unroll
    for (uint r = 0; r < Live; ++r) bd[r] = 0.0f;
#pragma unroll
    for (uint q = 0; q < 4u; ++q) {
      const uint bits = wq[q];
      const float4 wa = float4(int(bits & 15u) - 8, int((bits >> 4) & 15u) - 8,
                               int((bits >> 8) & 15u) - 8, int((bits >> 12) & 15u) - 8);
      const float4 wb = float4(int((bits >> 16) & 15u) - 8, int((bits >> 20) & 15u) - 8,
                               int((bits >> 24) & 15u) - 8, int((bits >> 28) & 15u) - 8);
      const uint idx = j * 4u + q;
#pragma unroll
      for (uint r = 0; r < Live; ++r) {
        const uint4 xv = x_quads[r * row_quads + idx];
        bd[r] += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
      }
    }
#pragma unroll
    for (uint r = 0; r < Live; ++r) vals[r] += bd[r] * sc;
  }
}

kernel void text_project_q4_argmax_batch(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                         device const bfloat *scales [[buffer(2)]], device float *best_values [[buffer(3)]],
                                         device uint *best_indices [[buffer(4)]], device float *logits_out [[buffer(5)]],
                                         device const TextDraftRowParams *row_params [[buffer(6)]],
                                         constant TextArgmaxParams &p [[buffer(7)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  const uint blocks = p.inputs / 32u;
  const uint row_quads = blocks * 4u;
  const uint live = min(8u, p.rows);
  const uint groups = (p.outputs + 63u) / 64u;
  device const uint4 *x_quads = reinterpret_cast<device const uint4 *>(x);
  if (!lane) {
    for (uint r = 0; r < live; ++r) {
      sg_val[r][sg] = -INFINITY;
      sg_idx[r][sg] = UINT_MAX;
    }
  }
  uint any_allow = 0u;
  bool any_write = false;
  for (uint r = 0; r < live; ++r) {
    any_allow |= row_params[r].allow_mask;
    any_write = any_write || (row_params[r].write_logits != 0u);
  }
  auto finish_row = [&](uint r, float sum, uint column) {
    const float val = simd_sum(sum);
    if (!lane) {
      const TextDraftRowParams rp = row_params[r];
      if (rp.write_logits) logits_out[ulong(r) * p.outputs + column] = val;
      if (text_token_allowed(column, rp.allow_mask)) {
        const ulong seed = ulong(rp.seed_lo) | (ulong(rp.seed_hi) << 32);
        const float score = rp.inv_temperature > 0.0f ? (val * rp.inv_temperature + text_gumbel(seed, column)) : val;
        if (score > sg_val[r][sg] || (score == sg_val[r][sg] && column < sg_idx[r][sg])) {
          sg_val[r][sg] = score;
          sg_idx[r][sg] = column;
        }
      }
    }
  };
  for (uint k = 0; k < 8u; ++k) {
    const uint column = group * 64u + k * 8u + sg;
    if (column >= p.outputs) break;
    if (!any_write && !text_token_allowed(column, any_allow)) continue;
    device const uint4 *w_blocks = reinterpret_cast<device const uint4 *>(codes + ulong(column) * (p.inputs / 2u));
    device const bfloat *s_blocks = scales + ulong(column) * blocks;
    if (live == 2u) {
      float vals[2];
      q4_batch_column<2>(x_quads, w_blocks, s_blocks, blocks, row_quads, lane, vals);
      finish_row(0u, vals[0], column);
      finish_row(1u, vals[1], column);
    } else if (live == 3u) {
      float vals[3];
      q4_batch_column<3>(x_quads, w_blocks, s_blocks, blocks, row_quads, lane, vals);
      finish_row(0u, vals[0], column);
      finish_row(1u, vals[1], column);
      finish_row(2u, vals[2], column);
    } else if (live == 4u) {
      float vals[4];
      q4_batch_column<4>(x_quads, w_blocks, s_blocks, blocks, row_quads, lane, vals);
      finish_row(0u, vals[0], column);
      finish_row(1u, vals[1], column);
      finish_row(2u, vals[2], column);
      finish_row(3u, vals[3], column);
    } else {
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (uint j = lane; j < blocks; j += 32u) {
        const uint4 wq = w_blocks[j];
        const float sc = float(s_blocks[j]);
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
#pragma unroll
        for (uint q = 0; q < 4u; ++q) {
          const uint bits = wq[q];
          const float4 wa = float4(int(bits & 15u) - 8, int((bits >> 4) & 15u) - 8,
                                   int((bits >> 8) & 15u) - 8, int((bits >> 12) & 15u) - 8);
          const float4 wb = float4(int((bits >> 16) & 15u) - 8, int((bits >> 20) & 15u) - 8,
                                   int((bits >> 24) & 15u) - 8, int((bits >> 28) & 15u) - 8);
          const uint idx = j * 4u + q;
          { const uint4 xv = x_quads[idx]; b0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 1u) { const uint4 xv = x_quads[row_quads + idx]; b1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 2u) { const uint4 xv = x_quads[2u * row_quads + idx]; b2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 3u) { const uint4 xv = x_quads[3u * row_quads + idx]; b3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 4u) { const uint4 xv = x_quads[4u * row_quads + idx]; b4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 5u) { const uint4 xv = x_quads[5u * row_quads + idx]; b5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 6u) { const uint4 xv = x_quads[6u * row_quads + idx]; b6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
          if (live > 7u) { const uint4 xv = x_quads[7u * row_quads + idx]; b7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        }
        a0 += b0 * sc;
        if (live > 1u) a1 += b1 * sc;
        if (live > 2u) a2 += b2 * sc;
        if (live > 3u) a3 += b3 * sc;
        if (live > 4u) a4 += b4 * sc;
        if (live > 5u) a5 += b5 * sc;
        if (live > 6u) a6 += b6 * sc;
        if (live > 7u) a7 += b7 * sc;
      }
      const float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
      for (uint r = 0; r < live; ++r) finish_row(r, vals[r], column);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < live) {
    float v = sg_val[lane][0];
    uint idx = sg_idx[lane][0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[lane][s] > v || (sg_val[lane][s] == v && sg_idx[lane][s] < idx)) {
        v = sg_val[lane][s];
        idx = sg_idx[lane][s];
      }
    }
    best_values[lane * groups + group] = v;
    best_indices[lane * groups + group] = idx;
  }
}

// GPU candidate filtering & exact partition-function reduction for sampled
// (temperature > 0) target and draft logits: eliminates 262K-element CPU scans.
kernel void text_logits_row_max(device const float *logits [[buffer(0)]],
                                device const TextLogitsFilterRow *rows [[buffer(1)]],
                                device float *group_max [[buffer(2)]],
                                constant TextLogitsFilterParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  const uint row = group.y;
  const uint g = group.x;
  const uint mask = rows[row].allow_mask;
  device const float *row_logits = logits + ulong(row) * p.outputs;
  float best = -INFINITY;
  const uint stride = p.groups * 256u;
  for (uint col = g * 256u + tid; col < p.outputs; col += stride) {
    if (!text_token_allowed(col, mask)) continue;
    const float v = row_logits[col];
    if (!isfinite(v)) best = INFINITY;
    else if (best != INFINITY && v > best) best = v;
  }
  const float gb = simd_max(best);
  if (!lane) sg_val[sg] = gb;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[s] == INFINITY) v = INFINITY;
      else if (v != INFINITY && sg_val[s] > v) v = sg_val[s];
    }
    group_max[ulong(row) * p.groups + g] = v;
  }
}

kernel void text_logits_max_reduce(device const float *group_max [[buffer(0)]],
                                   device TextLogitsSummary *summaries [[buffer(1)]],
                                   constant TextLogitsFilterParams &p [[buffer(2)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  const uint row = group.y;
  device const float *gm = group_max + ulong(row) * p.groups;
  float best = -INFINITY;
  for (uint i = tid; i < p.groups; i += 256u) {
    const float v = gm[i];
    if (v == INFINITY) best = INFINITY;
    else if (best != INFINITY && v > best) best = v;
  }
  const float gb = simd_max(best);
  if (!lane) sg_val[sg] = gb;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[s] == INFINITY) v = INFINITY;
      else if (v != INFINITY && sg_val[s] > v) v = sg_val[s];
    }
    summaries[row].max_val = v;
    summaries[row].nonfinite = (v == INFINITY) ? 1u : 0u;
    summaries[row].count = 0u;
    summaries[row].overflow = 0u;
  }
}

kernel void text_logits_row_filter(device const float *logits [[buffer(0)]],
                                   device const TextLogitsFilterRow *rows [[buffer(1)]],
                                   device TextLogitsSummary *summaries [[buffer(2)]],
                                   device float *tg_sums [[buffer(3)]],
                                   device TextCandidate *candidates [[buffer(4)]],
                                   constant TextLogitsFilterParams &p [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_sum[8];
  const uint row = group.y;
  const uint g = group.x;
  const float max_val = summaries[row].max_val;
  if (summaries[row].nonfinite || !isfinite(max_val)) {
    if (!tid) tg_sums[ulong(row) * p.groups + g] = 0.0f;
    return;
  }
  const TextLogitsFilterRow fr = rows[row];
  const float cutoff = max_val + fr.cutoff_offset;
  device const float *row_logits = logits + ulong(row) * p.outputs;
  device atomic_uint *count_ptr = reinterpret_cast<device atomic_uint *>(&summaries[row].count);
  device atomic_uint *over_ptr = reinterpret_cast<device atomic_uint *>(&summaries[row].overflow);
  device TextCandidate *row_cands = candidates + ulong(row) * p.max_candidates;
  const uint stride = p.groups * 256u;
  const uint full_iters = (p.outputs + stride - 1u) / stride;
  float local_sum = 0.0f;
  for (uint it = 0; it < full_iters; ++it) {
    const uint col = it * stride + g * 256u + tid;
    const bool valid = (col < p.outputs) && text_token_allowed(col, fr.allow_mask);
    const float v = valid ? row_logits[col] : -INFINITY;
    const bool keep = valid && (v >= cutoff);
    if (keep && fr.inv_temperature > 0.0f) local_sum += exp((v - max_val) * fr.inv_temperature);
    if (fr.collect_candidates) {
      const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
      if (mask) {
        uint base = 0u;
        if (!lane) base = atomic_fetch_add_explicit(count_ptr, popcount(mask), memory_order_relaxed);
        base = simd_broadcast_first(base);
        if (keep) {
          const uint pos = base + popcount(mask & ((1u << lane) - 1u));
          if (pos < p.max_candidates) row_cands[pos] = TextCandidate{col, v};
          else atomic_store_explicit(over_ptr, 1u, memory_order_relaxed);
        }
      }
    }
  }
  const float ssum = simd_sum(local_sum);
  if (!lane) sg_sum[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float total = 0.0f;
    for (uint s = 0; s < 8u; ++s) total += sg_sum[s];
    tg_sums[ulong(row) * p.groups + g] = total;
  }
}

// Per-row masked argmax over materialized FP32 logits (for >8 verify rows or mixed masks).
kernel void text_logits_row_argmax(device const float *logits [[buffer(0)]], device const uint *row_masks [[buffer(1)]],
                                   device float *best_values [[buffer(2)]], device uint *best_indices [[buffer(3)]],
                                   constant TextLogitsArgmaxParams &p [[buffer(4)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  const uint row = group.y;
  const uint g = group.x;
  const uint mask = row_masks[row];
  device const float *row_logits = logits + ulong(row) * p.outputs;
  float best = -INFINITY;
  uint best_idx = UINT_MAX;
  const uint stride = p.groups * 256u;
  for (uint col = g * 256u + tid; col < p.outputs; col += stride) {
    if (!text_token_allowed(col, mask)) continue;
    const float v = row_logits[col];
    if (!isfinite(v)) {
      best = INFINITY;
      best_idx = UINT_MAX;
    } else if (best != INFINITY && (v > best || (v == best && col < best_idx))) {
      best = v;
      best_idx = col;
    }
  }
  const float group_best = simd_max(best);
  const uint group_idx = group_best == INFINITY ? UINT_MAX : simd_min(best == group_best ? best_idx : UINT_MAX);
  if (!lane) {
    sg_val[sg] = group_best;
    sg_idx[sg] = group_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    uint idx = sg_idx[0];
    for (uint s = 1; s < 8u; ++s) {
      if (sg_val[s] == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sg_val[s] > v || (sg_val[s] == v && sg_idx[s] < idx))) {
        v = sg_val[s];
        idx = sg_idx[s];
      }
    }
    best_values[ulong(row) * p.groups + g] = v;
    best_indices[ulong(row) * p.groups + g] = idx;
  }
}

kernel void prediction_argmax_pairs(device const float *values [[buffer(0)]], device const uint *indices [[buffer(1)]],
                                    device uint *out [[buffer(2)]], constant TextArgmaxReduceParams &p [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  const uint row = group.y;
  device const float *row_vals = values + ulong(row) * p.groups;
  device const uint *row_idxs = indices + ulong(row) * p.groups;
  float best = -INFINITY;
  uint best_idx = UINT_MAX;
  for (uint i = tid; i < p.groups; i += 256) {
    const float v = row_vals[i];
    const uint idx = row_idxs[i];
    if (v == INFINITY) {
      best = INFINITY;
      best_idx = UINT_MAX;
    } else if (best != INFINITY && (v > best || (v == best && idx < best_idx))) {
      best = v;
      best_idx = idx;
    }
  }
  const float group_best = simd_max(best);
  const uint group_idx = group_best == INFINITY ? UINT_MAX : simd_min(best == group_best ? best_idx : UINT_MAX);
  if (!lane) {
    sg_val[sg] = group_best;
    sg_idx[sg] = group_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float v = sg_val[0];
    uint idx = sg_idx[0];
    for (uint s = 1; s < 8; ++s) {
      if (sg_val[s] == INFINITY) {
        v = INFINITY;
        idx = UINT_MAX;
      } else if (v != INFINITY && (sg_val[s] > v || (sg_val[s] == v && sg_idx[s] < idx))) {
        v = sg_val[s];
        idx = sg_idx[s];
      }
    }
    out[row] = idx;
  }
}

kernel void wide_embed(device const uint *tokens [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                       device float *streams [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
  const float value = float(table[tokens[tid.y] * WIDE_WIDTH + tid.x]);
  for (uint j = 0; j < 3; ++j) streams[(tid.y * 3 + j) * WIDE_WIDTH + tid.x] = value;
}

template<typename ScaleT>
inline void wide_embed_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                               device float *streams, uint2 tid) {
  const ulong row = ulong(tokens[tid.y]);
  const float value = float(bfloat(float(codes[row * WIDE_WIDTH + tid.x]) *
                                   float(scales[row * (WIDE_WIDTH / 32u) + (tid.x >> 5)])));
  for (uint j = 0; j < 3; ++j) streams[(tid.y * 3 + j) * WIDE_WIDTH + tid.x] = value;
}

kernel void wide_embed_q8(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                          device const bfloat *scales [[buffer(2)]], device float *streams [[buffer(3)]],
                          uint2 tid [[thread_position_in_grid]]) {
  wide_embed_q8_impl(tokens, codes, scales, streams, tid);
}

kernel void wide_embed_q8_f16(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                              device const half *scales [[buffer(2)]], device float *streams [[buffer(3)]],
                              uint2 tid [[thread_position_in_grid]]) {
  wide_embed_q8_impl(tokens, codes, scales, streams, tid);
}

template<typename ScaleT>
inline void embed_rows_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                               device bfloat *out, uint2 tid) {
  const ulong row = ulong(tokens[tid.y]);
  out[ulong(tid.y) * WIDE_WIDTH + tid.x] =
      bfloat(float(codes[row * WIDE_WIDTH + tid.x]) * float(scales[row * (WIDE_WIDTH / 32u) + (tid.x >> 5)]));
}

kernel void embed_rows_q8(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                          device const bfloat *scales [[buffer(2)]], device bfloat *out [[buffer(3)]],
                          uint2 tid [[thread_position_in_grid]]) {
  embed_rows_q8_impl(tokens, codes, scales, out, tid);
}

kernel void embed_rows_q8_f16(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                              device const half *scales [[buffer(2)]], device bfloat *out [[buffer(3)]],
                              uint2 tid [[thread_position_in_grid]]) {
  embed_rows_q8_impl(tokens, codes, scales, out, tid);
}

// The same from a table of native Q4_K or Q5_K rows.
template <class F> inline float embed_k_value(device const uint *tokens, device const uchar *table, uint2 tid) {
  return float(bfloat(trunk_weight<F>(table + ulong(tokens[tid.y]) * (WIDE_WIDTH / 256u * F::Bytes), tid.x)));
}
template <class F>
kernel void wide_embed_k(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]],
                         device float *streams [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
  const float value = embed_k_value<F>(tokens, table, tid);
  for (uint j = 0; j < 3; ++j) streams[(tid.y * 3 + j) * WIDE_WIDTH + tid.x] = value;
}
template <class F>
kernel void embed_rows_k(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]],
                         device bfloat *out [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
  out[ulong(tid.y) * WIDE_WIDTH + tid.x] = bfloat(embed_k_value<F>(tokens, table, tid));
}
#define EMBED_K(F, Name)                                                                                        \
  template [[host_name("wide_embed_" Name)]] kernel decltype(wide_embed_k<F>) wide_embed_k<F>;                  \
  template [[host_name("embed_rows_" Name)]] kernel decltype(embed_rows_k<F>) embed_rows_k<F>;
EMBED_K(TrunkQ4K, "q4k")
EMBED_K(TrunkQ5K, "q5k")
#undef EMBED_K

inline float text_reduce(float sum, threadgroup float *partial, uint lane, uint sg) {
  const float local = simd_sum(sum);
  if (!lane) partial[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = 0;
  for (uint j = 0; j < 8; ++j) result += partial[j];
  return result;
}

kernel void wide_read_norm(device const float *streams [[buffer(0)]], device const bfloat *read [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *x [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  const float r0 = text_sigmoid(float(read[0]));
  const float r1 = text_sigmoid(float(read[1]));
  const float r2 = text_sigmoid(float(read[2]));
  constexpr uint kQuads = WIDE_WIDTH / 4u; // 768
  device const float4 *s0 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device const float4 *s1 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device const float4 *s2 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *n4 = reinterpret_cast<device const bfloat4 *>(norm);
  device bfloat4 *x4 = reinterpret_cast<device bfloat4 *>(x + ulong(row) * WIDE_WIDTH);
  float4 values[kQuads / 256u];
  float square = 0.0f;
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    const float4 v = float4(bfloat4(r0 * s0[q] + r1 * s1[q] + r2 * s2[q]));
    values[i] = v;
    square += dot(v, v);
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    x4[q] = bfloat4(values[i] * scale * float4(n4[q]));
  }
}

kernel void wide_write(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                       device const bfloat *write [[buffer(2)]], device const bfloat *retain [[buffer(3)]],
                       uint2 tid [[thread_position_in_grid]]) {
  const uint q = tid.x;
  const uint row = tid.y;
  const float4 y = float4(reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH)[q]);
  const float w0 = 2.0f * text_sigmoid(float(write[0]));
  const float w1 = 2.0f * text_sigmoid(float(write[1]));
  const float w2 = 2.0f * text_sigmoid(float(write[2]));
  const float k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0]));
  const float k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1]));
  const float k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  s0[q] = fma(s0[q], float4(k0), y * w0);
  s1[q] = fma(s1[q], float4(k1), y * w1);
  s2[q] = fma(s2[q], float4(k2), y * w2);
}

// Fused dual wide-residual read + RMSNorm: reads the 3 FP32 streams once to emit
// both shortcut and mixer/ffn inputs in one pass.
kernel void wide_read_norm_pair(device const float *streams [[buffer(0)]], device const bfloat *read_a [[buffer(1)]],
                                device const bfloat *norm_a [[buffer(2)]], device bfloat *out_a [[buffer(3)]],
                                device const bfloat *read_b [[buffer(4)]], device const bfloat *norm_b [[buffer(5)]],
                                device bfloat *out_b [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pa[8], pb[8];
  const float ra0 = text_sigmoid(float(read_a[0])), ra1 = text_sigmoid(float(read_a[1])),
              ra2 = text_sigmoid(float(read_a[2]));
  const float rb0 = text_sigmoid(float(read_b[0])), rb1 = text_sigmoid(float(read_b[1])),
              rb2 = text_sigmoid(float(read_b[2]));
  constexpr uint kQuads = WIDE_WIDTH / 4u;
  device const float4 *s0 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device const float4 *s1 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device const float4 *s2 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *na4 = reinterpret_cast<device const bfloat4 *>(norm_a);
  device const bfloat4 *nb4 = reinterpret_cast<device const bfloat4 *>(norm_b);
  device bfloat4 *oa4 = reinterpret_cast<device bfloat4 *>(out_a + ulong(row) * WIDE_WIDTH);
  device bfloat4 *ob4 = reinterpret_cast<device bfloat4 *>(out_b + ulong(row) * WIDE_WIDTH);
  float4 va[kQuads / 256u], vb[kQuads / 256u];
  float sqa = 0.0f, sqb = 0.0f;
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    const float4 st0 = s0[q], st1 = s1[q], st2 = s2[q];
    const float4 a = float4(bfloat4(ra0 * st0 + ra1 * st1 + ra2 * st2));
    const float4 b = float4(bfloat4(rb0 * st0 + rb1 * st1 + rb2 * st2));
    va[i] = a; sqa += dot(a, a);
    vb[i] = b; sqb += dot(b, b);
  }
  const float la = simd_sum(sqa), lb = simd_sum(sqb);
  if (!lane) { pa[sg] = la; pb[sg] = lb; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sa = 0.0f, sb = 0.0f;
  for (uint j = 0; j < 8u; ++j) { sa += pa[j]; sb += pb[j]; }
  const float sca = rsqrt(sa / WIDE_WIDTH + 1e-5f);
  const float scb = rsqrt(sb / WIDE_WIDTH + 1e-5f);
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    oa4[q] = bfloat4(va[i] * sca * float4(na4[q]));
    ob4[q] = bfloat4(vb[i] * scb * float4(nb4[q]));
  }
}

// Fused wide-residual write + read + RMSNorm: updates the 3 FP32 streams and
// computes the next normalized input directly from updated registers.
kernel void wide_write_read_norm(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                                 device const bfloat *write [[buffer(2)]], device const bfloat *retain [[buffer(3)]],
                                 device const bfloat *read [[buffer(4)]], device const bfloat *norm [[buffer(5)]],
                                 device bfloat *out [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  const float w0 = 2.0f * text_sigmoid(float(write[0])), w1 = 2.0f * text_sigmoid(float(write[1])),
              w2 = 2.0f * text_sigmoid(float(write[2]));
  const float k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0])), k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1])),
              k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  const float r0 = text_sigmoid(float(read[0])), r1 = text_sigmoid(float(read[1])), r2 = text_sigmoid(float(read[2]));
  constexpr uint kQuads = WIDE_WIDTH / 4u;
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH);
  device const bfloat4 *n4 = reinterpret_cast<device const bfloat4 *>(norm);
  device bfloat4 *o4 = reinterpret_cast<device bfloat4 *>(out + ulong(row) * WIDE_WIDTH);
  float4 values[kQuads / 256u];
  float square = 0.0f;
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    const float4 y = float4(u4[q]);
    const float4 st0 = fma(s0[q], float4(k0), y * w0);
    const float4 st1 = fma(s1[q], float4(k1), y * w1);
    const float4 st2 = fma(s2[q], float4(k2), y * w2);
    s0[q] = st0; s1[q] = st1; s2[q] = st2;
    const float4 v = float4(bfloat4(r0 * st0 + r1 * st1 + r2 * st2));
    values[i] = v;
    square += dot(v, v);
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    o4[q] = bfloat4(values[i] * scale * float4(n4[q]));
  }
}

// Fused wide-residual write + dual read + RMSNorm: merges layer-end write with
// next layer's shortcut and mixer/ffn reads (eliminates 2 full streams passes).
kernel void wide_write_read_norm_pair(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                                      device const bfloat *write [[buffer(2)]],
                                      device const bfloat *retain [[buffer(3)]],
                                      device const bfloat *read_a [[buffer(4)]],
                                      device const bfloat *norm_a [[buffer(5)]], device bfloat *out_a [[buffer(6)]],
                                      device const bfloat *read_b [[buffer(7)]],
                                      device const bfloat *norm_b [[buffer(8)]], device bfloat *out_b [[buffer(9)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pa[8], pb[8];
  const float w0 = 2.0f * text_sigmoid(float(write[0])), w1 = 2.0f * text_sigmoid(float(write[1])),
              w2 = 2.0f * text_sigmoid(float(write[2]));
  const float k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0])), k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1])),
              k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  const float ra0 = text_sigmoid(float(read_a[0])), ra1 = text_sigmoid(float(read_a[1])),
              ra2 = text_sigmoid(float(read_a[2]));
  const float rb0 = text_sigmoid(float(read_b[0])), rb1 = text_sigmoid(float(read_b[1])),
              rb2 = text_sigmoid(float(read_b[2]));
  constexpr uint kQuads = WIDE_WIDTH / 4u;
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH);
  device const bfloat4 *na4 = reinterpret_cast<device const bfloat4 *>(norm_a);
  device const bfloat4 *nb4 = reinterpret_cast<device const bfloat4 *>(norm_b);
  device bfloat4 *oa4 = reinterpret_cast<device bfloat4 *>(out_a + ulong(row) * WIDE_WIDTH);
  device bfloat4 *ob4 = reinterpret_cast<device bfloat4 *>(out_b + ulong(row) * WIDE_WIDTH);
  float4 va[kQuads / 256u], vb[kQuads / 256u];
  float sqa = 0.0f, sqb = 0.0f;
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    const float4 y = float4(u4[q]);
    const float4 st0 = fma(s0[q], float4(k0), y * w0);
    const float4 st1 = fma(s1[q], float4(k1), y * w1);
    const float4 st2 = fma(s2[q], float4(k2), y * w2);
    s0[q] = st0; s1[q] = st1; s2[q] = st2;
    const float4 a = float4(bfloat4(ra0 * st0 + ra1 * st1 + ra2 * st2));
    const float4 b = float4(bfloat4(rb0 * st0 + rb1 * st1 + rb2 * st2));
    va[i] = a; sqa += dot(a, a);
    vb[i] = b; sqb += dot(b, b);
  }
  const float la = simd_sum(sqa), lb = simd_sum(sqb);
  if (!lane) { pa[sg] = la; pb[sg] = lb; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sa = 0.0f, sb = 0.0f;
  for (uint j = 0; j < 8u; ++j) { sa += pa[j]; sb += pb[j]; }
  const float sca = rsqrt(sa / WIDE_WIDTH + 1e-5f);
  const float scb = rsqrt(sb / WIDE_WIDTH + 1e-5f);
#pragma unroll
  for (uint i = 0; i < kQuads / 256u; ++i) {
    const uint q = i * 256u + tid;
    oa4[q] = bfloat4(va[i] * sca * float4(na4[q]));
    ob4[q] = bfloat4(vb[i] * scb * float4(nb4[q]));
  }
}

kernel void clamped_squared_relu(device bfloat *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  x[i] = bfloat(clamped_square(float(x[i])));
}

kernel void shared_routed_sum(device bfloat *shared [[buffer(0)]], device const bfloat *routed [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
  shared[i] = bfloat(float(shared[i]) + float(routed[i]));
}

// The experts a token takes, at most LATENT_ROUTES: the best of one order, and
// the stride of every buffer that holds a value a route.
constant uint kRoutes [[function_constant(LATENT_CONSTANT_ROUTES)]];

// Bias chooses the routes. The normalized mixture uses the unbiased scores.
kernel void latent_routes(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                          device uint *experts [[buffer(2)]], device float *weights [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float scores[LATENT_EXPERTS / 32];
  for (uint i = 0; i < LATENT_EXPERTS / 32; ++i) {
    const uint e = i * 32 + lane;
    scores[i] = text_sigmoid(logits[row * LATENT_EXPERTS + e]) + bias[e];
  }
  float sum = 0;
  uint route[LATENT_ROUTES];
  float probability[LATENT_ROUTES];
  for (uint j = 0; j < kRoutes; ++j) {
    float best = -INFINITY;
    uint expert = 0;
    for (uint i = 0; i < LATENT_EXPERTS / 32; ++i) {
      if (scores[i] > best) {
        best = scores[i];
        expert = i * 32 + lane;
      }
    }
    const float largest = simd_max(best);
    const uint index = simd_min(best == largest ? expert : LATENT_EXPERTS);
    route[j] = index;
    probability[j] = text_sigmoid(logits[row * LATENT_EXPERTS + index]);
    sum += probability[j];
    if (lane == index % 32) scores[index / 32] = -INFINITY;
  }
  if (lane < kRoutes) {
    experts[row * kRoutes + lane] = route[lane];
    weights[row * kRoutes + lane] = 3.16f * probability[lane] / sum;
  }
}

constant float e2m1_signed[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline bfloat4 decode_mxfp4_4(uint bits, float scale) {
  return bfloat4(float4(e2m1_signed[bits & 15u], e2m1_signed[(bits >> 4) & 15u],
                        e2m1_signed[(bits >> 8) & 15u], e2m1_signed[(bits >> 12) & 15u]) * scale);
}

// The slot of a streamed expert, or null when it has none: a failed host load
// still releases the GPU work queued behind it, which must not follow an
// unpublished entry.
inline device const uchar *latent_slot(device const uint *slot_table, constant ulong *chunk_addrs, uint expert,
                                       constant LatentSlotParams &at) {
  const uint entry = slot_table[expert];
  if (entry == LATENT_EXPERT_NO_SLOT) return nullptr;
  return reinterpret_cast<device const uchar *>(chunk_addrs[entry >> 24] + ulong(entry & 0xFFFFFFu) * at.stride);
}

// Dual-column MXFP4 GEMV for single-row decode: uses 32-bit chunks for Up
// (inputs=768 -> 96 chunks, 100% 32-lane SIMD utilization) and 128-bit uint4
// full-block loads for Down (inputs=4096 -> 128 blocks, 4x fewer loads/scales).
template<bool Up>
inline void latent_project(device const bfloat *x, device const uchar *expert_packed, device const uchar *expert_scales,
                           device bfloat *out, uint2 group, uint lane, uint sg) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  const uint col0 = (group.x * 8u + sg) * 2u;
  const ulong row0 = ulong(col0);
  const ulong input = ulong(Up ? group.y / kRoutes : group.y) * inputs;
  device const uint4 *x_quads = reinterpret_cast<device const uint4 *>(x + input);
  float a0 = 0.0f, b0 = 0.0f;
  if constexpr (Up) {
    constexpr uint chunks = inputs / 8u;
    device const uint *w0 = reinterpret_cast<device const uint *>(expert_packed + row0 * (inputs / 2u));
    device const uint *w1 = reinterpret_cast<device const uint *>(expert_packed + (row0 + 1u) * (inputs / 2u));
    device const uchar *s0 = expert_scales + row0 * (inputs / 32u);
    device const uchar *s1 = expert_scales + (row0 + 1u) * (inputs / 32u);
    for (uint j = lane; j < chunks; j += 32u) {
      const uint bits0 = w0[j], bits1 = w1[j];
      const float sc0 = as_type<float>(uint(s0[j >> 2]) << 23);
      const float sc1 = as_type<float>(uint(s1[j >> 2]) << 23);
      const uint4 xv = x_quads[j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
      const float4 w0a = float4(e2m1_signed[bits0 & 15u], e2m1_signed[(bits0 >> 4) & 15u],
                                e2m1_signed[(bits0 >> 8) & 15u], e2m1_signed[(bits0 >> 12) & 15u]);
      const float4 w0b = float4(e2m1_signed[(bits0 >> 16) & 15u], e2m1_signed[(bits0 >> 20) & 15u],
                                e2m1_signed[(bits0 >> 24) & 15u], e2m1_signed[(bits0 >> 28) & 15u]);
      const float4 w1a = float4(e2m1_signed[bits1 & 15u], e2m1_signed[(bits1 >> 4) & 15u],
                                e2m1_signed[(bits1 >> 8) & 15u], e2m1_signed[(bits1 >> 12) & 15u]);
      const float4 w1b = float4(e2m1_signed[(bits1 >> 16) & 15u], e2m1_signed[(bits1 >> 20) & 15u],
                                e2m1_signed[(bits1 >> 24) & 15u], e2m1_signed[(bits1 >> 28) & 15u]);
      a0 += sc0 * (dot(xa, w0a) + dot(xb, w0b));
      b0 += sc1 * (dot(xa, w1a) + dot(xb, w1b));
    }
  } else {
    constexpr uint blocks = inputs / 32u;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(expert_packed + row0 * (inputs / 2u));
    device const uint4 *w1 = reinterpret_cast<device const uint4 *>(expert_packed + (row0 + 1u) * (inputs / 2u));
    device const uchar *s0 = expert_scales + row0 * blocks;
    device const uchar *s1 = expert_scales + (row0 + 1u) * blocks;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 wq0 = w0[j], wq1 = w1[j];
      const float sc0 = as_type<float>(uint(s0[j]) << 23);
      const float sc1 = as_type<float>(uint(s1[j]) << 23);
      float ba = 0.0f, bb = 0.0f;
#pragma unroll
      for (uint q = 0; q < 4u; ++q) {
        const uint bits0 = wq0[q], bits1 = wq1[q];
        const uint4 xv = x_quads[j * 4u + q];
        const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
        const float4 w0a = float4(e2m1_signed[bits0 & 15u], e2m1_signed[(bits0 >> 4) & 15u],
                                  e2m1_signed[(bits0 >> 8) & 15u], e2m1_signed[(bits0 >> 12) & 15u]);
        const float4 w0b = float4(e2m1_signed[(bits0 >> 16) & 15u], e2m1_signed[(bits0 >> 20) & 15u],
                                  e2m1_signed[(bits0 >> 24) & 15u], e2m1_signed[(bits0 >> 28) & 15u]);
        const float4 w1a = float4(e2m1_signed[bits1 & 15u], e2m1_signed[(bits1 >> 4) & 15u],
                                  e2m1_signed[(bits1 >> 8) & 15u], e2m1_signed[(bits1 >> 12) & 15u]);
        const float4 w1b = float4(e2m1_signed[(bits1 >> 16) & 15u], e2m1_signed[(bits1 >> 20) & 15u],
                                  e2m1_signed[(bits1 >> 24) & 15u], e2m1_signed[(bits1 >> 28) & 15u]);
        ba += dot(xa, w0a) + dot(xb, w0b);
        bb += dot(xa, w1a) + dot(xb, w1b);
      }
      a0 += ba * sc0;
      b0 += bb * sc1;
    }
  }
  const float va = simd_sum(a0), vb = simd_sum(b0);
  if (!lane) {
    const ulong dst = ulong(group.y) * outputs + col0;
    out[dst]      = Up ? bfloat(clamped_square(float(bfloat(va)))) : bfloat(va);
    out[dst + 1u] = Up ? bfloat(clamped_square(float(bfloat(vb)))) : bfloat(vb);
  }
}

#define LATENT_PROJECT(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *route [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  constexpr ulong kCodes = up ? ulong(LATENT_W1_CODES_BYTES) : ulong(LATENT_W2_CODES_BYTES); \
  constexpr ulong kScales = up ? ulong(LATENT_W1_SCALES_BYTES) : ulong(LATENT_W2_SCALES_BYTES); \
  const ulong e = ulong(route[g.y]); \
  latent_project<up>(x, weight + e * kCodes, scale + e * kScales, y, g, lane, sg); }
LATENT_PROJECT(latent_expand, true)
LATENT_PROJECT(latent_contract, false)

#define LATENT_PROJECT_STREAMED(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *route [[buffer(2)]], device bfloat *y [[buffer(3)]], \
                 constant LatentSlotParams &at [[buffer(4)]], constant ulong *chunk_addrs [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, route[g.y], at); \
  if (!slot) return; \
  latent_project<up>(x, slot + at.plane0, slot + at.meta, y, g, lane, sg); }
LATENT_PROJECT_STREAMED(latent_expand_streamed, true)
LATENT_PROJECT_STREAMED(latent_contract_streamed, false)

// Deduplicated dual-column MXFP4 GEMV for multi-row decode (2..127 rows):
// 32-bit chunks for Up (768 -> 96 chunks, 100% SIMD occupancy), 128-bit uint4
// full-block loads for Down (4096 -> 128 blocks, factored e8m0 scale).
template<bool Up, uint Live>
inline void latent_dedup_impl(device const bfloat *x, device const uchar *expert_packed,
                              device const uchar *expert_scales, device const uint *grouped_routes, uint start,
                              uint col0, device bfloat *out, uint lane) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  const uint r0 = grouped_routes[start + 0u];
  const uint r1 = Live > 1u ? grouped_routes[start + 1u] : r0;
  const uint r2 = Live > 2u ? grouped_routes[start + 2u] : r0;
  const uint r3 = Live > 3u ? grouped_routes[start + 3u] : r0;
  const ulong row0 = ulong(col0);
  device const uint4 *x0 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r0 / kRoutes : r0) * inputs);
  device const uint4 *x1 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r1 / kRoutes : r1) * inputs);
  device const uint4 *x2 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r2 / kRoutes : r2) * inputs);
  device const uint4 *x3 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r3 / kRoutes : r3) * inputs);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  if constexpr (Up) {
    constexpr uint chunks = inputs / 8u;
    device const uint *w0 = reinterpret_cast<device const uint *>(expert_packed + row0 * (inputs / 2u));
    device const uint *w1 = reinterpret_cast<device const uint *>(expert_packed + (row0 + 1u) * (inputs / 2u));
    device const uchar *s0 = expert_scales + row0 * (inputs / 32u);
    device const uchar *s1 = expert_scales + (row0 + 1u) * (inputs / 32u);
    for (uint j = lane; j < chunks; j += 32u) {
      const uint bits0 = w0[j], bits1 = w1[j];
      const float sc0 = as_type<float>(uint(s0[j >> 2]) << 23);
      const float sc1 = as_type<float>(uint(s1[j >> 2]) << 23);
      const float4 w0a = float4(e2m1_signed[bits0 & 15u], e2m1_signed[(bits0 >> 4) & 15u],
                                e2m1_signed[(bits0 >> 8) & 15u], e2m1_signed[(bits0 >> 12) & 15u]);
      const float4 w1a = float4(e2m1_signed[bits1 & 15u], e2m1_signed[(bits1 >> 4) & 15u],
                                e2m1_signed[(bits1 >> 8) & 15u], e2m1_signed[(bits1 >> 12) & 15u]);
      const uint4 xv0 = x0[j];
      float d0a = dot(float4(as_type<bfloat4>(xv0.xy)), w0a);
      float d0b = dot(float4(as_type<bfloat4>(xv0.xy)), w1a);
      uint4 xv1 = xv0, xv2 = xv0, xv3 = xv0;
      float d1a = 0.0f, d1b = 0.0f, d2a = 0.0f, d2b = 0.0f, d3a = 0.0f, d3b = 0.0f;
      if constexpr (Live > 1u) {
        xv1 = x1[j];
        d1a = dot(float4(as_type<bfloat4>(xv1.xy)), w0a);
        d1b = dot(float4(as_type<bfloat4>(xv1.xy)), w1a);
      }
      if constexpr (Live > 2u) {
        xv2 = x2[j];
        d2a = dot(float4(as_type<bfloat4>(xv2.xy)), w0a);
        d2b = dot(float4(as_type<bfloat4>(xv2.xy)), w1a);
      }
      if constexpr (Live > 3u) {
        xv3 = x3[j];
        d3a = dot(float4(as_type<bfloat4>(xv3.xy)), w0a);
        d3b = dot(float4(as_type<bfloat4>(xv3.xy)), w1a);
      }
      const float4 w0b = float4(e2m1_signed[(bits0 >> 16) & 15u], e2m1_signed[(bits0 >> 20) & 15u],
                                e2m1_signed[(bits0 >> 24) & 15u], e2m1_signed[(bits0 >> 28) & 15u]);
      const float4 w1b = float4(e2m1_signed[(bits1 >> 16) & 15u], e2m1_signed[(bits1 >> 20) & 15u],
                                e2m1_signed[(bits1 >> 24) & 15u], e2m1_signed[(bits1 >> 28) & 15u]);
      a0 += sc0 * (d0a + dot(float4(as_type<bfloat4>(xv0.zw)), w0b));
      b0 += sc1 * (d0b + dot(float4(as_type<bfloat4>(xv0.zw)), w1b));
      if constexpr (Live > 1u) {
        a1 += sc0 * (d1a + dot(float4(as_type<bfloat4>(xv1.zw)), w0b));
        b1 += sc1 * (d1b + dot(float4(as_type<bfloat4>(xv1.zw)), w1b));
      }
      if constexpr (Live > 2u) {
        a2 += sc0 * (d2a + dot(float4(as_type<bfloat4>(xv2.zw)), w0b));
        b2 += sc1 * (d2b + dot(float4(as_type<bfloat4>(xv2.zw)), w1b));
      }
      if constexpr (Live > 3u) {
        a3 += sc0 * (d3a + dot(float4(as_type<bfloat4>(xv3.zw)), w0b));
        b3 += sc1 * (d3b + dot(float4(as_type<bfloat4>(xv3.zw)), w1b));
      }
    }
  } else {
    constexpr uint blocks = inputs / 32u;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(expert_packed + row0 * (inputs / 2u));
    device const uint4 *w1 = reinterpret_cast<device const uint4 *>(expert_packed + (row0 + 1u) * (inputs / 2u));
    device const uchar *s0 = expert_scales + row0 * blocks;
    device const uchar *s1 = expert_scales + (row0 + 1u) * blocks;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 wq0 = w0[j], wq1 = w1[j];
      const float sc0 = as_type<float>(uint(s0[j]) << 23);
      const float sc1 = as_type<float>(uint(s1[j]) << 23);
      float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
      float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
#pragma unroll
      for (uint q = 0; q < 4u; ++q) {
        const uint bits0 = wq0[q], bits1 = wq1[q];
        const uint xidx = j * 4u + q;
        const float4 w0a = float4(e2m1_signed[bits0 & 15u], e2m1_signed[(bits0 >> 4) & 15u],
                                  e2m1_signed[(bits0 >> 8) & 15u], e2m1_signed[(bits0 >> 12) & 15u]);
        const float4 w1a = float4(e2m1_signed[bits1 & 15u], e2m1_signed[(bits1 >> 4) & 15u],
                                  e2m1_signed[(bits1 >> 8) & 15u], e2m1_signed[(bits1 >> 12) & 15u]);
        const uint4 xv0 = x0[xidx];
        da0 += dot(float4(as_type<bfloat4>(xv0.xy)), w0a);
        db0 += dot(float4(as_type<bfloat4>(xv0.xy)), w1a);
        uint4 xv1 = xv0, xv2 = xv0, xv3 = xv0;
        if constexpr (Live > 1u) {
          xv1 = x1[xidx];
          da1 += dot(float4(as_type<bfloat4>(xv1.xy)), w0a);
          db1 += dot(float4(as_type<bfloat4>(xv1.xy)), w1a);
        }
        if constexpr (Live > 2u) {
          xv2 = x2[xidx];
          da2 += dot(float4(as_type<bfloat4>(xv2.xy)), w0a);
          db2 += dot(float4(as_type<bfloat4>(xv2.xy)), w1a);
        }
        if constexpr (Live > 3u) {
          xv3 = x3[xidx];
          da3 += dot(float4(as_type<bfloat4>(xv3.xy)), w0a);
          db3 += dot(float4(as_type<bfloat4>(xv3.xy)), w1a);
        }
        const float4 w0b = float4(e2m1_signed[(bits0 >> 16) & 15u], e2m1_signed[(bits0 >> 20) & 15u],
                                  e2m1_signed[(bits0 >> 24) & 15u], e2m1_signed[(bits0 >> 28) & 15u]);
        const float4 w1b = float4(e2m1_signed[(bits1 >> 16) & 15u], e2m1_signed[(bits1 >> 20) & 15u],
                                  e2m1_signed[(bits1 >> 24) & 15u], e2m1_signed[(bits1 >> 28) & 15u]);
        da0 += dot(float4(as_type<bfloat4>(xv0.zw)), w0b);
        db0 += dot(float4(as_type<bfloat4>(xv0.zw)), w1b);
        if constexpr (Live > 1u) {
          da1 += dot(float4(as_type<bfloat4>(xv1.zw)), w0b);
          db1 += dot(float4(as_type<bfloat4>(xv1.zw)), w1b);
        }
        if constexpr (Live > 2u) {
          da2 += dot(float4(as_type<bfloat4>(xv2.zw)), w0b);
          db2 += dot(float4(as_type<bfloat4>(xv2.zw)), w1b);
        }
        if constexpr (Live > 3u) {
          da3 += dot(float4(as_type<bfloat4>(xv3.zw)), w0b);
          db3 += dot(float4(as_type<bfloat4>(xv3.zw)), w1b);
        }
      }
      a0 += da0 * sc0; b0 += db0 * sc1;
      if constexpr (Live > 1u) { a1 += da1 * sc0; b1 += db1 * sc1; }
      if constexpr (Live > 2u) { a2 += da2 * sc0; b2 += db2 * sc1; }
      if constexpr (Live > 3u) { a3 += da3 * sc0; b3 += db3 * sc1; }
    }
  }
  auto store_pair = [&](uint r, float a, float b) {
    const float va = simd_sum(a), vb = simd_sum(b);
    if (!lane) {
      const ulong dst = ulong(r) * outputs + col0;
      out[dst]      = Up ? bfloat(clamped_square(float(bfloat(va)))) : bfloat(va);
      out[dst + 1u] = Up ? bfloat(clamped_square(float(bfloat(vb)))) : bfloat(vb);
    }
  };
  store_pair(r0, a0, b0);
  if constexpr (Live > 1u) store_pair(r1, a1, b1);
  if constexpr (Live > 2u) store_pair(r2, a2, b2);
  if constexpr (Live > 3u) store_pair(r3, a3, b3);
}

#define LATENT_DEDUP(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *grouped_routes [[buffer(3)]], \
                 device const uint4 *tile_descs [[buffer(4)]], device bfloat *y [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  const uint col0 = (g.x * 8u + sg) * 2u; \
  constexpr ulong kCodes = up ? ulong(LATENT_W1_CODES_BYTES) : ulong(LATENT_W2_CODES_BYTES); \
  constexpr ulong kScales = up ? ulong(LATENT_W1_SCALES_BYTES) : ulong(LATENT_W2_SCALES_BYTES); \
  device const uchar *ep = weight + ulong(desc.x) * kCodes; \
  device const uchar *es = scale + ulong(desc.x) * kScales; \
  if (desc.z == 1u) latent_dedup_impl<up, 1>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 2u) latent_dedup_impl<up, 2>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 3u) latent_dedup_impl<up, 3>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else latent_dedup_impl<up, 4>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
}
LATENT_DEDUP(latent_expand_dedup, true)
LATENT_DEDUP(latent_contract_dedup, false)

#define LATENT_DEDUP_STREAMED(name, up) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *grouped_routes [[buffer(2)]], device const uint4 *tile_descs [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], constant LatentSlotParams &at [[buffer(5)]], \
                 constant ulong *chunk_addrs [[buffer(6)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  const uint col0 = (g.x * 8u + sg) * 2u; \
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, desc.x, at); \
  if (!slot) return; \
  device const uchar *ep = slot + at.plane0, *es = slot + at.meta; \
  if (desc.z == 1u) latent_dedup_impl<up, 1>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 2u) latent_dedup_impl<up, 2>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 3u) latent_dedup_impl<up, 3>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else latent_dedup_impl<up, 4>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
}
LATENT_DEDUP_STREAMED(latent_expand_dedup_streamed, true)
LATENT_DEDUP_STREAMED(latent_contract_dedup_streamed, false)

template<class T>
kernel void latent_combine_impl(device const T *values [[buffer(0)]], device const float *weights [[buffer(1)]],
                                device const bfloat *norm [[buffer(2)]], device bfloat *out [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float result[LATENT_WIDTH / 256];
  float square = 0;
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i) {
    float sum = 0;
    for (uint j = 0; j < kRoutes; ++j) {
      const uint route = row * kRoutes + j;
      sum += weights[route] * float(bfloat(values[route * LATENT_WIDTH + i * 256 + tid]));
    }
    result[i] = float(bfloat(sum));
    square += result[i] * result[i];
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / LATENT_WIDTH + 1e-5f);
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i)
    out[row * LATENT_WIDTH + i * 256 + tid] = bfloat(result[i] * scale * float(norm[i * 256 + tid]));
}

template<class T>
using LatentCombine = void(device const T *, device const float *, device const bfloat *, device bfloat *,
                           uint, uint, uint, uint);
template [[host_name("latent_combine")]] kernel LatentCombine<bfloat> latent_combine_impl<bfloat>;
template [[host_name("latent_combine_f32")]] kernel LatentCombine<float> latent_combine_impl<float>;

struct LatentGroupScratch {
  atomic_uint counts[LATENT_EXPERTS], cursor[LATENT_EXPERTS];
  uint row_tops[LATENT_EXPERTS / 32], tile_tops[LATENT_EXPERTS / 32];
};

// Group routes contiguously by expert with tile descriptors (expert, start, count)
// and indirect dispatch arguments at tile_descs[0] (expand) and tile_descs[1] (contract).
// params = {route_count, max_rows_per_tile, expand_grid_x, contract_grid_x}.
inline void latent_group_impl(device const uint *routes, device uint *grouped_routes, device uint4 *tile_descs,
                              device uint *starts, uint4 params, uint tid, uint lane, uint sg,
                              threadgroup LatentGroupScratch &scratch) {
  const uint count = params.x;
  const uint max_rows = params.y;
  auto counts = scratch.counts, cursor = scratch.cursor;
  auto row_tops = scratch.row_tops, tile_tops = scratch.tile_tops;
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS)
    atomic_fetch_add_explicit(&counts[routes[i]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint matches = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint blocks = (matches + max_rows - 1u) / max_rows;
  const uint row_inc = simd_prefix_inclusive_sum(matches);
  const uint tile_inc = simd_prefix_inclusive_sum(blocks);
  if (lane == 31) {
    row_tops[sg] = row_inc;
    tile_tops[sg] = tile_inc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_start = row_inc - matches;
  uint tile_start = tile_inc - blocks;
  for (uint j = 0; j < sg; ++j) {
    row_start += row_tops[j];
    tile_start += tile_tops[j];
  }
  if (starts) {
    starts[tid] = row_start;
    if (!tid) starts[LATENT_EXPERTS] = count;
  }
  if (!tid) {
    uint total_tiles = 0;
    for (uint j = 0; j < LATENT_EXPERTS / 32; ++j) total_tiles += tile_tops[j];
    tile_descs[0] = uint4(params.z, total_tiles, 1u, total_tiles);
    tile_descs[1] = uint4(params.w, total_tiles, 1u, count);
  }
  for (uint b = 0; b < blocks; ++b) {
    const uint s = row_start + b * max_rows;
    const uint n = min(max_rows, matches - b * max_rows);
    tile_descs[2 + tile_start + b] = uint4(tid, s, n, 0u);
  }
  atomic_store_explicit(&cursor[tid], row_start, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS) {
    const uint pos = atomic_fetch_add_explicit(&cursor[routes[i]], 1u, memory_order_relaxed);
    grouped_routes[pos] = i;
  }
}

kernel void latent_group(device const uint *routes [[buffer(0)]], device uint *grouped_routes [[buffer(1)]],
                         device uint4 *tile_descs [[buffer(2)]], constant uint4 &params [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup LatentGroupScratch scratch;
  latent_group_impl(routes, grouped_routes, tile_descs, nullptr, params, tid, lane, sg, scratch);
}

kernel void latent_group_ranges(device const uint *routes [[buffer(0)]], device uint *grouped_routes [[buffer(1)]],
                                device uint4 *tile_descs [[buffer(2)]], device uint *starts [[buffer(3)]],
                                constant uint4 &params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup LatentGroupScratch scratch;
  latent_group_impl(routes, grouped_routes, tile_descs, starts, params, tid, lane, sg, scratch);
}

// Fused router top-10 selection + expert grouping for decode/verify batches
// (rows = 2..16): 16 simdgroups (512 threads) compute routes for rows 0..rows-1
// in parallel, stage them in threadgroup memory, and build grouped_routes +
// indirect tile_descs without a device-memory barrier.
// params = {rows, max_rows_per_tile, expand_grid_x, contract_grid_x}.
kernel void latent_routes_group(device const float *logits [[buffer(0)]],
                                device const float *bias [[buffer(1)]],
                                device uint *experts [[buffer(2)]],
                                device float *weights [[buffer(3)]],
                                device uint *grouped_routes [[buffer(4)]],
                                device uint4 *tile_descs [[buffer(5)]],
                                constant uint4 &params [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rows = params.x;
  const uint max_rows = params.y;
  const uint count = rows * kRoutes;
  threadgroup uint tg_routes[16u * LATENT_ROUTES];
  threadgroup atomic_uint counts[LATENT_EXPERTS];
  threadgroup atomic_uint cursor[LATENT_EXPERTS];
  threadgroup uint row_tops[LATENT_EXPERTS / 32u];
  threadgroup uint tile_tops[LATENT_EXPERTS / 32u];
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  if (sg < rows) {
    float scores[LATENT_EXPERTS / 32u];
    for (uint i = 0; i < LATENT_EXPERTS / 32u; ++i) {
      const uint e = i * 32u + lane;
      scores[i] = text_sigmoid(logits[sg * LATENT_EXPERTS + e]) + bias[e];
    }
    float sum = 0.0f;
    uint route[LATENT_ROUTES];
    float probability[LATENT_ROUTES];
    for (uint j = 0; j < kRoutes; ++j) {
      float best = -INFINITY;
      uint expert = 0u;
      for (uint i = 0; i < LATENT_EXPERTS / 32u; ++i) {
        if (scores[i] > best) {
          best = scores[i];
          expert = i * 32u + lane;
        }
      }
      const float largest = simd_max(best);
      const uint index = simd_min(best == largest ? expert : LATENT_EXPERTS);
      route[j] = index;
      probability[j] = text_sigmoid(logits[sg * LATENT_EXPERTS + index]);
      sum += probability[j];
      if (lane == index % 32u) scores[index / 32u] = -INFINITY;
    }
    if (lane < kRoutes) {
      const uint slot = sg * kRoutes + lane;
      experts[slot] = route[lane];
      weights[slot] = 3.16f * probability[lane] / sum;
      tg_routes[slot] = route[lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS)
    atomic_fetch_add_explicit(&counts[tg_routes[i]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint matches = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint blocks = (matches + max_rows - 1u) / max_rows;
  const uint row_inc = simd_prefix_inclusive_sum(matches);
  const uint tile_inc = simd_prefix_inclusive_sum(blocks);
  if (lane == 31u) {
    row_tops[sg] = row_inc;
    tile_tops[sg] = tile_inc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_start = row_inc - matches;
  uint tile_start = tile_inc - blocks;
  for (uint j = 0; j < sg; ++j) {
    row_start += row_tops[j];
    tile_start += tile_tops[j];
  }
  if (!tid) {
    uint total_tiles = 0u;
    for (uint j = 0; j < LATENT_EXPERTS / 32u; ++j) total_tiles += tile_tops[j];
    tile_descs[0] = uint4(params.z, total_tiles, 1u, total_tiles);
    tile_descs[1] = uint4(params.w, total_tiles, 1u, count);
  }
  for (uint b = 0; b < blocks; ++b) {
    const uint s = row_start + b * max_rows;
    const uint n = min(max_rows, matches - b * max_rows);
    tile_descs[2u + tile_start + b] = uint4(tid, s, n, 0u);
  }
  atomic_store_explicit(&cursor[tid], row_start, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < count; i += LATENT_EXPERTS) {
    const uint pos = atomic_fetch_add_explicit(&cursor[tg_routes[i]], 1u, memory_order_relaxed);
    grouped_routes[pos] = i;
  }
}

// Gather latent activations [rows, LATENT_WIDTH] into contiguous grouped order.
kernel void latent_gather_x(device const bfloat *x [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
                            device bfloat *grouped_x [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kQuads = LATENT_WIDTH / 8; // 96
  if (tid < kQuads) {
    const uint row = grouped_routes[g] / kRoutes;
    reinterpret_cast<device uint4 *>(grouped_x + ulong(g) * LATENT_WIDTH)[tid] =
        reinterpret_cast<device const uint4 *>(x + ulong(row) * LATENT_WIDTH)[tid];
  }
}

// Stage one MXFP4 block per column. Contraction shares the longer
// reduction across two simdgroups and reuses the stage for the scatter.
template<bool Up>
union LatentBatchStage {
  static constexpr ushort columns() { return Up ? LATENT_EXPAND_TILE : LATENT_CONTRACT_TILE; }
  alignas(16) bfloat w[columns() * 32];
  uint tile_routes[64];
};

template<bool Up, ushort M>
__attribute__((noinline)) void latent_batch_m(device bfloat *rows_x, device const uchar *expert_packed,
                                              device const uchar *expert_scales, device const uint *grouped_routes,
                                              uint col0, uint start, uint row_count,
                                              threadgroup LatentBatchStage<Up> &stage,
                                              uint tid, device bfloat *out) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr ushort N = LatentBatchStage<Up>::columns(), K = 32;
  auto a = tensor(rows_x, dextents<int, 2>{int(inputs), int(M)}, array<int, 2>{1, int(inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
      stage.w, dextents<int, 2>{int(K), int(N)}, array<int, 2>{1, int(K)});
  auto b = bt.template slice<K, N>(0, 0);
  constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<N / 32>> operation;
  auto accum = operation.template get_destination_cooperative_tensor<decltype(a.template slice<K, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;

  const ulong base = ulong(col0 + tid) * inputs;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(stage.w + tid * K);
  constexpr uint steps = inputs / K;
  uint4 words = *reinterpret_cast<device const uint4 *>(expert_packed + base / 2);
  uchar sc_byte = expert_scales[base / 32];

  for (uint s = 0; s < steps; ++s) {
    const float scale = as_type<float>(uint(sc_byte) << 23);
#pragma unroll
    for (uint q = 0; q < 4u; ++q) {
      dst[q * 2 + 0] = decode_mxfp4_4(words[q], scale);
      dst[q * 2 + 1] = decode_mxfp4_4(words[q] >> 16, scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) {
      const ulong nbase = base + (s + 1u) * K;
      words = *reinterpret_cast<device const uint4 *>(expert_packed + nbase / 2);
      sc_byte = expert_scales[nbase / 32];
    }
    auto as = a.template slice<K, M>(int(s * K), 0);
    operation.run(as, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!Up) {
    if (tid < row_count) stage.tile_routes[tid] = grouped_routes[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) {
    if (!accum.is_valid_element(i)) continue;
    const auto index = accum.get_multidimensional_index(i);
    const uint r = index[1];
    if (r >= row_count) continue;
    const bfloat value = bfloat(accum[i]);
    const uint col = col0 + index[0];
    if constexpr (Up) {
      out[ulong(start + r) * outputs + col] = bfloat(clamped_square(float(value)));
    } else {
      out[ulong(stage.tile_routes[r]) * outputs + col] = value;
    }
  }
}

#define LATENT_BATCH(name, up) \
kernel void name(device bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *grouped_routes [[buffer(3)]], \
                 device const uint4 *tile_descs [[buffer(4)]], device bfloat *y [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup LatentBatchStage<up> stage; \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  constexpr uint inputs = up ? LATENT_WIDTH : LATENT_HIDDEN; \
  constexpr ulong kCodes = up ? ulong(LATENT_W1_CODES_BYTES) : ulong(LATENT_W2_CODES_BYTES); \
  constexpr ulong kScales = up ? ulong(LATENT_W1_SCALES_BYTES) : ulong(LATENT_W2_SCALES_BYTES); \
  device const uchar *ep = weight + ulong(desc.x) * kCodes; \
  device const uchar *es = scale + ulong(desc.x) * kScales; \
  device bfloat *rx = x + ulong(desc.y) * inputs; \
  const uint col0 = g.x * LatentBatchStage<up>::columns(); \
  if (desc.z <= 8u)       latent_batch_m<up, 8>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 16u) latent_batch_m<up, 16>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 32u) latent_batch_m<up, 32>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 48u) latent_batch_m<up, 48>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else                    latent_batch_m<up, 64>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
}
LATENT_BATCH(latent_expand_batch, true)
LATENT_BATCH(latent_contract_batch, false)

#define LATENT_BATCH_STREAMED(name, up) \
kernel void name(device bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *grouped_routes [[buffer(2)]], device const uint4 *tile_descs [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], constant LatentSlotParams &at [[buffer(5)]], \
                 constant ulong *chunk_addrs [[buffer(6)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup LatentBatchStage<up> stage; \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  constexpr uint inputs = up ? LATENT_WIDTH : LATENT_HIDDEN; \
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, desc.x, at); \
  if (!slot) return; \
  device const uchar *ep = slot + at.plane0, *es = slot + at.meta; \
  device bfloat *rx = x + ulong(desc.y) * inputs; \
  const uint col0 = g.x * LatentBatchStage<up>::columns(); \
  if (desc.z <= 8u)       latent_batch_m<up, 8>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 16u) latent_batch_m<up, 16>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 32u) latent_batch_m<up, 32>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 48u) latent_batch_m<up, 48>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else                    latent_batch_m<up, 64>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
}
LATENT_BATCH_STREAMED(latent_expand_batch_streamed, true)
LATENT_BATCH_STREAMED(latent_contract_batch_streamed, false)

// The same three tiles over experts in a GGUF grid format F
// (common/latent_quant.h), streamed only: one row, 2..127 rows grouped by
// expert, and 128 rows and more.
// Each lane takes whole groups of 32 weights, so a group's header is read
// once. A column of the contraction has 128 groups, four a lane. One of the
// expansion has 24, fewer than the lanes: four columns lie end to end over
// the lanes, three groups each, and a lane adds to the sum of its own.
template <bool Up> constexpr uint latent_grid_columns() { return Up ? 4u : 2u; }

template <class F, bool Up, uint Live>
inline void latent_grid_rows(thread device const bfloat *const *x, LatentPlanes<F> planes, thread const uint *dst,
                             uint col0, device bfloat *out, uint lane) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN, outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint groups = inputs / 32u, Cols = latent_grid_columns<Up>();
  float4 sum[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) sum[r] = 0.0f;
  // The rows of a matrix follow each other in every plane, so a group counts
  // on from the first column's.
  const LatentPlanes<F> w(planes, col0, inputs);
  for (uint at = lane; at < groups * Cols; at += 32u) {
    const uint column = at / groups, g = at % groups;
    half4 a[4], b[4];
    float2 s;
    LatentPlanes<F>(w, column, inputs).group(g, a, b, s);
#pragma unroll
    for (uint r = 0; r < Live; ++r) {
      device const uint4 *xq = reinterpret_cast<device const uint4 *>(x[r]) + g * 4u;
      half part[4];
#pragma unroll
      for (uint l = 0; l < 4u; ++l) {
        // Eight products in half, whose sum a sixteenth of the inputs keeps
        // far from its range (the inputs are at most a few hundred).
        const uint4 bits = xq[l];
        const half4 xa = half4(float4(as_type<bfloat4>(bits.xy)) * 0.0625f), xb = half4(float4(as_type<bfloat4>(bits.zw)) * 0.0625f);
        part[l] = dot(xa, a[l]) + dot(xb, b[l]);
      }
      sum[r][column] += s.x * (float(part[0]) + float(part[1])) + s.y * (float(part[2]) + float(part[3]));
    }
  }
#pragma unroll
  for (uint r = 0; r < Live; ++r) {
    const float4 v = 16.0f * simd_sum(sum[r]);
    if (lane) continue;
    device bfloat *y = out + ulong(dst[r]) * outputs + col0;
#pragma unroll
    for (uint c = 0; c < Cols; ++c) y[c] = Up ? bfloat(clamped_square(float(bfloat(v[c])))) : bfloat(v[c]);
  }
}

template <class F, bool Up>
kernel void latent_grid_project(device const bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]],
                                device const uint *route [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                constant LatentSlotParams &at [[buffer(4)]],
                                constant ulong *chunk_addrs [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, route[g.y], at);
  if (!slot) return;
  device const bfloat *rows[1] = {x + ulong(Up ? g.y / kRoutes : g.y) * (Up ? LATENT_WIDTH : LATENT_HIDDEN)};
  const uint dst[1] = {g.y};
  latent_grid_rows<F, Up, 1>(rows, LatentPlanes<F>(slot, at), dst, (g.x * 8u + sg) * latent_grid_columns<Up>(), y, lane);
}

template <class F, bool Up, uint Live>
inline void latent_grid_tile(device const bfloat *x, LatentPlanes<F> planes, device const uint *routes, uint col0,
                             device bfloat *y, uint lane) {
  device const bfloat *rows[Live];
  uint dst[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) {
    dst[r] = routes[r];
    rows[r] = x + ulong(Up ? dst[r] / kRoutes : dst[r]) * (Up ? LATENT_WIDTH : LATENT_HIDDEN);
  }
  latent_grid_rows<F, Up, Live>(rows, planes, dst, col0, y, lane);
}

template <class F, bool Up>
kernel void latent_grid_dedup(device const bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]],
                              device const uint *grouped_routes [[buffer(2)]],
                              device const uint4 *tile_descs [[buffer(3)]], device bfloat *y [[buffer(4)]],
                              constant LatentSlotParams &at [[buffer(5)]], constant ulong *chunk_addrs [[buffer(6)]],
                              uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  if (g.y >= tile_descs[0].y) return;
  const uint4 desc = tile_descs[2 + g.y];
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, desc.x, at);
  if (!slot) return;
  const LatentPlanes<F> planes(slot, at);
  device const uint *routes = grouped_routes + desc.y;
  const uint col0 = (g.x * 8u + sg) * latent_grid_columns<Up>();
  if (desc.z == 1u) latent_grid_tile<F, Up, 1>(x, planes, routes, col0, y, lane);
  else if (desc.z == 2u) latent_grid_tile<F, Up, 2>(x, planes, routes, col0, y, lane);
  else if (desc.z == 3u) latent_grid_tile<F, Up, 3>(x, planes, routes, col0, y, lane);
  else latent_grid_tile<F, Up, 4>(x, planes, routes, col0, y, lane);
}

// The one row and 2..127 row passes where both matrices of the layer are in
// grid formats: the inputs reach the products as halves of a sixteenth of
// their value, converted once. The expansion stages its few inputs in
// threadgroup memory, and leaves its own outputs in that form for the
// contraction: they are at most 256, so a half holds them, finer than bf16.
template <class F, bool Up, uint Live, class X>
inline void latent_half_rows(X x, LatentPlanes<F> planes, thread const uint *dst, uint col0, device ushort *out,
                             uint lane) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN, outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint groups = inputs / 32u, Cols = latent_grid_columns<Up>();
  float4 sum[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) sum[r] = 0.0f;
  const LatentPlanes<F> w(planes, col0, inputs);
  for (uint at = lane; at < groups * Cols; at += 32u) {
    const uint column = at / groups, g = at % groups;
    half4 a[4], b[4];
    float2 s;
    LatentPlanes<F>(w, column, inputs).group(g, a, b, s);
#pragma unroll
    for (uint r = 0; r < Live; ++r) {
      half part[4];
#pragma unroll
      for (uint l = 0; l < 4u; ++l) part[l] = dot(x(r, g * 8u + 2u * l), a[l]) + dot(x(r, g * 8u + 2u * l + 1u), b[l]);
      sum[r][column] += s.x * (float(part[0]) + float(part[1])) + s.y * (float(part[2]) + float(part[3]));
    }
  }
#pragma unroll
  for (uint r = 0; r < Live; ++r) {
    const float4 v = 16.0f * simd_sum(sum[r]);
    if (lane) continue;
    device ushort *y = out + ulong(dst[r]) * outputs + col0;
#pragma unroll
    for (uint c = 0; c < Cols; ++c)
      y[c] = Up ? as_type<ushort>(half(clamped_square(v[c]) * 0.0625f)) : as_type<ushort>(bfloat(v[c]));
  }
}

struct LatentStagedRows {
  threadgroup const half4 *rows;
  half4 operator()(uint r, uint i) const { return rows[r * (LATENT_WIDTH / 4u) + i]; }
};
struct LatentHalfRows {
  device const half4 *base;
  thread const uint *routes;
  half4 operator()(uint r, uint i) const { return base[ulong(routes[r]) * (LATENT_HIDDEN / 4u) + i]; }
};

template <class F, bool Up, uint Live>
inline void latent_half_tile(device const bfloat4 *x, threadgroup half4 *stage, LatentPlanes<F> planes,
                             device const uint *routes, uint first, uint col0, device ushort *y, uint lane, uint tid) {
  uint dst[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) dst[r] = routes ? routes[r] : first;
  if constexpr (Up) {
    for (uint i = tid; i < Live * (LATENT_WIDTH / 4u); i += 256u) {
      const uint r = i / (LATENT_WIDTH / 4u);
      stage[i] = half4(float4(x[ulong(dst[r] / kRoutes) * (LATENT_WIDTH / 4u) + i % (LATENT_WIDTH / 4u)]) * 0.0625f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    latent_half_rows<F, true, Live>(LatentStagedRows{stage}, planes, dst, col0, y, lane);
  } else {
    latent_half_rows<F, false, Live>(LatentHalfRows{reinterpret_cast<device const half4 *>(x), dst}, planes, dst, col0,
                                     y, lane);
  }
}

template <class F, bool Up>
kernel void latent_half_project(device const bfloat4 *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]],
                                device const uint *route [[buffer(2)]], device ushort *y [[buffer(3)]],
                                constant LatentSlotParams &at [[buffer(4)]],
                                constant ulong *chunk_addrs [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 stage[Up ? LATENT_WIDTH / 4u : 1u];
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, route[g.y], at);
  if (!slot) return;
  latent_half_tile<F, Up, 1>(x, stage, LatentPlanes<F>(slot, at), nullptr, g.y,
                             (g.x * 8u + sg) * latent_grid_columns<Up>(), y, lane, tid);
}

template <class F, bool Up>
kernel void latent_half_dedup(device const bfloat4 *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]],
                              device const uint *grouped_routes [[buffer(2)]],
                              device const uint4 *tile_descs [[buffer(3)]], device ushort *y [[buffer(4)]],
                              constant LatentSlotParams &at [[buffer(5)]], constant ulong *chunk_addrs [[buffer(6)]],
                              uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 stage[Up ? LATENT_WIDTH : 1u];
  if (g.y >= tile_descs[0].y) return;
  const uint4 desc = tile_descs[2 + g.y];
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, desc.x, at);
  if (!slot) return;
  const LatentPlanes<F> planes(slot, at);
  device const uint *routes = grouped_routes + desc.y;
  const uint col0 = (g.x * 8u + sg) * latent_grid_columns<Up>();
  if (desc.z == 1u) latent_half_tile<F, Up, 1>(x, stage, planes, routes, 0u, col0, y, lane, tid);
  else if (desc.z == 2u) latent_half_tile<F, Up, 2>(x, stage, planes, routes, 0u, col0, y, lane, tid);
  else if (desc.z == 3u) latent_half_tile<F, Up, 3>(x, stage, planes, routes, 0u, col0, y, lane, tid);
  else latent_half_tile<F, Up, 4>(x, stage, planes, routes, 0u, col0, y, lane, tid);
}

// latent_batch_m with each column's 32 weights decoded from F.
template <class F, bool Up, ushort M>
__attribute__((noinline)) void latent_grid_batch_m(device bfloat *rows_x, LatentPlanes<F> planes,
                                                   device const uint *grouped_routes, uint col0, uint start,
                                                   uint row_count, threadgroup LatentBatchStage<Up> &stage, uint tid,
                                                   device bfloat *out) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr ushort N = LatentBatchStage<Up>::columns(), K = 32;
  auto a = tensor(rows_x, dextents<int, 2>{int(inputs), int(M)}, array<int, 2>{1, int(inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
      stage.w, dextents<int, 2>{int(K), int(N)}, array<int, 2>{1, int(K)});
  auto b = bt.template slice<K, N>(0, 0);
  constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<N / 32>> operation;
  auto accum = operation.template get_destination_cooperative_tensor<decltype(a.template slice<K, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;

  const LatentPlanes<F> w(planes, col0 + tid, inputs);
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(stage.w + tid * K);
  for (uint group = 0; group < inputs / K; ++group) {
#pragma unroll
    for (uint l = 0; l < 4u; ++l) {
      half4 lo, hi;
      float s;
      w.unit(group * 4u + l, lo, hi, s);
      dst[2u * l] = bfloat4(float4(lo) * s);
      dst[2u * l + 1u] = bfloat4(float4(hi) * s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto as = a.template slice<K, M>(int(group * K), 0);
    operation.run(as, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!Up) {
    if (tid < row_count) stage.tile_routes[tid] = grouped_routes[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) {
    if (!accum.is_valid_element(i)) continue;
    const auto index = accum.get_multidimensional_index(i);
    const uint r = index[1];
    if (r >= row_count) continue;
    const bfloat value = bfloat(accum[i]);
    const uint col = col0 + index[0];
    if constexpr (Up) {
      out[ulong(start + r) * outputs + col] = bfloat(clamped_square(float(value)));
    } else {
      out[ulong(stage.tile_routes[r]) * outputs + col] = value;
    }
  }
}

template <class F, bool Up>
kernel void latent_grid_batch(device bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]],
                              device const uint *grouped_routes [[buffer(2)]],
                              device const uint4 *tile_descs [[buffer(3)]], device bfloat *y [[buffer(4)]],
                              constant LatentSlotParams &at [[buffer(5)]], constant ulong *chunk_addrs [[buffer(6)]],
                              uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup LatentBatchStage<Up> stage;
  if (g.y >= tile_descs[0].y) return;
  const uint4 desc = tile_descs[2 + g.y];
  device const uchar *slot = latent_slot(slot_table, chunk_addrs, desc.x, at);
  if (!slot) return;
  const LatentPlanes<F> w(slot, at);
  device bfloat *rx = x + ulong(desc.y) * (Up ? LATENT_WIDTH : LATENT_HIDDEN);
  const uint col0 = g.x * LatentBatchStage<Up>::columns();
  // Tiles in steps of 8 rows: a row of padding costs as much as a row, and an
  // expert holds a few dozen rows of a chunk.
  switch ((desc.z + 7u) / 8u) {
#define LATENT_ROWS(M) latent_grid_batch_m<F, Up, M>(rx, w, grouped_routes, col0, desc.y, desc.z, stage, tid, y)
    case 1: LATENT_ROWS(8); break;
    case 2: LATENT_ROWS(16); break;
    case 3: LATENT_ROWS(24); break;
    case 4: LATENT_ROWS(32); break;
    case 5: LATENT_ROWS(40); break;
    case 6: LATENT_ROWS(48); break;
    case 7: LATENT_ROWS(56); break;
    default: LATENT_ROWS(64); break;
#undef LATENT_ROWS
  }
}

#define LATENT_GRID_ONE(F, f, up, way)                                                                    \
  template [[host_name("latent_" way "_streamed_" f)]] kernel decltype(latent_grid_project<F, up>)        \
      latent_grid_project<F, up>;                                                                         \
  template [[host_name("latent_" way "_dedup_streamed_" f)]] kernel decltype(latent_grid_dedup<F, up>)    \
      latent_grid_dedup<F, up>;                                                                           \
  template [[host_name("latent_" way "_half_streamed_" f)]] kernel decltype(latent_half_project<F, up>)   \
      latent_half_project<F, up>;                                                                         \
  template [[host_name("latent_" way "_half_dedup_streamed_" f)]] kernel decltype(latent_half_dedup<F, up>) \
      latent_half_dedup<F, up>;                                                                           \
  template [[host_name("latent_" way "_batch_streamed_" f)]] kernel decltype(latent_grid_batch<F, up>)    \
      latent_grid_batch<F, up>;
#define LATENT_GRID(F, f) LATENT_GRID_ONE(F, f, true, "expand") LATENT_GRID_ONE(F, f, false, "contract")
LATENT_GRID(LatentIQ2XXS, "iq2xxs")
LATENT_GRID(LatentIQ2XS, "iq2xs")
LATENT_GRID(LatentIQ2S, "iq2s")
LATENT_GRID(LatentIQ3XXS, "iq3xxs")
LATENT_GRID(LatentIQ1S, "iq1s")
LATENT_GRID(LatentIQ1M, "iq1m")
#undef LATENT_GRID
#undef LATENT_GRID_ONE

// One SIMD group per token (W1) or grouped hidden row (W2).
template<uint Width, class Destination>
inline void latent_quantize_row(device const bfloat2 *src, Destination dst, device float *scale, uint lane) {
  float peak = 0;
  for (uint i = lane; i < Width / 2; i += 32) {
    const float2 v = abs(float2(src[i]));
    peak = max(peak, max(v.x, v.y));
  }
  const Int8Block block = int8_activation_block(simd_max(peak));
  if (!lane) *scale = block.scale;
  for (uint i = lane; i < Width / 2; i += 32)
    dst[i] = char2(clamp(rint(float2(src[i]) * block.inverse), -127.0f, 127.0f));
}

kernel void latent_quantize_x(device const bfloat2 *x [[buffer(0)]], device char2 *tokens [[buffer(1)]],
                              device float *xs [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint at = g * (LATENT_WIDTH / 2);
  latent_quantize_row<LATENT_WIDTH>(x + at, tokens + at, xs + g, lane);
}

kernel void latent_gather_int8(device const uint2 *tokens [[buffer(0)]], device const uint *routes [[buffer(1)]],
                               device uint2 *grouped [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint words = LATENT_WIDTH / 8;
  grouped[g * words + tid] = tokens[(routes[g] / LATENT_ROUTES) * words + tid];
}

// Compact each row into its own first half, retaining the BF16 row stride.
// Finish all reads before overwriting any of this threadgroup's input.
kernel void latent_quantize_hidden(device bfloat2 *hidden [[buffer(0)]], device float *xs [[buffer(1)]],
                                   uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup char2 packed[LATENT_HIDDEN / 2];
  auto row = hidden + g * (LATENT_HIDDEN / 2);
  latent_quantize_row<LATENT_HIDDEN>(row, packed, xs + g, lane);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint i = lane; i < LATENT_HIDDEN / 16; i += 32)
    reinterpret_cast<device uint4 *>(row)[i] = reinterpret_cast<threadgroup uint4 *>(packed)[i];
}

// The half-unit E2M1 codes fit exactly in signed bytes for exponent shifts
// 0..3. A W2 exponent below the base wraps to a large unsigned shift; leave
// its product out here and restore the entire block in latent_correct_int8.
template<bool Up>
inline void latent_unpack_int8(device const uchar *codes, device const uchar *exps, constant uchar2 *pairs,
                               uint block, uint base, threadgroup int8_t *out) {
  const uint shift = uint(exps[block]) - base;
  auto src = reinterpret_cast<device const uchar4 *>(codes + block * 16);
  auto dst = reinterpret_cast<threadgroup uchar2 *>(out);
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const uchar4 bytes = src[i];
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uchar2 q = pairs[bytes[j]] << uchar(shift & 3u);
      dst[4 * i + j] = (!Up && shift > 3u) ? uchar2(0) : q;
    }
  }
}

template<bool Up, ushort M, class T>
__attribute__((noinline)) void latent_int8_m(device int8_t *x, device const uchar *codes, device const uchar *exps,
                                             device const uint *routes, uint4 tile, device T *out,
                                             device const uchar *bases, device const float *xs, constant uchar2 *pairs,
                                             uint col, uint tid, threadgroup int8_t *stage) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint stride = Up ? inputs : inputs * 2;
  constexpr ushort N = LATENT_INT8_TILE, K = 64;
  constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<2>> op;
  auto a = tensor(x + tile.y * stride, extents<int, stride, M>{});
  auto b = tensor(stage, extents<int, K, N>{});
  auto acc = op.template get_destination_cooperative_tensor<decltype(a.template slice<K, M>(0, 0)), decltype(b), int>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
  const uint first = tile.x * outputs + col;
  const uint channel = first + tid;
  const uint base = bases[channel];
  for (uint k = 0; k < inputs; k += K) {
    const uint block = channel * (inputs / 32) + k / 32;
    latent_unpack_int8<Up>(codes, exps, pairs, block, base, stage + tid * K);
    latent_unpack_int8<Up>(codes, exps, pairs, block + 1, base, stage + tid * K + 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto ax = a.template slice<K, M>(int(k), 0);
    op.run(ax, b, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    if (uint(index[1]) >= tile.z) continue;
    const uint row = tile.y + index[1], c = index[0];
    const uint route = routes[row];
    const float sw = as_type<float>((uint(bases[first + c]) - 1) << 23);
    const float value = float(acc[i]) * xs[Up ? route / LATENT_ROUTES : row] * sw;
    if constexpr (Up)
      out[row * outputs + col + c] = bfloat(clamped_square(float(bfloat(value))));
    else
      out[route * outputs + col + c] = value;
  }
}

#define LATENT_INT8_M(M) latent_int8_m<up, M>(x, codes, exps, routes, tile, out, bases, xs, pairs, col, tid, stage)
#define LATENT_INT8_BATCH(name, expand, T) \
kernel void name(device int8_t *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const uchar *exps [[buffer(2)]], device const uint *routes [[buffer(3)]], \
                 device const uint4 *tiles [[buffer(4)]], device T *out [[buffer(5)]], \
                 device const uchar *bases [[buffer(6)]], device const float *xs [[buffer(7)]], \
                 constant uchar2 *pairs [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]]) { \
  constexpr bool up = expand; \
  alignas(16) threadgroup int8_t stage[LATENT_INT8_TILE * 64]; \
  if (g.y >= tiles[0].y) return; \
  const uint4 tile = tiles[2 + g.y]; \
  const uint col = g.x * LATENT_INT8_TILE; \
  if (tile.z <= 8)       LATENT_INT8_M(8); \
  else if (tile.z <= 16) LATENT_INT8_M(16); \
  else if (tile.z <= 32) LATENT_INT8_M(32); \
  else if (tile.z <= 48) LATENT_INT8_M(48); \
  else                   LATENT_INT8_M(64); \
}
LATENT_INT8_BATCH(latent_expand_int8, true, bfloat)
LATENT_INT8_BATCH(latent_contract_int8, false, float)
#undef LATENT_INT8_BATCH
#undef LATENT_INT8_M

// One job per exceptional W2 channel. A grouped row has exactly one
// original route, so each scatter destination has a single owner.
kernel void latent_correct_int8(device const char2 *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                 device const uchar *exps [[buffer(2)]], device const uint *routes [[buffer(3)]],
                                 device const uint *starts [[buffer(4)]], device float *out [[buffer(5)]],
                                 device const LatentInt8Correction *jobs [[buffer(6)]],
                                 device const uchar *blocks [[buffer(7)]], device const float *xs [[buffer(8)]],
                                 constant char2 *pairs [[buffer(9)]], uint g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const auto job = jobs[g];
  const uint expert = job.channel / LATENT_WIDTH;
  for (uint row = starts[expert] + lane; row < starts[expert + 1]; row += 32) {
    float correction = 0;
    for (uint j = job.begin; j < job.end; ++j) {
      const uint b = blocks[j], block = job.channel * (LATENT_HIDDEN / 32) + b;
      const float scale = as_type<float>((uint(exps[block]) - 1) << 23) * xs[row];
      float2 partial = 0;
#pragma unroll
      for (uint p = 0; p < 16; ++p)
        partial += float2(x[row * LATENT_HIDDEN + b * 16 + p]) * float2(pairs[codes[block * 16 + p]]);
      correction += (partial.x + partial.y) * scale;
    }
    out[routes[row] * LATENT_WIDTH + job.channel % LATENT_WIDTH] += correction;
  }
}

// Prediction pairs the next embedding with the preceding target readout.
// Both halves have their own RMS scale.
kernel void prediction_pair(device const uint *tokens [[buffer(0)]], device const bfloat *table [[buffer(1)]],
                            device const bfloat *hidden [[buffer(2)]], device const bfloat *norm_e [[buffer(3)]],
                            device const bfloat *norm_h [[buffer(4)]], device bfloat *pair [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  device const bfloat *x = group.x ? hidden + group.y * WIDE_WIDTH : table + tokens[group.y] * WIDE_WIDTH;
  device const bfloat *norm = group.x ? norm_h : norm_e;
  float square = 0;
  for (uint c = tid; c < WIDE_WIDTH; c += 256) square += float(x[c]) * float(x[c]);
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint c = tid; c < WIDE_WIDTH; c += 256)
    pair[(2 * group.y + group.x) * WIDE_WIDTH + c] = bfloat(float(x[c]) * scale * float(norm[c]));
}

// `embedded(row, c)` is value c of token `row`'s embedding.
template <class Embedded>
inline void prediction_pair_impl(device const uint *tokens, device const bfloat *hidden, device const bfloat *norm_e,
                                 device const bfloat *norm_h, device bfloat *pair, threadgroup float *partial,
                                 uint2 group, uint tid, uint lane, uint sg, Embedded embedded) {
  device const bfloat *norm = group.x ? norm_h : norm_e;
  float vals[WIDE_WIDTH / 256];
  float square = 0;
  if (group.x) {
    device const bfloat *x = hidden + ulong(group.y) * WIDE_WIDTH;
    for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
      const float v = float(x[i * 256u + tid]);
      vals[i] = v;
      square += v * v;
    }
  } else {
    const ulong row = ulong(tokens[group.y]);
    for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
      const float v = float(bfloat(embedded(row, i * 256u + tid)));
      vals[i] = v;
      square += v * v;
    }
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
    const uint c = i * 256u + tid;
    pair[(2 * group.y + group.x) * WIDE_WIDTH + c] = bfloat(vals[i] * scale * float(norm[c]));
  }
}

template<typename ScaleT>
inline void prediction_pair_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                                    device const bfloat *hidden, device const bfloat *norm_e,
                                    device const bfloat *norm_h, device bfloat *pair, threadgroup float *partial,
                                    uint2 group, uint tid, uint lane, uint sg) {
  prediction_pair_impl(tokens, hidden, norm_e, norm_h, pair, partial, group, tid, lane, sg, [&](ulong row, uint c) {
    return float(codes[row * WIDE_WIDTH + c]) * float(scales[row * (WIDE_WIDTH / 32u) + (c >> 5)]);
  });
}

template <class F>
kernel void prediction_pair_k(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]],
                              device const bfloat *hidden [[buffer(2)]], device const bfloat *norm_e [[buffer(3)]],
                              device const bfloat *norm_h [[buffer(4)]], device bfloat *pair [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  prediction_pair_impl(tokens, hidden, norm_e, norm_h, pair, partial, group, tid, lane, sg, [&](ulong row, uint c) {
    return trunk_weight<F>(table + row * (WIDE_WIDTH / 256u * F::Bytes), c);
  });
}
template [[host_name("prediction_pair_q4k")]] kernel decltype(prediction_pair_k<TrunkQ4K>) prediction_pair_k<TrunkQ4K>;
template [[host_name("prediction_pair_q5k")]] kernel decltype(prediction_pair_k<TrunkQ5K>) prediction_pair_k<TrunkQ5K>;

kernel void prediction_pair_q8(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                               device const bfloat *scales [[buffer(2)]], device const bfloat *hidden [[buffer(3)]],
                               device const bfloat *norm_e [[buffer(4)]], device const bfloat *norm_h [[buffer(5)]],
                               device bfloat *pair [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  prediction_pair_q8_impl(tokens, codes, scales, hidden, norm_e, norm_h, pair, partial, group, tid, lane, sg);
}

kernel void prediction_pair_q8_f16(device const uint *tokens [[buffer(0)]], device const char *codes [[buffer(1)]],
                                   device const half *scales [[buffer(2)]], device const bfloat *hidden [[buffer(3)]],
                                   device const bfloat *norm_e [[buffer(4)]], device const bfloat *norm_h [[buffer(5)]],
                                   device bfloat *pair [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  prediction_pair_q8_impl(tokens, codes, scales, hidden, norm_e, norm_h, pair, partial, group, tid, lane, sg);
}

kernel void prediction_norm(device const bfloat *row [[buffer(0)]], device const bfloat *norm [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float square = 0;
  for (uint c = tid; c < WIDE_WIDTH; c += 256) {
    const float x = float(row[r * WIDE_WIDTH + c]);
    square += x * x;
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  for (uint c = tid; c < WIDE_WIDTH; c += 256)
    out[r * WIDE_WIDTH + c] = bfloat(float(row[r * WIDE_WIDTH + c]) * scale * float(norm[c]));
}

// Pack each lane's anchor token and drafted proposals into contiguous target verify IDs.
// meta[l] = {targetRowOffset, proposals, predSlot, predCount}.
kernel void pack_verify_ids(device const uint *anchor_ids [[buffer(0)]], device const uint *draft_ids [[buffer(1)]],
                            device const uint4 *meta [[buffer(2)]], device uint *target_ids [[buffer(3)]],
                            constant uint &lanes [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= lanes) return;
  const uint4 m = meta[tid];
  target_ids[m.x] = anchor_ids[tid];
  for (uint j = 0; j < m.y; ++j) target_ids[m.x + 1u + j] = draft_ids[(j + 1u) * m.w + m.z];
}

// Pack anchor + up to m.y DFlash2 tree tokens (clamped to tree_sizes[tid]) into target_ids.
// meta[p] = {dstRowOff, proposals, treeStride, 0}.
kernel void pack_dflash_verify_ids(device const uint *tree_tokens [[buffer(0)]],
                                   device const uint *tree_sizes [[buffer(1)]],
                                   device const uint4 *meta [[buffer(2)]], device uint *target_ids [[buffer(3)]],
                                   constant uint &lanes [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= lanes) return;
  const uint4 m = meta[tid];
  const uint base = tid * m.z;
  const uint anchor = tree_tokens[base];
  const uint avail = tree_sizes[tid];
  target_ids[m.x] = anchor;
  for (uint j = 0; j < m.y; ++j)
    target_ids[m.x + 1u + j] = (j + 1u < avail) ? tree_tokens[base + 1u + j] : anchor;
}

// Pack per-lane (token, target readout) rows for batched MTP KV-cache rebuild.
// meta[l] = {dstRowOff, srcRowOff, count, (skip << 31) | laneIndex}.
kernel void pack_mtp_cache_rows(device const uint *target_ids [[buffer(0)]],
                                device const bfloat *batch_readout [[buffer(1)]],
                                device const bfloat *prev_readouts [[buffer(2)]],
                                device const uint4 *meta [[buffer(3)]], device uint *mtp_tokens [[buffer(4)]],
                                device bfloat *mtp_hidden [[buffer(5)]], constant TextPackCacheParams &p [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  const uint k = group.x;
  const uint l = group.y;
  if (l >= p.lanes) return;
  const uint4 m = meta[l];
  if (k >= m.z) return;
  const uint skip = m.w >> 31;
  const uint lane_idx = m.w & 0x7fffffffu;
  const uint dst_row = m.x + k;
  if (!tid) mtp_tokens[dst_row] = target_ids[m.y + k + skip];
  device const bfloat *src = (!skip && k == 0u) ? (prev_readouts + ulong(lane_idx) * p.width)
                                                : (batch_readout + ulong(m.y + k - (1u - skip)) * p.width);
  device const uint4 *src4 = reinterpret_cast<device const uint4 *>(src);
  device uint4 *dst4 = reinterpret_cast<device uint4 *>(mtp_hidden + ulong(dst_row) * p.width);
  const uint quads = p.width / 8u;
  for (uint q = tid; q < quads; q += 256u) dst4[q] = src4[q];
}

// Gather selected BF16 rows into a contiguous destination buffer.
kernel void gather_bf16_rows(device const bfloat *src [[buffer(0)]], device const uint *indices [[buffer(1)]],
                             device bfloat *dst [[buffer(2)]], constant uint &width [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint src_row = indices[group];
  device const uint4 *src4 = reinterpret_cast<device const uint4 *>(src + ulong(src_row) * width);
  device uint4 *dst4 = reinterpret_cast<device uint4 *>(dst + ulong(group) * width);
  const uint quads = width / 8u;
  for (uint q = tid; q < quads; q += 256u) dst4[q] = src4[q];
}

// ============================================================================
// 2-bit unshrunk least-squares proxy draft head + exact Top-64 rescore
// ============================================================================

inline void text_proxy_quantize_block(thread const float (&w)[32], thread uint &out_lo, thread uint &out_hi,
                                      thread half &out_scale) {
  float max_abs = 0.0f;
  float w_norm2 = 0.0f;
  for (uint k = 0; k < 32u; ++k) {
    const float v = w[k];
    max_abs = max(max_abs, fabs(v));
    w_norm2 += v * v;
  }
  uint best_lo = 0u, best_hi = 0u;
  float best_obj = -1.0f;
  float best_nc2 = 1.0f;
  float best_dot = 0.0f;
  if (max_abs > 1e-8f && isfinite(w_norm2) && w_norm2 > 0.0f) {
    constexpr float fracs[6] = {0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f};
    for (uint s = 0; s < 6u; ++s) {
      const float step = max_abs * fracs[s];
      float d = 0.0f, nc2 = 0.0f;
      uint lo = 0u, hi = 0u;
      for (uint k = 0; k < 32u; ++k) {
        const float v = w[k];
        const uint q = (v < -step) ? 0u : ((v < 0.0f) ? 1u : ((v < step) ? 2u : 3u));
        const float c = float(q) - 1.5f;
        d += v * c;
        nc2 += c * c;
        if (k < 16u) lo |= (q << (2u * k));
        else hi |= (q << (2u * (k - 16u)));
      }
      const float obj = (d > 0.0f) ? (d * d / nc2) : -1.0f;
      if (obj > best_obj) {
        best_obj = obj;
        best_nc2 = nc2;
        best_dot = d;
        best_lo = lo;
        best_hi = hi;
      }
    }
  }
  out_lo = best_lo;
  out_hi = best_hi;
  out_scale = (best_dot > 0.0f && best_nc2 > 0.0f) ? half(sqrt(w_norm2 / best_nc2)) : half(0.0f);
}

// A kept head's p.kept_rows logits a row, spread over the vocabulary's: token
// t's at token_rows[t], TEXT_LOGIT_OFF for one past them.
kernel void text_spread_kept(device const float *kept [[buffer(0)]], device const uint *token_rows [[buffer(1)]],
                             device float *logits [[buffer(2)]], constant TextKeptParams &p [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint token = group.x * 256u + tid, row = group.y;
  if (token >= p.vocabulary || row >= p.rows) return;
  const uint at = token_rows[token];
  logits[ulong(row) * p.vocabulary + token] = at < p.kept_rows ? kept[ulong(row) * p.kept_rows + at] : TEXT_LOGIT_OFF;
}

// A kept head's drafts, from its rows to their tokens. The 1000 special tokens
// are its first rows, so the proxy's allow masks read rows as ids.
kernel void text_proxy_map_kept(device const uint *row_tokens [[buffer(0)]], device uint *ids [[buffer(1)]],
                                device TextProxySampleDist *dist [[buffer(2)]],
                                device const TextDraftRowParams *row_params [[buffer(3)]],
                                uint row [[thread_position_in_grid]]) {
  ids[row] = row_tokens[ids[row]];
  // A greedy row's distribution is not written: what it holds is older.
  if (!(row_params[row].inv_temperature > 0.0f)) return;
  const uint count = min(dist[row].count, TEXT_PROXY_TOP_CANDS);
  for (uint i = 0; i < count; ++i) dist[row].ids[i] = row_tokens[dist[row].ids[i]];
  dist[row].token = ids[row];
}

inline void text_proxy_pack_store(uint dst_row, uint src_tok, uint lo, uint hi, half sc,
                                  threadgroup uint (&tg_lo)[TEXT_PROXY_BLOCKS],
                                  threadgroup uint (&tg_hi)[TEXT_PROXY_BLOCKS],
                                  threadgroup half (&tg_sc)[TEXT_PROXY_BLOCKS],
                                  device uint4 *proxy_codes, device half2 *proxy_scales, device uint *dv2v,
                                  uint tid) {
  tg_lo[tid] = lo;
  tg_hi[tid] = hi;
  tg_sc[tid] = sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < TEXT_PROXY_GPS) {
    const uint tile = dst_row >> 5;
    const uint lane_in_tile = dst_row & 31u;
    const ulong out_idx = (ulong(tile) * TEXT_PROXY_GPS + tid) * 32u + lane_in_tile;
    proxy_codes[out_idx] = uint4(tg_lo[2u * tid], tg_hi[2u * tid], tg_lo[2u * tid + 1u], tg_hi[2u * tid + 1u]);
    proxy_scales[out_idx] = half2(tg_sc[2u * tid], tg_sc[2u * tid + 1u]);
  }
  if (!tid) dv2v[dst_row] = src_tok;
}

kernel void text_proxy_pack_rows_q8(device const uchar *codes [[buffer(0)]],
                                    device const bfloat *scales [[buffer(1)]],
                                    device const uint2 *pairs [[buffer(2)]],
                                    device uint4 *proxy_codes [[buffer(3)]],
                                    device half2 *proxy_scales [[buffer(4)]],
                                    device uint *dv2v [[buffer(5)]],
                                    constant TextProxyPackParams &p [[buffer(6)]],
                                    uint g [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_lo[TEXT_PROXY_BLOCKS];
  threadgroup uint tg_hi[TEXT_PROXY_BLOCKS];
  threadgroup half tg_sc[TEXT_PROXY_BLOCKS];
  if (g >= p.count) return;
  const uint dst_row = p.sequential ? (p.base_row + g) : pairs[g].x;
  const uint src_tok = p.sequential ? (p.base_row + g) : pairs[g].y;
  const float sc = float(scales[ulong(src_tok) * TEXT_PROXY_BLOCKS + tid]);
  device const char *c_ptr = reinterpret_cast<device const char *>(codes + ulong(src_tok) * WIDE_WIDTH + ulong(tid) * 32u);
  float w[32];
  for (uint k = 0; k < 32u; ++k) w[k] = float(c_ptr[k]) * sc;
  uint lo = 0u, hi = 0u;
  half qsc = half(0.0f);
  text_proxy_quantize_block(w, lo, hi, qsc);
  text_proxy_pack_store(dst_row, src_tok, lo, hi, qsc, tg_lo, tg_hi, tg_sc, proxy_codes, proxy_scales, dv2v, tid);
}

kernel void text_proxy_pack_rows_bf16(device const bfloat *weight [[buffer(0)]],
                                      device const uint2 *pairs [[buffer(1)]],
                                      device uint4 *proxy_codes [[buffer(2)]],
                                      device half2 *proxy_scales [[buffer(3)]],
                                      device uint *dv2v [[buffer(4)]],
                                      constant TextProxyPackParams &p [[buffer(5)]],
                                      uint g [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_lo[TEXT_PROXY_BLOCKS];
  threadgroup uint tg_hi[TEXT_PROXY_BLOCKS];
  threadgroup half tg_sc[TEXT_PROXY_BLOCKS];
  if (g >= p.count) return;
  const uint dst_row = p.sequential ? (p.base_row + g) : pairs[g].x;
  const uint src_tok = p.sequential ? (p.base_row + g) : pairs[g].y;
  device const bfloat *w_ptr = weight + ulong(src_tok) * WIDE_WIDTH + ulong(tid) * 32u;
  float w[32];
  for (uint k = 0; k < 32u; ++k) w[k] = float(w_ptr[k]);
  uint lo = 0u, hi = 0u;
  half qsc = half(0.0f);
  text_proxy_quantize_block(w, lo, hi, qsc);
  text_proxy_pack_store(dst_row, src_tok, lo, hi, qsc, tg_lo, tg_hi, tg_sc, proxy_codes, proxy_scales, dv2v, tid);
}

kernel void text_proxy_prep_x(device const bfloat *x [[buffer(0)]],
                              device half4 *x_half [[buffer(1)]],
                              device float *x_bias [[buffer(2)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSgs = TEXT_PROXY_BLOCKS / 32u;
  threadgroup float sg_max[kSgs];
  const uint row = g.y;
  device const uint4 *xq = reinterpret_cast<device const uint4 *>(x + ulong(row) * WIDE_WIDTH + ulong(tid) * 32u);
  float vals[32];
  float bmax = 0.0f;
  float bsum = 0.0f;
  for (uint q = 0; q < 4u; ++q) {
    const uint4 xv = xq[q];
    const float4 a = float4(as_type<bfloat4>(xv.xy));
    const float4 c = float4(as_type<bfloat4>(xv.zw));
    vals[q * 8u + 0u] = a.x; vals[q * 8u + 1u] = a.y; vals[q * 8u + 2u] = a.z; vals[q * 8u + 3u] = a.w;
    vals[q * 8u + 4u] = c.x; vals[q * 8u + 5u] = c.y; vals[q * 8u + 6u] = c.z; vals[q * 8u + 7u] = c.w;
    bmax = max(bmax, max(max(fabs(a.x), fabs(a.y)), max(fabs(a.z), fabs(a.w))));
    bmax = max(bmax, max(max(fabs(c.x), fabs(c.y)), max(fabs(c.z), fabs(c.w))));
    bsum += (a.x + a.y + a.z + a.w) + (c.x + c.y + c.z + c.w);
  }
  const float sm = simd_max(bmax);
  if (!lane) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = 0.0f;
  for (uint s = 0; s < kSgs; ++s) row_max = max(row_max, sg_max[s]);
  const float inv = (row_max > 0.0f && isfinite(row_max)) ? (1.0f / row_max) : 1.0f;
  device half4 *xh = x_half + ulong(row) * (WIDE_WIDTH / 4u) + ulong(tid) * 8u;
  for (uint q = 0; q < 8u; ++q) {
    xh[q] = half4(vals[q * 4u + 0u] * inv, vals[q * 4u + 1u] * inv, vals[q * 4u + 2u] * inv, vals[q * 4u + 3u] * inv);
  }
  x_bias[ulong(row) * TEXT_PROXY_BLOCKS + tid] = -1.5f * bsum * inv;
}

inline float text_proxy_dot16(uint word, device const half4 *xh) {
  const half4 w0 = half4(word & 3u, (word >> 2) & 3u, (word >> 4) & 3u, (word >> 6) & 3u);
  const half4 w1 = half4((word >> 8) & 3u, (word >> 10) & 3u, (word >> 12) & 3u, (word >> 14) & 3u);
  const half4 w2 = half4((word >> 16) & 3u, (word >> 18) & 3u, (word >> 20) & 3u, (word >> 22) & 3u);
  const half4 w3 = half4((word >> 24) & 3u, (word >> 26) & 3u, (word >> 28) & 3u, (word >> 30) & 3u);
  half4 s = w0 * xh[0];
  s = fma(w1, xh[1], s);
  s = fma(w2, xh[2], s);
  s = fma(w3, xh[3], s);
  return float(s.x + s.y) + float(s.z + s.w);
}

template<uint Live>
inline void text_proxy_score_rows(device const half4 *x_half, device const float *x_bias,
                                  device const uint4 *proxy_codes, device const half2 *proxy_scales,
                                  device const uint *dv2v, device const TextDraftRowParams *row_params,
                                  device float *cand_val, device uint *cand_row,
                                  constant TextProxyScoreParams &p, uint tile, uint lane, uint sg,
                                  threadgroup float (&tg_acc)[4][32]) {
  constexpr uint kRowHalf4 = WIDE_WIDTH / 4u;
  float acc[Live];
#pragma unroll
  for (uint r = 0; r < Live; ++r) acc[r] = 0.0f;
  const ulong tile_base = ulong(tile) * TEXT_PROXY_GPS * 32u + lane;
  for (uint gp = sg; gp < TEXT_PROXY_GPS; gp += 4u) {
    const ulong idx = tile_base + ulong(gp) * 32u;
    const uint4 q = proxy_codes[idx];
    const half2 sc = proxy_scales[idx];
    const float sc0 = float(sc.x), sc1 = float(sc.y);
    const uint h_off = gp * 16u;
    const uint b_off = gp * 2u;
#pragma unroll
    for (uint r = 0; r < Live; ++r) {
      device const half4 *xh = x_half + ulong(r) * kRowHalf4 + h_off;
      const float d0 = (text_proxy_dot16(q.x, xh) + text_proxy_dot16(q.y, xh + 4u)) +
                       x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off];
      const float d1 = (text_proxy_dot16(q.z, xh + 8u) + text_proxy_dot16(q.w, xh + 12u)) +
                       x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off + 1u];
      acc[r] = fma(sc0, d0, fma(sc1, d1, acc[r]));
    }
  }
  const uint proxy_r = tile * TEXT_PROXY_TILE_ROWS + lane;
  const uint tok = dv2v[proxy_r];
  for (uint r = 0; r < Live; ++r) {
    tg_acc[sg][lane] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
      const float raw = (tg_acc[0][lane] + tg_acc[1][lane]) + (tg_acc[2][lane] + tg_acc[3][lane]);
      const bool ok = (tok < p.vocab_size) && text_token_allowed(tok, row_params[r].allow_mask) && isfinite(raw);
      float v = ok ? raw : -INFINITY;
      for (uint k = 0; k < 4u; ++k) {
        const float best = simd_max(v);
        const uint win = simd_min(v == best ? lane : 32u);
        if (!lane) {
          const ulong out_off = (ulong(r) * p.n_tiles + tile) * 4u + k;
          cand_val[out_off] = best;
          cand_row[out_off] = (best > -INFINITY && win < 32u) ? (tile * TEXT_PROXY_TILE_ROWS + win) : UINT_MAX;
        }
        if (lane == win) v = -INFINITY;
      }
    }
    if constexpr (Live > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void text_proxy_score(device const half4 *x_half [[buffer(0)]],
                             device const float *x_bias [[buffer(1)]],
                             device const uint4 *proxy_codes [[buffer(2)]],
                             device const half2 *proxy_scales [[buffer(3)]],
                             device const uint *dv2v [[buffer(4)]],
                             device const TextDraftRowParams *row_params [[buffer(5)]],
                             device float *cand_val [[buffer(6)]],
                             device uint *cand_row [[buffer(7)]],
                             constant TextProxyScoreParams &p [[buffer(8)]],
                             uint tile [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tile >= p.n_tiles) return;
  threadgroup float tg_acc[4][32];
  const uint live = min(8u, p.rows);
  if (live == 1u) {
    text_proxy_score_rows<1>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 2u) {
    text_proxy_score_rows<2>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 3u) {
    text_proxy_score_rows<3>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else if (live == 4u) {
    text_proxy_score_rows<4>(x_half, x_bias, proxy_codes, proxy_scales, dv2v, row_params, cand_val, cand_row, p, tile,
                             lane, sg, tg_acc);
  } else {
    constexpr uint kRowHalf4 = WIDE_WIDTH / 4u;
    float acc[8];
    for (uint r = 0; r < live; ++r) acc[r] = 0.0f;
    const ulong tile_base = ulong(tile) * TEXT_PROXY_GPS * 32u + lane;
    for (uint gp = sg; gp < TEXT_PROXY_GPS; gp += 4u) {
      const ulong idx = tile_base + ulong(gp) * 32u;
      const uint4 q = proxy_codes[idx];
      const half2 sc = proxy_scales[idx];
      const float sc0 = float(sc.x), sc1 = float(sc.y);
      const uint h_off = gp * 16u;
      const uint b_off = gp * 2u;
      for (uint r = 0; r < live; ++r) {
        device const half4 *xh = x_half + ulong(r) * kRowHalf4 + h_off;
        const float d0 = (text_proxy_dot16(q.x, xh) + text_proxy_dot16(q.y, xh + 4u)) +
                         x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off];
        const float d1 = (text_proxy_dot16(q.z, xh + 8u) + text_proxy_dot16(q.w, xh + 12u)) +
                         x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off + 1u];
        acc[r] = fma(sc0, d0, fma(sc1, d1, acc[r]));
      }
    }
    const uint proxy_r = tile * TEXT_PROXY_TILE_ROWS + lane;
    const uint tok = dv2v[proxy_r];
    for (uint r = 0; r < live; ++r) {
      tg_acc[sg][lane] = acc[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!sg) {
        const float raw = (tg_acc[0][lane] + tg_acc[1][lane]) + (tg_acc[2][lane] + tg_acc[3][lane]);
        const bool ok = (tok < p.vocab_size) && text_token_allowed(tok, row_params[r].allow_mask) && isfinite(raw);
        float v = ok ? raw : -INFINITY;
        for (uint k = 0; k < 4u; ++k) {
          const float best = simd_max(v);
          const uint win = simd_min(v == best ? lane : 32u);
          if (!lane) {
            const ulong out_off = (ulong(r) * p.n_tiles + tile) * 4u + k;
            cand_val[out_off] = best;
            cand_row[out_off] = (best > -INFINITY && win < 32u) ? (tile * TEXT_PROXY_TILE_ROWS + win) : UINT_MAX;
          }
          if (lane == win) v = -INFINITY;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

inline void text_proxy_select_top64(device const float *cand_val, device const uint *cand_row,
                                    device const uint *dv2v, uint row, uint n_cands,
                                    threadgroup float (&tg_val)[256], threadgroup uint (&tg_row)[256],
                                    threadgroup uint (&tg_tok)[TEXT_PROXY_TOP_CANDS],
                                    threadgroup float (&tg_exact)[TEXT_PROXY_TOP_CANDS],
                                    uint tid, uint lane, uint sg) {
  device const float *cv = cand_val + ulong(row) * n_cands;
  device const uint *cr = cand_row + ulong(row) * n_cands;
  // The candidates this thread reads, one in every 512: 9 for a draft's proposal, more for a whole head.
  float lv[TEXT_PROXY_SELECT_STEPS];
  uint lr[TEXT_PROXY_SELECT_STEPS];
  const uint steps = min((n_cands + 511u) / 512u, TEXT_PROXY_SELECT_STEPS);
  for (uint k = 0; k < steps; ++k) {
    const uint idx = k * 512u + tid;
    if (idx < n_cands) {
      const float v = cv[idx];
      lv[k] = isfinite(v) ? v : -INFINITY;
      lr[k] = isfinite(v) ? cr[idx] : UINT_MAX;
    } else {
      lv[k] = -INFINITY;
      lr[k] = UINT_MAX;
    }
  }
  for (uint m = 0; m < 16u; ++m) {
    float t_best = -INFINITY;
    uint t_row = UINT_MAX;
    uint t_pos = 0u;
    for (uint k = 0; k < steps; ++k) {
      if (lv[k] > t_best || (lv[k] == t_best && lr[k] < t_row)) {
        t_best = lv[k];
        t_row = lr[k];
        t_pos = k;
      }
    }
    const float s_max = simd_max(t_best);
    const uint win_lane = simd_min(t_best == s_max ? lane : 32u);
    const uint win_row = simd_broadcast(t_row, win_lane);
    if (!lane) {
      tg_val[sg * 16u + m] = s_max;
      tg_row[sg * 16u + m] = win_row;
    }
    if (lane == win_lane && s_max > -INFINITY) lv[t_pos] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint size = 2u; size <= 256u; size <<= 1) {
    for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
      if (tid < 256u) {
        const uint partner = tid ^ stride;
        if (partner > tid) {
          const bool descending = ((tid & size) == 0u);
          const float va = tg_val[tid], vb = tg_val[partner];
          const uint ra = tg_row[tid], rb = tg_row[partner];
          const bool a_better = (va > vb) || (va == vb && ra < rb);
          const bool swap = descending ? !a_better : a_better;
          if (swap) {
            tg_val[tid] = vb; tg_val[partner] = va;
            tg_row[tid] = rb; tg_row[partner] = ra;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid < TEXT_PROXY_TOP_CANDS) {
    const uint pr = tg_row[tid];
    const uint max_proxy_rows = n_cands * 8u;
    tg_tok[tid] = (pr < max_proxy_rows && tg_val[tid] > -INFINITY) ? dv2v[pr] : UINT_MAX;
    tg_exact[tid] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void text_proxy_finalize(uint row, uint vocab_size, device const TextDraftRowParams *row_params,
                                threadgroup const uint (&tg_tok)[TEXT_PROXY_TOP_CANDS],
                                threadgroup const float (&tg_exact)[TEXT_PROXY_TOP_CANDS],
                                device uint *ids_out, device TextProxySampleDist *sample_dist) {
  const TextDraftRowParams rp = row_params[row];
  if (rp.inv_temperature > 0.0f) {
    uint valid_tok[TEXT_PROXY_TOP_CANDS];
    float valid_val[TEXT_PROXY_TOP_CANDS];
    uint n_valid = 0u;
    float max_v = -INFINITY;
    for (uint k = 0; k < TEXT_PROXY_TOP_CANDS; ++k) {
      const uint tok = tg_tok[k];
      const float v = tg_exact[k];
      if (tok < vocab_size && text_token_allowed(tok, rp.allow_mask) && isfinite(v)) {
        valid_tok[n_valid] = tok;
        valid_val[n_valid] = v;
        if (v > max_v) max_v = v;
        ++n_valid;
      }
    }
    if (n_valid == 0u) {
      ids_out[row] = 1000u;
      sample_dist[row].token = 1000u;
      sample_dist[row].count = 0u;
      return;
    }
    float w[TEXT_PROXY_TOP_CANDS];
    float total = 0.0f;
    for (uint i = 0; i < n_valid; ++i) {
      w[i] = exp((valid_val[i] - max_v) * rp.inv_temperature);
      total += w[i];
    }
    const float inv_tot = total > 0.0f ? (1.0f / total) : (1.0f / float(n_valid));
    ulong z = ulong(rp.seed_lo) | (ulong(rp.seed_hi) << 32);
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const float u = (float(uint(z >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    float cdf = 0.0f;
    uint chosen = valid_tok[n_valid - 1u];
    bool picked = false;
    for (uint i = 0; i < n_valid; ++i) {
      const float pr = w[i] * inv_tot;
      sample_dist[row].ids[i] = valid_tok[i];
      sample_dist[row].probs[i] = pr;
      cdf += pr;
      if (!picked && u <= cdf) {
        chosen = valid_tok[i];
        picked = true;
      }
    }
    ids_out[row] = chosen;
    sample_dist[row].token = chosen;
    sample_dist[row].count = n_valid;
  } else {
    float best_v = -INFINITY;
    uint best_tok = UINT_MAX;
    for (uint k = 0; k < TEXT_PROXY_TOP_CANDS; ++k) {
      const uint tok = tg_tok[k];
      const float v = tg_exact[k];
      if (tok < vocab_size && text_token_allowed(tok, rp.allow_mask) && isfinite(v)) {
        if (v > best_v || (v == best_v && tok < best_tok)) {
          best_v = v;
          best_tok = tok;
        }
      }
    }
    ids_out[row] = (best_tok != UINT_MAX) ? best_tok : 1000u;
  }
}

kernel void text_proxy_rescore_q8(device const bfloat *x [[buffer(0)]],
                                  device const uchar *codes [[buffer(1)]],
                                  device const bfloat *scales [[buffer(2)]],
                                  device const uint *dv2v [[buffer(3)]],
                                  device const float *cand_val [[buffer(4)]],
                                  device const uint *cand_row [[buffer(5)]],
                                  device const TextDraftRowParams *row_params [[buffer(6)]],
                                  device uint *ids_out [[buffer(7)]],
                                  device TextProxySampleDist *sample_dist [[buffer(8)]],
                                  constant TextProxyRescoreParams &p [[buffer(9)]],
                                  uint2 g [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat x_tg[WIDE_WIDTH];
  threadgroup float tg_val[256];
  threadgroup uint tg_row[256];
  threadgroup uint tg_tok[TEXT_PROXY_TOP_CANDS];
  threadgroup float tg_exact[TEXT_PROXY_TOP_CANDS];
  const uint row = g.y;
  if (row >= p.rows) return;
  for (uint i = tid; i < WIDE_WIDTH; i += 512u) x_tg[i] = x[ulong(row) * WIDE_WIDTH + i];
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, tg_val, tg_row, tg_tok, tg_exact, tid, lane, sg);
  threadgroup const uint4 *x_quads = reinterpret_cast<threadgroup const uint4 *>(x_tg);
  constexpr uint blocks = WIDE_WIDTH / 32u;
  for (uint pass = 0; pass < TEXT_PROXY_TOP_CANDS / 16u; ++pass) {
    const uint cand = pass * 16u + sg;
    const uint tok = tg_tok[cand];
    if (tok >= p.vocab_size) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(tok) * WIDE_WIDTH);
    device const bfloat *s = scales + ulong(tok) * blocks;
    float acc = 0.0f;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
      const float sc = float(s[j]);
      const uint q0 = j * 4u;
      float d = 0.0f;
      { const uint4 xv = x_quads[q0 + 0u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.x))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.y))); }
      { const uint4 xv = x_quads[q0 + 1u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.z))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.w))); }
      { const uint4 xv = x_quads[q0 + 2u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.x))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.y))); }
      { const uint4 xv = x_quads[q0 + 3u]; d += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.z))) +
                                                dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.w))); }
      acc += d * sc;
    }
    const float exact = simd_sum(acc);
    if (!lane) tg_exact[cand] = exact;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) text_proxy_finalize(row, p.vocab_size, row_params, tg_tok, tg_exact, ids_out, sample_dist);
}

kernel void text_proxy_rescore_bf16(device const bfloat *x [[buffer(0)]],
                                    device const bfloat *weight [[buffer(1)]],
                                    device const uint *dv2v [[buffer(2)]],
                                    device const float *cand_val [[buffer(3)]],
                                    device const uint *cand_row [[buffer(4)]],
                                    device const TextDraftRowParams *row_params [[buffer(5)]],
                                    device uint *ids_out [[buffer(6)]],
                                    device TextProxySampleDist *sample_dist [[buffer(7)]],
                                    constant TextProxyRescoreParams &p [[buffer(8)]],
                                    uint2 g [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat x_tg[WIDE_WIDTH];
  threadgroup float tg_val[256];
  threadgroup uint tg_row[256];
  threadgroup uint tg_tok[TEXT_PROXY_TOP_CANDS];
  threadgroup float tg_exact[TEXT_PROXY_TOP_CANDS];
  const uint row = g.y;
  if (row >= p.rows) return;
  for (uint i = tid; i < WIDE_WIDTH; i += 512u) x_tg[i] = x[ulong(row) * WIDE_WIDTH + i];
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, tg_val, tg_row, tg_tok, tg_exact, tid, lane, sg);
  threadgroup const uint4 *x_quads = reinterpret_cast<threadgroup const uint4 *>(x_tg);
  constexpr uint chunks = WIDE_WIDTH / 8u;
  for (uint pass = 0; pass < TEXT_PROXY_TOP_CANDS / 16u; ++pass) {
    const uint cand = pass * 16u + sg;
    const uint tok = tg_tok[cand];
    if (tok >= p.vocab_size) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(tok) * WIDE_WIDTH);
    float acc = 0.0f;
    for (uint j = lane; j < chunks; j += 32u) {
      const uint4 wv = w[j];
      const uint4 xv = x_quads[j];
      acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy))) +
             dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
    }
    const float exact = simd_sum(acc);
    if (!lane) tg_exact[cand] = exact;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) text_proxy_finalize(row, p.vocab_size, row_params, tg_tok, tg_exact, ids_out, sample_dist);
}

// The two _bf16 kernels over a head of native Q4_K or Q5_K rows.
template <class F>
kernel void text_proxy_pack_rows_k(device const uchar *weight [[buffer(0)]], device const uint2 *pairs [[buffer(1)]],
                                   device uint4 *proxy_codes [[buffer(2)]], device half2 *proxy_scales [[buffer(3)]],
                                   device uint *dv2v [[buffer(4)]], constant TextProxyPackParams &p [[buffer(5)]],
                                   uint g [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_lo[TEXT_PROXY_BLOCKS];
  threadgroup uint tg_hi[TEXT_PROXY_BLOCKS];
  threadgroup half tg_sc[TEXT_PROXY_BLOCKS];
  if (g >= p.count) return;
  const uint dst_row = p.sequential ? (p.base_row + g) : pairs[g].x;
  const uint src_tok = p.sequential ? (p.base_row + g) : pairs[g].y;
  float4 quads[8];
  trunk_group<F>(weight + ulong(src_tok) * (WIDE_WIDTH / 256u) * F::Bytes, tid, quads);
  float w[32];
  for (uint k = 0; k < 32u; ++k) w[k] = quads[k / 4u][k % 4u];
  uint lo = 0u, hi = 0u;
  half qsc = half(0.0f);
  text_proxy_quantize_block(w, lo, hi, qsc);
  text_proxy_pack_store(dst_row, src_tok, lo, hi, qsc, tg_lo, tg_hi, tg_sc, proxy_codes, proxy_scales, dv2v, tid);
}

template <class F>
kernel void text_proxy_rescore_k(device const bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                                 device const uint *dv2v [[buffer(2)]], device const float *cand_val [[buffer(3)]],
                                 device const uint *cand_row [[buffer(4)]],
                                 device const TextDraftRowParams *row_params [[buffer(5)]],
                                 device uint *ids_out [[buffer(6)]],
                                 device TextProxySampleDist *sample_dist [[buffer(7)]],
                                 device uint2 *exact_out [[buffer(8)]],
                                 constant TextProxyRescoreParams &p [[buffer(9)]],
                                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat4 x_tg[WIDE_WIDTH / 4u];
  threadgroup float tg_val[256];
  threadgroup uint tg_row[256];
  threadgroup uint tg_tok[TEXT_PROXY_TOP_CANDS];
  threadgroup float tg_exact[TEXT_PROXY_TOP_CANDS];
  const uint row = g.y;
  if (row >= p.rows) return;
  device const bfloat4 *x_row = reinterpret_cast<device const bfloat4 *>(x + ulong(row) * WIDE_WIDTH);
  for (uint i = tid; i < WIDE_WIDTH / 4u; i += 512u) x_tg[i] = x_row[i];
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, tg_val, tg_row, tg_tok, tg_exact, tid, lane, sg);
  for (uint pass = 0; pass < TEXT_PROXY_TOP_CANDS / 16u; ++pass) {
    const uint cand = pass * 16u + sg;
    const uint tok = tg_tok[cand];
    if (tok >= p.vocab_size) continue;
    device const uchar *w = weight + ulong(tok) * (WIDE_WIDTH / 256u) * F::Bytes;
    float acc = 0.0f;
    for (uint j = lane; j < TEXT_PROXY_BLOCKS; j += 32u) {
      float4 quads[8];
      trunk_group<F>(w, j, quads);
#pragma unroll
      for (uint i = 0; i < 8u; ++i) acc += dot(float4(x_tg[j * 8u + i]), quads[i]);
    }
    const float exact = simd_sum(acc);
    if (!lane) tg_exact[cand] = exact;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < TEXT_PROXY_TOP_CANDS) exact_out[row * TEXT_PROXY_TOP_CANDS + tid] = uint2(tg_tok[tid], as_type<uint>(tg_exact[tid]));
  if (!tid) text_proxy_finalize(row, p.vocab_size, row_params, tg_tok, tg_exact, ids_out, sample_dist);
}

// --head-screen's rows for the sampler: the screen's candidates hold their exact logits, every other token is off.
kernel void text_screen_off(device float *logits [[buffer(0)]], constant TextKeptParams &p [[buffer(1)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint token = group.x * 256u + tid, row = group.y;
  if (token < p.vocabulary && row < p.rows) logits[ulong(row) * p.vocabulary + token] = TEXT_LOGIT_OFF;
}

kernel void text_screen_put(device const uint2 *exact [[buffer(0)]], device const uint *row_tokens [[buffer(1)]],
                            device float *logits [[buffer(2)]], constant TextKeptParams &p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  const uint2 e = exact[g.y * TEXT_PROXY_TOP_CANDS + g.x];
  if (e.x >= p.kept_rows) return;
  const float v = as_type<float>(e.y);
  if (isfinite(v)) logits[ulong(g.y) * p.vocabulary + row_tokens[e.x]] = v;
}

#define TEXT_PROXY_K(F, f)                                                                                   \
  template [[host_name("text_proxy_pack_rows_" f)]] kernel decltype(text_proxy_pack_rows_k<F>)                \
      text_proxy_pack_rows_k<F>;                                                                              \
  template [[host_name("text_proxy_rescore_" f)]] kernel decltype(text_proxy_rescore_k<F>) text_proxy_rescore_k<F>;
TEXT_PROXY_K(TrunkQ4K, "q4k")
TEXT_PROXY_K(TrunkQ5K, "q5k")
#undef TEXT_PROXY_K
