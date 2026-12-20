#include "metal/abi/LatentExperts.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float text_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float clamped_square(float x) {
  const float value = 16.0f * tanh(max(0.0f, x) / 16.0f);
  return value * value;
}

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
  auto store = [&](uint r, uint c, float s) { text_store_ep<OutT, Ep>(y + ulong(r) * p.outputs + c, s); };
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
template<ushort M, ushort N, ushort SGs, uint Ep = 0u>
inline void text_project_q8_tile_impl(device bfloat *x, device const uchar *codes, device const bfloat *scales,
                                      device bfloat *y, constant TextProjectionParams &p,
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
    if (row < p.rows) text_store_ep<bfloat, Ep>(y + ulong(row) * p.outputs + c0 + uint(idx[0]), acc[i]);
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
  { const float v = simd_sum(a0); if (!lane) y[ulong(row0 + 0u) * p.outputs + col] = OutT(v); }
  if (live > 1u) { const float v = simd_sum(a1); if (!lane) y[ulong(row0 + 1u) * p.outputs + col] = OutT(v); }
  if (live > 2u) { const float v = simd_sum(a2); if (!lane) y[ulong(row0 + 2u) * p.outputs + col] = OutT(v); }
  if (live > 3u) { const float v = simd_sum(a3); if (!lane) y[ulong(row0 + 3u) * p.outputs + col] = OutT(v); }
  if (live > 4u) { const float v = simd_sum(a4); if (!lane) y[ulong(row0 + 4u) * p.outputs + col] = OutT(v); }
  if (live > 5u) { const float v = simd_sum(a5); if (!lane) y[ulong(row0 + 5u) * p.outputs + col] = OutT(v); }
  if (live > 6u) { const float v = simd_sum(a6); if (!lane) y[ulong(row0 + 6u) * p.outputs + col] = OutT(v); }
  if (live > 7u) { const float v = simd_sum(a7); if (!lane) y[ulong(row0 + 7u) * p.outputs + col] = OutT(v); }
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
  for (uint j = 0; j < LATENT_ROUTES; ++j) {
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
  if (lane < LATENT_ROUTES) {
    experts[row * LATENT_ROUTES + lane] = route[lane];
    weights[row * LATENT_ROUTES + lane] = 3.16f * probability[lane] / sum;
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

template<bool Up>
// A failed host load still releases queued GPU work. Its command reports
// the failure, but an unpublished slot must never index chunk 255.
inline bool latent_streamed_ptrs(device const uint *slot_table, constant ulong *chunk_addrs, uint expert,
                                 thread device const uchar *&packed, thread device const uchar *&scales) {
  const uint entry = slot_table[expert];
  if (entry == LATENT_EXPERT_INVALID_SLOT) return false;
  const uint chunk = entry >> 24;
  const uint local = entry & 0xFFFFFFu;
  const ulong base = chunk_addrs[chunk] + ulong(local) * LATENT_EXPERT_SLOT_STRIDE;
  packed = reinterpret_cast<device const uchar *>(base + (Up ? 0ul : ulong(LATENT_W2_CODES_OFF)));
  scales = reinterpret_cast<device const uchar *>(base + (Up ? ulong(LATENT_W1_SCALES_OFF) : ulong(LATENT_W2_SCALES_OFF)));
  return true;
}

// Two output rows share the same eight inputs in each lane. Accumulate
// the 2-bit dot and the sum of inputs separately for each affine group.
template<bool Expand>
inline void latent_af2g64(device const bfloat *x, device const uint *weights, device const bfloat *params,
                        device const uint *routes, device bfloat *out, uint2 g, uint lane, uint sg) {
  constexpr uint K = Expand ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint O = Expand ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint groups = K / 64u;
  constexpr uint groupCount = LATENT_EXPERTS * O * groups;
  const uint column = g.x * 16u + 2u * sg;
  const uint wi = routes[g.y] * O + column;
  device const bfloat4 *xx = reinterpret_cast<device const bfloat4 *>(x + (Expand ? g.y / LATENT_ROUTES : g.y) * K);
  device const ushort *p0 = reinterpret_cast<device const ushort *>(weights) + wi * (K / 8u);
  device const ushort *p1 = p0 + K / 8u;
  const ushort4 shift0(0, 2, 4, 6), shift1(8, 10, 12, 14);
  float v0 = 0, v1 = 0;
#pragma clang loop unroll_count(2)
  for (uint k = lane; k < K / 8u; k += 32u) {
    const uint j = wi * groups + k / 8u;
    const float a0 = float(params[j]), b0 = float(params[groupCount + j]);
    const float a1 = float(params[j + groups]), b1 = float(params[groupCount + j + groups]);
    const float4 xa = float4(xx[k * 2u]), xb = float4(xx[k * 2u + 1u]);
    const ushort4 u(p0[k]), v(p1[k]);
    const float sx = dot(xa + xb, float4(1.0f));
    float d0 = dot(xa, float4((u >> shift0) & 3u)) + dot(xb, float4((u >> shift1) & 3u));
    float d1 = dot(xa, float4((v >> shift0) & 3u)) + dot(xb, float4((v >> shift1) & 3u));
    v0 += d0 * a0 + sx * b0;
    v1 += d1 * a1 + sx * b1;
  }
  const float a = simd_sum(v0), b = simd_sum(v1);
  if (lane == 0u) {
    const uint offset = g.y * O + column;
    out[offset] = Expand ? bfloat(clamped_square(float(bfloat(a)))) : bfloat(a);
    out[offset + 1] = Expand ? bfloat(clamped_square(float(bfloat(b)))) : bfloat(b);
  }
}

#define LATENT_AF2G64(name, expand) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], \
                 device const bfloat *params [[buffer(2)]], device const uint *routes [[buffer(3)]], \
                 device bfloat *out [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  latent_af2g64<expand>(x, w, params, routes, out, g, lane, sg); \
}
LATENT_AF2G64(latent_expand_af2g64, true)
LATENT_AF2G64(latent_contract_af2g64, false)
#undef LATENT_AF2G64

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
  const ulong input = ulong(Up ? group.y / LATENT_ROUTES : group.y) * inputs;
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
                 constant ulong *chunk_addrs [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  device const uchar *ep, *es; \
  if (!latent_streamed_ptrs<up>(slot_table, chunk_addrs, route[g.y], ep, es)) return; \
  latent_project<up>(x, ep, es, y, g, lane, sg); }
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
  device const uint4 *x0 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r0 / LATENT_ROUTES : r0) * inputs);
  device const uint4 *x1 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r1 / LATENT_ROUTES : r1) * inputs);
  device const uint4 *x2 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r2 / LATENT_ROUTES : r2) * inputs);
  device const uint4 *x3 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r3 / LATENT_ROUTES : r3) * inputs);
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
                 device bfloat *y [[buffer(4)]], constant ulong *chunk_addrs [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  const uint col0 = (g.x * 8u + sg) * 2u; \
  device const uchar *ep, *es; \
  if (!latent_streamed_ptrs<up>(slot_table, chunk_addrs, desc.x, ep, es)) return; \
  if (desc.z == 1u) latent_dedup_impl<up, 1>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 2u) latent_dedup_impl<up, 2>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else if (desc.z == 3u) latent_dedup_impl<up, 3>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
  else latent_dedup_impl<up, 4>(x, ep, es, grouped_routes, desc.y, col0, y, lane); \
}
LATENT_DEDUP_STREAMED(latent_expand_dedup_streamed, true)
LATENT_DEDUP_STREAMED(latent_contract_dedup_streamed, false)

kernel void latent_combine(device const bfloat *values [[buffer(0)]], device const float *weights [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *out [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float result[LATENT_WIDTH / 256];
  float square = 0;
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i) {
    float sum = 0;
    for (uint j = 0; j < LATENT_ROUTES; ++j) {
      const uint route = row * LATENT_ROUTES + j;
      sum += weights[route] * float(values[route * LATENT_WIDTH + i * 256 + tid]);
    }
    result[i] = float(bfloat(sum));
    square += result[i] * result[i];
  }
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / LATENT_WIDTH + 1e-5f);
  for (uint i = 0; i < LATENT_WIDTH / 256; ++i)
    out[row * LATENT_WIDTH + i * 256 + tid] = bfloat(result[i] * scale * float(norm[i * 256 + tid]));
}

// Group routes contiguously by expert with tile descriptors (expert, start, count)
// and indirect dispatch arguments at tile_descs[0] (expand) and tile_descs[1] (contract).
// params = {route_count, max_rows_per_tile, expand_grid_x, contract_grid_x}.
kernel void latent_group(device const uint *routes [[buffer(0)]], device uint *grouped_routes [[buffer(1)]],
                         device uint4 *tile_descs [[buffer(2)]], constant uint4 &params [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint count = params.x;
  const uint max_rows = params.y;
  threadgroup atomic_uint counts[LATENT_EXPERTS];
  threadgroup atomic_uint cursor[LATENT_EXPERTS];
  threadgroup uint row_tops[LATENT_EXPERTS / 32];
  threadgroup uint tile_tops[LATENT_EXPERTS / 32];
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

// Gather latent activations [rows, LATENT_WIDTH] into contiguous grouped order.
kernel void latent_gather_x(device const bfloat *x [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
                            device bfloat *grouped_x [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kQuads = LATENT_WIDTH / 8; // 96
  if (tid < kQuads) {
    const uint row = grouped_routes[g] / LATENT_ROUTES;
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

// The same 32-column staging tile serves two formats. An affine group
// spans two consecutive tiles, with its bias in the bank's second plane.
template<bool Affine> struct LatentTile;

template<> struct LatentTile<false> {
  uint4 words;
  uchar exponent;

  void load(device const uchar *codes, device const uchar *scales, ulong start) {
    words = *reinterpret_cast<device const uint4 *>(codes + start / 2);
    exponent = scales[start / 32];
  }

  void store(threadgroup bfloat4 *dst) const {
    const float scale = as_type<float>(uint(exponent) << 23);
#pragma unroll
    for (uint q = 0; q < 4u; ++q) {
      dst[q * 2 + 0] = decode_mxfp4_4(words[q], scale);
      dst[q * 2 + 1] = decode_mxfp4_4(words[q] >> 16, scale);
    }
  }
};

template<> struct LatentTile<true> {
  uint2 words;
  float scale, bias;

  void load(device const uchar *codes, device const uchar *scales, ulong start) {
    constexpr uint groups = LATENT_EXPERTS * LATENT_WIDTH * LATENT_HIDDEN / 64u;
    words = *reinterpret_cast<device const uint2 *>(codes + start / 4);
    device const bfloat *params = reinterpret_cast<device const bfloat *>(scales);
    scale = float(params[start / 64]);
    bias = float(params[start / 64 + groups]);
  }

  void store(threadgroup bfloat4 *dst) const {
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      const uint bits = words[q / 4] >> ((q % 4) * 8);
      const uint4 digits = (uint4(bits) >> uint4(0, 2, 4, 6)) & 3u;
      dst[q] = bfloat4(float4(digits) * scale + bias);
    }
  }
};

template<bool Up, ushort M, bool Affine = false>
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
  LatentTile<Affine> tile;
  tile.load(expert_packed, expert_scales, base);
  for (uint s = 0; s < steps; ++s) {
    tile.store(dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) tile.load(expert_packed, expert_scales, base + (s + 1u) * K);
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

#define LATENT_BATCH(name, up, affine) \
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
  device const uchar *ep = weight + ulong(desc.x) * (affine ? kCodes / 2 : kCodes); \
  device const uchar *es = scale + ulong(desc.x) * kScales; \
  device bfloat *rx = x + ulong(desc.y) * inputs; \
  const uint col0 = g.x * LatentBatchStage<up>::columns(); \
  if (desc.z <= 8u)       latent_batch_m<up, 8, affine>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 16u) latent_batch_m<up, 16, affine>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 32u) latent_batch_m<up, 32, affine>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else if (desc.z <= 48u) latent_batch_m<up, 48, affine>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
  else                    latent_batch_m<up, 64, affine>(rx, ep, es, grouped_routes, col0, desc.y, desc.z, stage, tid, y); \
}
LATENT_BATCH(latent_expand_batch, true, false)
LATENT_BATCH(latent_contract_batch, false, false)
LATENT_BATCH(latent_expand_batch_af2g64, true, true)
LATENT_BATCH(latent_contract_batch_af2g64, false, true)

#define LATENT_BATCH_STREAMED(name, up) \
kernel void name(device bfloat *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]], \
                 device const uint *grouped_routes [[buffer(2)]], device const uint4 *tile_descs [[buffer(3)]], \
                 device bfloat *y [[buffer(4)]], constant ulong *chunk_addrs [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup LatentBatchStage<up> stage; \
  if (g.y >= tile_descs[0].y) return; \
  const uint4 desc = tile_descs[2 + g.y]; \
  constexpr uint inputs = up ? LATENT_WIDTH : LATENT_HIDDEN; \
  device const uchar *ep, *es; \
  if (!latent_streamed_ptrs<up>(slot_table, chunk_addrs, desc.x, ep, es)) return; \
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

template<typename ScaleT>
inline void prediction_pair_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                                    device const bfloat *hidden, device const bfloat *norm_e,
                                    device const bfloat *norm_h, device bfloat *pair, threadgroup float *partial,
                                    uint2 group, uint tid, uint lane, uint sg) {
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
    device const char *c_row = codes + row * WIDE_WIDTH;
    device const ScaleT *s_row = scales + row * (WIDE_WIDTH / 32u);
    for (uint i = 0; i < WIDE_WIDTH / 256; ++i) {
      const uint c = i * 256u + tid;
      const float v = float(bfloat(float(c_row[c]) * float(s_row[c >> 5])));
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
