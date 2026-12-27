#include "metal/abi/LatentExperts.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/matmul_lanes.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float text_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float clamped_square(float x) {
  const float value = 16.0f * precise::tanh(max(0.0f, x) / 16.0f);
  return value * value;
}

template<class OutT, uint Ep>
__attribute__((always_inline)) inline void text_store_ep(device OutT *dst, float s) {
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
__attribute__((always_inline)) inline void text_project_dual_fn(device const bfloat *x, device const bfloat *weight,
                                                                uint inputs, uint outputs, uint group, uint lane,
                                                                uint sg, Store store) {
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
__attribute__((always_inline)) inline void text_project_single_fn(device const bfloat *x, device const bfloat *weight,
                                                                  uint inputs, uint outputs, uint group, uint lane,
                                                                  uint sg, Store store) {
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

// Store closures capture their constant parameters by value and force
// inlining: under macOS 27 shader validation, loads through a captured
// constant-parameter reference can read as zero, and out-of-line helpers taking
// product sums can drop results on Apple10.
template<uint Rows, class OutT, uint Ep>
inline void text_project_dual(device const bfloat *x, device const bfloat *weight, device OutT *y,
                              constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  const uint outputs = p.outputs;
  text_project_dual_fn<Rows>(x, weight, p.inputs, outputs, group, lane, sg,
                             [y, outputs](uint r, uint c, float s) __attribute__((always_inline)) {
                               text_store_ep<OutT, Ep>(y + ulong(r) * outputs + c, s);
                             });
}

template<uint Rows, class OutT, uint Ep>
inline void text_project_single(device const bfloat *x, device const bfloat *weight, device OutT *y,
                                constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  const uint outputs = p.outputs;
  text_project_single_fn<Rows>(x, weight, p.inputs, outputs, group, lane, sg,
                               [y, outputs](uint r, uint c, float s) __attribute__((always_inline)) {
                                 text_store_ep<OutT, Ep>(y + ulong(r) * outputs + c, s);
                               });
}

template<uint Rows, class Out0, class Out1>
inline void text_project_split2(device const bfloat *x, device const bfloat *weight, device Out0 *y0, device Out1 *y1,
                                constant TextSplit2Params &p, uint group, uint lane, uint sg) {
  const uint out0 = p.out0, out1 = p.out1;
  auto store = [y0, y1, out0, out1](uint r, uint c, float s) __attribute__((always_inline)) {
    if (c < out0) y0[ulong(r) * out0 + c] = Out0(s);
    else y1[ulong(r) * out1 + (c - out0)] = Out1(s);
  };
  if constexpr (Rows <= 4u) text_project_dual_fn<Rows>(x, weight, p.inputs, out0 + out1, group, lane, sg, store);
  else text_project_single_fn<Rows>(x, weight, p.inputs, out0 + out1, group, lane, sg, store);
}

template<uint Rows>
inline void text_project_split3(device const bfloat *x, device const bfloat *weight, device bfloat *y0,
                                device bfloat *y1, device bfloat *y2, constant TextSplit3Params &p, uint group,
                                uint lane, uint sg) {
  const uint out0 = p.out0, out1 = p.out1, out2 = p.out2;
  const uint split1 = out0 + out1;
  auto store = [y0, y1, y2, out0, out1, out2, split1](uint r, uint c, float s) __attribute__((always_inline)) {
    if (c < out0) y0[ulong(r) * out0 + c] = bfloat(s);
    else if (c < split1) y1[ulong(r) * out1 + (c - out0)] = bfloat(s);
    else y2[ulong(r) * out2 + (c - split1)] = bfloat(s);
  };
  if constexpr (Rows <= 4u)
    text_project_dual_fn<Rows>(x, weight, p.inputs, split1 + out2, group, lane, sg, store);
  else
    text_project_single_fn<Rows>(x, weight, p.inputs, split1 + out2, group, lane, sg, store);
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
// Rows 1..4 pack 2 columns per simdgroup so each x quad is shared across both
// columns. Rows 5..8 assign 1 column per threadgroup and 2 rows per simdgroup
// so all simdgroups share weights in L1 while each lane keeps at most 2 row
// sums live (avoiding register spills and macOS 27 shader-validation drops).
// ============================================================================

__attribute__((always_inline)) inline float q8_dot_block(device const uint4 *xq, uint4 w_lo, uint4 w_hi) {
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

// Non-unrolled 4-quad block dot for 1 or 2 rows: keeps live loads bounded so
// LLVM does not hoist all 4 quads' uint4 fetches simultaneously.
__attribute__((always_inline)) inline float q8_dot_block_one(device const uint4 *xq0, device const uint2 *w2) {
  float d0 = 0.0f;
#pragma clang loop unroll(disable)
  for (uint q = 0u; q < 4u; ++q) {
    const uint2 wq = w2[q];
    const float4 wa = float4(as_type<char4>(wq.x)), wb = float4(as_type<char4>(wq.y));
    const uint4 xv = xq0[q];
    d0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
  }
  return d0;
}

__attribute__((always_inline)) inline float2 q8_dot_block_pair(device const uint4 *xq0, uint row_quads,
                                                               device const uint2 *w2) {
  float d0 = 0.0f, d1 = 0.0f;
#pragma clang loop unroll(disable)
  for (uint q = 0u; q < 4u; ++q) {
    const uint2 wq = w2[q];
    const float4 wa = float4(as_type<char4>(wq.x)), wb = float4(as_type<char4>(wq.y));
    {
      const uint4 xv = xq0[q];
      d0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
    }
    {
      const uint4 xv = xq0[row_quads + q];
      d1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
    }
  }
  return float2(d0, d1);
}

template<uint Rows, class ScaleT, class Store>
__attribute__((always_inline)) inline void text_project_q8_dual_fn(device const bfloat *x, device const uchar *codes,
                                                                   device const ScaleT *scales, uint inputs,
                                                                   uint outputs, uint group, uint lane, uint sg,
                                                                   Store store) {
  const uint col0 = (group * 4u + sg) * 2u;
  if (col0 >= outputs) return;
  const bool has1 = (col0 + 1u) < outputs;
  const uint blocks = inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w0 = reinterpret_cast<device const uint4 *>(codes + ulong(col0) * inputs);
  device const uint4 *w1 = has1 ? reinterpret_cast<device const uint4 *>(codes + ulong(col0 + 1u) * inputs) : w0;
  device const ScaleT *s0 = scales + ulong(col0) * blocks;
  device const ScaleT *s1 = has1 ? (scales + ulong(col0 + 1u) * blocks) : s0;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w0_lo = w0[j * 2u + 0u], w0_hi = w0[j * 2u + 1u];
    const uint4 w1_lo = w1[j * 2u + 0u], w1_hi = w1[j * 2u + 1u];
    const float sc0 = float(s0[j]), sc1 = float(s1[j]);
    float da0 = 0, da1 = 0, da2 = 0, da3 = 0;
    float db0 = 0, db1 = 0, db2 = 0, db3 = 0;
    const uint q0 = j * 4u;
    auto quad = [&](uint q, uint w0x, uint w0y, uint w1x, uint w1y) __attribute__((always_inline)) {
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

template<uint Rows, class ScaleT, class Store>
__attribute__((always_inline)) inline void text_project_q8_single_fn(device const bfloat *x, device const uchar *codes,
                                                                     device const ScaleT *scales, uint inputs,
                                                                     uint outputs, uint group, uint lane, uint sg,
                                                                     Store store) {
  const uint col = group;
  const uint first = sg * 2u;
  if (col >= outputs || first >= Rows) return;
  const uint blocks = inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb0 = reinterpret_cast<device const uint4 *>(x) + ulong(first) * row_quads;
  device const uint2 *w2 = reinterpret_cast<device const uint2 *>(codes + ulong(col) * inputs);
  device const ScaleT *s = scales + ulong(col) * blocks;
  if ((Rows & 1u) == 0u || first + 1u < Rows) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint j = lane; j < blocks; j += 32u) {
      const float sc = float(s[j]);
      const float2 d = q8_dot_block_pair(xb0 + 4u * j, row_quads, w2 + 4u * j);
      a0 += d.x * sc;
      a1 += d.y * sc;
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (!lane) {
      store(first, col, v0);
      store(first + 1u, col, v1);
    }
  } else {
    float a0 = 0.0f;
    for (uint j = lane; j < blocks; j += 32u) {
      const float sc = float(s[j]);
      a0 += q8_dot_block_one(xb0 + 4u * j, w2 + 4u * j) * sc;
    }
    const float v0 = simd_sum(a0);
    if (!lane) store(first, col, v0);
  }
}

template<uint Rows, class ScaleT, class OutT, uint Ep>
__attribute__((always_inline)) inline void text_project_q8_ep(device const bfloat *x, device const uchar *codes,
                                                              device const ScaleT *scales, device OutT *y,
                                                              constant TextProjectionParams &p, uint group, uint lane,
                                                              uint sg) {
  const uint outputs = p.outputs;
  auto store = [y, outputs](uint r, uint c, float s) __attribute__((always_inline)) {
    text_store_ep<OutT, Ep>(y + ulong(r) * outputs + c, s);
  };
  if constexpr (Rows <= 4u)
    text_project_q8_dual_fn<Rows>(x, codes, scales, p.inputs, outputs, group, lane, sg, store);
  else
    text_project_q8_single_fn<Rows>(x, codes, scales, p.inputs, outputs, group, lane, sg, store);
}

template<uint Rows, class ScaleT>
__attribute__((always_inline)) inline void text_project_q8_split3_impl(
    device const bfloat *x, device const uchar *codes, device const ScaleT *scales, device bfloat *y0,
    device bfloat *y1, device bfloat *y2, constant TextSplit3Params &p, uint group, uint lane, uint sg) {
  const uint out0 = p.out0, out1 = p.out1, out2 = p.out2;
  const uint split1 = out0 + out1;
  auto store = [y0, y1, y2, out0, out1, out2, split1](uint r, uint c, float s) __attribute__((always_inline)) {
    if (c < out0) y0[ulong(r) * out0 + c] = bfloat(s);
    else if (c < split1) y1[ulong(r) * out1 + (c - out0)] = bfloat(s);
    else y2[ulong(r) * out2 + (c - split1)] = bfloat(s);
  };
  if constexpr (Rows <= 4u)
    text_project_q8_dual_fn<Rows>(x, codes, scales, p.inputs, split1 + out2, group, lane, sg, store);
  else
    text_project_q8_single_fn<Rows>(x, codes, scales, p.inputs, split1 + out2, group, lane, sg, store);
}

#define TEXT_PROJECT_Q8_T(name, R, ScaleT, OutT, Ep) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const ScaleT *scales [[buffer(2)]], device OutT *y [[buffer(3)]], \
                 constant TextProjectionParams &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_q8_ep<R, ScaleT, OutT, Ep>(x, codes, scales, y, p, g, lane, sg); }
#define TEXT_PROJECT_Q8(name, R, OutT, Ep) \
  TEXT_PROJECT_Q8_T(name, R, bfloat, OutT, Ep) \
  TEXT_PROJECT_Q8_T(name##_f16, R, half, OutT, Ep)
#define TEXT_PROJECT_Q8_SPLIT3_T(name, R, ScaleT) \
kernel void name(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const ScaleT *scales [[buffer(2)]], device bfloat *y0 [[buffer(3)]], \
                 device bfloat *y1 [[buffer(4)]], device bfloat *y2 [[buffer(5)]], \
                 constant TextSplit3Params &p [[buffer(6)]], uint g [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  text_project_q8_split3_impl<R>(x, codes, scales, y0, y1, y2, p, g, lane, sg); }
#define TEXT_PROJECT_Q8_SPLIT3(name, R) \
  TEXT_PROJECT_Q8_SPLIT3_T(name, R, bfloat) \
  TEXT_PROJECT_Q8_SPLIT3_T(name##_f16, R, half)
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

kernel void text_unpack_q8_f16(device const char4 *codes [[buffer(0)]], device const half *scales [[buffer(1)]],
                               device bfloat4 *weights [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  weights[i] = bfloat4(float4(codes[i]) * float(scales[i / 8]));
}

// Q8_0 MPP tile (M in {16, 64}, N=64, K=64, 4 SGs):
// 8 KiB single-buffered BF16 weight stage + software-pipelined prefetch.
template<ushort M, ushort N, ushort SGs, uint Ep, class ScaleT, class OutT>
inline void text_project_q8_tile_impl(device bfloat *x, device const uchar *codes, device const ScaleT *scales,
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
  device const ScaleT *s_row = scales + row_idx * blocks;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(w_stage + col_local * 64u + half_k * 32u);
  const uint steps = p.inputs / 64u;

  uint4 lo = w_q[half_k * 2u + 0u];
  uint4 hi = w_q[half_k * 2u + 1u];
  ScaleT sc_val = s_row[half_k];

  for (uint s = 0; s < steps; ++s) {
    const float fsc = float(sc_val);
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
      sc_val = s_row[blk];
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
    if (row < p.rows) text_store_ep<OutT, Ep>(y + ulong(row) * p.outputs + c0 + uint(idx[0]), acc[i]);
  }
}

#define TEXT_PROJECT_Q8_TILE_T(name, M, ScaleT, OutT, Ep) \
kernel void name(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]], \
                 device const ScaleT *scales [[buffer(2)]], device OutT *y [[buffer(3)]], \
                 constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]]) { \
  alignas(16) threadgroup bfloat w_stage[64 * 64]; \
  text_project_q8_tile_impl<M, 64, 4, Ep>(x, codes, scales, y, p, w_stage, g, tid); \
}
#define TEXT_PROJECT_Q8_TILE(name, M, OutT, Ep) \
  TEXT_PROJECT_Q8_TILE_T(name, M, bfloat, OutT, Ep) \
  TEXT_PROJECT_Q8_TILE_T(name##_f16, M, half, OutT, Ep)
TEXT_PROJECT_Q8_TILE(text_project_q8_m16, 16, bfloat, 0)
TEXT_PROJECT_Q8_TILE(text_project_q8_m64, 64, bfloat, 0)
TEXT_PROJECT_Q8_TILE(text_project_q8_m16_f32, 16, float, 0)
TEXT_PROJECT_Q8_TILE(text_project_q8_m64_f32, 64, float, 0)
TEXT_PROJECT_Q8_TILE(text_project_q8_relu2_r16, 16, bfloat, 1)
TEXT_PROJECT_Q8_TILE(text_project_q8_add_r16, 16, bfloat, 2)
TEXT_PROJECT_Q8_TILE(text_project_q8_relu2_r64, 64, bfloat, 1)
TEXT_PROJECT_Q8_TILE(text_project_q8_add_r64, 64, bfloat, 2)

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
// or FP16 scales[N][K/32]) with per-64 INT8 activations -> FP32 scale fold (Apple10/Apple11).
// Threadgroup: 8 simdgroups (256 threads) = stack=4 (128 rows) x across=2 (64 cols).
template<class ScaleT, class ScalePairT, uint Ep>
kernel void text_project_q8_int8_impl(device const char *row_codes [[buffer(0)]],
                                      device const float *row_scales [[buffer(1)]],
                                      device const char *w_codes [[buffer(2)]],
                                      device const ScaleT *w_scales [[buffer(3)]],
                                      device bfloat *y [[buffer(4)]],
                                      constant TextInt8GemmParams &p [[buffer(5)]],
                                      uint tg_id [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int kFragRows = int(TEXT_INT8_FRAG_ROWS);
  constexpr int kFragN = int(TEXT_INT8_FRAG_N);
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

  // Hold running sums in named float4 registers rather than thread-local arrays
  // live across the stage threadgroup_barrier under macOS 27 shader validation.
  float4 s0_0 = float4(0.0f), s0_1 = float4(0.0f), s0_2 = float4(0.0f), s0_3 = float4(0.0f);
  float4 s1_0 = float4(0.0f), s1_1 = float4(0.0f), s1_2 = float4(0.0f), s1_3 = float4(0.0f);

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
      const ScalePairT p0 = as_type<ScalePairT>(raw.x);
      const ScalePairT p1 = as_type<ScalePairT>(raw.y);
      const ScalePairT p2 = as_type<ScalePairT>(raw.z);
      const ScalePairT p3 = as_type<ScalePairT>(raw.w);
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

          const float4 a0_0 = float4(float(acc0[0]), float(acc0[1]), float(acc0[2]), float(acc0[3]));
          const float4 a0_1 = float4(float(acc0[4]), float(acc0[5]), float(acc0[6]), float(acc0[7]));
          const float4 a0_2 = float4(float(acc0[8]), float(acc0[9]), float(acc0[10]), float(acc0[11]));
          const float4 a0_3 = float4(float(acc0[12]), float(acc0[13]), float(acc0[14]), float(acc0[15]));
          s0_0 = fma(own[0] * s0, a0_0, s0_0);
          s0_1 = fma(own[1] * s0, a0_1, s0_1);
          s0_2 = fma(own[0] * s1, a0_2, s0_2);
          s0_3 = fma(own[1] * s1, a0_3, s0_3);
          const float4 a1_0 = float4(float(acc1[0]), float(acc1[1]), float(acc1[2]), float(acc1[3]));
          const float4 a1_1 = float4(float(acc1[4]), float(acc1[5]), float(acc1[6]), float(acc1[7]));
          const float4 a1_2 = float4(float(acc1[8]), float(acc1[9]), float(acc1[10]), float(acc1[11]));
          const float4 a1_3 = float4(float(acc1[12]), float(acc1[13]), float(acc1[14]), float(acc1[15]));
          s1_0 = fma(own[2] * s0, a1_0, s1_0);
          s1_1 = fma(own[3] * s0, a1_1, s1_1);
          s1_2 = fma(own[2] * s1, a1_2, s1_2);
          s1_3 = fma(own[3] * s1, a1_3, s1_3);
        }
      }
    }
    if (st + 1 < num_stages) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!live) return;
  const uint rows = p.rows, outputs = p.outputs;
  const auto store_quad = [row0, col0, coord, rows, outputs, y](ushort base, float4 v0,
                                                                float4 v1) __attribute__((always_inline)) {
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      const uint2 off = MatmulLaneQuads::offset(base + i, kRuns);
      const uint r0 = row0 + coord.y + off.y;
      const uint r1 = r0 + uint(kFragRows);
      const uint col = col0 + coord.x + off.x;
      if (r0 < rows) text_store_ep<bfloat, Ep>(y + ulong(r0) * outputs + col, v0[i]);
      if (r1 < rows) text_store_ep<bfloat, Ep>(y + ulong(r1) * outputs + col, v1[i]);
    }
  };
  store_quad(0, s0_0, s1_0);
  store_quad(4, s0_1, s1_1);
  store_quad(8, s0_2, s1_2);
  store_quad(12, s0_3, s1_3);
}

#define TEXT_PROJECT_Q8_INT8_T(name, ScaleT, ScalePairT, Ep) \
  template [[host_name(#name)]] kernel void text_project_q8_int8_impl<ScaleT, ScalePairT, Ep>( \
      device const char *, device const float *, device const char *, device const ScaleT *, \
      device bfloat *, constant TextInt8GemmParams &, uint, ushort, ushort);
#define TEXT_PROJECT_Q8_INT8(name, Ep) \
  TEXT_PROJECT_Q8_INT8_T(name, bfloat, bfloat2, Ep) \
  TEXT_PROJECT_Q8_INT8_T(name##_f16, half, half2, Ep)
TEXT_PROJECT_Q8_INT8(text_project_q8_int8, 0)
TEXT_PROJECT_Q8_INT8(text_project_q8_relu2_r128_int8, 1)
TEXT_PROJECT_Q8_INT8(text_project_q8_add_r128_int8, 2)

// Generic Q8_0 projection fallback for unaligned outputs or unpadded inputs.
template<class ScaleT, class OutT>
inline void text_project_q8_generic_impl(device const bfloat *x, device const uchar *codes, device const ScaleT *scales,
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
  device const ScaleT *s = scales + ulong(col) * blocks;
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

kernel void text_project_q8_bf16_f16(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                     device const half *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                     constant TextProjectionParams &p [[buffer(4)]],
                                     uint2 g [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_q8_generic_impl(x, codes, scales, y, p, g, lane, sg);
}

kernel void text_project_q8_f32(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                device const bfloat *scales [[buffer(2)]], device float *y [[buffer(3)]],
                                constant TextProjectionParams &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  text_project_q8_generic_impl(x, codes, scales, y, p, g, lane, sg);
}

kernel void text_project_q8_f32_f16(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                    device const half *scales [[buffer(2)]], device float *y [[buffer(3)]],
                                    constant TextProjectionParams &p [[buffer(4)]],
                                    uint2 g [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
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

__attribute__((always_inline)) inline void text_argmax_update_sg(threadgroup float (&sg_val)[8][8],
                                                                 threadgroup uint (&sg_idx)[8][8], uint r, uint sg,
                                                                 uint lane, float val, uint column, uint mask) {
  if (!lane) {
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
  const uint allow_mask = p.allow_mask;
  const uint m0 = allow_mask ? allow_mask : p.row_masks[0];
  const uint m1 = allow_mask ? allow_mask : p.row_masks[1];
  const uint m2 = allow_mask ? allow_mask : p.row_masks[2];
  const uint m3 = allow_mask ? allow_mask : p.row_masks[3];
  const uint m4 = allow_mask ? allow_mask : p.row_masks[4];
  const uint m5 = allow_mask ? allow_mask : p.row_masks[5];
  const uint m6 = allow_mask ? allow_mask : p.row_masks[6];
  const uint m7 = allow_mask ? allow_mask : p.row_masks[7];
  uint any_allow = allow_mask;
  if (!any_allow) {
    for (uint r = 0; r < live; ++r) any_allow |= p.row_masks[r];
  }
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
      text_argmax_update_sg(sg_val, sg_idx, 0u, sg, lane, simd_sum(a0), column, m0);
      if (live > 1u) text_argmax_update_sg(sg_val, sg_idx, 1u, sg, lane, simd_sum(a1), column, m1);
      if (live > 2u) text_argmax_update_sg(sg_val, sg_idx, 2u, sg, lane, simd_sum(a2), column, m2);
      if (live > 3u) text_argmax_update_sg(sg_val, sg_idx, 3u, sg, lane, simd_sum(a3), column, m3);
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
      text_argmax_update_sg(sg_val, sg_idx, 0u, sg, lane, simd_sum(a0), column, m0);
      text_argmax_update_sg(sg_val, sg_idx, 1u, sg, lane, simd_sum(a1), column, m1);
      text_argmax_update_sg(sg_val, sg_idx, 2u, sg, lane, simd_sum(a2), column, m2);
      text_argmax_update_sg(sg_val, sg_idx, 3u, sg, lane, simd_sum(a3), column, m3);
      text_argmax_update_sg(sg_val, sg_idx, 4u, sg, lane, simd_sum(a4), column, m4);
      if (live > 5u) text_argmax_update_sg(sg_val, sg_idx, 5u, sg, lane, simd_sum(a5), column, m5);
      if (live > 6u) text_argmax_update_sg(sg_val, sg_idx, 6u, sg, lane, simd_sum(a6), column, m6);
      if (live > 7u) text_argmax_update_sg(sg_val, sg_idx, 7u, sg, lane, simd_sum(a7), column, m7);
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

template<uint Rows, class ScaleT>
__attribute__((always_inline)) inline void text_project_q8_argmax_rows(
    device const uint4 *x_base, device const uchar *codes, device const ScaleT *scales, uint inputs, uint outputs,
    uint blocks, uint row_quads, uint group, uint lane, uint sg, uint any_allow, uint m0, uint m1, uint m2, uint m3,
    threadgroup float (&sg_val)[8][8], threadgroup uint (&sg_idx)[8][8]) {
  for (uint k = 0; k < 8u; ++k) {
    const uint column = group * 64u + k * 8u + sg;
    if (column >= outputs) break;
    if (!text_token_allowed(column, any_allow)) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(column) * inputs);
    device const ScaleT *s = scales + ulong(column) * blocks;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
      const float sc = float(s[j]);
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      const uint q0 = j * 4u;
      auto quad = [&](uint q, uint wx, uint wy) __attribute__((always_inline)) {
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
    text_argmax_update_sg(sg_val, sg_idx, 0u, sg, lane, simd_sum(a0), column, m0);
    if constexpr (Rows > 1u) text_argmax_update_sg(sg_val, sg_idx, 1u, sg, lane, simd_sum(a1), column, m1);
    if constexpr (Rows > 2u) text_argmax_update_sg(sg_val, sg_idx, 2u, sg, lane, simd_sum(a2), column, m2);
    if constexpr (Rows > 3u) text_argmax_update_sg(sg_val, sg_idx, 3u, sg, lane, simd_sum(a3), column, m3);
  }
}

template<class ScaleT>
__attribute__((always_inline)) inline void text_project_q8_argmax_impl(
    device const bfloat *x, device const uchar *codes, device const ScaleT *scales, device float *best_values,
    device uint *best_indices, constant TextArgmaxParams &p, threadgroup float (&sg_val)[8][8],
    threadgroup uint (&sg_idx)[8][8], uint group, uint lane, uint sg) {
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
  const uint allow_mask = p.allow_mask;
  const uint m0 = allow_mask ? allow_mask : p.row_masks[0];
  const uint m1 = allow_mask ? allow_mask : p.row_masks[1];
  const uint m2 = allow_mask ? allow_mask : p.row_masks[2];
  const uint m3 = allow_mask ? allow_mask : p.row_masks[3];
  const uint m4 = allow_mask ? allow_mask : p.row_masks[4];
  const uint m5 = allow_mask ? allow_mask : p.row_masks[5];
  const uint m6 = allow_mask ? allow_mask : p.row_masks[6];
  const uint m7 = allow_mask ? allow_mask : p.row_masks[7];
  uint any_allow = allow_mask;
  if (!any_allow) {
    for (uint r = 0; r < live; ++r) any_allow |= p.row_masks[r];
  }
  if (live == 1u) {
    text_project_q8_argmax_rows<1>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, m0, m1, m2, m3, sg_val, sg_idx);
  } else if (live == 2u) {
    text_project_q8_argmax_rows<2>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, m0, m1, m2, m3, sg_val, sg_idx);
  } else if (live == 3u) {
    text_project_q8_argmax_rows<3>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, m0, m1, m2, m3, sg_val, sg_idx);
  } else if (live == 4u) {
    text_project_q8_argmax_rows<4>(x_base, codes, scales, p.inputs, p.outputs, blocks, row_quads, group, lane, sg,
                                   any_allow, m0, m1, m2, m3, sg_val, sg_idx);
  } else {
    for (uint k = 0; k < 8; ++k) {
      const uint column = group * 64u + k * 8u + sg;
      if (column >= p.outputs) break;
      if (!text_token_allowed(column, any_allow)) continue;
      device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(column) * p.inputs);
      device const ScaleT *s = scales + ulong(column) * blocks;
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
      text_argmax_update_sg(sg_val, sg_idx, 0u, sg, lane, simd_sum(a0), column, m0);
      text_argmax_update_sg(sg_val, sg_idx, 1u, sg, lane, simd_sum(a1), column, m1);
      text_argmax_update_sg(sg_val, sg_idx, 2u, sg, lane, simd_sum(a2), column, m2);
      text_argmax_update_sg(sg_val, sg_idx, 3u, sg, lane, simd_sum(a3), column, m3);
      text_argmax_update_sg(sg_val, sg_idx, 4u, sg, lane, simd_sum(a4), column, m4);
      if (live > 5u) text_argmax_update_sg(sg_val, sg_idx, 5u, sg, lane, simd_sum(a5), column, m5);
      if (live > 6u) text_argmax_update_sg(sg_val, sg_idx, 6u, sg, lane, simd_sum(a6), column, m6);
      if (live > 7u) text_argmax_update_sg(sg_val, sg_idx, 7u, sg, lane, simd_sum(a7), column, m7);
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

kernel void text_project_q8_argmax(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                   device const bfloat *scales [[buffer(2)]], device float *best_values [[buffer(3)]],
                                   device uint *best_indices [[buffer(4)]], constant TextArgmaxParams &p [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  text_project_q8_argmax_impl(x, codes, scales, best_values, best_indices, p, sg_val, sg_idx, group, lane, sg);
}

kernel void text_project_q8_argmax_f16(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                       device const half *scales [[buffer(2)]], device float *best_values [[buffer(3)]],
                                       device uint *best_indices [[buffer(4)]],
                                       constant TextArgmaxParams &p [[buffer(5)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8][8];
  threadgroup uint sg_idx[8][8];
  text_project_q8_argmax_impl(x, codes, scales, best_values, best_indices, p, sg_val, sg_idx, group, lane, sg);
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
  const uint write_logits = p.write_logits;
  const float inv_temperature = p.inv_temperature;
  float best = -INFINITY;
  uint best_col = UINT_MAX;
  auto update_col = [lane, write_logits, inv_temperature, seed, logits_out](
                        uint column, float val, bool allowed, thread float &best_ref,
                        thread uint &best_col_ref) __attribute__((always_inline)) {
    if (!lane) {
      if (write_logits) logits_out[column] = val;
      if (allowed) {
        const float score = inv_temperature > 0.0f ? (val * inv_temperature + text_gumbel(seed, column)) : val;
        if (score > best_ref || (score == best_ref && column < best_col_ref)) {
          best_ref = score;
          best_col_ref = column;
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
      update_col(c0, simd_sum(acc0), allow0, best, best_col);
      update_col(c1, simd_sum(acc1), allow1, best, best_col);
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
      update_col(col, simd_sum(acc), allow, best, best_col);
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
__attribute__((always_inline)) inline void q4_batch_column(device const uint4 *x_quads, device const uint4 *w_blocks,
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

__attribute__((always_inline)) inline void text_q4_finish_row(
    threadgroup float (&sg_val)[8][8], threadgroup uint (&sg_idx)[8][8], device const TextDraftRowParams *row_params,
    device float *logits_out, uint outputs, uint r, float sum, uint column, uint lane, uint sg) {
  const float val = simd_sum(sum);
  if (!lane) {
    const TextDraftRowParams rp = row_params[r];
    if (rp.write_logits) logits_out[ulong(r) * outputs + column] = val;
    if (text_token_allowed(column, rp.allow_mask)) {
      const ulong seed = ulong(rp.seed_lo) | (ulong(rp.seed_hi) << 32);
      const float score = rp.inv_temperature > 0.0f ? (val * rp.inv_temperature + text_gumbel(seed, column)) : val;
      if (score > sg_val[r][sg] || (score == sg_val[r][sg] && column < sg_idx[r][sg])) {
        sg_val[r][sg] = score;
        sg_idx[r][sg] = column;
      }
    }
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
  const uint outputs = p.outputs;
  const uint groups = (outputs + 63u) / 64u;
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
  for (uint k = 0; k < 8u; ++k) {
    const uint column = group * 64u + k * 8u + sg;
    if (column >= outputs) break;
    if (!any_write && !text_token_allowed(column, any_allow)) continue;
    device const uint4 *w_blocks = reinterpret_cast<device const uint4 *>(codes + ulong(column) * (p.inputs / 2u));
    device const bfloat *s_blocks = scales + ulong(column) * blocks;
    if (live == 2u) {
      float vals[2];
      q4_batch_column<2>(x_quads, w_blocks, s_blocks, blocks, row_quads, lane, vals);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 0u, vals[0], column, lane, sg);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 1u, vals[1], column, lane, sg);
    } else if (live == 3u) {
      float vals[3];
      q4_batch_column<3>(x_quads, w_blocks, s_blocks, blocks, row_quads, lane, vals);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 0u, vals[0], column, lane, sg);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 1u, vals[1], column, lane, sg);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 2u, vals[2], column, lane, sg);
    } else if (live == 4u) {
      float vals[4];
      q4_batch_column<4>(x_quads, w_blocks, s_blocks, blocks, row_quads, lane, vals);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 0u, vals[0], column, lane, sg);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 1u, vals[1], column, lane, sg);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 2u, vals[2], column, lane, sg);
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 3u, vals[3], column, lane, sg);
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
      text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 0u, a0, column, lane, sg);
      if (live > 1u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 1u, a1, column, lane, sg);
      if (live > 2u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 2u, a2, column, lane, sg);
      if (live > 3u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 3u, a3, column, lane, sg);
      if (live > 4u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 4u, a4, column, lane, sg);
      if (live > 5u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 5u, a5, column, lane, sg);
      if (live > 6u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 6u, a6, column, lane, sg);
      if (live > 7u) text_q4_finish_row(sg_val, sg_idx, row_params, logits_out, outputs, 7u, a7, column, lane, sg);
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

// Hold normalized quads in named registers rather than thread-local arrays,
// which macOS 27 shader validation can lose across reduction barriers.
kernel void wide_read_norm(device const float *streams [[buffer(0)]], device const bfloat *read [[buffer(1)]],
                           device const bfloat *norm [[buffer(2)]], device bfloat *x [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(WIDE_WIDTH / 4u / 256u == 3u, "wide_read_norm assumes 3 float4s per thread");
  threadgroup float partial[8];
  const float r0 = text_sigmoid(float(read[0]));
  const float r1 = text_sigmoid(float(read[1]));
  const float r2 = text_sigmoid(float(read[2]));
  device const float4 *s0 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device const float4 *s1 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device const float4 *s2 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *n4 = reinterpret_cast<device const bfloat4 *>(norm);
  device bfloat4 *x4 = reinterpret_cast<device bfloat4 *>(x + ulong(row) * WIDE_WIDTH);
  const uint q0 = tid, q1 = 256u + tid, q2 = 512u + tid;
  const float4 v0 = float4(bfloat4(r0 * s0[q0] + r1 * s1[q0] + r2 * s2[q0]));
  const float4 v1 = float4(bfloat4(r0 * s0[q1] + r1 * s1[q1] + r2 * s2[q1]));
  const float4 v2 = float4(bfloat4(r0 * s0[q2] + r1 * s1[q2] + r2 * s2[q2]));
  const float square = (dot(v0, v0) + dot(v1, v1)) + dot(v2, v2);
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  x4[q0] = bfloat4(v0 * scale * float4(n4[q0]));
  x4[q1] = bfloat4(v1 * scale * float4(n4[q1]));
  x4[q2] = bfloat4(v2 * scale * float4(n4[q2]));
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
  static_assert(WIDE_WIDTH / 4u / 256u == 3u, "wide_read_norm_pair assumes 3 float4s per thread");
  threadgroup float pa[8], pb[8];
  const float ra0 = text_sigmoid(float(read_a[0])), ra1 = text_sigmoid(float(read_a[1])),
              ra2 = text_sigmoid(float(read_a[2]));
  const float rb0 = text_sigmoid(float(read_b[0])), rb1 = text_sigmoid(float(read_b[1])),
              rb2 = text_sigmoid(float(read_b[2]));
  device const float4 *s0 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device const float4 *s1 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device const float4 *s2 = reinterpret_cast<device const float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *na4 = reinterpret_cast<device const bfloat4 *>(norm_a);
  device const bfloat4 *nb4 = reinterpret_cast<device const bfloat4 *>(norm_b);
  device bfloat4 *oa4 = reinterpret_cast<device bfloat4 *>(out_a + ulong(row) * WIDE_WIDTH);
  device bfloat4 *ob4 = reinterpret_cast<device bfloat4 *>(out_b + ulong(row) * WIDE_WIDTH);
  const uint q0 = tid, q1 = 256u + tid, q2 = 512u + tid;
  const float4 st0_0 = s0[q0], st1_0 = s1[q0], st2_0 = s2[q0];
  const float4 va0 = float4(bfloat4(ra0 * st0_0 + ra1 * st1_0 + ra2 * st2_0));
  const float4 vb0 = float4(bfloat4(rb0 * st0_0 + rb1 * st1_0 + rb2 * st2_0));
  const float4 st0_1 = s0[q1], st1_1 = s1[q1], st2_1 = s2[q1];
  const float4 va1 = float4(bfloat4(ra0 * st0_1 + ra1 * st1_1 + ra2 * st2_1));
  const float4 vb1 = float4(bfloat4(rb0 * st0_1 + rb1 * st1_1 + rb2 * st2_1));
  const float4 st0_2 = s0[q2], st1_2 = s1[q2], st2_2 = s2[q2];
  const float4 va2 = float4(bfloat4(ra0 * st0_2 + ra1 * st1_2 + ra2 * st2_2));
  const float4 vb2 = float4(bfloat4(rb0 * st0_2 + rb1 * st1_2 + rb2 * st2_2));
  const float sqa = (dot(va0, va0) + dot(va1, va1)) + dot(va2, va2);
  const float sqb = (dot(vb0, vb0) + dot(vb1, vb1)) + dot(vb2, vb2);
  const float la = simd_sum(sqa), lb = simd_sum(sqb);
  if (!lane) { pa[sg] = la; pb[sg] = lb; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sa = 0.0f, sb = 0.0f;
  for (uint j = 0; j < 8u; ++j) { sa += pa[j]; sb += pb[j]; }
  const float sca = rsqrt(sa / WIDE_WIDTH + 1e-5f);
  const float scb = rsqrt(sb / WIDE_WIDTH + 1e-5f);
  oa4[q0] = bfloat4(va0 * sca * float4(na4[q0]));
  ob4[q0] = bfloat4(vb0 * scb * float4(nb4[q0]));
  oa4[q1] = bfloat4(va1 * sca * float4(na4[q1]));
  ob4[q1] = bfloat4(vb1 * scb * float4(nb4[q1]));
  oa4[q2] = bfloat4(va2 * sca * float4(na4[q2]));
  ob4[q2] = bfloat4(vb2 * scb * float4(nb4[q2]));
}

// Fused wide-residual write + read + RMSNorm: updates the 3 FP32 streams and
// computes the next normalized input directly from updated registers.
kernel void wide_write_read_norm(device float *streams [[buffer(0)]], device const bfloat *update [[buffer(1)]],
                                 device const bfloat *write [[buffer(2)]], device const bfloat *retain [[buffer(3)]],
                                 device const bfloat *read [[buffer(4)]], device const bfloat *norm [[buffer(5)]],
                                 device bfloat *out [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(WIDE_WIDTH / 4u / 256u == 3u, "wide_write_read_norm assumes 3 float4s per thread");
  threadgroup float partial[8];
  const float w0 = 2.0f * text_sigmoid(float(write[0])), w1 = 2.0f * text_sigmoid(float(write[1])),
              w2 = 2.0f * text_sigmoid(float(write[2]));
  const float k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0])), k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1])),
              k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  const float r0 = text_sigmoid(float(read[0])), r1 = text_sigmoid(float(read[1])), r2 = text_sigmoid(float(read[2]));
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH);
  device const bfloat4 *n4 = reinterpret_cast<device const bfloat4 *>(norm);
  device bfloat4 *o4 = reinterpret_cast<device bfloat4 *>(out + ulong(row) * WIDE_WIDTH);
  const uint q0 = tid, q1 = 256u + tid, q2 = 512u + tid;
  float4 v0, v1, v2;
  {
    const float4 y = float4(u4[q0]);
    const float4 st0 = fma(s0[q0], float4(k0), y * w0);
    const float4 st1 = fma(s1[q0], float4(k1), y * w1);
    const float4 st2 = fma(s2[q0], float4(k2), y * w2);
    s0[q0] = st0; s1[q0] = st1; s2[q0] = st2;
    v0 = float4(bfloat4(r0 * st0 + r1 * st1 + r2 * st2));
  }
  {
    const float4 y = float4(u4[q1]);
    const float4 st0 = fma(s0[q1], float4(k0), y * w0);
    const float4 st1 = fma(s1[q1], float4(k1), y * w1);
    const float4 st2 = fma(s2[q1], float4(k2), y * w2);
    s0[q1] = st0; s1[q1] = st1; s2[q1] = st2;
    v1 = float4(bfloat4(r0 * st0 + r1 * st1 + r2 * st2));
  }
  {
    const float4 y = float4(u4[q2]);
    const float4 st0 = fma(s0[q2], float4(k0), y * w0);
    const float4 st1 = fma(s1[q2], float4(k1), y * w1);
    const float4 st2 = fma(s2[q2], float4(k2), y * w2);
    s0[q2] = st0; s1[q2] = st1; s2[q2] = st2;
    v2 = float4(bfloat4(r0 * st0 + r1 * st1 + r2 * st2));
  }
  const float square = (dot(v0, v0) + dot(v1, v1)) + dot(v2, v2);
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  o4[q0] = bfloat4(v0 * scale * float4(n4[q0]));
  o4[q1] = bfloat4(v1 * scale * float4(n4[q1]));
  o4[q2] = bfloat4(v2 * scale * float4(n4[q2]));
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
  static_assert(WIDE_WIDTH / 4u / 256u == 3u, "wide_write_read_norm_pair assumes 3 float4s per thread");
  threadgroup float pa[8], pb[8];
  const float w0 = 2.0f * text_sigmoid(float(write[0])), w1 = 2.0f * text_sigmoid(float(write[1])),
              w2 = 2.0f * text_sigmoid(float(write[2]));
  const float k0 = 1.0f - 0.1f * text_sigmoid(-float(retain[0])), k1 = 1.0f - 0.1f * text_sigmoid(-float(retain[1])),
              k2 = 1.0f - 0.1f * text_sigmoid(-float(retain[2]));
  const float ra0 = text_sigmoid(float(read_a[0])), ra1 = text_sigmoid(float(read_a[1])),
              ra2 = text_sigmoid(float(read_a[2]));
  const float rb0 = text_sigmoid(float(read_b[0])), rb1 = text_sigmoid(float(read_b[1])),
              rb2 = text_sigmoid(float(read_b[2]));
  device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 0u) * WIDE_WIDTH);
  device float4 *s1 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 1u) * WIDE_WIDTH);
  device float4 *s2 = reinterpret_cast<device float4 *>(streams + ulong(row * 3u + 2u) * WIDE_WIDTH);
  device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(update + ulong(row) * WIDE_WIDTH);
  device const bfloat4 *na4 = reinterpret_cast<device const bfloat4 *>(norm_a);
  device const bfloat4 *nb4 = reinterpret_cast<device const bfloat4 *>(norm_b);
  device bfloat4 *oa4 = reinterpret_cast<device bfloat4 *>(out_a + ulong(row) * WIDE_WIDTH);
  device bfloat4 *ob4 = reinterpret_cast<device bfloat4 *>(out_b + ulong(row) * WIDE_WIDTH);
  const uint q0 = tid, q1 = 256u + tid, q2 = 512u + tid;
  float4 va0, va1, va2, vb0, vb1, vb2;
  {
    const float4 y = float4(u4[q0]);
    const float4 st0 = fma(s0[q0], float4(k0), y * w0);
    const float4 st1 = fma(s1[q0], float4(k1), y * w1);
    const float4 st2 = fma(s2[q0], float4(k2), y * w2);
    s0[q0] = st0; s1[q0] = st1; s2[q0] = st2;
    va0 = float4(bfloat4(ra0 * st0 + ra1 * st1 + ra2 * st2));
    vb0 = float4(bfloat4(rb0 * st0 + rb1 * st1 + rb2 * st2));
  }
  {
    const float4 y = float4(u4[q1]);
    const float4 st0 = fma(s0[q1], float4(k0), y * w0);
    const float4 st1 = fma(s1[q1], float4(k1), y * w1);
    const float4 st2 = fma(s2[q1], float4(k2), y * w2);
    s0[q1] = st0; s1[q1] = st1; s2[q1] = st2;
    va1 = float4(bfloat4(ra0 * st0 + ra1 * st1 + ra2 * st2));
    vb1 = float4(bfloat4(rb0 * st0 + rb1 * st1 + rb2 * st2));
  }
  {
    const float4 y = float4(u4[q2]);
    const float4 st0 = fma(s0[q2], float4(k0), y * w0);
    const float4 st1 = fma(s1[q2], float4(k1), y * w1);
    const float4 st2 = fma(s2[q2], float4(k2), y * w2);
    s0[q2] = st0; s1[q2] = st1; s2[q2] = st2;
    va2 = float4(bfloat4(ra0 * st0 + ra1 * st1 + ra2 * st2));
    vb2 = float4(bfloat4(rb0 * st0 + rb1 * st1 + rb2 * st2));
  }
  const float sqa = (dot(va0, va0) + dot(va1, va1)) + dot(va2, va2);
  const float sqb = (dot(vb0, vb0) + dot(vb1, vb1)) + dot(vb2, vb2);
  const float la = simd_sum(sqa), lb = simd_sum(sqb);
  if (!lane) { pa[sg] = la; pb[sg] = lb; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sa = 0.0f, sb = 0.0f;
  for (uint j = 0; j < 8u; ++j) { sa += pa[j]; sb += pb[j]; }
  const float sca = rsqrt(sa / WIDE_WIDTH + 1e-5f);
  const float scb = rsqrt(sb / WIDE_WIDTH + 1e-5f);
  oa4[q0] = bfloat4(va0 * sca * float4(na4[q0]));
  ob4[q0] = bfloat4(vb0 * scb * float4(nb4[q0]));
  oa4[q1] = bfloat4(va1 * sca * float4(na4[q1]));
  ob4[q1] = bfloat4(vb1 * scb * float4(nb4[q1]));
  oa4[q2] = bfloat4(va2 * sca * float4(na4[q2]));
  ob4[q2] = bfloat4(vb2 * scb * float4(nb4[q2]));
}

// Shared/dense W1 and routed-up keep the BF16 projection rounding before
// clamped_square or residual addition, even when no intermediate is stored.
template<uint Ep>
kernel void text_project_bf16_ffn(device bfloat *x [[buffer(0)]], device bfloat *weight [[buffer(1)]],
                                  device bfloat *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]],
                                  uint2 g [[threadgroup_position_in_grid]]) {
  constexpr ushort M = 64, N = 128, K = 128;
  const uint r0 = g.y * M, c0 = g.x * N;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), M}, array<int, 2>{1, int(p.inputs)});
  auto b = tensor(weight + ulong(c0) * p.inputs, dextents<int, 2>{int(p.inputs), N}, array<int, 2>{1, int(p.inputs)});
  constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(a.slice<K, M>(0, 0)), decltype(b.slice<K, N>(0, 0)), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint k = 0; k < p.inputs; k += K) {
    auto ax = a.slice<K, M>(int(k), 0);
    auto bw = b.slice<K, N>(int(k), 0);
    op.run(ax, bw, acc);
    threadgroup_barrier(mem_flags::mem_none);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint row = r0 + index[1];
    if (row < p.rows) text_store_ep<bfloat, Ep>(y + ulong(row) * p.outputs + c0 + index[0], acc[i]);
  }
}
using TextProjectBf16Ffn = void(device bfloat *, device bfloat *, device bfloat *, constant TextProjectionParams &, uint2);
template [[host_name("text_project_bf16_relu2_r64")]] kernel TextProjectBf16Ffn text_project_bf16_ffn<1>;
template [[host_name("text_project_bf16_add_r64")]] kernel TextProjectBf16Ffn text_project_bf16_ffn<2>;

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
__attribute__((always_inline)) inline void latent_project(device const bfloat *x, device const uchar *expert_packed,
                                                          device const uchar *expert_scales, device bfloat *out,
                                                          uint2 group, uint lane, uint sg) {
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
__attribute__((always_inline)) inline void latent_dedup_impl(device const bfloat *x, device const uchar *expert_packed,
                                                             device const uchar *expert_scales,
                                                             device const uint *grouped_routes, uint start, uint col0,
                                                             device bfloat *out, uint lane) {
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
  auto store_pair = [lane, col0, out](uint r, float a, float b) __attribute__((always_inline)) {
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

template<class T>
kernel void latent_combine_impl(device const T *values [[buffer(0)]], device const float *weights [[buffer(1)]],
                                device const bfloat *norm [[buffer(2)]], device bfloat *out [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(LATENT_WIDTH / 256u == 3u, "latent_combine assumes 3 elements per thread");
  threadgroup float partial[8];
  const auto combine_col = [values, weights, row](uint c) __attribute__((always_inline)) -> float {
    float sum = 0.0f;
    for (uint j = 0; j < LATENT_ROUTES; ++j) {
      const uint route = row * LATENT_ROUTES + j;
      sum += weights[route] * float(bfloat(values[route * LATENT_WIDTH + c]));
    }
    return float(bfloat(sum));
  };
  const uint c0 = tid, c1 = 256u + tid, c2 = 512u + tid;
  const float r0 = combine_col(c0);
  const float r1 = combine_col(c1);
  const float r2 = combine_col(c2);
  const float square = (r0 * r0 + r1 * r1) + r2 * r2;
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / LATENT_WIDTH + 1e-5f);
  out[row * LATENT_WIDTH + c0] = bfloat(r0 * scale * float(norm[c0]));
  out[row * LATENT_WIDTH + c1] = bfloat(r1 * scale * float(norm[c1]));
  out[row * LATENT_WIDTH + c2] = bfloat(r2 * scale * float(norm[c2]));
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
  const uint count = rows * LATENT_ROUTES;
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
    for (uint j = 0; j < LATENT_ROUTES; ++j) {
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
    if (lane < LATENT_ROUTES) {
      const uint slot = sg * LATENT_ROUTES + lane;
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

template<typename ScaleT>
inline void prediction_pair_q8_impl(device const uint *tokens, device const char *codes, device const ScaleT *scales,
                                    device const bfloat *hidden, device const bfloat *norm_e,
                                    device const bfloat *norm_h, device bfloat *pair, threadgroup float *partial,
                                    uint2 group, uint tid, uint lane, uint sg) {
  static_assert(WIDE_WIDTH / 256u == 12u, "prediction_pair_q8 assumes 12 elements per thread");
  device const bfloat *norm = group.x ? norm_h : norm_e;
  const bool use_hidden = group.x != 0u;
  device const bfloat *x = hidden + ulong(group.y) * WIDE_WIDTH;
  const ulong row = ulong(tokens[group.y]);
  device const char *c_row = codes + row * WIDE_WIDTH;
  device const ScaleT *s_row = scales + row * (WIDE_WIDTH / 32u);
  const auto load_val = [use_hidden, x, c_row, s_row, tid](uint i) __attribute__((always_inline)) -> float {
    const uint c = i * 256u + tid;
    return use_hidden ? float(x[c]) : float(bfloat(float(c_row[c]) * float(s_row[c >> 5])));
  };
  const float4 v0(load_val(0u), load_val(1u), load_val(2u), load_val(3u));
  const float4 v1(load_val(4u), load_val(5u), load_val(6u), load_val(7u));
  const float4 v2(load_val(8u), load_val(9u), load_val(10u), load_val(11u));
  const float square = (dot(v0, v0) + dot(v1, v1)) + dot(v2, v2);
  const float scale = rsqrt(text_reduce(square, partial, lane, sg) / WIDE_WIDTH + 1e-5f);
  const uint dst_base = (2u * group.y + group.x) * WIDE_WIDTH;
  const auto store_quad = [pair, norm, dst_base, tid, scale](uint base_i, float4 v) __attribute__((always_inline)) {
#pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint c = (base_i + k) * 256u + tid;
      pair[dst_base + c] = bfloat(v[k] * scale * float(norm[c]));
    }
  };
  store_quad(0u, v0);
  store_quad(4u, v1);
  store_quad(8u, v2);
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

template<class ScaleT>
inline void text_proxy_pack_rows_q8_impl(device const uchar *codes, device const ScaleT *scales,
                                         device const uint2 *pairs, device uint4 *proxy_codes,
                                         device half2 *proxy_scales, device uint *dv2v,
                                         constant TextProxyPackParams &p,
                                         threadgroup uint (&tg_lo)[TEXT_PROXY_BLOCKS],
                                         threadgroup uint (&tg_hi)[TEXT_PROXY_BLOCKS],
                                         threadgroup half (&tg_sc)[TEXT_PROXY_BLOCKS], uint g, uint tid) {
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
  text_proxy_pack_rows_q8_impl(codes, scales, pairs, proxy_codes, proxy_scales, dv2v, p, tg_lo, tg_hi, tg_sc, g, tid);
}

kernel void text_proxy_pack_rows_q8_f16(device const uchar *codes [[buffer(0)]],
                                        device const half *scales [[buffer(1)]],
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
  text_proxy_pack_rows_q8_impl(codes, scales, pairs, proxy_codes, proxy_scales, dv2v, p, tg_lo, tg_hi, tg_sc, g, tid);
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
  float bmax = 0.0f;
  float bsum = 0.0f;
  for (uint q = 0; q < 4u; ++q) {
    const uint4 xv = xq[q];
    const float4 a = float4(as_type<bfloat4>(xv.xy));
    const float4 c = float4(as_type<bfloat4>(xv.zw));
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
  // Re-read the 64-byte L1-hot block rather than holding a 32-float thread
  // array live across the barrier under macOS 27 shader validation.
  device half4 *xh = x_half + ulong(row) * (WIDE_WIDTH / 4u) + ulong(tid) * 8u;
  for (uint q = 0; q < 4u; ++q) {
    const uint4 xv = xq[q];
    const float4 a = float4(as_type<bfloat4>(xv.xy)) * inv;
    const float4 c = float4(as_type<bfloat4>(xv.zw)) * inv;
    xh[q * 2u + 0u] = half4(a.x, a.y, a.z, a.w);
    xh[q * 2u + 1u] = half4(c.x, c.y, c.z, c.w);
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

__attribute__((always_inline)) inline void text_proxy_emit_row(
    float acc_val, uint r, uint tile, uint tok, uint vocab_size, uint n_tiles,
    device const TextDraftRowParams *row_params, device float *cand_val, device uint *cand_row,
    uint lane, uint sg, threadgroup float (&tg_acc)[4][32], bool trail_barrier) {
  tg_acc[sg][lane] = acc_val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    const float raw = (tg_acc[0][lane] + tg_acc[1][lane]) + (tg_acc[2][lane] + tg_acc[3][lane]);
    const bool ok = (tok < vocab_size) && text_token_allowed(tok, row_params[r].allow_mask) && isfinite(raw);
    float v = ok ? raw : -INFINITY;
    for (uint k = 0; k < 4u; ++k) {
      const float best = simd_max(v);
      const uint win = simd_min(v == best ? lane : 32u);
      if (!lane) {
        const ulong out_off = (ulong(r) * n_tiles + tile) * 4u + k;
        cand_val[out_off] = best;
        cand_row[out_off] = (best > -INFINITY && win < 32u) ? (tile * TEXT_PROXY_TILE_ROWS + win) : UINT_MAX;
      }
      if (lane == win) v = -INFINITY;
    }
  }
  if (trail_barrier) threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<uint Live, bool Dynamic = false>
inline void text_proxy_score_rows(device const half4 *x_half, device const float *x_bias,
                                  device const uint4 *proxy_codes, device const half2 *proxy_scales,
                                  device const uint *dv2v, device const TextDraftRowParams *row_params,
                                  device float *cand_val, device uint *cand_row,
                                  constant TextProxyScoreParams &p, uint tile, uint lane, uint sg,
                                  threadgroup float (&tg_acc)[4][32]) {
  constexpr uint kRowHalf4 = WIDE_WIDTH / 4u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const ulong tile_base = ulong(tile) * TEXT_PROXY_GPS * 32u + lane;
  for (uint gp = sg; gp < TEXT_PROXY_GPS; gp += 4u) {
    const ulong idx = tile_base + ulong(gp) * 32u;
    const uint4 q = proxy_codes[idx];
    const half2 sc = proxy_scales[idx];
    const float sc0 = float(sc.x), sc1 = float(sc.y);
    const uint h_off = gp * 16u;
    const uint b_off = gp * 2u;
    auto step = [x_half, x_bias, q, sc0, sc1, h_off, b_off](uint r, float cur) __attribute__((always_inline)) -> float {
      device const half4 *xh = x_half + ulong(r) * kRowHalf4 + h_off;
      const float d0 = (text_proxy_dot16(q.x, xh) + text_proxy_dot16(q.y, xh + 4u)) +
                       x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off];
      const float d1 = (text_proxy_dot16(q.z, xh + 8u) + text_proxy_dot16(q.w, xh + 12u)) +
                       x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off + 1u];
      return fma(sc0, d0, fma(sc1, d1, cur));
    };
    a0 = step(0u, a0);
    if constexpr (Live > 1u) a1 = step(1u, a1);
    if constexpr (Live > 2u) a2 = step(2u, a2);
    if constexpr (Live > 3u) a3 = step(3u, a3);
  }
  const uint proxy_r = tile * TEXT_PROXY_TILE_ROWS + lane;
  const uint tok = (Dynamic && proxy_r >= TEXT_PROXY_BASE_ROWS + row_params[0].proxy.context_rows)
                       ? UINT_MAX
                       : dv2v[proxy_r];
  const uint vocab_size = p.vocab_size, n_tiles = p.n_tiles;
  text_proxy_emit_row(a0, 0u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc,
                      Live > 1u);
  if constexpr (Live > 1u)
    text_proxy_emit_row(a1, 1u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc,
                        Live > 2u);
  if constexpr (Live > 2u)
    text_proxy_emit_row(a2, 2u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc,
                        Live > 3u);
  if constexpr (Live > 3u)
    text_proxy_emit_row(a3, 3u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc,
                        false);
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
  threadgroup float tg_acc[4][32];
  constexpr uint base_tiles = TEXT_PROXY_BASE_ROWS / TEXT_PROXY_TILE_ROWS;
  if (tile >= base_tiles) {
    if (p.n_tiles <= base_tiles) return;
    // The candidate table uses logical tiles. Only the packed weights and
    // vocabulary use the lane's physical offset, independent of draft order.
    const uint ctx_tiles = p.n_tiles - base_tiles;
    const uint r = (tile - base_tiles) / ctx_tiles;
    if (r >= p.rows) return;
    const uint logical_tile = base_tiles + (tile - base_tiles) % ctx_tiles;
    const uint offset = row_params[r].proxy.lane_id * TEXT_PROXY_CTX_ROWS;
    const ulong out = ulong(r) * p.n_tiles * 4u;
    text_proxy_score_rows<1, true>(x_half + ulong(r) * (WIDE_WIDTH / 4u), x_bias + ulong(r) * TEXT_PROXY_BLOCKS,
                                   proxy_codes + ulong(offset) * TEXT_PROXY_GPS,
                                   proxy_scales + ulong(offset) * TEXT_PROXY_GPS, dv2v + offset, row_params + r,
                                   cand_val + out, cand_row + out, p, logical_tile, lane, sg, tg_acc);
    return;
  }
  if (tile >= p.n_tiles) return;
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
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const ulong tile_base = ulong(tile) * TEXT_PROXY_GPS * 32u + lane;
    for (uint gp = sg; gp < TEXT_PROXY_GPS; gp += 4u) {
      const ulong idx = tile_base + ulong(gp) * 32u;
      const uint4 q = proxy_codes[idx];
      const half2 sc = proxy_scales[idx];
      const float sc0 = float(sc.x), sc1 = float(sc.y);
      const uint h_off = gp * 16u;
      const uint b_off = gp * 2u;
      auto step = [x_half, x_bias, q, sc0, sc1, h_off, b_off](uint r, float cur) __attribute__((always_inline)) -> float {
        device const half4 *xh = x_half + ulong(r) * kRowHalf4 + h_off;
        const float d0 = (text_proxy_dot16(q.x, xh) + text_proxy_dot16(q.y, xh + 4u)) +
                         x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off];
        const float d1 = (text_proxy_dot16(q.z, xh + 8u) + text_proxy_dot16(q.w, xh + 12u)) +
                         x_bias[ulong(r) * TEXT_PROXY_BLOCKS + b_off + 1u];
        return fma(sc0, d0, fma(sc1, d1, cur));
      };
      a0 = step(0u, a0); a1 = step(1u, a1); a2 = step(2u, a2); a3 = step(3u, a3); a4 = step(4u, a4);
      if (live > 5u) a5 = step(5u, a5);
      if (live > 6u) a6 = step(6u, a6);
      if (live > 7u) a7 = step(7u, a7);
    }
    const uint proxy_r = tile * TEXT_PROXY_TILE_ROWS + lane;
    const uint tok = dv2v[proxy_r];
    const uint vocab_size = p.vocab_size, n_tiles = p.n_tiles;
    text_proxy_emit_row(a0, 0u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, true);
    text_proxy_emit_row(a1, 1u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, true);
    text_proxy_emit_row(a2, 2u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, true);
    text_proxy_emit_row(a3, 3u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, true);
    text_proxy_emit_row(a4, 4u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, live > 5u);
    if (live > 5u)
      text_proxy_emit_row(a5, 5u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, live > 6u);
    if (live > 6u)
      text_proxy_emit_row(a6, 6u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, live > 7u);
    if (live > 7u)
      text_proxy_emit_row(a7, 7u, tile, tok, vocab_size, n_tiles, row_params, cand_val, cand_row, lane, sg, tg_acc, false);
  }
}

inline void text_proxy_select_top64(device const float *cand_val, device const uint *cand_row,
                                    device const uint *dv2v, uint row, uint n_cands, uint lane_id,
                                    threadgroup float (&tg_val)[256], threadgroup uint (&tg_row)[256],
                                    threadgroup uint (&tg_tok)[TEXT_PROXY_TOP_CANDS],
                                    threadgroup float (&tg_exact)[TEXT_PROXY_TOP_CANDS],
                                    uint tid, uint lane, uint sg) {
  device const float *cv = cand_val + ulong(row) * n_cands;
  device const uint *cr = cand_row + ulong(row) * n_cands;
  float lv[9];
  uint lr[9];
  for (uint k = 0; k < 9u; ++k) {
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
    for (uint k = 0; k < 9u; ++k) {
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
    const uint offset = pr < TEXT_PROXY_BASE_ROWS ? 0u : lane_id * TEXT_PROXY_CTX_ROWS;
    tg_tok[tid] = (pr < max_proxy_rows && tg_val[tid] > -INFINITY) ? dv2v[pr + offset] : UINT_MAX;
    tg_exact[tid] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A bit test preserves the finite check under Metal's fast math.
inline bool text_proxy_finite(float v) {
  return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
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
      if (tok < vocab_size && text_token_allowed(tok, rp.allow_mask) && text_proxy_finite(v)) {
        valid_tok[n_valid] = tok;
        valid_val[n_valid] = v;
        if (v > max_v) max_v = v;
        ++n_valid;
      }
    }
    if (n_valid == 0u) {
      ids_out[row] = 1000u;
      sample_dist[row].token = 1000u;
      sample_dist[row].ids[0] = 1000u;
      sample_dist[row].probs[0] = 1.0f;
      sample_dist[row].count = 1u;
      return;
    }
    // Compact before drawing so the CDF fallback and the verifier see the
    // same support, even when the last rescored candidate was cut.
    const float min_p = min(rp.proxy.min_p, 1.0f);
    uint kept = 0u;
    float total = 0.0f;
    for (uint i = 0; i < n_valid; ++i) {
      const float w = valid_val[i] == max_v ? 1.0f : exp((valid_val[i] - max_v) * rp.inv_temperature);
      if (w > 0.0f && w >= min_p) {
        valid_tok[kept] = valid_tok[i];
        valid_val[kept++] = w;
        total += w;
      }
    }
    const float inv_tot = 1.0f / total;
    ulong z = ulong(rp.seed_lo) | (ulong(rp.seed_hi) << 32);
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const float u = (float(uint(z >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    float cdf = 0.0f;
    uint chosen = valid_tok[kept - 1u];
    bool picked = false;
    for (uint i = 0; i < kept; ++i) {
      const float pr = valid_val[i] * inv_tot;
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
    sample_dist[row].count = kept;
  } else {
    float best_v = -INFINITY;
    uint best_tok = UINT_MAX;
    for (uint k = 0; k < TEXT_PROXY_TOP_CANDS; ++k) {
      const uint tok = tg_tok[k];
      const float v = tg_exact[k];
      if (tok < vocab_size && text_token_allowed(tok, rp.allow_mask) && text_proxy_finite(v)) {
        if (v > best_v || (v == best_v && tok < best_tok)) {
          best_v = v;
          best_tok = tok;
        }
      }
    }
    ids_out[row] = (best_tok != UINT_MAX) ? best_tok : 1000u;
  }
}

template<class ScaleT>
inline void text_proxy_rescore_q8_impl(device const bfloat *x, device const uchar *codes,
                                       device const ScaleT *scales, device const uint *dv2v,
                                       device const float *cand_val, device const uint *cand_row,
                                       device const TextDraftRowParams *row_params, device uint *ids_out,
                                       device TextProxySampleDist *sample_dist, constant TextProxyRescoreParams &p,
                                       threadgroup bfloat (&x_tg)[WIDE_WIDTH], threadgroup float (&tg_val)[256],
                                       threadgroup uint (&tg_row)[256],
                                       threadgroup uint (&tg_tok)[TEXT_PROXY_TOP_CANDS],
                                       threadgroup float (&tg_exact)[TEXT_PROXY_TOP_CANDS],
                                       uint2 g, uint tid, uint lane, uint sg) {
  const uint row = g.y;
  if (row >= p.rows) return;
  for (uint i = tid; i < WIDE_WIDTH; i += 512u) x_tg[i] = x[ulong(row) * WIDE_WIDTH + i];
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, row_params[row].proxy.lane_id, tg_val, tg_row,
                          tg_tok, tg_exact, tid, lane, sg);
  threadgroup const uint4 *x_quads = reinterpret_cast<threadgroup const uint4 *>(x_tg);
  constexpr uint blocks = WIDE_WIDTH / 32u;
  for (uint pass = 0; pass < TEXT_PROXY_TOP_CANDS / 16u; ++pass) {
    const uint cand = pass * 16u + sg;
    const uint tok = tg_tok[cand];
    if (tok >= p.vocab_size) continue;
    device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(tok) * WIDE_WIDTH);
    device const ScaleT *s = scales + ulong(tok) * blocks;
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
  text_proxy_rescore_q8_impl(x, codes, scales, dv2v, cand_val, cand_row, row_params, ids_out, sample_dist, p, x_tg,
                             tg_val, tg_row, tg_tok, tg_exact, g, tid, lane, sg);
}

kernel void text_proxy_rescore_q8_f16(device const bfloat *x [[buffer(0)]],
                                      device const uchar *codes [[buffer(1)]],
                                      device const half *scales [[buffer(2)]],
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
  text_proxy_rescore_q8_impl(x, codes, scales, dv2v, cand_val, cand_row, row_params, ids_out, sample_dist, p, x_tg,
                             tg_val, tg_row, tg_tok, tg_exact, g, tid, lane, sg);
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
  text_proxy_select_top64(cand_val, cand_row, dv2v, row, p.n_cands, row_params[row].proxy.lane_id, tg_val, tg_row,
                          tg_tok, tg_exact, tid, lane, sg);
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
