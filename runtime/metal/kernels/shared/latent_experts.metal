#include "metal/abi/LatentExperts.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float text_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// High-bandwidth BF16 projection for decode/verify rows 1..4: each simdgroup
// evaluates 2 output columns simultaneously so input vectors x[0..Rows-1] are
// loaded once from L1 and reused in registers across both columns (455-498 GB/s).
template<uint Rows>
inline void text_project_dual(device const bfloat *x, device const bfloat *weight, device bfloat *y,
                              constant TextProjectionParams &p, uint group, uint lane, uint sg) {
  const uint col0 = (group * 4u + sg) * 2u;
  if (col0 >= p.outputs) return;
  const bool has1 = (col0 + 1u) < p.outputs;
  const uint chunks = p.inputs / 8u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x);
  device const uint4 *w0 = reinterpret_cast<device const uint4 *>(weight + ulong(col0) * p.inputs);
  device const uint4 *w1 = has1 ? reinterpret_cast<device const uint4 *>(weight + ulong(col0 + 1u) * p.inputs) : w0;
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
    if (!lane) { y[col0] = bfloat(sa); if (has1) y[col0 + 1u] = bfloat(sb); }
  }
  if constexpr (Rows > 1u) {
    const float sa = simd_sum(a1), sb = simd_sum(b1);
    if (!lane) { y[p.outputs + col0] = bfloat(sa); if (has1) y[p.outputs + col0 + 1u] = bfloat(sb); }
  }
  if constexpr (Rows > 2u) {
    const float sa = simd_sum(a2), sb = simd_sum(b2);
    if (!lane) { y[2u * p.outputs + col0] = bfloat(sa); if (has1) y[2u * p.outputs + col0 + 1u] = bfloat(sb); }
  }
  if constexpr (Rows > 3u) {
    const float sa = simd_sum(a3), sb = simd_sum(b3);
    if (!lane) { y[3u * p.outputs + col0] = bfloat(sa); if (has1) y[3u * p.outputs + col0 + 1u] = bfloat(sb); }
  }
}

#define TEXT_PROJECT_DUAL(name, R) \
kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]], \
                 device bfloat *y [[buffer(2)]], constant TextProjectionParams &p [[buffer(3)]], \
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { text_project_dual<R>(x, weight, y, p, g, lane, sg); }
TEXT_PROJECT_DUAL(text_project_bf16_r1, 1)
TEXT_PROJECT_DUAL(text_project_bf16_r2, 2)
TEXT_PROJECT_DUAL(text_project_bf16_r3, 3)
TEXT_PROJECT_DUAL(text_project_bf16_r4, 4)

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
  auto update_row = [&](uint r, float val, uint column) {
    if (!lane) {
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
    if (!text_token_allowed(column, p.allow_mask)) continue;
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

// Draft-only symmetric Q4_0 shadow LM head (32-element blocks, signed offset +8,
// bfloat16 block scale): 3.7x smaller than BF16 for MTP draft proposals while
// target verification remains exact BF16. Supports both greedy argmax and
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
  for (uint k = 0; k < 8; ++k) {
    const uint column = group * 64 + k * 8 + sg;
    if (column >= p.outputs) break;
    const bool allowed = text_token_allowed(column, p.allow_mask);
    if (!allowed && !p.write_logits) continue;
    device const uint4 *w_blocks = reinterpret_cast<device const uint4 *>(codes + ulong(column) * (p.inputs / 2));
    device const bfloat *s_blocks = scales + ulong(column) * blocks;
    float acc = 0.0f;
    for (uint j = lane; j < blocks; j += 32) {
      const uint4 wq = w_blocks[j];
      const float sc = float(s_blocks[j]);
      float block_dot = 0.0f;
#pragma unroll
      for (uint q = 0; q < 4; ++q) {
        const uint bits = wq[q];
        const uint4 xv = x_quads[j * 4 + q];
        const float4 wa = float4(int(bits & 15u) - 8, int((bits >> 4) & 15u) - 8,
                                 int((bits >> 8) & 15u) - 8, int((bits >> 12) & 15u) - 8);
        const float4 wb = float4(int((bits >> 16) & 15u) - 8, int((bits >> 20) & 15u) - 8,
                                 int((bits >> 24) & 15u) - 8, int((bits >> 28) & 15u) - 8);
        block_dot += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
      }
      acc += block_dot * sc;
    }
    const float val = simd_sum(acc);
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
// Keeps per-row bests in threadgroup memory and reads row_params from cache only
// on lane 0 so the inner Q4 dot loop uses minimal registers with zero spill.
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
  for (uint k = 0; k < 8u; ++k) {
    const uint column = group * 64u + k * 8u + sg;
    if (column >= p.outputs) break;
    if (!any_write && !text_token_allowed(column, any_allow)) continue;
    device const uint4 *w_blocks = reinterpret_cast<device const uint4 *>(codes + ulong(column) * (p.inputs / 2u));
    device const bfloat *s_blocks = scales + ulong(column) * blocks;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint j = lane; j < blocks; j += 32u) {
      const uint4 wq = w_blocks[j];
      const float sc = float(s_blocks[j]);
#pragma unroll
      for (uint q = 0; q < 4u; ++q) {
        const uint bits = wq[q];
        const float4 wa = float4(int(bits & 15u) - 8, int((bits >> 4) & 15u) - 8,
                                 int((bits >> 8) & 15u) - 8, int((bits >> 12) & 15u) - 8) * sc;
        const float4 wb = float4(int((bits >> 16) & 15u) - 8, int((bits >> 20) & 15u) - 8,
                                 int((bits >> 24) & 15u) - 8, int((bits >> 28) & 15u) - 8) * sc;
        const uint idx = j * 4u + q;
        { const uint4 xv = x_quads[idx]; a0 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 1u) { const uint4 xv = x_quads[row_quads + idx]; a1 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 2u) { const uint4 xv = x_quads[2u * row_quads + idx]; a2 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 3u) { const uint4 xv = x_quads[3u * row_quads + idx]; a3 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 4u) { const uint4 xv = x_quads[4u * row_quads + idx]; a4 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 5u) { const uint4 xv = x_quads[5u * row_quads + idx]; a5 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 6u) { const uint4 xv = x_quads[6u * row_quads + idx]; a6 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
        if (live > 7u) { const uint4 xv = x_quads[7u * row_quads + idx]; a7 += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb); }
      }
    }
    const float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    for (uint r = 0; r < live; ++r) {
      const float val = simd_sum(vals[r]);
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

inline float clamped_square(float x) {
  const float value = 16.0f * tanh(max(0.0f, x) / 16.0f);
  return value * value;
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

// Dual-column MXFP4 GEMV for single-row decode: each simdgroup evaluates 2 output
// columns simultaneously, reusing x in registers with branchless signed E2M1 LUT (~500 GB/s).
template<bool Up>
inline void latent_project(device const bfloat *x, device const uchar *packed, device const uchar *scales,
                           device const uint *route, device bfloat *out, uint2 group, uint lane, uint sg) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint chunks = inputs / 8u;
  const uint col0 = (group.x * 8u + sg) * 2u;
  const ulong row0 = ulong(route[group.y]) * outputs + col0;
  const ulong input = ulong(Up ? group.y / LATENT_ROUTES : group.y) * inputs;
  device const uint *w0 = reinterpret_cast<device const uint *>(packed + row0 * (inputs / 2));
  device const uint *w1 = reinterpret_cast<device const uint *>(packed + (row0 + 1u) * (inputs / 2));
  device const uchar *s0 = scales + row0 * (inputs / 32);
  device const uchar *s1 = scales + (row0 + 1u) * (inputs / 32);
  device const uint4 *x_quads = reinterpret_cast<device const uint4 *>(x + input);
  float a0 = 0.0f, b0 = 0.0f;
  for (uint j = lane; j < chunks; j += 32u) {
    const uint bits0 = w0[j], bits1 = w1[j];
    const float sc0 = as_type<float>(uint(s0[j >> 2]) << 23);
    const float sc1 = as_type<float>(uint(s1[j >> 2]) << 23);
    const uint4 xv = x_quads[j];
    const float4 xa = float4(as_type<bfloat4>(xv.xy));
    const float4 xb = float4(as_type<bfloat4>(xv.zw));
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
  latent_project<up>(x, weight, scale, route, y, g, lane, sg); }
LATENT_PROJECT(latent_expand, true)
LATENT_PROJECT(latent_contract, false)

// Deduplicated dual-column MXFP4 GEMV for multi-row decode (2..127 rows, e.g. MTP verify):
// loads each unique expert's weights once across up to 4 matching routes using scalar
// accumulators (zero stack spill, zero threadgroup memory).
template<bool Up, uint Live>
inline void latent_dedup_impl(device const bfloat *x, device const uchar *packed, device const uchar *scales,
                              device const uint *grouped_routes, uint expert, uint start, uint col0,
                              device bfloat *out, uint lane) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint chunks = inputs / 8u;
  const uint r0 = grouped_routes[start + 0u];
  const uint r1 = Live > 1u ? grouped_routes[start + 1u] : r0;
  const uint r2 = Live > 2u ? grouped_routes[start + 2u] : r0;
  const uint r3 = Live > 3u ? grouped_routes[start + 3u] : r0;
  const ulong row0 = ulong(expert) * outputs + col0;
  device const uint *w0 = reinterpret_cast<device const uint *>(packed + row0 * (inputs / 2));
  device const uint *w1 = reinterpret_cast<device const uint *>(packed + (row0 + 1u) * (inputs / 2));
  device const uchar *s0 = scales + row0 * (inputs / 32);
  device const uchar *s1 = scales + (row0 + 1u) * (inputs / 32);
  device const uint4 *x0 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r0 / LATENT_ROUTES : r0) * inputs);
  device const uint4 *x1 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r1 / LATENT_ROUTES : r1) * inputs);
  device const uint4 *x2 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r2 / LATENT_ROUTES : r2) * inputs);
  device const uint4 *x3 = reinterpret_cast<device const uint4 *>(x + ulong(Up ? r3 / LATENT_ROUTES : r3) * inputs);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint j = lane; j < chunks; j += 32u) {
    const uint bits0 = w0[j], bits1 = w1[j];
    const float sc0 = as_type<float>(uint(s0[j >> 2]) << 23);
    const float sc1 = as_type<float>(uint(s1[j >> 2]) << 23);
    const float4 w0a = float4(e2m1_signed[bits0 & 15u], e2m1_signed[(bits0 >> 4) & 15u],
                              e2m1_signed[(bits0 >> 8) & 15u], e2m1_signed[(bits0 >> 12) & 15u]);
    const float4 w0b = float4(e2m1_signed[(bits0 >> 16) & 15u], e2m1_signed[(bits0 >> 20) & 15u],
                              e2m1_signed[(bits0 >> 24) & 15u], e2m1_signed[(bits0 >> 28) & 15u]);
    const float4 w1a = float4(e2m1_signed[bits1 & 15u], e2m1_signed[(bits1 >> 4) & 15u],
                              e2m1_signed[(bits1 >> 8) & 15u], e2m1_signed[(bits1 >> 12) & 15u]);
    const float4 w1b = float4(e2m1_signed[(bits1 >> 16) & 15u], e2m1_signed[(bits1 >> 20) & 15u],
                              e2m1_signed[(bits1 >> 24) & 15u], e2m1_signed[(bits1 >> 28) & 15u]);
    {
      const uint4 xv = x0[j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
      a0 += sc0 * (dot(xa, w0a) + dot(xb, w0b));
      b0 += sc1 * (dot(xa, w1a) + dot(xb, w1b));
    }
    if constexpr (Live > 1u) {
      const uint4 xv = x1[j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
      a1 += sc0 * (dot(xa, w0a) + dot(xb, w0b));
      b1 += sc1 * (dot(xa, w1a) + dot(xb, w1b));
    }
    if constexpr (Live > 2u) {
      const uint4 xv = x2[j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
      a2 += sc0 * (dot(xa, w0a) + dot(xb, w0b));
      b2 += sc1 * (dot(xa, w1a) + dot(xb, w1b));
    }
    if constexpr (Live > 3u) {
      const uint4 xv = x3[j];
      const float4 xa = float4(as_type<bfloat4>(xv.xy)), xb = float4(as_type<bfloat4>(xv.zw));
      a3 += sc0 * (dot(xa, w0a) + dot(xb, w0b));
      b3 += sc1 * (dot(xa, w1a) + dot(xb, w1b));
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
  if (g.y >= tile_descs[0].x) return; \
  const uint4 desc = tile_descs[1 + g.y]; \
  const uint col0 = (g.x * 8u + sg) * 2u; \
  if (desc.z == 1u) latent_dedup_impl<up, 1>(x, weight, scale, grouped_routes, desc.x, desc.y, col0, y, lane); \
  else if (desc.z == 2u) latent_dedup_impl<up, 2>(x, weight, scale, grouped_routes, desc.x, desc.y, col0, y, lane); \
  else if (desc.z == 3u) latent_dedup_impl<up, 3>(x, weight, scale, grouped_routes, desc.x, desc.y, col0, y, lane); \
  else latent_dedup_impl<up, 4>(x, weight, scale, grouped_routes, desc.x, desc.y, col0, y, lane); \
}
LATENT_DEDUP(latent_expand_dedup, true)
LATENT_DEDUP(latent_contract_dedup, false)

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

// Group routes contiguously by expert with tile descriptors (expert, start, count).
// params.x = route count, params.y = max rows per tile (4 for decode dedup, 64 for prefill batch).
constant uint kExpertColumns = 64;
constant uint kExpertK = 64;
constant uint kExpertThreads = 128;

kernel void latent_group(device const uint *routes [[buffer(0)]], device uint *grouped_routes [[buffer(1)]],
                         device uint4 *tile_descs [[buffer(2)]], constant uint2 &params [[buffer(3)]],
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
    tile_descs[0] = uint4(total_tiles, count, 0u, 0u);
  }
  for (uint b = 0; b < blocks; ++b) {
    const uint s = row_start + b * max_rows;
    const uint n = min(max_rows, matches - b * max_rows);
    tile_descs[1 + tile_start + b] = uint4(tid, s, n, 0u);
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

// Adaptive M in {8, 16, 32, 48, 64} x N=64 x K=64 MXFP4 prefill tile:
// 8 KiB single-buffered BF16 weight stage (3 TGs/core), direct device A tensor
// (zero A staging), software-pipelined DRAM prefetch, noinline per M to avoid
// register-file inflation across tile heights.
template<bool Up, ushort M>
__attribute__((noinline)) void latent_batch_m(device bfloat *rows_x, device const uchar *packed,
                                              device const uchar *scales, device const uint *grouped_routes,
                                              uint expert, uint col0, uint start, uint row_count,
                                              threadgroup bfloat *w_stage, threadgroup uint *tile_routes,
                                              uint tid, device bfloat *out) {
  constexpr uint inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr ushort N = kExpertColumns, K = kExpertK;
  auto a = tensor(rows_x, dextents<int, 2>{int(inputs), int(M)}, array<int, 2>{1, int(inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(w_stage, dextents<int, 2>{int(K), int(N)}, array<int, 2>{1, int(K)});
  auto b = bt.template slice<K, N>(0, 0);
  constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, true, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<kExpertThreads / 32>> operation;
  auto accum = operation.template get_destination_cooperative_tensor<decltype(a.template slice<K, M>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;

  const uint col_local = tid >> 1;
  const uint half_k = tid & 1u;
  const ulong row_base = (ulong(expert) * outputs + col0 + col_local) * inputs;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(w_stage + col_local * K + half_k * 32u);
  constexpr uint steps = inputs / K;

  ulong base = row_base + half_k * 32u;
  uint4 words = *reinterpret_cast<device const uint4 *>(packed + base / 2);
  uchar sc_byte = scales[base / 32];

  for (uint s = 0; s < steps; ++s) {
    const float scale = as_type<float>(uint(sc_byte) << 23);
#pragma unroll
    for (uint q = 0; q < 4u; ++q) {
      dst[q * 2 + 0] = decode_mxfp4_4(words[q], scale);
      dst[q * 2 + 1] = decode_mxfp4_4(words[q] >> 16, scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) {
      const ulong nbase = row_base + (s + 1u) * K + half_k * 32u;
      words = *reinterpret_cast<device const uint4 *>(packed + nbase / 2);
      sc_byte = scales[nbase / 32];
    }
    auto as = a.template slice<K, M>(int(s * K), 0);
    operation.run(as, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (!Up) {
    if (tid < row_count) tile_routes[tid] = grouped_routes[start + tid];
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
      out[ulong(tile_routes[r]) * outputs + col] = value;
    }
  }
}

#define LATENT_BATCH(name, up) \
kernel void name(device bfloat *x [[buffer(0)]], device const uchar *weight [[buffer(1)]], \
                 device const uchar *scale [[buffer(2)]], device const uint *grouped_routes [[buffer(3)]], \
                 device const uint4 *tile_descs [[buffer(4)]], device bfloat *y [[buffer(5)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  alignas(16) threadgroup bfloat w_stage[kExpertColumns * kExpertK]; \
  threadgroup uint tile_routes[up ? 1 : 64]; \
  if (g.y >= tile_descs[0].x) return; \
  const uint4 desc = tile_descs[1 + g.y]; \
  constexpr uint inputs = up ? LATENT_WIDTH : LATENT_HIDDEN; \
  device bfloat *rx = x + ulong(desc.y) * inputs; \
  const uint col0 = g.x * kExpertColumns; \
  if (desc.z <= 8u)       latent_batch_m<up, 8>(rx, weight, scale, grouped_routes, desc.x, col0, desc.y, desc.z, w_stage, tile_routes, tid, y); \
  else if (desc.z <= 16u) latent_batch_m<up, 16>(rx, weight, scale, grouped_routes, desc.x, col0, desc.y, desc.z, w_stage, tile_routes, tid, y); \
  else if (desc.z <= 32u) latent_batch_m<up, 32>(rx, weight, scale, grouped_routes, desc.x, col0, desc.y, desc.z, w_stage, tile_routes, tid, y); \
  else if (desc.z <= 48u) latent_batch_m<up, 48>(rx, weight, scale, grouped_routes, desc.x, col0, desc.y, desc.z, w_stage, tile_routes, tid, y); \
  else                    latent_batch_m<up, 64>(rx, weight, scale, grouped_routes, desc.x, col0, desc.y, desc.z, w_stage, tile_routes, tid, y); \
}
LATENT_BATCH(latent_expand_batch, true)
LATENT_BATCH(latent_contract_batch, false)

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
