#include "metal/abi/LoopedQwen.h"
#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kReduceThreads = 256;

inline float threadgroup_sum(float value, uint tid, threadgroup float *scratch) {
  float s = simd_sum(value);
  if ((tid & 31u) == 0u) {
    scratch[tid >> 5] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (tid < 8u) {
    total = scratch[tid];
  }
  total = simd_sum(total);
  if (tid == 0u) {
    scratch[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float result = scratch[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return result;
}

} // namespace

// Computes WorkspaceEntry's normalized inputs and RMS-matched s_hat in one pass
// per row:
//   ns = rms_norm(s_prev, norm_s, norm_eps)
//   na = rms_norm(anchor, norm_a, norm_eps)
//   s_hat = ns * sqrt(mean(anchor^2) + match_eps) / sqrt(mean(ns^2) + match_eps)
//   concat[row, 0..H-1] = bf16(ns), concat[row, H..2H-1] = bf16(na)
//   s_hat_out[row, 0..H-1] = bf16(s_hat)
kernel void looped_rms_norm_concat_bf16(
    device const bfloat *anchor [[buffer(0)]],
    device const bfloat *s_prev [[buffer(1)]],
    device const float *norm_s [[buffer(2)]],
    device const float *norm_a [[buffer(3)]],
    device bfloat *s_hat_out [[buffer(4)]],
    device bfloat *concat_out [[buffer(5)]],
    constant LoopedWorkspacePrepParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  threadgroup float scratch[8];

  const ulong base = ulong(row) * p.hidden;
  const ulong cat_base = ulong(row) * (ulong(p.hidden) * 2ul);

  float sum_a2 = 0.0f;
  float sum_s2 = 0.0f;
  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float av = float(anchor[base + c]);
    const float sv = float(s_prev[base + c]);
    sum_a2 += av * av;
    sum_s2 += sv * sv;
  }
  const float mean_a2 = threadgroup_sum(sum_a2, tid, scratch) / float(p.hidden);
  const float mean_s2 = threadgroup_sum(sum_s2, tid, scratch) / float(p.hidden);
  const float inv_rms_a = rsqrt(mean_a2 + p.norm_eps);
  const float inv_rms_s = rsqrt(mean_s2 + p.norm_eps);
  const float ref_rms = sqrt(mean_a2 + p.match_eps);

  float sum_ns2 = 0.0f;
  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float sv = float(s_prev[base + c]);
    const float ns = sv * inv_rms_s * norm_s[c];
    sum_ns2 += ns * ns;
  }
  const float mean_ns2 = threadgroup_sum(sum_ns2, tid, scratch) / float(p.hidden);
  const float match_scale = ref_rms * rsqrt(mean_ns2 + p.match_eps);

  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float av = float(anchor[base + c]);
    const float sv = float(s_prev[base + c]);
    const float ns = sv * inv_rms_s * norm_s[c];
    const float na = av * inv_rms_a * norm_a[c];
    s_hat_out[base + c] = bfloat(ns * match_scale);
    concat_out[cat_base + c] = bfloat(ns);
    concat_out[cat_base + p.hidden + c] = bfloat(na);
  }
}

// out = bf16(anchor + gs_eff * (s_hat - anchor) + gm_eff * delta)
kernel void looped_workspace_entry_combine_bf16(
    device const bfloat *anchor [[buffer(0)]],
    device const bfloat *s_hat [[buffer(1)]],
    device const bfloat *delta [[buffer(2)]],
    device const float *gs_eff [[buffer(3)]],
    device const float *gm_eff [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant LoopedCombineParams &p [[buffer(6)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.hidden;
  if (ulong(index) >= total) return;
  const uint col = index % p.hidden;
  const float af = float(anchor[index]);
  const float sh = float(s_hat[index]);
  const float d = float(delta[index]);
  out[index] = bfloat(af + gs_eff[col] * (sh - af) + gm_eff[col] * d);
}

// out = bf16(x * one_plus_dk + g_eff * delta)
kernel void looped_cross_pass_combine_bf16(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const float *one_plus_dk [[buffer(2)]],
    device const float *g_eff [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant LoopedCombineParams &p [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.hidden;
  if (ulong(index) >= total) return;
  const uint col = index % p.hidden;
  const float xf = float(x[index]);
  const float d = float(delta[index]);
  out[index] = bfloat(xf * one_plus_dk[col] + g_eff[col] * d);
}

// dst[row, dst_offset + col] = bf16(float(dst[row, dst_offset + col]) + float(delta[row, col]))
kernel void looped_add_slice_bf16(
    device const bfloat *delta [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant LoopedAddSliceParams &p [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.width;
  if (ulong(index) >= total) return;
  const uint row = index / p.width;
  const uint col = index % p.width;
  const ulong dst_idx = ulong(row) * p.dst_stride + p.dst_offset + col;
  dst[dst_idx] = bfloat(float(dst[dst_idx]) + float(delta[index]));
}

// Fused LoRA B projection + in-place slice add:
//   dst[row, dst_offset + col] += sum_{k=0..rank-1} low[row, k] * b_eff[col, k]
// Eliminates the intermediate delta buffer write/read and merges two dispatches
// into one. For small rank (e.g. 16), one thread per (row, col) is memory-bound
// and stays entirely in registers.
kernel void looped_lora_b_add_bf16(
    device const bfloat *low [[buffer(0)]],
    device const bfloat *b_eff [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant LoopedLoraBAddParams &p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.out_width;
  if (ulong(index) >= total) return;
  const uint row = index / p.out_width;
  const uint col = index % p.out_width;
  device const bfloat *low_row = low + ulong(row) * p.rank;
  device const bfloat *b_row = b_eff + ulong(col) * p.rank;
  float acc = 0.0f;
  for (uint k = 0u; k < p.rank; ++k) {
    acc = fma(float(low_row[k]), float(b_row[k]), acc);
  }
  const ulong dst_idx = ulong(row) * p.dst_stride + p.dst_offset + col;
  dst[dst_idx] = bfloat(float(dst[dst_idx]) + acc);
}

// out[i] = bf16(silu(float(gate[i])) * float(up[i]))
kernel void looped_swiglu_bf16(
    device const bfloat *gate [[buffer(0)]],
    device const bfloat *up [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant LoopedSwiGluParams &p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= p.count) return;
  const float g = float(gate[index]);
  const float u = float(up[index]);
  const float silu_g = g / (1.0f + exp(-g));
  out[index] = bfloat(silu_g * u);
}

// LoopCD-Hidden contrastive exit:
//   h_cd = m_final + omega * (m_final - m_ref)
//   if rms_match: h_cd *= sqrt(mean(m_final^2) + 1e-6) / sqrt(mean(h_cd^2) + 1e-6)
kernel void looped_cd_hidden_bf16(
    device const bfloat *m_final [[buffer(0)]],
    device const bfloat *m_ref [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant LoopedCdParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  threadgroup float scratch[8];

  const ulong base = ulong(row) * p.hidden;
  float scale = 1.0f;
  if (p.rms_match != 0u) {
    float sum_f2 = 0.0f;
    float sum_cd2 = 0.0f;
    for (uint c = tid; c < p.hidden; c += kReduceThreads) {
      const float mf = float(m_final[base + c]);
      const float rf = float(m_ref[base + c]);
      const float cd = mf + p.omega * (mf - rf);
      sum_f2 += mf * mf;
      sum_cd2 += cd * cd;
    }
    const float mean_f2 = threadgroup_sum(sum_f2, tid, scratch) / float(p.hidden);
    const float mean_cd2 = threadgroup_sum(sum_cd2, tid, scratch) / float(p.hidden);
    scale = sqrt(mean_f2 + 1e-6f) * rsqrt(mean_cd2 + 1e-6f);
  }

  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float mf = float(m_final[base + c]);
    const float rf = float(m_ref[base + c]);
    const float cd = (mf + p.omega * (mf - rf)) * scale;
    out[base + c] = bfloat(cd);
  }
}

// 4-stream Hyper-Connection WorkspaceEntry prep (FP32 streams -> FP32 s_hat + BF16 [ns, na]):
// Each threadgroup processes one (row, stream) slice of width p.hidden (e.g. 2560).
kernel void looped_hc_rms_norm_concat_f32(
    device const float *anchor [[buffer(0)]],
    device const float *s_prev [[buffer(1)]],
    device const float *norm_s [[buffer(2)]],
    device const float *norm_a [[buffer(3)]],
    device float *s_hat_out [[buffer(4)]],
    device bfloat *concat_out [[buffer(5)]],
    constant LoopedHcNormParams &p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg_id / p.hc_count;
  const uint stream = tg_id % p.hc_count;
  if (row >= p.rows) return;
  threadgroup float scratch[8];

  const uint stream_width = p.hc_count * p.hidden;
  const uint stream_offset = stream * p.hidden;
  const ulong row_base = ulong(row) * stream_width + stream_offset;
  const ulong cat_base = ulong(row) * (ulong(stream_width) * 2ul);

  float sum_a2 = 0.0f;
  float sum_s2 = 0.0f;
  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float av = anchor[row_base + c];
    const float sv = s_prev[row_base + c];
    sum_a2 += av * av;
    sum_s2 += sv * sv;
  }
  const float mean_a2 = threadgroup_sum(sum_a2, tid, scratch) / float(p.hidden);
  const float mean_s2 = threadgroup_sum(sum_s2, tid, scratch) / float(p.hidden);
  const float inv_rms_a = rsqrt(mean_a2 + p.eps);
  const float inv_rms_s = rsqrt(mean_s2 + p.eps);
  const float rms_a = sqrt(mean_a2 + p.eps);

  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float av = anchor[row_base + c];
    const float sv = s_prev[row_base + c];
    const float ns = sv * inv_rms_s * norm_s[stream_offset + c];
    const float na = av * inv_rms_a * norm_a[stream_offset + c];
    s_hat_out[row_base + c] = ns * rms_a;
    concat_out[cat_base + stream_offset + c] = bfloat(ns);
    concat_out[cat_base + stream_width + stream_offset + c] = bfloat(na);
  }
}

// FP32 WorkspaceEntry combine for 4-stream HC:
//   out = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta
kernel void looped_hc_workspace_entry_combine_f32(
    device const float *anchor [[buffer(0)]],
    device const float *s_hat [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device const float *gs_eff [[buffer(3)]],
    device const float *gm_eff [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant LoopedCombineParams &p [[buffer(6)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.hidden;
  if (ulong(index) >= total) return;
  const uint col = index % p.hidden;
  const float af = anchor[index];
  out[index] = af + gs_eff[col] * (s_hat[index] - af) + gm_eff[col] * delta[index];
}

// 4-stream GroupedRMSNorm (FP32 -> BF16) for HCCrossPassMixer:
kernel void looped_hc_rms_norm_f32_to_bf16(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant LoopedHcNormParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg_id / p.hc_count;
  const uint stream = tg_id % p.hc_count;
  if (row >= p.rows) return;
  threadgroup float scratch[8];

  const uint stream_width = p.hc_count * p.hidden;
  const uint stream_offset = stream * p.hidden;
  const ulong row_base = ulong(row) * stream_width + stream_offset;

  float sum2 = 0.0f;
  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float v = input[row_base + c];
    sum2 += v * v;
  }
  const float inv_rms = rsqrt(threadgroup_sum(sum2, tid, scratch) / float(p.hidden) + p.eps);
  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    out[row_base + c] = bfloat(input[row_base + c] * inv_rms * weight[stream_offset + c]);
  }
}

// FP32 CrossPassMixer combine for 4-stream HC:
//   out = x * one_plus_dk + g_eff * delta
kernel void looped_hc_cross_pass_combine_f32(
    device const float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *one_plus_dk [[buffer(2)]],
    device const float *g_eff [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LoopedCombineParams &p [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.hidden;
  if (ulong(index) >= total) return;
  const uint col = index % p.hidden;
  out[index] = x[index] * one_plus_dk[col] + g_eff[col] * delta[index];
}

// FP32 Global ratio-preserving LoopCD-Hidden for 4-stream HC:
kernel void looped_hc_cd_hidden_f32(
    device const float *m_final [[buffer(0)]],
    device const float *m_ref [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant LoopedCdParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  threadgroup float scratch[8];

  const ulong base = ulong(row) * p.hidden;
  float scale = 1.0f;
  if (p.rms_match != 0u) {
    float sum_f2 = 0.0f;
    float sum_cd2 = 0.0f;
    for (uint c = tid; c < p.hidden; c += kReduceThreads) {
      const float mf = m_final[base + c];
      const float rf = m_ref[base + c];
      const float cd = mf + p.omega * (mf - rf);
      sum_f2 += mf * mf;
      sum_cd2 += cd * cd;
    }
    const float mean_f2 = threadgroup_sum(sum_f2, tid, scratch) / float(p.hidden);
    const float mean_cd2 = threadgroup_sum(sum_cd2, tid, scratch) / float(p.hidden);
    scale = sqrt(mean_f2 + 1e-6f) * rsqrt(mean_cd2 + 1e-6f);
  }

  for (uint c = tid; c < p.hidden; c += kReduceThreads) {
    const float mf = m_final[base + c];
    const float rf = m_ref[base + c];
    out[base + c] = (mf + p.omega * (mf - rf)) * scale;
  }
}

// Fused LoRA B projection + in-place FP32 slice add (e.g. MoE router scores):
kernel void looped_lora_b_add_f32(
    device const bfloat *low [[buffer(0)]],
    device const bfloat *b_eff [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant LoopedLoraBAddParams &p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.out_width;
  if (ulong(index) >= total) return;
  const uint row = index / p.out_width;
  const uint col = index % p.out_width;
  device const bfloat *low_row = low + ulong(row) * p.rank;
  device const bfloat *b_row = b_eff + ulong(col) * p.rank;
  float acc = 0.0f;
  for (uint k = 0u; k < p.rank; ++k) {
    acc = fma(float(low_row[k]), float(b_row[k]), acc);
  }
  const ulong dst_idx = ulong(row) * p.dst_stride + p.dst_offset + col;
  dst[dst_idx] += acc;
}

// Extracts the shared expert's routing weight per row and zeros it in routing_weights
// so the stock MoE combine only accumulates routed experts while the looped shared
// expert path adds its LoRA-modified output scaled by shared_gate_out[row].
kernel void looped_moe_extract_shared_gate_f32(
    device float *routing_weights [[buffer(0)]],
    device float *shared_gate_out [[buffer(1)]],
    constant LoopedExtractGateParams &p [[buffer(2)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  const ulong idx = ulong(row) * p.routes_per_row + p.shared_slot;
  shared_gate_out[row] = routing_weights[idx];
  routing_weights[idx] = 0.0f;
}

// dst[row, col] = bf16(float(dst[row, col]) + scale[row] * float(src[row, col]))
kernel void looped_scaled_add_bf16(
    device const bfloat *src [[buffer(0)]],
    device const float *scale [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant LoopedScaledAddParams &p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.width;
  if (ulong(index) >= total) return;
  const uint row = index / p.width;
  dst[index] = bfloat(float(dst[index]) + scale[row] * float(src[index]));
}
