#include "metal/abi/KernelABI.h"
#include "metal/abi/Steer.h"

namespace {

constant constexpr uint kSteerThreads = 256;
constant constexpr uint kSteerSimdgroups = kSteerThreads / 32;
// Cache up to 8192 hidden columns per token row in registers so norm
// preservation avoids a second global load or bf16 truncation.
constant constexpr uint kSteerRegCols = 32;

inline float threadgroup_sum(float value, threadgroup float *reductions,
                             uint tid, uint lane, uint sg) {
#pragma clang fp reassociate(off)
  const float reduced = simd_sum(value);
  if (lane == 0)
    reductions[sg] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < kSteerSimdgroups; ++i)
      total += reductions[i];
    reductions[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return reductions[0];
}

} // namespace

// In-place fp32 directional projection (with optional L2 norm preservation) on
// `p.rows` bf16 activation rows of width `p.hidden`.
kernel void steer_project(device bfloat *branch [[buffer(0)]],
                          device const float *q_rows [[buffer(1)]],
                          device const float *p_rows [[buffer(2)]],
                          device const float *scales [[buffer(3)]],
                          constant SteerProjectParams &p [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  if (row >= p.rows || p.rank == 0 || p.rank > SPLASH_MAXIMUM_STEER_RANK ||
      p.global_scale == 0.0f)
    return;

  threadgroup float reductions[kSteerSimdgroups];
  threadgroup float dot_coeffs[SPLASH_MAXIMUM_STEER_RANK];

  device bfloat *row_branch = branch + ulong(row) * p.hidden;
  device const float *q_base = q_rows + ulong(p.vector_offset);
  device const float *p_base = p_rows + ulong(p.vector_offset);
  device const float *s_base = scales + ulong(p.scale_offset);

  float y_reg[kSteerRegCols];
  float norm_y_sq = 0.0f;
  uint reg_count = 0;
  for (uint d = tid; d < p.hidden; d += kSteerThreads) {
    const float y = float(row_branch[d]);
    if (reg_count < kSteerRegCols)
      y_reg[reg_count++] = y;
    if (p.preserve_norm)
      norm_y_sq += y * y;
  }

  float norm_y = 0.0f;
  if (p.preserve_norm)
    norm_y = sqrt(threadgroup_sum(norm_y_sq, reductions, tid, lane, sg));

  // Step 1: c_k = dot(q_{l,k}, y) in fp32, premultiplied by scale_{l,k}.
  for (uint k0 = 0; k0 < p.rank; k0 += 8) {
    const uint active = min(8u, p.rank - k0);
    float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint idx = 0;
    for (uint d = tid; d < p.hidden; d += kSteerThreads) {
      const float y = idx < kSteerRegCols ? y_reg[idx] : float(row_branch[d]);
      ++idx;
      for (uint j = 0; j < active; ++j)
        dots[j] += q_base[ulong(k0 + j) * p.hidden + d] * y;
    }
    for (uint j = 0; j < active; ++j) {
      const float c = threadgroup_sum(dots[j], reductions, tid, lane, sg);
      if (tid == 0)
        dot_coeffs[k0 + j] = s_base[k0 + j] * c;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Step 2: y' = y - global_scale * sum_k (scale_{l,k} * c_k) * p_{l,k}.
  float norm_yp_sq = 0.0f;
  uint idx = 0;
  for (uint d = tid; d < p.hidden; d += kSteerThreads) {
    const float y = idx < kSteerRegCols ? y_reg[idx] : float(row_branch[d]);
    float delta = 0.0f;
    for (uint k = 0; k < p.rank; ++k)
      delta += dot_coeffs[k] * p_base[ulong(k) * p.hidden + d];
    const float y_prime = y - p.global_scale * delta;
    if (!p.preserve_norm) {
      row_branch[d] = bfloat(y_prime);
    } else {
      if (idx < kSteerRegCols)
        y_reg[idx] = y_prime;
      norm_yp_sq += y_prime * y_prime;
    }
    ++idx;
  }
  if (!p.preserve_norm)
    return;

  // Step 3: Optional L2 norm preservation: y' *= ||y||_2 / ||y'||_2 when ||y'||_2 > 1e-8.
  const float norm_yp_total = threadgroup_sum(norm_yp_sq, reductions, tid, lane, sg);
  if (tid == 0) {
    const float norm_yp = sqrt(norm_yp_total);
    reductions[0] = norm_yp > 1e-8f ? (norm_y / norm_yp) : 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rescale = reductions[0];

  idx = 0;
  for (uint d = tid; d < p.hidden; d += kSteerThreads) {
    float y_prime;
    if (idx < kSteerRegCols) {
      y_prime = y_reg[idx];
    } else {
      const float y = float(row_branch[d]);
      float delta = 0.0f;
      for (uint k = 0; k < p.rank; ++k)
        delta += dot_coeffs[k] * p_base[ulong(k) * p.hidden + d];
      y_prime = y - p.global_scale * delta;
    }
    row_branch[d] = bfloat(y_prime * rescale);
    ++idx;
  }
}

// In-place fp32 conditional activation steering (steer_v2 CAST, with optional
// steer_v1 projection) on `p.rows` bf16 activation rows of width `p.hidden`.
kernel void steer_cast(device bfloat *branch [[buffer(0)]],
                       device const float *gate_rows [[buffer(1)]],
                       device const float *add_rows [[buffer(2)]],
                       device const float *taus [[buffer(3)]],
                       device const float *caps [[buffer(4)]],
                       device const float *alphas [[buffer(5)]],
                       device const float *q_rows [[buffer(6)]],
                       device const float *p_rows [[buffer(7)]],
                       device const float *scales [[buffer(8)]],
                       constant SteerCastParams &p [[buffer(9)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  if (row >= p.rows || p.hidden == 0 ||
      p.project_rank > SPLASH_MAXIMUM_STEER_RANK ||
      p.cast_rank == 0 || p.cast_rank > SPLASH_MAXIMUM_STEER_RANK)
    return;

  threadgroup float reductions[kSteerSimdgroups];
  threadgroup float proj_coeffs[SPLASH_MAXIMUM_STEER_RANK];
  threadgroup float cast_coeffs[SPLASH_MAXIMUM_STEER_RANK];
  threadgroup uint tg_any_edit;

  device bfloat *row_branch = branch + ulong(row) * p.hidden;
  float y_reg[kSteerRegCols];
  float norm_y_sq = 0.0f;
  uint reg_count = 0;
  for (uint d = tid; d < p.hidden; d += kSteerThreads) {
    const float y = float(row_branch[d]);
    if (reg_count < kSteerRegCols)
      y_reg[reg_count++] = y;
    norm_y_sq += y * y;
  }
  const float norm_y = sqrt(threadgroup_sum(norm_y_sq, reductions, tid, lane, sg));

  if (tid == 0)
    tg_any_edit = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool apply_proj = p.project_rank > 0 && p.project_scale != 0.0f;
  if (apply_proj) {
    device const float *q_base = q_rows + ulong(p.project_vec_offset);
    device const float *s_base = scales + ulong(p.project_scale_offset);
    for (uint k0 = 0; k0 < p.project_rank; k0 += 8) {
      const uint active = min(8u, p.project_rank - k0);
      float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      uint idx = 0;
      for (uint d = tid; d < p.hidden; d += kSteerThreads) {
        const float y = idx < kSteerRegCols ? y_reg[idx] : float(row_branch[d]);
        ++idx;
        for (uint j = 0; j < active; ++j)
          dots[j] += q_base[ulong(k0 + j) * p.hidden + d] * y;
      }
      for (uint j = 0; j < active; ++j) {
        const float c = threadgroup_sum(dots[j], reductions, tid, lane, sg);
        if (tid == 0) {
          const float w = p.project_scale * s_base[k0 + j] * c;
          proj_coeffs[k0 + j] = w;
          if (w != 0.0f)
            tg_any_edit = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  const bool apply_cast = p.cast_scale != 0.0f;
  if (apply_cast) {
    device const float *g_base = gate_rows + ulong(p.cast_vec_offset);
    device const float *t_base = taus + ulong(p.cast_scalar_offset);
    device const float *c_base = caps + ulong(p.cast_scalar_offset);
    device const float *a_base = alphas + ulong(p.cast_scalar_offset);
    for (uint m0 = 0; m0 < p.cast_rank; m0 += 8) {
      const uint active = min(8u, p.cast_rank - m0);
      float gdots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      uint idx = 0;
      for (uint d = tid; d < p.hidden; d += kSteerThreads) {
        const float y = idx < kSteerRegCols ? y_reg[idx] : float(row_branch[d]);
        ++idx;
        for (uint j = 0; j < active; ++j)
          gdots[j] += g_base[ulong(m0 + j) * p.hidden + d] * y;
      }
      for (uint j = 0; j < active; ++j) {
        const float gsum = threadgroup_sum(gdots[j], reductions, tid, lane, sg);
        if (tid == 0) {
          const float al = p.cast_scale * a_base[m0 + j];
          const float cap = c_base[m0 + j];
          float coeff = 0.0f;
          if (al != 0.0f && cap > 0.0f) {
            const float cos_val = norm_y > 1e-8f ? (gsum / norm_y) : 0.0f;
            const float excess = cos_val - (t_base[m0 + j] + p.tau_shift);
            if (excess > 0.0f) {
              coeff = al * fmin(excess, cap);
              if (coeff != 0.0f)
                tg_any_edit = 1u;
            }
          }
          cast_coeffs[m0 + j] = coeff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Exact bit-for-bit no-op whenever neither projection nor CAST triggered.
  if (tg_any_edit == 0u)
    return;

  device const float *p_base = p_rows + ulong(p.project_vec_offset);
  device const float *v_base = add_rows + ulong(p.cast_vec_offset);
  float norm_yp_sq = 0.0f;
  uint idx = 0;
  for (uint d = tid; d < p.hidden; d += kSteerThreads) {
    const float y = idx < kSteerRegCols ? y_reg[idx] : float(row_branch[d]);
    float delta = 0.0f;
    if (apply_proj) {
      for (uint k = 0; k < p.project_rank; ++k)
        delta -= proj_coeffs[k] * p_base[ulong(k) * p.hidden + d];
    }
    if (apply_cast) {
      for (uint m = 0; m < p.cast_rank; ++m)
        delta += cast_coeffs[m] * v_base[ulong(m) * p.hidden + d];
    }
    const float y_prime = y + delta;
    if (!p.preserve_norm) {
      row_branch[d] = bfloat(y_prime);
    } else {
      if (idx < kSteerRegCols)
        y_reg[idx] = y_prime;
      norm_yp_sq += y_prime * y_prime;
    }
    ++idx;
  }
  if (!p.preserve_norm)
    return;

  const float norm_yp_total = threadgroup_sum(norm_yp_sq, reductions, tid, lane, sg);
  if (tid == 0) {
    const float norm_yp = sqrt(norm_yp_total);
    reductions[0] = norm_yp > 1e-8f ? (norm_y / norm_yp) : 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rescale = reductions[0];

  idx = 0;
  for (uint d = tid; d < p.hidden; d += kSteerThreads) {
    float y_prime;
    if (idx < kSteerRegCols) {
      y_prime = y_reg[idx];
    } else {
      const float y = float(row_branch[d]);
      float delta = 0.0f;
      if (apply_proj) {
        for (uint k = 0; k < p.project_rank; ++k)
          delta -= proj_coeffs[k] * p_base[ulong(k) * p.hidden + d];
      }
      if (apply_cast) {
        for (uint m = 0; m < p.cast_rank; ++m)
          delta += cast_coeffs[m] * v_base[ulong(m) * p.hidden + d];
      }
      y_prime = y + delta;
    }
    row_branch[d] = bfloat(y_prime * rescale);
    ++idx;
  }
}
