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
