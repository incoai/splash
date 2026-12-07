#pragma once

// Parameter layout shared by ops::Steer and kernels/shared/steer_project.metal.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Upper bound on projection rank K held in threadgroup memory per dispatch.
#define SPLASH_MAXIMUM_STEER_RANK 512u

// In-place directional steering on `rows` rows of `hidden` bf16 activations
// accumulated in fp32 (ops::Steer):
//   c_k = dot(q_rows[vector_offset + k * hidden], y)
//   y' = y - global_scale * sum_k (scales[scale_offset + k] * c_k) * p_rows[vector_offset + k * hidden]
//   if (preserve_norm && ||y'||_2 > 1e-8) y' *= ||y||_2 / ||y'||_2
struct SteerProjectParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t rank;
  uint32_t vector_offset;
  uint32_t scale_offset;
  float global_scale;
  uint32_t preserve_norm;
  uint32_t reserved;
};

static_assert(sizeof(SteerProjectParams) == 32,
              "Steer project parameters are 32 bytes on both sides");

// In-place conditional activation steering (steer_v2 CAST, with optional
// steer_v1 projection in the same file) on `rows` rows of `hidden` bf16
// activations accumulated in fp32:
//   proj_k = project_scale * scales[project_scale_offset + k] * dot(q_k, y)
//   cos_m = (||y||_2 > 1e-8) ? dot(gate_m, y) / ||y||_2 : 0
//   excess_m = cos_m - (taus[cast_scalar_offset + m] + tau_shift)
//   coeff_m = (excess_m > 0 && eff_alpha_m != 0 && cap_m > 0)
//               ? (eff_alpha_m * min(excess_m, cap_m)) : 0
//   Leaves activations bit-for-bit untouched whenever no component fires.
struct SteerCastParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t project_rank;
  uint32_t cast_rank;
  uint32_t project_vec_offset;
  uint32_t project_scale_offset;
  uint32_t cast_vec_offset;
  uint32_t cast_scalar_offset;
  float project_scale;
  float cast_scale;
  float tau_shift;
  uint32_t preserve_norm;
};

static_assert(sizeof(SteerCastParams) == 48,
              "Steer cast parameters are 48 bytes on both sides");
