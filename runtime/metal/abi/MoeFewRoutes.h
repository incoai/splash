#pragma once

// A decode step's routing of a few live rows (ops::MoE::addFewRoutes), shared by host dispatch code and Metal kernels
// (kernels/shared/moe_few_routes.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif
#include "metal/abi/MoE.h"

// What the kernels are compiled for: DeepSeek-V4.1-Flash's router of 384 experts over 5120 inputs, at most
// MOE_FEW_TOP_K routed experts a row, and a step of at most MOE_FEW_ROWS rows. A score's inputs run in MOE_FEW_PARTS
// parts, whose sums are added in part order, as gguf_float_bf16_f32's eight simdgroups each take one.
#define MOE_FEW_INPUTS 5120u
#define MOE_FEW_EXPERTS 384u
#define MOE_FEW_TOP_K 8u
#define MOE_FEW_ROWS 8u
#define MOE_FEW_PARTS 8u
// The columns of the router a simdgroup sums, one tile of its 8x8 products.
#define MOE_FEW_COLUMNS 8u

// The grouping's parameters, group.rows the step's rows, of which the first `live` alone may lie in a lane's rows: the
// others route the shared expert and nothing else. scale is the routing weights' (MoeBiasedRouteParams).
struct MoeFewRoutesParams {
  struct MoeGroupParams group;
  uint32_t live;
  float scale;
};

static_assert(sizeof(MoeFewRoutesParams) == 48,
              "MoE parameters of a few rows' routes are 48 bytes on both sides");

// The fp32 values of the parts' sums, [part][live row][expert].
inline uint32_t moe_few_partials(uint32_t live) {
  return MOE_FEW_PARTS * live * MOE_FEW_EXPERTS;
}
