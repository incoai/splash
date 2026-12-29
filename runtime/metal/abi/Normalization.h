#pragma once

// Parameter layouts of the norms, shared by their kernels and host dispatch.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// epsilon is added to the fp32 variance.
struct LayerNormParams {
  uint32_t width;
  float epsilon;
};

static_assert(sizeof(LayerNormParams) == 8,
              "LayerNorm parameters are 8 bytes on both sides");

// Fused post-norm + next-norm + int8 activation quantization parameters.
struct RmsResidualInt8Params {
  uint32_t width;
  uint32_t rows;
  uint32_t storage_rows;
};

static_assert(sizeof(RmsResidualInt8Params) == 12,
              "RmsResidualInt8 parameters are 12 bytes on both sides");
