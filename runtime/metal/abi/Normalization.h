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
