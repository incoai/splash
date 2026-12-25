#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct ScaledParams {
  uint32_t inputs, outputs, stride, offset, bits, gated, fp32, rows;
};
static_assert(sizeof(ScaledParams) == 32);
