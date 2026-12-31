#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct LoraPairParams {
  uint32_t rows, columns;
  uint32_t gate_rank, gate_stride, gate_offset;
  uint32_t up_rank, up_stride, up_offset;
};
