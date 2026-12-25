#pragma once

// Shared by kernels/shared/dense_linear.metal, kernels/shared/gguf_linear.metal and ops/DenseLinear.hpp.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// output[r][n] = epilogue(sum_k input[r][k] weight[n][k] + bias[n]) for r < rows; the input is read in whole row tiles.
struct DenseLinearParams {
  uint32_t rows;
  uint32_t output_size;
  uint32_t input_size;
  uint32_t padding;
};

static_assert(sizeof(DenseLinearParams) == 16,
              "dense projection parameters are 16 bytes on both sides");
