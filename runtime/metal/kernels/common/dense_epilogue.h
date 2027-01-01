#pragma once
// What a dense projection (ops::DenseEpilogue) does with a finished fp32 sum of output `column`, on the bf16 and the
// GGUF tiles alike.
#include "metal/kernels/common/activation.h"
#include <metal_stdlib>
using namespace metal;

enum DenseEpilogue { DenseNone, DenseGeluTanh, DenseGeluErf, DenseSiluGated, DenseResidual, DenseScaledResidual };

template <DenseEpilogue Epilogue, typename Output>
inline void dense_epilogue_store(float sum, device const bfloat *bias, device const bfloat *scale, device Output *out,
                                 uint column) {
  float value = sum + float(bias[column]);
  if constexpr (Epilogue == DenseGeluTanh) value = splash_gelu_tanh(value);
  else if constexpr (Epilogue == DenseGeluErf) value = splash_gelu_erf(value);
  else if constexpr (Epilogue == DenseSiluGated) value *= splash_silu(float(*out));
  if constexpr (Epilogue == DenseScaledResidual) value = value * float(scale[column]) + float(*out);
  else if constexpr (Epilogue == DenseResidual) value += float(*out);
  *out = Output(value);
}
