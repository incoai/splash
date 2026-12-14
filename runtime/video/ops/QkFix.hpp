#pragma once

// QKFIX blocks (kernels/video/dit/qkfix.metal): fp16 normalised x and the fp16 q / k / v GEMM with an fp32 QK-norm / RoPE
// epilogue. Their attention is ops::windowQkFix.

#include "video/metal/Encoder.hpp"
#include "video/ops/Linear.hpp"

#include <string>
#include <vector>

namespace splash::video::ops {

// RMSNorm + adaLN modulate -> fp16 x [M][5376]
void qkfixNormalize(Encoder &e, BufferView x, int32_t rows, BufferView normWeight, BufferView ada, BufferView tags,
                    BufferView out);

struct QkFixTargets {
  QkvTargets qkv;               // fp16 Q / K (split dims zeroed), V, raw q / k
  BufferView qExact, kExact;    // fp32 [56][Spad][4]
};
// With a LoRA (A unrotated, segments q | k | v): its fp16 down-projection first and the profile's qkfixQkvLora.
void qkfixQkv(Encoder &e, const device::Profile &profile, BufferView in, int32_t rows, BufferView weight,
              BufferView splitDims, BufferView qNorm, BufferView kNorm, BufferView rope, const QkFixTargets &out,
              const LoraBinding &lora = {});

// The 16-bit family's q / k / v GEMM (a step on the original bf16 weights): in bf16 [rows][5376] (ops::norm16),
// weight bf16 [parts x 7168][5376], parts 3 (q, k, v) or 4 with the VSA compression gate's rows, whose output goes
// fp16 row-major to gate [rows][gateStride]. The epilogue and targets are qkfixQkv's; splitDims as its (-1: none).
void qkv16(Encoder &e, const device::Profile &profile, BufferView in, int32_t rows, BufferView weight, int32_t parts,
           BufferView splitDims, BufferView qNorm, BufferView kNorm, BufferView rope, const QkFixTargets &out,
           BufferView gate = {}, int32_t gateStride = 0, const LoraBinding &lora = {});

} // namespace splash::video::ops
