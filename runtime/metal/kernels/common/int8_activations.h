#pragma once
#include "metal/abi/Gguf.h"
#include <metal_stdlib>
using namespace metal;

// The int8-activation quantizers' rule, shared by gguf_rotate_int8 (a row's rotation block), Int8Rows (a row's
// 64-input group) and the attention tiles' INT8 queries (a fused row), each of which reduces its block's largest
// magnitude m itself:
// - an input x codes as q = clamp(rint(x * (127 / m)), -127, 127), ties to even, and stands for q * s, s = m / 127;
//   both quotients are correctly rounded (precise::divide, where fast math's divide is within 2.5 ulp), so a host
//   reference computes the same codes and scales bit for bit;
// - a block whose m is 2^-100 or less, zero among them, codes as zeros with scale 0: its products, 2^-100 times the
//   weights at most, vanish beside those of any input of normal size, and 127 / m stays finite (it overflows below
//   2^-121);
// - a block holding an infinity or a NaN, whose codes alone would round to finite values, takes a NaN scale, made
//   from its bits so that fast math cannot fold it, and its row goes on in NaN as it would in bf16: a projection's
//   outputs are not finite; an attention row's scores and softmax statistics are NaN, which the reduce writes as a
//   row of zeros.
struct Int8Block {
  float scale;    // s
  float inverse;  // 127 / m
};
inline Int8Block int8_activation_block(float largest) {
  const bool coded = largest > 0x1p-100f;
  return {coded ? precise::divide(largest, 127.0f) : 0.0f, coded ? precise::divide(127.0f, largest) : 0.0f};
}
// The code of input x, or of four, in a block of inverse `inverse`.
inline int int8_activation_code(float x, float inverse) { return int(clamp(rint(x * inverse), -127.0f, 127.0f)); }
inline int4 int8_activation_code(float4 x, float inverse) { return int4(clamp(rint(x * inverse), -127.0f, 127.0f)); }
// A block's value, its scale or a product of it, as stored: its bits, or a NaN's where the block is not finite.
inline uint int8_activation_bits(float value, bool finite) { return finite ? as_type<uint>(value) : 0x7fc00000u; }
// A bf16 input is found non-finite by its exponent bits: fast math may fold isfinite() to true.
inline bool int8_activation_not_finite(bfloat value) { return (as_type<ushort>(value) & 0x7f80) == 0x7f80; }
inline bool int8_activation_not_finite(bfloat4 value) {
  return any((as_type<ushort4>(value) & ushort(0x7f80)) == ushort(0x7f80));
}

// The int8 activations (ops::LinearInput::Int8, laid out as metal/abi/Gguf.h states) by this rule, written as
// gguf_sg::Table16 is: one simdgroup writes 64-input group `span` of row `row` of `width` inputs, the lane its inputs
// 2 lane and 2 lane + 1, `a` and `b`, the group's scales at row stride `storage_rows`.
struct Int8Rows {
  static void write(device char *codes, device float2 *scales, uint width, uint storage_rows, uint span, uint row,
                    uint lane, bfloat a, bfloat b) {
    const float x0 = float(a), x1 = float(b);
    const Int8Block block = int8_activation_block(simd_max(max(fabs(x0), fabs(x1))));
    const int q0 = int8_activation_code(x0, block.inverse), q1 = int8_activation_code(x1, block.inverse);
    device char *group = codes + ulong(row) * width + span * GGUF_PREFILL_INT8_GROUP;
    group[gguf_int8_rows_position(2 * lane)] = char(q0);
    group[gguf_int8_rows_position(2 * lane + 1)] = char(q1);
    const int sum = simd_sum(q0 + q1);
    const bool finite = simd_all(!int8_activation_not_finite(a) && !int8_activation_not_finite(b));
    if (lane == 0)
      ((device uint2 *)scales)[ulong(span) * storage_rows + row] =
          uint2(int8_activation_bits(block.scale, finite), int8_activation_bits(block.scale * float(sum), finite));
  }
};
