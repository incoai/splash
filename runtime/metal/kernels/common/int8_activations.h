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

// The int8 activations (ops::LinearInput::Int8, laid out as metal/abi/Gguf.h states) by this rule: one simdgroup writes
// two groups of 64 inputs, lanes 0 to 15 the one and lanes 16 to 31 the other, each where its lanes are `live`. A lane
// takes the four inputs of its group, input(i) for i from 0 to 63, whose codes fill word lane % 16 of the group's
// `codes` (gguf_int8_rows_position: i, 16 + i, i + 1 and 17 + i of a 32-group), and stores them at once; the group's
// first lane its `scales`.
struct Int8Rows {
  template <class Input>
  static void write(Input input, bool live, device uint *codes, device uint2 *scales, ushort lane) {
    const uint second = lane / 16, word = lane % 16;
    bfloat4 x = bfloat4(0.0bf);
    if (live) {
      const uint i = word / 8 * 32 + word % 8 * 2;
      x = bfloat4(input(i), input(i + 16), input(i + 1), input(i + 17));
    }
    // A reduction takes both groups' at once, a lane's value beside a zero for the group that is not its own.
    const auto own = [&](auto value) {
      typedef vec<decltype(value), 2> Pair;
      return second ? Pair(0, value) : Pair(value, 0);
    };
    const float4 v = float4(x), magnitude = fabs(v);
    const float2 largest = simd_max(own(max(max(magnitude.x, magnitude.y), max(magnitude.z, magnitude.w))));
    const uint2 faults = simd_or(own(uint(int8_activation_not_finite(x))));
    const Int8Block block = int8_activation_block(largest[second]);
    const int4 q = int8_activation_code(v, block.inverse);
    const int2 sum = simd_sum(own(q.x + q.y + q.z + q.w));
    if (!live) return;
    codes[word] = as_type<uint>(char4(q));
    if (word == 0)
      *scales = uint2(int8_activation_bits(block.scale, !faults[second]),
                      int8_activation_bits(block.scale * float(sum[second]), !faults[second]));
  }
};
