#pragma once
#include "metal/abi/Gguf.h"
#include <metal_stdlib>
using namespace metal;

// An input x of a block whose largest magnitude is m codes as clamp(rint(x * (most / m)), -most, most), ties to even,
// and stands for code * m / most: most is 127, or 255 where no input is negative (MoeUnsignedRows).
struct Int8Block {
  float scale;    // m / most
  float inverse;  // most / m
};
// precise::divide, as a host reference must compute the same codes and scales bit for bit. A block of 2^-100 or less
// codes as zeros: 255 / largest would overflow below 2^-120.
inline Int8Block int8_activation_block(float largest, float most = 127.0f) {
  const bool coded = largest > 0x1p-100f;
  return {coded ? precise::divide(largest, most) : 0.0f, coded ? precise::divide(most, largest) : 0.0f};
}
inline int int8_activation_code(float x, float inverse) { return int(clamp(rint(x * inverse), -127.0f, 127.0f)); }
inline int4 int8_activation_code(float4 x, float inverse) { return int4(clamp(rint(x * inverse), -127.0f, 127.0f)); }
// A scale's bits as stored, or a NaN's where the block is not finite: made from bits, as fast math could fold a NaN.
inline uint int8_activation_bits(float value, bool finite) { return finite ? as_type<uint>(value) : 0x7fc00000u; }
inline float4 int8_activation_values(float4 values, bool4 finite) {
  return as_type<float4>(select(uint4(0x7fc00000u), as_type<uint4>(values), finite));
}
// By the exponent bits: fast math may fold isfinite() to true.
inline bool int8_activation_not_finite(bfloat value) { return (as_type<ushort>(value) & 0x7f80) == 0x7f80; }
inline bool int8_activation_not_finite(bfloat4 value) {
  return any((as_type<ushort4>(value) & ushort(0x7f80)) == ushort(0x7f80));
}
// Magnitudes by their bits, which order as they do, an infinity and then NaNs last: one maximum gives a block's largest
// and whether it is finite.
inline ushort4 int8_activation_magnitudes(bfloat4 values) { return as_type<ushort4>(values) & ushort(0x7fff); }
inline ushort int8_activation_largest(ushort4 bits) { return max(max(bits.x, bits.y), max(bits.z, bits.w)); }
inline bool int8_activation_finite(ushort largest) { return largest < 0x7f80; }
inline Int8Block int8_activation_block(ushort largest) {
  return int8_activation_block(float(as_type<bfloat>(largest)));
}

// One simdgroup writes two groups of 64 inputs, lanes 0 to 15 the one and lanes 16 to 31 the other. A lane's four codes
// fill word lane % 16 of its group's `codes`; the group's first lane writes its `scales`.
struct Int8Rows {
  // Returns the scaled sum of the codes of the lane's 32 inputs, 0 to 3 of the simdgroup's 128, where Terms.
  template <bool Terms = false, class Input>
  static float write(Input input, bool live, device uint *codes, device uint2 *scales, ushort lane) {
    const uint second = lane / 16, word = lane % 16;
    bfloat4 x = bfloat4(0.0bf);
    if (live) {
      const uint i = word / 8 * 32 + word % 8 * 2;
      x = bfloat4(input(i), input(i + 16), input(i + 1), input(i + 17));
    }
    // One reduction serves both groups: each lane passes a zero for the group that is not its own.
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
    float term = 0.0f;
    if constexpr (Terms) {
      int half_sum = q.x + q.y + q.z + q.w;
#pragma unroll
      for (ushort step = 1; step < 8; step *= 2) half_sum += simd_shuffle_xor(half_sum, step);
      term = as_type<float>(int8_activation_bits(block.scale * float(half_sum), !faults[second]));
    }
    if (!live) return 0.0f;
    codes[word] = as_type<uint>(char4(q));
    if (word == 0)
      *scales = uint2(int8_activation_bits(block.scale, !faults[second]),
                      int8_activation_bits(block.scale * float(sum[second]), !faults[second]));
    return term;
  }
};

// A simdgroup writes 512 inputs of a row by row tiles (gguf_int8_tiles_codes), from `first` spans of 128 on: x[s] is a
// lane's four of span s, zeros past the row.
constant constexpr uint kInt8TileSpans = GGUF_PREFILL_INT8_TERMS / 4;
struct Int8TileRows {
  device uint *codes, *scales;
  uint input_size, storage_rows, scale_inputs;

  void write(thread const bfloat4 (&x)[kInt8TileSpans], uint row, uint first, ushort lane) const {
    const uint groups = input_size / GGUF_PREFILL_INT8_TILES_GROUP;
    const bool wide = scale_inputs > GGUF_PREFILL_INT8_TILES_GROUP;
    float most = 0.0f, term = 0.0f;
#pragma unroll
    for (uint span = 0; span < kInt8TileSpans; ++span) {
      const uint word = (first + span) * 32 + lane, group = word / 8;
      const bool live = group < groups;
      ushort largest = int8_activation_largest(int8_activation_magnitudes(x[span]));
#pragma unroll
      for (ushort step = 1; step < 16; step *= 2)
        if (step < 8 || wide) largest = max(largest, simd_shuffle_xor(largest, step));
      const bool finite = int8_activation_finite(largest);
      const Int8Block block = int8_activation_block(largest);
      const int4 q = int8_activation_code(float4(x[span]), block.inverse);
      if (live) codes[gguf_int8_tiles_codes(groups, row, 4 * word) / 4] = as_type<uint>(char4(q));
      int sum = q.x + q.y + q.z + q.w;
#pragma unroll
      for (ushort step = 1; step < 16; step *= 2)
        if (step < 8 || wide) sum += simd_shuffle_xor(sum, step);
      if (live && word % 8 == 0)
        scales[gguf_int8_tiles_scale(groups, row, group)] =
            int8_activation_bits(wide && group % 2 ? block.scale * float(sum) : block.scale, finite);
      most = max(most, block.scale);
      if (lane % 8 == span) term = as_type<float>(int8_activation_bits(block.scale * float(sum), finite));
    }
    const float unit = max(simd_max(most), 0x1p-120f);
    if (const uint group = 4 * (first + lane % 8) + lane / 8; lane % 8 < kInt8TileSpans && group < groups)
      reinterpret_cast<device half *>(scales + gguf_prefill_int8_scale_bytes(input_size, storage_rows) / 4)
          [gguf_int8_tiles_scale(groups, row, group)] = half(term / unit);
    if (lane == 0)
      scales[gguf_int8_tiles_units_offset(input_size, storage_rows) / 4 +
             gguf_int8_tiles_scale(gguf_int8_tiles_units(input_size), row, first / kInt8TileSpans)] =
          as_type<uint>(unit);
  }
};
