#pragma once

#include <metal_stdlib>

using namespace metal;

// NVFP4 pages, as vLLM (_store_qat_row) stores them. Fast math may fold isnan and isinf away, so non-finite values are
// told and made by their bits.

// The midpoints between consecutive E2M1 magnitudes, in a scale's units.
constant float SplashNvfp4Midpoints[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
// The E4M3 byte of a NaN, a non-finite block's scale.
constant uint SplashNvfp4NanScale = 0x7Fu;
// The 2^14 a code's magnitude lacks once its bits are read as a half's.
constant float SplashNvfp4CodeScale = 0x1p14f;

// The E4M3 scale of a block's largest magnitude `amax`, rounded to nearest even; below 2^-6 the quantum is 2^-9.
inline float splash_nvfp4_scale(float amax) {
  const float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
  const uint exponent = max(as_type<uint>(y) >> 23, 127u - 6u) - 3u;
  const float quantum = as_type<float>(exponent << 23), inverse = as_type<float>((254u - exponent) << 23);
  return rint(y * inverse) * quantum;
}

// Divided by 256 the scale is an exact half, whose exponent and mantissa bits hold the byte.
inline uint splash_nvfp4_scale_byte(float scale) {
  return uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7;
}

inline uint splash_nvfp4_code(bfloat value, float scale) {
  const float magnitude = abs(float(value));
  uint code = 0;
#pragma unroll
  for (uint m = 0; m < 7; ++m)
    code += uint(m % 2 ? magnitude >= SplashNvfp4Midpoints[m] * scale : magnitude > SplashNvfp4Midpoints[m] * scale);
  return code && (as_type<ushort>(value) & 0x8000u) ? code | 8u : code;
}

// Every lane of the simdgroup takes part: a block is the 16 lanes of one half of it.
struct SplashNvfp4Lane {
  uint code;
  uint scale;
};
inline SplashNvfp4Lane splash_nvfp4_quantize_lane(bfloat value) {
  float amax = abs(float(value));
  uint nonfinite = (as_type<ushort>(value) & 0x7F80u) == 0x7F80u;
#pragma unroll
  for (ushort mask = 8; mask; mask >>= 1) {
    amax = max(amax, simd_shuffle_xor(amax, mask));
    nonfinite |= simd_shuffle_xor(nonfinite, mask);
  }
  const float scale = splash_nvfp4_scale(amax);
  return {splash_nvfp4_code(value, scale), nonfinite ? SplashNvfp4NanScale : splash_nvfp4_scale_byte(scale)};
}

// Bits ORed into each value of a block, which make a NaN block's values NaN.
inline ushort splash_nvfp4_nan_bits(uint scale_byte) {
  return scale_byte == SplashNvfp4NanScale ? ushort(0x7FC0u) : ushort(0);
}

// The scale of an E4M3 byte times SplashNvfp4CodeScale; 2^8 makes up for half's exponent bias against E4M3's.
inline float splash_nvfp4_scaled_of(uint byte) {
  return float(as_type<half>(ushort((byte & 0x7Fu) << 7))) * (0x1p8f * SplashNvfp4CodeScale);
}

// Two packed codes as two BF16s in one word: a finite product's low 16 fp32 bits are zero.
inline uint splash_nvfp4_pair_word(uint byte, float scaled, uint nan2) {
  const float p0 = float(as_type<half>(ushort((byte & 7u) << 9))) * scaled;
  const float p1 = float(as_type<half>(ushort((byte & 0x70u) << 5))) * scaled;
  return (as_type<uint>(p0) >> 16) | (as_type<uint>(p1) & 0xFFFF0000u) |
         ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24) | nan2;
}

// One block's 16 values as BF16s, the low dimensions first.
inline void splash_nvfp4_expand(uint2 codes, uint scale_byte, thread uint4 &low, thread uint4 &high) {
  const float scaled = splash_nvfp4_scaled_of(scale_byte);
  const uint nan = uint(splash_nvfp4_nan_bits(scale_byte));
  const uint nan2 = nan | (nan << 16);
  const uint w0 = codes.x, w1 = codes.y;
  low = uint4(splash_nvfp4_pair_word(w0 & 0xFFu, scaled, nan2),
              splash_nvfp4_pair_word((w0 >> 8) & 0xFFu, scaled, nan2),
              splash_nvfp4_pair_word((w0 >> 16) & 0xFFu, scaled, nan2),
              splash_nvfp4_pair_word(w0 >> 24, scaled, nan2));
  high = uint4(splash_nvfp4_pair_word(w1 & 0xFFu, scaled, nan2),
               splash_nvfp4_pair_word((w1 >> 8) & 0xFFu, scaled, nan2),
               splash_nvfp4_pair_word((w1 >> 16) & 0xFFu, scaled, nan2),
               splash_nvfp4_pair_word(w1 >> 24, scaled, nan2));
}
