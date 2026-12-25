#pragma once

#include <metal_stdlib>

using namespace metal;

// NVFP4 pages (kv_paging.h SplashKvNvfp4, kv::Format::Nvfp4): the KV format
// Qwen4-35B-A3B was trained with, as vLLM (_store_qat_row) and SGLang
// (fp4_quant_blocks with COMPRESSED_KV) store it. Each block of 16
// consecutive dimensions of a (KV head, token) holds 16 E2M1 codes, two a
// byte, dimension 2j in the low nibble and 2j + 1 in the high one, and one
// E4M3 scale byte; no other scale. A block of values x stores:
// - scale: amax = max |x|, y = amax x (1 / 6) in fp32, clamped to 2^-9 (the
//   E4M3 byte 0x01, an all-zero block's) and 448, rounded to E4M3 to nearest
//   even; a block holding a NaN or an infinity stores 0x7F (E4M3's NaN), so
//   that it reads back non-finite as a BF16 page's would;
// - codes: |x| against the scaled midpoints of the E2M1 magnitudes 0, 0.5,
//   1, 1.5, 2, 3, 4, 6, ties to the even code (vLLM's comparisons: every
//   midpoint times the scale is exact in fp32), the count of those that hold;
//   bit 3 the sign of a code that is not zero.
// A value reads as its magnitude times its block's scale, exact in BF16 (at
// most 5 significant bits). The engine's kernels build with fast math, which
// may fold isnan and isinf away and drops NaN in max: the store tells a
// non-finite block by its values' BF16 exponent bits, takes the rounding's
// exponent from the fp32 bits, and the read makes a NaN block's values NaN by
// their bits.

// The midpoints between consecutive E2M1 magnitudes, in a scale's units.
constant float SplashNvfp4Midpoints[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
// The E4M3 byte of a NaN, a non-finite block's scale.
constant uint SplashNvfp4NanScale = 0x7Fu;
// The 2^14 a code's E2M1 magnitude lacks in half's exponent and mantissa,
// which splash_nvfp4_scaled_of folds into a block's scale.
constant float SplashNvfp4CodeScale = 0x1p14f;

// The E4M3 scale of a block's largest magnitude `amax`, rounded to nearest
// even: a multiple of its binade's quantum, 2^(e - 3) for an exponent e of
// at least -6, E4M3's smallest normal, below which the quantum is 2^-9.
inline float splash_nvfp4_scale(float amax) {
  const float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
  const uint exponent = max(as_type<uint>(y) >> 23, 127u - 6u) - 3u;
  const float quantum = as_type<float>(exponent << 23), inverse = as_type<float>((254u - exponent) << 23);
  return rint(y * inverse) * quantum;
}

// The E4M3 byte of a scale splash_nvfp4_scale gives, which is exact in half
// once divided by 256 (2^-17 to 1.75): its exponent and three mantissa bits.
inline uint splash_nvfp4_scale_byte(float scale) {
  return uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7;
}

// The 4-bit code of `value` at its block's `scale`.
inline uint splash_nvfp4_code(bfloat value, float scale) {
  const float magnitude = abs(float(value));
  uint code = 0;
#pragma unroll
  for (uint m = 0; m < 7; ++m)
    code += uint(m % 2 ? magnitude >= SplashNvfp4Midpoints[m] * scale : magnitude > SplashNvfp4Midpoints[m] * scale);
  return code && (as_type<ushort>(value) & 0x8000u) ? code | 8u : code;
}

// The code of a store's lane's value and its block's scale byte, the block
// the 16 lanes of its half of the simdgroup, every lane of which takes part.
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

// The bits a NaN block's values read as, ORed into each value's: every
// value of a 0x7F block is NaN.
inline ushort splash_nvfp4_nan_bits(uint scale_byte) {
  return scale_byte == SplashNvfp4NanScale ? ushort(0x7FC0u) : ushort(0);
}

// The scale of an E4M3 byte (splash_nvfp4_scale_byte's inverse) times
// SplashNvfp4CodeScale, folded in once per block (every finite product has at
// most 5 mantissa bits, exact in fp32 and BF16): the byte as half's bits reads
// 2^-8 of its scale, for half's exponent bias against E4M3's. 0x7F's scale is
// 480, which the read's bits turn into NaN (splash_nvfp4_nan_bits).
inline float splash_nvfp4_scaled_of(uint byte) {
  return float(as_type<half>(ushort((byte & 0x7Fu) << 7))) * (0x1p8f * SplashNvfp4CodeScale);
}

// Two packed codes in `byte` (low nibble first) at `scaled`
// (splash_nvfp4_scaled_of), as two BF16s in one uint word: every finite
// product has zero low 16 fp32 bits, so the high half-word is exact.
inline uint splash_nvfp4_pair_word(uint byte, float scaled, uint nan2) {
  const float p0 = float(as_type<half>(ushort((byte & 7u) << 9))) * scaled;
  const float p1 = float(as_type<half>(ushort((byte & 0x70u) << 5))) * scaled;
  return (as_type<uint>(p0) >> 16) | (as_type<uint>(p1) & 0xFFFF0000u) |
         ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24) | nan2;
}

// One block's 16 values: its 8 code bytes `codes` (dimension 2j in byte j's
// low nibble) at its scale byte, as 16 BF16s, the low dimensions first.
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
