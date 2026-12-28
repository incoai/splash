#pragma once

// Quantized weight formats of the MDGG0001 image. A [N, K] tensor with G = K / 32 groups per row is stored in tiles
// of T = QUANT_TILE_ROWS rows. A meta unit holds the scale fields of one native block.
//   plane0 [N / T][G][T][plane0_bytes]
//   plane1 [N / T][G][T][plane1_bytes]   (none when plane1_bytes is 0)
//   meta   [N / T][G / meta_groups][T][meta_bytes]
//
// A group's 32 elements lie in chunks: chunk c (0..3) holds elements 4c..4c+3 and 16+4c..16+4c+3 as pairs p = 0..3 of
// e0 = 16 (p >> 1) + 4c + 2 (p & 1) and e1 = e0 + 1. Element e is at slot quant_slot(e) = 8c + 2p + (e & 1).
//   4-bit linear codes (Q4_K, Q4_0, Q4_1, the low bits of Q5_K, Q5_0, Q5_1 and Q6_K)
//                     word c holds slots 8c..8c+7, pair p's e0 at bits 4p and e1 at bits 16 + 4p
//   IQ3_S             a byte per grid index, a chunk's two side by side, then the signs, slot i's at bit i; plane1 the
//                     ninth index bits in the bytes' order, then a byte of the group's scale
//   IQ3_XXS, IQ2_XXS  the index bytes as IQ3_S's, then the word of the signs and scale
//   IQ2_XS, IQ2_S, IQ1  the group's native bytes, whose grid entries span several chunks
//   any other field   a little-endian bit string of the 32 slots
//
// Formats whose native blocks the loader writes, with an element's value and the block's fields in order:
//   MLX affine   s * q + z            bf16 s, bf16 z, the codes q as a little-endian bit string
//   zero point   s * (q - z)          FP32 s with z in its low QUANT_ZERO_POINT_BITS, the codes as MLX affine's
//   NVFP4        g * e4m3 * e2m1      an E4M3 scale per 16 elements, FP32 g, the E2M1 codes
//   FP8          g * e4m3             FP32 g, the E4M3 bytes
//   MXFP8        2^(e - 127) * e4m3   E8M0 e, 32 E4M3 bytes
// Their planes hold integer codes as the GGUF format of that width does, NVFP4's as MXFP4's, E4M3 bytes as Q8_0's.
// BF16 and F16 values are g * x with an FP32 g, 1 for a GGUF tensor. NVFP4_64, BF16_64, F16_64 and FP8_128 are the
// forms of smaller blocks, for rows that are not whole 256-element blocks and for FP8 scaled per 128 elements.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define QUANT_CONSTANT constant constexpr
#else
#include <stdint.h>
#define QUANT_CONSTANT inline constexpr
#endif

// Format ids index kQuantFormats. A new format takes the next id: the weight goldens' fixtures are seeded by it.
#define GGUF_FMT_Q4K 0u
#define GGUF_FMT_IQ4XS 1u
#define GGUF_FMT_IQ4NL 2u
#define GGUF_FMT_Q5K 3u
#define GGUF_FMT_Q6K 4u
#define GGUF_FMT_Q3K 5u
#define GGUF_FMT_Q80 6u
#define GGUF_FMT_IQ3S 7u
#define GGUF_FMT_Q2K 8u
#define GGUF_FMT_IQ3XXS 9u
#define GGUF_FMT_IQ2XXS 10u
#define GGUF_FMT_IQ2XS 11u
#define GGUF_FMT_IQ2S 12u
#define GGUF_FMT_IQ1S 13u
#define GGUF_FMT_IQ1M 14u
#define GGUF_FMT_Q40 15u
#define GGUF_FMT_Q41 16u
#define GGUF_FMT_MXFP4 17u
#define GGUF_FMT_PQ20 18u
// MLX affine, b bits in groups of g (GGUF_FMT_AF<b>G<g>).
#define GGUF_FMT_AF2G32 19u
#define GGUF_FMT_AF2G64 20u
#define GGUF_FMT_AF2G128 21u
#define GGUF_FMT_AF3G32 22u
#define GGUF_FMT_AF3G64 23u
#define GGUF_FMT_AF3G128 24u
#define GGUF_FMT_AF4G32 25u
#define GGUF_FMT_AF4G64 26u
#define GGUF_FMT_AF4G128 27u
#define GGUF_FMT_AF5G32 28u
#define GGUF_FMT_AF5G64 29u
#define GGUF_FMT_AF5G128 30u
#define GGUF_FMT_AF6G32 31u
#define GGUF_FMT_AF6G64 32u
#define GGUF_FMT_AF6G128 33u
#define GGUF_FMT_AF8G32 34u
#define GGUF_FMT_AF8G64 35u
#define GGUF_FMT_AF8G128 36u
#define GGUF_FMT_NVFP4 37u
#define GGUF_FMT_FP8 38u
#define GGUF_FMT_Q50 39u
#define GGUF_FMT_Q51 40u
#define GGUF_FMT_BF16 41u
#define GGUF_FMT_F16 42u
#define GGUF_FMT_Q20 43u
#define GGUF_FMT_NVFP464 44u
#define GGUF_FMT_MXFP8 45u
#define GGUF_FMT_BF1664 46u
#define GGUF_FMT_F1664 47u
#define GGUF_FMT_FP8128 48u
// Integer codes of b bits under a zero point, in groups of g (GGUF_FMT_ZP<b>G<g>).
#define GGUF_FMT_ZP4G32 49u
#define GGUF_FMT_ZP4G64 50u
#define GGUF_FMT_ZP4G128 51u
#define GGUF_FMT_ZP8G32 52u
#define GGUF_FMT_ZP8G64 53u
#define GGUF_FMT_ZP8G128 54u
#define GGUF_FMT_COUNT 55u
// Q4_K's planes of blocks whose eight subgroups share a scale s and a min s o; meta: s and o in fp16.
#define GGUF_FMT_Q4K_UNIFORM 0x100u
#define QUANT_UNIFORM_META_BYTES 4u
// Added to a format of 8-bit integer codes: split planes, of each code's leading 5 bits (Q5_K's planes side by side) and
// last 3 (Q3_K's), or the leading ones read alone.
#define GGUF_FMT_SPLIT 0x200u
#define GGUF_FMT_LEADING 0x400u
#define QUANT_LEADING_BYTES 20u
#define QUANT_TRAILING_BYTES 12u

// An image descriptor's tensor type for an MLX affine format; no GGUF type has this form.
#define QUANT_AFFINE_TYPE(bits, group) (0x4D4C0000u | ((bits) << 8) | (group))
// The same for a zero-point format ("ZP").
#define QUANT_ZERO_POINT_TYPE(bits, group) (0x5A500000u | ((bits) << 8) | (group))
// The low bits of a zero-point meta unit, which hold z, 0 to 256 inclusive. The FP32 scale has zeros there.
#define QUANT_ZERO_POINT_BITS 0x1FFu
// The tensor types of native blocks that only the loader writes; no GGUF type is any of them.
#define QUANT_NVFP4_TYPE 0x4E564634u
#define QUANT_FP8_TYPE 0x46503845u
#define QUANT_NVFP464_TYPE 0x4E563634u
#define QUANT_MXFP8_TYPE 0x4D584638u
#define QUANT_FP8128_TYPE 0x46503842u
// The same for BF16's and F16's forms of 64-element blocks.
#define QUANT_BF1664_TYPE 0x42463634u
#define QUANT_F1664_TYPE 0x46313634u
// Where a native FP8 block's values start, after g.
#define QUANT_FP8_VALUES 4u

struct QuantFormat {
  uint32_t ggml_type;      // GGUF tensor type, or a loader's
  uint32_t block_elements; // elements per native block
  uint32_t block_bytes;    // bytes per native block
  uint32_t plane0_bytes;   // per row and group of 32
  uint32_t plane1_bytes;   // per row and group of 32
  uint32_t meta_bytes;     // per row and meta unit
  uint32_t meta_groups;    // groups of 32 per meta unit
  char name[8];            // kernel name suffix
};

QUANT_CONSTANT QuantFormat kQuantFormats[GGUF_FMT_COUNT] = {
    {12, 256, 144, 16, 0, 16, 8, "q4k"},  // meta: d, dmin, 12 scale bytes
    {23, 256, 136, 16, 0, 8, 8, "iq4xs"}, // meta: d, scales_h, scales_l
    {20, 32, 18, 16, 0, 2, 1, "iq4nl"},   // meta: d
    {13, 256, 176, 16, 4, 16, 8, "q5k"},  // plane1: fifth bits; meta as Q4_K
    {14, 256, 210, 16, 8, 20, 8, "q6k"},  // plane1: high 2 bits; meta: 16 int8 scales, d, 0, 0
    {11, 256, 110, 8, 4, 16, 8, "q3k"},   // plane1: hmask bits; meta: d, 0, 0, 12 scale bytes
    {8, 32, 34, 32, 0, 2, 1, "q80"},      // meta: d
    {21, 256, 110, 12, 2, 2, 8, "iq3s"},  // plane0: qs by chunk, then signs; plane1: qh, then the scale; meta: d
    {10, 256, 84, 8, 0, 20, 8, "q2k"},    // meta: d, dmin, the 16 scale bytes
    {18, 256, 98, 12, 0, 2, 8, "iq3xxs"}, // plane0: qs by chunk, then the signs and scale; meta: d
    {16, 256, 66, 8, 0, 2, 8, "iq2xxs"},  // plane0: qs by chunk, then the signs and scale; meta: d
    {17, 256, 74, 8, 1, 2, 8, "iq2xs"},   // plane0: the four qs; plane1: the scales byte; meta: d
    {22, 256, 82, 8, 2, 2, 8, "iq2s"},    // plane0: qs, then signs; plane1: qh, then the scales byte; meta: d
    {19, 256, 50, 4, 2, 2, 8, "iq1s"},    // plane0: qs; plane1: qh; meta: d
    {29, 256, 56, 4, 2, 8, 8, "iq1m"},    // plane0: qs; plane1: qh; meta: the 8 scale bytes, which hold d
    {2, 32, 18, 16, 0, 2, 1, "q40"},      // meta: d
    {3, 32, 20, 16, 0, 4, 1, "q41"},      // meta: d, m
    {39, 32, 17, 16, 0, 1, 1, "mxfp4"},   // meta: e
    {142, 128, 34, 8, 0, 2, 4, "pq20"},   // Prism's block_pq2_0, one d per 128 elements; meta: d
    // MLX affine: the loader's native block s | z | codes; meta: s, z.
    {QUANT_AFFINE_TYPE(2, 32), 32, 12, 8, 0, 4, 1, "af2g32"},
    {QUANT_AFFINE_TYPE(2, 64), 64, 20, 8, 0, 4, 2, "af2g64"},
    {QUANT_AFFINE_TYPE(2, 128), 128, 36, 8, 0, 4, 4, "af2g128"},
    {QUANT_AFFINE_TYPE(3, 32), 32, 16, 8, 4, 4, 1, "af3g32"},
    {QUANT_AFFINE_TYPE(3, 64), 64, 28, 8, 4, 4, 2, "af3g64"},
    {QUANT_AFFINE_TYPE(3, 128), 128, 52, 8, 4, 4, 4, "af3g128"},
    {QUANT_AFFINE_TYPE(4, 32), 32, 20, 16, 0, 4, 1, "af4g32"},
    {QUANT_AFFINE_TYPE(4, 64), 64, 36, 16, 0, 4, 2, "af4g64"},
    {QUANT_AFFINE_TYPE(4, 128), 128, 68, 16, 0, 4, 4, "af4g128"},
    {QUANT_AFFINE_TYPE(5, 32), 32, 24, 16, 4, 4, 1, "af5g32"},
    {QUANT_AFFINE_TYPE(5, 64), 64, 44, 16, 4, 4, 2, "af5g64"},
    {QUANT_AFFINE_TYPE(5, 128), 128, 84, 16, 4, 4, 4, "af5g128"},
    {QUANT_AFFINE_TYPE(6, 32), 32, 28, 16, 8, 4, 1, "af6g32"},
    {QUANT_AFFINE_TYPE(6, 64), 64, 52, 16, 8, 4, 2, "af6g64"},
    {QUANT_AFFINE_TYPE(6, 128), 128, 100, 16, 8, 4, 4, "af6g128"},
    {QUANT_AFFINE_TYPE(8, 32), 32, 36, 32, 0, 4, 1, "af8g32"},
    {QUANT_AFFINE_TYPE(8, 64), 64, 68, 32, 0, 4, 2, "af8g64"},
    {QUANT_AFFINE_TYPE(8, 128), 128, 132, 32, 0, 4, 4, "af8g128"},
    // The loader's native blocks of 256 elements (NVFP4_64's of 64, last).
    {QUANT_NVFP4_TYPE, 256, 148, 16, 0, 20, 8, "nvfp4"},   // meta: the 16 E4M3 scales, g
    {QUANT_FP8_TYPE, 256, 260, 32, 0, 4, 8, "fp8"},        // meta: g
    // Q5_K's planes with Q4_0's and Q4_1's meta.
    {6, 32, 22, 16, 4, 2, 1, "q50"},      // plane1: fifth bits; meta: d
    {7, 32, 24, 16, 4, 4, 1, "q51"},      // plane1: fifth bits; meta: d, m
    // 16-bit floats in native blocks of 256 GGUF values; meta: g, which the repack writes.
    {30, 256, 512, 64, 0, 4, 8, "bf16"},
    {1, 256, 512, 64, 0, 4, 8, "f16"},
    {42, 64, 18, 8, 0, 2, 2, "q20"},      // GGUF's block_q2_0, one d per 64 elements; meta: d
    {QUANT_NVFP464_TYPE, 64, 40, 16, 0, 8, 2, "nvfp464"},   // meta: the 4 E4M3 scales, g
    {QUANT_MXFP8_TYPE, 32, 33, 32, 0, 1, 1, "mxfp8"},       // FP8's planes; meta: e, as MXFP4's
    // BF16's and F16's forms of 64-element blocks; meta: g, which the repack writes.
    {QUANT_BF1664_TYPE, 64, 128, 64, 0, 4, 2, "bf1664"},
    {QUANT_F1664_TYPE, 64, 128, 64, 0, 4, 2, "f1664"},
    {QUANT_FP8128_TYPE, 128, 132, 32, 0, 4, 4, "fp8128"},   // FP8's form of 128-element blocks; meta: g
    // Zero-point integers: the loader's native block meta | codes; meta: s with z in its low bits.
    {QUANT_ZERO_POINT_TYPE(4, 32), 32, 20, 16, 0, 4, 1, "zp4g32"},
    {QUANT_ZERO_POINT_TYPE(4, 64), 64, 36, 16, 0, 4, 2, "zp4g64"},
    {QUANT_ZERO_POINT_TYPE(4, 128), 128, 68, 16, 0, 4, 4, "zp4g128"},
    {QUANT_ZERO_POINT_TYPE(8, 32), 32, 36, 32, 0, 4, 1, "zp8g32"},
    {QUANT_ZERO_POINT_TYPE(8, 64), 64, 68, 32, 0, 4, 2, "zp8g64"},
    {QUANT_ZERO_POINT_TYPE(8, 128), 128, 132, 32, 0, 4, 4, "zp8g128"},
};

inline constexpr uint32_t gguf_format_of(uint32_t ggml_type) {
  for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format)
    if (kQuantFormats[format].ggml_type == ggml_type) return format;
  return GGUF_FMT_COUNT;
}

// The bytes of a row kept as stored; 0 when it is not whole native blocks. A 16-bit float is a block of its own here.
inline constexpr uint64_t quant_stored_row_bytes(uint32_t format, uint64_t columns) {
  if (format == GGUF_FMT_BF16 || format == GGUF_FMT_F16) return columns * 2;
  if (format >= GGUF_FMT_COUNT || columns % kQuantFormats[format].block_elements) return 0;
  return columns / kQuantFormats[format].block_elements * kQuantFormats[format].block_bytes;
}

inline constexpr bool quant_affine_format(uint32_t format) {
  return format >= GGUF_FMT_AF2G32 && format <= GGUF_FMT_AF8G128;
}
inline constexpr bool quant_zero_point_format(uint32_t format) {
  return format >= GGUF_FMT_ZP4G32 && format <= GGUF_FMT_ZP8G128;
}
// Serves zero-point formats too: both types hold the bits alike.
inline constexpr uint32_t quant_affine_bits(uint32_t format) { return (kQuantFormats[format].ggml_type >> 8) & 0xFF; }
inline constexpr bool quant_splits(uint32_t format) {
  return format == GGUF_FMT_Q80 ||
         ((quant_affine_format(format) || quant_zero_point_format(format)) && quant_affine_bits(format) == 8);
}
// Whether the words of a block_q4_K's header after d and dmin give all eight subgroups the scale d and one min.
inline constexpr bool quant_uniform_q4k(uint32_t scales, uint32_t mins, uint32_t upper) {
  const uint32_t m = mins & 63u;
  return scales == 0x01010101u && mins == (m | (m >> 4) << 6) * 0x01010101u && upper == (1u | (m & 15u) << 4) * 0x01010101u;
}
#ifndef __METAL_VERSION__
// The format of an id that may be GGUF_FMT_Q4K_UNIFORM or have GGUF_FMT_SPLIT or GGUF_FMT_LEADING, with their planes.
inline constexpr QuantFormat quant_planes(uint32_t id) {
  QuantFormat format = kQuantFormats[id & (GGUF_FMT_Q4K_UNIFORM - 1)];
  if (id == GGUF_FMT_Q4K_UNIFORM) format.meta_bytes = QUANT_UNIFORM_META_BYTES;
  if (id & (GGUF_FMT_SPLIT | GGUF_FMT_LEADING)) {
    format.plane0_bytes = QUANT_LEADING_BYTES;
    format.plane1_bytes = id & GGUF_FMT_SPLIT ? QUANT_TRAILING_BYTES : 0;
  }
  return format;
}
#endif
// Whether the loader writes the format's native blocks, rather than a GGUF file.
inline constexpr bool quant_loader_format(uint32_t format) {
  return quant_affine_format(format) || format == GGUF_FMT_NVFP4 || format == GGUF_FMT_NVFP464 ||
         format == GGUF_FMT_FP8 || format == GGUF_FMT_FP8128 || format == GGUF_FMT_MXFP8 ||
         format == GGUF_FMT_BF1664 || format == GGUF_FMT_F1664 || quant_zero_point_format(format);
}
inline constexpr bool quant_fp8_format(uint32_t format) {
  return format == GGUF_FMT_FP8 || format == GGUF_FMT_FP8128;
}
// A 16-bit float format, or its form of 64-element blocks for rows that are not whole 256-value blocks.
inline constexpr uint32_t quant_float16_form(uint32_t format, uint64_t columns) {
  if (columns % kQuantFormats[format].block_elements == 0) return format;
  return format == GGUF_FMT_BF16 ? GGUF_FMT_BF1664 : GGUF_FMT_F1664;
}
// Whether a format's values enter a bf16 matrix multiply exactly; F16's 11-bit significands do not.
inline constexpr bool quant_register_format(uint32_t format) {
  return format < GGUF_FMT_COUNT && format != GGUF_FMT_F16 && format != GGUF_FMT_F1664;
}
// PQ2_0's two-bit codes q stand for q - 1, exact in int8, with one scale per 128-input block.
inline constexpr bool quant_decode_int8_format(uint32_t format) { return format == GGUF_FMT_PQ20; }
// X(format, name token, inputs one scale covers) of the int8 prefill tile: codes that a simdgroup reads from the
// planes, those of them that are whole bytes, and codes that a threadgroup shares among its row tiles.
#define QUANT_PREFILL_INT8_PLANE_FORMATS(X)                                                                         \
  X(GGUF_FMT_AF4G64, af4g64, 64) X(GGUF_FMT_AF5G64, af5g64, 64) X(GGUF_FMT_Q4K_UNIFORM, q4ku, 256)
#define QUANT_PREFILL_INT8_BYTE_FORMATS(X) X(GGUF_FMT_AF8G64, af8g64, 64) X(GGUF_FMT_Q80, q80, 32)
#define QUANT_PREFILL_INT8_STAGE_FORMATS(X)                                                                         \
  X(GGUF_FMT_IQ3XXS, iq3xxs, 32) X(GGUF_FMT_IQ3S, iq3s, 32) X(GGUF_FMT_IQ2XXS, iq2xxs, 32)                          \
  X(GGUF_FMT_IQ4XS, iq4xs, 32) X(GGUF_FMT_IQ4NL, iq4nl, 32) X(GGUF_FMT_Q4K, q4k, 32) X(GGUF_FMT_Q5K, q5k, 32)        \
  X(GGUF_FMT_IQ2XS, iq2xs, 16) X(GGUF_FMT_IQ2S, iq2s, 16) X(GGUF_FMT_NVFP4, nvfp4, 16)
#define QUANT_PREFILL_INT8_IS(F, f, inputs) || format == (F)
#define QUANT_PREFILL_INT8_INPUTS(F, f, inputs) format == (F) ? inputs##u :
// Those whose tiles simdgroups of a threadgroup share (GGUF_CONSTANT_PREFILL_INT8_PARTS).
inline constexpr bool quant_prefill_int8_team_format(uint32_t format) { return format == GGUF_FMT_Q4K_UNIFORM; }
// Whether halves hold a format's scales of 16 inputs, less a factor of the whole tensor.
inline constexpr bool quant_prefill_int8_half_scales(uint32_t format) { return format == GGUF_FMT_NVFP4; }
inline constexpr bool quant_prefill_int8_plane_format(uint32_t format) {
  return false QUANT_PREFILL_INT8_PLANE_FORMATS(QUANT_PREFILL_INT8_IS);
}
inline constexpr bool quant_prefill_int8_byte_format(uint32_t format) {
  return false QUANT_PREFILL_INT8_BYTE_FORMATS(QUANT_PREFILL_INT8_IS);
}
inline constexpr bool quant_prefill_int8_stage_format(uint32_t format) {
  return false QUANT_PREFILL_INT8_STAGE_FORMATS(QUANT_PREFILL_INT8_IS);
}
// The inputs one scale of a format's weights covers, 0 for a format the tile does not take.
inline constexpr uint32_t quant_prefill_int8_inputs(uint32_t format) {
  return QUANT_PREFILL_INT8_PLANE_FORMATS(QUANT_PREFILL_INT8_INPUTS)
      QUANT_PREFILL_INT8_BYTE_FORMATS(QUANT_PREFILL_INT8_INPUTS)
      QUANT_PREFILL_INT8_STAGE_FORMATS(QUANT_PREFILL_INT8_INPUTS) 0u;
}
#undef QUANT_PREFILL_INT8_INPUTS
#undef QUANT_PREFILL_INT8_IS
// The formats of MoE experts whose prefill passes take int8 rows. One scale for 16 inputs folds too often to gain; one
// for 32 saves a down pass less than rounding its rows takes.
inline constexpr bool quant_moe_int8_down_format(uint32_t format) {
  return format == GGUF_FMT_AF4G64 || format == GGUF_FMT_AF5G64;
}
inline constexpr bool quant_moe_int8_format(uint32_t format) {
  return quant_moe_int8_down_format(format) || format == GGUF_FMT_Q4K || format == GGUF_FMT_Q5K ||
         format == GGUF_FMT_Q80 || format == GGUF_FMT_IQ4XS || format == GGUF_FMT_IQ4NL || format == GGUF_FMT_IQ3XXS ||
         format == GGUF_FMT_IQ2XXS;
}
// X(format, name token) of the ungated experts whose passes take int8 rows: a weight and its group's scale are a whole
// byte together, so that they round nothing and scale their sums once in 256 inputs.
#define QUANT_MOE_INT8_BLOCK_FORMATS(X) X(GGUF_FMT_IQ1S, iq1s) X(GGUF_FMT_IQ1M, iq1m)
// And of those whose grids alone are whole bytes, with a scale for 32 inputs, by which they scale their sums.
#define QUANT_MOE_INT8_GROUP_FORMATS(X)                                                                              \
  X(GGUF_FMT_IQ3S, iq3s) X(GGUF_FMT_IQ3XXS, iq3xxs) X(GGUF_FMT_IQ2XXS, iq2xxs)
#define QUANT_MOE_INT8_BLOCK_IS(F, f) || format == (F)
inline constexpr bool quant_moe_int8_group_format(uint32_t format) {
  return false QUANT_MOE_INT8_GROUP_FORMATS(QUANT_MOE_INT8_BLOCK_IS);
}
inline constexpr bool quant_moe_int8_block_format(uint32_t format) {
  return quant_moe_int8_group_format(format) QUANT_MOE_INT8_BLOCK_FORMATS(QUANT_MOE_INT8_BLOCK_IS);
}
#undef QUANT_MOE_INT8_BLOCK_IS
// The formats a vision tower's matrices come in; must match the dense kernels' QUANT_DENSE_FORMATS.
inline constexpr bool quant_dense_format(uint32_t format) {
  return format == GGUF_FMT_Q80 || format == GGUF_FMT_Q41 || quant_affine_format(format);
}
// GGUF_FMT_COUNT when no format has these bits and group, each of which the type holds in one byte.
inline constexpr uint32_t quant_affine_format_of(uint32_t bits, uint32_t group) {
  return bits <= 0xFF && group <= 0xFF ? gguf_format_of(QUANT_AFFINE_TYPE(bits, group)) : GGUF_FMT_COUNT;
}
inline constexpr uint32_t quant_zero_point_format_of(uint32_t bits, uint32_t group) {
  return bits <= 0xFF && group <= 0xFF ? gguf_format_of(QUANT_ZERO_POINT_TYPE(bits, group)) : GGUF_FMT_COUNT;
}

// The chunk order slot of element e (0..31) of a group.
inline constexpr uint32_t quant_slot(uint32_t e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }

// A plane tile holds one GGUF_TILE_COLUMNS column tile of every kernel, so any multiple of 64 rows starts on a tile.
#define QUANT_TILE_ROWS 64u

// The columns a tensor must be a multiple of: a 64-input span of the activation tables, or a larger native block.
inline constexpr uint32_t quant_column_unit(uint32_t block_elements) {
  return block_elements > 64 ? block_elements : 64;
}

// The Apple9 register tile needs rows of whole coefficient units, 256 columns where a meta unit spans several groups.
inline constexpr bool quant_register_tensor(uint32_t format, uint64_t columns) {
  return quant_register_format(format) && columns % (kQuantFormats[format].meta_groups > 1 ? 256 : 64) == 0;
}
// The inputs of one coefficient unit, which a K partition must not split. Q2_K's coefficients take twice the storage
// per span, so its unit is half as long.
inline constexpr uint32_t quant_register_unit(uint32_t format) {
  return kQuantFormats[format].meta_groups == 1 ? 64 : format == GGUF_FMT_Q2K ? 128 : 256;
}

// The bytes of a group of 32 weights in the planes, or in the leading ones of an id with GGUF_FMT_LEADING.
inline constexpr uint32_t quant_plane_bytes(uint32_t id) {
  const uint32_t format = id & (GGUF_FMT_Q4K_UNIFORM - 1);
  return id & GGUF_FMT_LEADING ? QUANT_LEADING_BYTES
                               : kQuantFormats[format].plane0_bytes + kQuantFormats[format].plane1_bytes;
}
inline constexpr bool quant_wide_format(uint32_t format) { return quant_plane_bytes(format) >= 32u; }

// Index of (row, block) in a tiled plane; `blocks` counts a row's groups, or its meta units in the meta plane.
inline constexpr uint64_t quant_tile_index(uint32_t row, uint32_t block, uint32_t blocks) {
  return (uint64_t(row / QUANT_TILE_ROWS) * blocks + block) * QUANT_TILE_ROWS + row % QUANT_TILE_ROWS;
}

// QUANT_VIDEO_W8, the int8 format of the video model's weights: the linears
// of MiniMax-H3's DiT and video VAE, as its published repository holds them
// (the video installer's recipe; the DiT's manifest.json names it). It is no
// kQuantFormats row, whose tiled image every LLM GEMM decodes: the video
// GEMMs (kernels/video/dit/linear.metal, vae/linear.metal) read a [N, K]
// tensor as it is stored, dense row-major int8 [N][K], with one fp32 scale
// per output row,
//   s[n] = max_k |W'[n, k]| / QUANT_VIDEO_W8_QMAX,
//   q[n, k] = rint(clamp(W'[n, k] / s[n], -QMAX, QMAX)) (half to even),
// of the weights rotated in groups g of QUANT_VIDEO_W8_GROUP inputs,
//   W'[n, g] = H (S_g W[n, g]) / sqrt(GROUP),
// H the Walsh-Hadamard matrix of the group and S_g its inputs' signs: input
// k's is -1 when splitmix64((QUANT_VIDEO_W8_SEED << 32) + k) >> 63, else +1;
// the DiT's to_out_linear takes inputs H3_DIT_INNER.. of its FFN's sequence.
// The kernels rotate and quantize the activations so, per token
// (kernels/video/common/quant.h): x' . w' = x . w.
#define QUANT_VIDEO_W8 "h3-w8a8-vdn-v1"
#define QUANT_VIDEO_W8_GROUP 128u
#define QUANT_VIDEO_W8_SEED 0x48335138u
#define QUANT_VIDEO_W8_QMAX 127.0f

#undef QUANT_CONSTANT
