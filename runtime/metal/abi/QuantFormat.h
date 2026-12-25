#pragma once

// Quantized weight formats of the MDGG0001 image, shared by the host planner
// and reader, the load-time repack, the GEMM kernels and the tests. A [N, K]
// tensor with G = K / 32 groups per row is stored in tiles of T =
// QUANT_TILE_ROWS rows as
//   plane0 [N / T][G][T][plane0_bytes]
//   plane1 [N / T][G][T][plane1_bytes]   (none when plane1_bytes is 0)
//   meta   [N / T][G / meta_groups][T][meta_bytes]
// A meta unit is one native block and holds its scale fields.
//
// It holds what defines the image's bytes, plus each format's kernel name
// token, which the host reads. The decode-only value tables are in
// metal/abi/QuantTables.h.
//
// Inside a group of 32 the elements are in lane-owned chunk order: chunk c
// (0..3) holds elements 4c..4c+3 and 16+4c..16+4c+3 as pairs p = 0..3, pair p
// being elements e0 and e0 + 1 with e0 = 16 (p >> 1) + 4c + 2 (p & 1).
// Element e is at slot quant_slot(e) = 8c + 2p + (e & 1). The planes pack the
// slots as follows.
//   4-bit linear codes (Q4_K, Q4_0, Q4_1, the low bits of Q5_K, Q5_0, Q5_1
//   and Q6_K):
//     word c holds slots 8c..8c+7, pair p's e0 at bits 4p and e1 at bits
//     16 + 4p.
//   Every other field is a little-endian bit string of the 32 slots: IQ4 and
//     MXFP4 indices (4 bits, so byte p of word c is pair p), BF16 and F16
//     values (16, so word 4c + p is pair p), Q8_0 values (8), Q6_K high, Q3_K
//     low, Q2_K, PQ2_0 and Q2_0 bits (2), Q5_K, Q5_0 and Q5_1 fifth and Q3_K
//     hmask bits (1).
//   IQ3_S word c: bits 0..7 and 8..15 the low grid index bits of elements
//     4c..4c+3 and 16+4c..16+4c+3, 16..23 the sign bits of slots 8c..8c+7,
//     24 and 25 the two ninth index bits, 26..29 the group's scale.
//   IQ3_XXS, IQ2 and IQ1 keep the group's native bytes, whose grid entries
//     span four or eight elements and so several chunks: its block_*'s fields
//     for the group's 32 elements, split between the planes as its row below
//     states. kernels/common/quant_formats.h decodes a chunk from them.
//
// The MLX affine formats (mlx.core.quantize, mode "affine") hold b-bit codes
// q, b of 2, 3, 4, 5, 6 or 8, in groups of 32, 64 or 128 elements with a
// bf16 scale s and bias z each: value = s * q + z. Their planes hold the codes
// as the GGUF formats of that width do (2 bits as Q2_K, 3 as Q3_K's low and
// high bits, 4 as Q4_K, 5 as Q5_K, 6 as Q6_K, 8 as Q8_0's bytes), and their
// meta unit is the group's s, z. MLX keeps codes, scales and biases in tensors
// of their own; the loader writes each group as the native block the repack
// reads: s, z, then the group's codes as MLX packs a row's, a little-endian
// bit string of b bits per code.
//
// NVFP4 (NVIDIA's Model Optimizer and compressed-tensors, MLX's mode "nvfp4",
// llama.cpp's type 40) holds E2M1 codes with an E4M3 scale per 16 elements and
// an FP32 scale g: value = g * e4m3 * e2m1. FP8 (Model Optimizer's and
// compressed-tensors') holds E4M3 values with an FP32 scale g: value = g *
// e4m3. g is the tensor's, or each row's or expert's when a checkpoint scales
// those apart. Their meta unit spans eight groups and holds g, as a K-quant's
// super-block holds its d, so the kernels read every scale a value needs from
// its meta unit. The loader writes each 256 elements of a row as the native
// block the repack reads: NVFP4's 16 E4M3 scales (byte i scaling elements
// 16i..16i+15), g at QUANT_NVFP4_G, then from QUANT_NVFP4_CODES the codes as a
// row packs them (element e in bits 4 (e % 2) of byte e / 2); FP8's g, then
// from QUANT_FP8_VALUES the 256 E4M3 bytes. Their planes hold the codes as
// MXFP4's indices and the values as Q8_0's. An NVFP4 tensor whose rows are not
// whole 256-element blocks (llama.cpp's blocks are 64 elements) takes NVFP4's
// form of 64-element blocks, NVFP4_64 (its 4 E4M3 scales, g at QUANT_NVFP464_G,
// its codes from QUANT_NVFP464_CODES), whose meta unit spans two groups. FP8's
// form of 128-element blocks, FP8_128 (g, then from QUANT_FP8_VALUES the 128
// E4M3 bytes), whose meta unit spans four groups, holds a g per 128 elements
// of a row: a block-scaled FP8 tensor's (transformers' fine-grained FP8, Qwen's
// FP8 releases, of a scale per 128 x 128 block, row r's block b taking the
// scale of block (r / 128, b)), and a tensor's of a g per tensor or row whose
// rows are not whole 256-element blocks.
//
// MXFP8 (the OCP microscaling format: MLX's mode "mxfp8", Inkling 2's
// release) holds E4M3 values with an E8M0 exponent e per 32 elements: value =
// 2^(e - 127) * e4m3. Its planes hold the values as FP8's do and its meta
// unit, one group's, is e, as MXFP4's is. The loader writes each 32 elements
// of a row as the native block the repack reads: e, then the 32 E4M3 bytes.
//
// The zero-point formats (GPTQ's, AWQ's, AutoRound's and compressed-tensors'
// pack-quantized integers) hold b-bit codes q, b of 4 or 8, in groups of 32,
// 64 or 128 elements with a scale s and an integer zero point z each: value =
// s * (q - z). s is the checkpoint's fp16 or bf16 scale, which an FP32 holds
// exactly with its low 13 (fp16) or 16 (bf16) bits zero, and the meta unit is
// that FP32 with z, 0 to 256 (GPTQ's zeros, stored 1 below z, reach 256 at 8
// bits), in its low bits (QUANT_ZERO_POINT_BITS). Their planes hold the codes
// as the MLX affine formats of that width do, and the loader writes each group
// as the native block the repack reads, as it writes an affine group: the meta
// unit, then the group's codes as a little-endian bit string. The affine
// meta's bf16 s and bias -s z hold neither an fp16 s nor most products s z.
//
// BF16 and F16 hold 16-bit float values x with an FP32 scale g per 256
// elements, as FP8 holds g: value = g * x. A GGUF tensor of either type has
// no scale, so its g is 1, which the repack writes; a native block is 256 of
// its values, a whole number of the type's one-element blocks. That block is
// the repack's alone: rows kept as stored (quant_stored_row_bytes) hold each
// value as its own block, at any width. A tensor whose rows are not whole
// 256-value blocks takes its type's form of 64-element blocks, BF16_64 or
// F16_64, whose meta unit spans two groups (as NVFP4_64's does). The Apple9
// register tile does not take those rows: it builds a format's coefficients of
// several groups per meta unit over 256-input units (quant_register_tensor),
// as it does for Q2_0's 64-element blocks, so on Apple9 they run the staged
// tile.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define QUANT_CONSTANT constant constexpr
#else
#include <stdint.h>
#define QUANT_CONSTANT inline constexpr
#endif

// Format ids: kQuantFormats index, GgufRepackParams.fmt and the run-time format
// of the fused and MoE expert kernels. A new format takes the next id: the
// weight goldens' fixtures are seeded by format id.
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
// Dispatch only. Q4_K whose eight subgroups all have the same coefficients.
#define GGUF_FMT_Q4K_UNIFORM 0x100u

// The tensor type an image descriptor names for an MLX affine format: no GGUF
// type is of this form.
#define QUANT_AFFINE_TYPE(bits, group) (0x4D4C0000u | ((bits) << 8) | (group))
// The tensor type an image descriptor names for a zero-point format ("ZP").
#define QUANT_ZERO_POINT_TYPE(bits, group) (0x5A500000u | ((bits) << 8) | (group))
// The low bits of a zero-point format's meta unit that hold its zero point z;
// the others are its scale s, an FP32 in which they are zero.
#define QUANT_ZERO_POINT_BITS 0x1FFu
// The tensor types of the native blocks of NVFP4 and FP8 (of both block
// sizes) and MXFP8, which the loader writes ("NVF4", "FP8E", "NV64", "MXF8",
// "FP8B"): no GGUF type is any of them.
#define QUANT_NVFP4_TYPE 0x4E564634u
#define QUANT_FP8_TYPE 0x46503845u
#define QUANT_NVFP464_TYPE 0x4E563634u
#define QUANT_MXFP8_TYPE 0x4D584638u
#define QUANT_FP8128_TYPE 0x46503842u
// The tensor types of BF16's and F16's forms of 64-element blocks ("BF64",
// "F164"), whose native blocks are 64 of a GGUF tensor's 16-bit values.
#define QUANT_BF1664_TYPE 0x42463634u
#define QUANT_F1664_TYPE 0x46313634u
// Byte offsets in NVFP4's native block (its scales at 0) and FP8's (its g at 0,
// as FP8_128's).
#define QUANT_NVFP4_G 16u
#define QUANT_NVFP4_CODES 20u
#define QUANT_FP8_VALUES 4u
#define QUANT_NVFP464_G 4u
#define QUANT_NVFP464_CODES 8u

struct QuantFormat {
  uint32_t ggml_type;      // GGUF tensor type, or a loader's (QUANT_AFFINE_TYPE, QUANT_NVFP4_TYPE, ...)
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
    {21, 256, 110, 16, 0, 2, 8, "iq3s"},  // plane0 also holds signs, qh and the scale; meta: d
    {10, 256, 84, 8, 0, 20, 8, "q2k"},    // meta: d, dmin, the 16 scale bytes
    {18, 256, 98, 8, 4, 2, 8, "iq3xxs"},  // plane0: qs; plane1: the sign and scale word; meta: d
    {16, 256, 66, 8, 0, 2, 8, "iq2xxs"},  // plane0: the grid index and the sign and scale words; meta: d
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

// The format that stores a GGUF tensor type (or a loader's);
// GGUF_FMT_COUNT when none does.
inline constexpr uint32_t gguf_format_of(uint32_t ggml_type) {
  for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format)
    if (kQuantFormats[format].ggml_type == ggml_type) return format;
  return GGUF_FMT_COUNT;
}

// The bytes of a row of `columns` values kept as stored, which a gather or
// the float projection reads in place: BF16's and F16's values each their
// own block (GGUF's, of one value), so any width; any other format's whole
// native blocks, else 0.
inline constexpr uint64_t quant_stored_row_bytes(uint32_t format, uint64_t columns) {
  if (format == GGUF_FMT_BF16 || format == GGUF_FMT_F16) return columns * 2;
  if (format >= GGUF_FMT_COUNT || columns % kQuantFormats[format].block_elements) return 0;
  return columns / kQuantFormats[format].block_elements * kQuantFormats[format].block_bytes;
}

// Whether a format is MLX affine, whether it is a zero-point format, and the
// code bits of either (QUANT_AFFINE_TYPE and QUANT_ZERO_POINT_TYPE hold them
// alike).
inline constexpr bool quant_affine_format(uint32_t format) {
  return format >= GGUF_FMT_AF2G32 && format <= GGUF_FMT_AF8G128;
}
inline constexpr bool quant_zero_point_format(uint32_t format) {
  return format >= GGUF_FMT_ZP4G32 && format <= GGUF_FMT_ZP8G128;
}
inline constexpr uint32_t quant_affine_bits(uint32_t format) { return (kQuantFormats[format].ggml_type >> 8) & 0xFF; }
// Whether a format's native block is the loader's rather than a GGUF type's:
// the MLX affine formats, NVFP4 and FP8 (of both block sizes), MXFP8, the
// 16-bit floats' forms of 64-element blocks and the zero-point formats.
inline constexpr bool quant_loader_format(uint32_t format) {
  return quant_affine_format(format) || format == GGUF_FMT_NVFP4 || format == GGUF_FMT_NVFP464 ||
         format == GGUF_FMT_FP8 || format == GGUF_FMT_FP8128 || format == GGUF_FMT_MXFP8 ||
         format == GGUF_FMT_BF1664 || format == GGUF_FMT_F1664 || quant_zero_point_format(format);
}
// Whether a format is FP8 of either block size: E4M3 values under an FP32 g
// per native block.
inline constexpr bool quant_fp8_format(uint32_t format) {
  return format == GGUF_FMT_FP8 || format == GGUF_FMT_FP8128;
}
// The format of a 16-bit float tensor's planes (GGUF_FMT_BF16 or
// GGUF_FMT_F16) of `columns` inputs: its own, or its form of 64-element
// blocks for rows that are not whole 256-value blocks.
inline constexpr uint32_t quant_float16_form(uint32_t format, uint64_t columns) {
  if (columns % kQuantFormats[format].block_elements == 0) return format;
  return format == GGUF_FMT_BF16 ? GGUF_FMT_BF1664 : GGUF_FMT_F1664;
}
// Whether a format's values enter a bf16 matrix multiply exactly, as the
// Apple9 register tile takes them (kernels/decode/linear_gguf_sgmatrix.metal):
// every format's but F16's (either form), whose 11-bit significands bf16 does
// not hold. An id no format names, as a float segment's, is none.
inline constexpr bool quant_register_format(uint32_t format) {
  return format < GGUF_FMT_COUNT && format != GGUF_FMT_F16 && format != GGUF_FMT_F1664;
}
// Whether the int8 decode tiles (kernels/shared/gguf_linear.metal
// gguf_decode_int8_*) take a format: PQ2_0, whose two-bit codes q stand for
// q - 1, exact in int8, with one d per 128-input block.
inline constexpr bool quant_decode_int8_format(uint32_t format) { return format == GGUF_FMT_PQ20; }
// The formats the int8 prefill tile decodes, as X(format id, kernel name
// token): codes of 4, 5 or 8 bits in Q4_K's, Q5_K's or Q8_0's planes, int8
// exactly (8-bit affine codes less 128), under an affine s and z per 64
// inputs (MLX in groups of 64) or a d per 32 (Q8_0). The tile's kernels
// (kernels/prefill/gguf_prefill_int8.metal gguf_prefill_int8_<token>_*) are
// this list's, and so is quant_prefill_int8_format: a format the tile
// decodes is one every unit of it takes the tile for.
#define QUANT_PREFILL_INT8_FORMATS(X)                                                                               \
  X(GGUF_FMT_AF4G64, af4g64) X(GGUF_FMT_AF5G64, af5g64) X(GGUF_FMT_AF8G64, af8g64) X(GGUF_FMT_Q80, q80)
// Whether the int8 prefill tile takes a format (QUANT_PREFILL_INT8_FORMATS).
inline constexpr bool quant_prefill_int8_format(uint32_t format) {
#define QUANT_PREFILL_INT8_IS(F, f) || format == (F)
  return false QUANT_PREFILL_INT8_FORMATS(QUANT_PREFILL_INT8_IS);
#undef QUANT_PREFILL_INT8_IS
}
// The formats the MoE experts' int8 prefill passes take, as
// QUANT_PREFILL_INT8_FORMATS lists the dense tile's: MLX affine 4 and 5 bits
// in groups of 64. Not Q8_0 or af8g64, which the dense tile takes: no real
// model has run 8-bit experts on these passes, and their six routes an expert
// (ops::selectMoe) were measured on af4g64. The passes' kernels
// (kernels/shared/moe_int8.metal moe_expert_int8_<token>_*) are this list's,
// and so is quant_moe_int8_format.
#define QUANT_MOE_INT8_FORMATS(X) X(GGUF_FMT_AF4G64, af4g64) X(GGUF_FMT_AF5G64, af5g64)
// Whether the MoE experts' int8 prefill passes take a format
// (QUANT_MOE_INT8_FORMATS).
inline constexpr bool quant_moe_int8_format(uint32_t format) {
#define QUANT_MOE_INT8_IS(F, f) || format == (F)
  return false QUANT_MOE_INT8_FORMATS(QUANT_MOE_INT8_IS);
#undef QUANT_MOE_INT8_IS
}
// The MLX affine format of b bits in groups of g; GGUF_FMT_COUNT when none
// (QUANT_AFFINE_TYPE holds b and g in a byte each).
inline constexpr uint32_t quant_affine_format_of(uint32_t bits, uint32_t group) {
  return bits <= 0xFF && group <= 0xFF ? gguf_format_of(QUANT_AFFINE_TYPE(bits, group)) : GGUF_FMT_COUNT;
}
// The zero-point format of b bits in groups of g; GGUF_FMT_COUNT when none.
inline constexpr uint32_t quant_zero_point_format_of(uint32_t bits, uint32_t group) {
  return bits <= 0xFF && group <= 0xFF ? gguf_format_of(QUANT_ZERO_POINT_TYPE(bits, group)) : GGUF_FMT_COUNT;
}

// The chunk order slot of element e (0..31) of a group.
inline constexpr uint32_t quant_slot(uint32_t e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }

// A plane tile holds one GGUF_TILE_COLUMNS column tile of every kernel, so
// any projection or expert of a multiple of 64 rows starts on a tile.
#define QUANT_TILE_ROWS 64u

// The columns a [N, K] tensor is a multiple of, from its format's native
// block of `block_elements` elements: one 64-input span of the activation
// tables for a block that fits in one (32 or 64 elements: Q2_0's 64 and the
// MLX affine formats' groups of 64 too), else whole native blocks (PQ2_0's
// 128-input blocks and the MLX groups of 128, a K-quant's 256-input
// superblock), each two or four whole spans. Every tile reads a group's meta
// unit at group / meta_groups and steps whole groups or spans, and decode K
// partitions take whole meta units, so a row of whole blocks is all a tile
// needs; the Apple9 register tile alone takes whole 256-input units of a
// format of several groups per meta unit (quant_register_tensor), and a
// tensor of other widths runs the staged tile there.
inline constexpr uint32_t quant_column_unit(uint32_t block_elements) {
  return block_elements > 64 ? block_elements : 64;
}

// Whether the Apple9 register tile (kernels/decode/linear_gguf_sgmatrix.metal)
// takes a tensor of `columns` inputs in `format`: a format it takes in rows
// of whole coefficient units, which for a format of several groups per meta
// unit span four 64-input spans (Q2_K's two), so 256 columns.
inline constexpr bool quant_register_tensor(uint32_t format, uint64_t columns) {
  return quant_register_format(format) && columns % (kQuantFormats[format].meta_groups > 1 ? 256 : 64) == 0;
}
// Two separately scaled 16-input MMA chains per group of 32. The register
// kernel checks this list against every format's scale group at compile time.
#define QUANT_REGISTER_TWO_CHAINS(X)                                                                                 \
  X(Q6K, q6k) X(Q3K, q3k) X(Q2K, q2k) X(IQ2XS, iq2xs) X(IQ2S, iq2s) X(IQ1M, iq1m) X(NVFP4, nvfp4) X(NVFP464, nvfp464)
inline constexpr bool quant_register_two_chains(uint32_t format) {
#define QUANT_TWO_CHAINS_IS(T, f) || format == GGUF_FMT_##T
  return false QUANT_REGISTER_TWO_CHAINS(QUANT_TWO_CHAINS_IS);
#undef QUANT_TWO_CHAINS_IS
}
// The inputs of the register tile's coefficient unit in `format`, of which
// each K partition takes whole ones: one 64-input span for a format of one
// group per meta unit, else four, and Q2_K's two, whose coefficients per span
// take twice Q4_K's storage.
inline constexpr uint32_t quant_register_unit(uint32_t format) {
  return kQuantFormats[format].meta_groups == 1 ? 64 : format == GGUF_FMT_Q2K ? 128 : 256;
}

// The bytes of a row's group of 32 weights in a format's planes, and whether
// they are eight bits a weight or more (QUANT_WIDE_FORMATS, kernels/common/
// quant_formats.h), whose kernels the bf16 prefill tile also has on a shared
// stage.
inline constexpr uint32_t quant_plane_bytes(uint32_t format) {
  return kQuantFormats[format].plane0_bytes + kQuantFormats[format].plane1_bytes;
}
inline constexpr bool quant_wide_format(uint32_t format) { return quant_plane_bytes(format) >= 32u; }
// Whether a format stores at least four bits per weight.
inline constexpr bool quant_four_bits(uint32_t format) {
  return 2 * kQuantFormats[format].block_bytes >= kQuantFormats[format].block_elements;
}

// Index of (row, block) in a [rows / T][blocks][T] plane (blocks = G) or meta
// plane (blocks = meta units per row).
inline constexpr uint64_t quant_tile_index(uint32_t row, uint32_t block, uint32_t blocks) {
  return (uint64_t(row / QUANT_TILE_ROWS) * blocks + block) * QUANT_TILE_ROWS + row % QUANT_TILE_ROWS;
}

#undef QUANT_CONSTANT
