#pragma once

#include "metal/abi/QuantTables.h"
#include "metal/kernels/common/quant_formats.h"
#include <metal_stdlib>

// The stored block of every format, laid out as ggml's block_* or the loader's (metal/abi/QuantFormat.h); decode gives
// an element's fp32 value and keeps the source order of its float operations.

// Block fields are little-endian.
inline ushort gguf_u16(device const uchar *block, uint at) {
  return ushort(block[at] | (block[at + 1] << 8));
}
inline half gguf_half(device const uchar *block, uint at) {
  return as_type<half>(gguf_u16(block, at));
}
inline uint gguf_u32(device const uchar *block, uint at) {
  return uint(gguf_u16(block, at)) | uint(gguf_u16(block, at + 2)) << 16;
}

// block_q4_K: half d | half dmin | uchar scales[12] | uchar qs[128]; block_q5_K (Fifth) has uchar qh[32] before qs. The
// min is fused, rounding as llama.cpp's compiled d1 * q - m1.
template <bool Fifth> struct GgufEmbedK {
  enum : uint { Weights = 256, Bytes = Fifth ? 176 : 144, D = 0, DMin = 2, Scales = 4, High = 16, Codes = Fifth ? 48 : 16 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const half d = gguf_half(block, D), dmin = gguf_half(block, DMin);
    device const uchar *sc = block + Scales; uchar m, s;
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; } else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    uchar q = (block[Codes + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
    if (Fifth) q |= ((block[High + l] >> j) & 1) << 4;
    return fma(float(d) * float(s), float(q), -(float(dmin) * float(m)));
  }
};
using GgufEmbedQ4K = GgufEmbedK<false>;
using GgufEmbedQ5K = GgufEmbedK<true>;
// block_q6_K: uchar ql[128] | uchar qh[64] | int8 scales[16] | half d.
struct GgufEmbedQ6K {
  enum : uint { Weights = 256, Bytes = 210, Low = 0, High = 128, Scales = 192, D = 208, Zero = 32 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights, n = l / 128, r = l % 128, quarter = r / 32, pos = r % 32;
    const uchar lo = (block[Low + n * 64 + (quarter & 1) * 32 + pos] >> ((quarter >> 1) * 4)) & 15;
    const uchar hi = (block[High + n * 32 + pos] >> (2 * quarter)) & 3;
    const char sc = as_type<char>(block[Scales + n * 8 + 2 * quarter + pos / 16]);
    const half d = gguf_half(block, D);
    return float(d) * float(sc) * float(int(lo | (hi << 4)) - int(Zero));
  }
};
// block_q8_0: half d | int8 qs[32].
struct GgufEmbedQ80 {
  enum : uint { Weights = 32, Bytes = 34, D = 0, Codes = 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const half d = gguf_half(block, D);
    return float(d) * float(as_type<char>(block[Codes + dim % Weights]));
  }
};
// The 2-bit code of weight l of a block_q3_K's or block_q2_K's qs[64].
inline uchar gguf_k2_code(device const uchar *qs, uint l) { return (qs[32 * (l / 128) + l % 32] >> (2 * (l % 128 / 32))) & 3; }
// block_q3_K: uchar hmask[32] | uchar qs[64] | uchar scales[12] | half d; a clear hmask bit subtracts 4.
struct GgufEmbedQ3K {
  enum : uint { Weights = 256, Bytes = 110, High = 0, Codes = 32, Scales = 96, D = 108 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights, n = l / 128, j = (l % 128) / 32, pos = l % 32, is = l / 16;
    const uchar q = gguf_k2_code(block + Codes, l), h = (block[High + pos] >> (4 * n + j)) & 1;
    const uchar sc = (is < 8 ? block[Scales + is] & 0xF : block[Scales + is - 8] >> 4) |
                     ((block[Scales + 8 + is % 4] >> (2 * (is / 4))) & 3) << 4;
    const half d = gguf_half(block, D);
    return float(d) * float(int(sc) - 32) * float(int(q) - (h ? 0 : 4));
  }
};
// block_q2_K: uchar scales[16] | uchar qs[64] | half d | half dmin; a scale byte holds a 4-bit scale and min.
struct GgufEmbedQ2K {
  enum : uint { Weights = 256, Bytes = 84, Scales = 0, Codes = 16, D = 80, DMin = 82 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = gguf_k2_code(block + Codes, l), sc = block[Scales + l / 16];
    const half d = gguf_half(block, D), dmin = gguf_half(block, DMin);
    return fma(float(d) * float(sc & 0xF), float(q), -(float(dmin) * float(sc >> 4)));
  }
};
// block_q4_0: half d | uchar qs[16]; block_q4_1 (Min) has half m after d; block_q5_0 and block_q5_1 (Fifth) have uchar
// qh[4] before qs.
template <bool Min, bool Fifth> struct GgufEmbedQ4 {
  enum : uint { Weights = 32, D = 0, M = 2, High = Min ? 4 : 2, Codes = High + (Fifth ? 4 : 0), Bytes = Codes + 16,
                Zero = Fifth ? 16 : 8 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    uint q = (block[Codes + l % 16] >> (4 * (l / 16))) & 15;
    if (Fifth) q |= ((block[High + l / 8] >> (l % 8)) & 1) << 4;
    if (Min) return fma(float(q), float(gguf_half(block, D)), float(gguf_half(block, M)));
    return float(int(q) - int(Zero)) * float(gguf_half(block, D));
  }
};
using GgufEmbedQ40 = GgufEmbedQ4<false, false>;
using GgufEmbedQ41 = GgufEmbedQ4<true, false>;
using GgufEmbedQ50 = GgufEmbedQ4<false, true>;
using GgufEmbedQ51 = GgufEmbedQ4<true, true>;

// block_pq2_0 and block_q2_0: half d | uchar qs[Weights / 4].
template <uint W> struct GgufEmbedTwoBit {
  enum : uint { Weights = W, Bytes = 2 + W / 4, D = 0, Codes = 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = (block[Codes + l / 4] >> (2 * (l % 4))) & 3;
    return float(int(q) - 1) * float(gguf_half(block, D));
  }
};
using GgufEmbedPQ20 = GgufEmbedTwoBit<128>;
using GgufEmbedQ20 = GgufEmbedTwoBit<64>;
// block_tq1_0: uchar qs[48] | uchar qh[4] | half d, 256 ternary weights. Element l's trit is
// ((qs[...] * 3^n mod 256) * 3 >> 8) - 1 of byte qs[l % 32] (n = l / 32, l < 160), qs[32 + (l - 160) % 16]
// (n = (l - 160) / 16) or qh[(l - 240) % 4] (n = (l - 240) / 4), as dequantize_row_tq1_0 computes them.
struct GgufEmbedTQ10 {
  enum : uint { Weights = 256, Bytes = 54, Qs = 0, Qh = 48, D = 52 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    uint byte, n;
    if (l < 160) { byte = block[Qs + l % 32]; n = l / 32; }
    else if (l < 240) { byte = block[Qs + 32 + (l - 160) % 16]; n = (l - 160) / 16; }
    else { byte = block[Qh + (l - 240) % 4]; n = (l - 240) / 4; }
    uint mul = 1;
    for (uint i = 0; i < n; ++i) mul *= 3;
    const uint q = (byte * mul) & 0xFF;
    const int xi = int((q * 3) >> 8);
    return float(xi - 1) * float(gguf_half(block, D));
  }
};
// block_iq4_nl: block_q4_0's layout, whose codes index the IQ4_NL values.
struct GgufEmbedIQ4NL {
  enum : uint { Weights = 32, Bytes = 18, D = 0, Codes = 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = (block[Codes + l % 16] >> (4 * (l / 16))) & 15;
    return float(gguf_half(block, D)) * float(kIQ4NLValues[q]);
  }
};
// block_iq4_xs: half d | ushort scales_h | uchar scales_l[4] | uchar qs[128].
struct GgufEmbedIQ4XS {
  enum : uint { Weights = 256, Bytes = 136, D = 0, High = 2, Low = 4, Codes = 8 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const uint high = block[High] | (block[High + 1] << 8);
    const int ls = int((block[Low + j / 2] >> (4 * (j % 2))) & 15) | int(((high >> (2 * j)) & 3) << 4);
    const uchar q = (block[Codes + 16 * j + l % 16] >> (4 * (l / 16))) & 15;
    return float(gguf_half(block, D)) * float(ls - 32) * float(kIQ4NLValues[q]);
  }
};
// block_iq3_s: half d | uchar qs[64] | uchar qh[8] | uchar signs[32] | uchar scales[4].
struct GgufEmbedIQ3S {
  enum : uint { Weights = 256, Bytes = 110, D = 0, Codes = 2, High = 66, Signs = 74, Scales = 106 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const uint index = block[Codes + 8 * j + l / 4] | (((block[High + j] >> (l / 4)) & 1) << 8);
    const uint magnitude = (kIQ3SGrid[index] >> (8 * (l % 4))) & 0xFF;
    const uint s = (block[Scales + j / 2] >> (4 * (j % 2))) & 15;
    const float sign = (block[Signs + 4 * j + l / 8] >> (l % 8)) & 1 ? -1.0f : 1.0f;
    return float(gguf_half(block, D)) * float(1 + 2 * s) * float(magnitude) * sign;
  }
};
// An IQ2 or IQ3_XXS element, in llama.cpp's operation order.
inline float gguf_grid_value(device const uchar *block, uint s, float unit, uint magnitude, bool negative) {
#pragma clang fp reassociate(off)
  return float(gguf_half(block, 0)) * (0.5f + float(s)) * unit * float(magnitude) * (negative ? -1.0f : 1.0f);
}
inline uint gguf_iq2_magnitude(uint64_t entry, uint k) { return uint(entry >> (8 * k)) & 0xFF; }
// block_iq2_xxs: half d | uchar qs[64]; a group is four grid indices, then a word of four 7-bit sign indices and the
// scale at bits 28..31.
struct GgufEmbedIQ2XXS {
  enum : uint { Weights = 256, Bytes = 66, D = 0, Codes = 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
    const uint j = (dim % Weights) / 32, e = (dim % 32) / 8, k = dim % 8;
    const uint aux = gguf_u32(block, Codes + 8 * j + 4);
    const uint signs = quant_signs7((aux >> (7 * e)) & 127);
    return gguf_grid_value(block, aux >> 28, 0.25f, gguf_iq2_magnitude(kIQ2XXSGrid[block[Codes + 8 * j + e]], k),
                           (signs >> k) & 1);
  }
};
// block_iq2_xs: half d | ushort qs[32] | uchar scales[8]; an entry is a 9-bit grid index under a 7-bit sign index.
struct GgufEmbedIQ2XS {
  enum : uint { Weights = 256, Bytes = 74, D = 0, Codes = 2, Scales = 66 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
    const uint j = (dim % Weights) / 32, e = (dim % 32) / 8, k = dim % 8;
    const uint entry = gguf_u16(block, Codes + 8 * j + 2 * e);
    const uint s = (block[Scales + j] >> (4 * (e / 2))) & 15;
    return gguf_grid_value(block, s, 0.25f, gguf_iq2_magnitude(kIQ2XSGrid[entry & 511], k),
                           (quant_signs7(entry >> 9) >> k) & 1);
  }
};
// block_iq2_s: half d | uchar qs[32] | uchar signs[32] | uchar qh[8] | uchar scales[8].
struct GgufEmbedIQ2S {
  enum : uint { Weights = 256, Bytes = 82, D = 0, Codes = 2, Signs = 34, High = 66, Scales = 74 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
    const uint j = (dim % Weights) / 32, e = (dim % 32) / 8, k = dim % 8;
    const uint index = block[Codes + 4 * j + e] | ((uint(block[High + j]) << (8 - 2 * e)) & 0x300);
    const uint s = (block[Scales + j] >> (4 * (e / 2))) & 15;
    return gguf_grid_value(block, s, 0.25f, gguf_iq2_magnitude(kIQ2SGrid[index], k),
                           (block[Signs + 4 * j + e] >> k) & 1);
  }
};
// block_iq3_xxs: half d | uchar qs[64] | uchar scales_and_signs[32], a word a group: four 7-bit sign indices and the
// scale at bits 28..31.
struct GgufEmbedIQ3XXS {
  enum : uint { Weights = 256, Bytes = 98, D = 0, Codes = 2, Signs = 66 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const uint aux = gguf_u32(block, Signs + 4 * j);
    const uint magnitude = (kIQ3XXSGrid[block[Codes + 8 * j + l / 4]] >> (8 * (l % 4))) & 0xFF;
    const uint signs = quant_signs7((aux >> (7 * (l / 8))) & 127);
    return gguf_grid_value(block, aux >> 28, 0.5f, magnitude, (signs >> (l % 8)) & 1);
  }
};
// An IQ1 element, in llama.cpp's operation order.
inline float gguf_iq1_value(half d, uint s, uint index, uint k, bool negative) {
#pragma clang fp reassociate(off)
  const int grid = int((kIQ1SGrid[index] >> (8 * (k % 4) + 4 * (k / 4))) & 15) - 1;
  return float(d) * float(1 + 2 * s) * (float(grid) + (negative ? -0.125f : 0.125f));
}
// block_iq1_s: half d | uchar qs[32] | ushort qh[8]; qh holds four 3-bit index tops, the scale at bits 12..14 and the
// negative delta at bit 15.
struct GgufEmbedIQ1S {
  enum : uint { Weights = 256, Bytes = 50, D = 0, Codes = 2, High = 34 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
    const uint j = (dim % Weights) / 32, e = (dim % 32) / 8, k = dim % 8;
    const uint qh = gguf_u16(block, High + 2 * j);
    return gguf_iq1_value(gguf_half(block, D), (qh >> 12) & 7, block[Codes + 4 * j + e] | ((qh >> (3 * e)) & 7) << 8,
                          k, (qh >> 15) & 1);
  }
};
// block_iq1_m: uchar qs[32] | uchar qh[16] | ushort scales[4], whose top nibbles hold the half d; bit 3 of a qh nibble
// is the negative delta.
struct GgufEmbedIQ1M {
  enum : uint { Weights = 256, Bytes = 56, Codes = 0, High = 32, Scales = 48 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
    const uint j = (dim % Weights) / 32, e = (dim % 32) / 8, k = dim % 8;
    const ushort d = (gguf_u16(block, Scales) >> 12) | ((gguf_u16(block, Scales + 2) >> 8) & 0x00F0) |
                     ((gguf_u16(block, Scales + 4) >> 4) & 0x0F00) | (gguf_u16(block, Scales + 6) & 0xF000);
    const uint s = (gguf_u16(block, Scales + 2 * (j / 2)) >> (6 * (j % 2) + 3 * (e / 2))) & 7;
    const uint h = block[High + 2 * j + e / 2] >> (4 * (e % 2));
    return gguf_iq1_value(as_type<half>(d), s, block[Codes + 4 * j + e] | ((h & 7) << 8), k, h & 8);
  }
};
// block_mxfp4: uchar e | uchar qs[16]. kFP4Values are twice the E2M1 values, hence 2^(e - 128)
// (GGML_E8M0_TO_FP32_HALF).
struct GgufEmbedMXFP4 {
  enum : uint { Weights = 32, Bytes = 17, E = 0, Codes = 1 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights, e = block[E];
    const uchar q = (block[Codes + l % 16] >> (4 * (l / 16))) & 15;
    return float(kFP4Values[q]) * as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23);
  }
};
// The loader's nvfp4 block: uchar scales[W / 16] (E4M3) | float g | uchar codes[W / 2]; scaled as the projections'
// coefficient is.
template <uint W> struct GgufEmbedNVFP4Block {
  enum : uint { Weights = W, Scales = 0, G = W / 16, Codes = G + 4, Bytes = Codes + W / 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = (block[Codes + l / 2] >> (4 * (l % 2))) & 15;
    const float g = as_type<float>(gguf_u32(block, G));
    return float(kFP4Values[q]) * (float(quant_e4m3_pair(block[Scales + l / 16]).x) * (128.0f * g));
  }
};
using GgufEmbedNVFP4 = GgufEmbedNVFP4Block<256>;
using GgufEmbedNVFP464 = GgufEmbedNVFP4Block<64>;
// The loader's fp8 block: float g | uchar values[W] (E4M3).
template <uint W> struct GgufEmbedFloat8 {
  enum : uint { Weights = W, Bytes = QUANT_FP8_VALUES + W, G = 0, Values = QUANT_FP8_VALUES };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    return float(quant_e4m3_pair(block[Values + dim % Weights]).x) * (256.0f * as_type<float>(gguf_u32(block, G)));
  }
};
using GgufEmbedFP8 = GgufEmbedFloat8<256>;
using GgufEmbedFP8128 = GgufEmbedFloat8<128>;
// The loader's mxfp8 block: uchar e (E8M0) | uchar values[32] (E4M3).
struct GgufEmbedMXFP8 {
  enum : uint { Weights = 32, Bytes = 33, E = 0, Values = 1 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    return float(quant_e4m3_pair(block[Values + dim % Weights]).x) * quant_mxfp8_scale(block[E]);
  }
};
// MLX affine {bf16 s, bf16 z, codes}, the codes a little-endian bit string.
template <uint Bits, uint Group> struct GgufEmbedAffine {
  enum : uint { Weights = Group, Bytes = 4 + Group * Bits / 8, S = 0, Z = 2, Codes = 4 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint at = (dim % Weights) * Bits, shift = at % 8;
    device const uchar *codes = block + Codes + at / 8;
    const uint word = uint(codes[0]) | (shift + Bits > 8 ? uint(codes[1]) << 8 : 0u);
    const float code = float((word >> shift) & ((1u << Bits) - 1));
    const float s = float(as_type<bfloat>(ushort(block[S] | (block[S + 1] << 8))));
    const float z = float(as_type<bfloat>(ushort(block[Z] | (block[Z + 1] << 8))));
    return fma(code, s, z);
  }
  // Elements k to k + 7 of a block, k a multiple of 8.
  struct Run {
    ulong codes;
    ushort s, z;
    __attribute__((always_inline)) static Run fetch(device const uchar *block, uint k) {
      static_assert(Bytes % 4 == 0, "affine blocks are whole words");
      static_assert(S == 0 && Z == 2 && Codes == 4, "a block's first word is s | z, its codes follow");
      device const uchar *at = block + Codes + (k % Weights) / 8 * Bits;
      ulong codes = 0;
      if constexpr (Bits == 8) {
        device const uint *words = reinterpret_cast<device const uint *>(at);
        codes = ulong(words[0]) | ulong(words[1]) << 32;
      } else if constexpr (Bits == 4) {
        codes = *reinterpret_cast<device const uint *>(at);
      } else if constexpr (Bits == 2) {
        codes = *reinterpret_cast<device const ushort *>(at);
      } else {
#pragma unroll
        for (uint b = 0; b < Bits; ++b) codes |= ulong(at[b]) << (8 * b);
      }
      const uint scales = *reinterpret_cast<device const uint *>(block);
      return {codes, ushort(scales), ushort(scales >> 16)};
    }
    float operator[](uint i) const {
#pragma clang fp reassociate(off)
      const float code = float(uint(codes >> (i * Bits)) & ((1u << Bits) - 1));
      return fma(code, float(as_type<bfloat>(s)), float(as_type<bfloat>(z)));
    }
  };
};
struct GgufEmbedBF16 {
  enum : uint { Weights = 1, Bytes = 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint) {
    return float(as_type<bfloat>(ushort(block[0] | (block[1] << 8))));
  }
};
struct GgufEmbedF16 {
  enum : uint { Weights = 1, Bytes = 2 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint) {
    return float(gguf_half(block, 0));
  }
};
#define GGUF_EMBED_AFFINE(B)                                                                                       \
  typedef GgufEmbedAffine<B, 32> GgufEmbedAF##B##G32; typedef GgufEmbedAffine<B, 64> GgufEmbedAF##B##G64;        \
  typedef GgufEmbedAffine<B, 128> GgufEmbedAF##B##G128;
GGUF_EMBED_AFFINE(2) GGUF_EMBED_AFFINE(3) GGUF_EMBED_AFFINE(4) GGUF_EMBED_AFFINE(5) GGUF_EMBED_AFFINE(6)
GGUF_EMBED_AFFINE(8)
#undef GGUF_EMBED_AFFINE
// {s with z in its low bits, codes} (metal/abi/QuantFormat.h).
template <uint Bits, uint Group> struct GgufEmbedZeroPoint {
  enum : uint { Weights = Group, Bytes = GgufEmbedAffine<Bits, Group>::Bytes, Meta = 0, Codes = 4 };
  __attribute__((always_inline)) static float decode(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint at = (dim % Weights) * Bits, shift = at % 8;
    device const uchar *codes = block + Codes + at / 8;
    const uint word = uint(codes[0]) | (shift + Bits > 8 ? uint(codes[1]) << 8 : 0u);
    const float code = float((word >> shift) & ((1u << Bits) - 1));
    const uint meta = gguf_u32(block, Meta);
    const float s = as_type<float>(meta & ~QUANT_ZERO_POINT_BITS);
    return fma(code, s, -s * float(meta & QUANT_ZERO_POINT_BITS));
  }
};
#define GGUF_EMBED_ZERO_POINT(B)                                                                                   \
  typedef GgufEmbedZeroPoint<B, 32> GgufEmbedZP##B##G32; typedef GgufEmbedZeroPoint<B, 64> GgufEmbedZP##B##G64;  \
  typedef GgufEmbedZeroPoint<B, 128> GgufEmbedZP##B##G128;
GGUF_EMBED_ZERO_POINT(4) GGUF_EMBED_ZERO_POINT(8)
#undef GGUF_EMBED_ZERO_POINT

// X(kernel name token, struct), the token as kQuantFormats names it.
#define GGUF_QUANTIZED_EMBEDDING_FORMATS(X)                                                                        \
  X(q4k, GgufEmbedQ4K) X(q6k, GgufEmbedQ6K) X(q80, GgufEmbedQ80) X(q5k, GgufEmbedQ5K) X(q3k, GgufEmbedQ3K)        \
  X(q2k, GgufEmbedQ2K) X(q40, GgufEmbedQ40) X(q41, GgufEmbedQ41) X(q50, GgufEmbedQ50) X(q51, GgufEmbedQ51)        \
  X(pq20, GgufEmbedPQ20) X(q20, GgufEmbedQ20) X(iq4nl, GgufEmbedIQ4NL) X(iq4xs, GgufEmbedIQ4XS)                    \
  X(iq3s, GgufEmbedIQ3S) X(iq3xxs, GgufEmbedIQ3XXS) X(iq2xxs, GgufEmbedIQ2XXS) X(iq2xs, GgufEmbedIQ2XS)            \
  X(iq2s, GgufEmbedIQ2S) X(iq1s, GgufEmbedIQ1S) X(iq1m, GgufEmbedIQ1M) X(mxfp4, GgufEmbedMXFP4)                    \
  X(nvfp4, GgufEmbedNVFP4) X(nvfp464, GgufEmbedNVFP464) X(fp8, GgufEmbedFP8) X(fp8128, GgufEmbedFP8128)            \
  X(mxfp8, GgufEmbedMXFP8)                                                                                         \
  X(af2g32, GgufEmbedAF2G32) X(af2g64, GgufEmbedAF2G64) X(af2g128, GgufEmbedAF2G128)                               \
  X(af3g32, GgufEmbedAF3G32) X(af3g64, GgufEmbedAF3G64) X(af3g128, GgufEmbedAF3G128)                               \
  X(af4g32, GgufEmbedAF4G32) X(af4g64, GgufEmbedAF4G64) X(af4g128, GgufEmbedAF4G128)                               \
  X(af5g32, GgufEmbedAF5G32) X(af5g64, GgufEmbedAF5G64) X(af5g128, GgufEmbedAF5G128)                               \
  X(af6g32, GgufEmbedAF6G32) X(af6g64, GgufEmbedAF6G64) X(af6g128, GgufEmbedAF6G128)                               \
  X(af8g32, GgufEmbedAF8G32) X(af8g64, GgufEmbedAF8G64) X(af8g128, GgufEmbedAF8G128)                               \
  X(zp4g32, GgufEmbedZP4G32) X(zp4g64, GgufEmbedZP4G64) X(zp4g128, GgufEmbedZP4G128)                               \
  X(zp8g32, GgufEmbedZP8G32) X(zp8g64, GgufEmbedZP8G64) X(zp8g128, GgufEmbedZP8G128) \
  X(tq10, GgufEmbedTQ10)
#define GGUF_EMBEDDING_FORMATS(X)                                                                                  \
  GGUF_QUANTIZED_EMBEDDING_FORMATS(X) X(bf16, GgufEmbedBF16) X(f16, GgufEmbedF16) X(bf1664, GgufEmbedBF16)         \
  X(f1664, GgufEmbedF16)
#define GGUF_EMBEDDING_ONE(f, F) +1
static_assert(0 GGUF_EMBEDDING_FORMATS(GGUF_EMBEDDING_ONE) == GGUF_FMT_COUNT, "GGUF_EMBEDDING_FORMATS lists every format");
#undef GGUF_EMBEDDING_ONE
#define GGUF_EMBEDDING_RUNS(f, F) static_assert(F::Weights % 8 == 0, #f " blocks hold whole runs of 8 values");
GGUF_QUANTIZED_EMBEDDING_FORMATS(GGUF_EMBEDDING_RUNS)
#undef GGUF_EMBEDDING_RUNS
