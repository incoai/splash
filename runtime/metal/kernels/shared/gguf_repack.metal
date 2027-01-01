#pragma clang fp reassociate(off)
#include "metal/abi/GgufRepack.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/moe_expert_chunk.h"
#include <metal_stdlib>

using namespace metal;

// Word w of the little-endian string of 32 slot values of `bits` bits each (1, 2, 4 or 8).
static inline uint gguf_bit_word(thread const uchar *slots, uint bits, uint w) {
  const uint per = 32 / bits;
  uint word = 0;
  for (uint i = 0; i < per; ++i) word |= uint(slots[w * per + i]) << (bits * i);
  return word;
}
static inline void gguf_store_bits(thread const uchar *slots, uint bits, device uchar *dst) {
  for (uint w = 0; w < bits; ++w) ((device uint *)dst)[w] = gguf_bit_word(slots, bits, w);
}
// 4-bit linear codes: word c holds slots 8c..8c+7, pair p at bits 4p (e0) and 16 + 4p (e1).
static inline void gguf_store_pairs(thread const uchar *slots, device uchar *dst) {
  for (uint c = 0; c < 4; ++c) {
    uint word = 0;
    for (uint i = 0; i < 8; ++i) word |= uint(slots[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1));
    ((device uint *)dst)[c] = word;
  }
}
// Four consecutive 4-bit codes, at bits 0, 8, 16 and 24 of x, as a pair word holds them.
static inline uint gguf_nibble_pairs(uint x) {
  return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u);
}
// Pair word c is qs words c and 4 + c; the multiply gathers bit j of qh[4k..4k+3], which goes to slots
// 8 (k % 4) + 4 (k / 4) on.
static inline void gguf_repack_k_words(device const uchar *blk, uint qs_at, bool fifth, uint j, device uchar *out0,
                                       device uchar *out1) {
  device const uint *qs = (device const uint *)(blk + qs_at + (j / 2) * 32);
  uint4 pairs;
  for (uint c = 0; c < 4; ++c)
    pairs[c] = gguf_nibble_pairs((qs[c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) |
               gguf_nibble_pairs((qs[4 + c] >> (4 * (j % 2))) & 0x0F0F0F0Fu) << 8;
  *(device uint4 *)out0 = pairs;
  if (fifth) {
    device const uint *qh = (device const uint *)(blk + 16);
    uint bits = 0;
    for (uint k = 0; k < 8; ++k)
      bits |= ((((qh[k] >> j) & 0x01010101u) * 0x204081u) >> 21 & 0xFu) << (8 * (k % 4) + 4 * (k / 4));
    *(device uint *)out1 = bits;
  }
}
static inline void gguf_copy_k_head(device const uchar *blk, device uchar *meta) {
  device const uint *head = (device const uint *)blk;
  *(device uint4 *)meta = uint4(head[0], head[1], head[2], head[3]);
}
// A uniform Q4_K block's meta unit, o the fp16 nearest its min over s. Any other block gets a NaN scale, which the
// loader refuses.
static inline void gguf_repack_uniform_meta(device const uchar *blk, device uchar *meta) {
  const uint4 head = *(device const packed_uint4 *)blk;
  const half2 d = as_type<half2>(head.x);
  const float min = -float(d.y) * float(head.z & 63);
  const bool scaled = (head.x & 0x7FFFu) != 0;
  const half o = scaled ? half(min / float(d.x)) : 0.0h;
  const bool uniform = quant_uniform_q4k(head.y, head.z, head.w) && (scaled || min == 0.0f);
  *(device ushort2 *)meta = uniform ? ushort2(head.x, as_type<ushort>(o)) : ushort2(0x7E00);
}
// Group j of an MLX affine or zero-point block: element e is code 32 j + e of the bit string at `codes`.
// The planes split each code into low and high bits as the K-quants of the same width do.
static inline void gguf_repack_affine_codes(device const uchar *codes, uint fmt, uint j, device uchar *out0,
                                            device uchar *out1) {
  const uint bits = quant_affine_bits(fmt), low = bits == 8 ? 8 : bits <= 3 ? 2 : 4;
  uchar lo[32], hi[32];
  for (uint e = 0; e < 32; ++e) {
    const uint at = (32 * j + e) * bits, shift = at % 8;
    const uint word = uint(codes[at / 8]) | (shift + bits > 8 ? uint(codes[at / 8 + 1]) << 8 : 0u);
    const uint code = (word >> shift) & ((1u << bits) - 1);
    lo[quant_slot(e)] = code & ((1u << low) - 1);
    hi[quant_slot(e)] = code >> low;
  }
  if (low == 4) gguf_store_pairs(lo, out0); else gguf_store_bits(lo, low, out0);
  if (bits != low) gguf_store_bits(hi, bits - low, out1);
}
// Group j of 4-bit codes, element e in bits 4 (e % 2) of byte e / 2 of the group's 16 bytes.
static inline void gguf_repack_nibbles(device const uchar *codes, uint j, device uchar *out0) {
  uchar lo[32];
  for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (codes[16 * j + e / 2] >> (4 * (e % 2))) & 15;
  gguf_store_bits(lo, 4, out0);
}
// Bytes that start on a halfword.
static inline uint gguf_word_at(device const uchar *p) {
  return as_type<uint>(ushort2(*(device const packed_ushort2 *)p));
}
static inline uint2 gguf_words_at(device const uchar *p) {
  return as_type<uint2>(ushort4(*(device const packed_ushort4 *)p));
}
// The 7 signs of eight elements and the eighth that makes them even, element 4h + 2k + i's at bit 16i + 8k + 4h.
struct GgufXXSSigns { uint words[128]; };
constexpr GgufXXSSigns gguf_xxs_signs() {
  GgufXXSSigns signs{};
  for (uint i = 0; i < 128; ++i)
    for (uint e = 0; e < 7; ++e)
      if (i >> e & 1) signs.words[i] ^= 1u << (16 * (e % 2) + 8 * (e / 2 % 2) + 4 * (e / 4)) ^ 1u << 28;
  return signs;
}
constant constexpr auto kGgufXXSSigns = gguf_xxs_signs();
// The sign word of an IQ3_XXS or IQ2_XXS group: 7 signs of elements 8l..8l+6 at bit 7l, the scale at bit 28.
// Cycle l starts at the scale's bit l and turns at each negated element.
static inline uint gguf_xxs_word(uint native) {
  const uint4 groups = uint4(native, native >> 7, native >> 14, native >> 21) & 127;
  constant const uint *signs = kGgufXXSSigns.words;
  uint word = (signs[groups.x] | signs[groups.y] << 1 | signs[groups.z] << 2 | signs[groups.w] << 3) & ~0xFu;
  word |= native >> 28;
  word ^= word << 4;
  word ^= word << 8;
  return word ^ word << 16;
}
// The d a block starts with, once, with its group 0.
static inline void gguf_copy_d(device const uchar *blk, uint j, device uchar *meta) {
  if (j == 0) *(device ushort *)meta = *(device const ushort *)blk;
}
// The bytes of x's low half and of y's by turns.
static inline uint gguf_byte_turns(uint x, uint y) {
  return (x & 0xFF) | (y & 0xFF) << 8 | (x & 0xFF00) << 8 | (y & 0xFF00) << 16;
}
// A group's 8-bit codes, each with the bits of `flip` turned, into split planes (GGUF_FMT_SPLIT).
static inline void gguf_repack_split(device const uchar *codes, uchar flip, device uchar *leading, device uchar *last) {
  uchar low[32], fifth[32], two[32], third[32];
  for (uint e = 0; e < 32; ++e) {
    const uchar code = codes[e] ^ flip;
    const uint slot = quant_slot(e);
    low[slot] = (code >> 3) & 15, fifth[slot] = code >> 7, two[slot] = code & 3, third[slot] = (code >> 2) & 1;
  }
  gguf_store_pairs(low, leading);
  gguf_store_bits(fifth, 1, leading + 16);
  gguf_store_bits(two, 2, last);
  gguf_store_bits(third, 1, last + 8);
}
// Where group g of row n writes; each plane is [rows / QUANT_TILE_ROWS][units][QUANT_TILE_ROWS].
struct GgufRepackOutput {
  device uchar *out0, *out1, *meta;
};
static inline GgufRepackOutput gguf_repack_output(constant QuantFormat &f, uint G, uint n, uint g,
                                                  device uchar *plane0, device uchar *plane1, device uchar *meta_plane) {
  const uint b = g / f.meta_groups;
  return {plane0 + quant_tile_index(n, g, G) * f.plane0_bytes, plane1 + quant_tile_index(n, g, G) * f.plane1_bytes,
          meta_plane + quant_tile_index(n, b, G / f.meta_groups) * f.meta_bytes};
}
// Group g of rows n and n + 1, which share their codes' bytes, into planes by input. The codes of elements e of a row:
// bits 4 (e % 2) of byte e / 2, or with `halves`, as GGUF's MXFP4 blocks hold them, 4 (e / 16) of byte e % 16.
static inline void gguf_repack_by_input(device const uchar *even, device const uchar *odd, uchar even_e, uchar odd_e,
                                        bool halves, uint G, uint n, uint g, device uchar *plane0, device uchar *meta) {
  const uint block = n / QUANT_INPUT_ROWS * G, row = n % QUANT_INPUT_ROWS;
  device uchar *to = plane0 + ulong(block + g) * 32 * QUANT_INPUT_LINE_BYTES + row / 2;
  for (uint e = 0; e < 32; ++e) {
    const uint byte = halves ? e % 16 : e / 2, shift = halves ? e / 16 * 4 : e % 2 * 4;
    to[e * QUANT_INPUT_LINE_BYTES] = (even[byte] >> shift & 15) | (odd[byte] >> shift & 15) << 4;
  }
  device uchar *exponents = meta + ulong(block + g) * QUANT_INPUT_ROWS + row;
  exponents[0] = even_e;
  exponents[1] = odd_e;
}
// Reads some formats as words or halfwords: a GGUF's tensors start on 8 bytes, a safetensors file's 16-bit rows on 2
// (storedRepackRows), and block sizes are multiples of the unit read.
static inline void gguf_repack_group(device const uchar *row, uint row_bytes, uint layout, uint G, uint n, uint g,
                                     device uchar *plane0, device uchar *plane1, device uchar *meta_plane) {
  const uint fmt = layout & (GGUF_FMT_Q4K_UNIFORM - 1);
  constant QuantFormat &f = kQuantFormats[fmt];
  if (layout & GGUF_FMT_BY_INPUT) {
    device const uchar *even = row + ulong(g) * f.block_bytes, *odd = even + row_bytes;
    if (n % 2 == 0) gguf_repack_by_input(even + 1, odd + 1, *even, *odd, true, G, n, g, plane0, meta_plane);
    return;
  }
  const uint b = g / f.meta_groups, j = g % f.meta_groups;   // native block b holds meta unit b
  device const uchar *blk = row + ulong(b) * f.block_bytes;
  const GgufRepackOutput o = gguf_repack_output(f, G, n, g, plane0, plane1, meta_plane);
  device uchar *out0 = o.out0, *out1 = o.out1, *meta = o.meta;
  if (layout == GGUF_FMT_Q4K_UNIFORM) {
    gguf_repack_k_words(blk, 16, false, j, out0, out1);
    meta = meta_plane + quant_tile_index(n, b, G / f.meta_groups) * QUANT_UNIFORM_META_BYTES;
    if (j == 0) gguf_repack_uniform_meta(blk, meta);
    return;
  }
  if (layout != fmt) {
    const uint unit = f.block_bytes - f.block_elements;   // the codes follow the meta unit
    gguf_repack_split(blk + unit + 32 * j, fmt == GGUF_FMT_Q80 ? 128 : 0,
                      plane0 + quant_tile_index(n, g, G) * QUANT_LEADING_BYTES,
                      plane1 + quant_tile_index(n, g, G) * QUANT_TRAILING_BYTES);
    if (j == 0) for (uint i = 0; i < unit; ++i) meta[i] = blk[i];
    return;
  }
  uchar lo[32], hi[32];   // per slot: the (low) code and its high bits
  if (quant_affine_format(fmt) || quant_zero_point_format(fmt)) {   // affine {s, z, codes}, zero-point {meta, codes}
    gguf_repack_affine_codes(blk + 4, fmt, j, out0, out1);
    if (j == 0) for (uint i = 0; i < 4; ++i) meta[i] = blk[i];
    return;
  }
  switch (fmt) {
    case GGUF_FMT_Q4K:
      gguf_repack_k_words(blk, 16, false, j, out0, out1);
      if (j == 0) gguf_copy_k_head(blk, meta);
      break;
    case GGUF_FMT_Q5K:
      gguf_repack_k_words(blk, 48, true, j, out0, out1);
      if (j == 0) gguf_copy_k_head(blk, meta);
      break;
    case GGUF_FMT_IQ4XS: {
      for (uint l = 0; l < 16; ++l) { const uchar q = blk[8 + 16 * j + l]; lo[quant_slot(l)] = q & 15; lo[quant_slot(16 + l)] = q >> 4; }
      gguf_store_bits(lo, 4, out0);
      if (j == 0) for (uint i = 0; i < 8; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q6K: {
      const uint hb = j / 4, quarter = j % 4;
      for (uint e = 0; e < 32; ++e) {
        lo[quant_slot(e)] = (blk[64 * hb + 32 * (quarter & 1) + e] >> (4 * (quarter >> 1))) & 15;
        hi[quant_slot(e)] = (blk[128 + 32 * hb + e] >> (2 * quarter)) & 3;
      }
      gguf_store_pairs(lo, out0);
      gguf_store_bits(hi, 2, out1);
      if (j == 0) { for (uint i = 0; i < 16; ++i) meta[i] = blk[192 + i]; meta[16] = blk[208]; meta[17] = blk[209]; meta[18] = 0; meta[19] = 0; }
      break;
    }
    case GGUF_FMT_Q3K: {
      const uint hb = j / 4, jj = j % 4;
      for (uint e = 0; e < 32; ++e) {
        lo[quant_slot(e)] = (blk[32 + 32 * hb + e] >> (2 * jj)) & 3;
        hi[quant_slot(e)] = (blk[e] >> j) & 1;
      }
      gguf_store_bits(lo, 2, out0);
      gguf_store_bits(hi, 1, out1);
      if (j == 0) { meta[0] = blk[108]; meta[1] = blk[109]; meta[2] = 0; meta[3] = 0; for (uint i = 0; i < 12; ++i) meta[4 + i] = blk[96 + i]; }
      break;
    }
    case GGUF_FMT_Q80: {
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = blk[2 + e];
      gguf_store_bits(lo, 8, out0);
      meta[0] = blk[0]; meta[1] = blk[1];
      break;
    }
    case GGUF_FMT_Q2K: {   // block_q2_K {scales[16], qs[64], d, dmin}: group j is bits 2 (j % 4) of qs[32 (j / 4)..]
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (blk[16 + 32 * (j / 4) + e] >> (2 * (j % 4))) & 3;
      gguf_store_bits(lo, 2, out0);
      if (j == 0) { for (uint i = 0; i < 4; ++i) meta[i] = blk[80 + i]; for (uint i = 0; i < 16; ++i) meta[4 + i] = blk[i]; }
      break;
    }
    case GGUF_FMT_PQ20: case GGUF_FMT_Q20: {
      // {d, qs}: element e of group j is bits 2 (e % 4) of qs[8 j + e / 4], so qs byte k goes whole to
      // word k / 2 % 2 at bit 16 (k % 2) + 8 (k / 4).
      device const ushort *qs = (device const ushort *)(blk + 2 + 8 * j);
      const uint q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
      *(device uint2 *)out0 = uint2((q0 & 0xFFu) | (q2 & 0xFFu) << 8 | (q0 >> 8) << 16 | (q2 >> 8) << 24,
                                    (q1 & 0xFFu) | (q3 & 0xFFu) << 8 | (q1 >> 8) << 16 | (q3 >> 8) << 24);
      if (j == 0) *(device ushort *)meta = *(device const ushort *)blk;
      break;
    }
    case GGUF_FMT_IQ4NL: case GGUF_FMT_Q40: case GGUF_FMT_Q41: case GGUF_FMT_MXFP4: {   // the meta unit, then qs[16]
      for (uint l = 0; l < 16; ++l) { const uchar q = blk[f.meta_bytes + l]; lo[quant_slot(l)] = q & 15; lo[quant_slot(16 + l)] = q >> 4; }
      if (fmt == GGUF_FMT_Q40 || fmt == GGUF_FMT_Q41) gguf_store_pairs(lo, out0); else gguf_store_bits(lo, 4, out0);
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q50: case GGUF_FMT_Q51: {   // the meta unit, qh[4], then qs[16]: element e's fifth bit is bit e of qh
      device const uchar *qh = blk + f.meta_bytes, *qs = qh + 4;
      for (uint l = 0; l < 16; ++l) { lo[quant_slot(l)] = qs[l] & 15; lo[quant_slot(16 + l)] = qs[l] >> 4; }
      for (uint e = 0; e < 32; ++e) hi[quant_slot(e)] = (qh[e / 8] >> (e % 8)) & 1;
      gguf_store_pairs(lo, out0);
      gguf_store_bits(hi, 1, out1);
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_NVFP4: case GGUF_FMT_NVFP464: {   // {E4M3 scales[16] or [4], g, codes}: the meta unit, then codes
      gguf_repack_nibbles(blk + f.meta_bytes, j, out0);
      if (j == 0) for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];   // the scales and g
      break;
    }
    case GGUF_FMT_FP8: case GGUF_FMT_FP8128: case GGUF_FMT_MXFP8: {
      // The meta unit (FP8's g, MXFP8's e), then E4M3 values.
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = blk[f.meta_bytes + 32 * j + e];
      gguf_store_bits(lo, 8, out0);
      if (j == 0) for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_BF16: case GGUF_FMT_F16: case GGUF_FMT_BF1664: case GGUF_FMT_F1664: {
      // Element e of group j is value 32 j + e. No scale is stored: g = 1.
      device const ushort *values = (device const ushort *)blk + 32 * j;
      for (uint e = 0; e < 32; ++e) ((device ushort *)out0)[quant_slot(e)] = values[e];
      if (j == 0) *((device float *)meta) = 1.0f;
      break;
    }
    case GGUF_FMT_IQ3XXS: {   // {d, qs[64], signs and scales[32]}: entry t covers elements 4t..4t+3
      const uint2 q = gguf_words_at(blk + 2 + 8 * j);
      *(device packed_uint3 *)out0 = uint3(gguf_byte_turns(q.x, q.y), gguf_byte_turns(q.x >> 16, q.y >> 16),
                                           gguf_xxs_word(gguf_word_at(blk + 66 + 4 * j)));
      gguf_copy_d(blk, j, meta);
      break;
    }
    case GGUF_FMT_IQ2XXS: {   // {d, {qs[4], signs and scale}[8]}: entry l covers elements 8l..8l+7
      const uint2 q = gguf_words_at(blk + 2 + 8 * j);
      *(device uint2 *)out0 = uint2(gguf_byte_turns(q.x, q.x >> 16), gguf_xxs_word(q.y));
      gguf_copy_d(blk, j, meta);
      break;
    }
    case GGUF_FMT_IQ2XS:   // {d, qs[32] (16-bit), scales[8]}
      *(device uint2 *)out0 = gguf_words_at(blk + 2 + 8 * j);
      *out1 = blk[66 + j];
      gguf_copy_d(blk, j, meta);
      break;
    case GGUF_FMT_IQ1S:   // {d, qs[32], qh[8] (16-bit)}
      *(device uint *)out0 = gguf_word_at(blk + 2 + 4 * j);
      *(device ushort *)out1 = *(device const ushort *)(blk + 34 + 2 * j);
      gguf_copy_d(blk, j, meta);
      break;
    case GGUF_FMT_IQ1M:   // {qs[32], qh[16], scales[8]}
      *(device uint *)out0 = gguf_word_at(blk + 4 * j);
      *(device ushort *)out1 = *(device const ushort *)(blk + 32 + 2 * j);
      if (j == 0) *(device uint2 *)meta = gguf_words_at(blk + 48);
      break;
    case GGUF_FMT_IQ2S:   // {d, qs[32], signs[32], qh[8], scales[8]}: plane0 the group's qs, then its signs
      *(device uint2 *)out0 = uint2(gguf_word_at(blk + 2 + 4 * j), gguf_word_at(blk + 34 + 4 * j));
      *(device ushort *)out1 = ushort(blk[66 + j] | uint(blk[74 + j]) << 8);
      gguf_copy_d(blk, j, meta);
      break;
    case GGUF_FMT_IQ3S:
    default: {  // IQ3_S: grid entry t covers elements 4t..4t+3 (qs[t], ninth bit t of qh); sign bit e negates element e
      const uint2 q = gguf_words_at(blk + 2 + 8 * j);
      const uint4 chunk(0, 1, 2, 3), signs = uint4(gguf_word_at(blk + 74 + 4 * j)) >> (4 * chunk) & 0x000F000Fu,
                  high = uint4(blk[66 + j]) >> chunk & 0x11, sign = ((signs | signs >> 12) & 0xFF) << (8 * chunk),
                  ninth = ((high | high >> 3) & 3) << (2 * chunk);
      const uint scale = uint(blk[106 + j / 2]) >> (4 * (j % 2)) & 15;
      *(device packed_uint3 *)out0 = uint3(gguf_byte_turns(q.x, q.y), gguf_byte_turns(q.x >> 16, q.y >> 16),
                                           sign.x | sign.y | sign.z | sign.w);
      *(device ushort *)out1 = ushort(ninth.x | ninth.y | ninth.z | ninth.w | scale << 8);
      gguf_copy_d(blk, j, meta);
      break;
    }
  }
}

// The same for an MLX affine, MXFP4 or MXFP8 tensor kept as stored planes; `bytes[p]` is plane p's bytes per row.
// Must give the same bits as repacking the native block built from those planes.
static inline void gguf_repack_stored_group(device const uchar *codes, device const uchar *scales,
                                            device const uchar *biases, constant uint *bytes, uint layout, uint G,
                                            uint n, uint g, device uchar *plane0, device uchar *plane1,
                                            device uchar *meta_plane) {
  const uint fmt = layout & (GGUF_FMT_Q4K_UNIFORM - 1);
  constant QuantFormat &f = kQuantFormats[fmt];
  const uint b = g / f.meta_groups, j = g % f.meta_groups, blocks = G / f.meta_groups;
  const uint codesBytes = bytes[0] / blocks, scaleBytes = bytes[1] / blocks;
  codes += ulong(n) * bytes[0] + ulong(b) * codesBytes;
  scales += ulong(n) * bytes[1] + ulong(b) * scaleBytes;
  if (layout & GGUF_FMT_BY_INPUT) {
    if (n % 2 == 0)
      gguf_repack_by_input(codes, codes + bytes[0], scales[0], scales[bytes[1]], false, G, n, g, plane0, meta_plane);
    return;
  }
  const GgufRepackOutput o = gguf_repack_output(f, G, n, g, plane0, plane1, meta_plane);
  if (quant_affine_format(fmt)) {
    gguf_repack_affine_codes(codes, fmt, j, o.out0, o.out1);
    biases += ulong(n) * bytes[2] + ulong(b) * scaleBytes;
    if (j == 0) for (uint i = 0; i < 2; ++i) { o.meta[i] = scales[i]; o.meta[2 + i] = biases[i]; }
  } else {   // MXFP4's codes or MXFP8's E4M3 values, and the group's exponent
    if (fmt == GGUF_FMT_MXFP8) {
      uchar values[32];
      for (uint e = 0; e < 32; ++e) values[quant_slot(e)] = codes[e];
      gguf_store_bits(values, 8, o.out0);
    } else {
      gguf_repack_nibbles(codes, 0, o.out0);
    }
    o.meta[0] = scales[0];
  }
}

// Native GGUF rows into planes, one thread per row n and 32-wide K group g.
kernel void gguf_repack(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                        constant GgufRepackParams &p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  const uint G = p.input_size / 32;
  if (t >= p.rows * G) return;
  const uint n = t / G, g = t % G;
  gguf_repack_group(src + ulong(n) * p.src_row_bytes, p.src_row_bytes, p.fmt, G, n, g, dst, dst + p.dst_plane1,
                    dst + p.dst_meta);
}

// Streamed experts into their slots. Threads run over one tile's rows first, so that a SIMD group writes consecutive
// units and one threadgroup reads each row's span: plain row order is several times slower past the caches.
kernel void moe_expert_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                            device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                            constant ulong *chunks [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                            uint index [[thread_index_in_threadgroup]]) {
  const uint z = p.first_projection + group.z;
  constant MoeExpertLoadProjection &q = p.projections[z];
  const uint G = q.columns / 32, spans = (G + MOE_EXPERT_LOAD_SPAN - 1) / MOE_EXPERT_LOAD_SPAN;
  const uint n = group.x / spans * QUANT_TILE_ROWS + index % QUANT_TILE_ROWS;
  const uint first = group.x % spans * MOE_EXPERT_LOAD_SPAN, end = min(G, first + MOE_EXPERT_LOAD_SPAN);
  if (n >= q.rows) return;
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[group.y], z);
  const ulong local = c.local;
  device uchar *w0 = c.w0 + local * q.slot_bytes[0], *w1 = c.w1 + local * q.slot_bytes[1],
               *meta = c.meta + local * q.slot_bytes[2];
  device const ulong *at = sources + (ulong(group.y) * 3 + z) * p.source_planes;
  for (uint g = first + index / QUANT_TILE_ROWS; g < end; g += MOE_EXPERT_LOAD_THREADS / QUANT_TILE_ROWS) {
    if (q.stored_bytes[0])
      gguf_repack_stored_group(staging + at[0], staging + at[1], staging + at[2], q.stored_bytes, q.format, G, n, g,
                               w0, w1, meta);
    else
      gguf_repack_group(staging + at[0] + ulong(n) * q.row_bytes, q.row_bytes, q.format, G, n, g, w0, w1, meta);
  }
}
