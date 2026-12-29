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
// Nibbles 0..3 of x at bits 0, 8, 16, 24 to bits 0, 16, 4, 20: four consecutive 4-bit codes in pair-word layout.
static inline uint gguf_nibble_pairs(uint x) {
  return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u);
}
// Packs 4 nibbles at bits 0, 8, 16, 24 into bits 0..15.
static inline uint gguf_pack_nibbles_lo(uint x) {
  return (x & 0xFu) | ((x >> 4) & 0xF0u) | ((x >> 8) & 0xF00u) | ((x >> 12) & 0xF000u);
}
// Packs 4 2-bit values at bits 0, 8, 16, 24 into bits 0..7.
static inline uint gguf_pack_2bit_4(uint x) {
  return (x & 3u) | ((x >> 6) & 0xCu) | ((x >> 12) & 0x30u) | ((x >> 18) & 0xC0u);
}
// Permutes 32 1-bit values (bit e of qh = element e) into chunk-slot bit order.
static inline uint gguf_repack_1bit_32(uint qh) {
  return (qh & 0xFu) | (((qh >> 16) & 0xFu) << 4) | (((qh >> 4) & 0xFu) << 8) | (((qh >> 20) & 0xFu) << 12) |
         (((qh >> 8) & 0xFu) << 16) | (((qh >> 24) & 0xFu) << 20) | (((qh >> 12) & 0xFu) << 24) |
         (qh & 0xF0000000u);
}
static inline uint gguf_load_u32(device const uchar *p, bool aligned4) {
  if (aligned4) return *(device const uint *)p;
  return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
// Packs bit j of each byte in qh[0..31] into chunk-slot bit order.
static inline uint gguf_repack_bitplane_j(device const uchar *qh, uint j, bool aligned4) {
  uint bits = 0;
  for (uint k = 0; k < 8; ++k) {
    const uint w = gguf_load_u32(qh + 4 * k, aligned4);
    bits |= ((((w >> j) & 0x01010101u) * 0x204081u) >> 21 & 0xFu) << (8 * (k % 4) + 4 * (k / 4));
  }
  return bits;
}
// Packs 32 2-bit values at bit offset `shift` of src[0..31] into chunk-slot order (2 words).
static inline uint2 gguf_pack_2bit_group(device const uchar *src, uint shift, bool aligned4) {
  const uint w0 = gguf_pack_2bit_4((gguf_load_u32(src + 0, aligned4) >> shift) & 0x03030303u);
  const uint w1 = gguf_pack_2bit_4((gguf_load_u32(src + 4, aligned4) >> shift) & 0x03030303u);
  const uint w2 = gguf_pack_2bit_4((gguf_load_u32(src + 8, aligned4) >> shift) & 0x03030303u);
  const uint w3 = gguf_pack_2bit_4((gguf_load_u32(src + 12, aligned4) >> shift) & 0x03030303u);
  const uint w4 = gguf_pack_2bit_4((gguf_load_u32(src + 16, aligned4) >> shift) & 0x03030303u);
  const uint w5 = gguf_pack_2bit_4((gguf_load_u32(src + 20, aligned4) >> shift) & 0x03030303u);
  const uint w6 = gguf_pack_2bit_4((gguf_load_u32(src + 24, aligned4) >> shift) & 0x03030303u);
  const uint w7 = gguf_pack_2bit_4((gguf_load_u32(src + 28, aligned4) >> shift) & 0x03030303u);
  return uint2(w0 | (w4 << 8) | (w1 << 16) | (w5 << 24), w2 | (w6 << 8) | (w3 << 16) | (w7 << 24));
}
static inline uint4 gguf_load_u32x4(device const uchar *p, bool aligned4) {
  if ((ulong(p) & 15ul) == 0) return *(device const uint4 *)p;
  return uint4(gguf_load_u32(p + 0, aligned4), gguf_load_u32(p + 4, aligned4),
               gguf_load_u32(p + 8, aligned4), gguf_load_u32(p + 12, aligned4));
}
// Permutes 8 consecutive 4-bit slot values [s0..s7] in bits 0..31 into pair-word layout [s0,s2,s4,s6, s1,s3,s5,s7].
static inline uint gguf_swizzle_pair_word(uint u) {
  u = (u & 0xF00FF00Fu) | ((u & 0x00F000F0u) << 4) | ((u & 0x0F000F00u) >> 4);
  return (u & 0xFF0000FFu) | ((u & 0x0000FF00u) << 8) | ((u & 0x00FF0000u) >> 8);
}
static inline uint4 gguf_repack_nibbles_u4(device const uchar *src, bool aligned4) {
  const uint4 w = gguf_load_u32x4(src, aligned4);
  return uint4((w.x & 0xFFFFu) | (w.z << 16), (w.x >> 16) | (w.z & 0xFFFF0000u),
               (w.y & 0xFFFFu) | (w.w << 16), (w.y >> 16) | (w.w & 0xFFFF0000u));
}
static inline uint4 gguf_repack_affine4_u4(device const uchar *src, bool aligned4) {
  const uint4 u = gguf_repack_nibbles_u4(src, aligned4);
  return uint4(gguf_swizzle_pair_word(u.x), gguf_swizzle_pair_word(u.y),
               gguf_swizzle_pair_word(u.z), gguf_swizzle_pair_word(u.w));
}
static inline void gguf_repack_bytes32_u4x2(device const uchar *src, bool aligned4, thread uint4 &d0, thread uint4 &d1) {
  const uint4 a = gguf_load_u32x4(src + 0, aligned4);
  const uint4 b = gguf_load_u32x4(src + 16, aligned4);
  d0 = uint4(a.x, b.x, a.y, b.y);
  d1 = uint4(a.z, b.z, a.w, b.w);
}
// Repacks 32 8-bit values from src into chunk-slot order (8 words = 32 bytes).
static inline void gguf_repack_bytes32(device const uchar *src, bool aligned4, device uchar *out0) {
  uint4 d0, d1;
  gguf_repack_bytes32_u4x2(src, aligned4, d0, d1);
  device uint4 *dst = (device uint4 *)out0;
  dst[0] = d0;
  dst[1] = d1;
}
// Group j of a Q4_K (qs at byte 16) or Q5_K (qs at 48, with fifth bits) block from its words: a few shifts a word
// instead of a byte load and a pack per element. Pair word c is qs words c and 4 + c; the fifth bits, bit j of
// qh[4k..4k+3] gathered by the multiply, go to slots 8 (k % 4) + 4 (k / 4) on.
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
// Word-level repack of group j of an MLX affine block's codes (`bits` in {2, 3, 4, 5, 6, 8}).
// Group j starts at byte offset 4 * j * bits (always a multiple of 4 bytes from `codes`).
static inline void gguf_repack_affine_bits(device const uchar *codes, uint bits, uint j, bool aligned4,
                                           device uchar *out0, device uchar *out1) {
  device const uchar *src = codes + 4 * j * bits;
  if (bits == 4) {
    *(device uint4 *)out0 = gguf_repack_affine4_u4(src, aligned4);
    return;
  }
  if (bits == 5) {
    const uint v0 = gguf_load_u32(src + 0, aligned4), v1 = gguf_load_u32(src + 4, aligned4),
               v2 = gguf_load_u32(src + 8, aligned4), v3 = gguf_load_u32(src + 12, aligned4),
               v4 = gguf_load_u32(src + 16, aligned4);
    const uint p0[4] = {v0, (v0 >> 20) | (v1 << 12), v1 >> 8, (v1 >> 28) | (v2 << 4)};
    const uint p1[4] = {(v2 >> 16) | (v3 << 16), v3 >> 4, (v3 >> 24) | (v4 << 8), v4 >> 12};
    uint4 pairs;
    uint bits5 = 0;
    for (uint c = 0; c < 4; ++c) {
      const uint a = p0[c] & 0xFFFFFu, b = p1[c] & 0xFFFFFu;
      const uint evA = (a & 0xFu) | ((a >> 6) & 0xF0u), odA = ((a >> 5) & 0xFu) | ((a >> 11) & 0xF0u);
      const uint evB = (b & 0xFu) | ((b >> 6) & 0xF0u), odB = ((b >> 5) & 0xFu) | ((b >> 11) & 0xF0u);
      pairs[c] = evA | (evB << 8) | (odA << 16) | (odB << 24);
      const uint fa = ((((a >> 4) & 0x8421u) * 0x8888u) >> 15) & 0xFu;
      const uint fb = ((((b >> 4) & 0x8421u) * 0x8888u) >> 15) & 0xFu;
      bits5 |= (fa | (fb << 4)) << (8 * c);
    }
    *(device uint4 *)out0 = pairs;
    *(device uint *)out1 = bits5;
    return;
  }
  if (bits == 8) {
    gguf_repack_bytes32(src, aligned4, out0);
    return;
  }
  if (bits == 2) {
    const uint w0 = gguf_load_u32(src + 0, aligned4), w1 = gguf_load_u32(src + 4, aligned4);
    *(device uint2 *)out0 =
        uint2((w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w0 & 0xFF00u) << 8) | ((w1 & 0xFF00u) << 16),
              ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | ((w0 & 0xFF000000u) >> 8) | (w1 & 0xFF000000u));
    return;
  }
  if (bits == 6) {
    const uint v0 = gguf_load_u32(src + 0, aligned4), v1 = gguf_load_u32(src + 4, aligned4),
               v2 = gguf_load_u32(src + 8, aligned4), v3 = gguf_load_u32(src + 12, aligned4),
               v4 = gguf_load_u32(src + 16, aligned4), v5 = gguf_load_u32(src + 20, aligned4);
    const uint p0[4] = {v0, (v0 >> 24) | (v1 << 8), (v1 >> 16) | (v2 << 16), v2 >> 8};
    const uint p1[4] = {v3, (v3 >> 24) | (v4 << 8), (v4 >> 16) | (v5 << 16), v5 >> 8};
    uint4 pairs;
    uint2 hiWords = uint2(0);
    for (uint c = 0; c < 4; ++c) {
      const uint a = p0[c] & 0xFFFFFFu, b = p1[c] & 0xFFFFFFu;
      const uint evA = (a & 0xFu) | ((a >> 8) & 0xF0u), odA = ((a >> 6) & 0xFu) | ((a >> 14) & 0xF0u);
      const uint evB = (b & 0xFu) | ((b >> 8) & 0xF0u), odB = ((b >> 6) & 0xFu) | ((b >> 14) & 0xF0u);
      pairs[c] = evA | (evB << 8) | (odA << 16) | (odB << 24);
      const uint ha = ((a >> 4) & 3u) | (((a >> 10) & 3u) << 2) | (((a >> 16) & 3u) << 4) | (((a >> 22) & 3u) << 6);
      const uint hb = ((b >> 4) & 3u) | (((b >> 10) & 3u) << 2) | (((b >> 16) & 3u) << 4) | (((b >> 22) & 3u) << 6);
      hiWords[c >> 1] |= (ha | (hb << 8)) << (16 * (c & 1));
    }
    *(device uint4 *)out0 = pairs;
    *(device uint2 *)out1 = hiWords;
    return;
  }
  const uint v0 = gguf_load_u32(src + 0, aligned4), v1 = gguf_load_u32(src + 4, aligned4),
             v2 = gguf_load_u32(src + 8, aligned4);
  const uint p0[4] = {v0, v0 >> 12, (v0 >> 24) | (v1 << 8), v1 >> 4};
  const uint p1[4] = {v1 >> 16, (v1 >> 28) | (v2 << 4), v2 >> 8, v2 >> 20};
  uint2 loWords = uint2(0);
  uint bits3 = 0;
  for (uint c = 0; c < 4; ++c) {
    const uint a = p0[c] & 0xFFFu, b = p1[c] & 0xFFFu;
    const uint la = (a & 3u) | (((a >> 3) & 3u) << 2) | (((a >> 6) & 3u) << 4) | (((a >> 9) & 3u) << 6);
    const uint lb = (b & 3u) | (((b >> 3) & 3u) << 2) | (((b >> 6) & 3u) << 4) | (((b >> 9) & 3u) << 6);
    loWords[c >> 1] |= (la | (lb << 8)) << (16 * (c & 1));
    const uint fa = ((a >> 2) & 1u) | (((a >> 5) & 1u) << 1) | (((a >> 8) & 1u) << 2) | (((a >> 11) & 1u) << 3);
    const uint fb = ((b >> 2) & 1u) | (((b >> 5) & 1u) << 1) | (((b >> 8) & 1u) << 2) | (((b >> 11) & 1u) << 3);
    bits3 |= (fa | (fb << 4)) << (8 * c);
  }
  *(device uint2 *)out0 = loWords;
  *(device uint *)out1 = bits3;
}
static inline void gguf_repack_affine_codes(device const uchar *codes, uint fmt, uint j, device uchar *out0,
                                            device uchar *out1) {
  gguf_repack_affine_bits(codes, quant_affine_bits(fmt), j, (ulong(codes) & 3ul) == 0, out0, out1);
}
static inline void gguf_repack_nibbles(device const uchar *codes, uint j, device uchar *out0) {
  device const uchar *src = codes + 16 * j;
  *(device uint4 *)out0 = gguf_repack_nibbles_u4(src, (ulong(src) & 3ul) == 0);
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
  const uint metaShift = ctz(f.meta_groups);
  const uint b = g >> metaShift;
  return {plane0 + quant_tile_index(n, g, G) * f.plane0_bytes, plane1 + quant_tile_index(n, g, G) * f.plane1_bytes,
          meta_plane + quant_tile_index(n, b, G >> metaShift) * f.meta_bytes};
}
// Reads some formats as words or halfwords: a GGUF's tensors start on 8 bytes, a safetensors file's 16-bit rows on 2
// (storedRepackRows), and block sizes are multiples of the unit read.
static inline void gguf_repack_group(device const uchar *row, uint layout, uint G, uint n, uint g, device uchar *plane0,
                                     device uchar *plane1, device uchar *meta_plane) {
  const uint fmt = layout & (GGUF_FMT_Q4K_UNIFORM - 1);
  constant QuantFormat &f = kQuantFormats[fmt];
  const uint metaShift = ctz(f.meta_groups);
  const uint b = g >> metaShift, j = g & (f.meta_groups - 1);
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
  if (quant_affine_format(fmt) || quant_zero_point_format(fmt)) {   // affine {s, z, codes}, zero-point {meta, codes}
    gguf_repack_affine_codes(blk + 4, fmt, j, out0, out1);
    if (j == 0) {
      if ((ulong(blk) & 3ul) == 0) *(device uint *)meta = *(device const uint *)blk;
      else for (uint i = 0; i < 4; ++i) meta[i] = blk[i];
    }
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
      device const uchar *qs = blk + 8 + 16 * j;
      const uint4 w = gguf_load_u32x4(qs, (ulong(qs) & 3ul) == 0);
      uint4 dst;
      for (uint c = 0; c < 4; ++c)
        dst[c] = gguf_pack_nibbles_lo(w[c] & 0x0F0F0F0Fu) | (gguf_pack_nibbles_lo((w[c] >> 4) & 0x0F0F0F0Fu) << 16);
      *(device uint4 *)out0 = dst;
      if (j == 0) {
        const bool aligned4 = (ulong(blk) & 3ul) == 0;
        ((device uint *)meta)[0] = gguf_load_u32(blk + 0, aligned4);
        ((device uint *)meta)[1] = gguf_load_u32(blk + 4, aligned4);
      }
      break;
    }
    case GGUF_FMT_Q6K: {
      const uint hb = j / 4, quarter = j % 4;
      device const uchar *ql = blk + 64 * hb + 32 * (quarter & 1);
      const bool qlAligned4 = (ulong(ql) & 3ul) == 0;
      const uint sLo = 4 * (quarter >> 1);
      uint4 pairs;
      for (uint c = 0; c < 4; ++c) {
        const uint a = gguf_load_u32(ql + 4 * c, qlAligned4);
        const uint b = gguf_load_u32(ql + 16 + 4 * c, qlAligned4);
        pairs[c] = gguf_nibble_pairs((a >> sLo) & 0x0F0F0F0Fu) | (gguf_nibble_pairs((b >> sLo) & 0x0F0F0F0Fu) << 8);
      }
      *(device uint4 *)out0 = pairs;
      device const uchar *qh = blk + 128 + 32 * hb;
      *(device uint2 *)out1 = gguf_pack_2bit_group(qh, 2 * quarter, (ulong(qh) & 3ul) == 0);
      if (j == 0) {
        const bool mAligned4 = (ulong(blk + 192) & 3ul) == 0;
        device uint *dstMeta = (device uint *)meta;
        for (uint w = 0; w < 4; ++w) dstMeta[w] = gguf_load_u32(blk + 192 + 4 * w, mAligned4);
        meta[16] = blk[208]; meta[17] = blk[209]; meta[18] = 0; meta[19] = 0;
      }
      break;
    }
    case GGUF_FMT_Q3K: {
      const uint hb = j / 4, jj = j % 4;
      device const uchar *qs = blk + 32 + 32 * hb;
      *(device uint2 *)out0 = gguf_pack_2bit_group(qs, 2 * jj, (ulong(qs) & 3ul) == 0);
      *(device uint *)out1 = gguf_repack_bitplane_j(blk, j, (ulong(blk) & 3ul) == 0);
      if (j == 0) {
        meta[0] = blk[108]; meta[1] = blk[109]; meta[2] = 0; meta[3] = 0;
        const bool sAligned4 = (ulong(blk + 96) & 3ul) == 0;
        device uint *dstMeta = (device uint *)(meta + 4);
        for (uint w = 0; w < 3; ++w) dstMeta[w] = gguf_load_u32(blk + 96 + 4 * w, sAligned4);
      }
      break;
    }
    case GGUF_FMT_Q80: {
      gguf_repack_bytes32(blk + 2, (ulong(blk + 2) & 3ul) == 0, out0);
      meta[0] = blk[0]; meta[1] = blk[1];
      break;
    }
    case GGUF_FMT_Q2K: {
      device const uchar *qs = blk + 16 + 32 * (j / 4);
      *(device uint2 *)out0 = gguf_pack_2bit_group(qs, 2 * (j % 4), (ulong(qs) & 3ul) == 0);
      if (j == 0) {
        const bool aligned4 = (ulong(blk) & 3ul) == 0;
        device uint *dstMeta = (device uint *)meta;
        dstMeta[0] = gguf_load_u32(blk + 80, aligned4);
        for (uint w = 0; w < 4; ++w) dstMeta[1 + w] = gguf_load_u32(blk + 4 * w, aligned4);
      }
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
    case GGUF_FMT_IQ4NL: case GGUF_FMT_Q40: case GGUF_FMT_Q41: case GGUF_FMT_MXFP4: {
      device const uchar *qs = blk + f.meta_bytes;
      const uint4 w = gguf_load_u32x4(qs, (ulong(qs) & 3ul) == 0);
      uint4 dst;
      if (fmt == GGUF_FMT_Q40 || fmt == GGUF_FMT_Q41) {
        for (uint c = 0; c < 4; ++c)
          dst[c] = gguf_nibble_pairs(w[c] & 0x0F0F0F0Fu) | (gguf_nibble_pairs((w[c] >> 4) & 0x0F0F0F0Fu) << 8);
      } else {
        for (uint c = 0; c < 4; ++c)
          dst[c] = gguf_pack_nibbles_lo(w[c] & 0x0F0F0F0Fu) | (gguf_pack_nibbles_lo((w[c] >> 4) & 0x0F0F0F0Fu) << 16);
      }
      *(device uint4 *)out0 = dst;
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q50: case GGUF_FMT_Q51: {
      device const uchar *qh = blk + f.meta_bytes, *qs = qh + 4;
      const uint4 w = gguf_load_u32x4(qs, (ulong(qs) & 3ul) == 0);
      uint4 dst;
      for (uint c = 0; c < 4; ++c)
        dst[c] = gguf_nibble_pairs(w[c] & 0x0F0F0F0Fu) | (gguf_nibble_pairs((w[c] >> 4) & 0x0F0F0F0Fu) << 8);
      *(device uint4 *)out0 = dst;
      *(device uint *)out1 = gguf_repack_1bit_32(gguf_load_u32(qh, (ulong(qh) & 3ul) == 0));
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_NVFP4: case GGUF_FMT_NVFP464: {
      gguf_repack_nibbles(blk + f.meta_bytes, j, out0);
      if (j == 0) {
        const bool aligned4 = (ulong(blk) & 3ul) == 0;
        device uint *dstMeta = (device uint *)meta;
        const uint words = f.meta_bytes >> 2;
        for (uint w = 0; w < words; ++w) dstMeta[w] = gguf_load_u32(blk + 4 * w, aligned4);
      }
      break;
    }
    case GGUF_FMT_FP8: case GGUF_FMT_FP8128: case GGUF_FMT_MXFP8: {
      device const uchar *vals = blk + f.meta_bytes + 32 * j;
      gguf_repack_bytes32(vals, (ulong(vals) & 3ul) == 0, out0);
      if (j == 0) {
        if (f.meta_bytes == 4) *(device uint *)meta = gguf_load_u32(blk, (ulong(blk) & 3ul) == 0);
        else meta[0] = blk[0];
      }
      break;
    }
    case GGUF_FMT_BF16: case GGUF_FMT_F16: case GGUF_FMT_BF1664: case GGUF_FMT_F1664: {
      device const uchar *src = blk + 64 * j;
      const bool aligned4 = (ulong(src) & 3ul) == 0;
      const uint4 a0 = gguf_load_u32x4(src + 0, aligned4);
      const uint4 a1 = gguf_load_u32x4(src + 16, aligned4);
      const uint4 b0 = gguf_load_u32x4(src + 32, aligned4);
      const uint4 b1 = gguf_load_u32x4(src + 48, aligned4);
      device uint4 *dst = (device uint4 *)out0;
      dst[0] = uint4(a0.xy, b0.xy);
      dst[1] = uint4(a0.zw, b0.zw);
      dst[2] = uint4(a1.xy, b1.xy);
      dst[3] = uint4(a1.zw, b1.zw);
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

// Native GGUF rows into planes, one thread per row n and 32-wide K group g.
kernel void gguf_repack(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                        constant GgufRepackParams &p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  const uint G = p.input_size / 32;
  if (t >= p.rows * G) return;
  const uint n = t / G, g = t % G;
  gguf_repack_group(src + ulong(n) * p.src_row_bytes, p.fmt, G, n, g, dst, dst + p.dst_plane1, dst + p.dst_meta);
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
  const uint tileRowBase = (group.x / spans) * QUANT_TILE_ROWS;
  if (tileRowBase >= q.rows) return;
  const uint first = group.x % spans * MOE_EXPERT_LOAD_SPAN, end = min(G, first + MOE_EXPERT_LOAD_SPAN);
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[group.y], z);
  const ulong local = c.local;
  device uchar *w0 = c.w0 + local * q.slot_bytes[0], *w1 = c.w1 + local * q.slot_bytes[1],
               *meta = c.meta + local * q.slot_bytes[2];
  device const ulong *at = sources + (ulong(group.y) * 3 + z) * p.source_planes;
  static_assert(QUANT_TILE_ROWS == 64 && MOE_EXPERT_LOAD_THREADS == 256 && (MOE_EXPERT_LOAD_SPAN % 8) == 0,
                "moe_expert_load transpose tile assumes 64 rows, 256 threads, and 8-group-aligned spans");
  // Padded to 65 columns so both row-major stores and tile-major loads avoid 32-bank conflicts.
  threadgroup uint4 sh[8][65];
  threadgroup uint shMeta[8][65];
  if (q.stored_bytes[0]) {
    const uint fmt = q.format;
    constant QuantFormat &f = kQuantFormats[fmt];
    const uint metaShift = ctz(f.meta_groups), metaMask = f.meta_groups - 1;
    const uint blocks = G >> metaShift;
    const uint codesBytes = q.stored_bytes[0] / blocks, scaleBytes = q.stored_bytes[1] / blocks;
    const bool affine = quant_affine_format(fmt);
    const uint bits = affine ? quant_affine_bits(fmt) : 0;
    device const uchar *baseCodes = staging + at[0];
    device const uchar *baseScales = staging + at[1];
    device const uchar *baseBiases = affine ? staging + at[2] : nullptr;
    const ulong baseGroupIdxTile = ulong(tileRowBase) * G;
    const ulong baseBlockIdxTile = ulong(tileRowBase) * blocks;
    const bool fast4 = (affine && bits == 4) || fmt == GGUF_FMT_MXFP4;
    if (fast4) {
      const bool codesAligned4 = ((ulong(baseCodes) | q.stored_bytes[0]) & 3ul) == 0;
      const bool metaAligned2 =
          affine && (((ulong(baseScales) | ulong(baseBiases) | q.stored_bytes[1] | q.stored_bytes[2]) & 1ul) == 0);
      const uint gLocalIn = index & 7u, rHalf = index >> 3;
      const uint rowOut = index & 63u, gOut = index >> 6;
      const uint rOut = tileRowBase + rowOut;
      for (uint gBase = first; gBase < end; gBase += 8u) {
        const uint gRead = gBase + gLocalIn;
        for (uint rOff = 0u; rOff < QUANT_TILE_ROWS; rOff += 32u) {
          const uint rLocal = rOff + rHalf;
          const uint r = tileRowBase + rLocal;
          if (r < q.rows && gRead < end) {
            device const uchar *src = baseCodes + ulong(r) * q.stored_bytes[0] + ulong(gRead) * 16ul;
            sh[gLocalIn][rLocal] =
                affine ? gguf_repack_affine4_u4(src, codesAligned4) : gguf_repack_nibbles_u4(src, codesAligned4);
            if (affine) {
              if ((gLocalIn & metaMask) == 0u) {
                const uint bLocal = gLocalIn >> metaShift;
                const uint b = (gBase >> metaShift) + bLocal;
                device const uchar *sPtr = baseScales + ulong(r) * q.stored_bytes[1] + ulong(b) * 2ul;
                device const uchar *zPtr = baseBiases + ulong(r) * q.stored_bytes[2] + ulong(b) * 2ul;
                shMeta[bLocal][rLocal] =
                    metaAligned2 ? (uint(*(device const ushort *)sPtr) | (uint(*(device const ushort *)zPtr) << 16))
                                 : (uint(sPtr[0]) | (uint(sPtr[1]) << 8) | (uint(zPtr[0]) << 16) |
                                    (uint(zPtr[1]) << 24));
              }
            } else {
              shMeta[gLocalIn][rLocal] = uint(baseScales[ulong(r) * q.stored_bytes[1] + gRead]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rOut < q.rows) {
          for (uint gOff = 0u; gOff < 8u; gOff += 4u) {
            const uint gLocal = gOff + gOut;
            const uint g = gBase + gLocal;
            if (g < end) {
              *(device uint4 *)(w0 + (baseGroupIdxTile + ulong(g) * QUANT_TILE_ROWS + rowOut) * 16ul) =
                  sh[gLocal][rowOut];
              if ((g & metaMask) == 0u) {
                const uint bLocal = gLocal >> metaShift;
                const uint b = g >> metaShift;
                device uchar *outMeta = meta + (baseBlockIdxTile + ulong(b) * QUANT_TILE_ROWS + rowOut) * f.meta_bytes;
                if (affine) *(device uint *)outMeta = shMeta[bLocal][rowOut];
                else outMeta[0] = uchar(shMeta[gLocal][rowOut]);
              }
            }
          }
        }
        if (gBase + 8u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      return;
    }
    const bool fast8 = (affine && bits == 8) || fmt == GGUF_FMT_MXFP8;
    if (fast8) {
      const bool codesAligned4 = ((ulong(baseCodes) | q.stored_bytes[0]) & 3ul) == 0;
      const bool metaAligned2 =
          affine && (((ulong(baseScales) | ulong(baseBiases) | q.stored_bytes[1] | q.stored_bytes[2]) & 1ul) == 0);
      const uint gLocalIn = index & 3u, rLocalIn = index >> 2;
      const uint rIn = tileRowBase + rLocalIn;
      const uint rowOut = index & 63u, gOut = index >> 6;
      const uint rOut = tileRowBase + rowOut;
      for (uint gBase = first; gBase < end; gBase += 4u) {
        const uint gRead = gBase + gLocalIn;
        if (rIn < q.rows && gRead < end) {
          uint4 d0, d1;
          gguf_repack_bytes32_u4x2(baseCodes + ulong(rIn) * q.stored_bytes[0] + ulong(gRead) * 32ul, codesAligned4,
                                   d0, d1);
          sh[2u * gLocalIn + 0u][rLocalIn] = d0;
          sh[2u * gLocalIn + 1u][rLocalIn] = d1;
          if ((gLocalIn & metaMask) == 0u) {
            const uint bLocal = gLocalIn >> metaShift;
            const uint b = (gBase >> metaShift) + bLocal;
            if (affine) {
              device const uchar *sPtr = baseScales + ulong(rIn) * q.stored_bytes[1] + ulong(b) * 2ul;
              device const uchar *zPtr = baseBiases + ulong(rIn) * q.stored_bytes[2] + ulong(b) * 2ul;
              shMeta[bLocal][rLocalIn] =
                  metaAligned2 ? (uint(*(device const ushort *)sPtr) | (uint(*(device const ushort *)zPtr) << 16))
                               : (uint(sPtr[0]) | (uint(sPtr[1]) << 8) | (uint(zPtr[0]) << 16) |
                                  (uint(zPtr[1]) << 24));
            } else {
              shMeta[gLocalIn][rLocalIn] = uint(baseScales[ulong(rIn) * q.stored_bytes[1] + gRead]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g = gBase + gOut;
        if (rOut < q.rows && g < end) {
          device uint4 *dst =
              (device uint4 *)(w0 + (baseGroupIdxTile + ulong(g) * QUANT_TILE_ROWS + rowOut) * 32ul);
          dst[0] = sh[2u * gOut + 0u][rowOut];
          dst[1] = sh[2u * gOut + 1u][rowOut];
          if ((g & metaMask) == 0u) {
            const uint bLocal = gOut >> metaShift;
            const uint b = g >> metaShift;
            device uchar *outMeta = meta + (baseBlockIdxTile + ulong(b) * QUANT_TILE_ROWS + rowOut) * f.meta_bytes;
            if (affine) *(device uint *)outMeta = shMeta[bLocal][rowOut];
            else outMeta[0] = uchar(shMeta[gOut][rowOut]);
          }
        }
        if (gBase + 4u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      return;
    }
    const uint n = tileRowBase + index % QUANT_TILE_ROWS;
    if (n >= q.rows) return;
    device const uchar *rowCodes = baseCodes + ulong(n) * q.stored_bytes[0];
    device const uchar *rowScales = baseScales + ulong(n) * q.stored_bytes[1];
    device const uchar *rowBiases = affine ? baseBiases + ulong(n) * q.stored_bytes[2] : nullptr;
    const bool codesAligned4 = ((ulong(rowCodes) & 3ul) == 0) && ((codesBytes & 3u) == 0);
    const bool metaAligned2 = affine && (((ulong(rowScales) | ulong(rowBiases)) & 1ul) == 0) && ((scaleBytes & 1u) == 0);
    const uint rowInTile = n % QUANT_TILE_ROWS;
    const ulong baseGroupIdx = baseGroupIdxTile + rowInTile;
    const ulong baseBlockIdx = baseBlockIdxTile + rowInTile;
    for (uint g = first + index / QUANT_TILE_ROWS; g < end; g += MOE_EXPERT_LOAD_THREADS / QUANT_TILE_ROWS) {
      const uint b = g >> metaShift, j = g & metaMask;
      const ulong groupIdx = baseGroupIdx + ulong(g) * QUANT_TILE_ROWS;
      device uchar *out0 = w0 + groupIdx * f.plane0_bytes;
      device uchar *out1 = w1 + groupIdx * f.plane1_bytes;
      device uchar *outMeta = meta + (baseBlockIdx + ulong(b) * QUANT_TILE_ROWS) * f.meta_bytes;
      device const uchar *cPtr = rowCodes + ulong(b) * codesBytes;
      device const uchar *sPtr = rowScales + ulong(b) * scaleBytes;
      gguf_repack_affine_bits(cPtr, bits, j, codesAligned4, out0, out1);
      if (j == 0) {
        device const uchar *zPtr = rowBiases + ulong(b) * scaleBytes;
        if (metaAligned2)
          *(device uint *)outMeta = uint(*(device const ushort *)sPtr) | (uint(*(device const ushort *)zPtr) << 16);
        else {
          outMeta[0] = sPtr[0]; outMeta[1] = sPtr[1]; outMeta[2] = zPtr[0]; outMeta[3] = zPtr[1];
        }
      }
    }
    return;
  }
  const uint fmt = q.format;
  constant QuantFormat &f = kQuantFormats[fmt];
  const uint metaShift = ctz(f.meta_groups), metaMask = f.meta_groups - 1;
  const uint blocks = G >> metaShift;
  device const uchar *baseNative = staging + at[0];
  const ulong baseGroupIdxTile = ulong(tileRowBase) * G;
  const ulong baseBlockIdxTile = ulong(tileRowBase) * blocks;
  const bool fastNative4 = fmt == GGUF_FMT_Q4K || fmt == GGUF_FMT_IQ4XS || fmt == GGUF_FMT_Q40 ||
                           fmt == GGUF_FMT_Q41 || fmt == GGUF_FMT_IQ4NL || fmt == GGUF_FMT_MXFP4 ||
                           fmt == GGUF_FMT_NVFP4 || fmt == GGUF_FMT_NVFP464;
  if (fastNative4) {
    const uint gLocalIn = index & 7u, rHalf = index >> 3;
    const uint rowOut = index & 63u, gOut = index >> 6;
    const uint rOut = tileRowBase + rowOut;
    for (uint gBase = first; gBase < end; gBase += 8u) {
      const uint gRead = gBase + gLocalIn;
      for (uint rOff = 0u; rOff < QUANT_TILE_ROWS; rOff += 32u) {
        const uint rLocal = rOff + rHalf;
        const uint r = tileRowBase + rLocal;
        if (r < q.rows && gRead < end) {
          const uint b = gRead >> metaShift, j = gRead & metaMask;
          device const uchar *blk = baseNative + ulong(r) * q.row_bytes + ulong(b) * f.block_bytes;
          const bool blkAligned4 = (ulong(blk) & 3ul) == 0;
          if (fmt == GGUF_FMT_Q4K) {
            device const uchar *qs = blk + 16 + (j / 2) * 32;
            uint4 pairs;
            for (uint c = 0; c < 4; ++c)
              pairs[c] = gguf_nibble_pairs((gguf_load_u32(qs + 4 * c, blkAligned4) >> (4 * (j & 1u))) & 0x0F0F0F0Fu) |
                         (gguf_nibble_pairs((gguf_load_u32(qs + 16 + 4 * c, blkAligned4) >> (4 * (j & 1u))) &
                                            0x0F0F0F0Fu)
                          << 8);
            sh[gLocalIn][rLocal] = pairs;
            if (gLocalIn < 4u) shMeta[gLocalIn][rLocal] = gguf_load_u32(blk + 4u * gLocalIn, blkAligned4);
          } else if (fmt == GGUF_FMT_IQ4XS) {
            device const uchar *qs = blk + 8 + 16 * j;
            const uint4 w = gguf_load_u32x4(qs, blkAligned4);
            uint4 dst;
            for (uint c = 0; c < 4; ++c)
              dst[c] = gguf_pack_nibbles_lo(w[c] & 0x0F0F0F0Fu) |
                       (gguf_pack_nibbles_lo((w[c] >> 4) & 0x0F0F0F0Fu) << 16);
            sh[gLocalIn][rLocal] = dst;
            if (gLocalIn < 2u) shMeta[gLocalIn][rLocal] = gguf_load_u32(blk + 4u * gLocalIn, blkAligned4);
          } else if (fmt == GGUF_FMT_NVFP4) {
            device const uchar *src = blk + 20 + 16 * j;
            sh[gLocalIn][rLocal] = gguf_repack_nibbles_u4(src, blkAligned4);
            if (gLocalIn < 5u) shMeta[gLocalIn][rLocal] = gguf_load_u32(blk + 4u * gLocalIn, blkAligned4);
          } else if (fmt == GGUF_FMT_NVFP464) {
            device const uchar *src = blk + 8 + 16 * j;
            sh[gLocalIn][rLocal] = gguf_repack_nibbles_u4(src, blkAligned4);
            const uint bLocal = gLocalIn >> 1;
            shMeta[2u * bLocal + j][rLocal] = gguf_load_u32(blk + 4u * j, blkAligned4);
          } else {
            device const uchar *qs = blk + f.meta_bytes;
            const uint4 w = gguf_load_u32x4(qs, (ulong(qs) & 3ul) == 0);
            uint4 dst;
            if (fmt == GGUF_FMT_Q40 || fmt == GGUF_FMT_Q41) {
              for (uint c = 0; c < 4; ++c)
                dst[c] = gguf_nibble_pairs(w[c] & 0x0F0F0F0Fu) |
                         (gguf_nibble_pairs((w[c] >> 4) & 0x0F0F0F0Fu) << 8);
            } else {
              for (uint c = 0; c < 4; ++c)
                dst[c] = gguf_pack_nibbles_lo(w[c] & 0x0F0F0F0Fu) |
                         (gguf_pack_nibbles_lo((w[c] >> 4) & 0x0F0F0F0Fu) << 16);
            }
            sh[gLocalIn][rLocal] = dst;
            if (f.meta_bytes == 1) shMeta[gLocalIn][rLocal] = uint(blk[0]);
            else if (f.meta_bytes == 2) shMeta[gLocalIn][rLocal] = uint(blk[0]) | (uint(blk[1]) << 8);
            else shMeta[gLocalIn][rLocal] = gguf_load_u32(blk, blkAligned4);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (rOut < q.rows) {
        for (uint gOff = 0u; gOff < 8u; gOff += 4u) {
          const uint gLocal = gOff + gOut;
          const uint g = gBase + gLocal;
          if (g < end) {
            *(device uint4 *)(w0 + (baseGroupIdxTile + ulong(g) * QUANT_TILE_ROWS + rowOut) * 16ul) =
                sh[gLocal][rowOut];
            if ((g & metaMask) == 0u) {
              const uint b = g >> metaShift;
              device uchar *outMeta = meta + (baseBlockIdxTile + ulong(b) * QUANT_TILE_ROWS + rowOut) * f.meta_bytes;
              if (fmt == GGUF_FMT_Q4K) {
                *(device uint4 *)outMeta =
                    uint4(shMeta[0][rowOut], shMeta[1][rowOut], shMeta[2][rowOut], shMeta[3][rowOut]);
              } else if (fmt == GGUF_FMT_IQ4XS) {
                *(device uint2 *)outMeta = uint2(shMeta[0][rowOut], shMeta[1][rowOut]);
              } else if (fmt == GGUF_FMT_NVFP4) {
                device uint *dstMeta = (device uint *)outMeta;
                dstMeta[0] = shMeta[0][rowOut];
                dstMeta[1] = shMeta[1][rowOut];
                dstMeta[2] = shMeta[2][rowOut];
                dstMeta[3] = shMeta[3][rowOut];
                dstMeta[4] = shMeta[4][rowOut];
              } else if (fmt == GGUF_FMT_NVFP464) {
                const uint bLocal = gLocal >> 1;
                *(device uint2 *)outMeta = uint2(shMeta[2u * bLocal][rowOut], shMeta[2u * bLocal + 1u][rowOut]);
              } else if (f.meta_bytes == 1) {
                outMeta[0] = uchar(shMeta[gLocal][rowOut]);
              } else if (f.meta_bytes == 2) {
                *(device ushort *)outMeta = ushort(shMeta[gLocal][rowOut]);
              } else {
                *(device uint *)outMeta = shMeta[gLocal][rowOut];
              }
            }
          }
        }
      }
      if (gBase + 8u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  const bool fastNative8 = fmt == GGUF_FMT_Q80 || fmt == GGUF_FMT_FP8 || fmt == GGUF_FMT_FP8128 || fmt == GGUF_FMT_MXFP8;
  if (fastNative8) {
    const uint gLocalIn = index & 3u, rLocalIn = index >> 2;
    const uint rIn = tileRowBase + rLocalIn;
    const uint rowOut = index & 63u, gOut = index >> 6;
    const uint rOut = tileRowBase + rowOut;
    for (uint gBase = first; gBase < end; gBase += 4u) {
      const uint gRead = gBase + gLocalIn;
      if (rIn < q.rows && gRead < end) {
        const uint b = gRead >> metaShift, j = gRead & metaMask;
        device const uchar *blk = baseNative + ulong(rIn) * q.row_bytes + ulong(b) * f.block_bytes;
        device const uchar *vals = blk + f.meta_bytes + 32 * j;
        uint4 d0, d1;
        gguf_repack_bytes32_u4x2(vals, (ulong(vals) & 3ul) == 0, d0, d1);
        sh[2u * gLocalIn + 0u][rLocalIn] = d0;
        sh[2u * gLocalIn + 1u][rLocalIn] = d1;
        if (fmt == GGUF_FMT_Q80) {
          shMeta[gLocalIn][rLocalIn] = uint(blk[0]) | (uint(blk[1]) << 8);
        } else if (fmt == GGUF_FMT_MXFP8) {
          shMeta[gLocalIn][rLocalIn] = uint(blk[0]);
        } else if (j == 0u) {
          shMeta[0][rLocalIn] = gguf_load_u32(blk, (ulong(blk) & 3ul) == 0);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint g = gBase + gOut;
      if (rOut < q.rows && g < end) {
        device uint4 *dst =
            (device uint4 *)(w0 + (baseGroupIdxTile + ulong(g) * QUANT_TILE_ROWS + rowOut) * 32ul);
        dst[0] = sh[2u * gOut + 0u][rowOut];
        dst[1] = sh[2u * gOut + 1u][rowOut];
        if ((g & metaMask) == 0u) {
          const uint b = g >> metaShift;
          device uchar *outMeta = meta + (baseBlockIdxTile + ulong(b) * QUANT_TILE_ROWS + rowOut) * f.meta_bytes;
          if (fmt == GGUF_FMT_Q80) *(device ushort *)outMeta = ushort(shMeta[gOut][rowOut]);
          else if (fmt == GGUF_FMT_MXFP8) outMeta[0] = uchar(shMeta[gOut][rowOut]);
          else *(device uint *)outMeta = shMeta[0][rowOut];
        }
      }
      if (gBase + 4u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  const uint n = tileRowBase + index % QUANT_TILE_ROWS;
  if (n >= q.rows) return;
  device const uchar *nativeRow = baseNative + ulong(n) * q.row_bytes;
  for (uint g = first + index / QUANT_TILE_ROWS; g < end; g += MOE_EXPERT_LOAD_THREADS / QUANT_TILE_ROWS)
    gguf_repack_group(nativeRow, fmt, G, n, g, w0, w1, meta);
}
