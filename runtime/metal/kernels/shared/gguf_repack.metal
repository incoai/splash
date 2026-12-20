#pragma clang fp reassociate(off)
#include "metal/abi/GgufRepack.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/moe_expert_chunk.h"
#include <metal_stdlib>

using namespace metal;

// ---- weight preparation: native GGUF rows -> MDGG0001 planes (metal/abi/QuantFormat.h) ----
// One thread per (row n, 32-wide K group g) of a chunk the host staged in image order.
// A group of a format that keeps its native bytes (metal/abi/QuantFormat.h): group j's plane0 and plane1 bytes of
// the block from `at0` and `at1` on, and once per block the meta unit from `atMeta`.
static inline void gguf_copy_native(device const uchar *blk, uint j, constant QuantFormat &f, uint at0, uint at1,
                                    uint atMeta, device uchar *out0, device uchar *out1, device uchar *meta) {
  for (uint i = 0; i < f.plane0_bytes; ++i) out0[i] = blk[at0 + f.plane0_bytes * j + i];
  for (uint i = 0; i < f.plane1_bytes; ++i) out1[i] = blk[at1 + f.plane1_bytes * j + i];
  if (j == 0) for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[atMeta + i];
}
// Load a 32-bit word from a 2-byte aligned pointer (e.g. Q6_K, Q8_0, Q3_K, Q4_0).
static inline uint gguf_load_u32_2b(device const uchar *p) {
  device const ushort *u = (device const ushort *)p;
  return uint(u[0]) | (uint(u[1]) << 16);
}
// Load a 32-bit word from a 1-byte aligned pointer (e.g. MXFP4, MXFP8).
static inline uint gguf_load_u32_1b(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
// Nibbles 0..3 of x at bits 0, 8, 16, 24 to bits 0, 16, 4, 20: four consecutive 4-bit codes as a pair word holds
// them (gguf_store_pairs).
static inline uint gguf_nibble_pairs(uint x) {
  return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u);
}
// Nibbles 0..3 packed in bits 0..15 of x to pair-word bits 0, 16, 4, 20.
static inline uint gguf_nibble_pairs16(uint x) {
  return (x & 0xFu) | ((x & 0xF0u) << 12) | ((x & 0xF00u) >> 4) | ((x & 0xF000u) << 8);
}
// Pack the low 2 bits of each byte in v into one byte: byte k at bits 2k..2k+1.
static inline uint gguf_pack_2bit_4(uint v) {
  return ((v & 0x03030303u) * 0x01041040u) >> 24;
}
// Pack the low 4 bits of each byte in w into bits 0..15 and high 4 bits into bits 16..31.
static inline uint gguf_pack_4bit_split(uint w) {
  const uint lo = (w & 0xFu) | ((w >> 4) & 0xF0u) | ((w >> 8) & 0xF00u) | ((w >> 12) & 0xF000u);
  const uint hi = ((w >> 4) & 0xFu) | ((w >> 8) & 0xF0u) | ((w >> 12) & 0xF00u) | ((w >> 16) & 0xF000u);
  return lo | (hi << 16);
}
// Store 32 consecutive bytes (as 8 uint words s0..s7) into plane0 in quant_slot order.
static inline void gguf_store_bytes_32(uint s0, uint s1, uint s2, uint s3,
                                       uint s4, uint s5, uint s6, uint s7, device uchar *out0) {
  ((device uint4 *)out0)[0] = uint4(s0, s4, s1, s5);
  ((device uint4 *)out0)[1] = uint4(s2, s6, s3, s7);
}
// Pack 32 consecutive 1-bit flags in word `q` (bit e = element e) into quant_slot order.
static inline uint gguf_pack_1bit_32(uint q) {
  uint out = 0;
  for (uint c = 0; c < 4; ++c) {
    out |= ((q >> (4 * c)) & 0xFu) << (8 * c);
    out |= ((q >> (16 + 4 * c)) & 0xFu) << (8 * c + 4);
  }
  return out;
}
// Group j of a Q4_K (qs at byte 16) or Q5_K (qs at 48, with fifth bits) block from its words: a few shifts a word
// instead of a byte load and a pack per element. Pair word c is qs words c and 4 + c; the fifth bits, bit j of
// qh[4k..4k+3] gathered by the multiply, go to slots 8 (k % 4) + 4 (k / 4) on.
static inline void gguf_repack_k_words(device const uchar *blk, uint qs_at, bool fifth, uint j, device uchar *out0,
                                       device uchar *out1, device uchar *meta) {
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
  device const uint *head = (device const uint *)blk;
  if (j == 0) *(device uint4 *)meta = uint4(head[0], head[1], head[2], head[3]);
}
// Group j of an MLX affine (or zero-point) block's codes, from `codes` on, into its planes: element e of group j is code 32 j + e
// of the codes' bit string. The planes keep its low 2 (2, 3 bits) or 4 bits (4, 5, 6) and the rest as Q2_K, Q3_K,
// Q4_K, Q5_K and Q6_K do; 8 bits as Q8_0.
static inline void gguf_repack_affine_codes(device const uchar *codes, uint fmt, uint j, device uchar *out0,
                                            device uchar *out1) {
  const uint bits = quant_affine_bits(fmt);
  if (bits == 4) {
    device const uint *w = (device const uint *)(codes + 16 * j);
    const uint w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    *(device uint4 *)out0 = uint4(
        gguf_nibble_pairs16(w0) | (gguf_nibble_pairs16(w2) << 8),
        gguf_nibble_pairs16(w0 >> 16) | (gguf_nibble_pairs16(w2 >> 16) << 8),
        gguf_nibble_pairs16(w1) | (gguf_nibble_pairs16(w3) << 8),
        gguf_nibble_pairs16(w1 >> 16) | (gguf_nibble_pairs16(w3 >> 16) << 8));
    return;
  }
  if (bits == 8) {
    device const uint *w = (device const uint *)(codes + 32 * j);
    gguf_store_bytes_32(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], out0);
    return;
  }
  if (bits == 2) {
    device const uint *w = (device const uint *)(codes + 8 * j);
    const uint w0 = w[0], w1 = w[1];
    *(device uint2 *)out0 = uint2(
        (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w0 & 0xFF00u) << 8) | ((w1 & 0xFF00u) << 16),
        ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | ((w0 >> 8) & 0xFF0000u) | (w1 & 0xFF000000u));
    return;
  }
  const uint low = bits <= 3 ? 2 : 4, hi_bits = bits - low;
  const uint mask = (1u << bits) - 1u, low_mask = (1u << low) - 1u;
  uint4 lo_words = uint4(0u);
  uint2 hi_words = uint2(0u);
  for (uint c = 0; c < 4; ++c) {
    uint lw = 0u, hw = 0u;
    for (uint i = 0; i < 8; ++i) {
      const uint e = 4u * c + (i & 3u) + ((i >> 2) << 4);
      const uint at = (32u * j + e) * bits, shift = at & 7u, byte_idx = at >> 3;
      const uint word = uint(codes[byte_idx]) | (shift + bits > 8u ? uint(codes[byte_idx + 1]) << 8 : 0u);
      const uint code = (word >> shift) & mask;
      if (low == 4u) lw |= (code & low_mask) << ((i & 1u) * 16u + 4u * (i >> 1));
      else lw |= (code & low_mask) << (2u * i);
      hw |= (code >> low) << (hi_bits * i);
    }
    if (low == 4u) lo_words[c] = lw;
    else lo_words[c >> 1] |= lw << (16u * (c & 1u));
    if (hi_bits == 1u) hi_words.x |= hw << (8u * c);
    else hi_words[c >> 1] |= hw << (16u * (c & 1u));
  }
  if (low == 4u) *(device uint4 *)out0 = lo_words;
  else *(device uint2 *)out0 = lo_words.xy;
  if (hi_bits == 1u) *(device uint *)out1 = hi_words.x;
  else *(device uint2 *)out1 = hi_words;
}
// Group j of 4-bit codes whose element e is in bits 4 (e % 2) of byte e / 2 of the group's 16 bytes from `codes`
// on (NVFP4's, and MXFP4's as MLX packs it).
static inline void gguf_repack_nibbles(device const uchar *codes, uint j, device uchar *out0) {
  device const uint *w = (device const uint *)(codes + 16 * j);
  const uint w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  *(device uint4 *)out0 = uint4((w0 & 0xFFFFu) | (w2 << 16), (w0 >> 16) | (w2 & 0xFFFF0000u),
                                (w1 & 0xFFFFu) | (w3 << 16), (w1 >> 16) | (w3 & 0xFFFF0000u));
}
// Where group g of row n of a tensor of G groups a row in format f writes: its plane0 and plane1 units and its
// block's meta unit, each plane [rows / QUANT_TILE_ROWS][units][QUANT_TILE_ROWS].
struct GgufRepackOutput {
  device uchar *out0, *out1, *meta;
};
static inline GgufRepackOutput gguf_repack_output(constant QuantFormat &f, uint G, uint n, uint g,
                                                  device uchar *plane0, device uchar *plane1, device uchar *meta_plane) {
  const uint b = g / f.meta_groups;
  return {plane0 + quant_tile_index(n, g, G) * f.plane0_bytes, plane1 + quant_tile_index(n, g, G) * f.plane1_bytes,
          meta_plane + quant_tile_index(n, b, G / f.meta_groups) * f.meta_bytes};
}
// Group g (32 wide) of row n of a tensor of G groups a row in format fmt: its native row from `row` on, written
// into its plane0, plane1 and meta planes, each [rows / QUANT_TILE_ROWS][units][QUANT_TILE_ROWS]. Q4_K and Q5_K
// blocks are read as words, Q2_0's, PQ2_0's and the 16-bit formats' as halfwords: their sizes are multiples of
// those, and rows are whole blocks after a tensor start on 8 bytes, in the file (model/GgufFile.cpp) and in the
// staging (pages of buffers bound at offset 0).
static inline void gguf_repack_group(device const uchar *row, uint fmt, uint G, uint n, uint g, device uchar *plane0,
                                     device uchar *plane1, device uchar *meta_plane) {
  constant QuantFormat &f = kQuantFormats[fmt];
  const uint b = g / f.meta_groups, j = g % f.meta_groups;   // native block b holds meta unit b
  device const uchar *blk = row + ulong(b) * f.block_bytes;
  const GgufRepackOutput o = gguf_repack_output(f, G, n, g, plane0, plane1, meta_plane);
  device uchar *out0 = o.out0, *out1 = o.out1, *meta = o.meta;
  if (quant_affine_format(fmt) || quant_zero_point_format(fmt)) {   // MLX affine {s, z, codes}, zero-point {meta, codes}
    gguf_repack_affine_codes(blk + 4, fmt, j, out0, out1);
    if (j == 0) *(device uint *)meta = *(device const uint *)blk;
    return;
  }
  switch (fmt) {
    case GGUF_FMT_Q4K:
      gguf_repack_k_words(blk, 16, false, j, out0, out1, meta);
      break;
    case GGUF_FMT_Q5K:
      gguf_repack_k_words(blk, 48, true, j, out0, out1, meta);
      break;
    case GGUF_FMT_IQ4XS: {
      device const uint *qs = (device const uint *)(blk + 8 + 16 * j);
      *(device uint4 *)out0 = uint4(gguf_pack_4bit_split(qs[0]), gguf_pack_4bit_split(qs[1]),
                                    gguf_pack_4bit_split(qs[2]), gguf_pack_4bit_split(qs[3]));
      if (j == 0) {
        device const uint *hd = (device const uint *)blk;
        *(device uint2 *)meta = uint2(hd[0], hd[1]);
      }
      break;
    }
    case GGUF_FMT_Q6K: {
      const uint hb = j / 4, quarter = j % 4;
      device const uchar *ql = blk + 64 * hb + 32 * (quarter & 1);
      const uint shift = 4 * (quarter >> 1);
      uint4 pairs;
      for (uint c = 0; c < 4; ++c) {
        const uint q0 = gguf_load_u32_2b(ql + 4 * c), q1 = gguf_load_u32_2b(ql + 16 + 4 * c);
        pairs[c] = gguf_nibble_pairs((q0 >> shift) & 0x0F0F0F0Fu) |
                   (gguf_nibble_pairs((q1 >> shift) & 0x0F0F0F0Fu) << 8);
      }
      *(device uint4 *)out0 = pairs;
      device const uchar *qh = blk + 128 + 32 * hb;
      const uint qh_shift = 2 * quarter;
      uint b0 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 0) >> qh_shift);
      uint b1 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 4) >> qh_shift);
      uint b2 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 8) >> qh_shift);
      uint b3 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 12) >> qh_shift);
      uint b4 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 16) >> qh_shift);
      uint b5 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 20) >> qh_shift);
      uint b6 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 24) >> qh_shift);
      uint b7 = gguf_pack_2bit_4(gguf_load_u32_2b(qh + 28) >> qh_shift);
      *(device uint2 *)out1 = uint2(b0 | (b4 << 8) | (b1 << 16) | (b5 << 24),
                                    b2 | (b6 << 8) | (b3 << 16) | (b7 << 24));
      if (j == 0) {
        *(device uint4 *)meta = uint4(gguf_load_u32_2b(blk + 192), gguf_load_u32_2b(blk + 196),
                                      gguf_load_u32_2b(blk + 200), gguf_load_u32_2b(blk + 204));
        ((device uint *)meta)[4] = uint(*(device const ushort *)(blk + 208));
      }
      break;
    }
    case GGUF_FMT_Q3K: {
      const uint hb = j / 4, jj = j % 4;
      device const uchar *qs = blk + 32 + 32 * hb;
      const uint s = 2 * jj;
      uint b0 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 0) >> s);
      uint b1 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 4) >> s);
      uint b2 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 8) >> s);
      uint b3 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 12) >> s);
      uint b4 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 16) >> s);
      uint b5 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 20) >> s);
      uint b6 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 24) >> s);
      uint b7 = gguf_pack_2bit_4(gguf_load_u32_2b(qs + 28) >> s);
      *(device uint2 *)out0 = uint2(b0 | (b4 << 8) | (b1 << 16) | (b5 << 24),
                                    b2 | (b6 << 8) | (b3 << 16) | (b7 << 24));
      uint bits = 0;
      for (uint k = 0; k < 8; ++k)
        bits |= ((((gguf_load_u32_2b(blk + 4 * k) >> j) & 0x01010101u) * 0x204081u) >> 21 & 0xFu) <<
                (8 * (k % 4) + 4 * (k / 4));
      *(device uint *)out1 = bits;
      if (j == 0) {
        *(device uint4 *)meta = uint4(uint(*(device const ushort *)(blk + 108)), gguf_load_u32_2b(blk + 96),
                                      gguf_load_u32_2b(blk + 100), gguf_load_u32_2b(blk + 104));
      }
      break;
    }
    case GGUF_FMT_Q80: {
      gguf_store_bytes_32(gguf_load_u32_2b(blk + 2), gguf_load_u32_2b(blk + 6), gguf_load_u32_2b(blk + 10),
                          gguf_load_u32_2b(blk + 14), gguf_load_u32_2b(blk + 18), gguf_load_u32_2b(blk + 22),
                          gguf_load_u32_2b(blk + 26), gguf_load_u32_2b(blk + 30), out0);
      *(device ushort *)meta = *(device const ushort *)blk;
      break;
    }
    case GGUF_FMT_Q2K: {   // block_q2_K {scales[16], qs[64], d, dmin}: group j is bits 2 (j % 4) of qs[32 (j / 4)..]
      device const uint *qs = (device const uint *)(blk + 16 + 32 * (j / 4));
      const uint s = 2 * (j % 4);
      uint b0 = gguf_pack_2bit_4(qs[0] >> s), b1 = gguf_pack_2bit_4(qs[1] >> s);
      uint b2 = gguf_pack_2bit_4(qs[2] >> s), b3 = gguf_pack_2bit_4(qs[3] >> s);
      uint b4 = gguf_pack_2bit_4(qs[4] >> s), b5 = gguf_pack_2bit_4(qs[5] >> s);
      uint b6 = gguf_pack_2bit_4(qs[6] >> s), b7 = gguf_pack_2bit_4(qs[7] >> s);
      *(device uint2 *)out0 = uint2(b0 | (b4 << 8) | (b1 << 16) | (b5 << 24),
                                    b2 | (b6 << 8) | (b3 << 16) | (b7 << 24));
      if (j == 0) {
        device const uint *sc = (device const uint *)blk;
        ((device uint *)meta)[0] = *(device const uint *)(blk + 80);
        ((device uint *)meta)[1] = sc[0]; ((device uint *)meta)[2] = sc[1];
        ((device uint *)meta)[3] = sc[2]; ((device uint *)meta)[4] = sc[3];
      }
      break;
    }
    case GGUF_FMT_PQ20: case GGUF_FMT_Q20: {   // block_pq2_0 {d, qs[32]}, block_q2_0 {d, qs[16]}: element e of group
                                               // j is bits 2 (e % 4) of qs[8 j + e / 4], so qs byte k goes whole to
                                               // word k / 2 % 2 at bit 16 (k % 2) + 8 (k / 4)
      device const ushort *qs = (device const ushort *)(blk + 2 + 8 * j);
      const uint q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
      *(device uint2 *)out0 = uint2((q0 & 0xFFu) | (q2 & 0xFFu) << 8 | (q0 >> 8) << 16 | (q2 >> 8) << 24,
                                    (q1 & 0xFFu) | (q3 & 0xFFu) << 8 | (q1 >> 8) << 16 | (q3 >> 8) << 24);
      if (j == 0) *(device ushort *)meta = *(device const ushort *)blk;
      break;
    }
    case GGUF_FMT_IQ4NL: case GGUF_FMT_Q40: case GGUF_FMT_Q41: case GGUF_FMT_MXFP4: {   // the meta unit, then qs[16]
      device const uchar *qs = blk + f.meta_bytes;
      const uint q0 = fmt == GGUF_FMT_MXFP4 ? gguf_load_u32_1b(qs + 0) : gguf_load_u32_2b(qs + 0);
      const uint q1 = fmt == GGUF_FMT_MXFP4 ? gguf_load_u32_1b(qs + 4) : gguf_load_u32_2b(qs + 4);
      const uint q2 = fmt == GGUF_FMT_MXFP4 ? gguf_load_u32_1b(qs + 8) : gguf_load_u32_2b(qs + 8);
      const uint q3 = fmt == GGUF_FMT_MXFP4 ? gguf_load_u32_1b(qs + 12) : gguf_load_u32_2b(qs + 12);
      if (fmt == GGUF_FMT_Q40 || fmt == GGUF_FMT_Q41) {
        *(device uint4 *)out0 = uint4(
            gguf_nibble_pairs(q0 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q0 >> 4) & 0x0F0F0F0Fu) << 8),
            gguf_nibble_pairs(q1 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q1 >> 4) & 0x0F0F0F0Fu) << 8),
            gguf_nibble_pairs(q2 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q2 >> 4) & 0x0F0F0F0Fu) << 8),
            gguf_nibble_pairs(q3 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q3 >> 4) & 0x0F0F0F0Fu) << 8));
      } else {
        *(device uint4 *)out0 = uint4(gguf_pack_4bit_split(q0), gguf_pack_4bit_split(q1),
                                      gguf_pack_4bit_split(q2), gguf_pack_4bit_split(q3));
      }
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q50: case GGUF_FMT_Q51: {   // the meta unit, qh[4], then qs[16]: element e's fifth bit is bit e of qh
      device const uchar *qh = blk + f.meta_bytes, *qs = qh + 4;
      const uint q0 = gguf_load_u32_2b(qs + 0), q1 = gguf_load_u32_2b(qs + 4);
      const uint q2 = gguf_load_u32_2b(qs + 8), q3 = gguf_load_u32_2b(qs + 12);
      *(device uint4 *)out0 = uint4(
          gguf_nibble_pairs(q0 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q0 >> 4) & 0x0F0F0F0Fu) << 8),
          gguf_nibble_pairs(q1 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q1 >> 4) & 0x0F0F0F0Fu) << 8),
          gguf_nibble_pairs(q2 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q2 >> 4) & 0x0F0F0F0Fu) << 8),
          gguf_nibble_pairs(q3 & 0x0F0F0F0Fu) | (gguf_nibble_pairs((q3 >> 4) & 0x0F0F0F0Fu) << 8));
      *(device uint *)out1 = gguf_pack_1bit_32(gguf_load_u32_2b(qh));
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_NVFP4: case GGUF_FMT_NVFP464: {   // {E4M3 scales[16] or [4], g, codes}: the meta unit, then codes
      gguf_repack_nibbles(blk + f.meta_bytes, j, out0);
      if (j == 0) for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];   // the scales and g
      break;
    }
    case GGUF_FMT_FP8: case GGUF_FMT_FP8128: case GGUF_FMT_MXFP8: {
      // the meta unit (FP8's g, MXFP8's e), then E4M3 values[256, 128 or 32]
      device const uchar *vals = blk + f.meta_bytes + 32 * j;
      if (fmt == GGUF_FMT_MXFP8) {
        gguf_store_bytes_32(gguf_load_u32_1b(vals + 0), gguf_load_u32_1b(vals + 4), gguf_load_u32_1b(vals + 8),
                            gguf_load_u32_1b(vals + 12), gguf_load_u32_1b(vals + 16), gguf_load_u32_1b(vals + 20),
                            gguf_load_u32_1b(vals + 24), gguf_load_u32_1b(vals + 28), out0);
      } else {
        device const uint *w = (device const uint *)vals;
        gguf_store_bytes_32(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], out0);
      }
      if (j == 0) for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_BF16: case GGUF_FMT_F16: case GGUF_FMT_BF1664: case GGUF_FMT_F1664: {
      // 256 values (64 in the 64-element forms), element e of group j value 32 j + e; no scale: g = 1
      device const uint *values = (device const uint *)(blk + 64 * j);
      for (uint c = 0; c < 4; ++c) {
        ((device uint4 *)out0)[c] = uint4(values[2 * c], values[2 * c + 1],
                                          values[8 + 2 * c], values[8 + 2 * c + 1]);
      }
      if (j == 0) *((device float *)meta) = 1.0f;
      break;
    }
    case GGUF_FMT_IQ3XXS: case GGUF_FMT_IQ2XXS: case GGUF_FMT_IQ2XS:   // {d, qs[64 | 32], signs and scales[32] | scales[8]}
      gguf_copy_native(blk, j, f, 2, 66, 0, out0, out1, meta);
      break;
    case GGUF_FMT_IQ1S:   // {d, qs[32], qh[8] (16-bit)}
      gguf_copy_native(blk, j, f, 2, 34, 0, out0, out1, meta);
      break;
    case GGUF_FMT_IQ1M:   // {qs[32], qh[16], scales[8]}
      gguf_copy_native(blk, j, f, 0, 32, 48, out0, out1, meta);
      break;
    case GGUF_FMT_IQ2S: {   // {d, qs[32], signs[32], qh[8], scales[8]}: plane0 the group's qs, then its signs
      for (uint i = 0; i < 4; ++i) { out0[i] = blk[2 + 4 * j + i]; out0[4 + i] = blk[34 + 4 * j + i]; }
      out1[0] = blk[66 + j]; out1[1] = blk[74 + j];
      if (j == 0) { meta[0] = blk[0]; meta[1] = blk[1]; }
      break;
    }
    case GGUF_FMT_IQ3S:
    default: {  // IQ3_S: grid entry t covers elements 4t..4t+3 (qs[t], ninth bit t of qh); sign bit e negates element e
      device const uchar *qs = blk + 2 + 8 * j;
      const uint qh = blk[66 + j], scale = (blk[106 + j / 2] >> (4 * (j % 2))) & 15;
      const uint sign = gguf_pack_1bit_32(gguf_load_u32_2b(blk + 74 + 4 * j));
      uint4 words;
      for (uint c = 0; c < 4; ++c)
        words[c] = uint(qs[c]) | uint(qs[4 + c]) << 8 | ((sign >> (8 * c)) & 0xFF) << 16 |
                   ((qh >> c) & 1) << 24 | ((qh >> (4 + c)) & 1) << 25 | scale << 26;
      *(device uint4 *)out0 = words;
      if (j == 0) *(device ushort *)meta = *(device const ushort *)blk;
      break;
    }
  }
}

// Group g of row n of an MLX affine, MXFP4 or MXFP8 tensor of G groups a row in format fmt, from its planes as stored
// (model/GgufPreparation.hpp storedPlanes): its codes, scales and biases from `codes`, `scales` and `biases` on,
// `bytes[p]` a row of each, into its planes as gguf_repack_group writes those of the native block that
// readSafetensorsRows (model/GgufPreparation.cpp) builds of them, bit for bit.
static inline void gguf_repack_stored_group(device const uchar *codes, device const uchar *scales,
                                            device const uchar *biases, constant uint *bytes, uint fmt, uint G,
                                            uint n, uint g, device uchar *plane0, device uchar *plane1,
                                            device uchar *meta_plane) {
  constant QuantFormat &f = kQuantFormats[fmt];
  const uint b = g / f.meta_groups, j = g % f.meta_groups, blocks = G / f.meta_groups;
  const uint codesBytes = bytes[0] / blocks, scaleBytes = bytes[1] / blocks;
  codes += ulong(n) * bytes[0] + ulong(b) * codesBytes;
  scales += ulong(n) * bytes[1] + ulong(b) * scaleBytes;
  const GgufRepackOutput o = gguf_repack_output(f, G, n, g, plane0, plane1, meta_plane);
  if (quant_affine_format(fmt)) {
    gguf_repack_affine_codes(codes, fmt, j, o.out0, o.out1);
    biases += ulong(n) * bytes[2] + ulong(b) * scaleBytes;
    if (j == 0) for (uint i = 0; i < 2; ++i) { o.meta[i] = scales[i]; o.meta[2 + i] = biases[i]; }
  } else {   // MXFP4's codes or MXFP8's E4M3 values, and the group's exponent
    if (fmt == GGUF_FMT_MXFP8) {
      device const uint *w = (device const uint *)codes;
      gguf_store_bytes_32(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], o.out0);
    } else {
      gguf_repack_nibbles(codes, 0, o.out0);
    }
    o.meta[0] = scales[0];
  }
}

kernel void gguf_repack(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                        constant GgufRepackParams &p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  const uint G = p.input_size / 32;
  if (t >= p.rows * G) return;
  const uint n = t / G, g = t % G;
  gguf_repack_group(src + ulong(n) * p.src_row_bytes, p.fmt, G, n, g, dst, dst + p.dst_plane1, dst + p.dst_meta);
}

// Streamed experts into their slots (model/ExpertStore.cpp): threadgroup (x, y, z) repacks, as gguf_repack does, the
// (row, 32-wide K group) pairs of one QUANT_TILE_ROWS-row tile and MOE_EXPERT_LOAD_SPAN groups of projection z of job
// y, from the rows the host staged for it, its native rows or its stored planes from staging + its sources on
// (metal/abi/MoE.h), into the planes of slot slots[y], in the chunks of the table at the index after the parameters
// (moe_expert_chunk). Thread i takes row i % QUANT_TILE_ROWS of the tile and every
// (MOE_EXPERT_LOAD_THREADS / QUANT_TILE_ROWS)-th group of the span from i / QUANT_TILE_ROWS: a SIMD group's stores
// are consecutive units of the tile's planes, and each row's span of staged bytes is read by one threadgroup. A grid
// of a pair a thread in row order instead stores 32 units a tile row apart and reads a row from many threadgroups;
// past what the caches hold (a prefill's hundreds of experts) that cost about 4x a copy of the bytes, against
// 1.1-1.4x in this order. The grid's jobs are the host's (an indirect grid it writes in the step before).
kernel void moe_expert_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                            device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                            constant ulong *chunks [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                            uint index [[thread_index_in_threadgroup]]) {
  constant MoeExpertLoadProjection &q = p.projections[group.z];
  const uint G = q.columns / 32, spans = (G + MOE_EXPERT_LOAD_SPAN - 1) / MOE_EXPERT_LOAD_SPAN;
  const uint n = group.x / spans * QUANT_TILE_ROWS + index % QUANT_TILE_ROWS;
  const uint first = group.x % spans * MOE_EXPERT_LOAD_SPAN, end = min(G, first + MOE_EXPERT_LOAD_SPAN);
  if (n >= q.rows) return;
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[group.y], group.z);
  const ulong local = c.local;
  device uchar *w0 = c.w0 + local * q.slot_bytes[0], *w1 = c.w1 + local * q.slot_bytes[1],
               *meta = c.meta + local * q.slot_bytes[2];
  device const ulong *at = sources + (ulong(group.y) * 3 + group.z) * p.source_planes;
  for (uint g = first + index / QUANT_TILE_ROWS; g < end; g += MOE_EXPERT_LOAD_THREADS / QUANT_TILE_ROWS) {
    if (q.stored_bytes[0])
      gguf_repack_stored_group(staging + at[0], staging + at[1], staging + at[2], q.stored_bytes, q.format, G, n, g,
                               w0, w1, meta);
    else
      gguf_repack_group(staging + at[0] + ulong(n) * q.row_bytes, q.format, G, n, g, w0, w1, meta);
  }
}
