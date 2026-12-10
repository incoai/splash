// Element-level decoders of the MDGG0001 plane layout (metal/abi/
// QuantFormat.h): [N/64][G][64][plane_bytes] per plane and
// [N/64][G/meta_groups][64][meta_bytes] meta, a group 32 elements in
// lane-owned chunk order. The serial GEMM ports call the weight functions
// per (column, input k); the Metal kernels stage whole blocks for their
// MMAs — the decodes agree element for element.
// Requires the including kernel to provide little-endian byte readers over
// its three plane buffers: w0rd8/16/32, w1rd8/16/32, mrd8/16/32.

uint quant_slot(uint e) { return 8u * ((e >> 2u) & 3u) + 4u * (e >> 4u) + (e & 3u); }

float bf16f2(uint v) { return uintBitsToFloat(v << 16u); }
float fp16f(uint v) {
  const uint s = v >> 15u, e = (v >> 10u) & 31u, m = v & 1023u;
  if (e == 0u) return (s != 0u ? -1.0f : 1.0f) * float(m) * exp2(-24.0f);
  if (e == 31u) return m != 0u ? uintBitsToFloat(0x7fc00000u)
                               : (s != 0u ? -1.0f / 0.0f : 1.0f / 0.0f);
  return (s != 0u ? -1.0f : 1.0f) * (float(m) + 1024.0f) * exp2(float(e) - 25.0f);
}
float mbf16(uint64_t m) { return bf16f2(mrd16(m)); }

// The plane byte offsets of weight column `column`, input group g of K
// inputs, in the [N/64][G][64][bytes] layout.
uint64_t plane_byte(uint column, uint g, uint K, uint plane_bytes, uint64_t inner) {
  return ((uint64_t(column / 64u) * (K / 32u) + g) * 64u + column % 64u) * plane_bytes + inner;
}
uint64_t meta_byte(uint column, uint g, uint K, uint meta_groups, uint meta_bytes) {
  return (uint64_t(column / 64u) * (K / 32u / meta_groups) + g / meta_groups) * 64u * meta_bytes +
         uint64_t(column % 64u) * meta_bytes;
}

// An MLX affine element: b-bit code at slot s of its group, s and z the
// bf16 pair of its meta unit (a meta unit spans meta_groups groups of 32).
// Codes pack as the GGUF formats of that width: 2-bit a bit string in
// plane0; 3-bit low 2 there plus high 1 in plane1; 4-bit interleaved pairs
// in plane0; 5- and 6-bit the 4 low there plus the high bits a bit string
// of the slots in plane1; 8-bit a byte a slot.
uint affine_code(uint column, uint k, uint K, uint bits) {
  const uint g = k / 32u, s = quant_slot(k % 32u);
  if (bits == 8u) return w0rd8(plane_byte(column, g, K, 32u, s));
  uint lo;
  if (bits <= 3u)
    lo = (w0rd32(plane_byte(column, g, K, 8u, 4u * (s / 16u))) >> (2u * (s % 16u))) & 3u;
  else
    lo = (w0rd32(plane_byte(column, g, K, 16u, 4u * (s / 8u))) >>
          (4u * ((s % 8u) / 2u) + 16u * (s % 2u))) & 15u;
  uint hi = 0u;
  if (bits == 3u) {
    hi = (w1rd32(plane_byte(column, g, K, 4u, 0u)) >> s) & 1u;
  } else if (bits > 4u) {
    const uint hb = bits - 4u;
    hi = (w1rd32(plane_byte(column, g, K, hb * 4u, 4u * (hb * s / 32u))) >> ((hb * s) % 32u)) &
         ((1u << hb) - 1u);
  }
  return lo | (hi << (bits == 3u ? 2u : 4u));
}

// value = s * code + z, the bf16 pair of the column's meta unit.
float affine_weight(uint column, uint k, uint K, uint bits, uint meta_groups) {
  const uint code = affine_code(column, k, K, bits);
  const uint64_t m = meta_byte(column, k / 32u, K, meta_groups, 4u);
  return fma(float(code), mbf16(m), mbf16(m + 2u));
}

// A bf16/f16 row's element: 16-bit values, the fp32 scale g of its meta
// unit (meta_groups 8 for the 256-element, 2 for the _64 forms).
float f16_weight(uint column, uint k, uint K, uint meta_groups, bool bf16) {
  const uint g = k / 32u;
  const uint v = w0rd16(plane_byte(column, g, K, 64u, 2u * (k % 32u)));
  const float x = bf16 ? bf16f2(v) : fp16f(v);
  const float scale = uintBitsToFloat(mrd32(meta_byte(column, g, K, meta_groups, 4u)));
  return scale * x;
}

// A Q8_0 row's element: int8 codes, the fp16 scale of its 32-element group.
float q80_weight(uint column, uint k, uint K) {
  const uint g = k / 32u, s = quant_slot(k % 32u);
  const float code = float(int(w0rd8(plane_byte(column, g, K, 32u, s))) - 128);
  return fp16f(mrd16(meta_byte(column, g, K, 1u, 2u))) * code;
}

// A Q4_0 row's element: 4-bit codes - 8, fp16 scale per 32.
float q40_weight(uint column, uint k, uint K) {
  const uint g = k / 32u, s = quant_slot(k % 32u);
  const uint code = (w0rd32(plane_byte(column, g, K, 16u, 4u * (s / 8u))) >>
                     (4u * ((s % 8u) / 2u) + 16u * (s % 2u))) & 15u;
  return fp16f(mrd16(meta_byte(column, g, K, 1u, 2u))) * (float(code) - 8.0f);
}

// A Q4_K row's element: 4-bit codes, the 16-byte block header of its meta
// unit (d | dmin halves, then the 12 packed 6-bit scale/min bytes —
// quant_k4_coef of common/quant_formats.h): value = (d sc) q - dmin mn
// with sc, mn of its 32-group j in the unit's eight.
float q4k_weight(uint column, uint k, uint K) {
  const uint g = k / 32u, s = quant_slot(k % 32u);
  const uint code = (w0rd32(plane_byte(column, g, K, 16u, 4u * (s / 8u))) >>
                     (4u * ((s % 8u) / 2u) + 16u * (s % 2u))) & 15u;
  const uint64_t m = meta_byte(column, g, K, 8u, 16u);
  const uint j = g % 8u;
  uint sc, mn;
  if (j < 4u) {
    const uint sh = 8u * j;
    sc = (mrd32(m + 4u) >> sh) & 63u;
    mn = (mrd32(m + 8u) >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4u), w = mrd32(m + 12u) >> sh;
    sc = (w & 15u) | ((((mrd32(m + 4u) >> sh) >> 6u) & 3u) << 4u);
    mn = ((w >> 4u) & 15u) | ((((mrd32(m + 8u) >> sh) >> 6u) & 3u) << 4u);
  }
  return fma(fp16f(mrd16(m)) * float(sc), float(code), -(fp16f(mrd16(m + 2u)) * float(mn)));
}

// A Q5_K row's element: low 4 bits in plane0 as Q4_K, the fifth bits in
// plane1 (one byte per 8-element chunk, its bit j the fifth bit of code j —
// FmtQ5K of common/quant_formats.h); meta as Q4_K: value = (d sc) q - dmin mn.
float q5k_weight(uint column, uint k, uint K) {
  const uint g = k / 32u, s = quant_slot(k % 32u);
  const uint c = s / 8u, e8 = s % 8u;
  const uint lo = (w0rd32(plane_byte(column, g, K, 16u, 4u * c)) >>
                   (4u * (e8 / 2u) + 16u * (e8 % 2u))) & 15u;
  const uint hi = (w1rd8(plane_byte(column, g, K, 4u, c)) >> e8) & 1u;
  const uint64_t m = meta_byte(column, g, K, 8u, 16u);
  const uint j = g % 8u;
  uint sc, mn;
  if (j < 4u) {
    const uint sh = 8u * j;
    sc = (mrd32(m + 4u) >> sh) & 63u;
    mn = (mrd32(m + 8u) >> sh) & 63u;
  } else {
    const uint sh = 8u * (j - 4u), w = mrd32(m + 12u) >> sh;
    sc = (w & 15u) | ((((mrd32(m + 4u) >> sh) >> 6u) & 3u) << 4u);
    mn = ((w >> 4u) & 15u) | ((((mrd32(m + 8u) >> sh) >> 6u) & 3u) << 4u);
  }
  return fma(fp16f(mrd16(m)) * float(sc), float(lo | (hi << 4u)),
             -(fp16f(mrd16(m + 2u)) * float(mn)));
}

// A Q6_K row's element: low 4 bits in plane0, high 2 in plane1 (a 16-byte
// int8 scale field then half d in the meta unit — FmtQ6K of
// common/quant_formats.h): value = d * sc * (q - 32), sc its 16-group's.
float q6k_weight(uint column, uint k, uint K) {
  const uint g = k / 32u, s = quant_slot(k % 32u);
  const uint c = s / 8u, e8 = s % 8u;
  const uint lo = (w0rd32(plane_byte(column, g, K, 16u, 4u * c)) >>
                   (4u * (e8 / 2u) + 16u * (e8 % 2u))) & 15u;
  const uint hi =
      (w1rd8(plane_byte(column, g, K, 8u, 2u * c + (e8 >> 2u))) >>
       (2u * (e8 & 3u))) &
      3u;
  const uint64_t m = meta_byte(column, g, K, 8u, 20u);
  const uint j = (k % 256u) / 16u;
  const int sc = (int((mrd16(m + (j & ~1u)) >> (8u * (j & 1u))) & 0xffu) << 24) >> 24;
  return fp16f(mrd16(m + 16u)) * float(sc) * (float(lo | (hi << 4u)) - 32.0f);
}
