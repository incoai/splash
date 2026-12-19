#pragma once
#include "metal/kernels/common/quant_formats.h"

// The grid lookup formats read by entry. Their planes code eight elements as one: entry l = 0..3 of a group is elements
// 8l..8l+7, with one grid index (IQ3_XXS two, of four elements each) and one sign index or delta, where a chunk
// (quant_formats.h) is half of two entries. Four lanes that share a group by chunk parse and look up every entry twice,
// by entry once.
//   decode(plane0, plane1, d, l, lo, hi): elements 8l..8l+3 and 8l+4..8l+7 of the group, the values dequant_chunk gives
// (kernels/common/gguf_staged.h), with d the scale the group's own codes multiply: the meta unit's half, or in IQ1_M,
// whose groups have none, the scale of the entry's half group.
template <class F> struct QuantEntries { static constexpr constant bool value = false; };
// d of entry l of group j of the meta unit.
template <class F> inline float quant_entry_scale(typename F::Meta m, ushort j, ushort l) {
  if constexpr (F::ScaleInChunk) return float(as_type<half>(m));
  else return F::coef(m, j).s[l / 2];
}

// s times the magnitudes of elements 0..3 (g.x) and 4..7 (g.y), negated where bits 0..7 of `signs` are set.
inline void quant_signed_entry(uint2 g, uint signs, float s, thread half4 &lo, thread half4 &hi) {
  lo = half4(float4(as_type<uchar4>(g.x)) * s);
  hi = half4(float4(as_type<uchar4>(g.y)) * s);
  lo = select(lo, -lo, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
  hi = select(hi, -hi, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
}
// s * (8 * (grid value - 1) +- 1) for the eight grid values 0..2 of a kIQ1SGrid entry, elements 0..3 in the low nibbles
// of its bytes and 4..7 in the high ones.
inline void quant_iq1_entry(uint grid, bool negative, float s, thread half4 &lo, thread half4 &hi) {
  const float m = (negative ? -9.0f : -7.0f) * s;
  lo = half4(fma(float4(as_type<uchar4>(grid & 0x0F0F0F0Fu)), float4(8.0f * s), float4(m)));
  hi = half4(fma(float4(as_type<uchar4>((grid >> 4) & 0x0F0F0F0Fu)), float4(8.0f * s), float4(m)));
}
template <> struct QuantEntries<FmtIQ3XXS> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint base = 4u * (l & 1u) + (l >> 1u);
    const uint sw = uint(*((device ushort *)(p0 + 8u + 2u * (l & 1u)))) >> (4u * (l >> 1u));
    quant_signed_entry(uint2(kIQ3XXSGrid[p0[base]], kIQ3XXSGrid[p0[base + 2u]]),
                       (sw & 0xFu) | ((sw >> 4u) & 0xF0u), d, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ2XXS> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint sw = uint(*((device ushort *)(p0 + 4u + 2u * (l & 1u)))) >> (4u * (l >> 1u));
    quant_signed_entry(as_type<uint2>(kIQ2XXSGrid[p0[2u * (l & 1u) + (l >> 1u)]]),
                       (sw & 0xFu) | ((sw >> 4u) & 0xF0u), d, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ2XS> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *p1, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = *((device ushort *)(p0 + 2 * l)), scale = (uint(*p1) >> (4 * (l >> 1))) & 0xF;
    quant_signed_entry(as_type<uint2>(kIQ2XSGrid[e & 511]), quant_signs7(e >> 9),
                       d * float(1 + 2 * scale) * 0.125f, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ2S> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *p1, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = *((device ushort *)p1), scale = (q >> (8 + 4 * (l >> 1))) & 0xF;
    quant_signed_entry(as_type<uint2>(kIQ2SGrid[p0[l] | ((q >> (2 * l)) & 3) << 8]), p0[4 + l],
                       d * float(1 + 2 * scale) * 0.125f, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ1S> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *p1, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = *((device ushort *)p1);
    quant_iq1_entry(kIQ1SGrid[p0[l] | ((q >> (3 * l)) & 7) << 8], q >> 15, d * float(2 * ((q >> 12) & 7) + 1) * 0.125f,
                    lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ1M> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *p1, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = uint(*((device ushort *)p1)) >> (4 * l);
    quant_iq1_entry(kIQ1SGrid[p0[l] | (q & 7) << 8], q & 8, d, lo, hi);
  }
};
