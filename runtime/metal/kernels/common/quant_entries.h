#pragma once
#include "metal/kernels/common/quant_formats.h"

// Grid lookup formats read by entry: entry l = 0..3 of a group is elements 8l..8l+7 with one sign index. A chunk is
// half of two entries, so four lanes that share a group by chunk would look every entry up twice.
template <class F> struct QuantEntries { static constexpr constant bool value = false; };
// The scale `d` that decode() multiplies entry l of group j by: the meta unit's, or in IQ1_M the entry's half group's.
template <class F> inline float quant_entry_scale(typename F::Meta m, ushort j, ushort l) {
  if constexpr (F::ScaleInChunk) return float(as_type<half>(m));
  else return F::coef(m, j).s[l / 2];
}

// s times the magnitudes of elements 0..3 (g.xy) and 4..7 (g.zw) as halves, negated where `first` and `second` say so.
inline void quant_signed_entry(uint4 g, bool4 first, bool4 second, float s, thread half4 &lo, thread half4 &hi) {
  lo = half4(float4(as_type<half4>(g.xy)) * s);
  hi = half4(float4(as_type<half4>(g.zw)) * s);
  lo = select(lo, -lo, first);
  hi = select(hi, -hi, second);
}
inline void quant_signed_entry(uint4 g, uint signs, float s, thread half4 &lo, thread half4 &hi) {
  quant_signed_entry(g, bool4(quant_byte_signs(signs, 0), quant_byte_signs(signs, 1)),
                     bool4(quant_byte_signs(signs, 2), quant_byte_signs(signs, 3)), s, lo, hi);
}
// The same of entry l by its group's sign word.
inline void quant_xxs_entry(uint4 g, uint word, ushort l, float s, thread half4 &lo, thread half4 &hi) {
  const uint n = quant_xxs_signs(word) >> l;
  quant_signed_entry(g, bool4(n & 1, n & 1u << 16, n & 1u << 4, n & 1u << 20),
                     bool4(n & 1u << 8, n & 1u << 24, n & 1u << 12, n & 1u << 28),
                     s * float(1 + 2 * (word & 0xF)), lo, hi);
}
template <class F> inline uint4 quant_grid8(uint i) { return uint4(F::halves(2 * i), F::halves(2 * i + 1)); }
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
    const uint grid = ((device uint *)p0)[l & 1] >> (8 * (l >> 1));
    quant_xxs_entry(uint4(FmtIQ3XXS::halves(grid & 0xFF), FmtIQ3XXS::halves((grid >> 16) & 0xFF)),
                    ((device uint *)p0)[2], l, d * 0.25f, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ2XXS> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    quant_xxs_entry(quant_grid8<FmtIQ2XXS>(p0[2 * (l & 1) + (l >> 1)]), ((device uint *)p0)[1], l, d * 0.125f, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ2XS> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *p1, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = *((device ushort *)(p0 + 2 * l)), scale = (uint(*p1) >> (4 * (l >> 1))) & 0xF;
    quant_signed_entry(quant_grid8<FmtIQ2XS>(e & 511), quant_signs7(e >> 9),
                       d * float(1 + 2 * scale) * 0.125f, lo, hi);
  }
};
template <> struct QuantEntries<FmtIQ2S> {
  static constexpr constant bool value = true;
  static void decode(device uchar *p0, device uchar *p1, float d, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = *((device ushort *)p1), scale = (q >> (8 + 4 * (l >> 1))) & 0xF;
    quant_signed_entry(quant_grid8<FmtIQ2S>(p0[l] | ((q >> (2 * l)) & 3) << 8), p0[4 + l],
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
