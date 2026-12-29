#pragma once
#include "metal/kernels/common/quant_formats.h"

// Decodes one column's group of 32 to half, each value rounded once. Includers must set
// `#pragma clang fp reassociate(off)` first, so that the source order of float operations holds.
template <class F>
inline half2 staged_linear(uint pair, float s, float m) {
  // 0x6400 is half 1024, whose ulp is 1: or-ing a code into its mantissa makes 1024 + code, exactly.
  const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
  if constexpr (F::Zero) return half2(code * s);
  else return half2(fma(code, float2(s), float2(m)));
}
// Direct reads a linear format's codes as they lie: 8-bit ones as bytes, others as the low bits of halves, 2^-24 times
// each, under a scale 2^24 times as large. The code offset is in m.
struct DequantCoef { float2 s, m; };
template <class F, bool Direct = F::Kind == QuantLinear> inline DequantCoef dequant_coef(QuantCoef k) {
  if constexpr (Direct && F::Zero != 0) k.m = -k.s * float(F::Zero);
  if constexpr (Direct && !QuantWideCodes<F>::value) k.s *= 0x1p24f;
  return {k.s, k.m};
}
// The coefficients of chunk q in group j of the meta unit at `m`, for a lane that reads one group in eight.
template <class F> inline DequantCoef dequant_coef_at(device uchar *m, ushort j, typename F::Chunk q) {
  if constexpr (F::OwnScales) return dequant_coef<F>(F::coefAt(m, j));
  else if constexpr (F::ScaleInChunk) return dequant_coef<F>(F::coef(F::loadMeta(m), q));
  else return dequant_coef<F>(F::coef(F::loadMeta(m), j));
}
// Gives a grid's magnitudes, or their products, the signs of chunk q.
template <class F> inline void quant_grid_signs(typename F::Chunk q, thread half4 &lo, thread half4 &hi) {
  lo = select(lo, -lo, bool4(F::negated(q, 0), F::negated(q, 1)));
  hi = select(hi, -hi, bool4(F::negated(q, 2), F::negated(q, 3)));
}
// One chunk c of a group: lo holds elements 4c..4c+3, hi elements 16+4c..16+4c+3.
template <class F, bool Direct = F::Kind == QuantLinear>
inline void dequant_chunk(typename F::Chunk q, DequantCoef k, threadgroup half2 *tl, thread half4 &lo,
                          thread half4 &hi) {
  if constexpr (Direct && QuantWideCodes<F>::value) {
    lo = half4(fma(float4(as_type<uchar4>(q.x)), float4(k.s.x), float4(k.m.x)));
    hi = half4(fma(float4(as_type<uchar4>(q.y)), float4(k.s.y), float4(k.m.y)));
  } else if constexpr (Direct) {
    const uint4 codes = F::codes(q);
    lo = half4(fma(float4(as_type<half4>(codes.xy)), float4(k.s.x), float4(k.m.x)));
    hi = half4(fma(float4(as_type<half4>(codes.zw)), float4(k.s.y), float4(k.m.y)));
  } else if constexpr (F::Kind == QuantLinear) {
    const uint4 p = F::codes(q);
    lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
    hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
  } else if constexpr (F::Kind == QuantCodebook) {   // value * s in Scale, then to half, as the reference rounds it
    typedef typename F::Scale S;
    const uchar4 b = as_type<uchar4>(F::indices(q));
    lo = half4(half2(vec<S, 2>(tl[b.x]) * S(k.s.x)), half2(vec<S, 2>(tl[b.y]) * S(k.s.x)));
    hi = half4(half2(vec<S, 2>(tl[b.z]) * S(k.s.y)), half2(vec<S, 2>(tl[b.w]) * S(k.s.y)));
  } else if constexpr (F::Kind == QuantFP4) {
    const uint idx = F::indices(q);
    const half2 p0 = quant_fp4_pair(idx), p1 = quant_fp4_pair(idx >> 4),
                p2 = quant_fp4_pair(idx >> 8), p3 = quant_fp4_pair(idx >> 12);
    lo = half4(float4(p0.x, p1.x, p2.x, p3.x) * k.s.x);
    hi = half4(float4(p0.y, p1.y, p2.y, p3.y) * k.s.y);
  } else if constexpr (F::Kind == QuantInt8) {
    typedef typename F::Scale S;
    const uint2 v = F::values(q);
    lo = half4(vec<S, 4>(as_type<char4>(v.x)) * S(k.s.x));
    hi = half4(vec<S, 4>(as_type<char4>(v.y)) * S(k.s.y));
  } else if constexpr (F::Kind == QuantFloat8) {   // exact halves times s in float, then to half, as the reference
    const uint2 v = F::values(q);
    lo = half4(float4(quant_e4m3_word(v.x)) * k.s.x);
    hi = half4(float4(quant_e4m3_word(v.y)) * k.s.y);
  } else if constexpr (F::Kind == QuantFloat16) {   // the values times s in float, then to half
    typedef vec<typename F::Value, 2> V2;
    const uint4 v = F::values(q);
    lo = half4(float4(float2(as_type<V2>(v.x)), float2(as_type<V2>(v.y))) * k.s.x);
    hi = half4(float4(float2(as_type<V2>(v.z)), float2(as_type<V2>(v.w))) * k.s.y);
  } else {
    const uint2 w = F::words(q);
    lo = half4(float4(as_type<half4>(F::halves(w.x))) * k.s.x);
    hi = half4(float4(as_type<half4>(F::halves(w.y))) * k.s.y);
    quant_grid_signs<F>(q, lo, hi);
  }
}
template <class F, bool Direct = F::Kind == QuantLinear, class Sink>
inline void dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl, Sink sink) {
  DequantCoef k;
  if constexpr (F::ScaleInChunk) k = dequant_coef<F, Direct>(F::coef(meta, F::chunk(w, 0)));
  else k = dequant_coef<F, Direct>(F::coef(meta, j));
#pragma unroll
  for (ushort c = 0; c < 4; ++c) {
    half4 lo, hi;
    dequant_chunk<F, Direct>(F::chunk(w, c), k, tl, lo, hi);
    sink(c, lo, hi);
  }
}
// Wide reads Q4_K and 8-bit codes directly: a matmul2d tile below 32 rows then leaves the fp64 bound under validation.
template <class F, bool Wide = false>
inline void dequant32(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl,
                      threadgroup half *dst) {
  constexpr bool Direct = Wide && (F::Id == GGUF_FMT_Q4K || QuantWideCodes<F>::value);
  dequant32_chunks<F, Direct>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
    *((threadgroup half4 *)(dst + 4 * c)) = lo; *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi;
  });
}

// Whether other threadgroups of the dispatch write the tile's input rows. Such rows may only be loaded through
// coherent(device) pointers, never as an MPP tensor, whose sources exclude them.
template <class Input> constant constexpr bool kCoherentInput = is_same_v<Input, device coherent(device) bfloat *>;
// `rows` as rows of T, coherent where `rows` is. A cast that names a plain type drops the qualifier silently, and a GPU
// of two dies then reads stale values.
template <class T, class S> inline device const T *input_cast(device const S *rows) {
  return reinterpret_cast<device const T *>(rows);
}
template <class T, class S> inline device coherent(device) const T *input_cast(device coherent(device) const S *rows) {
  return reinterpret_cast<device coherent(device) const T *>(rows);
}
