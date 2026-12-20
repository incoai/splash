#pragma once
#include "metal/kernels/common/quant_formats.h"

// The GGUF tiles' dequantization (kernels/shared/gguf_linear.metal and kernels/shared/moe_gguf.metal, through
// kernels/common/gguf_staged_tile.h and kernels/common/gguf_column_tile.h), shared with the dequantization test.
// Includers set `#pragma clang fp reassociate(off)` first, so the source order of float operations holds here.
// One thread decodes one column's group of 32 (kernels/common/quant_formats.h) to half, each value rounded once, and
// hands it to sink(c, lo, hi) by chunk: lo holds chunk c's pairs 0, 1 (elements 4c..4c+3), hi its pairs 2, 3
// (elements 16+4c..16+4c+3). The staged tiles store the group into their stage (dequant32), the column tile keeps it
// in registers.
template <class F>
inline half2 staged_linear(uint pair, float s, float m) {
  // 0x6400 is half 1024, whose ulp is 1: or-ing a code into its mantissa makes 1024 + code, exactly.
  const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
  if constexpr (F::Zero) return half2(code * s);
  else return half2(fma(code, float2(s), float2(m)));
}
// Prescale linear coefficients for subnormal-half code conversion when F::Zero == 0: F::codes(q) puts unsigned codes
// directly in the low bits of half lanes (exact 2^-24 * code), so scaling s by 2^24 makes fma(code*2^-24, s*2^24, m)
// bit-identical to fma(code, s, m) while eliminating the `| 0x64006400u` and `- half2(1024)` pair per code pair.
template <class F>
inline QuantCoef staged_linear_coef(QuantCoef k) {
  if constexpr (F::Kind == QuantLinear && F::Zero == 0) k.s *= 0x1p24f;
  return k;
}
// One chunk of a group, its coefficients `k` (F::coef of the group's meta and, where its scale is in every chunk, of
// any of its chunks): lo its pairs 0, 1 (elements 4c..4c+3 of a chunk c), hi its pairs 2, 3 (elements 16+4c..16+4c+3),
// each value rounded once to half. The matrix tile decodes the chunk a lane's fragment elements hold alone.
template <class F, bool WideDirect = false, bool Prescaled = false>
inline void dequant_chunk(typename F::Chunk q, QuantCoef k, threadgroup half2 *tl, thread half4 &lo, thread half4 &hi) {
  if constexpr (F::Kind == QuantLinear) {
    if constexpr (WideDirect && QuantWideCodes<F>::value) {
      // 8-bit unsigned affine codes convert directly from uchar4 to float4,
      // matching staged_linear's 1024 + code - 1024 bit for bit without pair unpacking.
      lo = half4(fma(float4(as_type<uchar4>(q.x)), float4(k.s.x), float4(k.m.x)));
      hi = half4(fma(float4(as_type<uchar4>(q.y)), float4(k.s.y), float4(k.m.y)));
    } else if constexpr (F::Zero == 0) {
      const QuantCoef ck = Prescaled ? k : staged_linear_coef<F>(k);
      const uint4 p = F::codes(q);
      lo = half4(fma(float4(as_type<half4>(p.xy)), float4(ck.s.x), float4(ck.m.x)));
      hi = half4(fma(float4(as_type<half4>(p.zw)), float4(ck.s.y), float4(ck.m.y)));
    } else {
      const uint4 p = F::codes(q);
      lo = half4(staged_linear<F>(p.x, k.s.x, k.m.x), staged_linear<F>(p.y, k.s.x, k.m.x));
      hi = half4(staged_linear<F>(p.z, k.s.y, k.m.y), staged_linear<F>(p.w, k.s.y, k.m.y));
    }
  } else if constexpr (F::Kind == QuantCodebook) {   // value * s in Scale, then to half, as the reference rounds it
    typedef typename F::Scale S;
    const uchar4 b = as_type<uchar4>(F::indices(q));
    lo = half4(half2(vec<S, 2>(tl[b.x]) * S(k.s.x)), half2(vec<S, 2>(tl[b.y]) * S(k.s.x)));
    hi = half4(half2(vec<S, 2>(tl[b.z]) * S(k.s.y)), half2(vec<S, 2>(tl[b.w]) * S(k.s.y)));
  } else if constexpr (F::Kind == QuantInt8) {
    typedef typename F::Scale S;
    const uint2 v = F::values(q);
    lo = half4(vec<S, 4>(as_type<char4>(v.x)) * S(k.s.x));
    hi = half4(vec<S, 4>(as_type<char4>(v.y)) * S(k.s.y));
  } else if constexpr (F::Kind == QuantFloat8) {   // exact halves times s in float, then to half, as the reference rounds it
    const uint2 v = F::values(q);
    lo = half4(float4(quant_e4m3_word(v.x)) * k.s.x);
    hi = half4(float4(quant_e4m3_word(v.y)) * k.s.y);
  } else if constexpr (F::Kind == QuantFloat16) {   // the values times s in float, then to half
    typedef vec<typename F::Value, 2> V2;
    const uint4 v = F::values(q);
    lo = half4(float4(float2(as_type<V2>(v.x)), float2(as_type<V2>(v.y))) * k.s.x);
    hi = half4(float4(float2(as_type<V2>(v.z)), float2(as_type<V2>(v.w))) * k.s.y);
  } else {
    const uint2 g = F::grid(q); const uint s = F::signs(q);
    lo = half4(float4(as_type<uchar4>(g.x)) * k.s.x);
    hi = half4(float4(as_type<uchar4>(g.y)) * k.s.y);
    lo = select(lo, -lo, bool4(s & 1, s & 2, s & 4, s & 8));
    hi = select(hi, -hi, bool4(s & 16, s & 32, s & 64, s & 128));
  }
}
template <class F, bool WideDirect = false, class Sink>
inline void dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl, Sink sink) {
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(meta, F::chunk(w, 0)); else k = F::coef(meta, j);
  constexpr bool Prescale = F::Kind == QuantLinear && F::Zero == 0 && !(WideDirect && QuantWideCodes<F>::value);
  if constexpr (Prescale) k = staged_linear_coef<F>(k);
#pragma unroll
  for (ushort c = 0; c < 4; ++c) {
    half4 lo, hi;
    dequant_chunk<F, WideDirect, Prescale>(F::chunk(w, c), k, tl, lo, hi);
    sink(c, lo, hi);
  }
}
// The group into a stage column: chunk c's pairs 0, 1 at dst + 4c, pairs 2, 3 at dst + 16 + 4c.
template <class F, bool WideDirect = false>
inline void dequant32(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl,
                      threadgroup half *dst) {
  dequant32_chunks<F, WideDirect>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
    *((threadgroup half4 *)(dst + 4 * c)) = lo; *((threadgroup half4 *)(dst + 16 + 4 * c)) = hi;
  });
}

// Whether a tile's input comes through a coherent(device) pointer: rows that other threadgroups of its dispatch write,
// the chained MoE passes' intermediate (kernels/shared/moe_gguf.metal). The column and staged tiles then load the rows
// through coherent(device) pointers alone, never as an MPP tensor, whose sources exclude coherent(device).
template <class Input> constant constexpr bool kCoherentInput = is_same_v<Input, device coherent(device) bfloat *>;
// `rows` as rows of T, coherent(device) where `rows` is. The compiler refuses to convert a coherent pointer to a plain
// one, but a cast that names a plain type drops the qualifier silently, and a GPU of two dies then reads stale values.
template <class T, class S> inline device const T *input_cast(device const S *rows) {
  return reinterpret_cast<device const T *>(rows);
}
template <class T, class S> inline device coherent(device) const T *input_cast(device coherent(device) const S *rows) {
  return reinterpret_cast<device coherent(device) const T *>(rows);
}
