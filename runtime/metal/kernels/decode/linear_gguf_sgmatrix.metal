// GGUF decode with simdgroup_matrix on Apple9, whose MMA runs on the FP32 pipe, so other FP32 work is kept to a
// minimum. A request lane's arithmetic does not depend on how many lanes share the threadgroup, nor does its result.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_sg {

template <class F> struct Shape {
  enum : uint {
    Linear = F::Kind == QuantLinear,
    HasMin = Linear && F::Zero == 0,                          // Q4_K, Q5_K, Q4_1, Q5_1, Q2_K, MLX affine: s code + m
    // Linear codes past 127 (MLX affine 8-bit), which enter the MMA as the code itself: no bf16 128 + code holds them
    Wide = QuantWideCodes<F>::value,
    // Chains that start from -160 times the sum of their inputs, so that 160 + code - zero enters the MMA as an exact
    // bf16; also Q2_K's min per 16 inputs.
    Seeded = Linear && (!HasMin || F::Group == 16),
    // bf16 bits of the operand of code 0: 128, or 160 - zero when seeded
    Operand = 0x4300 + (Seeded ? kZeroPointOffset - 128 - F::Zero : 0),
    CG = F::Group == 16 ? 2 : 1,                              // MMA chains per 32 inputs
    CPG = CG * F::Group / 32,                                 // chains per coefficient group
    MinChains = CPG < 2 * CG ? CPG : 2 * CG,                  // chains per term: the group's, at most a span's
    // Spans decoded per coefficient unit: eight groups' worth, or half where the coefficients take twice the storage.
    UnitSpans = F::MetaGroups == 1 ? 1 : CG * (HasMin ? 2 : 1) <= 2 ? 4 : 2,
    J = 2 * UnitSpans * CG / CPG,                             // coefficients per column and unit
  };
  // A coefficient reads its own group's meta unit, so meta units of two or four groups split a coefficient unit: such
  // a format takes only rows of whole 256 inputs here.
  static_assert(F::MetaGroups == 8 || F::MetaGroups == 4 || F::MetaGroups == 2 || F::MetaGroups == 1,
                "a meta unit is one, two, four or eight groups");
  static_assert(UnitSpans * GGUF_TABLE16_SPAN_INPUTS == quant_register_unit(F::Id),
                "the host splits K in the coefficient units of quant_register_unit");
  static_assert(!Wide || (HasMin && !Seeded), "wide codes have a min per group");
  static_assert(F::Group == 16 || (F::Group % 32 == 0 && F::Group <= 32 * F::MetaGroups),
                "a coefficient covers 16 inputs, or whole groups of one meta unit");
  static_assert(CPG >= 1 && 2 * UnitSpans * CG % CPG == 0, "a coefficient unit holds whole coefficient groups");
  // decode reads only the current span's input sums, so the chains of a min or zero-point term must lie in one span.
  static_assert(!(HasMin && !Seeded) || CG == 1, "a min term's chains are 32-input groups");
  static_assert(2 * CG % MinChains == 0, "a min term's chains lie in one span");
};
template <class F> using Coef = metal::conditional_t<Shape<F>::HasMin != 0, float2, float>;
// Coefficients per threadgroup and unit; the kernels that take their format at run time hold the largest set.
template <class F> constant constexpr uint kCoefs = GGUF_TILE_COLUMNS * Shape<F>::J;
static_assert(GGUF_REGISTER_COLUMNS == 2 * 8, "a simdgroup's columns are its two 8-column MMA fragments");
constant constexpr uint kCoefFloat2s = kCoefs<FmtQ4K>;
#define GGUF_SG_COEF_BYTES(F, f) static_assert(kCoefs<F> * sizeof(Coef<F>) <= kCoefFloat2s * sizeof(float2), #f " coefficients fit");
QUANT_REGISTER_FORMATS(GGUF_SG_COEF_BYTES)
#undef GGUF_SG_COEF_BYTES

// The exact bf16 operand of pair f of a chunk.
template <class F>
inline bfloat2 operand(typename F::Chunk ch, uint f, threadgroup const bfloat2 *lut) {
  typedef Shape<F> S;
  if constexpr (F::Kind == QuantLinear && S::Wide) {
    const uint pair = F::codes(ch)[f];
    return bfloat2(float2(pair & 0xFFFFu, pair >> 16));   // exact: bf16 holds every integer to 256
  } else if constexpr (F::Kind == QuantLinear) {
    return as_type<bfloat2>(F::codes(ch)[f] + S::Operand * 0x00010001u);   // Operand in both halves
  } else if constexpr (F::Kind == QuantCodebook) {
    return lut[(F::indices(ch) >> (8 * f)) & 0xFFu];
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 v = F::values(ch);
    return bfloat2(float2(as_type<char2>(ushort((f < 2 ? v.x : v.y) >> (16 * (f & 1))))));
  } else if constexpr (F::Kind == QuantFloat8) {   // exact: an E4M3 value has four significant bits
    const uint2 v = F::values(ch);
    const uint pair = ((f < 2 ? v.x : v.y) >> (16 * (f & 1))) & 0xFFFFu;
    return bfloat2(float2(quant_e4m3_pair(quant_byte_pairs(pair).x)));
  } else if constexpr (F::Kind == QuantFloat16) {   // the bf16 values themselves (quant_register_format)
    static_assert(is_same_v<typename F::Value, bfloat>, "the register tile takes bf16 values only");
    return as_type<bfloat2>(F::values(ch)[f]);
  } else {
    // Bytes, half the load of halves, as the magnitudes convert to bf16 from either.
    const uint2 w = F::words(ch);
    const uchar4 m = as_type<uchar4>(F::bytes(f < 2 ? w.x : w.y));
    const float2 v = float2(f & 1 ? m.zw : m.xy);
    return bfloat2(select(v, -v, F::negated(ch, f)));
  }
}

// What a coefficient is decoded from: its meta unit and, with ScaleInChunk, chunk 0 of its first group.
template <class F> struct CoefSource {
  typename F::Meta meta;
  typename F::Chunk chunk;
};
template <class F>
inline CoefSource<F> coefficient_source(device uchar *w0, device uchar *w1, device uchar *meta, uint plane_tile,
                                        uint groups, uint column, uint u, uint j) {
  typedef Shape<F> S;
  const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG;   // its first chain's 32-input group
  const uint units = groups / F::MetaGroups;
  CoefSource<F> src;
  src.meta = F::loadMeta(meta + ((ulong(plane_tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + column) * F::MetaBytes);
  if constexpr (F::ScaleInChunk) {
    const ulong at = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + column;
    src.chunk = F::loadChunk(w0 + at * F::P0, w1 + at * F::P1, 0);
  }
  return src;
}
// The scale s; with a min, (s, m - 128 s), or (s, m) for wide codes, or (s, m / -160) for a seeded min, whose product
// with the seed is m times the sum of the inputs.
template <class F> inline Coef<F> coefficient(CoefSource<F> src, uint u, uint j) {
  typedef Shape<F> S;
  const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG, h = j * S::CPG % S::CG;
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(src.meta, src.chunk);
  else k = F::coef(src.meta, ushort(g % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  if constexpr (S::HasMin && S::Seeded) return float2(s, m * (-1.0f / kZeroPointOffset));
  else if constexpr (S::HasMin && S::Wide) return float2(s, m);
  else if constexpr (S::HasMin) return float2(s, fma(-128.0f, s, m));
  else return s;
}

// Invert klogical and xt_offset for the four pairs of a 32-input group, in the same order as the table.
inline vec<bfloat, 8> row_fragment(device const bfloat *x, uint width, uint span, uint q, uint fm, uint fn) {
  const uint k = span * GGUF_TABLE16_SPAN_INPUTS + q * 32 + 4 * (fm >> 1) + (fm & 1);
  vec<bfloat, 8> values;
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    device const bfloat *p = x + fn * width + k + 16 * h;
    values[4 * h] = p[0];
    values[4 * h + 1] = p[width];
    values[4 * h + 2] = p[2];
    values[4 * h + 3] = p[width + 2];
  }
  return values;
}

// A threadgroup decodes GGUF_TILE_COLUMNS columns of one segment and K partition tg.y for L request lanes of eight
// rows, into bf16 rows or, for the epilogue GGUF_DECODE_FLOAT32, fp32 ones.
template <class F, uint L, bool Rows = false, bool kLow16 = false>
inline void decode(device const bfloat *table, device const float *sums, device uchar *w0,
                   device uchar *w1, device uchar *meta, device bfloat *out,
                   device coherent(device) float *partials, device atomic_uint *counters,
                   device const bfloat *aux, const GgufDecodeParams p, uint epilogue, uint2 tg, uint tid, uint sg,
                   uint lane, threadgroup const bfloat2 *lut, threadgroup Coef<F> *coefs,
                   threadgroup uint *arrival, device bfloat *low_table = nullptr, device float *low_sums = nullptr,
                   uint32_t low_streams = 0, threadgroup bfloat *low_stage = nullptr) {
  typedef Shape<F> S;
  typedef Coef<F> C;
  static_assert(!Rows || (L == 1 && !S::HasMin && !S::Seeded), "plain rows supply no sums");
  constexpr uint FG = 4 / S::CG;  // fragments per chain
  const uint K = p.input_size, spans = K / GGUF_TABLE16_SPAN_INPUTS, groups = K / 32, splits = p.splits;
  const uint units = spans / S::UnitSpans;
  const uint u0 = tg.y * units / splits, u1 = (tg.y + 1) * units / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn, c = fn / 2;
  const uint base = tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS, plane_tile = base / QUANT_TILE_ROWS,
             plane_row = base % QUANT_TILE_ROWS;
  constexpr uint NC = GGUF_REGISTER_COLUMNS;
  threadgroup C *cu = coefs + sg * NC * S::J;

  // Read through 32-bit indices of whole payloads, which the load itself scales: 64-bit addresses would cost
  // registers. A segment holds far fewer than 2^32 payloads.
  struct Plane0 { uchar b[F::P0]; };
  struct Plane1 { uchar b[F::P1 ? F::P1 : 1]; };
  device Plane0 *g0 = reinterpret_cast<device Plane0 *>(w0);
  device Plane1 *g1 = reinterpret_cast<device Plane1 *>(w1);
  uint span = u0 * S::UnitSpans;
  uint at = (plane_tile * groups + 2 * span) * QUANT_TILE_ROWS + plane_row + fm;
  typename F::Chunk cur[2][2], nxt[2][2];
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      ch[nf][0] = F::loadChunk(g0[at + nf * 8].b, g1[at + nf * 8].b, c);
      ch[nf][1] = F::loadChunk(g0[at + nf * 8 + QUANT_TILE_ROWS].b, g1[at + nf * 8 + QUANT_TILE_ROWS].b, c);
    }
  };
  // Eight rows' inputs of one K per vector; two rows' seeds or 32-input sums per pair.
  device const vec<bfloat, 8> *xt = reinterpret_cast<device const vec<bfloat, 8> *>(table);
  device const float2 *pairs = reinterpret_cast<device const float2 *>(sums);
  const uint tilePairs = uint(table16_sums_per_tile(K)) / 2, sums32 = uint(table16_sums32_offset(K)) / 2;

  float2 acc[L][2];
#pragma unroll
  for (uint r = 0; r < L; ++r) acc[r][0] = acc[r][1] = float2(0);
  load(cur);
  for (uint u = u0; u < u1; ++u) {
    // Each coefficient is decoded once, and every source load is issued before the first decode waits for one.
    constexpr uint I = (NC * S::J + 31) / 32;
    CoefSource<F> src[I];
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J) src[i] = coefficient_source<F>(w0, w1, meta, plane_tile, groups, plane_row + e % NC, u, e / NC);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J) cu[e] = coefficient<F>(src[i], u, e / NC);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint us = 0; us < S::UnitSpans; ++us) {
      const bool more = us + 1 < S::UnitSpans || u + 1 < u1;
      at += 2 * QUANT_TILE_ROWS;
      if (more) load(nxt);
#pragma unroll
      for (uint q = 0; q < 2; ++q) {
        bfloat2 a[2][4];
        C cs[S::CG][2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
          for (uint f = 0; f < 4; ++f) a[nf][f] = operand<F>(cur[nf][q], f, lut);
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];
        }
        // Whether this 32-input group of the table closes a term's inputs, a coefficient group or its span.
        const bool closes = ((us * 2 + q) * S::CG + S::CG) % S::MinChains == 0;
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          const vec<bfloat, 8> bq = Rows ? row_fragment(table, K, span, q, fm, fn)
                                         : xt[span * (GGUF_TABLE16_SPAN_VALUES / 8) + r * K + (8 * q + fm) * 4 + c];
          float2 sum = float2(0), seed[S::CG];
          if ((S::HasMin || S::Seeded) && S::CG == 1 && closes) {
            // The sum of the term's inputs: this 32-input sum and, closing a term of 64 inputs, the span's other.
            sum = pairs[span * (GGUF_TABLE16_SPAN_SUMS / 2) + (sums32 + r * tilePairs + q * 4 + c)];
#pragma unroll
            for (uint t = 1; t < S::MinChains; ++t) {
              const int earlier = int(q) - int(t);   // an earlier 32-input group of the span
              sum += pairs[span * (GGUF_TABLE16_SPAN_SUMS / 2) + (sums32 + r * tilePairs + c + earlier * 4)];
            }
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h)   // a 16-input chain's seed from the table, a term's once from its sum
            seed[h] = !S::Seeded ? float2(0)
                      : S::CG == 2 ? pairs[span * (GGUF_TABLE16_SPAN_SEEDS / 2) + (r * tilePairs + (2 * q + h) * 4 + c)]
                                   : -float(kZeroPointOffset) * sum;
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) {
#pragma unroll
            for (uint nf = 0; nf < 2; ++nf) {
              float2 dot = seed[h];
              // Counted from 0: with function constants the compiler leaves a loop whose bounds depend on an outer
              // loop's variable rolled, with its fragments in thread memory.
#pragma unroll
              for (uint f = 0; f < FG; ++f)
                sgmatrix::mma_acc<bfloat>(dot, a[nf][h * FG + f],
                                          reinterpret_cast<thread const bfloat2 *>(&bq)[h * FG + f]);
              if constexpr (S::HasMin) {
                acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                if (S::Seeded || closes) acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
              } else {
                acc[r][nf] = fma(dot, float(cs[h][nf]), acc[r][nf]);
              }
            }
          }
        }
      }
      ++span;
      if (more) {
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) cur[nf][0] = nxt[nf][0], cur[nf][1] = nxt[nf][1];
      }
    }
  }
  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float v) {
    gguf_decode_store(out, v, aux, ulong(row) * stride + column0 + column, epilogue);
    // The hyper-connection low step: the rounded low value's silu, for the up projection's Table16 tile.
    if constexpr (kLow16)
      low_stage[row * GGUF_TILE_COLUMNS + column] = bfloat(splash_silu(float(bfloat(v)) / low_streams));
  };
  // One simdgroup writes a span of a row: the tile's Rows rows, span tg.x, lanes hold pairs 2 lane, 2 lane + 1, as
  // hyper_connection_low_table16 writes them.
  const auto store_low_table = [&]() __attribute__((always_inline)) {
    if constexpr (kLow16) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint row = sg; row < GGUF_TABLE16_ROWS; row += GGUF_REGISTER_THREADS / 32)
        gguf_sg::write_input(low_table, low_sums, stride, tg.x, row, lane,
                             low_stage[row * GGUF_TILE_COLUMNS + 2 * lane],
                             low_stage[row * GGUF_TILE_COLUMNS + 2 * lane + 1]);
    }
  };
  // Partials [lane][split][8 rows][columns], a counter per tile of destination columns: segments never share one.
  const auto partial = [&](uint s, uint row, uint column) {
    return partials + ((ulong(row / 8) * splits + s) * 8 + row % 8) * stride + column0 + column;
  };
  const auto each = [&](auto take) __attribute__((always_inline)) {
#pragma unroll
    for (uint r = 0; r < L; ++r)
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
        for (uint i = 0; i < 2; ++i) take(r * 8 + fn + i, sg * GGUF_REGISTER_COLUMNS + nf * 8 + fm, acc[r][nf][i]);
  };
  if (splits == 1) {
    each(store);
    store_low_table();
    return;
  }
  each([&](uint row, uint column, float v) { *partial(tg.y, row, column) = v; });
  device atomic_uint *counter = counters + column0 / GGUF_TILE_COLUMNS;
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  split_add<GGUF_TILE_COLUMNS, L * 8, GGUF_REGISTER_THREADS>(
      splits, L * 8, tid, [&](uint s, uint row, uint column, uint) { return partial(s, row, column); }, store);
  store_low_table();
  split_release(counter, tid);
}

} // namespace gguf_sg

// One simdgroup per (span, row).
kernel void decode_linear_gguf_prepare(device const bfloat *input [[buffer(0)]],
                                       device bfloat *table [[buffer(1)]], device float *sums [[buffer(2)]],
                                       constant uint &width [[buffer(3)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  const uint span = (tg.x * 4 + sg) / 8, row = (tg.x * 4 + sg) % 8;
  input += ulong(tg.y) * width * 8;
  const uint k = span * GGUF_TABLE16_SPAN_INPUTS + 2 * lane;
  gguf_sg::write_input(table + ulong(tg.y) * width * 8, sums + ulong(tg.y) * table16_sums_per_tile(width), width,
                     span, row, lane, input[row * width + k], input[row * width + k + 1]);
}

// The pipeline takes the tile's epilogue as a constant.
constant uint kDecodeEpilogue [[function_constant(GGUF_CONSTANT_DECODE_EPILOGUE)]];
#define GGUF_SG_KERNEL(F, f, L)                                                                                \
  kernel void gguf_decode_sg_##f##_l##L(                                                                       \
      device const bfloat *table [[buffer(0)]], device const float *sums [[buffer(1)]],                        \
      device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]], device uchar *meta [[buffer(4)]],        \
      device bfloat *out [[buffer(5)]], device coherent(device) float *partials [[buffer(6)]],                 \
      device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],                      \
      constant GgufDecodeParams &p [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],                   \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]) {                                                               \
    threadgroup bfloat2 lut[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                            \
    threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>];                                                    \
    threadgroup uint arrival;                                                                                  \
    quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                      \
    gguf_sg::decode<F, L>(table, sums, w0, w1, meta, out, partials, counters, aux, p, kDecodeEpilogue, tg, tid, sg, \
                          lane, lut, coefs, &arrival);                                                         \
  }
#define GGUF_SG_FORMAT(F, f) \
  GGUF_SG_KERNEL(F, f, 1) GGUF_SG_KERNEL(F, f, 2) GGUF_SG_KERNEL(F, f, 3) GGUF_SG_KERNEL(F, f, 4)
QUANT_REGISTER_FORMATS(GGUF_SG_FORMAT)
GGUF_SG_FORMAT(FmtQ4KUniform, q4ku)
#undef GGUF_SG_FORMAT
#undef GGUF_SG_KERNEL

kernel void gguf_decode_sg_q80_rows(
    device const bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
    device uchar *meta [[buffer(3)]], device bfloat *out [[buffer(4)]],
    device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
    constant GgufDecodeParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup gguf_sg::Coef<FmtQ80> coefs[gguf_sg::kCoefs<FmtQ80>];
  threadgroup uint arrival;
  gguf_sg::decode<FmtQ80, 1, true>(x, nullptr, w0, w1, meta, out, partials, counters, nullptr, p,
                                  GGUF_DECODE_PLAIN, tg, tid, sg, lane, nullptr, coefs, &arrival);
}

// gguf_decode_sg_q80_rows with the hyper-connection low epilogue: the last-arriving threadgroup of each column
// tile also writes the Table16 tile and its sums of silu(low / streams) for the up projection.
kernel void gguf_decode_sg_q80_rows_low16(
    device const bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
    device uchar *meta [[buffer(3)]], device bfloat *out [[buffer(4)]],
    device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
    device bfloat *table [[buffer(7)]], device float *sums [[buffer(8)]],
    constant GgufDecodeLow16Params &params [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup gguf_sg::Coef<FmtQ80> coefs[gguf_sg::kCoefs<FmtQ80>];
  threadgroup uint arrival;
  alignas(16) threadgroup bfloat stage[GGUF_TABLE16_ROWS * GGUF_TILE_COLUMNS];
  gguf_sg::decode<FmtQ80, 1, true, true>(x, nullptr, w0, w1, meta, out, partials, counters, nullptr, params.decode,
                                         GGUF_DECODE_PLAIN, tg, tid, sg, lane, nullptr, coefs, &arrival, table, sums,
                                         params.streams, stage);
}

// At one Q6_K unit (256 inputs), each lane loads its two columns' scales once.
kernel void gguf_decode_sg_q6k_unit(
    device const vec<bfloat, 8> *table [[buffer(0)]], device const float2 *seeds [[buffer(1)]],
    device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]], device uchar *meta [[buffer(4)]],
    device bfloat *out [[buffer(5)]], constant uint &stride [[buffer(6)]],
    uint tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
  using F = FmtQ6K;
  static_assert(F::MetaGroups == 8 && F::Group == 16 && GGUF_TILE_COLUMNS == QUANT_TILE_ROWS &&
                quant_register_unit(F::Id) == 32 * F::MetaGroups, "one plane tile and one meta unit");
  const auto layout = sgmatrix::lane_map(lane);
  const uint fm = layout.fm, fn = layout.fn, c = fn / 2;
  const uint within = GGUF_REGISTER_COLUMNS * sg + fm, column = tile * GGUF_TILE_COLUMNS + within;
  const F::Meta scales[2] = {F::loadMeta(meta + column * F::MetaBytes),
                             F::loadMeta(meta + (column + 8) * F::MetaBytes)};
  float2 acc[2] = {float2(0.0f), float2(0.0f)};
#pragma unroll
  for (ushort j = 0; j < F::MetaGroups; ++j) {
    const vec<bfloat, 8> values = table[(j * 8u + fm) * 4u + c];
    const auto fragments = reinterpret_cast<thread const bfloat2 *>(&values);
    const float2 seed0 = seeds[(2 * j) * 4 + c];
    const float2 seed1 = seeds[(2 * j + 1) * 4 + c];
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      const uint at = (tile * F::MetaGroups + j) * QUANT_TILE_ROWS + within + nf * 8;
      const F::Chunk codes = F::loadChunk(w0 + at * F::P0, w1 + at * F::P1, c);
      const float2 scale = F::coef(scales[nf], j).s;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        float2 dot = h ? seed1 : seed0;
#pragma unroll
        for (uint f = 2 * h; f < 2 * h + 2; ++f)
          sgmatrix::mma_acc<bfloat>(dot, gguf_sg::operand<F>(codes, f, nullptr), fragments[f]);
        acc[nf] = fma(dot, scale[h], acc[nf]);
      }
    }
  }
#pragma unroll
  for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
    for (uint i = 0; i < 2; ++i)
      out[(fn + i) * stride + column + nf * 8] = gguf_epilogue<EpNone>(acc[nf][i], nullptr, 0);
}

// Up to three column segments in one dispatch, all with the same K splits. A pipeline holds only its dispatch's
// formats: with all of them the first start takes far longer and the kernel spills registers.
template <uint L>
inline void gguf_sg_fused(device const bfloat *table, device const float *sums, device uchar *w0a, device uchar *w1a,
                          device uchar *ma, device uchar *w0b, device uchar *w1b, device uchar *mb, device uchar *w0c,
                          device uchar *w1c, device uchar *mc, device bfloat *out, device coherent(device) float *partials,
                          device atomic_uint *counters, constant GgufDecodeFusedParams &p, uint2 tg, uint tid, uint sg,
                          uint lane, threadgroup bfloat2 *lut, threadgroup float2 *coefs, threadgroup uint &arrival) {
  GGUF_SEGMENT_OF(tg.x, p.cols, GGUF_TILE_COLUMNS);
  const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s]};
  const uint2 at(local, tg.y);
  fused_register_formats()(p.fmt[s], [&](auto format) {
    typedef decltype(format) F;
    quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);
    gguf_sg::decode<F, L>(table, sums, w0, w1, meta, out, partials, counters, nullptr, q, GGUF_DECODE_PLAIN, at, tid, sg,
                          lane, lut, reinterpret_cast<threadgroup gguf_sg::Coef<F> *>(coefs), &arrival);
  });
}
#define GGUF_SG_FUSED(L)                                                                                          \
  kernel void gguf_decode_sg_fused_l##L(                                                                   \
      device const bfloat *table [[buffer(0)]], device const float *sums [[buffer(1)]],                          \
      GGUF_SEGMENT(2, w0a, w1a, ma), GGUF_SEGMENT(5, w0b, w1b, mb), GGUF_SEGMENT(8, w0c, w1c, mc),                \
      device bfloat *out [[buffer(11)]], device coherent(device) float *partials [[buffer(12)]],                  \
      device atomic_uint *counters [[buffer(13)]], constant GgufDecodeFusedParams &p [[buffer(14)]],                  \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                     \
    threadgroup bfloat2 lut[kQuantPairTableEntries];                                                              \
    threadgroup float2 coefs[gguf_sg::kCoefFloat2s];                                                              \
    threadgroup uint arrival;                                                                                     \
    gguf_sg_fused<L>(table, sums, w0a, w1a, ma, w0b, w1b, mb, w0c, w1c, mc, out, partials, counters, p, tg, tid, sg, \
                     lane, lut, coefs, arrival);                                                                  \
  }
GGUF_SG_FUSED(1)
GGUF_SG_FUSED(2)
GGUF_SG_FUSED(3)
GGUF_SG_FUSED(4)
#undef GGUF_SG_FUSED
