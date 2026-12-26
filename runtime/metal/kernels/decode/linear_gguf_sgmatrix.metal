// GGUF decode with simdgroup_matrix on Apple9, whose MMA runs on the FP32 pipe, so other FP32 work is kept to a
// minimum. A request lane's arithmetic does not depend on how many lanes share the threadgroup, nor does its result.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/rms_inverse.h"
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
// The simdgroups of a threadgroup but the mix's.
constant constexpr uint kSimdgroups = GGUF_TILE_COLUMNS / GGUF_REGISTER_COLUMNS;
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

// A threadgroup decodes GGUF_TILE_COLUMNS columns of one segment and K partition tg.y for L request lanes of eight
// rows, into bf16 rows or, for the epilogue GGUF_DECODE_FLOAT32, fp32 ones. With Scales, a hyper-connection mix's down projection whose table holds the streams without their RMS scale
// (hyper_connection_norm_table16_*): each partition lies in one stream, whose scale it computes from the spans' `parts`
// and applies to its sums. The first columns' partitions keep the scales [rows][streams] for the mix and, where it
// injects, each stream's part of the injection dots after them, which the last to arrive adds in stream order.
template <class F, uint L, bool Scales = false>
inline void decode(device const bfloat *table, device const float *sums, device uchar *w0,
                   device uchar *w1, device uchar *meta, device bfloat *out,
                   device coherent(device) float *partials, device atomic_uint *counters,
                   device const bfloat *aux, const GgufDecodeParams p, uint epilogue, uint2 tg, uint tid, uint sg,
                   uint lane, threadgroup const bfloat2 *lut, threadgroup Coef<F> *coefs,
                   threadgroup uint *arrival, device bfloat *next = nullptr, device float *nextSums = nullptr,
                   threadgroup bfloat *gates = nullptr, threadgroup float *halves = nullptr,
                   device const float4 *parts = nullptr, device coherent(device) float *scales = nullptr,
                   device float *weights = nullptr) {
  typedef Shape<F> S;
  typedef Coef<F> C;
  constexpr uint FG = 4 / S::CG;  // fragments per chain
  const uint K = p.input_size, spans = K / GGUF_TABLE16_SPAN_INPUTS, groups = K / 32, splits = p.splits;
  const uint units = spans / S::UnitSpans;
  const uint u0 = tg.y * units / splits, u1 = (tg.y + 1) * units / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn, c = fn / 2;
  // A hyper-connection mix's up projection: a threadgroup takes the same columns of the four streams, two
  // simdgroups a stream.
  constexpr uint Streams = HYPER_CONNECTION_MAXIMUM_STREAMS;
  const uint base = epilogue == GGUF_DECODE_HYPER_MIX
                        ? sg % Streams * (p.out_stride / Streams) + tg.x * GGUF_REGISTER_MIX_COLUMNS +
                              sg / Streams * GGUF_REGISTER_COLUMNS
                        : tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS;
  const uint plane_tile = base / QUANT_TILE_ROWS, plane_row = base % QUANT_TILE_ROWS;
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
          const vec<bfloat, 8> bq = xt[span * (GGUF_TABLE16_SPAN_VALUES / 8) + (r * K + (8 * q + fm) * 4 + c)];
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
  if constexpr (Scales) {
    const uint perStream = splits / Streams, stream = tg.y / perStream, streamSpans = spans / Streams;
    const bool keeps = tg.x == 0 && tg.y % perStream == 0;
    device coherent(device) float4 *dots = reinterpret_cast<device coherent(device) float4 *>(scales + L * kRows * Streams);
    for (uint row = sg; row < L * kRows; row += kSimdgroups) {
      float square = 0.0f;
      float4 dot = float4(0.0f);
      for (uint span = lane; span < streamSpans; span += 32) {
        device const float4 *at = parts + (ulong(row) * spans + stream * streamSpans + span) * 2;
        square += at[1].x;
        if (keeps && p.flags) dot += at[0];
      }
      const float scale = rsqrt(simd_sum(square) / (streamSpans * GGUF_TABLE16_SPAN_INPUTS) + kRmsEpsilon);
      if (lane == 0) halves[row] = scale;
      if (!keeps) continue;
      dot = simd_sum(dot) * scale;
      if (lane == 0) {
        scales[row * Streams + stream] = scale;
        dots[row * Streams + stream] = dot;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint r = 0; r < L; ++r) {
      const float2 scale(halves[r * kRows + fn], halves[r * kRows + fn + 1]);
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf) acc[r][nf] *= scale;
    }
  }
  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float v) {
    gguf_decode_store(out, v, aux, ulong(row) * stride + column0 + column, epilogue);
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
  if (epilogue == GGUF_DECODE_HYPER_MIX) {
    // The streams' mean of the normalized rows times the gates' sigmoid (hyper_connection_mix) and, for a next plan
    // that reads it, that plan's table: a simdgroup a row, its 32 columns whole sums of the table.
    constexpr uint Columns = GGUF_REGISTER_MIX_COLUMNS, Rows = L * kRows;
    const uint hidden = p.out_stride / Streams;
#pragma unroll
    for (uint r = 0; r < L; ++r)
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
        for (uint i = 0; i < 2; ++i)
          gates[(sg % Streams * Rows + r * kRows + fn + i) * Columns + sg / Streams * NC + nf * 8 + fm] = bfloat(acc[r][nf][i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint column = tg.x * Columns + lane;
#pragma unroll
    for (uint r = 0; r < L; ++r) {
      const uint row = r * kRows + sg;
      float sum = 0.0f;
      for (uint s = 0; s < Streams; ++s)
        sum = hyper_mix_accum(sum, float(aux[ulong(row) * p.out_stride + s * hidden + column]) *
                                       (p.flags & GGUF_MIX_SCALES ? scales[row * Streams + s] : 1.0f),
                              float(gates[(s * Rows + row) * Columns + lane]));
      const bfloat value = hyper_mix_finish(sum);
      out[ulong(row) * hidden + column] = value;
      if (p.flags & GGUF_MIX_TABLE) {
        const uint2 l = klogical(column % GGUF_TABLE16_SPAN_INPUTS);
        next[ulong(r) * hidden * kRows + column / GGUF_TABLE16_SPAN_INPUTS * GGUF_TABLE16_SPAN_VALUES +
             xt_offset(l.x, l.y, sg)] = value;
        device float *to = nextSums + ulong(r) * table16_sums_per_tile(hidden);
        float t = float(value);
        t += simd_shuffle_xor(t, 1u);
        t += simd_shuffle_xor(t, 2u);
        t += simd_shuffle_xor(t, 4u);
        t += simd_shuffle_xor(t, 8u);
        if ((lane & 15) == 0) to[column / 16 * kRows + sg] = -float(kZeroPointOffset) * t;
        t += simd_shuffle_xor(t, 16u);
        if (lane == 0) to[table16_sums32_offset(hidden) + column / 32 * kRows + sg] = t;
      }
    }
    return;
  }
  if (epilogue == GGUF_DECODE_HYPER_LOW_TABLE) {
    if (splits > 1) {
      // The last partition's lanes take the sums of their own rows and columns, which the table's sums need.
      each([&](uint row, uint column, float v) { *partial(tg.y, row, column) = v; });
      device atomic_uint *counter = counters + column0 / GGUF_TILE_COLUMNS;
      if (!split_arrive_last(counter, splits, tid, arrival)) return;
      float whole[4 * L];
      split_sums(whole, splits, 4 * L, [&](uint s, uint i) {
        return *partial(s, i / 4 * kRows + fn + i % 2, sg * NC + i / 2 % 2 * 8 + fm);
      });
#pragma unroll
      for (uint i = 0; i < 4 * L; ++i) acc[i / 4][i / 2 % 2][i % 2] = whole[i];
      if constexpr (Scales) {
        const uint row = tid / Streams, j = tid % Streams;
        if (tg.x == 0 && p.flags && row < L * kRows) {
          device coherent(device) float4 *dots =
              reinterpret_cast<device coherent(device) float4 *>(scales + L * kRows * Streams) + row * Streams;
          float dot = dots[0][j];
#pragma unroll
          for (uint s = 1; s < Streams; ++s) dot += dots[s][j];
          weights[row * Streams + j] = 2.0f * splash_sigmoid(dot / float(Streams));
        }
      }
      split_release(counter, tid);
    }
    // silu(low / streams) into the up projection's table (hyper_connection_low_table16): the threadgroup's 64 columns
    // are a span, added in write_input_sums' order.
    const uint width = p.out_stride;
#pragma unroll
    for (uint r = 0; r < L; ++r) {
      float2 half16[2];
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf) {
        const uint2 l = klogical(sg * NC + nf * 8 + fm);
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
          const bfloat value = bfloat(splash_silu(float(bfloat(acc[r][nf][i])) / float(HYPER_CONNECTION_MAXIMUM_STREAMS)));
          next[ulong(r) * width * kRows + tg.x * GGUF_TABLE16_SPAN_VALUES + xt_offset(l.x, l.y, fn + i)] = value;
          half16[nf][i] = float(value);
        }
        // fm's bits are lane bits 1, 2 and 4 (sgmatrix::lane_map).
        half16[nf] += simd_shuffle_xor(half16[nf], 2u);
        half16[nf] += simd_shuffle_xor(half16[nf], 4u);
        half16[nf] += simd_shuffle_xor(half16[nf], 16u);
      }
      if (fm == 0) {
        const float2 t = half16[0] + half16[1];
        device float *to = nextSums + ulong(r) * table16_sums_per_tile(width) + (tg.x * 4 + sg) * kRows + fn;
        to[0] = -float(kZeroPointOffset) * t.x;
        to[1] = -float(kZeroPointOffset) * t.y;
        halves[(sg * L + r) * kRows + fn] = t.x;
        halves[(sg * L + r) * kRows + fn + 1] = t.y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fm == 0 && !(sg & 1))
#pragma unroll
      for (uint r = 0; r < L; ++r)
#pragma unroll
        for (uint i = 0; i < 2; ++i)
          nextSums[ulong(r) * table16_sums_per_tile(width) + table16_sums32_offset(width) +
                   (tg.x * 2 + sg / 2) * kRows + fn + i] =
              halves[(sg * L + r) * kRows + fn + i] + halves[((sg + 1) * L + r) * kRows + fn + i];
    return;
  }
  if (splits == 1) {
    each(store);
    return;
  }
  each([&](uint row, uint column, float v) { *partial(tg.y, row, column) = v; });
  device atomic_uint *counter = counters + column0 / GGUF_TILE_COLUMNS;
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  split_add<GGUF_TILE_COLUMNS, L * 8, GGUF_REGISTER_THREADS>(
      splits, L * 8, tid, [&](uint s, uint row, uint column, uint) { return partial(s, row, column); }, store);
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
#define GGUF_SG_KERNEL(F, f, L)                                                                                  \
  kernel void gguf_decode_sg_##f##_l##L(                                                                         \
      device const bfloat *table [[buffer(0)]], device const float *sums [[buffer(1)]],                          \
      device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]], device uchar *meta [[buffer(4)]],          \
      device bfloat *out [[buffer(5)]], device coherent(device) float *partials [[buffer(6)]],                   \
      device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],                        \
      device float *nextSums [[buffer(9)]], constant GgufDecodeParams &p [[buffer(10)]],                         \
      uint2 tg [[threadgroup_position_in_grid]],                                                                 \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]]) {                                                                 \
    threadgroup bfloat2 lut[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                              \
    threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>];                                                      \
    threadgroup uint arrival;                                                                                    \
    threadgroup float halves[gguf_sg::kSimdgroups * L * gguf_sg::kRows];                                         \
    quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                        \
    gguf_sg::decode<F, L>(table, sums, w0, w1, meta, out, partials, counters, aux, p, kDecodeEpilogue, tg,       \
                          tid, sg, lane, lut, coefs, &arrival, out, nextSums, nullptr, halves);                  \
  }
// The tile of a hyper-connection mix's up projection with the mix as its epilogue (GGUF_DECODE_HYPER_MIX), twice the
// threads: it binds the next plan's table and sums, which it writes where the parameters say so (flags).
#define GGUF_SG_MIX(F, f, L)                                                                                     \
  kernel void gguf_decode_sg_##f##_l##L##_u(                                                                     \
      device const bfloat *table [[buffer(0)]], device const float *sums [[buffer(1)]],                          \
      device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]], device uchar *meta [[buffer(4)]],          \
      device bfloat *out [[buffer(5)]], device coherent(device) float *partials [[buffer(6)]],                   \
      device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],                        \
      device bfloat *next [[buffer(9)]], device float *nextSums [[buffer(10)]],                                  \
      device coherent(device) float *scales [[buffer(11)]], constant GgufDecodeParams &p [[buffer(12)]],         \
      uint2 tg [[threadgroup_position_in_grid]],                                                                 \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]]) {                                                                 \
    threadgroup bfloat2 lut[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                              \
    threadgroup gguf_sg::Coef<F> coefs[2 * gguf_sg::kCoefs<F>];                                                  \
    threadgroup uint arrival;                                                                                    \
    threadgroup bfloat gates[HYPER_CONNECTION_MAXIMUM_STREAMS * L * gguf_sg::kRows * GGUF_REGISTER_MIX_COLUMNS]; \
    quant_pair_table<F>(lut, tid, GGUF_REGISTER_MIX_THREADS);                                                    \
    gguf_sg::decode<F, L>(table, sums, w0, w1, meta, out, partials, counters, aux, p, GGUF_DECODE_HYPER_MIX,     \
                          tg, tid, sg, lane, lut, coefs, &arrival, next, nextSums, gates, nullptr, nullptr,      \
                          scales);                                                                               \
  }
// The tile of a hyper-connection mix's down projection with the streams' scales and the low step
// (GGUF_DECODE_HYPER_LOW_TABLE), which writes the up projection's table, the scales and the injection weights.
#define GGUF_SG_LOW(F, f, L)                                                                                     \
  kernel void gguf_decode_sg_##f##_l##L##_n(                                                                     \
      device const bfloat *table [[buffer(0)]], device const float *sums [[buffer(1)]],                          \
      device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]], device uchar *meta [[buffer(4)]],          \
      device bfloat *next [[buffer(5)]], device float *nextSums [[buffer(6)]],                                   \
      device coherent(device) float *partials [[buffer(7)]], device atomic_uint *counters [[buffer(8)]],         \
      device const float4 *parts [[buffer(9)]], device coherent(device) float *scales [[buffer(10)]],            \
      device float *weights [[buffer(11)]], constant GgufDecodeParams &p [[buffer(12)]],                         \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                     \
    threadgroup bfloat2 lut[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                              \
    threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>];                                                      \
    threadgroup uint arrival;                                                                                    \
    threadgroup float halves[gguf_sg::kSimdgroups * L * gguf_sg::kRows];                                         \
    quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                        \
    gguf_sg::decode<F, L, true>(table, sums, w0, w1, meta, next, partials, counters, nullptr, p,                 \
                                GGUF_DECODE_HYPER_LOW_TABLE, tg, tid, sg, lane, lut, coefs, &arrival, next,      \
                                nextSums, nullptr, halves, parts, scales, weights);                              \
  }
#define GGUF_SG_FORMAT(F, f) \
  GGUF_SG_KERNEL(F, f, 1) GGUF_SG_KERNEL(F, f, 2) GGUF_SG_KERNEL(F, f, 3) GGUF_SG_KERNEL(F, f, 4) \
  GGUF_SG_MIX(F, f, 1) GGUF_SG_MIX(F, f, 2) GGUF_SG_MIX(F, f, 3) GGUF_SG_MIX(F, f, 4) \
  GGUF_SG_LOW(F, f, 1) GGUF_SG_LOW(F, f, 2) GGUF_SG_LOW(F, f, 3) GGUF_SG_LOW(F, f, 4)
QUANT_REGISTER_FORMATS(GGUF_SG_FORMAT)
GGUF_SG_FORMAT(FmtQ4KUniform, q4ku)
#undef GGUF_SG_FORMAT
#undef GGUF_SG_LOW
#undef GGUF_SG_MIX
#undef GGUF_SG_KERNEL

// Up to three column segments in one dispatch, all with the same K splits. A pipeline holds only its dispatch's
// formats: with all of them the first start takes far longer and the kernel spills registers.
template <uint L>
inline void gguf_sg_fused(device const bfloat *table, device const float *sums, device uchar *w0a, device uchar *w1a,
                          device uchar *ma, device uchar *w0b, device uchar *w1b, device uchar *mb, device uchar *w0c,
                          device uchar *w1c, device uchar *mc, device bfloat *out, device coherent(device) float *partials,
                          device atomic_uint *counters, constant GgufDecodeFusedParams &p, uint2 tg, uint tid, uint sg,
                          uint lane, threadgroup bfloat2 *lut, threadgroup float2 *coefs, threadgroup uint &arrival) {
  GGUF_SEGMENT_OF(tg.x, p.cols, GGUF_TILE_COLUMNS);
  const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s], 0};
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
