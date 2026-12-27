#pragma once
// The int8 tile of QUANT_PREFILL_INT8_STAGE_FORMATS. Reading and looking up codes takes too long for one row tile, so a
// threadgroup's, down the same 32 columns, share one of two stages of them and multiply from the other.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/quant_formats.h"

// The 32-groups of a stage. NVFP4's holds half as many again, for a third fewer barriers; its last one may end early.
template <class F> constant constexpr uint kInt8StageGroups =
    (F::Id == GGUF_FMT_NVFP4 ? GGUF_PREFILL_INT8_LONG_STAGE_INPUTS : GGUF_PREFILL_INT8_STAGE_INPUTS) / 32;
template <class F> constant constexpr uint kInt8StageScales = 32 / quant_prefill_int8_inputs(F::Id);
// Whether a stage holds the scales in halves, less the tensor's g, and a tile that overlaps its products folds each
// pair of them in half. A stage's scale s is E4M3 / 512, at most 448 / 512, and a product's sum i of 16 inputs at most
// 16 * 127 * 12 = 24,384, so that s0 i0 + s1 i1 stays under 42,672 in any file. Every s is a multiple of 2^-18 and i a
// whole number, so that below 2^-7 the pair is exact, subnormals included. Above, three roundings to 11 bits leave it
// within 3 * 2^-11 (|s0 i0| + |s1 i1|); in RMS that is less than rounding the rows to int8 adds, even where every code
// and row is at its largest.
template <class F> constant constexpr bool kInt8HalfScales = F::Id == GGUF_FMT_NVFP4;
// codes[h][y][x][j]: of 32-group h and column y + 8 j the inputs 16 t + 4 x + i, i < 4, in word t, as the lanes of a
// product take them (MatmulLaneQuads); scales[h][Scales][column], or scales[column] where Scales is 0.
template <class F> struct Int8WeightStage {
  static constant constexpr uint Scales = kInt8StageScales<F>;
  typedef conditional_t<kInt8HalfScales<F>, half, float> Scale;
  uint4 codes[kInt8StageGroups<F> * 64];
  vec<Scale, 4> scales[(Scales ? kInt8StageGroups<F> * Scales : 1) * kInt8FragN / 4];
};

// The codes of a quant_prefill_int8_scaled_format times their 16 inputs' scale, and the superblock's scale.
template <class F> struct Int8Scaled;
// -(sc - 32)(q - 4), -128 to 124, under -d.
template <> struct Int8Scaled<FmtQ3K> {
  static float scale(FmtQ3K::Meta m) { return -float(as_type<half>(ushort(m.x))); }
  static uint2 codes(FmtQ3K::Meta m, ushort j, FmtQ3K::Chunk q) {
    const uint sc = FmtQ3K::scaleBits((j & 2 ? m.z : m.y) >> (16 * (j & 1)), m.w >> (16 * (j & 1)), j);
    const int2 by = int2(sc & 0xFF, sc >> 8) - 32;
    const bool2 negative = by < 0;
    const uint4 pairs = FmtQ3K::codes(q), bytes = (pairs | (pairs >> 8)) & 0xFFFFu;
    // Four bytes at once, |by| q less 4 |by| over an offset that keeps each from borrowing, then its sign.
    const uint2 v = bytes.xz | (bytes.yw << 16), a = uint2(abs(by)),
                offset = select(127u - 4u * a, 128u - 4u * a, negative) * 0x01010101u;
    return (v * a + offset) ^ select(uint2(0x7F7F7F7Fu), uint2(0x80808080u), negative);
  }
};
// sc q, 0 to 45.
template <> struct Int8Scaled<FmtQ2K> {
  static float scale(FmtQ2K::Meta m) { return float(as_type<half>(ushort(m.dm))); }
  static uint2 codes(FmtQ2K::Meta m, ushort j, FmtQ2K::Chunk q) {
    const uint sc = quant_scale_pair(m.sc, j);
    return quant_int8_codes<FmtQ2K>(q) * uint2(sc & 0xF, (sc >> 8) & 0xF);
  }
};
// Looks up a stage of the lane's column, whose first 32-group is group `first` of the meta unit at `meta` and has its
// planes at w0 and w1: the simdgroups take its `groups` 32-groups in turn.
template <class F>
inline void int8_stage_weights(threadgroup Int8WeightStage<F> &stage, device uchar *w0, device uchar *w1,
                               device uchar *meta, uint first, uint groups, uint simd_group, uint simdgroups,
                               ushort lane) {
  constexpr uint Scales = kInt8StageScales<F>;
  static_assert(Scales ? F::Group * Scales >= 32
                       : quant_prefill_int8_scaled_format(F::Id) && F::MetaGroups == kInt8StageGroups<F>,
                "a 32-group holds the scales the format lists, or a stage the superblock of its one scale");
  threadgroup uint2 *codes = (threadgroup uint2 *)stage.codes;
  typedef typename Int8WeightStage<F>::Scale Scale;
  threadgroup Scale *scales = (threadgroup Scale *)stage.scales;
  for (uint h = simd_group; h < groups; h += simdgroups) {
    const typename F::Payload w = F::load(w0 + h * QUANT_TILE_ROWS * F::P0, w1 + h * QUANT_TILE_ROWS * F::P1);
    const typename F::Meta m = F::loadMeta(meta + (first + h) / F::MetaGroups * QUANT_TILE_ROWS * F::MetaBytes);
    const ushort j = (first + h) % F::MetaGroups;
#pragma unroll
    for (ushort x = 0; x < 4; ++x) {
      uint2 pair;
      if constexpr (Scales == 0) pair = Int8Scaled<F>::codes(m, j, F::chunk(w, x));
      else pair = quant_int8_codes<F>(F::chunk(w, x));
      codes[h * 128 + (lane % 8) * 16 + x * 4 + lane / 8] = pair;
    }
    if constexpr (Scales == 0) {
      if (h == 0) scales[lane] = Int8Scaled<F>::scale(m);
      continue;
    } else {
      vec<Scale, 2> s;
      if constexpr (kInt8HalfScales<F>) s = quant_e4m3_pair(quant_byte_pairs(quant_scale_pair(m.sc, j)).x) * 0.5h;
      else if constexpr (F::ScaleInChunk) s = F::coef(m, F::chunk(w, 0)).s;
      else s = F::coef(m, j).s;
      scales[h * Scales * kInt8FragN + lane] = s.x;
      if constexpr (Scales == 2) scales[(h * Scales + 1) * kInt8FragN + lane] = s.y;
    }
  }
}

// Whether a product of terms (GGUF_PREFILL_INT8_TERMS) covers a format's mins, and the stages it covers: Q4_K's and
// Q5_K's mins are of 32 inputs, Q2_K's of 16.
template <class F> constant constexpr uint kInt8MinStages =
    F::Id == GGUF_FMT_Q2K ? 1 : F::Id == GGUF_FMT_Q4K || F::Id == GGUF_FMT_Q5K ? 2 : 0;
// Mins 4x to 4x + 3 of a product's 16, of the column whose first meta unit is at `meta`.
template <class F> inline half4 int8_min_values(device const uchar *meta, uint product, uint x) {
  if constexpr (F::Id == GGUF_FMT_Q2K) {
    device const uchar *m = meta + ulong(product) * QUANT_TILE_ROWS * F::MetaBytes;
    return half4(as_type<uchar4>((*((device const uint *)(m + 4 + 4 * x)) >> 4) & 0x0F0F0F0Fu)) * *((device const half *)(m + 2));
  } else {
    return quant_k4_mins(reinterpret_cast<device const uint4 *>(meta)[ulong(2 * product + x / 2) * QUANT_TILE_ROWS], x % 2);
  }
}
// Subtracts sum_h (sa_h[m] sum_{k in h} qa[m][k]) m_h[n], m_h the min of inputs h, over the `product`th stages: one fp16
// product of the lane's terms and mins, zeros for a superblock past K.
template <class F>
inline void int8_stage_mins(device const uchar *meta, device const half4 *terms, device const float4 *units,
                            uint superblocks, uint x, uint product, thread float (&sums)[kInt8RowFrags][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc =
      matmul2d_descriptor(GGUF_PREFILL_INT8_ROWS, kInt8FragN, GGUF_PREFILL_INT8_TERMS, false, true, false);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto out = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  constexpr uint Stages = kInt8MinStages<F>;
  half4 term[4] = {}, mins[4] = {};
  if (product * Stages + x * Stages / 4 < superblocks)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      term[i] = terms[(GGUF_PREFILL_INT8_TERMS * product + 4 * x + i) * 8];
      mins[i] = int8_min_values<F>(meta + 8 * i * F::MetaBytes, product, x);
    }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[4 * j + i] = term[i][j];
      b[4 * i + j] = mins[i][j];
    }
  op.run(a, b, out);
  const float4 scale = -units[product * Stages / 2 * 8];
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e)
      sums[f][e] = fma(scale[2 * f + e / 4 % 2], out[kInt8Elements * f + e], sums[f][e]);
}

// Row tile `tile` of the 32 columns from column0, by one of the `simdgroups` that share the stages; one past the
// chunk's rows looks up its share alone. The loops count in int, as the compiler does not unroll them in uint.
template <class F, GgufEpilogue Ep, class Out>
inline void prefill_int8_stage_tile(device const uint4 *codes, device const float4 *scales, device uchar *w0,
                                    device uchar *w1, device uchar *meta, device Out *output, device const bfloat *aux,
                                    PrefillInt8Shape p, uint column0, uint tile, uint simd_group, uint simdgroups,
                                    ushort lane, threadgroup Int8WeightStage<F> *stages) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  float sums[kInt8RowFrags][kInt8Elements];
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  constexpr uint StageGroups = kInt8StageGroups<F>;
  static_assert(StageGroups % 2 == 0, "the walks take 32-groups in pairs");
  // Constant where every stage is whole, as the format's inputs are a multiple of GGUF_PREFILL_INT8_STAGE_INPUTS.
  const auto stage_groups = [&](uint step) __attribute__((always_inline)) {
    if constexpr (StageGroups * 32 == GGUF_PREFILL_INT8_STAGE_INPUTS) return StageGroups;
    else return min(StageGroups, p.input_size / 32 - step * StageGroups);
  };
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const uint x = coord.x / 4, y = coord.y, row0 = tile * GGUF_PREFILL_INT8_ROWS,
             groups = p.input_size / 32, steps = (groups + StageGroups - 1) / StageGroups;
  const bool live = row0 < p.rows;
  device uchar *column = meta + quant_tile_index(column0, 0, p.plane_input_size / 256) * F::MetaBytes;
  device const half4 *terms =
      reinterpret_cast<device const half4 *>(scales + gguf_int8_tiles_terms_offset(p.input_size, p.storage_rows) / 16) +
      gguf_int8_tiles_scale(kInt8MinStages<F> == 1 ? 2 * groups : groups, row0 + y, 0) / 4;
  device const float4 *units = scales + gguf_prefill_int8_scale_bytes(p.input_size, p.storage_rows) / 16 +
                               gguf_int8_tiles_scale(gguf_int8_tiles_units(p.input_size), row0 + y, 0) / 4;
  codes += gguf_int8_tiles_codes(groups, row0 + y, 4 * x) / 16;
  scales += gguf_int8_tiles_scale(groups, row0 + y, 0) / 4;
  const ulong unit = quant_tile_index(column0 + lane, 0, p.plane_input_size / (32 * F::MetaGroups)),
              record = quant_tile_index(column0 + lane, 0, p.plane_input_size / 32);
  w0 += record * F::P0;
  w1 += record * F::P1;
  meta += unit * F::MetaBytes;
  const auto look_up = [&](uint step) __attribute__((always_inline)) {
    const uint group = step * StageGroups, records = group * QUANT_TILE_ROWS;
    int8_stage_weights<F>(stages[step % 2], w0 + records * F::P0, w1 + records * F::P1,
                          meta + group / F::MetaGroups * QUANT_TILE_ROWS * F::MetaBytes, group % F::MetaGroups,
                          stage_groups(step), simd_group, simdgroups, lane);
  };
  constexpr int Scales = kInt8StageScales<F>;
  typedef typename Int8WeightStage<F>::Scale Scale;
  // A product's operands: four columns' inputs 16 t to 16 t + 15 of the 32-group whose codes b0 and b1 are, and two rows.
  const auto put = [&](uint4 b0, uint4 b1, uint2 a, int t) __attribute__((always_inline)) {
    int8_put(ct_b, 0, b0[t]), int8_put(ct_b, 4, b0[2 + t]), int8_put(ct_b, 8, b1[t]), int8_put(ct_b, 12, b1[2 + t]);
    int8_put(ct_a, 0, a.x), int8_put(ct_a, 4, a.y);
  };
  struct Rows { uint4 t0, t1; float4 sa; };
  const auto rows = [&](uint h) __attribute__((always_inline)) {
    return Rows{codes[h * 64], codes[h * 64 + 1], scales[h * 8]};
  };
  Rows next = {};
  if (live && kInt8Ahead) next = rows(0);
  look_up(0);
  for (uint step = 0; step < steps; ++step) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) look_up(step + 1);
    if (!live) continue;
    threadgroup const Int8WeightStage<F> &stage = stages[step % 2];
    const int count = int(stage_groups(step));
    threadgroup const uint4 *weights = stage.codes + (y * 4 + x) * 2;
    threadgroup const vec<Scale, 4> *runs = stage.scales + x;
    if constexpr (Scales == 0) {
      // One fold for the 64 inputs of an activation scale, whose codes all load before their four products.
      const float4 s0 = float4(runs[0]), s1 = float4(runs[4]);
#pragma clang loop unroll(disable)
      for (int h = 0; h < count; h += 2) {
        const uint at = step * StageGroups + h;
        const float4 sa = scales[at * 8];
        // Not in arrays, which the GPU compiler would keep in memory.
        const uint4 a0 = codes[at * 64], a1 = codes[at * 64 + 1], a2 = codes[at * 64 + 64], a3 = codes[at * 64 + 65],
                    b0 = weights[h * 64], b1 = weights[h * 64 + 1], b2 = weights[h * 64 + 64],
                    b3 = weights[h * 64 + 65];
        const auto both = [&](uint4 l, uint4 r, uint4 a, int t, bool first) __attribute__((always_inline)) {
          put(l, r, a.xy, t);
          if (first) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
          put(l, r, a.zw, t);
          if (first) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
        };
        both(b0, b1, a0, 0, true);
        both(b0, b1, a1, 1, false);
        both(b2, b3, a2, 0, false);
        both(b2, b3, a3, 1, false);
#pragma unroll
        for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e)
            sums[f][e] = fma(sa[2 * f + e / 4 % 2] * (e / 8 ? s1 : s0)[e % 4], float(f ? acc1[e] : acc0[e]), sums[f][e]);
      }
    } else if (Scales == 2 && kInt8Ahead) {
      // Both products of an activation scale's 32 inputs start before either's sums are read, for one fold.
#pragma clang loop unroll(disable)
      for (int h = 0; h < count; ++h) {
        const uint at = step * StageGroups + h;
#pragma unroll
        for (int f = 0; f < kInt8RowFrags; ++f) {
          const Rows own = rows(at);
          const uint4 b0 = weights[h * 64], b1 = weights[h * 64 + 1];
          const vec<Scale, 4> s0 = runs[h * 16], s1 = runs[h * 16 + 4], t0 = runs[h * 16 + 8], t1 = runs[h * 16 + 12];
          put(b0, b1, f ? own.t0.zw : own.t0.xy, 0);
          op_set.run(ct_a, ct_b, acc0);
          put(b0, b1, f ? own.t1.zw : own.t1.xy, 1);
          op_set.run(ct_a, ct_b, acc1);
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const Scale part = fma((e / 8 ? t1 : t0)[e % 4], Scale(acc1[e]), (e / 8 ? s1 : s0)[e % 4] * Scale(acc0[e]));
            sums[f][e] = fma(own.sa[2 * f + e / 4 % 2], float(part), sums[f][e]);
          }
        }
      }
    } else
#pragma clang loop unroll(disable)
    for (int pair = 0; pair < count; pair += 2) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int h = pair + i;
        const uint at = step * StageGroups + h;
        if (!kInt8Ahead) next = rows(at);
        const uint4 a[2] = {next.t0, next.t1}, b[2] = {weights[h * 64], weights[h * 64 + 1]};
        const float4 sa = next.sa;
        if (kInt8Ahead) next = rows(min(at + 1, groups - 1));
        float4 s[Scales][2];
#pragma unroll
        for (int k = 0; k < Scales; ++k) {
          s[k][0] = float4(runs[(h * Scales + k) * 8]);
          s[k][1] = float4(runs[(h * Scales + k) * 8 + 4]);
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const bool first = Scales == 2 || t == 0, last = Scales == 2 || t == 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) int8_put(ct_b, 4 * j, b[j / 2][2 * (j % 2) + t]);
#pragma unroll
          for (int f = 0; f < kInt8RowFrags; ++f) {
#pragma unroll
            for (int r = 0; r < 2; ++r) int8_put(ct_a, 4 * r, a[t][2 * f + r]);
            if (first) { if (f == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
            else { if (f == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1); }
          }
          if (!last) continue;
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e)
#pragma unroll
            for (int f = 0; f < kInt8RowFrags; ++f)
              sums[f][e] = fma(sa[2 * f + e / 4 % 2] * s[t % Scales][e / 8][e % 4], float(f ? acc1[e] : acc0[e]),
                               sums[f][e]);
        }
      }
    }
    if constexpr (constexpr uint Stages = kInt8MinStages<F>; Stages != 0)
      if (step % Stages == Stages - 1 || step + 1 == steps)
        int8_stage_mins<F>(column + y * F::MetaBytes, terms, units, p.input_size / 256, x, step / Stages, sums);
  }
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = row0 + y + f * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const uint n = coord.x + offset.x;
      if constexpr (kInt8HalfScales<F>) sums[f][e] *= 256.0f * F::loadMeta(column + n * F::MetaBytes).g;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + column0 + n;
      output[o] = gguf_epilogue<Ep, Out>(sums[f][e], aux, o);
    }
}
