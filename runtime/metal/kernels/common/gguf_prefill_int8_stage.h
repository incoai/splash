#pragma once
// The int8 tile of QUANT_PREFILL_INT8_STAGE_FORMATS. Reading and looking up codes takes too long for one row tile, so a
// threadgroup's, down the same 32 columns, share one of two stages of them and multiply from the other.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/quant_formats.h"

constant constexpr uint kInt8StageGroups = GGUF_PREFILL_INT8_STAGE_INPUTS / 32;
// codes[h][y][x][j]: of 32-group h and column y + 8 j the inputs 16 t + 4 x + i, i < 4, in word t, as the lanes of a
// product take them (MatmulLaneQuads); scales[h][Scales][column].
template <uint Scales> struct Int8WeightStage {
  uint4 codes[kInt8StageGroups * 64];
  float4 scales[kInt8StageGroups * Scales * kInt8FragN / 4];
};
template <class F> constant constexpr uint kInt8StageScales = 32 / quant_prefill_int8_inputs(F::Id);
// Looks up a stage of the lane's column, whose first 32-group is group `first` of the meta unit at `meta` and has its
// planes at w0 and w1: the simdgroups take its 32-groups in turn.
template <class F>
inline void int8_stage_weights(threadgroup Int8WeightStage<kInt8StageScales<F>> &stage, device uchar *w0,
                               device uchar *w1, device uchar *meta, uint first, uint simd_group, uint simdgroups,
                               ushort lane) {
  static_assert((F::MetaGroups == 1 || F::MetaGroups % kInt8StageGroups == 0) && F::Group * kInt8StageScales<F> >= 32,
                "a meta unit holds a 32-group or whole stages, and a 32-group the scales the format lists");
  threadgroup uint2 *codes = (threadgroup uint2 *)stage.codes;
  threadgroup float *scales = (threadgroup float *)stage.scales;
  for (uint h = simd_group; h < kInt8StageGroups; h += simdgroups) {
    const typename F::Payload w = F::load(w0 + h * QUANT_TILE_ROWS * F::P0, w1 + h * QUANT_TILE_ROWS * F::P1);
#pragma unroll
    for (ushort x = 0; x < 4; ++x)
      codes[h * 128 + (lane % 8) * 16 + x * 4 + lane / 8] = quant_int8_codes<F>(F::chunk(w, x));
    const typename F::Meta m = F::loadMeta(meta + h / F::MetaGroups * QUANT_TILE_ROWS * F::MetaBytes);
    QuantCoef k;
    if constexpr (F::ScaleInChunk) k = F::coef(m, F::chunk(w, 0));
    else k = F::coef(m, ushort((first + h) % F::MetaGroups));
    constexpr uint Scales = kInt8StageScales<F>;
    scales[h * Scales * kInt8FragN + lane] = k.s.x;
    if constexpr (Scales == 2) scales[(h * Scales + 1) * kInt8FragN + lane] = k.s.y;
  }
}

// Subtracts sum_h (sa_h[m] sum_{k in h} qa[m][k]) m_h[n], m_h the min of 32-group h, over the `unit`th 512 inputs: one
// fp16 product of the lane's terms (GGUF_PREFILL_INT8_TERMS) and mins, zeros for a superblock past K.
inline void int8_stage_mins(device const uint4 *headers, device const half4 *terms, device const float4 *units,
                            uint superblocks, uint x, uint unit, thread float (&sums)[kInt8RowFrags][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc =
      matmul2d_descriptor(GGUF_PREFILL_INT8_ROWS, kInt8FragN, GGUF_PREFILL_INT8_TERMS, false, true, false);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto product = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  half4 term[4] = {}, mins[4] = {};
  if (const uint superblock = 2 * unit + x / 2; superblock < superblocks)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      term[i] = terms[(GGUF_PREFILL_INT8_TERMS * unit + 4 * x + i) * 8];
      mins[i] = quant_k4_mins(headers[superblock * QUANT_TILE_ROWS + 8 * i], x % 2);
    }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[4 * j + i] = term[i][j];
      b[4 * i + j] = mins[i][j];
    }
  op.run(a, b, product);
  const float4 scale = -units[unit * 8];
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e)
      sums[f][e] = fma(scale[2 * f + e / 4 % 2], product[kInt8Elements * f + e], sums[f][e]);
}

// A function constant, as a parameter that the loop tests is slower.
constant uint kInt8Ahead [[function_constant(GGUF_CONSTANT_PREFILL_INT8_AHEAD)]];

// Row tile `tile` of the 32 columns from column0, by one of the `simdgroups` that share the stages; one past the
// chunk's rows looks up its share alone. The loops count in int, as the compiler does not unroll them in uint.
template <class F, GgufEpilogue Ep, class Out>
inline void prefill_int8_stage_tile(device const uint4 *codes, device const float4 *scales, device uchar *w0,
                                    device uchar *w1, device uchar *meta, device Out *output, device const bfloat *aux,
                                    PrefillInt8Shape p, uint column0, uint tile, uint simd_group, uint simdgroups,
                                    ushort lane, threadgroup Int8WeightStage<kInt8StageScales<F>> *stages) {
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

  const ushort2 coord = MatmulLaneQuads::at(lane);
  const uint x = coord.x / 4, y = coord.y, row0 = tile * GGUF_PREFILL_INT8_ROWS,
             steps = p.input_size / GGUF_PREFILL_INT8_STAGE_INPUTS, groups = steps * kInt8StageGroups;
  const bool live = row0 < p.rows;
  device const uint4 *headers =
      reinterpret_cast<device const uint4 *>(meta) + quant_tile_index(column0 + y, 0, p.plane_input_size / 256);
  const ulong scale_bytes = gguf_prefill_int8_scale_bytes(p.input_size, p.storage_rows);
  device const half4 *terms = reinterpret_cast<device const half4 *>(scales + scale_bytes / 16) +
                              gguf_int8_tiles_scale(groups, row0 + y, 0) / 4;
  device const float4 *units = scales + gguf_int8_tiles_units_offset(p.input_size, p.storage_rows) / 16 +
                               gguf_int8_tiles_scale(gguf_int8_tiles_units(p.input_size), row0 + y, 0) / 4;
  codes += gguf_int8_tiles_codes(groups, row0 + y, 4 * x) / 16;
  scales += gguf_int8_tiles_scale(groups, row0 + y, 0) / 4;
  const ulong unit = quant_tile_index(column0 + lane, 0, p.plane_input_size / (32 * F::MetaGroups)),
              record = quant_tile_index(column0 + lane, 0, p.plane_input_size / 32);
  w0 += record * F::P0;
  w1 += record * F::P1;
  meta += unit * F::MetaBytes;
  const auto look_up = [&](uint step) __attribute__((always_inline)) {
    const uint group = step * kInt8StageGroups, records = group * QUANT_TILE_ROWS;
    int8_stage_weights<F>(stages[step % 2], w0 + records * F::P0, w1 + records * F::P1,
                          meta + group / F::MetaGroups * QUANT_TILE_ROWS * F::MetaBytes, group % F::MetaGroups,
                          simd_group, simdgroups, lane);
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
    constexpr int Scales = kInt8StageScales<F>;
    threadgroup const Int8WeightStage<Scales> &stage = stages[step % 2];
    threadgroup const uint4 *weights = stage.codes + (y * 4 + x) * 2;
    threadgroup const float4 *runs = stage.scales + x;
#pragma clang loop unroll(disable)
    for (int pair = 0; pair < int(kInt8StageGroups); pair += 2) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int h = pair + i;
        const uint at = step * kInt8StageGroups + h;
        if (!kInt8Ahead) next = rows(at);
        const uint4 a[2] = {next.t0, next.t1}, b[2] = {weights[h * 64], weights[h * 64 + 1]};
        const float4 sa = next.sa;
        if (kInt8Ahead) next = rows(min(at + 1, groups - 1));
        float4 s[Scales][2];
#pragma unroll
        for (int k = 0; k < Scales; ++k) {
          s[k][0] = runs[(h * Scales + k) * 8];
          s[k][1] = runs[(h * Scales + k) * 8 + 4];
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
    constexpr uint kUnitSteps = GGUF_PREFILL_INT8_TERMS / kInt8StageGroups;
    if constexpr (F::Id == GGUF_FMT_Q4K || F::Id == GGUF_FMT_Q5K)
      if (step % kUnitSteps == kUnitSteps - 1 || step + 1 == steps)
        int8_stage_mins(headers, terms, units, p.input_size / 256, x, step / kUnitSteps, sums);
  }
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = row0 + y + f * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + column0 + coord.x + offset.x;
      output[o] = gguf_epilogue<Ep, Out>(sums[f][e], aux, o);
    }
}
