#pragma once
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/quant_entries.h"

// The matrix tile of an expert pass (MoeConfig::matrixTile, kernels/shared/moe_gguf.metal): a simdgroup's sums of 32
// columns over all of K for a tile of at most kMoeMatrixRows live rows, in the dense matrix tile's matmuls and operand
// layouts (kernels/common/gguf_matrix_tile.h). An expert's rows lie apart, so the lanes load them too: lane (x, y) =
// MatmulLaneQuads::at holds inputs x .. x + 3 of a step in rows y and y + 8 of a fragment and takes them from each row
// where it lies, with no gather before the pass. For Apple10 and Apple11 alone: Apple9's left operand lies otherwise,
// and its plans take no matrix pass (ops::MatmulLanes).
constant constexpr uint kMoeMatrixFragments = 2, kMoeMatrixRows = kMoeMatrixFragments * GGUF_FRAGMENT_ROWS;
typedef float MoeMatrixSums[kMoeMatrixFragments][16];
// The passes take the staged tile's grid (ops/MoE.cpp: a gate/up threadgroup GGUF_STAGED_COLUMNS columns, a down one
// GGUF_TILE_COLUMNS) and threads: a simdgroup of the matrix tile owns GGUF_COLUMN_COLUMNS of them.
static_assert(GGUF_COLUMN_COLUMNS == GGUF_STAGED_COLUMNS &&
                  GGUF_STAGED_THREADS / 32 == GGUF_TILE_COLUMNS / GGUF_COLUMN_COLUMNS,
              "a matrix pass's simdgroup takes a staged simdgroup's columns");

// Four lanes read a column's group, a chunk each, and need its scales. Q4_K, Q5_K, Q3_K, Q2_K and NVFP4 pack a
// super-block's in bit fields of its header, eight groups': a lane parses its own column's alone and stages them for
// the four, the next eight pairs of a scale and an offset at a time: eight groups', or four groups' of two scales.
// Q6_K's, whole bytes, and IQ4_XS's, three shifts of two words, are as fast parsed four times over. Those of a format
// read by entry (IQ1_M's) are parsed so too: staged, its down pass of one column tile a threadgroup lost sums under
// shader validation, zeros for up to three of a simdgroup's in rows 8 to 15 of tiles of 30 to 32, in some 4% of steps
// on a 12-core M6 and 0.5% on a 32-core M5 Max (macOS 27), though never without validation.
constant constexpr uint kMoeStagedPairs = 8, kMoeScaleStage = kMoeStagedPairs * GGUF_COLUMN_COLUMNS;
template <class F>
constant constexpr bool kMoeStagesScales = F::Id == GGUF_FMT_Q4K || F::Id == GGUF_FMT_Q5K || F::Id == GGUF_FMT_Q3K ||
                                           F::Id == GGUF_FMT_Q2K || F::Id == GGUF_FMT_NVFP4;

// The coefficients moe_dequant_chunk takes, of the format's: a linear format's codes are the low bits of halves there,
// which hold 2^-24 times a code exactly, so its scale is 2^24 times as large and its code offset part of m, exactly.
template <class F> inline QuantCoef moe_chunk_coef(QuantCoef k) {
  if constexpr (F::Kind == QuantLinear && !QuantEntries<F>::value) {
    if constexpr (F::Zero) k.m = -k.s * float(F::Zero);
    k.s *= 0x1p24f;
  }
  return k;
}
// dequant_chunk on moe_chunk_coef's coefficients, the same values: each code pair is two halves as it stands, not
// biased into their normal range and back.
template <class F>
inline void moe_dequant_chunk(typename F::Chunk q, QuantCoef k, threadgroup half2 *table, thread half4 &lo,
                              thread half4 &hi) {
  if constexpr (F::Kind == QuantLinear) {
    const uint4 codes = F::codes(q);
    lo = half4(fma(float4(as_type<half4>(codes.xy)), float4(k.s.x), float4(k.m.x)));
    hi = half4(fma(float4(as_type<half4>(codes.zw)), float4(k.s.y), float4(k.m.y)));
  } else dequant_chunk<F>(q, k, table, lo, hi);
}

// moe_matrix_sums for the Fragments fragments that hold the tile's rows, rows[fi][r] row y + 8 r of fragment fi from
// the lane's first input on, read four inputs (Four, a pointer to uint2) or eight at a time.
template <class F, ushort Fragments, class Four>
inline void moe_matrix_walk(thread Four (&rows)[Fragments][2], uint input_size, MoeGgufSegment s, uint column0,
                            threadgroup half2 *table, threadgroup float2 *scales, ushort lane,
                            thread MoeMatrixSums &sums) {
  // A lane's eight elements of a column's group, four a matmul, are a chunk's halves, 16 elements apart, or in the
  // formats read by entry an entry's, with its inputs those of the same elements: there a group's products sum in
  // another order than the staged tile's.
  constexpr bool Entries = QuantEntries<F>::value;
  constexpr uint Pairs = F::Group == 16 ? 2 : 1, StagedGroups = kMoeStagedPairs / Pairs;
  static_assert(!kMoeStagesScales<F> || (F::MetaGroups == 8 && !F::ScaleInChunk && !Entries),
                "a lane stages the scales of a header of eight groups");
  constexpr auto descriptor = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, GGUF_COLUMN_COLUMNS, kMatrixStep, false, true,
                                                  false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  // A cooperative tensor is no array element: the fragments' sums are two tensors, the second unused at one fragment.
  static_assert(Fragments == 1 || Fragments == kMoeMatrixFragments, "a simdgroup holds one or two fragments' sums");
  auto s0 = op.template get_destination_cooperative_tensor<decltype(left), decltype(first), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(left), decltype(first), float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    if constexpr (Fragments > 1) fn(ushort(1), s1);
  };
  each([&](ushort, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) total[e] = 0.0f;
  });
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x / 4;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  // The planes of the 32 columns, which lie in one plane tile ([N / 64][G][64][P]), then of the first of the lane's
  // four, y + 8 j, and the metas of the column whose scales the lane stages.
  const uint plane_tile = column0 / QUANT_TILE_ROWS, plane_row = column0 % QUANT_TILE_ROWS;
  device uchar *metas = s.meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  device uchar *c0 = s.w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row + coord.y) * F::P0,
               *c1 = s.w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row + coord.y) * F::P1,
               *cm = metas + coord.y * F::MetaBytes, *own = metas + lane * F::MetaBytes;
  for (uint g = 0; g < groups; ++g) {
    const ulong unit = ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes;
    if constexpr (kMoeStagesScales<F>)
      if (g % StagedGroups == 0) {
        simdgroup_barrier(mem_flags::mem_threadgroup);   // the last groups read what this overwrites
        const typename F::Meta m = F::loadMeta(own + unit);
#pragma unroll
        for (ushort i = 0; i < StagedGroups; ++i) {
          const QuantCoef k = moe_chunk_coef<F>(F::coef(m, ushort(g % F::MetaGroups + i)));
          threadgroup float2 *at = scales + (i * GGUF_COLUMN_COLUMNS + lane) * Pairs;
          at[0] = float2(k.s.x, k.m.x);
          if constexpr (Pairs == 2) at[1] = float2(k.s.y, k.m.y);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    device uchar *g0 = c0 + ulong(g) * QUANT_TILE_ROWS * F::P0, *g1 = c1 + ulong(g) * QUANT_TILE_ROWS * F::P1;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      half4 lo, hi;
      if constexpr (Entries) {
        const float d =
            quant_entry_scale<F>(F::loadMeta(cm + unit + 8 * j * F::MetaBytes), ushort(g % F::MetaGroups), chunk);
        QuantEntries<F>::decode(g0 + 8 * j * F::P0, g1 + 8 * j * F::P1, d, chunk, lo, hi);
      } else {
        const typename F::Chunk q = F::loadChunk(g0 + 8 * j * F::P0, g1 + 8 * j * F::P1, chunk);
        QuantCoef k;
        if constexpr (kMoeStagesScales<F>) {
          threadgroup const float2 *at = scales + ((g % StagedGroups) * GGUF_COLUMN_COLUMNS + coord.y + 8 * j) * Pairs;
          if constexpr (Pairs == 2) {
            const float4 v = *reinterpret_cast<threadgroup const float4 *>(at);
            k = {v.xz, v.yw};
          } else {
            const float2 v = *at;
            k = {float2(v.x), float2(v.y)};
          }
        } else {
          const typename F::Meta m = F::loadMeta(cm + unit + 8 * j * F::MetaBytes);
          if constexpr (F::ScaleInChunk) k = moe_chunk_coef<F>(F::coef(m, q));
          else k = moe_chunk_coef<F>(F::coef(m, ushort(g % F::MetaGroups)));
        }
        moe_dequant_chunk<F>(q, k, table, lo, hi);
      }
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        second[4 * j + i] = hi[i];
      }
    }
    each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
      // The sums plus four inputs of each of the lane's rows, and the other lanes', times `weights`.
      const auto multiply = [&](uint2 x0, uint2 x1, thread auto &weights) __attribute__((always_inline)) {
        const bfloat4 v0 = as_type<bfloat4>(x0), v1 = as_type<bfloat4>(x1);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = v0[i];
          left[4 + i] = v1[i];
        }
        op.run(left, weights, total);
      };
      const Four x0 = rows[fi][0] + g * 8, x1 = rows[fi][1] + g * 8;
      if constexpr (Entries) {
        const uint4 v0 = *input_cast<uint4>(x0), v1 = *input_cast<uint4>(x1);
        multiply(v0.xy, v1.xy, first);
        multiply(v0.zw, v1.zw, second);
      } else {
        multiply(x0[0], x1[0], first);
        multiply(x0[kMatrixStep / 4], x1[kMatrixStep / 4], second);
      }
    });
  }
  each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) sums[fi][e] = total[e];
  });
}

// A simdgroup's sums over all of K of the 32 columns from column0, for a tile of at most kMoeMatrixRows live rows, live
// row `row` at row_at(row), its weights in `s`: the pair table of a codebook format in `table`, and `scales` the
// simdgroup's kMoeScaleStage. Up to 16 rows run one fragment and more run two; a fragment's rows past the live ones are
// the last live row again. The sums stay in the lane's registers, where the pass meets its simdgroups after the
// format's switch. They are the bits of the staged tile's, which sums the same products in the same order, but in the
// formats read by entry (quant_entries.h).
template <class F, class RowAt>
inline void moe_matrix_sums(RowAt row_at, uint rows, uint input_size, MoeGgufSegment s, uint column0,
                            threadgroup half2 *table, threadgroup float2 *scales, ushort lane,
                            thread MoeMatrixSums &sums) {
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const auto run = [&](auto fragments) {
    constexpr ushort Fragments = decltype(fragments)::value;
    decltype(input_cast<uint2>(row_at(0u))) x[Fragments][2];
#pragma unroll
    for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
      for (ushort r = 0; r < 2; ++r)
        x[fi][r] = input_cast<uint2>(row_at(min(fi * GGUF_FRAGMENT_ROWS + coord.y + 8 * r, rows - 1)) +
                                     coord.x * (QuantEntries<F>::value ? 2 : 1));
    moe_matrix_walk<F, Fragments>(x, input_size, s, column0, table, scales, lane, sums);
  };
  if (rows <= GGUF_FRAGMENT_ROWS) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, kMoeMatrixFragments>());
}
// fn(row, column, sum) for the lane's sums of the tile's live rows, which lie in the lane as matrix_sums' do
// (MatmulLaneQuads).
template <class Fn>
inline void moe_matrix_elements(uint rows, ushort lane, thread const MoeMatrixSums &sums, Fn fn) {
  const ushort2 coord = MatmulLaneQuads::at(lane);
#pragma unroll
  for (ushort fi = 0; fi < kMoeMatrixFragments; ++fi)
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMatrixRuns);
      const uint row = fi * GGUF_FRAGMENT_ROWS + coord.y + offset.y;
      if (row < rows) fn(row, uint(coord.x + offset.x), sums[fi][e]);
    }
}
// fn(row, column, float4) for each four-column quad of a lane's live rows (MatmulLaneQuads::Run == 4).
template <class Fn>
inline void moe_matrix_quads(uint rows, ushort lane, thread const MoeMatrixSums &sums, Fn fn) {
  static_assert(MatmulLaneQuads::Run == 4, "each matmul lane quad holds four adjacent columns");
  const ushort2 coord = MatmulLaneQuads::at(lane);
#pragma unroll
  for (ushort fi = 0; fi < kMoeMatrixFragments; ++fi)
#pragma unroll
    for (ushort q = 0; q < 4; ++q) {
      const uint2 offset = MatmulLaneQuads::offset(q * 4, kMatrixRuns);
      const uint row = fi * GGUF_FRAGMENT_ROWS + coord.y + offset.y;
      if (row < rows)
        fn(row, uint(coord.x + offset.x),
           float4(sums[fi][q * 4], sums[fi][q * 4 + 1], sums[fi][q * 4 + 2], sums[fi][q * 4 + 3]));
    }
}
