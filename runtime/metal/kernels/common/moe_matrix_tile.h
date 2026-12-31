#pragma once
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/quant_entries.h"

// The matrix tile of an expert pass: an expert's rows lie apart, so each lane reads its inputs from the rows where they
// are, with no gather. Only for Apple10 and Apple11: Apple9 lays out the left operand differently.
constant constexpr uint kMoeMatrixFragments = 2, kMoeMatrixRows = kMoeMatrixFragments * GGUF_FRAGMENT_ROWS;
typedef float MoeMatrixSums[kMoeMatrixFragments][16];
static_assert(GGUF_COLUMN_COLUMNS == GGUF_STAGED_COLUMNS &&
                  GGUF_STAGED_THREADS / 32 == GGUF_TILE_COLUMNS / GGUF_COLUMN_COLUMNS,
              "a matrix pass's simdgroup takes a staged simdgroup's columns");

// Formats whose scales are bit fields in a header of eight groups: each lane parses its own column and stages the
// scales for all. Formats read by entry must not stage: that lost sums under shader validation.
constant constexpr uint kMoeStagedPairs = 8, kMoeScaleStage = kMoeStagedPairs * GGUF_COLUMN_COLUMNS;
template <class F>
constant constexpr bool kMoeStagesScales = F::Id == GGUF_FMT_Q4K || F::Id == GGUF_FMT_Q5K || F::Id == GGUF_FMT_Q3K ||
                                           F::Id == GGUF_FMT_Q2K || F::Id == GGUF_FMT_NVFP4;

// rows[fi][r] points at row y + 8 r of fragment fi, from the lane's first input on; Four reads four or eight inputs.
template <class F, ushort Fragments, class Four>
inline void moe_matrix_walk(thread Four (&rows)[Fragments][2], uint input_size, MoeGgufSegment s, uint column0,
                            threadgroup half2 *table, threadgroup float2 *scales, ushort lane,
                            thread MoeMatrixSums &sums) {
  constexpr uint Pairs = F::Group == 16 ? 2 : 1, StagedGroups = kMoeStagedPairs / Pairs;
  static_assert(!kMoeStagesScales<F> || (F::MetaGroups == 8 && !F::ScaleInChunk),
                "a lane stages the scales of a header of eight groups");
  constexpr auto descriptor = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, GGUF_COLUMN_COLUMNS, kMatrixStep, false, true,
                                                  false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  // Two variables because cooperative tensors cannot be array elements; one fragment leaves the second unused.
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
  // The 32 columns lie in one plane tile. c0, c1 and cm start at the lane's first column, `own` at the one it stages.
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
          const DequantCoef k = dequant_coef<F>(F::coef(m, ushort(g % F::MetaGroups + i)));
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
      const typename F::Chunk q = F::loadChunk(g0 + 8 * j * F::P0, g1 + 8 * j * F::P1, chunk);
      DequantCoef k;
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
        k = dequant_coef_at<F>(cm + unit + 8 * j * F::MetaBytes, ushort(g % F::MetaGroups), q);
      }
      dequant_chunk<F>(q, k, table, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        second[4 * j + i] = hi[i];
      }
    }
    each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
      // Adds four inputs of each of the lane's two rows, and the other lanes', times `weights`.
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
      multiply(x0[0], x1[0], first);
      multiply(x0[kMatrixStep / 4], x1[kMatrixStep / 4], second);
    });
  }
  each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) sums[fi][e] = total[e];
  });
}

// The same of a format read by entry, whose lane takes entry x / 4 of a group: the group's products are of the entries'
// first halves, then of their second, another order than the staged tile's. One product takes all rows. Beside one
// fragment's sums a lane holds a whole group; beside two it is faster to load the group again for its second half.
template <class F, ushort Fragments, class Four>
inline void moe_entry_walk(thread Four (&rows)[Fragments][2], uint input_size, MoeGgufSegment s, uint column0,
                           ushort lane, thread MoeMatrixSums &sums) {
  constexpr auto descriptor = matmul2d_descriptor(Fragments * GGUF_FRAGMENT_ROWS, GGUF_COLUMN_COLUMNS, kMatrixStep,
                                                  false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  // Of one fragment's halves the second: one tensor filled for each in turn from an array lost sums under shader
  // validation.
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto total = op.template get_destination_cooperative_tensor<decltype(left), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < Fragments * 16; ++e) total[e] = 0.0f;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort entry = coord.x / 4;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column0 / QUANT_TILE_ROWS, plane_row = column0 % QUANT_TILE_ROWS + coord.y;
  device uchar *c0 = s.w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0,
               *c1 = s.w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1,
               *cm = s.meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  for (uint g = 0; g < groups; ++g) {
    device uchar *g0 = c0 + ulong(g) * QUANT_TILE_ROWS * F::P0, *g1 = c1 + ulong(g) * QUANT_TILE_ROWS * F::P1,
                 *gm = cm + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes;
    const auto decode = [&](ushort j, thread half4 &lo, thread half4 &hi) __attribute__((always_inline)) {
      const float d = quant_entry_scale<F>(F::loadMeta(gm + 8 * j * F::MetaBytes), ushort(g % F::MetaGroups), entry);
      QuantEntries<F>::decode(g0 + 8 * j * F::P0, g1 + 8 * j * F::P1, d, entry, lo, hi);
    };
    uint2 inputs[2 * Fragments][2];
    // Adds the products of the entries' first or second halves; one fragment's rows load both with the first.
    const auto multiply = [&](ushort part, thread auto &weights) __attribute__((always_inline)) {
#pragma unroll
      for (ushort r = 0; r < 2 * Fragments; ++r) {
        const Four from = rows[r / 2][r % 2] + g * 8;
        if (part == 0 || Fragments > 1) inputs[r][part] = from[part];
        if (part == 0 && Fragments == 1) inputs[r][1] = from[1];
        const bfloat4 x = as_type<bfloat4>(inputs[r][part]);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[4 * r + i] = x[i];
      }
      op.run(left, weights, total);
    };
    if constexpr (Fragments == 1) {
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        half4 lo, hi;
        decode(j, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          first[4 * j + i] = lo[i];
          second[4 * j + i] = hi[i];
        }
      }
      multiply(0, first);
      multiply(1, second);
    } else {
#pragma unroll
      for (ushort part = 0; part < 2; ++part) {
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
          half4 halves[2];
          decode(j, halves[0], halves[1]);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) first[4 * j + i] = halves[part][i];
        }
        multiply(part, first);
      }
    }
  }
#pragma unroll
  for (ushort e = 0; e < Fragments * 16; ++e) sums[e / 16][e % 16] = total[e];
}

// Sums 32 columns over all of K for up to kMoeMatrixRows live rows; row_at(row) points at a live row, and the last one
// stands in for those missing. Bit-identical to the staged tile except in the formats read by entry.
template <class F, class RowAt>
inline void moe_matrix_sums(RowAt row_at, uint rows, uint input_size, MoeGgufSegment s, uint column0,
                            threadgroup half2 *table, threadgroup float2 *scales, ushort lane,
                            thread MoeMatrixSums &sums) {
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const auto run = [&](auto fragments) {
    constexpr ushort Fragments = decltype(fragments)::value;
    constexpr bool Entries = QuantEntries<F>::value;
    decltype(input_cast<uint2>(row_at(0u))) x[Fragments][2];
#pragma unroll
    for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
      for (ushort r = 0; r < 2; ++r)
        x[fi][r] = input_cast<uint2>(row_at(min(fi * GGUF_FRAGMENT_ROWS + coord.y + 8 * r, rows - 1)) +
                                     coord.x * (Entries ? 2 : 1));
    if constexpr (Entries) moe_entry_walk<F, Fragments>(x, input_size, s, column0, lane, sums);
    else moe_matrix_walk<F, Fragments>(x, input_size, s, column0, table, scales, lane, sums);
  };
  if (rows <= GGUF_FRAGMENT_ROWS) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, kMoeMatrixFragments>());
}
// Calls fn(row, column, sum) for the lane's sums of live rows.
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
