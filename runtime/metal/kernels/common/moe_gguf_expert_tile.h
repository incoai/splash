#pragma once
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

// Where a column tile's rows lie, worked out once: row_at may load a row's route, too much for each step of the walk.
template <class Row> struct MoeColumnRows {
  Row row[GGUF_COLUMN_ROWS];
};
// noinline and row_at's by-value captures work around miscompiles under shader validation: wrong staged sums on Apple9,
// zero row pointers in the down pass on Apple10 and 11.
template <bool SumScales, class Formats, class RowAt>
__attribute__((noinline)) void moe_column_sums(Formats formats, RowAt row_at, uint rows, uint K, MoeGgufSegment s,
                                               uint column, threadgroup half2 *table,
                                               thread float (&sums)[GGUF_COLUMN_ROWS]) {
  MoeColumnRows<decltype(row_at(0u))> x;
#pragma unroll
  for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row) x.row[row] = row_at(min(row, rows - 1));
  formats(s.format, [&](auto f) {
    column_dot_rows<decltype(f), GGUF_COLUMN_ROWS, SumScales>([x](uint row) { return x.row[row]; }, rows, K, s.w0,
                                                              s.w1, s.meta, column, 0, K / 32, table, sums);
  });
}

// A chained down tile may read only its live rows: the next expert may still be writing its own.
template <ushort Rows, bool Chained>
inline auto moe_tile_input_rows(uint live) {
  if constexpr (Chained) return dextents<int, 1>{int(live)};
  else return extents<int, Rows>{};
}

struct MoePlainSum {
  static float value(float v) { return v; }
};
// Store the epilogue of each expert sum, rounding to bf16 unless a full precision tail is requested.
template <ushort Rows, uint Shared, uint Projection, bool Chained = false, class Epilogue = MoePlainSum,
          bool FullPrecisionTail = false, class Store,
          class Formats = any_quant_format, class Input>
inline void moe_gguf_expert_tile(Input input, device const MoeTileDescriptor *tiles,
                                 device const uint *tile_count, device uchar *sw0, device uchar *sw1,
                                 device uchar *smeta, device const uint *slots, device const float *expert_scales,
                                 constant MoeGgufExpertParams &p, constant ulong *chunks, uint2 group,
                                 uint simd_lane, uint simd_group, threadgroup half *stage, threadgroup half2 *tl,
                                 Store store, Formats formats = Formats(), bool column_tiles = true) {
  static_assert(Chained == kCoherentInput<Input>, "a chained down pass must read coherent intermediates");
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  auto x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  const uint steps = p.input_size / GGUF_STAGED_STEP;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  if (column_tiles && moe_column_tile(tiles, t)) {
    formats(s.format, [&](auto f) {
      quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    });
    const uint K = p.input_size;
    float sums[GGUF_COLUMN_ROWS];
    moe_column_sums<false>(formats, [x, K](uint row) { return x + ulong(row) * K; }, tile.rows, K, s,
                           origin + simd_lane, tl, sums);
    for (uint row = 0; row < tile.rows; ++row)
      store(out + ulong(row) * p.output_size + origin + simd_lane, Epilogue::value(sums[row] * scale));
    return;
  }
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        s.format, x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl, simd_group * 32 + simd_lane, simd_lane,
        0, steps, 0, acc, formats, moe_tile_input_rows<R, Chained>(tile.rows));
    if constexpr (FullPrecisionTail) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        if (row < tile.rows) store(out + ulong(row) * p.output_size + origin + column, Epilogue::value(v * scale));
      });
      return;
    }
    // A tile of R live rows stores its sums as they are. A partial tile parks
    // them as bf16 in the simdgroup's stage, which its walk no longer reads,
    // and each lane stores its column of the live rows. On the down pass of a
    // 35B 2048-row chunk (16-core M5 Pro), a guard on each element's row took
    // 17% more time, and parking every tile 2%.
    if (tile.rows == R) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        store(out + ulong(row) * p.output_size + origin + column, Epilogue::value(v * scale));
      });
      return;
    }
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the sums fit a stage");
    threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
    // Every simdgroup of the threadgroup reaches this barrier: tile.rows is the threadgroup's.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      park[row * GGUF_STAGED_COLUMNS + column] = bfloat(Epilogue::value(v * scale));
    });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < tile.rows; ++row)
      store(out + ulong(row) * p.output_size + origin + simd_lane, float(park[row * GGUF_STAGED_COLUMNS + simd_lane]));
  };
  moe_live_rows<Rows>(tile.rows, run);
}
