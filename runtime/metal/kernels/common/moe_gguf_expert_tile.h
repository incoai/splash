#pragma once
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

// The column tile of an expert pass (moe_column_tile): a lane's sums of one column (column_dot_rows) over the tile's
// `rows` live rows, live row r at row_at(r), in the run-time format of `s` among those `formats` switches to, after the
// pass filled its pair table in `table`. Out of line: inlined beside the staged tile, a 10-core M4 (Apple9) under
// shader validation summed one element of the staged accumulator wrongly once the passes decoded their formats alone
// (moe_gguf.metal's moe_formats), the same kernels right without validation. row_at holds copies of the row pointers
// and of K: by reference they lie in the pass's thread memory, and under shader validation the matrix tile's down
// threadgroups then read zeros for their second column tile on, of every tile of up to 16 rows (Apple10 and Apple11,
// macOS 27).
template <class Formats, class RowAt>
__attribute__((noinline)) void moe_column_sums(Formats formats, RowAt row_at, uint rows, uint K, MoeGgufSegment s,
                                               uint column, threadgroup half2 *table,
                                               thread float (&sums)[GGUF_COLUMN_ROWS]) {
  formats(s.format, [&](auto f) {
    column_dot_rows<decltype(f), GGUF_COLUMN_ROWS>(row_at, rows, K, s.w0, s.w1, s.meta, column, 0, K / 32, table, sums);
  });
}

// A chained down tile can read only its own live rows: the next expert
// may still be writing its rows. Pass that limit to the staging loads.
template <ushort Rows, bool Chained>
inline auto moe_tile_input_rows(uint live) {
  if constexpr (Chained) return dextents<int, 1>{int(live)};
  else return extents<int, Rows>{};
}

// A GGUF expert pass of projection Projection (metal/abi/MoE.h: 0 gate, 1 up, 2 down) over the grouped tiles: the
// down pass (kernels/shared/moe_gguf.metal), and the gate and up passes apart of gguf-moe's reference. Threadgroup
// (x, y) computes 64 columns of tile y with the weights of the tile's expert (moe_gguf_segment), the routed ones in the
// chunks of the table `chunks`, of a block whose shared expert is Shared slices (each instance's slices suffix,
// ops::kCompiledMoeRoutings), in the format the tile picks at run time (within -11..+8% of a dispatch per format). Two
// simdgroups each stream their own 32 columns through the decode tile, grid (N / 64, tiles), on 8-row tiles (decode
// steps, short prefill chunks), 16-row tiles (those steps of a target with oQh experts, for its layers of other
// formats) or 32-row tiles (longer chunks, ops::selectMoe), where a tile runs the 8-, 16- or 32-row matmul that holds
// its live rows (moe_live_rows): an expert's last tile is mostly partial. Each matmul sums a row's products over each
// 32-input step as the others do and the steps in one order, so a row's output is the same bits on every tile. An
// expert's only tile of at most GGUF_COLUMN_ROWS live rows runs the column tile instead
// (kernels/common/gguf_column_tile.h, moe_column_tile), each lane one of the simdgroup's columns over the live rows:
// routes spread over many experts leave most decode tiles at one or two rows, where the staged tile's padded matmul
// steps bound it. store(o, v) writes the output element o of the fp32 sum v, which it rounds to bf16 first: a partial
// staged tile hands it the sum it parked as bf16. `formats` switches to the formats the pass decodes (moe_gguf.metal's
// moe_formats, every format for gguf-moe's reference). Without `column_tiles` every tile runs the staged tile
// (moe_gguf.metal's kMoeColumnTiles). Each sum is its expert's scale of the projection (moe_expert_scale) times the
// products'.
template <ushort Rows, uint Shared, uint Projection, bool Chained = false, class Store,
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
  if (!moe_expert_in_range(p.tiles, tile.expert, p.experts)) return;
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
    moe_column_sums(formats, [x, K](uint row) { return x + ulong(row) * K; }, tile.rows, K, s, origin + simd_lane, tl,
                    sums);
    for (uint row = 0; row < tile.rows; ++row)
      store(out + ulong(row) * p.output_size + origin + simd_lane, sums[row] * scale);
    return;
  }
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        s.format, x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl, simd_group * 32 + simd_lane, simd_lane,
        0, steps, 0, acc, formats, moe_tile_input_rows<R, Chained>(tile.rows));
    // A tile of R live rows stores its sums as they are. A partial tile parks
    // them as bf16 in the simdgroup's stage, which its walk no longer reads,
    // and each lane stores its column of the live rows. On the down pass of a
    // 35B 2048-row chunk (16-core M5 Pro), a guard on each element's row took
    // 17% more time, and parking every tile 2%.
    if (tile.rows == R) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        store(out + ulong(row) * p.output_size + origin + column, v * scale);
      });
      return;
    }
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the sums fit a stage");
    threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
    // Past the products, of the stage the park takes, a threadgroup barrier before the lanes go on, as the prompt
    // attention's steps (splash_attention_chunk_split): a partial tile's simdgroups all park, as tile.rows is the
    // threadgroup's.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < tile.rows; ++row)
      store(out + ulong(row) * p.output_size + origin + simd_lane, float(park[row * GGUF_STAGED_COLUMNS + simd_lane]));
  };
  moe_live_rows<Rows>(tile.rows, run);
}
