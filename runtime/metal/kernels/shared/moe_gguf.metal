// GGUF MoE experts on the staged decode tile (kernels/common/gguf_staged_tile.h) and, from 32-row tiles on, the matrix
// tile (kernels/common/moe_matrix_tile.h).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/moe_matrix_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"
#include "metal/kernels/common/split_reduce.h"

// An expert pass decodes its tensors' formats alone, function constants 0 and 1 for the down pass (routed, shared) and
// 0-3 for the gate/up pass, and the chained passes 0-3 and 4-5 (ops/MoE.cpp: each pass's once in ascending order, the
// last repeated past them): the GPU compiler builds the loops of every format a pipeline decodes, for each of its
// live-row matmuls, and a cold 32-row down pipeline took 68 s to build with all 44 on the M5 Max, 0.25 s with one.
// moe_formats<Count> runs body(F()) with the format type of `format`, one body per distinct format; an id the pipeline
// does not decode decodes as its first, so every id runs one body.
constant uint kMoeFormat0 [[function_constant(0)]];
constant uint kMoeFormat1 [[function_constant(1)]];
constant uint kMoeFormat2 [[function_constant(2)]];
constant uint kMoeFormat3 [[function_constant(3)]];
template <uint Count> struct moe_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if constexpr (Count > 3)
      if (kMoeFormat3 != kMoeFormat2 && format == kMoeFormat3) return quant_format_switch(kMoeFormat3, body);
    if constexpr (Count > 2)
      if (kMoeFormat2 != kMoeFormat1 && format == kMoeFormat2) return quant_format_switch(kMoeFormat2, body);
    if (kMoeFormat1 != kMoeFormat0 && format == kMoeFormat1) return quant_format_switch(kMoeFormat1, body);
    quant_format_switch(kMoeFormat0, body);
  }
};

// The chained passes' down formats, function constants 4 and 5 (moe_expert_gguf_chained; its gate/up formats are 0-3),
// as moe_formats<2> switches to the down pass's.
constant uint kMoeDownFormat0 [[function_constant(4)]];
constant uint kMoeDownFormat1 [[function_constant(5)]];
struct moe_chained_down_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if (kMoeDownFormat1 != kMoeDownFormat0 && format == kMoeDownFormat1)
      return quant_format_switch(kMoeDownFormat1, body);
    quant_format_switch(kMoeDownFormat0, body);
  }
};

// Function constant 6, which production never defines, so that kMoeColumnTiles folds to true and an expert's only
// tile of at most GGUF_COLUMN_ROWS live rows runs the column tile. The instrumented backend defines it true
// (metal/BackendInstrumentation.hpp: stageExpertTiles): every tile then runs the staged tile, whose 8-, 16-, 32- and
// 64-row matmuls give a row the same bits (gguf-moe), so that a route's output depends on its own row alone, not on how
// many rows its step routes to its expert (moe_expert_slab.h).
constant bool kMoeStagedOnly [[function_constant(6)]];
constant bool kMoeColumnTiles = !is_function_constant_defined(kMoeStagedOnly) || !kMoeStagedOnly;

// Whether a threadgroup of the matrix tile's down pass runs one column tile: that pass's function constant 2, after its
// two formats, is the column tiles one runs (ops::MoeConfig::downColumnTiles).
constant bool kMoeOneDownColumnTile = kMoeFormat2 == 1;

// The down pass of the MoE experts (ops/MoE.cpp; kernels/shared/moe.metal groups the rows): projection 2 of the
// tiles' experts over the intermediate, the routed ones in the chunks of the table at the index after the parameters
// (metal/abi/MoE.h), times their down scales, into bf16 outputs (moe_gguf_expert_tile).
template <ushort Rows, uint Shared, ushort Partitions>
kernel void moe_expert_gguf_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                 device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                 device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                 device const float *expert_scales [[buffer(8)]],
                                 constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[Partitions * kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Shared, 2, Partitions>(input, tiles, tile_count, sw0, sw1, smeta, slots, expert_scales, p, chunks,
                                        group, simd_lane, simd_group, stage, tl,
                                        [&](ulong o, float v) { output[o] = bfloat(v); }, moe_formats<2>(),
                                        kMoeColumnTiles);
}
using MoeExpertGgufKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device bfloat *, device const uint *,
                                 device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2, uint,
                                 uint);
template [[host_name("moe_expert_gguf_m8_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 1, 1>;
template [[host_name("moe_expert_gguf_m16_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 1, 1>;
template [[host_name("moe_expert_gguf_m32_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 1, 1>;
template [[host_name("moe_expert_gguf_m8_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 2, 1>;
template [[host_name("moe_expert_gguf_m16_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 2, 1>;
template [[host_name("moe_expert_gguf_m32_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 2, 1>;
template [[host_name("moe_expert_gguf_m8_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 0, 1>;
template [[host_name("moe_expert_gguf_m16_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 0, 1>;
template [[host_name("moe_expert_gguf_m32_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 0, 1>;
// The 8-row passes of two K partitions (moe_gguf_expert_tile), decode steps' (ops::MoeConfig::gateUpPartitions, downPartitions).
template [[host_name("moe_expert_gguf_m8k2_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 1, 2>;
template [[host_name("moe_expert_gguf_m8k2_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 2, 2>;
template [[host_name("moe_expert_gguf_m8k2_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 0, 2>;
// The 64-row passes, here and below, of a routing of one shared slice, the only one a target of oQh experts has, whose
// other blocks alone run them (ops::selectMoe; ops::MoePlan refuses another's).
template [[host_name("moe_expert_gguf_m64_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<64, 1, 1>;

// An expert's only tile of at most GGUF_COLUMN_ROWS live rows on the matrix passes: a lane's sums of one column
// (column_dot_rows), out of line as moe_gate_up_column is, after the pass filled the pair table. row_at holds copies of
// the row pointer and of K: K by reference lies in the pass's thread memory, and under shader validation a down
// threadgroup then read zeros for its second column tile on, of every tile of up to 16 rows (Apple10 and Apple11,
// macOS 27).
template <class Formats, class RowAt>
__attribute__((noinline)) void moe_matrix_column(Formats formats, RowAt row_at, uint rows, uint K, MoeGgufSegment s,
                                                 uint column, threadgroup half2 *table,
                                                 thread float (&sums)[GGUF_COLUMN_ROWS]) {
  formats(s.format, [&](auto f) {
    column_dot_rows<decltype(f), GGUF_COLUMN_ROWS>(row_at, rows, K, s.w0, s.w1, s.meta, column, 0, K / 32, table, sums);
  });
}

// The 32-row down pass on the matrix tile (ops::MoeConfig::matrixTile), one of the hidden size's column tiles a
// threadgroup or, on a grid of fewer threadgroups, the same number of them in turn each. A down tile's walk of K, the
// intermediate size, is short against what a threadgroup takes to start, which one that runs several tiles pays once.
// The compiler knows of one tile (kMoeOneDownColumnTile), which then runs without a loop: with it the pass took 1-2%
// more time in Q5_K and 8-11% in IQ3_XXS at 256 and 2,048 rows on a 12-core M6.
template <uint Shared>
kernel void moe_expert_gguf_matrix_down(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *smeta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant MoeGgufExpertParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[kQuantPairTableEntries];
  alignas(16) threadgroup float2 scales[GGUF_TILE_COLUMNS / GGUF_COLUMN_COLUMNS][kMoeScaleStage];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *const rows = input + ulong(tile.first_row) * K;
  const auto row_at = [rows, K](uint row) { return rows + ulong(row) * K; };
  // The column tiles are of one tile, whose expert's format fills one pair table for them all.
  moe_formats<2>()(s.format, [&](auto f) {
    quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  });
  const bool column_tile = kMoeColumnTiles && moe_column_tile(tiles, t);
  const uint across = kMoeOneDownColumnTile ? 1 : N / GGUF_TILE_COLUMNS / grid.x;
  for (uint i = 0; i < across; ++i) {
    const uint origin = (group.x * across + i) * GGUF_TILE_COLUMNS + simd_group * GGUF_COLUMN_COLUMNS;
    const ulong out = ulong(tile.first_row) * N + origin;
    if (column_tile) {
      float sums[GGUF_COLUMN_ROWS];
      moe_matrix_column(moe_formats<2>(), row_at, tile.rows, K, s, origin + simd_lane, tl, sums);
      for (uint row = 0; row < tile.rows; ++row) output[out + ulong(row) * N + simd_lane] = bfloat(sums[row] * scale);
    } else {
      MoeMatrixSums sums;
      moe_formats<2>()(s.format, [&](auto f) {
        moe_matrix_sums<decltype(f)>(row_at, tile.rows, K, s, origin, tl, scales[simd_group], ushort(simd_lane), sums);
      });
      moe_matrix_elements(tile.rows, ushort(simd_lane), sums, [&](uint row, uint column, float v) {
        output[out + ulong(row) * N + column] = bfloat(v * scale);
      });
    }
  }
}
using MoeExpertGgufMatrixDownKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                           device uchar *, device uchar *, device uchar *, device bfloat *,
                                           device const uint *, device const float *, constant MoeGgufExpertParams &,
                                           constant ulong *, uint2, uint2, uint, uint);
template [[host_name("moe_expert_gguf_matrix_down")]] kernel MoeExpertGgufMatrixDownKernel
    moe_expert_gguf_matrix_down<1>;
template [[host_name("moe_expert_gguf_matrix_down_s2")]] kernel MoeExpertGgufMatrixDownKernel
    moe_expert_gguf_matrix_down<2>;
template [[host_name("moe_expert_gguf_matrix_down_s0")]] kernel MoeExpertGgufMatrixDownKernel
    moe_expert_gguf_matrix_down<0>;

// The gate and up passes in one (ops/MoE.cpp): threadgroup (x, y) runs a gate simdgroup and an up simdgroup on the same
// 32 columns of tile y, grid (N / 32, tiles), each through its own stage in its own pass's formats, as in
// moe_gguf_expert_tile. Every pass ends in a tail that leaves cores idle; one pass of gate and up has one tail, which
// runs 1-5% faster than the two passes from two lanes or 16-row chunks up. Where gate and up share their routed and
// their shared formats the two read one pair table, otherwise (_gate_up_mixed: a GGUF may store a shared expert's gate
// and up in different formats) each its own, a kilobyte more threadgroup memory that costs up to 5%. Every thread fills
// the tables before one barrier (none without a table), so the simdgroups' walks, of different formats, meet no barrier
// but their own. Each simdgroup parks bf16 of its sums in its stage, which its loop no longer reads, and the up
// simdgroup writes bf16(up) * silu(gate) as gguf_epilogue<EpUpWithGate> does, so the intermediate is bitwise that of
// the gate and up passes apart (moe_gguf_expert_tile of projections 0 and 1), which gguf-moe's reference runs. Each
// simdgroup's sums are its expert's scale of its projection (moe_expert_scale, `scale`) times the products'.
// Activation: the up simdgroup's output, Activation::value(up, gate) of the bf16 up and gate values: MoeSiluGate's
// bf16(up) * silu(gate), as gguf_epilogue<EpUpWithGate>, or a compiled routing's (kernels/common/softcapped_swiglu.h).
struct MoeSiluGate {
  static float value(float up, float gate) { return up * splash_silu(gate); }
};
// The input rows of a column tile's live rows: its grouped rows, or a narrow step's rows in place
// (moe_expert_gguf_gate_up).
struct MoeColumnRows {
  device bfloat *row[GGUF_COLUMN_ROWS];
};
// The gate/up pass's column tile (moe_column_tile): a simdgroup's sums of its 32 columns over groups [g_begin, g_end)
// of K, out of line: inlined in every format, it grew the 32-row kernel until a 10-core M4 (Apple9) under shader
// validation summed one element of the staged accumulator wrongly, the same kernel right without validation.
__attribute__((noinline)) void moe_gate_up_column(MoeColumnRows x, uint rows, uint K, MoeGgufSegment s, uint column,
                                                  uint g_begin, uint g_end, threadgroup half2 *table,
                                                  thread float (&sums)[GGUF_COLUMN_ROWS]) {
  moe_formats<4>()(s.format, [&](auto f) {
    column_dot_rows<decltype(f), GGUF_COLUMN_ROWS>([&](uint r) { return x.row[r]; }, rows, K, s.w0, s.w1, s.meta,
                                                   column, g_begin, g_end, table, sums);
  });
}
// A gate/up simdgroup's staged tile of R rows in format F over steps [step_begin, step_end) of K
// (moe_expert_gguf_gate_up), out of line as the column tile is, parking its sums in `park`, its stage, which its
// loop no longer reads: times `scale` as bf16 where it sums all of K, as they are in fp32 where it sums a partition
// (Partial). Inlined in the pass, a 10-core M4 (Apple9) under shader validation summed one element of the shared
// expert's staged accumulator wrongly once the pass decoded its formats alone (moe_formats).
template <class F, ushort R, bool Partial>
__attribute__((noinline)) void moe_gate_up_staged(device bfloat *x, MoeGgufSegment s, float scale, uint K,
                                                  uint origin, threadgroup half *my, threadgroup half2 *table,
                                                  uint simd_lane, uint step_begin, uint step_end) {
  auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
  gguf_zero(acc);
  staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, s.w0, s.w1, s.meta, K, origin, my, table,
                                                                 simd_lane, step_begin, step_end, step_begin, acc);
  if constexpr (Partial)
    gguf_elements(acc, [&](uint row, uint column, float v) {
      reinterpret_cast<threadgroup float *>(my)[row * GGUF_STAGED_COLUMNS + column] = v;
    });
  else
    gguf_elements(acc, [&](uint row, uint column, float v) {
      reinterpret_cast<threadgroup bfloat *>(my)[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
}
// The gate and up passes in one over a tile's K partitions (Partitions, MoeConfig::gateUpPartitions, downPartitions): threadgroup (x, y)
// runs 2 * Partitions simdgroups on the same 32 columns of tile y, simdgroup s the gate (s % 2 == 0) or the up of
// partition s / 2 of K (moe_partition_first), each in its own stage. One partition: the gate simdgroup parks bf16 of
// its sums times its scale in its stage (`gate`), and the up simdgroup writes Activation::value of its own and the
// gate's. More: every simdgroup parks its fp32 sums in its stage, and after a barrier the partition-0 gate
// simdgroup parks bf16 of the partitions' sum in order times its scale past the sums it read (`gate`, a stage's
// second half), and after another the partition-0 up simdgroup writes the activation of its partitions' sum.
// moe_gguf_gate_up_tile runs threadgroup (x, y)'s tile of the pass, in the stage and tables its kernel declares
// (moe_expert_gguf_gate_up, moe_expert_gguf_chained below).
template <ushort Rows, ushort Tables, uint Shared, class Activation, ushort Partitions, class Output>
inline void moe_gguf_gate_up_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                  device const uint *tile_count, device uchar *gsw0, device uchar *gsw1,
                                  device uchar *gsmeta, device uchar *usw0, device uchar *usw1, device uchar *usmeta,
                                  Output output, device const uint *slots, device const float *expert_scales,
                                  device const uint *grouped_routes, constant MoeGgufGateUpParams &p,
                                  constant ulong *chunks, uint2 group, uint simd_lane, uint simd_group,
                                  threadgroup half *stage, threadgroup half2 *tl) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const bool up = simd_group % 2 == 1;
  const uint partition = simd_group / 2;
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint thread_index = simd_group * 32 + simd_lane;
  bool tables = false;
  moe_formats<4>()(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, Partitions * GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_formats<4>()(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index,
                                                Partitions * GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  const uint K = p.input_size, N = p.output_size;
  const uint steps = K / GGUF_STAGED_STEP, first = moe_partition_first(steps, partition, Partitions),
             last = moe_partition_first(steps, partition + 1, Partitions);
  // The input row of the tile's live row `row`: of its grouped row, or a narrow step's row of its route in place.
  const auto input_row = [&](uint row) -> uint {
    return p.input_rows ? grouped_routes[tile.first_row + row] / p.routes_per_row : tile.first_row + row;
  };
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *gate =
      reinterpret_cast<threadgroup bfloat *>(stage + (Partitions > 1 ? kStagedSimdgroupStage / 2 : 0));
  // The tile's live rows, live row `row` at sum row at(row): the gate's sums times its scale parked as bf16, then
  // the up's activation written.
  const auto finish = [&](uint rows, auto sum, auto at) {
    if (partition == 0 && !up)
      for (uint row = 0; row < rows; ++row)
        gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane] = bfloat(sum(at(row)) * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition == 0 && up)
      for (uint row = 0; row < rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = bfloat(Activation::value(
            float(bfloat(sum(at(row)) * scale)), float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
  };
  const auto parked = [&](uint row) { return moe_partition_total<Partitions>(stage, up ? 1 : 0, row, simd_lane); };
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    MoeColumnRows x;
    for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row)
      x.row[row] = input + ulong(input_row(min(row, tile.rows - 1))) * K;
    float sums[GGUF_COLUMN_ROWS];
    moe_gate_up_column(x, tile.rows, K, s, origin + simd_lane, first, last, table, sums);
    if constexpr (Partitions > 1) {
      for (uint row = 0; row < tile.rows; ++row)
        reinterpret_cast<threadgroup float *>(my)[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      finish(tile.rows, parked, [](uint row) { return row; });
    } else {
      finish(tile.rows, [&](uint row) { return sums[row]; }, [](uint row) { return row; });
    }
    return;
  }
  // The staged tile's matmul runs the tile's grouped rows, or a narrow step's input rows, all of them in one 8- or
  // 16-row matmul, of which the up simdgroup stores its routes' rows: a row's sums are the same bits on every tile's
  // matmul (moe_live_rows).
  device bfloat *x = input + (p.input_rows ? 0 : ulong(tile.first_row) * K);
  const auto at = [&](uint row) { return p.input_rows ? input_row(row) : row; };
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the gate fits a stage");
    moe_formats<4>()(s.format, [&](auto f) {
      moe_gate_up_staged<decltype(f), R, (Partitions > 1)>(x, s, scale, K, origin, my, table, simd_lane, first,
                                                          last);
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Partitions > 1) {
      static_assert(R * GGUF_STAGED_COLUMNS * (sizeof(float) + sizeof(bfloat)) <= kStagedSimdgroupStage * sizeof(half),
                    "a partition's sums and the gate fit a stage");
      finish(tile.rows, parked, at);
    } else if (up) {
      // Each simdgroup parked bf16 of its sums times its scale in its stage: the gate's is `gate`.
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = bfloat(Activation::value(
            float(park[at(row) * GGUF_STAGED_COLUMNS + simd_lane]),
            float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
    }
  };
  if (p.input_rows)
    moe_live_rows<(Rows > MOE_NARROW_ROWS ? Rows : MOE_NARROW_ROWS)>(p.input_rows, run);
  else
    moe_live_rows<Rows>(tile.rows, run);
}
template <ushort Rows, ushort Tables, uint Shared, class Activation, ushort Partitions>
kernel void moe_expert_gguf_gate_up(device bfloat *input [[buffer(0)]],
                                    device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                    device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                    device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                    device const uint *slots [[buffer(10)]],
                                    device const float *expert_scales [[buffer(11)]],
                                    device const uint *grouped_routes [[buffer(12)]],
                                    constant MoeGgufGateUpParams &p [[buffer(13)]],
                                    constant ulong *chunks [[buffer(14)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[Partitions * kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation, Partitions>(input, tiles, tile_count, gsw0, gsw1, gsmeta,
                                                                      usw0, usw1, usmeta, output, slots, expert_scales,
                                                                      grouped_routes, p, chunks, group, simd_lane,
                                                                      simd_group, stage, tl);
}
using MoeExpertGgufGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device bfloat *, device const uint *, device const float *,
                                       device const uint *, constant MoeGgufGateUpParams &, constant ulong *, uint2,
                                       uint, uint);
template [[host_name("moe_expert_gguf_m8_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 1, MoeSiluGate, 1>;
// The 16-row passes, a decode step's of 9 to 16 rows on a GPU whose narrow
// steps hold them (ops::selectMoe).
template [[host_name("moe_expert_gguf_m16_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m64_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<64, 1, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m64_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<64, 2, 1, MoeSiluGate, 1>;
// A compiled routing's softcapped activation (ops::kCompiledMoeRoutings), without a shared expert.
template [[host_name("moe_expert_gguf_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 0, SoftcappedSwiglu<4, 25>, 1>;

// The 32-row gate/up pass on the matrix tile (ops::MoeConfig::matrixTile), which reads the step's rows in place
// (MoeGgufGateUpParams::input_rows): moe_expert_gguf_gate_up's grid, simdgroups and activation, the gate's bf16 sums
// parked in the threadgroup's `gate`.
template <ushort Tables, uint Shared, class Activation>
kernel void moe_expert_gguf_matrix_gate_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], device const uint *grouped_routes [[buffer(12)]],
    constant MoeGgufGateUpParams &p [[buffer(13)]], constant ulong *chunks [[buffer(14)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  alignas(16) threadgroup float2 scales[2][kMoeScaleStage];
  threadgroup bfloat gate[kMoeMatrixRows][GGUF_COLUMN_COLUMNS];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint thread_index = simd_group * 32 + simd_lane;
  bool tables = false;
  moe_formats<4>()(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_formats<4>()(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool up = simd_group == 1;
  const MoeGgufSegment s = up ? us : gs;
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  const uint K = p.input_size, N = p.output_size, origin = group.x * GGUF_COLUMN_COLUMNS;
  const ulong out = ulong(tile.first_row) * N + origin;
  const auto row_at = [&](uint row) {
    return input + ulong(grouped_routes[tile.first_row + row] / p.routes_per_row) * K;
  };
  const auto park = [&](uint row, uint column, float v) { gate[row][column] = bfloat(v * scale); };
  const auto activate = [&](uint row, uint column, float v) {
    output[out + ulong(row) * N + column] =
        bfloat(Activation::value(float(bfloat(v * scale)), float(gate[row][column])));
  };
  // The simdgroups meet outside the switches, whose formats may differ.
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    MoeColumnRows x;
    for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row) x.row[row] = row_at(min(row, tile.rows - 1));
    float sums[GGUF_COLUMN_ROWS];
    moe_matrix_column(moe_formats<4>(), [x](uint row) { return x.row[row]; }, tile.rows, K, s, origin + simd_lane,
                      table, sums);
    if (!up)
      for (uint row = 0; row < tile.rows; ++row) park(row, simd_lane, sums[row]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up)
      for (uint row = 0; row < tile.rows; ++row) activate(row, simd_lane, sums[row]);
    return;
  }
  MoeMatrixSums sums;
  moe_formats<4>()(s.format, [&](auto f) {
    moe_matrix_sums<decltype(f)>(row_at, tile.rows, K, s, origin, table, scales[simd_group], ushort(simd_lane), sums);
  });
  if (!up) moe_matrix_elements(tile.rows, ushort(simd_lane), sums, park);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up) moe_matrix_elements(tile.rows, ushort(simd_lane), sums, activate);
}
template [[host_name("moe_expert_gguf_matrix_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_matrix_gate_up<1, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_matrix_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_matrix_gate_up<2, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_matrix_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_matrix_gate_up<1, 2, MoeSiluGate>;
template [[host_name("moe_expert_gguf_matrix_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_matrix_gate_up<2, 2, MoeSiluGate>;
template [[host_name("moe_expert_gguf_matrix_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_matrix_gate_up<1, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_matrix_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_matrix_gate_up<2, 0, SoftcappedSwiglu<4, 25>>;

// The 8-row passes of two K partitions, decode steps' (ops::MoeConfig::gateUpPartitions, downPartitions).
template [[host_name("moe_expert_gguf_m8k2_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 1, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 1, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 2, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 2, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 0, SoftcappedSwiglu<4, 25>, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 0, SoftcappedSwiglu<4, 25>, 2>;

// The gate/up and down passes of a decode step in one dispatch (ops::MoeConfig::chainedPasses, ops/MoE.cpp): the
// down threadgroups start beside the gate/up pass's last ones, where the passes apart leave cores idle through the
// gate/up pass's tail and pay a dependent dispatch. Threadgroup i of the grid of the live tiles' G + D threadgroups
// each (MoeTileCount::chained_grid), G = intermediate / 32 and D = hidden / 64 column tiles a tile, runs gate/up
// column tile i % G of tile i / G below G * tiles, as moe_expert_gguf_gate_up runs it, and from there down column
// tile j % D of tile j / D, j = i - G * tiles, as moe_expert_gguf_down does, in the formats of function constants
// 0-3 (gate/up) and 4-5 (down): every intermediate and output is the bits of the passes apart. A tile's down
// threadgroups wait for its gate/up ones through the tile's counters, which the grouping zeroes (MoeTileCount): each
// gate/up threadgroup arrives at the tile's count, split_arrive_last's fences around it, and the last marks each down
// column tile's word ready. A down threadgroup loads its word, at most p.polls times (MOE_CHAINED_POLLS), and runs its
// tile once it is ready; if it never is, the threadgroup marks it given up and returns, and the last arrival, which
// finds that mark where it marks the word ready, runs the tile itself. Of the two exchanges the second sees the
// first's mark, so every down tile runs once, after its tile's gate/up tiles, and no threadgroup waits on another but
// for its bounded loads. The fences order the handoff. The intermediate also needs
// device coherence on both sides: a fence alone does not make ordinary device stores visible to another group.
// The down pass loads its own live rows through that pointer, including the staged matmul's left operand.
constant constexpr uint kMoeChainedReady = 1, kMoeChainedGivenUp = 2;
static_assert(MOE_CHAINED_MAX_DOWN_COLUMNS <= GGUF_STAGED_THREADS, "a thread marks each down column tile");
template <ushort Rows, ushort Tables, uint Shared, class Activation, ushort Partitions>
kernel void moe_expert_gguf_chained(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device coherent(device) bfloat *intermediate [[buffer(9)]],
    device const uint *slots [[buffer(10)]], device const float *expert_scales [[buffer(11)]],
    device const uint *grouped_routes [[buffer(12)]], device uchar *dsw0 [[buffer(13)]],
    device uchar *dsw1 [[buffer(14)]], device uchar *dsmeta [[buffer(15)]], device bfloat *output [[buffer(16)]],
    constant MoeGgufChainedParams &p [[buffer(17)]], constant ulong *chunks [[buffer(18)]],
    uint i [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[Partitions * kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  threadgroup uint arrival[1], marks[MOE_CHAINED_MAX_DOWN_COLUMNS];
  const uint G = p.gate_up.output_size / GGUF_STAGED_COLUMNS, D = p.down.output_size / GGUF_TILE_COLUMNS;
  const uint live = tile_count[0];
  device atomic_uint *counters =
      reinterpret_cast<device atomic_uint *>(tile_count + sizeof(MoeTileCount) / sizeof(uint));
  const auto down = [&](uint x, uint y) {
    moe_gguf_expert_tile<Rows, Shared, 2, Partitions, true>(intermediate, tiles, tile_count, dsw0, dsw1, dsmeta, slots,
                                                      expert_scales, p.down, chunks, uint2(x, y), simd_lane,
                                                      simd_group, stage, tl,
                                                      [&](ulong o, float v) { output[o] = bfloat(v); },
                                                      moe_chained_down_formats(), kMoeColumnTiles);
  };
  if (i < G * live) {
    const uint y = i / G;
    moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation, Partitions>(
        input, tiles, tile_count, gsw0, gsw1, gsmeta, usw0, usw1, usmeta, intermediate, slots, expert_scales,
        grouped_routes, p.gate_up, chunks, uint2(i % G, y), simd_lane, simd_group, stage, tl);
    device atomic_uint *tile = counters + y * moe_chained_tile_words(D);
    if (!split_arrive_last(tile, G, thread_index, arrival)) return;
    if (thread_index < D)
      marks[thread_index] = atomic_exchange_explicit(tile + 1 + thread_index, kMoeChainedReady, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = 0; x < D; ++x)
      if (marks[x] == kMoeChainedGivenUp) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        down(x, y);
      }
    return;
  }
  const uint j = i - G * live, y = j / D, x = j % D;
  device atomic_uint *mark = counters + y * moe_chained_tile_words(D) + 1 + x;
  if (thread_index == 0) {
    bool ready = false;
    for (uint poll = 0; poll < p.polls && !ready; ++poll)
      ready = atomic_load_explicit(mark, memory_order_relaxed) == kMoeChainedReady;
    arrival[0] = ready || atomic_exchange_explicit(mark, kMoeChainedGivenUp, memory_order_relaxed) == kMoeChainedReady;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!arrival[0]) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  down(x, y);
}
using MoeExpertGgufChainedKernel = void(device bfloat *, device const MoeTileDescriptor *, device uint *,
                                        device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                        device uchar *, device coherent(device) bfloat *, device const uint *, device const float *,
                                        device const uint *, device uchar *, device uchar *, device uchar *,
                                        device bfloat *, constant MoeGgufChainedParams &, constant ulong *, uint, uint,
                                        uint, uint);
// A decode step's tiles (ops::selectMoe): 8 rows in one or two K partitions, 16 and 32 rows in one; each routing's
// shared slices and activation (ops::kCompiledMoeRoutings), one pair table or two (_mixed) as the gate/up pass's.
#define MOE_CHAINED_INSTANCES(Name, Rows, Partitions)                                                                \
  template [[host_name(Name "_chained")]] kernel MoeExpertGgufChainedKernel                                         \
      moe_expert_gguf_chained<Rows, 1, 1, MoeSiluGate, Partitions>;                                                  \
  template [[host_name(Name "_chained_mixed")]] kernel MoeExpertGgufChainedKernel                                   \
      moe_expert_gguf_chained<Rows, 2, 1, MoeSiluGate, Partitions>;                                                  \
  template [[host_name(Name "_chained_s2")]] kernel MoeExpertGgufChainedKernel                                      \
      moe_expert_gguf_chained<Rows, 1, 2, MoeSiluGate, Partitions>;                                                  \
  template [[host_name(Name "_chained_mixed_s2")]] kernel MoeExpertGgufChainedKernel                                \
      moe_expert_gguf_chained<Rows, 2, 2, MoeSiluGate, Partitions>;                                                  \
  template [[host_name(Name "_chained_s0_softcap4_25")]] kernel MoeExpertGgufChainedKernel                          \
      moe_expert_gguf_chained<Rows, 1, 0, SoftcappedSwiglu<4, 25>, Partitions>;                                      \
  template [[host_name(Name "_chained_mixed_s0_softcap4_25")]] kernel MoeExpertGgufChainedKernel                    \
      moe_expert_gguf_chained<Rows, 2, 0, SoftcappedSwiglu<4, 25>, Partitions>;
MOE_CHAINED_INSTANCES("moe_expert_gguf_m8", 8, 1)
MOE_CHAINED_INSTANCES("moe_expert_gguf_m8k2", 8, 2)
MOE_CHAINED_INSTANCES("moe_expert_gguf_m16", 16, 1)
MOE_CHAINED_INSTANCES("moe_expert_gguf_m32", 32, 1)
#undef MOE_CHAINED_INSTANCES
