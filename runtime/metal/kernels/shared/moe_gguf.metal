// GGUF MoE experts on the staged decode tile (kernels/common/gguf_staged_tile.h), which runs Apple9's passes and, on
// Apple10 and Apple11, those of a target of oQh experts for its blocks of other formats, and on the matrix tile
// (kernels/common/moe_matrix_tile.h), which runs the other passes of Apple10 and Apple11 (ops::selectMoe,
// ops::MoeConfig::matrixTile), each running an expert's only tile of at most GGUF_COLUMN_ROWS live rows on the column
// tile (moe_column_sums).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/moe_matrix_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"
#include "metal/kernels/common/split_reduce.h"

// An expert pass decodes its tensors' formats alone (metal/abi/MoE.h MOE_CONSTANT_*): the down pass's routed and
// shared ones in MOE_CONSTANT_FORMAT0-1, the gate/up pass's in 0-3, and the chained passes' gate/up ones in 0-3 and
// down ones in MOE_CONSTANT_DOWN_FORMAT0-1 (ops/MoE.cpp: each pass's once in ascending order, the last repeated past
// them): the GPU compiler builds the loops of every format a pipeline decodes, for each of its live-row matmuls, and a
// cold 32-row down pipeline took 68 s to build with all 44 on the M5 Max, 0.25 s with one.
// moe_formats<Count> runs body(F()) with the format type of `format`, one body per distinct format; an id the pipeline
// does not decode decodes as its first, so every id runs one body.
constant uint kMoeFormat0 [[function_constant(MOE_CONSTANT_FORMAT0)]];
constant uint kMoeFormat1 [[function_constant(MOE_CONSTANT_FORMAT1)]];
constant uint kMoeFormat2 [[function_constant(MOE_CONSTANT_FORMAT2)]];
constant uint kMoeFormat3 [[function_constant(MOE_CONSTANT_FORMAT3)]];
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

// The chained passes' down formats (moe_expert_gguf_chained), as moe_formats<2> switches to the down pass's.
constant uint kMoeDownFormat0 [[function_constant(MOE_CONSTANT_DOWN_FORMAT0)]];
constant uint kMoeDownFormat1 [[function_constant(MOE_CONSTANT_DOWN_FORMAT1)]];
struct moe_chained_down_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if (kMoeDownFormat1 != kMoeDownFormat0 && format == kMoeDownFormat1)
      return quant_format_switch(kMoeDownFormat1, body);
    quant_format_switch(kMoeDownFormat0, body);
  }
};

// MOE_CONSTANT_STAGED_ONLY, which production never defines, so that kMoeColumnTiles folds to true and an expert's
// only tile of at most GGUF_COLUMN_ROWS live rows runs the column tile. The instrumented backend defines it true
// (metal/BackendInstrumentation.hpp: stageExpertTiles): no tile then runs the column tile, every one the pass's
// matmuls, the staged tile's 8-, 16- and 32-row ones or the matrix tile's fragments, which give a row the same bits
// on any tile (gguf-moe), so that a route's output depends on its own row alone, not on how many rows its step routes
// to its expert (moe_expert_slab.h).
constant bool kMoeStagedOnly [[function_constant(MOE_CONSTANT_STAGED_ONLY)]];
constant bool kMoeColumnTiles = !is_function_constant_defined(kMoeStagedOnly) || !kMoeStagedOnly;

// Whether a threadgroup of the matrix tile's down pass runs one column tile of the column tiles one runs
// (ops::MoeConfig::downColumnTiles).
constant uint kMoeDownColumnTiles [[function_constant(MOE_CONSTANT_DOWN_COLUMN_TILES)]];
constant bool kMoeOneDownColumnTile = kMoeDownColumnTiles == 1;

// The down pass of the MoE experts (ops/MoE.cpp; kernels/shared/moe.metal groups the rows): projection 2 of the
// tiles' experts over the intermediate, the routed ones in the chunks of the table at the index after the parameters
// (metal/abi/MoE.h), times their down scales, into bf16 outputs (moe_gguf_expert_tile).
template <ushort Rows, uint Shared>
kernel void moe_expert_gguf_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                 device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                 device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                 device const float *expert_scales [[buffer(8)]],
                                 constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Shared, 2>(input, tiles, tile_count, sw0, sw1, smeta, slots, expert_scales, p, chunks,
                                        group, simd_lane, simd_group, stage, tl,
                                        [&](ulong o, float v) { output[o] = bfloat(v); }, moe_formats<2>(),
                                        kMoeColumnTiles);
}
using MoeExpertGgufKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device bfloat *, device const uint *,
                                 device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2, uint,
                                 uint);
template [[host_name("moe_expert_gguf_m8_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 1>;
template [[host_name("moe_expert_gguf_m32_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 1>;
template [[host_name("moe_expert_gguf_m8_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 2>;
template [[host_name("moe_expert_gguf_m32_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 2>;
template [[host_name("moe_expert_gguf_m8_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 0>;
template [[host_name("moe_expert_gguf_m32_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 0>;
// The 16-row passes, here and below, of a routing of one shared slice, the only one a target of oQh experts has,
// whose other blocks alone run them (ops::selectMoe; ops::MoePlan refuses another's).
template [[host_name("moe_expert_gguf_m16_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 1>;

// Column tiles first .. first + across - 1 of tile t of the matrix tile's down pass, one after another: the projection
// of the intermediate rows `input` by the tile's expert, times its down scale, in bf16 to `output`. They are of one
// tile, whose expert's format fills one pair table for them all.
template <uint Shared, class Input, class Formats>
inline void moe_matrix_down_tiles(Input input, device const MoeTileDescriptor *tiles, uint t, device uchar *sw0,
                                  device uchar *sw1, device uchar *smeta, device bfloat *output,
                                  device const uint *slots, device const float *expert_scales,
                                  constant MoeGgufExpertParams &p, constant ulong *chunks, uint first, uint across,
                                  uint simd_lane, uint simd_group, threadgroup half2 *tl, threadgroup float2 *scales,
                                  Formats formats) {
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  const uint K = p.input_size, N = p.output_size;
  const Input rows = input + ulong(tile.first_row) * K;
  const auto row_at = [rows, K](uint row) { return rows + ulong(row) * K; };
  formats(s.format, [&](auto f) {
    quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  });
  const bool column_tile = kMoeColumnTiles && moe_column_tile(tiles, t);
  for (uint i = 0; i < across; ++i) {
    const uint origin = (first + i) * GGUF_TILE_COLUMNS + simd_group * GGUF_COLUMN_COLUMNS;
    const ulong out = ulong(tile.first_row) * N + origin;
    if (column_tile) {
      float sums[GGUF_COLUMN_ROWS];
      moe_column_sums(formats, row_at, tile.rows, K, s, origin + simd_lane, tl, sums);
      for (uint row = 0; row < tile.rows; ++row) output[out + ulong(row) * N + simd_lane] = bfloat(sums[row] * scale);
    } else {
      MoeMatrixSums sums;
      formats(s.format, [&](auto f) {
        moe_matrix_sums<decltype(f)>(row_at, tile.rows, K, s, origin, tl, scales, ushort(simd_lane), sums);
      });
      moe_matrix_elements(tile.rows, ushort(simd_lane), sums, [&](uint row, uint column, float v) {
        output[out + ulong(row) * N + column] = bfloat(v * scale);
      });
    }
  }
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
  const uint across = kMoeOneDownColumnTile ? 1 : p.output_size / GGUF_TILE_COLUMNS / grid.x;
  moe_matrix_down_tiles<Shared>(input, tiles, t, sw0, sw1, smeta, output, slots, expert_scales, p, chunks,
                                group.x * across, across, simd_lane, simd_group, tl, scales[simd_group],
                                moe_formats<2>());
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

// The ungated ReLU^2 up pass (projection 1, no gate tensor): computes
// bf16(max(bf16(v), 0)^2) for models with ungated ReLU^2 MoE experts.
template <ushort Rows, uint Shared>
kernel void moe_expert_gguf_up_relu2(device bfloat *input [[buffer(0)]],
                                     device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                     device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                     device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                     device const float *expert_scales [[buffer(8)]],
                                     constant MoeGgufExpertParams &p [[buffer(9)]],
                                     constant ulong *chunks [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Shared, 1>(
      input, tiles, tile_count, sw0, sw1, smeta, slots, expert_scales, p, chunks, group, simd_lane, simd_group, stage,
      tl,
      [&](ulong o, float v) {
        const float r = max(float(bfloat(v)), 0.0f);
        output[o] = bfloat(r * r);
      },
      moe_formats<2>(), kMoeColumnTiles);
}
template [[host_name("moe_expert_gguf_m8_up_relu2_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_up_relu2<8, 0>;
template [[host_name("moe_expert_gguf_m32_up_relu2_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_up_relu2<32, 0>;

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
// A gate/up simdgroup's staged tile of R rows in format F over all of K (moe_expert_gguf_gate_up), out of line as the
// column tile's sums are (moe_column_sums), parking its sums times `scale` as bf16 in `my`, its stage, which its loop
// no longer reads. Inlined in the pass, a 10-core M4 (Apple9) under shader validation summed one element of the shared
// expert's staged accumulator wrongly once the pass decoded its formats alone (moe_formats).
template <class F, ushort R>
__attribute__((noinline)) void moe_gate_up_staged(device bfloat *x, MoeGgufSegment s, float scale, uint K,
                                                  uint origin, threadgroup half *my, threadgroup half2 *table,
                                                  uint simd_lane) {
  const uint steps = K / GGUF_STAGED_STEP;
  auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
  gguf_zero(acc);
  staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, s.w0, s.w1, s.meta, K, origin, my, table,
                                                                 simd_lane, 0, steps, 0, acc);
  gguf_elements(acc, [&](uint row, uint column, float v) {
    reinterpret_cast<threadgroup bfloat *>(my)[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
  });
}
// A gate/up pass's simdgroup's weights of tile `tile`'s expert: simdgroup 0 the gate's, 1 the up's, their scale of the
// projection, and the pair table their format reads, of the two that every thread of the threadgroup fills for both
// tensors (one where they share their formats, Tables 1) before one barrier, none without a table.
struct MoeGateUpWeights {
  MoeGgufSegment segment;
  float scale;
  threadgroup half2 *table;
};
template <ushort Tables, uint Shared>
inline MoeGateUpWeights moe_gate_up_weights(MoeTileDescriptor tile, device uchar *gsw0, device uchar *gsw1,
                                            device uchar *gsmeta, device uchar *usw0, device uchar *usw1,
                                            device uchar *usmeta, device const uint *slots,
                                            device const float *expert_scales, constant MoeGgufGateUpParams &p,
                                            constant ulong *chunks, uint simd_lane, uint simd_group,
                                            threadgroup half2 *tl) {
  const bool up = simd_group == 1;
  const MoeGgufSegment gs =
      moe_gate_up_segment<Shared>(false, tile.expert, p, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const MoeGgufSegment us =
      moe_gate_up_segment<Shared>(true, tile.expert, p, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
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
  return {up ? us : gs, moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0),
          tl + (Tables == 2 && up ? kQuantPairTableEntries : 0)};
}
// The column tile of a gate/up pass's tile (moe_column_tile), live row r at row_at(r): each simdgroup's sums of the
// lane's column, `column`, which the gate's simdgroup parks as bf16 of them times its scale in `gate`
// ([row][GGUF_COLUMN_COLUMNS], the lane's column), and after a barrier, where the simdgroups meet outside the format
// switches, the up's writes Activation::value of its own and the gate's to `output`, row r at out + r * stride.
template <class Activation, class RowAt, class Output>
inline void moe_gate_up_column(RowAt row_at, uint rows, uint K, MoeGateUpWeights w, bool up, uint column, uint lane,
                               threadgroup bfloat *gate, Output output, ulong out, uint stride) {
  MoeColumnRows x;
  for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row) x.row[row] = row_at(min(row, rows - 1));
  float sums[GGUF_COLUMN_ROWS];
  moe_column_sums(moe_formats<4>(), [x](uint row) { return x.row[row]; }, rows, K, w.segment, column, w.table, sums);
  if (!up)
    for (uint row = 0; row < rows; ++row) gate[row * GGUF_COLUMN_COLUMNS + lane] = bfloat(sums[row] * w.scale);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up)
    for (uint row = 0; row < rows; ++row)
      output[out + ulong(row) * stride] = bfloat(
          Activation::value(float(bfloat(sums[row] * w.scale)), float(gate[row * GGUF_COLUMN_COLUMNS + lane])));
}

// Threadgroup (x, y)'s tile of the pass, in the stage and tables its kernel declares (moe_expert_gguf_gate_up,
// moe_expert_gguf_chained below): simdgroup 0 the gate and 1 the up, each in its own stage, where both park bf16 of
// their sums times their scales, and after a barrier the up one writes Activation::value of its own and the gate's.
template <ushort Rows, ushort Tables, uint Shared, class Activation, class Output>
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
  const bool up = simd_group == 1;
  const MoeGateUpWeights w = moe_gate_up_weights<Tables, Shared>(tile, gsw0, gsw1, gsmeta, usw0, usw1, usmeta, slots,
                                                                 expert_scales, p, chunks, simd_lane, simd_group, tl);
  const uint K = p.input_size, N = p.output_size;
  // The input row of the tile's live row `row`: of its grouped row, or a narrow step's row of its route in place.
  const auto input_row = [&](uint row) -> uint {
    return p.input_rows ? grouped_routes[tile.first_row + row] / p.routes_per_row : tile.first_row + row;
  };
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    moe_gate_up_column<Activation>([&](uint row) { return input + ulong(input_row(row)) * K; }, tile.rows, K, w, up,
                                   origin + simd_lane, simd_lane, gate, output, out + origin + simd_lane, N);
    return;
  }
  // The staged tile's matmul runs the tile's grouped rows, or a narrow step's input rows, all of them in one 8-row
  // matmul, of which the up simdgroup stores its routes' rows: a row's sums are the same bits on every tile's matmul
  // (moe_live_rows).
  device bfloat *x = input + (p.input_rows ? 0 : ulong(tile.first_row) * K);
  const auto at = [&](uint row) { return p.input_rows ? input_row(row) : row; };
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the gate fits a stage");
    moe_formats<4>()(w.segment.format, [&](auto f) {
      moe_gate_up_staged<decltype(f), R>(x, w.segment, w.scale, K, origin, my, w.table, simd_lane);
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      // Each simdgroup parked bf16 of its sums times its scale in its stage: the gate's is `gate`.
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = bfloat(Activation::value(
            float(park[at(row) * GGUF_STAGED_COLUMNS + simd_lane]),
            float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
    }
  };
  moe_live_rows<Rows>(p.input_rows ? p.input_rows : tile.rows, run);
}
template <ushort Rows, ushort Tables, uint Shared, class Activation>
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
  alignas(16) threadgroup half stage[kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation>(input, tiles, tile_count, gsw0, gsw1, gsmeta, usw0, usw1,
                                                          usmeta, output, slots, expert_scales, grouped_routes, p,
                                                          chunks, group, simd_lane, simd_group, stage, tl);
}
using MoeExpertGgufGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device bfloat *, device const uint *, device const float *,
                                       device const uint *, constant MoeGgufGateUpParams &, constant ulong *, uint2,
                                       uint, uint);
template [[host_name("moe_expert_gguf_m8_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 1, MoeSiluGate>;
// The 16-row passes, those of a target with oQh experts for its layers of other
// formats, where a step would take 8-row tiles (ops::selectMoe).
template [[host_name("moe_expert_gguf_m16_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m32_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m8_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 2, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m32_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 2, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 2, MoeSiluGate>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 2, MoeSiluGate>;
// A compiled routing's softcapped activation (ops::kCompiledMoeRoutings), without a shared expert.
template [[host_name("moe_expert_gguf_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 0, SoftcappedSwiglu<4, 25>>;

// Column tile x of tile t of the matrix tile's gate/up pass: the gate's simdgroup parks its bf16 sums in the
// threadgroup's `gate`, and after a barrier the up one writes the activation of both to `output`.
template <ushort Tables, uint Shared, class Activation, class Output>
inline void moe_matrix_gate_up_tile(device bfloat *input, device const MoeTileDescriptor *tiles, uint t,
                                    device uchar *gsw0, device uchar *gsw1, device uchar *gsmeta, device uchar *usw0,
                                    device uchar *usw1, device uchar *usmeta, Output output, device const uint *slots,
                                    device const float *expert_scales, device const uint *grouped_routes,
                                    constant MoeGgufGateUpParams &p, constant ulong *chunks, uint x, uint simd_lane,
                                    uint simd_group, threadgroup half2 *tl, threadgroup float2 *scales,
                                    threadgroup bfloat (*gate)[GGUF_COLUMN_COLUMNS]) {
  const MoeTileDescriptor tile = tiles[t];
  const MoeGateUpWeights w = moe_gate_up_weights<Tables, Shared>(tile, gsw0, gsw1, gsmeta, usw0, usw1, usmeta, slots,
                                                                 expert_scales, p, chunks, simd_lane, simd_group, tl);
  const bool up = simd_group == 1;
  const uint K = p.input_size, N = p.output_size, origin = x * GGUF_COLUMN_COLUMNS;
  const ulong out = ulong(tile.first_row) * N + origin;
  const auto row_at = [&](uint row) {
    return input + ulong(grouped_routes[tile.first_row + row] / p.routes_per_row) * K;
  };
  const auto park = [&](uint row, uint column, float v) { gate[row][column] = bfloat(v * w.scale); };
  const auto activate = [&](uint row, uint column, float v) {
    output[out + ulong(row) * N + column] =
        bfloat(Activation::value(float(bfloat(v * w.scale)), float(gate[row][column])));
  };
  // The simdgroups meet outside the switches, whose formats may differ.
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    moe_gate_up_column<Activation>(row_at, tile.rows, K, w, up, origin + simd_lane, simd_lane, &gate[0][0], output,
                                   out + simd_lane, N);
    return;
  }
  MoeMatrixSums sums;
  moe_formats<4>()(w.segment.format, [&](auto f) {
    moe_matrix_sums<decltype(f)>(row_at, tile.rows, K, w.segment, origin, w.table, scales, ushort(simd_lane), sums);
  });
  if (!up) moe_matrix_elements(tile.rows, ushort(simd_lane), sums, park);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up) moe_matrix_elements(tile.rows, ushort(simd_lane), sums, activate);
}

// The 32-row gate/up pass on the matrix tile (ops::MoeConfig::matrixTile), which reads the step's rows in place
// (MoeGgufGateUpParams::input_rows): moe_expert_gguf_gate_up's grid, simdgroups and activation.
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
  moe_matrix_gate_up_tile<Tables, Shared, Activation>(input, tiles, t, gsw0, gsw1, gsmeta, usw0, usw1, usmeta, output,
                                                      slots, expert_scales, grouped_routes, p, chunks, group.x,
                                                      simd_lane, simd_group, tl, scales[simd_group], gate);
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

// The gate/up and down passes of a decode step in one dispatch (ops::MoeConfig::chainedPasses, ops/MoE.cpp): the down
// threadgroups start beside the gate/up pass's last ones, where the passes apart leave cores idle through the gate/up
// pass's tail and pay a dependent dispatch. Threadgroup i of the grid of the live tiles' G + D threadgroups each
// (MoeTileCount::chained_grid), G = intermediate / 32 and D = hidden / 64 column tiles a tile, runs gate/up column tile
// i % G of tile i / G below G * tiles, as moe_expert_gguf_gate_up runs it, and from there down column tile j % D of
// tile j / D, j = i - G * tiles, as moe_expert_gguf_down does, in the formats of MOE_CONSTANT_FORMAT0-3 (gate/up) and
// MOE_CONSTANT_DOWN_FORMAT0-1 (down): every intermediate and output is the bits of the passes apart. A tile's down
// threadgroups wait for its gate/up ones through the tile's counters, which the grouping zeroes (MoeTileCount): each
// gate/up threadgroup arrives at the tile's count, split_arrive_last's fences around it, and the last marks each down
// column tile's word ready. A down threadgroup loads its word, at most p.polls times (MOE_CHAINED_POLLS), and runs its
// tile once it is ready; if it never is, the threadgroup marks it given up and returns, and the last arrival, which
// finds that mark where it marks the word ready, runs the tile itself. Of the two exchanges the second sees the first's
// mark, so every down tile runs once, after its tile's gate/up tiles, and no threadgroup waits on another but for its
// bounded loads. The fences order the handoff. The intermediate also needs device coherence on both sides: a fence
// alone does not make ordinary device stores visible to another group.
// The down pass loads its own live rows through that pointer, including the staged matmul's left operand.
// A Matrix pass runs the matrix tile's two passes instead (moe_matrix_gate_up_tile, moe_matrix_down_tiles), one down
// column tile a threadgroup, their scale stages and then the parked gate in `stage`.
constant constexpr uint kMoeChainedReady = 1, kMoeChainedGivenUp = 2;
static_assert(MOE_CHAINED_MAX_DOWN_COLUMNS <= GGUF_STAGED_THREADS, "a thread marks each down column tile");
constant constexpr uint kMoeScaleStageHalves = kMoeScaleStage * sizeof(float2) / sizeof(half),
                        kMoeMatrixStage = 2 * kMoeScaleStageHalves + kMoeMatrixRows * GGUF_COLUMN_COLUMNS;
template <ushort Rows, ushort Tables, uint Shared, class Activation, bool Matrix>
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
  static_assert(kCoherentInput<decltype(intermediate)>, "threadgroups of one dispatch share coherent intermediates");
  alignas(16) threadgroup half stage[Matrix ? kMoeMatrixStage : kStagedStages];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  threadgroup uint arrival[1], marks[MOE_CHAINED_MAX_DOWN_COLUMNS];
  const uint G = p.gate_up.output_size / GGUF_STAGED_COLUMNS, D = p.down.output_size / GGUF_TILE_COLUMNS;
  const uint live = tile_count[0];
  device atomic_uint *counters =
      reinterpret_cast<device atomic_uint *>(tile_count + sizeof(MoeTileCount) / sizeof(uint));
  threadgroup float2 *scales = reinterpret_cast<threadgroup float2 *>(stage) + simd_group * kMoeScaleStage;
  const auto down = [&](uint x, uint y) {
    if constexpr (Matrix)
      moe_matrix_down_tiles<Shared>(intermediate, tiles, y, dsw0, dsw1, dsmeta, output, slots, expert_scales, p.down,
                                    chunks, x, 1, simd_lane, simd_group, tl, scales, moe_chained_down_formats());
    else
      moe_gguf_expert_tile<Rows, Shared, 2, true>(intermediate, tiles, tile_count, dsw0, dsw1, dsmeta, slots,
                                                  expert_scales, p.down, chunks, uint2(x, y), simd_lane, simd_group,
                                                  stage, tl, [&](ulong o, float v) { output[o] = bfloat(v); },
                                                  moe_chained_down_formats(), kMoeColumnTiles);
  };
  if (i < G * live) {
    const uint y = i / G;
    if constexpr (Matrix)
      moe_matrix_gate_up_tile<Tables, Shared, Activation>(
          input, tiles, y, gsw0, gsw1, gsmeta, usw0, usw1, usmeta, intermediate, slots, expert_scales, grouped_routes,
          p.gate_up, chunks, i % G, simd_lane, simd_group, tl, scales,
          reinterpret_cast<threadgroup bfloat(*)[GGUF_COLUMN_COLUMNS]>(stage + 2 * kMoeScaleStageHalves));
    else
      moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation>(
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
// A short step's tiles (ops::selectMoe): Apple9's decode steps' staged ones of 8 and 32 rows, and the matrix tile; each
// routing's shared slices and activation (ops::kCompiledMoeRoutings), one pair table or two (_mixed) as the gate/up
// pass's.
#define MOE_CHAINED_INSTANCES(Name, Rows, Matrix)                                                                    \
  template [[host_name(Name "_chained")]] kernel MoeExpertGgufChainedKernel                                          \
      moe_expert_gguf_chained<Rows, 1, 1, MoeSiluGate, Matrix>;                                                      \
  template [[host_name(Name "_chained_mixed")]] kernel MoeExpertGgufChainedKernel                                    \
      moe_expert_gguf_chained<Rows, 2, 1, MoeSiluGate, Matrix>;                                                      \
  template [[host_name(Name "_chained_s2")]] kernel MoeExpertGgufChainedKernel                                       \
      moe_expert_gguf_chained<Rows, 1, 2, MoeSiluGate, Matrix>;                                                      \
  template [[host_name(Name "_chained_mixed_s2")]] kernel MoeExpertGgufChainedKernel                                 \
      moe_expert_gguf_chained<Rows, 2, 2, MoeSiluGate, Matrix>;                                                      \
  template [[host_name(Name "_chained_s0_softcap4_25")]] kernel MoeExpertGgufChainedKernel                           \
      moe_expert_gguf_chained<Rows, 1, 0, SoftcappedSwiglu<4, 25>, Matrix>;                                          \
  template [[host_name(Name "_chained_mixed_s0_softcap4_25")]] kernel MoeExpertGgufChainedKernel                     \
      moe_expert_gguf_chained<Rows, 2, 0, SoftcappedSwiglu<4, 25>, Matrix>;
MOE_CHAINED_INSTANCES("moe_expert_gguf_m8", 8, false)
MOE_CHAINED_INSTANCES("moe_expert_gguf_m32", 32, false)
MOE_CHAINED_INSTANCES("moe_expert_gguf_matrix", 32, true)
#undef MOE_CHAINED_INSTANCES
