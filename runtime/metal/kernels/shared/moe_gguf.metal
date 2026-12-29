// GGUF MoE expert passes on the staged tile and the matrix tile (ops::selectMoe picks).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/moe_int8_blocks.h"
#include "metal/kernels/common/moe_matrix_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/routed_lora.h"

constant uint kMoeDownFormat0 [[function_constant(MOE_CONSTANT_DOWN_FORMAT0)]];
constant uint kMoeDownFormat1 [[function_constant(MOE_CONSTANT_DOWN_FORMAT1)]];
struct moe_chained_down_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if (kMoeDownFormat1 != kMoeDownFormat0 && format == kMoeDownFormat1)
      return quant_format_switch(kMoeDownFormat1, body);
    quant_format_switch(kMoeDownFormat0, body);
  }
};

// Set only by the instrumented backend, to run every tile on the pass's matmuls rather than the column tile.
constant bool kMoeStagedOnly [[function_constant(MOE_CONSTANT_STAGED_ONLY)]];
constant bool kMoeColumnTiles = !is_function_constant_defined(kMoeStagedOnly) || !kMoeStagedOnly;

constant uint kMoeDownColumnTiles [[function_constant(MOE_CONSTANT_DOWN_COLUMN_TILES)]];
constant bool kMoeOneDownColumnTile = kMoeDownColumnTiles == 1;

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
// The 16-row passes run only in targets of oQh experts, for their blocks of other formats.
template [[host_name("moe_expert_gguf_m16_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 1>;

// Grouped rows lie one after the other, or are the step's own rows, which their routes name.
struct MoeStepRows {
  device bfloat *input;
  device const uint *grouped_routes;
  uint routes_per_row;
};
template <class Input> inline Input moe_rows_from(Input rows, uint first, uint K) { return rows + ulong(first) * K; }
inline MoeStepRows moe_rows_from(MoeStepRows rows, uint first, uint) {
  return {rows.input, rows.grouped_routes + first, rows.routes_per_row};
}
template <class Input> inline Input moe_row(Input rows, uint row, uint K) { return rows + ulong(row) * K; }
inline device bfloat *moe_row(MoeStepRows rows, uint row, uint K) {
  return rows.input + ulong(rows.grouped_routes[row] / rows.routes_per_row) * K;
}
// Column tiles first .. first + across - 1 of tile t, which share the pair table of the tile's expert. Once the 32
// columns from `origin` on are summed, store(tile, origin) gives what takes them, by (row, column, value).
template <uint Shared, uint Projection = 2, class Epilogue = MoePlainSum, uint Threads = GGUF_STAGED_THREADS,
          class Input, class Store, class Formats>
inline void moe_matrix_tiles(Input input, device const MoeTileDescriptor *tiles, uint t, device uchar *sw0,
                             device uchar *sw1, device uchar *smeta, Store store, device const uint *slots,
                             device const float *expert_scales, constant MoeGgufExpertParams &p,
                             constant ulong *chunks, uint first, uint across, uint simd_lane, uint simd_group,
                             threadgroup half2 *tl, threadgroup float2 *scales, Formats formats) {
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  const uint K = p.input_size;
  const Input rows = moe_rows_from(input, tile.first_row, K);
  const auto row_at = [rows, K](uint row) { return moe_row(rows, row, K); };
  formats(s.format, [&](auto f) {
    quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, Threads);
  });
  const bool column_tile = kMoeColumnTiles && moe_column_tile(tiles, t);
  for (uint i = 0; i < across; ++i) {
    const uint origin = (first + i) * GGUF_TILE_COLUMNS + simd_group * GGUF_COLUMN_COLUMNS;
    if (column_tile) {
      float sums[GGUF_COLUMN_ROWS];
      moe_column_sums<true>(formats, row_at, tile.rows, K, s, origin + simd_lane, tl, sums);
      const auto put = store(tile, origin);
      for (uint row = 0; row < tile.rows; ++row)
        put(row, simd_lane, Epilogue::value(sums[row] * scale));
    } else {
      MoeMatrixSums sums;
      formats(s.format, [&](auto f) {
        moe_matrix_sums<decltype(f)>(row_at, tile.rows, K, s, origin, tl, scales, ushort(simd_lane), sums);
      });
      const auto put = store(tile, origin);
      moe_matrix_elements(tile.rows, ushort(simd_lane), sums, [&](uint row, uint column, float v) {
        put(row, column, Epilogue::value(v * scale));
      });
    }
  }
}

// moe_matrix_tiles' store of bf16 rows.
inline auto moe_bf16_rows(device bfloat *output, uint width) {
  return [=](MoeTileDescriptor tile, uint origin) {
    const ulong out = ulong(tile.first_row) * width + origin;
    return [=](uint row, uint column, float value) { output[out + ulong(row) * width + column] = bfloat(value); };
  };
}

// The down pass on the matrix tile; a threadgroup runs several column tiles in turn on smaller grids.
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
  moe_matrix_tiles<Shared>(input, tiles, t, sw0, sw1, smeta, moe_bf16_rows(output, p.output_size), slots,
                           expert_scales, p, chunks, group.x * across, across, simd_lane, simd_group, tl,
                           scales[simd_group], moe_formats<2>());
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

// The inputs from group `first` on of the plane tile that holds row `column`, as a segment of its own.
inline MoeGgufSegment moe_segment_part(MoeGgufSegment s, uint column, uint groups, uint first) {
  constant QuantFormat &f = kQuantFormats[s.format];
  const uint tile = column / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
  const MoeGgufSegment own = moe_gguf_planes(f, s.format, s.w0, s.w1, s.meta, tile, groups);
  return moe_gguf_planes(f, s.format, own.w0, own.w1, own.meta, QUANT_TILE_ROWS, first);
}
// The down pass of few rows and long columns, whose loads one simdgroup would wait for in turn: MOE_DOWN_PARTS share 32
// columns, and their sums add in order.
kernel void moe_expert_gguf_matrix_parted_down(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(6)]],
    device const uint *slots [[buffer(7)]], device const float *expert_scales [[buffer(8)]],
    constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[kQuantPairTableEntries];
  alignas(16) threadgroup float2 scales[MOE_DOWN_PARTS][kMoeScaleStage];
  threadgroup float parts[MOE_DOWN_PARTS][GGUF_COLUMN_COLUMNS][16];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint K = p.input_size, own = K / MOE_DOWN_PARTS, column = group.x * GGUF_COLUMN_COLUMNS,
             origin = column % QUANT_TILE_ROWS;
  const MoeGgufSegment s = moe_segment_part(
      moe_gguf_segment<0>(tile.expert, p.experts, K, p.output_size, p.routed_format, p.shared_format, slots, chunks,
                          p.floor_slots, p.chunk_slots, 2, nullptr, nullptr, nullptr),
      column, K / 32, simd_group * own / 32);
  device bfloat *rows = input + ulong(tile.first_row) * K + simd_group * own;
  const auto row_at = [rows, K](uint row) { return rows + ulong(row) * K; };
  moe_formats<2>()(s.format, [&](auto f) {
    quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, MOE_DOWN_PARTS * 32);
  });
  // A lane's sums: of its column by row on the column tile, of its elements on the matrix tile.
  const bool column_tile = kMoeColumnTiles && moe_column_tile(tiles, t);
  MoeMatrixSums sums = {};
  if (column_tile) {
    float dots[GGUF_COLUMN_ROWS];
    moe_column_sums<true>(moe_formats<2>(), row_at, tile.rows, own, s, origin + simd_lane, tl, dots);
#pragma unroll
    for (ushort row = 0; row < GGUF_COLUMN_ROWS; ++row) sums[0][row] = dots[row];
  } else {
    moe_formats<2>()(s.format, [&](auto f) {
      moe_matrix_sums<decltype(f)>(row_at, tile.rows, own, s, origin, tl, scales[simd_group], ushort(simd_lane), sums);
    });
  }
#pragma unroll
  for (ushort e = 0; e < 16; ++e) parts[simd_group][simd_lane][e] = sums[0][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group) return;
#pragma unroll
  for (ushort part = 1; part < MOE_DOWN_PARTS; ++part)
#pragma unroll
    for (ushort e = 0; e < 16; ++e) sums[0][e] += parts[part][simd_lane][e];
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *out = output + ulong(tile.first_row) * p.output_size + column;
  const auto store = [&](uint row, uint c, float v) { out[ulong(row) * p.output_size + c] = bfloat(v * scale); };
  if (column_tile)
    for (uint row = 0; row < tile.rows; ++row) store(row, simd_lane, sums[0][row]);
  else
    moe_matrix_elements(tile.rows, ushort(simd_lane), sums, store);
}

// An ungated expert's up pass, whose activation goes into the intermediate: of gathered rows on the staged tile, of the
// step's rows in place on the matrix tile.
template <ushort Rows, class Activation>
kernel void moe_expert_gguf_up(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                               device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
                               constant MoeGgufUpParams &p [[buffer(7)]], constant ulong *chunks [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, 0, 1, false, Activation>(input, tiles, tile_count, nullptr, nullptr, nullptr, slots,
                                                      expert_scales, p.up, chunks, group, simd_lane, simd_group, stage,
                                                      tl, [&](ulong o, float v) { output[o] = bfloat(v); },
                                                      moe_formats<2>(), kMoeColumnTiles);
}
template [[host_name("moe_expert_gguf_m8_up_s0_relu2c16")]] kernel decltype(moe_expert_gguf_up<8, ClampedSquare>)
    moe_expert_gguf_up<8, ClampedSquare>;
template [[host_name("moe_expert_gguf_m32_up_s0_relu2c16")]] kernel decltype(moe_expert_gguf_up<32, ClampedSquare>)
    moe_expert_gguf_up<32, ClampedSquare>;
template <class Activation>
kernel void moe_expert_gguf_matrix_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
    device const uint *grouped_routes [[buffer(6)]], constant MoeGgufUpParams &p [[buffer(7)]],
    constant ulong *chunks [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[kQuantPairTableEntries];
  alignas(16) threadgroup float2 scales[GGUF_TILE_COLUMNS / GGUF_COLUMN_COLUMNS][kMoeScaleStage];
  const uint t = moe_first_tile(tile_count, p.up.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.up.tiles)) return;
  moe_matrix_tiles<0, 1, Activation>(MoeStepRows{input, grouped_routes, p.routes_per_row}, tiles, t, nullptr, nullptr,
                                     nullptr, moe_bf16_rows(output, p.up.output_size), slots, expert_scales,
                                     p.up, chunks, group.x, 1, simd_lane, simd_group, tl, scales[simd_group],
                                     moe_formats<2>());
}
template [[host_name("moe_expert_gguf_matrix_up_s0_relu2c16")]] kernel
    decltype(moe_expert_gguf_matrix_up<ClampedSquare>) moe_expert_gguf_matrix_up<ClampedSquare>;

// The same for a down pass on int8 rows: threadgroup (x, y) runs block x of tile y's outputs, 32 columns a simdgroup,
// and codes it. Halves hold an activation finer than its code.
template <class Activation>
kernel void moe_expert_gguf_matrix_coded_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device char *output [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
    device const uint *grouped_routes [[buffer(6)]], constant MoeInt8UpParams &p [[buffer(7)]],
    constant ulong *chunks [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  static_assert(Activation::Unsigned, "the down pass takes unsigned rows");
  threadgroup half2 tl[kQuantPairTableEntries];
  // A simdgroup's columns, which take the room of its scales once those are read: both would not fit.
  constexpr uint Simdgroups = MOE_INT8_BLOCK / GGUF_COLUMN_COLUMNS;
  alignas(16) threadgroup half4 values[Simdgroups][kMoeMatrixRows][GGUF_COLUMN_COLUMNS / 4];
  static_assert(sizeof(values[0]) == kMoeScaleStage * sizeof(float2), "the scales take a simdgroup's columns");
  constant MoeGgufExpertParams &up = p.up.up;
  const uint t = moe_first_tile(tile_count, up.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, up.tiles)) return;
  const auto store = [&](MoeTileDescriptor, uint) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return [&](uint row, uint column, float value) {
      reinterpret_cast<threadgroup half *>(values[simd_group][row])[column] = half(value);
    };
  };
  moe_matrix_tiles<0, 1, Activation, MOE_INT8_BLOCK>(
      MoeStepRows{input, grouped_routes, p.up.routes_per_row}, tiles, t, nullptr, nullptr, nullptr, store, slots,
      expert_scales, up, chunks, group.x * (MOE_INT8_BLOCK / GGUF_TILE_COLUMNS), 1, simd_lane, simd_group, tl,
      reinterpret_cast<threadgroup float2 *>(values[simd_group]), moe_formats<2>());
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint row = simd_group; row < tiles[t].rows; row += Simdgroups)
    moe_store_block([&](ushort q) { return float4(values[q / 8][row][q % 8]); }, p, output, tiles[t].first_row + row,
                    group.x, simd_lane);
}
template [[host_name("moe_expert_gguf_matrix_coded_up_s0_relu2c16")]] kernel
    decltype(moe_expert_gguf_matrix_coded_up<ClampedSquare>) moe_expert_gguf_matrix_coded_up<ClampedSquare>;

// Routed updates finish the down projection before its BF16 store, just as
// gate/up finish before activation. Shared-expert tiles have no routed entry.
template <ushort Rows, uint Shared>
kernel void moe_expert_gguf_down_lora(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *smeta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant RoutedLoraDownParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], constant ulong *adapter_addresses [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.down.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.down.tiles)) return;
  const uint expert = tiles[t].expert;
  moe_gguf_expert_tile<Rows, Shared, 2, false, MoePlainSum, true>(input, tiles, tile_count, sw0, sw1, smeta,
      slots, expert_scales, p.down, chunks, group, lane, simd, stage, tl,
      [&](ulong o, float value) {
        output[o] = bfloat(routed_lora_apply(2, uint(o / p.down.output_size), expert,
                                              uint(o % p.down.output_size), value, p.lora, adapter_addresses));
      }, moe_formats<2>(), kMoeColumnTiles);
}
using MoeExpertGgufDownLoraKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
    device uchar *, device uchar *, device uchar *, device bfloat *, device const uint *, device const float *,
    constant RoutedLoraDownParams &, constant ulong *, constant ulong *, uint2, uint, uint);
#define MOE_DOWN_LORA(Name, Rows, Shared) \
  template [[host_name(Name "_lora")]] kernel MoeExpertGgufDownLoraKernel \
      moe_expert_gguf_down_lora<Rows, Shared>;
MOE_DOWN_LORA("moe_expert_gguf_m8_down", 8, 1)
MOE_DOWN_LORA("moe_expert_gguf_m16_down", 16, 1)
MOE_DOWN_LORA("moe_expert_gguf_m32_down", 32, 1)
MOE_DOWN_LORA("moe_expert_gguf_m8_down_s2", 8, 2)
MOE_DOWN_LORA("moe_expert_gguf_m16_down_s2", 16, 2)
MOE_DOWN_LORA("moe_expert_gguf_m32_down_s2", 32, 2)
MOE_DOWN_LORA("moe_expert_gguf_m8_down_s0", 8, 0)
MOE_DOWN_LORA("moe_expert_gguf_m16_down_s0", 16, 0)
MOE_DOWN_LORA("moe_expert_gguf_m32_down_s0", 32, 0)
#undef MOE_DOWN_LORA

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
// moe_combine of a prompt's rows and the down product of their shared slices in one pass: the products run while the
// routed outputs, which lie apart, come from memory. A simdgroup takes 32 columns of 32 rows.
template <uint Shared>
kernel void moe_combine_shared(
    device const bfloat *expert_output [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]], device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]], device bfloat *intermediate [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
    device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
    constant MoeCombineSharedParams &p [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Quads = GGUF_COLUMN_COLUMNS / 4;
  threadgroup half2 tl[kQuantPairTableEntries];
  alignas(16) threadgroup float2 scales[GGUF_TILE_COLUMNS / GGUF_COLUMN_COLUMNS][kMoeScaleStage];
  alignas(16) threadgroup bfloat4 shared[GGUF_TILE_COLUMNS / GGUF_COLUMN_COLUMNS][Shared][kMoeMatrixRows][Quads];
  const uint K = p.input_size, N = p.combine.hidden_size, routes = p.combine.routes_per_row, routed = routes - Shared;
  const uint first = group.y * kMoeMatrixRows, live = min(kMoeMatrixRows, p.combine.rows - first);
  const uint column = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_COLUMN_COLUMNS;
  threadgroup auto &mine = shared[simd_group];
  moe_formats<2>()(p.shared_format, [&](auto f) {
    quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  });
  for (uint slice = 0; slice < Shared; ++slice) {
    const MoeGgufSegment s = moe_gguf_planes(kQuantFormats[p.shared_format], p.shared_format, sw0, sw1, smeta,
                                             ulong(slice) * N, K / 32);
    // The grouping keeps a slice's rows in order.
    device bfloat *rows = intermediate + ulong(route_rows[ulong(first) * routes + routed + slice]) * K;
    MoeMatrixSums sums;
    moe_formats<2>()(p.shared_format, [&](auto f) {
      moe_matrix_sums<decltype(f)>([rows, K](uint row) { return rows + ulong(row) * K; }, live, K, s, column, tl,
                                   scales[simd_group], ushort(simd_lane), sums);
    });
    moe_matrix_elements(live, ushort(simd_lane), sums, [&](uint row, uint c, float v) {
      reinterpret_cast<threadgroup bfloat *>(&mine[slice][row])[c] = bfloat(v);
    });
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // A lane sums one row, in route order.
  if (simd_lane >= live) return;
  const ulong row = first + simd_lane, route = row * routes, at = row * N + column;
  float4 total[Quads];
#pragma unroll
  for (ushort i = 0; i < Quads; ++i)
    total[i] = p.combine.residual ? float4(reinterpret_cast<device const bfloat4 *>(residual + at)[i]) : float4(0.0f);
  for (uint slot = 0; slot < routed; ++slot) {
    const float weight = routing_weights[route + slot];
    device const uint4 *from =
        reinterpret_cast<device const uint4 *>(expert_output + ulong(route_rows[route + slot]) * N + column);
    uint4 values[Quads / 2];
#pragma unroll
    for (ushort i = 0; i < Quads / 2; ++i) values[i] = from[i];
#pragma unroll
    for (ushort i = 0; i < Quads / 2; ++i) {
      total[2 * i] += weight * float4(as_type<bfloat4>(values[i].xy));
      total[2 * i + 1] += weight * float4(as_type<bfloat4>(values[i].zw));
    }
  }
  for (uint slice = 0; slice < Shared; ++slice) {
    const float weight = routing_weights[route + routed + slice];
#pragma unroll
    for (ushort i = 0; i < Quads; ++i) total[i] += weight * float4(mine[slice][simd_lane][i]);
  }
#pragma unroll
  for (ushort i = 0; i < Quads; ++i) reinterpret_cast<device bfloat4 *>(output + at)[i] = bfloat4(total[i]);
}
using MoeCombineSharedKernel = void(device const bfloat *, device const uint *, device const float *,
                                    device const bfloat *, device bfloat *, device bfloat *, device uchar *,
                                    device uchar *, device uchar *, constant MoeCombineSharedParams &, uint2, uint,
                                    uint);
template [[host_name("moe_combine_shared")]] kernel MoeCombineSharedKernel moe_combine_shared<1>;
template [[host_name("moe_combine_shared_s2")]] kernel MoeCombineSharedKernel moe_combine_shared<2>;

// Out of line: inlined, Apple9 summed an element wrongly under shader validation. Parks its sums times `scale`
// in `my`, its stage.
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
// Simdgroup 0's weights are the gate's, 1's the up's; Tables is 1 where both share their formats.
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
// A gate/up pass's column tile: the gate parks its sums in `gate`, and the up writes the activation at
// out + r * stride.
template <bool SumScales, class Activation, class RowAt, class Output>
inline void moe_gate_up_column(RowAt row_at, uint rows, uint K, MoeGateUpWeights w, bool up, uint column, uint lane,
                               threadgroup bfloat *gate, Output output, ulong out, uint stride) {
  float sums[GGUF_COLUMN_ROWS];
  moe_column_sums<SumScales>(moe_formats<4>(), row_at, rows, K, w.segment, column, w.table, sums);
  if (!up)
    for (uint row = 0; row < rows; ++row) gate[row * GGUF_COLUMN_COLUMNS + lane] = bfloat(sums[row] * w.scale);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up)
    for (uint row = 0; row < rows; ++row)
      output[out + ulong(row) * stride] = bfloat(
          Activation::value(float(bfloat(sums[row] * w.scale)), float(gate[row * GGUF_COLUMN_COLUMNS + lane])));
}

// Threadgroup (x, y)'s tile of the gate/up pass: simdgroup 0 the gate, 1 the up, on the same 32 columns. Each parks
// bf16 sums in its stage and the up writes the activation, bitwise as separate passes would.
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
  // Of its grouped row, or of its route's row where the pass reads the step's rows in place.
  const auto input_row = [grouped_routes, first = tile.first_row, by_route = p.input_rows,
                          per_row = p.routes_per_row](uint row) -> uint {
    return by_route ? grouped_routes[first + row] / per_row : first + row;
  };
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    const auto row_at = [input, input_row, K](uint row) { return input + ulong(input_row(row)) * K; };
    moe_gate_up_column<false, Activation>(row_at, tile.rows, K, w, up, origin + simd_lane, simd_lane, gate, output,
                                          out + origin + simd_lane, N);
    return;
  }
  // With rows in place, one 8-row matmul runs all the step's rows and the up stores its routes' ones.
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
      // The gate's stage, as parked, is `gate`.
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
template [[host_name("moe_expert_gguf_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 0, SoftcappedSwiglu<4, 25>>;

// Adapted gate/up keeps projection sums in FP32 until the routed update.
template <ushort Rows, ushort Tables, uint Shared, class Activation>
kernel void moe_expert_gguf_gate_up_lora(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
    device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]],
    device uchar *usw1 [[buffer(7)]], device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
    device const uint *slots [[buffer(10)]], device const float *expert_scales [[buffer(11)]],
    device const uint *grouped_routes [[buffer(12)]], constant RoutedLoraParams &p [[buffer(13)]],
    constant ulong *chunks [[buffer(14)]], constant ulong *adapter_addresses [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  threadgroup float sums[2][Rows * GGUF_STAGED_COLUMNS];
  const uint t = moe_first_tile(tile_count, p.base.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.base.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGateUpWeights w = moe_gate_up_weights<Tables, Shared>(tile, gsw0, gsw1, gsmeta, usw0, usw1, usmeta,
      slots, expert_scales, p.base, chunks, lane, simd, tl);
  const uint K = p.base.input_size, N = p.base.output_size, origin = group.x * GGUF_STAGED_COLUMNS;
  const bool up = simd == 1;
  const auto input_row = [&](uint row) {
    return p.base.input_rows ? grouped_routes[tile.first_row + row] / p.base.routes_per_row : tile.first_row + row;
  };
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    MoeColumnRows<device bfloat *> x;
    for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row)
      x.row[row] = input + ulong(input_row(min(row, tile.rows - 1))) * K;
    float values[GGUF_COLUMN_ROWS];
    moe_column_sums<false>(moe_formats<4>(), [x](uint row) { return x.row[row]; }, tile.rows, K, w.segment,
                    origin + lane, w.table, values);
    for (uint row = 0; row < tile.rows; ++row) sums[simd][row * GGUF_STAGED_COLUMNS + lane] = values[row] * w.scale;
  } else {
    device bfloat *x = input + (p.base.input_rows ? 0 : ulong(tile.first_row) * K);
    threadgroup half *my = stage + simd * kStagedSimdgroupStage;
    moe_live_rows<Rows>(p.base.input_rows ? p.base.input_rows : tile.rows, [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
      gguf_zero(acc);
      moe_formats<4>()(w.segment.format, [&](auto f) {
        staged_accumulate<decltype(f), R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
            x, w.segment.w0, w.segment.w1, w.segment.meta, K, origin, my, w.table,
            lane, 0, K / GGUF_STAGED_STEP, 0, acc);
      });
      gguf_elements(acc, [&](uint row, uint column, float value) {
        sums[simd][row * GGUF_STAGED_COLUMNS + column] = value * w.scale;
      });
    });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up) {
    for (uint row = 0; row < tile.rows; ++row) {
      const uint r = p.base.input_rows && !(kMoeColumnTiles && moe_column_tile(tiles, t)) ? input_row(row) : row;
      const uint index = r * GGUF_STAGED_COLUMNS + lane;
      const float gate = routed_lora_apply(0, tile.first_row + row, tile.expert, origin + lane, sums[0][index], p, adapter_addresses);
      const float value = routed_lora_apply(1, tile.first_row + row, tile.expert, origin + lane, sums[1][index], p, adapter_addresses);
      output[ulong(tile.first_row + row) * N + origin + lane] =
          bfloat(Activation::value(float(bfloat(value)), float(bfloat(gate))));
    }
  }
}
using MoeExpertGgufGateUpLoraKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
    device uchar *, device uchar *, device uchar *, device uchar *, device uchar *, device uchar *, device bfloat *,
    device const uint *, device const float *, device const uint *, constant RoutedLoraParams &, constant ulong *,
    constant ulong *, uint2, uint, uint);
#define MOE_GATE_UP_LORA(Name, Rows) \
  template [[host_name(Name "_gate_up_lora")]] kernel MoeExpertGgufGateUpLoraKernel \
      moe_expert_gguf_gate_up_lora<Rows, 1, 1, MoeSiluGate>; \
  template [[host_name(Name "_gate_up_mixed_lora")]] kernel MoeExpertGgufGateUpLoraKernel \
      moe_expert_gguf_gate_up_lora<Rows, 2, 1, MoeSiluGate>; \
  template [[host_name(Name "_gate_up_s2_lora")]] kernel MoeExpertGgufGateUpLoraKernel \
      moe_expert_gguf_gate_up_lora<Rows, 1, 2, MoeSiluGate>; \
  template [[host_name(Name "_gate_up_mixed_s2_lora")]] kernel MoeExpertGgufGateUpLoraKernel \
      moe_expert_gguf_gate_up_lora<Rows, 2, 2, MoeSiluGate>; \
  template [[host_name(Name "_gate_up_s0_softcap4_25_lora")]] kernel MoeExpertGgufGateUpLoraKernel \
      moe_expert_gguf_gate_up_lora<Rows, 1, 0, SoftcappedSwiglu<4, 25>>; \
  template [[host_name(Name "_gate_up_mixed_s0_softcap4_25_lora")]] kernel MoeExpertGgufGateUpLoraKernel \
      moe_expert_gguf_gate_up_lora<Rows, 2, 0, SoftcappedSwiglu<4, 25>>;
MOE_GATE_UP_LORA("moe_expert_gguf_m8", 8)
MOE_GATE_UP_LORA("moe_expert_gguf_m16", 16)
MOE_GATE_UP_LORA("moe_expert_gguf_m32", 32)
#undef MOE_GATE_UP_LORA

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
  const auto row_at = [input, grouped_routes, first = tile.first_row, per_row = p.routes_per_row, K](uint row) {
    return input + ulong(grouped_routes[first + row] / per_row) * K;
  };
  const auto park = [&](uint row, uint column, float v) { gate[row][column] = bfloat(v * w.scale); };
  const auto activate = [&](uint row, uint column, float v) {
    output[out + ulong(row) * N + column] =
        bfloat(Activation::value(float(bfloat(v * w.scale)), float(gate[row][column])));
  };
  // The simdgroups meet outside the switches, whose formats may differ.
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    moe_gate_up_column<true, Activation>(row_at, tile.rows, K, w, up, origin + simd_lane, simd_lane, &gate[0][0],
                                         output, out + simd_lane, N);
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

// The gate/up pass on the matrix tile, which reads the step's rows in place.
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

// Gate/up and down in one dispatch. A down threadgroup polls its tile's ready word at most p.polls times, then marks
// it given up, and the last gate/up arrival runs the tile. The intermediate needs coherent(device) on both sides.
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
      moe_matrix_tiles<Shared>(intermediate, tiles, y, dsw0, dsw1, dsmeta,
                               moe_bf16_rows(output, p.down.output_size), slots, expert_scales, p.down,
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
// One kernel per tile, routing and activation (ops::selectMoe), with one pair table or two (_mixed).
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
