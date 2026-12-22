// The MoE experts' prefill passes on int8 activations (ops/MoE.cpp): the dense prefill tile's walk of K
// (int8_group_sums, kernels/common/gguf_prefill_int8_tile.h) over the grouping's tiles (kernels/shared/moe.metal), each
// tile's expert reached as the bf16 passes reach it (moe_gguf_segment), in the formats of QUANT_MOE_INT8_FORMATS.
// The chunk's rows are quantized once for all the experts that read them, and the gate/up pass takes each where it
// lies, through its route, as the matrix tile takes the bf16 ones (moe_matrix_tile.h). It computes an expert's gate and
// up on the 64 columns of a group of the down pass's inputs, so that it quantizes their product in the threadgroup.
#include "metal/abi/MoE.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <metal_stdlib>
using namespace metal;

// A lane's rows y + 8 i of a tile (MatmulLaneQuads::at) as int8_group_sums reads them, wherever each one's codes lie,
// its groups' scales `stride` apart. (m - y) / 8 is a constant at each of the walk's reads, so the pointers stay in
// registers.
template <ushort Fragments> struct MoeInt8Rows {
  device const char *codes[2 * Fragments];
  device const float2 *scales[2 * Fragments];
  uint y, stride;
  char4 quad(uint m, uint at) const { return as_type<char4>(*((device const uint *)(codes[(m - y) / 8] + at))); }
  float2 scale(uint m, uint g) const { return scales[(m - y) / 8][ulong(g) * stride]; }
};

// fn(row, column, sum) for a simdgroup's sums over all of K of the 32 columns from column0 and a tile's `rows` live rows
// (at most GGUF_PREFILL_INT8_ROWS), each lane its own sums: live row r's codes are row index_at(r) of `codes`, its
// scales of `scales`, at a row stride of `stride`. Up to 16 rows run one fragment and more run two, whose rows past the
// live ones are the last live row again. The segment `s` is in format F or SharedF. The coefficients load at the fold:
// early, the passes took up to 2% more time at 192 to 2,048 rows of the 35B's shape (32-core M5 Max).
template <uint F, uint SharedF, class IndexAt, class Fn>
inline void moe_int8_sums(device const char *codes, device const float2 *scales, uint stride, IndexAt index_at,
                          uint rows, uint input_size, MoeGgufSegment s, uint column0, ushort lane, Fn fn) {
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const auto run = [&](auto fragments) __attribute__((always_inline)) {
    constexpr ushort Fragments = decltype(fragments)::value;
    MoeInt8Rows<Fragments> x;
    x.y = coord.y;
    x.stride = stride;
#pragma unroll
    for (ushort i = 0; i < 2 * Fragments; ++i) {
      const uint row = index_at(min(uint(coord.y + 8 * i), rows - 1));
      x.codes[i] = codes + ulong(row) * input_size;
      x.scales[i] = scales + row;
    }
    float sums[Fragments][kInt8Elements];
    const auto walk = [&](auto format) __attribute__((always_inline)) {
      int8_group_sums<decltype(format)::value, false, Fragments>(s.w0, s.w1, s.meta, input_size, column0, x, 0, 0,
                                                                 input_size / GGUF_PREFILL_INT8_GROUP, 1, lane, sums);
    };
    if (F != SharedF && s.format == SharedF) walk(integral_constant<uint, SharedF>());
    else walk(integral_constant<uint, F>());
#pragma unroll
    for (ushort f = 0; f < Fragments; ++f)
#pragma unroll
      for (ushort e = 0; e < kInt8Elements; ++e) {
        const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
        const uint row = coord.y + GGUF_FRAGMENT_ROWS * f + offset.y;
        if (row < rows) fn(row, uint(coord.x + offset.x), sums[f][e]);
      }
  };
  if (rows <= GGUF_FRAGMENT_ROWS) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, 2>());
}

// The gate/up pass: threadgroup (x, y) computes columns 64 x .. 64 x + 63 of the gate (simdgroups 0 and 1) and the up
// (2 and 3) of tile y's expert over the tile's rows of the chunk, parks both in bf16, as the bf16 passes round them,
// times their expert's scales, and quantizes up times the gate's SiLU into group x of the tile's grouped rows, a
// simdgroup two of them at a time (Int8Rows). Routed experts are in format F, shared slices in SharedF.
template <uint F, uint SharedF, uint Shared>
kernel void moe_expert_int8_gate_up(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                    device const MoeTileDescriptor *tiles [[buffer(2)]],
                                    device const uint *tile_count [[buffer(3)]], device uchar *gsw0 [[buffer(4)]],
                                    device uchar *gsw1 [[buffer(5)]], device uchar *gsmeta [[buffer(6)]],
                                    device uchar *usw0 [[buffer(7)]], device uchar *usw1 [[buffer(8)]],
                                    device uchar *usmeta [[buffer(9)]], device char *output_codes [[buffer(10)]],
                                    device float2 *output_scales [[buffer(11)]], device const uint *slots [[buffer(12)]],
                                    device const float *expert_scales [[buffer(13)]],
                                    device const uint *grouped_routes [[buffer(14)]],
                                    constant MoeGgufGateUpParams &p [[buffer(15)]],
                                    constant ulong *chunks [[buffer(16)]], uint2 group [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat parked[2][GGUF_PREFILL_INT8_ROWS][GGUF_PREFILL_INT8_GROUP];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const ushort up = simd_group / GGUF_PREFILL_INT8_SIMDGROUPS, half_tile = simd_group % GGUF_PREFILL_INT8_SIMDGROUPS;
  const MoeGgufSegment s =
      moe_gate_up_segment<Shared>(up, tile.expert, p, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up);
  moe_int8_sums<F, SharedF>(codes, scales, p.input_rows,
                            [&](uint row) { return grouped_routes[tile.first_row + row] / p.routes_per_row; },
                            tile.rows, p.input_size, s, group.x * GGUF_TILE_COLUMNS + half_tile * kInt8FragN, lane,
                            [&](uint row, uint column, float v) {
                              parked[up][row][half_tile * kInt8FragN + column] = bfloat(v * scale);
                            });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pair = simd_group; 2 * pair < tile.rows; pair += 2 * GGUF_PREFILL_INT8_SIMDGROUPS) {
    const uint row = 2 * pair + lane / 16, grouped = tile.first_row + row;
    Int8Rows::write([&](uint i) { return bfloat(float(parked[1][row][i]) * splash_silu(float(parked[0][row][i]))); },
                    row < tile.rows,
                    reinterpret_cast<device uint *>(output_codes + ulong(grouped) * p.output_size +
                                                    group.x * GGUF_PREFILL_INT8_GROUP),
                    reinterpret_cast<device uint2 *>(output_scales) +
                        ulong(group.x) * (p.input_rows * p.routes_per_row) + grouped,
                    lane);
  }
}

// The down pass: threadgroup (x, y) computes column tile x of tile y over the grouped rows the gate/up pass wrote, or
// on a grid of fewer threadgroups the same number of column tiles in turn each (ops::MoeConfig::downColumnTiles), times
// the expert's down scale, in bf16.
template <uint F, uint SharedF, uint Shared>
kernel void moe_expert_int8_down(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                 device const MoeTileDescriptor *tiles [[buffer(2)]],
                                 device const uint *tile_count [[buffer(3)]], device uchar *sw0 [[buffer(4)]],
                                 device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
                                 device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
                                 device const float *expert_scales [[buffer(9)]],
                                 constant MoeInt8ExpertParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.down.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.down.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s = moe_gguf_segment<Shared>(
      tile.expert, p.down.experts, p.down.input_size, p.down.output_size, p.down.routed_format, p.down.shared_format,
      slots, chunks, p.down.floor_slots, p.down.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.down.experts, 2);
  const uint across = p.down.output_size / GGUF_TILE_COLUMNS / grid.x;
  for (uint i = 0; i < across; ++i) {
    const uint column0 = (group.x * across + i) * GGUF_TILE_COLUMNS + simd_group * kInt8FragN;
    moe_int8_sums<F, SharedF>(
        codes, scales, p.routes, [&](uint row) { return tile.first_row + row; }, tile.rows, p.down.input_size, s,
        column0, lane, [&](uint row, uint column, float v) {
          output[ulong(tile.first_row + row) * p.down.output_size + column0 + column] = bfloat(v * scale);
        });
  }
}

using MoeExpertInt8GateUpKernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                       device const uint *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device uchar *, device uchar *, device char *, device float2 *,
                                       device const uint *, device const float *, device const uint *,
                                       constant MoeGgufGateUpParams &, constant ulong *, uint2, ushort, ushort);
using MoeExpertInt8DownKernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                     device const uint *, device uchar *, device uchar *, device uchar *,
                                     device bfloat *, device const uint *, device const float *,
                                     constant MoeInt8ExpertParams &, constant ulong *, uint2, uint2, ushort, ushort);
// moe_expert_int8_<formats>_<gate_up|down><slices suffix>, of one shared slice and of two, for each entry of
// QUANT_MOE_INT8_FORMATS.
#define MOE_EXPERT_INT8(F, SharedF, f, Shared, suffix)                                                                \
  template [[host_name("moe_expert_int8_" #f "_gate_up" suffix)]] kernel MoeExpertInt8GateUpKernel                   \
      moe_expert_int8_gate_up<F, SharedF, Shared>;                                                                   \
  template [[host_name("moe_expert_int8_" #f "_down" suffix)]] kernel MoeExpertInt8DownKernel                        \
      moe_expert_int8_down<F, SharedF, Shared>;
#define MOE_EXPERT_INT8_FORMAT(F, SharedF, f)                                                                         \
  MOE_EXPERT_INT8(F, SharedF, f, 1, "") MOE_EXPERT_INT8(F, SharedF, f, 2, "_s2")
QUANT_MOE_INT8_FORMATS(MOE_EXPERT_INT8_FORMAT)
#undef MOE_EXPERT_INT8_FORMAT
#undef MOE_EXPERT_INT8
