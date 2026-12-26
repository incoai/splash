// The MoE experts' prefill passes on int8 activations. A chunk's rows are quantized once for all the experts that read
// them; for an int8 down pass the gate/up pass quantizes its own product in the threadgroup.
#include "metal/abi/MoE.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/moe_int8_walk.h"
#include "metal/kernels/common/softcapped_swiglu.h"

#include <metal_stdlib>
using namespace metal;

// Calls fn(row, column, sum) for the tile's live rows. Up to 16 rows run one fragment and more run two, padded with the
// last live row. `stage`: 256 floats.
template <class F, class Fn>
inline void moe_int8_sums(MoeInt8Rows x, uint rows, MoeGgufSegment s, uint column0, threadgroup float *stage,
                          ushort lane, Fn fn) {
  const auto run = [&](auto fragments) __attribute__((always_inline)) {
    constexpr ushort Fragments = decltype(fragments)::value;
    float sums[Fragments][kInt8Elements];
    if constexpr (quant_affine_format(F::Id))
      int8_group_sums<F::Id, false, Fragments>(s.w0, s.w1, s.meta, x.input_size, column0, x, 0, 0,
                                               x.input_size / GGUF_PREFILL_INT8_GROUP, 1, lane, sums);
    else moe_int8_walk<F, Fragments>(x, s, column0, stage, lane, sums);
#pragma unroll
    for (ushort f = 0; f < Fragments; ++f)
#pragma unroll
      for (ushort e = 0; e < kInt8Elements; ++e) {
        const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
        const uint row = x.y + GGUF_FRAGMENT_ROWS * f + offset.y;
        if (row < rows) fn(row, uint(MatmulLaneQuads::at(lane).x + offset.x), sums[f][e]);
      }
  };
  if (rows <= GGUF_FRAGMENT_ROWS) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, 2>());
}
template <bool ByRow, class RowAt>
inline MoeInt8Rows moe_int8_rows(device const char *codes, device const float2 *scales, uint input_size, uint stored,
                                 uint rows, ushort lane, RowAt row_at) {
  MoeInt8Rows x{codes, scales, 0, input_size, stored, MatmulLaneQuads::at(lane).y,
                ByRow ? input_size / GGUF_PREFILL_INT8_GROUP : 1, ByRow ? 1 : stored};
#pragma unroll
  for (ushort i = 0; i < 4; ++i) x.rows[i] = row_at(min(x.y + 8 * i, rows - 1));
  return x;
}

// Threadgroup (x, y): columns 64 x to 64 x + 63 of tile y, the gate in simdgroups 0 and 1 and the up in 2 and 3. Both
// are rounded to bf16 as the bf16 passes round them.
template <uint Shared, class Activation>
kernel void moe_expert_int8_gate_up(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                    device const MoeTileDescriptor *tiles [[buffer(2)]],
                                    device const uint *tile_count [[buffer(3)]], device uchar *gsw0 [[buffer(4)]],
                                    device uchar *gsw1 [[buffer(5)]], device uchar *gsmeta [[buffer(6)]],
                                    device uchar *usw0 [[buffer(7)]], device uchar *usw1 [[buffer(8)]],
                                    device uchar *usmeta [[buffer(9)]], device char *output [[buffer(10)]],
                                    device const uint *slots [[buffer(11)]],
                                    device const float *expert_scales [[buffer(12)]],
                                    device const uint *grouped_routes [[buffer(13)]],
                                    constant MoeInt8GateUpParams &params [[buffer(14)]],
                                    constant ulong *chunks [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat parked[2][GGUF_PREFILL_INT8_ROWS][GGUF_PREFILL_INT8_GROUP];
  alignas(16) threadgroup float stage[2 * GGUF_PREFILL_INT8_SIMDGROUPS][8 * kInt8FragN];
  constant MoeGgufGateUpParams &p = params.gate_up;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const ushort up = simd_group / GGUF_PREFILL_INT8_SIMDGROUPS, half_tile = simd_group % GGUF_PREFILL_INT8_SIMDGROUPS;
  const MoeGgufSegment s =
      moe_gate_up_segment<Shared>(up, tile.expert, p, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up);
  const MoeInt8Rows x = moe_int8_rows<true>(codes, scales, p.input_size, p.input_rows, tile.rows, lane, [&](uint row) {
    return grouped_routes[tile.first_row + row] / p.routes_per_row;
  });
  moe_formats<4>()(s.format, [&](auto f) {
    if constexpr (quant_moe_int8_format(decltype(f)::Id))
      moe_int8_sums<decltype(f)>(x, tile.rows, s, group.x * GGUF_TILE_COLUMNS + half_tile * kInt8FragN,
                                 stage[simd_group], lane, [&](uint row, uint column, float v) {
                                   parked[up][row][half_tile * kInt8FragN + column] = bfloat(v * scale);
                                 });
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto value = [&](uint row, uint i) {
    return bfloat(Activation::value(float(parked[1][row][i]), float(parked[0][row][i])));
  };
  const ulong first = ulong(tile.first_row) * p.output_size + group.x * GGUF_PREFILL_INT8_GROUP;
  if (!params.coded) {
    for (uint i = simd_group * 32 + lane; i < tile.rows * GGUF_PREFILL_INT8_GROUP; i += 2 * GGUF_PREFILL_INT8_THREADS)
      reinterpret_cast<device bfloat *>(output)[first + ulong(i / GGUF_PREFILL_INT8_GROUP) * p.output_size +
                                                i % GGUF_PREFILL_INT8_GROUP] =
          value(i / GGUF_PREFILL_INT8_GROUP, i % GGUF_PREFILL_INT8_GROUP);
    return;
  }
  const uint routes = p.input_rows * p.routes_per_row;
  device uint2 *output_scales = reinterpret_cast<device uint2 *>(output + ulong(routes) * p.output_size);
  for (uint pair = simd_group; 2 * pair < tile.rows; pair += 2 * GGUF_PREFILL_INT8_SIMDGROUPS) {
    const uint row = 2 * pair + lane / 16;
    Int8Rows::write([&](uint i) { return value(row, i); }, row < tile.rows,
                    reinterpret_cast<device uint *>(output + first + ulong(row) * p.output_size),
                    output_scales + ulong(group.x) * routes + tile.first_row + row, lane);
  }
}

// Threadgroup (x, y): column tile x of tile y; on a grid of fewer threadgroups, each runs several column tiles in turn.
template <uint Shared>
kernel void moe_expert_int8_down(device const char *codes [[buffer(0)]],
                                 device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                 device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                 device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                 device const float *expert_scales [[buffer(8)]],
                                 constant MoeInt8ExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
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
  const MoeInt8Rows x =
      moe_int8_rows<false>(codes, reinterpret_cast<device const float2 *>(codes + ulong(p.routes) * p.down.input_size),
                    p.down.input_size, p.routes, tile.rows, lane, [&](uint row) { return tile.first_row + row; });
  const uint across = p.down.output_size / GGUF_TILE_COLUMNS / grid.x;
  for (uint i = 0; i < across; ++i) {
    const uint column0 = (group.x * across + i) * GGUF_TILE_COLUMNS + simd_group * kInt8FragN;
    moe_formats<2>()(s.format, [&](auto f) {
      if constexpr (quant_moe_int8_down_format(decltype(f)::Id))
        moe_int8_sums<decltype(f)>(x, tile.rows, s, column0, nullptr, lane, [&](uint row, uint column, float v) {
          output[ulong(tile.first_row + row) * p.down.output_size + column0 + column] = bfloat(v * scale);
        });
    });
  }
}

using MoeExpertInt8GateUpKernel = decltype(moe_expert_int8_gate_up<1, MoeSiluGate>);
using MoeExpertInt8DownKernel = decltype(moe_expert_int8_down<1>);
template [[host_name("moe_expert_int8_gate_up")]] kernel MoeExpertInt8GateUpKernel
    moe_expert_int8_gate_up<1, MoeSiluGate>;
template [[host_name("moe_expert_int8_gate_up_s2")]] kernel MoeExpertInt8GateUpKernel
    moe_expert_int8_gate_up<2, MoeSiluGate>;
template [[host_name("moe_expert_int8_gate_up_s0_softcap4_25")]] kernel MoeExpertInt8GateUpKernel
    moe_expert_int8_gate_up<0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_int8_down")]] kernel MoeExpertInt8DownKernel moe_expert_int8_down<1>;
template [[host_name("moe_expert_int8_down_s2")]] kernel MoeExpertInt8DownKernel moe_expert_int8_down<2>;
template [[host_name("moe_expert_int8_down_s0")]] kernel MoeExpertInt8DownKernel moe_expert_int8_down<0>;
