#pragma once

#include "metal/abi/Trellis.h"

// The oQh expert passes of a MoE block (ops/MoE.cpp addTrellisExperts, kernels/shared/trellis_moe.metal). A routed
// expert's tensor of projection z (0 gate, 1 up, 2 down) lies in its slot of the chunk region z
// (kernels/common/moe_expert_chunk.h), rows local * output_size on: the 16 x 16 tiles of those rows, the slot's
// signs, (input_size + output_size) / 32 words of input bits then output bits, and its fp32 row scales. The shared
// expert's tensors, the expert ids from `experts` on, bind their own planes in the same layout.

// moe_trellis_rotate_b<Block>: each grouped row of the pass's tiles, H (D x) / sqrt(Block) of its input in the input
// signs of its tile's expert's projection, into the row of the output rows and its block sums. Its input is its
// route's row of the step (MOE_TRELLIS_GATHER, the gate/up pass's) or silu(gate) * up of its gate/up outputs
// (MOE_TRELLIS_SWIGLU, the down pass's: [grouped row][gate, then up], in bf16 as the GGUF passes round them).
#define MOE_TRELLIS_SWIGLU 0u
#define MOE_TRELLIS_GATHER 1u
struct MoeTrellisRotateParams {
  uint32_t width;          // K of the rows
  uint32_t output_size;    // the projection's outputs per expert, whose sign bits follow the K input bits of a slot
  uint32_t experts;        // routed experts; the ids from here on name the shared expert
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t projection;     // the chunk region whose signs it reads: 0 the gate's, which the up shares, or 2 the down's
  uint32_t tiles;          // MOE_TILES_*
  uint32_t routes_per_row; // routes a row of the step takes
  uint32_t source;         // MOE_TRELLIS_*
  uint32_t sums_offset;    // bytes from the output rows to their block sums
};
static_assert(sizeof(MoeTrellisRotateParams) == 40, "MoE trellis rotation parameters are 40 bytes on both sides");

// moe_trellis_pass_m<rows> (_sm<rows> staged, _w32 on strips of 32 columns): the pass's tiles' experts' tensors of
// projection `projection` over their rotated grouped rows (moe_trellis_rotate's): the gate's and up's (0) into
// [grouped row][gate, then up], or the down's (2).
struct MoeTrellisPassParams {
  uint32_t input_size;   // K
  uint32_t output_size;  // per expert and tensor
  uint32_t experts;
  uint32_t routed_code;  // TrellisCode of the routed experts' tensors (the gate's and up's alike)
  uint32_t shared_code;  // and of the shared expert's
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;        // MOE_TILES_*
  uint32_t block;        // the input rotation's block
  uint32_t sums_offset;  // bytes from the input rows to their block sums
  uint32_t projection;   // 0 the gate and up, 2 the down
};
static_assert(sizeof(MoeTrellisPassParams) == 44, "MoE trellis pass parameters are 44 bytes on both sides");

// The simdgroups along K of each 16-column strip of a pass's threadgroup, by its tile's rows. A step of 16-row tiles
// launches few threadgroups, so each splits K as the dense tile's does (trellis_tile_parts). A grid of 32- and 64-row
// tiles keeps the cores busy, and one simdgroup that walks all of K spares the second one's start and the parts' sum:
// a layer of the 35B's shape on a prompt's routes, in codes of 2.5 to 6 bits, took 2-4% less time with one than with
// two at 96 to 192 rows and 3-6% less at 256 to 2,048 on a 32-core M5 Max, and within 2% of it and up to 4% less on a
// 12-core M6. At 1 to 16 rows, on 16-row tiles, one mostly took up to 7% more.
inline constexpr uint32_t moe_trellis_parts(uint32_t tile_rows, bool staged) {
  return tile_rows > 16u ? 1u : trellis_tile_parts(staged);
}
inline constexpr uint32_t moe_trellis_threads(uint32_t tile_rows, bool staged) {
  return TRELLIS_TILE_STRIPS * moe_trellis_parts(tile_rows, staged) * 32u;
}
// And of moe_trellis_pass_w32, the 32-row tiles on strips of 32 columns, a simdgroup a strip
// (ops::MoeConfig::trellisWide).
#define MOE_TRELLIS_WIDE_THREADS TRELLIS_OUTPUT_BLOCK
