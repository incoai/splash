#pragma once

#include "metal/abi/Trellis.h"

// The oQh expert passes of a MoE block. An expert's slot of chunk region z (0 gate, 1 up, 2 down) holds its 16 x 16
// tiles, its sign bits (inputs, then outputs) and its fp32 row scales.

// moe_trellis_rotate_b<Block>: H (D x) / sqrt(Block) of each grouped row, and its block sums. The input is the row's
// route (GATHER, for the gate/up pass) or silu(gate) * up (SWIGLU, for the down pass).
#define MOE_TRELLIS_SWIGLU 0u
#define MOE_TRELLIS_GATHER 1u
struct MoeTrellisRotateParams {
  uint32_t width;          // K of the rows
  uint32_t output_size;    // per expert
  uint32_t experts;        // routed experts; the ids from here on name the shared expert
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t projection;     // the region whose signs it reads: 0 gate and up, 2 down
  uint32_t tiles;          // MOE_TILES_*
  uint32_t routes_per_row;
  uint32_t source;         // MOE_TRELLIS_*
  uint32_t sums_offset;    // bytes from the output rows to their block sums
};
static_assert(sizeof(MoeTrellisRotateParams) == 40, "MoE trellis rotation parameters are 40 bytes on both sides");

// moe_trellis_pass_m<rows>: the experts' tensors over the rotated rows, gate and up into [grouped row][gate, then up].
struct MoeTrellisPassParams {
  uint32_t input_size;   // K
  uint32_t output_size;  // per expert and tensor
  uint32_t experts;
  uint32_t routed_code;  // TrellisCode of the routed experts' tensors
  uint32_t shared_code;  // and of the shared expert's
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;        // MOE_TILES_*
  uint32_t block;        // the input rotation's block
  uint32_t sums_offset;  // bytes from the input rows to their block sums
  uint32_t projection;   // 0 the gate and up, 2 the down
};
static_assert(sizeof(MoeTrellisPassParams) == 44, "MoE trellis pass parameters are 44 bytes on both sides");

// The simdgroups that split K of each strip; on 32-row tiles one walks all of it.
inline constexpr uint32_t moe_trellis_parts(uint32_t tile_rows, bool staged) {
  return tile_rows > 16u ? 1u : trellis_tile_parts(staged);
}
inline constexpr uint32_t moe_trellis_threads(uint32_t tile_rows, bool staged) {
  return TRELLIS_TILE_STRIPS * moe_trellis_parts(tile_rows, staged) * 32u;
}
// On 32-column strips, a simdgroup a strip.
#define MOE_TRELLIS_WIDE_THREADS TRELLIS_OUTPUT_BLOCK
