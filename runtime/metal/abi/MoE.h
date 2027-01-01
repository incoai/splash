#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/ShortConvolution.h"
#include "metal/abi/VerifyTree.h"

// Router score floats per row, the block's experts first; more than 256 experts take the wide instances (_e512).
#define SPLASH_MOE_EXPERT_SLOTS 256u
#define SPLASH_MOE_WIDE_EXPERT_SLOTS 512u

struct MoeRouteParams {
  uint32_t rows;
  uint32_t input_size;
  uint32_t experts;
  uint32_t top_k;
};

static_assert(sizeof(MoeRouteParams) == 16,
              "MoE routing parameters are 16 bytes on both sides");

// scale multiplies the routing weights of a biased selection (ops::MoeShape::selectionBias).
struct MoeBiasedRouteParams {
  MoeRouteParams route;
  float scale;
};

static_assert(sizeof(MoeBiasedRouteParams) == 20,
              "biased MoE routing parameters are 20 bytes on both sides");

// A biased selection that favours the experts a streamed block's slot table holds (ops::MoeRoutePrior): from rank
// protected_ranks on, a held expert ranks by its score plus `prior`. The routing weights are the experts' own.
struct MoePriorRouteParams {
  MoeBiasedRouteParams biased;
  float prior;
  uint32_t protected_ranks;
};

static_assert(sizeof(MoePriorRouteParams) == 28,
              "prior MoE routing parameters are 28 bytes on both sides");

// At most tile_rows routes of one expert: grouped rows [first_row, first_row + rows). Ids from
// `experts` on are slices of the shared expert.
struct MoeTileDescriptor {
  uint32_t expert;
  uint32_t rows;
  uint32_t first_row;
};

static_assert(sizeof(MoeTileDescriptor) == 12,
              "MoE tile descriptors are 12 bytes on both sides");

// The fewest of 8, 16, 32 and tile_rows that hold `rows`.
inline uint32_t moe_matmul_rows(uint32_t rows, uint32_t tile_rows) {
  const uint32_t matmul = rows <= 8 ? 8u : rows <= 16 ? 16u : rows <= 32 ? 32u : tile_rows;
  return matmul < tile_rows ? matmul : tile_rows;
}

// Whether tile t, its expert's only one, is small enough for the column tile (metal/abi/Gguf.h).
template <typename Tiles>
inline bool moe_column_tile(Tiles tiles, uint32_t t) {
  return tiles[t].rows <= GGUF_COLUMN_ROWS && (t == 0 || tiles[t - 1].expert != tiles[t].expert);
}

// lanes: a verified grouping's, which keeps routes of rows no lane holds out of every tile, their route row ~0u.
// shared_apart: the down grids end before the shared slices' tiles, whose products the combine runs.
struct MoeGroupParams {
  uint32_t rows;
  uint32_t top_k;
  uint32_t tile_rows;
  uint32_t experts;
  uint32_t gate_up_columns;
  uint32_t down_columns;
  uint32_t streamed;
  uint32_t lanes;
  uint32_t chained;
  uint32_t shared_apart;
};

static_assert(sizeof(MoeGroupParams) == 40,
              "MoE grouping parameters are 40 bytes on both sides");

// The threads of a prompt's grouping, at least an expert slot each.
#define MOE_GROUP_THREADS 1024u

// The most rows of a narrow step (ops::MoePlan::narrow), one 8-row matmul.
#define MOE_NARROW_ROWS 8u

// The simdgroups that share the inputs of a parted down pass's 32 columns, whole coefficient units of 256 each, and
// the most rows of its step.
#define MOE_DOWN_PARTS 4u
#define MOE_PARTED_DOWN_ROWS GGUF_FRAGMENT_ROWS

// Tiles [0, resident) need no load; [resident, tiles) are of experts marked MOE_SLOT_ABSENT. The
// grids are indirect dispatch arguments; the chained passes' counters follow this in its buffer.
struct MoeTileCount {
  uint32_t tiles;
  uint32_t resident;
  uint32_t gate_up_grid[3];
  uint32_t down_grid[3];
  uint32_t resident_gate_up_grid[3];
  uint32_t resident_down_grid[3];
  uint32_t loaded_gate_up_grid[3];
  uint32_t loaded_down_grid[3];
  uint32_t chained_grid[3];
};

static_assert(sizeof(MoeTileCount) == 92,
              "the MoE tile count is 92 bytes on both sides");

// A chained pass's counters of a tile: its gate/up arrivals, then a word per down column tile.
#define MOE_CHAINED_MAX_DOWN_COLUMNS 64u
inline uint32_t moe_chained_tile_words(uint32_t down_columns) {
  return 1u + down_columns;
}

// The tiles an expert pass runs (MoeTileCount).
#define MOE_TILES_ALL 0u
#define MOE_TILES_RESIDENT 1u
#define MOE_TILES_LOADED 2u
// A branch, not a select, so that the other ranges do not wait for a load of the count.
template <typename Count>
inline uint32_t moe_first_tile(Count count, uint32_t tiles) {
  uint32_t first = 0;
  if (tiles == MOE_TILES_LOADED) first = count[1];
  return first;
}
template <typename Count>
inline uint32_t moe_end_tile(Count count, uint32_t tiles) {
  return count[tiles == MOE_TILES_RESIDENT ? 1 : 0];
}

// The slot-table entry of an expert no slot holds, which the grouping and a prior selection read.
#define MOE_SLOT_ABSENT 0x80000000u

struct MoeGatherParams {
  uint32_t input_size;
  uint32_t routes_per_row;
};

static_assert(sizeof(MoeGatherParams) == 8,
              "MoE gather parameters are 8 bytes on both sides");

// Slot s < floor_slots is in chunk 0, any other in chunk 1 + (s - floor_slots) / chunk_slots. Entry 9 c + 3 z + i is
// chunk c's address of projection z (gate, up, down), plane i (plane0, plane1, or meta again without one, meta).
#define MOE_EXPERT_CHUNK_ADDRESSES 9u
#define MOE_EXPERT_MAX_CHUNKS 48u

// Function constant indices. FORMAT0-3: the formats a pass decodes, ascending, the last repeated.
// STAGED_ONLY, a bool, stays last: the host sets every index below its highest as a uint.
#define MOE_CONSTANT_FORMAT0 0
#define MOE_CONSTANT_FORMAT1 1
#define MOE_CONSTANT_FORMAT2 2
#define MOE_CONSTANT_FORMAT3 3
#define MOE_CONSTANT_DOWN_FORMAT0 4
#define MOE_CONSTANT_DOWN_FORMAT1 5
#define MOE_CONSTANT_DOWN_COLUMN_TILES 6
#define MOE_CONSTANT_STAGED_ONLY 7

// A routed expert's planes start at row (slot in its chunk) * output_size of the chunk's regions,
// shared slice s's at tile s * output_size / QUANT_TILE_ROWS of their segment.
struct MoeGgufExpertParams {
  uint32_t input_size;
  uint32_t output_size; // per expert
  uint32_t experts;
  uint32_t routed_format;
  uint32_t shared_format;
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles; // MOE_TILES_*
  // A store's uniform slots: local slot l's planes start l * routed_slot_bytes bytes into each region, whose views
  // begin at the plane's place in a slot; zero for rows in order (row local * output_size).
  uint32_t routed_slot_bytes;
};

static_assert(sizeof(MoeGgufExpertParams) == 36,
              "MoE GGUF expert parameters are 36 bytes on both sides");

// routes: the rows of the int8 intermediate.
struct MoeInt8ExpertParams {
  struct MoeGgufExpertParams down;
  uint32_t routes;
};

static_assert(sizeof(MoeInt8ExpertParams) == 40,
              "MoE int8 expert parameters are 40 bytes on both sides");

// Gate is a chunk's projection 0, up its projection 1. With input_rows, grouped row g is read in
// place from row grouped_routes[g] / routes_per_row; 0 reads the gathered rows.
struct MoeGgufGateUpParams {
  uint32_t input_size;
  uint32_t output_size; // per expert
  uint32_t experts;
  uint32_t gate_routed_format;
  uint32_t gate_shared_format;
  uint32_t up_routed_format;
  uint32_t up_shared_format;
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles; // MOE_TILES_*
  uint32_t input_rows;
  uint32_t routes_per_row;
  uint32_t routed_slot_bytes; // as MoeGgufExpertParams', gate's and up's
};

static_assert(sizeof(MoeGgufGateUpParams) == 52,
              "MoE GGUF gate/up parameters are 52 bytes on both sides");

// An ungated expert's first pass. The matrix tile reads grouped row g in place, from row
// grouped_routes[g] / routes_per_row.
struct MoeGgufUpParams {
  struct MoeGgufExpertParams up;
  uint32_t routes_per_row;
};

static_assert(sizeof(MoeGgufUpParams) == 40,
              "MoE GGUF up parameters are 40 bytes on both sides");

// The same where it or the down pass takes int8 rows; routes: the rows of the intermediate; coded: as in
// MoeInt8GateUpParams.
struct MoeInt8UpParams {
  struct MoeGgufUpParams up;
  uint32_t routes;
  uint32_t coded;
};

static_assert(sizeof(MoeInt8UpParams) == 48,
              "MoE int8 up parameters are 48 bytes on both sides");

// coded: the down pass reads the intermediate as int8 codes [routes][I] with their scales after them, else as bf16.
struct MoeInt8GateUpParams {
  struct MoeGgufGateUpParams gate_up;
  uint32_t coded;
};

static_assert(sizeof(MoeInt8GateUpParams) == 56,
              "MoE int8 gate/up parameters are 56 bytes on both sides");

// Rows of the ungated passes in a byte an input, codes [rows][K] and then [rows][K / MOE_INT8_BLOCK] of what they stand
// for: a code times `scale` is the input, and a column's products of codes, scaled, lack `shift`. moe_int8_position: the
// byte of input k of a run, the 16 that a lane multiplies side by side.
struct MoeInt8Block {
  float scale;
  float shift;
};
#define MOE_INT8_BLOCK 256u
#define MOE_INT8_RUN 64u
// The most inputs of an ungated pass on int8 rows.
#define MOE_INT8_MOST_INPUTS 4096u
inline constexpr uint32_t moe_int8_position(uint32_t k) {
  return (k & 32u) + (k / 4 % 4) * 8 + (k / 16 % 2) * 4 + ((k & 1u) << 1 | (k & 2u) >> 1);
}

// polls: the loads of its tile's word after which a down threadgroup hands its work to the tile's
// last gate/up threadgroup.
#define MOE_CHAINED_POLLS 4096u
struct MoeGgufChainedParams {
  struct MoeGgufGateUpParams gate_up;
  struct MoeGgufExpertParams down;
  uint32_t polls;
};

static_assert(sizeof(MoeGgufChainedParams) == 92,
              "MoE GGUF chained parameters are 92 bytes on both sides");

// Rows are staged natively, row_bytes each, or, where stored_bytes[0] is not 0, as an MLX tensor's
// codes, scales and biases. slot_bytes: a slot's plane0, plane1 and meta.
struct MoeExpertLoadProjection {
  uint32_t format;
  uint32_t rows;
  uint32_t columns;
  uint32_t row_bytes;
  uint32_t stored_bytes[3];
  uint32_t trellis_code; // Nonzero for oQh words, packed signs and FP32 scales.
  uint64_t slot_bytes[3];
};

static_assert(sizeof(MoeExpertLoadProjection) == 56,
              "MoE expert load projections are 56 bytes on both sides");

// Source s of job j's projection z is sources[(3 j + z) * source_planes + s].
struct MoeExpertLoadParams {
  struct MoeExpertLoadProjection projections[3];
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t source_planes;
  uint32_t first_projection; // 1 where the experts have no gate; the grid starts there
};

static_assert(sizeof(MoeExpertLoadParams) == 184,
              "MoE expert load parameters are 184 bytes on both sides");

// The threads of a threadgroup, and the 32-wide K groups of a row it repacks.
#define MOE_EXPERT_LOAD_THREADS 256u
#define MOE_EXPERT_LOAD_SPAN 32u

struct MoeCombineParams {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t routes_per_row;
  uint32_t residual; // whether the sum starts from the residual rows
};

static_assert(sizeof(MoeCombineParams) == 16,
              "MoE combine parameters are 16 bytes on both sides");

struct MoeCombineSharedParams {
  struct MoeCombineParams combine;
  uint32_t input_size; // of the shared slices' down product
  uint32_t shared_format;
};

static_assert(sizeof(MoeCombineSharedParams) == 24,
              "MoE combine parameters with a shared product are 24 bytes on both sides");

// A threadgroup runs one lane's rows, so the rows its convolution taps are its own or its state's.
#define MOE_COMBINE_CONVOLUTION_ROWS 32u
#define MOE_COMBINE_CONVOLUTION_CHANNELS 32u
struct MoeCombineConvolutionParams {
  struct MoeCombineParams combine;
  struct ShortConvolutionParams convolution;
};

static_assert(sizeof(MoeCombineConvolutionParams) == 120,
              "MoE combine convolution parameters are 120 bytes on both sides");
