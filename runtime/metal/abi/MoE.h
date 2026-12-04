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

// The expert slots of the routing kernels (ops::MoE): a row's router scores
// take this many floats, the block's experts first, and the select and
// grouping kernels run one thread per slot. A MoE block of at most
// SPLASH_MOE_EXPERT_SLOTS experts routes on their instances of that many
// slots, one of more on the softmax routing's wide instances (_e512)
// (ops::kCompiledMoeRoutings), so a block routes at most
// SPLASH_MOE_WIDE_EXPERT_SLOTS experts.
#define SPLASH_MOE_EXPERT_SLOTS 256u
#define SPLASH_MOE_WIDE_EXPERT_SLOTS 512u

struct MoeRouteParams {
  uint32_t rows;
  uint32_t input_size;
  uint32_t experts;
  uint32_t top_k;
  // The factor of the routed experts' weights (ops::MoeShape::routeScale).
  float route_scale;
};

static_assert(sizeof(MoeRouteParams) == 20,
              "MoE routing parameters are 20 bytes on both sides");

// A biased selection's routing (ops::MoeShape::selectionBias): the scale of
// its routing weights beside the routing's parameters.
struct MoeBiasedRouteParams {
  MoeRouteParams route;
  float scale;
};

static_assert(sizeof(MoeBiasedRouteParams) == 24,
              "biased MoE routing parameters are 24 bytes on both sides");

// 多道解码批感知专家重路由参数（吸收自 Pico DSGB10_OEA=K0,KP,MINROWS）：
// 每行固定保留前 k0 个自然最优专家，其余 top_k - k0 个槽位在 top-kp 候选内优先命中批核心掩码，
// 降低多并发解码时的去重专家权重读取量；默认关闭，仅在显式配置 SPLASH_DS41_OEA 且满足多道行数门槛时启用。
struct MoeOeaRouteParams {
  uint32_t rows;
  uint32_t experts;
  uint32_t top_k;
  uint32_t k0;
  uint32_t kp;
  uint32_t min_rows;
  uint32_t lanes;
  uint32_t reserved;
  float route_scale;
};

static_assert(sizeof(MoeOeaRouteParams) == 36,
              "OEA MoE routing parameters are 36 bytes on both sides");

// Every row carries top_k routed experts followed by the slices of the shared
// expert, ids `experts` on, whose routing weight is the sigmoid of the
// block's scalar gate or 1 (ops::MoeShape). Routes are sorted by expert into
// tiles of at most tile_rows routes of one expert: a tile covers grouped rows
// [first_row, first_row + rows), each tile's following the tile before it's,
// a grouped row per route.
//
// Written by grouping kernels; the host uses this layout to size storage.
struct MoeTileDescriptor {
  uint32_t expert;
  uint32_t rows;
  uint32_t first_row;
};

static_assert(sizeof(MoeTileDescriptor) == 12,
              "MoE tile descriptors are 12 bytes on both sides");

// The rows of the matmul an expert pass runs for `rows` live rows of a tile
// of at most tile_rows (kernels/common/moe_expert_slab.h): the fewest of 8,
// 16, 32 and tile_rows that hold them.
inline uint32_t moe_matmul_rows(uint32_t rows, uint32_t tile_rows) {
  const uint32_t matmul = rows <= 8 ? 8u : rows <= 16 ? 16u : rows <= 32 ? 32u : tile_rows;
  return matmul < tile_rows ? matmul : tile_rows;
}

// The staged GGUF expert passes (kernels/shared/moe_gguf.metal) run an
// expert's only tile of at most GGUF_COLUMN_ROWS live rows on the column tile
// (metal/abi/Gguf.h), which reads those rows alone, and every other tile on
// the staged tile's matmuls (moe_column_tile): a route's output depends on its
// expert's rows in the step.

// Whether the staged expert passes run tile t of `tiles`, the grouping's
// MoeTileDescriptors (on the GPU in device memory), on the column tile: at
// most GGUF_COLUMN_ROWS live rows, its expert's only tile. The kernels,
// the MoE test's expected tile kinds and the MoE benchmark's share of column
// tiles all ask this.
template <typename Tiles>
inline bool moe_column_tile(Tiles tiles, uint32_t t) {
  return tiles[t].rows <= GGUF_COLUMN_ROWS && (t == 0 || tiles[t - 1].expert != tiles[t].expert);
}

// The column tiles of the gate/up and down passes, whose grids the grouping
// writes (MoeTileCount). A verified grouping (moe_group_routes_verified*) of a
// decode step of `lanes` lanes routes only its lanes' rows, lane_rows[l] as
// the draft selector laid them out on the device
// (ops::DraftSelector::addVerifyRows), which its lanes verify: the routed
// routes of a row of no lane stay out of every tile with the route row ~0u,
// which the combine skips, so that its hidden state, which nothing reads,
// costs no expert's work, nor on a streamed store an expert's load. The other
// groupings route every row. Only a streamed grouping, of a step whose passes
// run around its load, reads the MoE block's slot table (MoeTileCount) and
// copies it for the passes beside the load.
struct MoeGroupParams {
  uint32_t rows;
  uint32_t top_k;
  uint32_t tile_rows;
  uint32_t experts;
  uint32_t gate_up_columns;
  uint32_t down_columns;
  uint32_t streamed;
  uint32_t lanes;
};

static_assert(sizeof(MoeGroupParams) == 32,
              "MoE grouping parameters are 32 bytes on both sides");

// The most rows of a narrow step (a verify block, ops::MoePlan::narrow),
// whose gate/up pass reads its rows in place (MoeGgufGateUpParams): the rows
// its matmul is compiled for, of which a GPU's narrow steps take
// ops::MoeCalibration::narrowRows.
#define MOE_NARROW_ROWS 16u

// What the grouping writes besides the tiles: their count, which every pass
// over them reads first, the tiles of experts resident before the step's
// load, and the grids (column tiles, tiles, 1) of the gate/up and down
// passes over all of them, over the resident ones and over the others
// (MOE_TILES_*), which they read as an indirect dispatch
// (MTLDispatchThreadgroupsIndirectArguments) to launch the live tiles alone.
// Tiles [0, resident) are the resident experts' and then the shared slices',
// and tiles [resident, tiles) those of the experts whose slot-table entry is
// MOE_SLOT_ABSENT, which a load brings.
struct MoeTileCount {
  uint32_t tiles;
  uint32_t resident;
  uint32_t gate_up_grid[3];
  uint32_t down_grid[3];
  uint32_t resident_gate_up_grid[3];
  uint32_t resident_down_grid[3];
  uint32_t loaded_gate_up_grid[3];
  uint32_t loaded_down_grid[3];
};

static_assert(sizeof(MoeTileCount) == 80,
              "the MoE tile count is 80 bytes on both sides");

// The tiles an expert pass runs (MoeTileCount): all of them, the resident
// experts' and shared slices', or the others; tile moe_first_tile + y runs at
// y of the pass's grid, below moe_end_tile.
#define MOE_TILES_ALL 0u
#define MOE_TILES_RESIDENT 1u
#define MOE_TILES_LOADED 2u
// 仅运行路由专家瓦片（expert < experts）或仅运行共享专家瓦片（expert >= experts），
// 用于 MXFP4(BM=64 INT8 路由) + 真 FP8(BF16 无损共享) 混合预填充通道。
#define MOE_TILES_ROUTED 3u
#define MOE_TILES_SHARED 4u
// A branch, not a select: the other ranges' tile loads do not wait for a
// load of the count.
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

// A slot-table entry (ops::BlockMoeWeights::slotTable) of an expert no slot
// holds, which only the grouping reads.
#define MOE_SLOT_ABSENT 0x80000000u

struct MoeGatherParams {
  uint32_t input_size;
  uint32_t routes_per_row;
};

static_assert(sizeof(MoeGatherParams) == 8,
              "MoE gather parameters are 8 bytes on both sides");

// The routed experts of a MoE block sit in slots, which chunks hold: the
// floor chunk, chunk 0, holds the first floor_slots slots, a store size's
// floor, and each elastic chunk after it chunk_slots slots (the last may hold
// fewer). Slot s < floor_slots is local slot s of chunk 0; any other is local
// slot e - (c - 1) * chunk_slots of chunk c = 1 + e / chunk_slots, where
// e = s - floor_slots, and slots is the block's slot table
// (ops::BlockMoeWeights). A resident block, and a store size without an
// elastic chunk, is its floor chunk alone, of floor_slots = chunk_slots = its
// slots. The expert kernels reach the chunks through a table of their GPU
// addresses (metal::AddressTable), in the constant address space: chunk c's
// MOE_EXPERT_CHUNK_ADDRESSES entries from c * MOE_EXPERT_CHUNK_ADDRESSES on
// are the gate's (z = 0), up's (z = 1) and down's (z = 2) plane0, plane1 and
// meta regions, at z * 3 + 0, 1 and 2; a format without plane1 has its meta
// region's address in plane1's entry. A region holds its chunk's slots in
// order, each the projection's rows, so local slot l starts at row l * rows
// of it; or, where a chunk keeps each slot's planes together, slots
// routed_slot_bytes apart (an expert store's, model/ExpertStore.cpp), each
// entry is its plane's place in the chunk's first slot, so local slot l's
// plane starts l * routed_slot_bytes bytes after it. A table holds at most
// MOE_EXPERT_MAX_CHUNKS chunks, which setBytes passes (4 KiB).
#define MOE_EXPERT_CHUNK_ADDRESSES 9u
#define MOE_EXPERT_MAX_CHUNKS 48u

// A GGUF expert pass of one projection (the down pass,
// moe_expert_gguf_m<rows>_down; kernels/common/moe_gguf_expert_tile.h):
// routed expert e's planes start at row local * output_size of the
// projection's regions in the chunk that holds slot slots[e] (local is the
// slot's place in it), or local * routed_slot_bytes bytes into them; the
// shared expert's slices (ids `experts` on) have a segment of their own,
// slice s's planes from tile s * output_size / QUANT_TILE_ROWS on. Formats
// are GGUF_FMT_* (metal/abi/QuantFormat.h).
struct MoeGgufExpertParams {
  uint32_t input_size;
  uint32_t output_size; // per expert
  uint32_t experts;
  uint32_t routed_format;
  uint32_t shared_format;
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles; // MOE_TILES_*
  // An up pass's SwiGLU clamp (ops::MoeShape::swigluLimit), 0 for none:
  // gguf-moe's reference runs the up pass apart; the down pass ignores it.
  float swiglu_limit;
  // The bytes from a routed expert's slot to the next one's, 0 for a
  // region's slots of the projection's rows in turn.
  uint32_t routed_slot_bytes;
};

static_assert(sizeof(MoeGgufExpertParams) == 40,
              "MoE GGUF expert parameters are 40 bytes on both sides");

// An int8 expert pass of a prefill chunk (kernels/shared/moe_int8.metal,
// ops/MoE.cpp): the grouped rows' int8 codes and scales (the dense prefill's
// rule, per row and 64 inputs, kernels/common/int8_activations.h), a row per
// route, the scales' row stride, through the af4g64 or af5g64 planes of the
// tile's expert as MoeGgufExpertParams reaches them.
struct MoeInt8ExpertParams {
  uint32_t input_size;
  uint32_t output_size; // per expert
  uint32_t experts;
  uint32_t routed_format;
  uint32_t shared_format;
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles; // MOE_TILES_*
  uint32_t routes;
  float swiglu_limit;
  uint32_t routed_slot_bytes;
};

static_assert(sizeof(MoeInt8ExpertParams) == 44,
              "MoE int8 expert parameters are 44 bytes on both sides");

// moe_gather_int8: the grouped rows' codes and scales from the chunk's
// (rows of input_size codes, scales [input_size / 64][rows]).
struct MoeGatherInt8Params {
  uint32_t input_size;
  uint32_t routes_per_row;
  uint32_t rows;          // the chunk's, its scales' row stride
  uint32_t routes;        // the grouped rows, their scales' row stride
};

static_assert(sizeof(MoeGatherInt8Params) == 16,
              "MoE int8 gather parameters are 16 bytes on both sides");

// The gate and up passes in one (moe_expert_gguf_m<rows>_gate_up[_mixed]):
// their sizes, expert count, floor and chunk slots and routed experts' slot
// bytes, as MoeGgufExpertParams holds them, and each pass's routed and shared
// formats. Gate reads projection 0 and up projection 1 of the same chunk. A
// narrow step's pass (ops::MoePlan::narrow) reads its input_rows rows in place,
// grouped row g the row of route grouped_routes[g], route / routes_per_row;
// input_rows is 0 for a pass that reads the grouped rows the gather wrote.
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
  // The up pass's SwiGLU clamp (ops::MoeShape::swigluLimit), 0 for none.
  float swiglu_limit;
  uint32_t routed_slot_bytes;
};

static_assert(sizeof(MoeGgufGateUpParams) == 56,
              "MoE GGUF gate/up parameters are 56 bytes on both sides");

// One projection (gate, up or down) of the experts a load writes into their
// slots (moe_expert_load, model/ExpertStore.cpp): rows x columns in `format`,
// job j's rows staged from wherever the job's sources name, and its plane0,
// plane1 and meta planes slot_bytes[i] bytes per slot in the regions of the
// slot's chunk (each the slot's bytes where the chunk keeps a slot's planes
// together). The rows are staged as native rows of row_bytes each, or, where
// stored_bytes[0] is not 0, as the planes an MLX affine or mxfp4 tensor stores
// them in, stored_bytes[p] bytes a row of plane p: its codes, scales and biases
// (model/GgufPreparation.hpp storedPlanes).
struct MoeExpertLoadProjection {
  uint32_t format;
  uint32_t rows;
  uint32_t columns;
  uint32_t row_bytes;
  uint32_t stored_bytes[3];
  uint32_t reserved;
  uint64_t slot_bytes[3];
};

static_assert(sizeof(MoeExpertLoadProjection) == 56,
              "MoE expert load projections are 56 bytes on both sides");

// The gate, up and down projections of one load, the slots of the floor
// chunk and of each elastic chunk, and the staged planes a job's sources
// name of each projection (1, or 3 where a projection is staged as stored
// planes): source s of job j's projection z is sources[(3 j + z) *
// source_planes + s].
struct MoeExpertLoadParams {
  struct MoeExpertLoadProjection projections[3];
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t source_planes;
  uint32_t reserved;
};

static_assert(sizeof(MoeExpertLoadParams) == 184,
              "MoE expert load parameters are 184 bytes on both sides");

// The threads of a moe_expert_load threadgroup, and the 32-wide K groups of a
// row it repacks: its QUANT_TILE_ROWS rows' pairs of a span of
// MOE_EXPERT_LOAD_SPAN groups, the threads of a row taking every
// (MOE_EXPERT_LOAD_THREADS / QUANT_TILE_ROWS)-th.
#define MOE_EXPERT_LOAD_THREADS 256u
#define MOE_EXPERT_LOAD_SPAN 32u

struct MoeCombineParams {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t routes_per_row;
};

static_assert(sizeof(MoeCombineParams) == 12,
              "MoE combine parameters are 12 bytes on both sides");

// A verify step's combine with the short convolution of its rows
// (moe_combine_convolution, ops::MoeCombineConvolution): the combine's, and
// the convolution's of static taps (heads 0) along the lanes' trees (tree 1)
// onto an fp32 residual (residual 1, SHORT_CONVOLUTION_OUTPUT_ROUNDED_SUM),
// its sequences the step's lanes. A threadgroup runs a lane's rows, at most
// MOE_COMBINE_CONVOLUTION_ROWS (a verify block's), of
// MOE_COMBINE_CONVOLUTION_CHANNELS channels, a thread a row's channel: the
// rows its convolution taps are the lane's own, which it combined, or its
// state's.
#define MOE_COMBINE_CONVOLUTION_ROWS 32u
#define MOE_COMBINE_CONVOLUTION_CHANNELS 32u
struct MoeCombineConvolutionParams {
  struct MoeCombineParams combine;
  struct ShortConvolutionParams convolution;
};

static_assert(sizeof(MoeCombineConvolutionParams) == 116,
              "MoE combine convolution parameters are 116 bytes on both sides");
