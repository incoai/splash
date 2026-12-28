#pragma once

// GGUF projection parameters and tile geometry shared by host dispatch code and Metal kernels.
#include "metal/abi/QuantFormat.h"

// A group is 32 inputs, a span 64.
// A plane tile is QUANT_TILE_ROWS rows of weights, a column tile one threadgroup's GGUF_TILE_COLUMNS output columns.
#define GGUF_TILE_COLUMNS 64u
// The rows an Apple10 or Apple11 matmul computes at once.
#define GGUF_FRAGMENT_ROWS 16u
// A decode tile holds at most GGUF_ROW_GROUP_ROWS rows; a plan of more runs row groups of one height (grid.z). The
// staged tiles' simdgroups stage GGUF_STAGED_COLUMNS columns of GGUF_STAGED_STEP inputs at a time.
#define GGUF_ROW_GROUP_ROWS 64u
#define GGUF_STAGED_COLUMNS 32u
#define GGUF_STAGED_STEP 32u
#define GGUF_STAGED_THREADS (GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS * 32u)
// The most rows by GGUF_STAGED_COLUMNS columns whose sums and operands a simdgroup's registers hold.
#define GGUF_FRAGMENT_SIMDGROUP_ROWS 40u
inline constexpr uint32_t gguf_fragment_simdgroups(uint32_t rows) {
  return (rows + GGUF_FRAGMENT_SIMDGROUP_ROWS - 1u) / GGUF_FRAGMENT_SIMDGROUP_ROWS;
}
// Function constants of the GGUF projection pipelines, by index.
// The formats, or oQh codes, a pipeline decodes: ascending, each once, the last repeated.
#define GGUF_CONSTANT_FORMAT0 0
#define GGUF_CONSTANT_FORMAT1 1
#define GGUF_CONSTANT_FORMAT2 2
// The row groups of an int8 rotation's rows and of the int8 fused tile.
#define GGUF_CONSTANT_INT8_ROW_GROUPS 3
// What a one-tensor decode dispatch stores of its sums, one of GGUF_DECODE_*.
#define GGUF_CONSTANT_DECODE_EPILOGUE 4
// bf16 of the sum, of the sum plus the residual, of its bf16 value times silu(gate); the sum in fp32; or bf16 of
// relu(16 tanh(sum / 16))^2.
#define GGUF_DECODE_PLAIN 0u
#define GGUF_DECODE_RESIDUAL 1u
#define GGUF_DECODE_UP_WITH_GATE 2u
#define GGUF_DECODE_FLOAT32 3u
#define GGUF_DECODE_CLAMPED_SQUARE 4u
#define GGUF_DECODE_HYPER_MIX 5u
#define GGUF_DECODE_HYPER_LOW_TABLE 6u
// What the hyper-connection mix's register tile does besides (GgufDecodeParams::flags): writes the next plan's table,
// and scales the streams' rows, which the low step left unscaled.
#define GGUF_MIX_TABLE 1u
#define GGUF_MIX_SCALES 2u
// The hyper-connection mix's register tile: a stream's columns a threadgroup, in two simdgroups a stream.
#define GGUF_REGISTER_MIX_COLUMNS 32u
#define GGUF_REGISTER_MIX_THREADS 256u
// Whether the int8 prefill tile of looked-up codes loads the next 32 inputs' activations beside its products.
#define GGUF_CONSTANT_PREFILL_INT8_AHEAD 5
// The simdgroups that share a tile, each a part of its inputs, or two its gate and its up, and whether a last tile of
// one fragment computes that alone.
#define GGUF_CONSTANT_PREFILL_INT8_PARTS 6
#define GGUF_CONSTANT_PREFILL_INT8_PAIR 7
#define GGUF_CONSTANT_PREFILL_INT8_HALVES 8
// Whether a staged tile splits K, as the code that adds partials slows a tile that does not, and a fragment tile's rows.
#define GGUF_CONSTANT_STAGED_SPLIT 9
#define GGUF_CONSTANT_STAGED_ROWS 10
// One simdgroup staging the same GGUF_STAGED_COLUMNS columns of both tensors of a gate/up pair.
#define GGUF_GATE_UP_THREADS 32u
// Rows of a bf16 prefill row group: the first `whole_groups` groups have GGUF_PREFILL_GROUP_ROWS, the rest are short.
#define GGUF_PREFILL_GROUP_ROWS 48u
#define GGUF_PREFILL_SHORT_ROWS 32u
static_assert(GGUF_PREFILL_GROUP_ROWS == 3u * GGUF_FRAGMENT_ROWS && GGUF_PREFILL_SHORT_ROWS == 2u * GGUF_FRAGMENT_ROWS,
              "gguf_prefill_most_whole_groups takes whole groups of three fragments and short ones of two");
// The groups that hold `rows` rows, and the first row of one.
inline constexpr uint32_t gguf_prefill_groups(uint32_t rows, uint32_t whole_groups) {
  const uint32_t whole_rows = whole_groups * GGUF_PREFILL_GROUP_ROWS;
  return whole_groups +
         (rows > whole_rows ? (rows - whole_rows + GGUF_PREFILL_SHORT_ROWS - 1u) / GGUF_PREFILL_SHORT_ROWS : 0u);
}
inline constexpr uint32_t gguf_prefill_group_row(uint32_t group, uint32_t whole_groups) {
  return group < whole_groups ? group * GGUF_PREFILL_GROUP_ROWS
                              : whole_groups * GGUF_PREFILL_GROUP_ROWS +
                                    (group - whole_groups) * GGUF_PREFILL_SHORT_ROWS;
}
// The whole groups of the fewest groups that compute no padding fragment. At most 16 rows take one short group.
inline constexpr uint32_t gguf_prefill_most_whole_groups(uint32_t rows) {
  const uint32_t fragments = rows > GGUF_FRAGMENT_ROWS ? (rows + GGUF_FRAGMENT_ROWS - 1u) / GGUF_FRAGMENT_ROWS : 2u,
                 short_groups = (3u - fragments % 3u) % 3u;
  return (fragments - 2u * short_groups) / 3u;
}
// Shared-stage prefill tile: simdgroups of 32 rows around one stage of GGUF_TILE_COLUMNS columns.
#define GGUF_PREFILL_SHARED_SIMDGROUP_ROWS 32u
#define GGUF_PREFILL_SHARED_SIMDGROUPS 4u
#define GGUF_PREFILL_SHARED_STEP 64u
#define GGUF_PREFILL_SHARED_ROWS (GGUF_PREFILL_SHARED_SIMDGROUP_ROWS * GGUF_PREFILL_SHARED_SIMDGROUPS)
#define GGUF_PREFILL_SHARED_THREADS (GGUF_PREFILL_SHARED_SIMDGROUPS * 32u)
// Apple9 register tile: four simdgroups of GGUF_REGISTER_COLUMNS columns.
#define GGUF_REGISTER_COLUMNS 16u
#define GGUF_REGISTER_THREADS (GGUF_TILE_COLUMNS / GGUF_REGISTER_COLUMNS * 32u)
// Column tile: a GEMV of at most GGUF_COLUMN_ROWS live rows, one column a lane.
// GGUF_COLUMN_SPLITS simdgroups each sum their part of K.
#define GGUF_COLUMN_ROWS 2u
#define GGUF_COLUMN_COLUMNS 32u
#define GGUF_COLUMN_SPLITS 8u
#define GGUF_COLUMN_THREADS (GGUF_COLUMN_SPLITS * 32u)
// Also embedded in the matrix tile's and the prefill mix's parameters, where `rows` can be any number.
struct GgufColumnParams {
  uint32_t rows;        // live rows, 1 to GGUF_COLUMN_ROWS on the column tile
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column of the tensor
  uint32_t format;      // the tensor's GGUF_FMT_*, a one-pass gate/up's both tensors'
  uint32_t splits;      // K partitions (grid.y); 1 = no cross-threadgroup reduction
};
static_assert(sizeof(GgufColumnParams) == 24, "GGUF column parameters are 24 bytes on both sides");
struct GgufColumnFusedParams {
  uint32_t rows;        // live rows
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment; 0 past the last
  uint32_t fmt[3];      // GGUF_FMT_* per segment
  uint32_t offset[3];   // first destination column per segment
  uint32_t splits;      // K partitions of every segment
};
static_assert(sizeof(GgufColumnFusedParams) == 52, "GGUF column fused parameters are 52 bytes on both sides");
// `walk` is the row groups a block of the matrix tile's walk holds, 0 for all of them.
struct GgufMatrixParams {
  GgufColumnParams column;
  uint32_t walk;
};
static_assert(sizeof(GgufMatrixParams) == 28, "GGUF matrix parameters are 28 bytes on both sides");
struct GgufMatrixFusedParams {
  GgufColumnFusedParams column;
  uint32_t walk;
};
static_assert(sizeof(GgufMatrixFusedParams) == 56, "GGUF matrix fused parameters are 56 bytes on both sides");
// A split head's ranked read (ops::Linear::addRankedHead). Logits compare by their logit_key.
#define GGUF_RANKED_TOKENS 64u
struct GgufRankedRow {
  uint32_t floor;                     // no greater than the key of the row's `most`-th greatest logit
  float norm;                         // of the input row
  uint32_t best[GGUF_RANKED_TOKENS];  // the greatest logits of `most` column tiles
};
struct GgufRankedParams {
  GgufColumnParams column;
  uint32_t most;    // the ranks a row needs, 1 to GGUF_RANKED_TOKENS
  uint32_t tokens;  // the leading columns that count
};
static_assert(sizeof(GgufRankedParams) == 32, "GGUF ranked parameters are 32 bytes on both sides");

// Table16 layout, per tile of GGUF_TABLE16_ROWS rows of `width` inputs (the last padded): the X^T table in bfloat,
// then fp32 chain seeds [width / 16][8 rows] and sums [width / 32][8 rows].
#define GGUF_TABLE16_ROWS 8u
#define GGUF_TABLE16_SPAN_INPUTS 64u
#define GGUF_TABLE16_SPAN_VALUES 512u
#define GGUF_TABLE16_SPAN_SEEDS 32u
#define GGUF_TABLE16_SPAN_SUMS 16u
inline constexpr uint64_t table16_sums32_offset(uint32_t width) { return uint64_t(width) / 16 * 8; }
inline constexpr uint64_t table16_sums_per_tile(uint32_t width) {
  return table16_sums32_offset(width) + uint64_t(width) / 32 * 8;
}

// Up to three column segments of the kernel's format in one dispatch, tiles in segment order.
struct GgufPrefillSegmentsParams {
  uint32_t input_size;  // K
  uint32_t rows;        // rows of the chunk
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment; 0 past the last
  uint32_t offset[3];   // first destination column per segment
};
static_assert(sizeof(GgufPrefillSegmentsParams) == 36, "GGUF segmented prefill parameters are 36 bytes on both sides");
struct GgufPrefillParams {
  GgufPrefillSegmentsParams segments;
  uint32_t whole_groups;
  uint32_t walk;              // row groups side by side beside a column tile
  uint32_t plane_input_size;  // inputs a row of the planes holds: K, or more for a view of leading inputs
};
static_assert(sizeof(GgufPrefillParams) == 48, "GGUF prefill parameters are 48 bytes on both sides");
struct GgufPrefillFusedParams {
  uint32_t input_size;
  uint32_t rows;
  uint32_t out_stride;
  uint32_t cols[3];
  uint32_t fmt[3];
  uint32_t offset[3];
  uint32_t whole_groups;
  uint32_t walk;
};
static_assert(sizeof(GgufPrefillFusedParams) == 56, "GGUF fused prefill parameters are 56 bytes on both sides");
struct GgufPrefillMixParams {
  GgufColumnParams column;
  uint32_t whole_groups;
  uint32_t walk;
};
static_assert(sizeof(GgufPrefillMixParams) == 32, "GGUF prefill mix parameters are 32 bytes on both sides");

// Int8 prefill tile. A simdgroup's tile is GGUF_PREFILL_INT8_ROWS rows by 32 columns; weight codes multiply in int8,
// and each group's affine correction is folded in fp32.
#define GGUF_PREFILL_INT8_GROUP 64u
#define GGUF_PREFILL_INT8_SIMDGROUPS (GGUF_TILE_COLUMNS / 32u)
#define GGUF_PREFILL_INT8_ROWS 32u
#define GGUF_PREFILL_INT8_THREADS (GGUF_PREFILL_INT8_SIMDGROUPS * 32u)
// The width of a dispatch grid of more than one row, which the threadgroups' indices fill row by row.
#define GGUF_PREFILL_INT8_GRID 16u
// The quantize kernels' threadgroup: this many simdgroups, each a pair of groups over this many rows, or by row tiles
// 1,024 inputs of every eighth row of a tile.
#define GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS 8u
#define GGUF_PREFILL_INT8_QUANTIZE_ROWS 4u
// The most row tiles a threadgroup looks codes up for, and the inputs it looks up at a time.
#define GGUF_PREFILL_INT8_STAGE_TILES 8u
#define GGUF_PREFILL_INT8_STAGE_INPUTS 256u
// The most row tiles a threadgroup of the byte formats stacks, on both columns of a column tile.
#define GGUF_PREFILL_INT8_BYTE_TILES 4u
// The most simdgroups that share a tile.
#define GGUF_PREFILL_INT8_PARTS 4u
struct GgufPrefillInt8QuantizeParams {
  uint32_t input_size;    // K
  uint32_t rows;          // rows of the chunk
  uint32_t storage_rows;  // rows the codes and scales hold, whole 32 by row tiles
  uint32_t scale_inputs;  // inputs a scale covers by row tiles; Int8Rows has one for 64
};
static_assert(sizeof(GgufPrefillInt8QuantizeParams) == 16,
              "int8 prefill quantize parameters are 16 bytes on both sides");
struct GgufPrefillInt8Params {
  GgufPrefillSegmentsParams segments;
  uint32_t storage_rows;      // rows the codes and scales hold, whole 32 by row tiles
  uint32_t plane_input_size;  // inputs a row of the planes holds: K, or more for a view of leading inputs
  uint32_t walk;              // row tiles down a column before the next, at least a stack
  uint32_t stack;             // row tiles a threadgroup holds
};
static_assert(sizeof(GgufPrefillInt8Params) == 52, "int8 prefill parameters are 52 bytes on both sides");
// Int8 activations of `storage` rows: codes [storage][K] in the table, and in the sums buffer a float2
// [K / 64][storage]: each group's scale, and that scale times the sum of its codes.
inline constexpr uint64_t gguf_prefill_int8_table_bytes(uint32_t k, uint64_t storage) {
  return uint64_t(k) * storage;
}
inline constexpr uint64_t gguf_prefill_int8_scale_bytes(uint32_t k, uint64_t storage) {
  return uint64_t(k / GGUF_PREFILL_INT8_GROUP) * storage * 8u;
}
// By row, float2 [storage][K / 64], then what mins multiply: bf16 [storage][4 * this], scale times sum of 32 codes.
inline constexpr uint32_t gguf_prefill_int8_row_terms(uint32_t k) { return (k + 127) / 128; }
// The byte of input k within its row's 64-input group: inputs j and 16 + j of each 32-group lie side by side,
// the order in which the int8 tiles take the planes' chunk slots.
inline constexpr uint32_t gguf_int8_rows_position(uint32_t k) {
  return (k & 32u) + 2u * (k & 15u) + ((k >> 4) & 1u);
}
// The same by row tiles, of `groups` groups of 32 inputs with a scale each, in the order a product's lanes take them.
// Where a scale covers 64 inputs, the second of their two groups holds that scale times the sum of the 64 codes.
#define GGUF_PREFILL_INT8_TILES_GROUP 32u
inline constexpr uint64_t gguf_int8_tiles_scale(uint32_t groups, uint32_t m, uint32_t h) {
  return ((uint64_t(m / GGUF_PREFILL_INT8_ROWS) * groups + h) * 8 + m % 8) * 4 + m % GGUF_PREFILL_INT8_ROWS / 8;
}
inline constexpr uint64_t gguf_int8_tiles_codes(uint32_t groups, uint32_t m, uint32_t k) {
  return (((uint64_t(m / GGUF_PREFILL_INT8_ROWS) * groups + k / 32) * 8 + m % 8) * 4 + k / 4 % 4) * 32 +
         k / 16 % 2 * 16 + m % GGUF_PREFILL_INT8_ROWS / 8 * 4 + k % 4;
}
// The same words with a row's side by side: the byte of input k in its row.
inline constexpr uint32_t gguf_int8_row_words(uint32_t k) { return k / 32 * 32 + k / 4 % 4 * 8 + k / 16 % 2 * 4 + k % 4; }
// After the scales come what weights' mins multiply: half a value per scale, the scale times its codes' sum.
// Then one float per 512 inputs and row: the largest scale among them.
#define GGUF_PREFILL_INT8_TERMS 16u
inline constexpr uint32_t gguf_int8_tiles_units(uint32_t k) { return (k + 511) / 512; }
static_assert(GGUF_PREFILL_INT8_TERMS * GGUF_PREFILL_INT8_TILES_GROUP == 512, "a product of terms takes one unit");
inline constexpr uint64_t gguf_int8_tiles_units_offset(uint32_t k, uint64_t storage) {
  return gguf_prefill_int8_scale_bytes(k, storage) / 2 * 3;
}
inline constexpr uint64_t gguf_int8_tiles_sums_bytes(uint32_t k, uint64_t storage) {
  return gguf_int8_tiles_units_offset(k, storage) + gguf_int8_tiles_units(k) * storage * 4;
}

// One tensor per dispatch: grid.x its column tiles, grid.y K partitions, grid.z row groups.
struct GgufDecodeParams {
  uint32_t input_size;  // K
  uint32_t splits;      // K partitions; 1 = no cross-threadgroup reduction
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column of the tensor
  uint32_t flags;       // the hyper-connection mix (_u): GGUF_MIX_*; its scaling low step (_n): 1 = the mix injects
};
static_assert(sizeof(GgufDecodeParams) == 20, "GGUF decode parameters are 20 bytes on both sides");

// Up to three column segments of any formats in one dispatch, tiles in segment order.
struct GgufDecodeFusedParams {
  uint32_t input_size;  // K
  uint32_t splits;      // K partitions of every segment
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment; 0 past the last
  uint32_t fmt[3];      // GGUF_FMT_* per segment
  uint32_t offset[3];   // first destination column per segment
};
static_assert(sizeof(GgufDecodeFusedParams) == 48, "GGUF fused decode parameters are 48 bytes on both sides");

struct GgufEmbedParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t hidden;
};
static_assert(sizeof(GgufEmbedParams) == 12, "GGUF embedding parameters are 12 bytes on both sides");

// Weights stored for rotated inputs multiply H (D x): H the normalized Walsh-Hadamard transform of each block,
// D int8 signs of +1 or -1. An embedding row stored rotated gathers as D (H r).
#define GGUF_ROTATION_BLOCK 1024u
#define GGUF_ROTATION_THREADS 256u
struct GgufRotationParams {
  uint32_t width; // a multiple of GGUF_ROTATION_BLOCK
};
static_assert(sizeof(GgufRotationParams) == 4, "GGUF rotation parameters are 4 bytes on both sides");

// fp32 projections of float tensors, up to GGUF_FLOAT_PROJECTIONS of one input in one dispatch:
// out_p[r][out_offset[p] + n] = sum_k x[r][k] * W_p[n][k], W_p [output_size[p]][input_size] as stored.
#define GGUF_FLOAT_PROJECTIONS 2u
// The simdgroup tile: each simdgroup sums one of GGUF_FLOAT_SPLITS parts of K. The FEW form is for few rows.
#define GGUF_FLOAT_COLUMNS 8u
#define GGUF_FLOAT_ROWS 32u
#define GGUF_FLOAT_SPLITS 8u
#define GGUF_FLOAT_THREADS (GGUF_FLOAT_SPLITS * 32u)
#define GGUF_FLOAT_FEW_ROWS 8u
#define GGUF_FLOAT_FEW_SPLITS 32u
// The neural accelerator's tile, GGUF_FLOAT_NA_STEP inputs at a time: a simdgroup computes one fragment's rows, with
// BF16 weights two fragments', in half the threads.
#define GGUF_FLOAT_NA_COLUMNS 32u
#define GGUF_FLOAT_NA_SIMDGROUPS 4u
#define GGUF_FLOAT_NA_ROWS (GGUF_FLOAT_NA_SIMDGROUPS * GGUF_FRAGMENT_ROWS)
#define GGUF_FLOAT_NA_STEP 32u
#define GGUF_FLOAT_NA_THREADS (GGUF_FLOAT_NA_SIMDGROUPS * 32u)
#define GGUF_FLOAT_NA_BF16_THREADS (GGUF_FLOAT_NA_THREADS / 2u)
struct GgufFloatParams {
  uint32_t rows;
  uint32_t input_size;                          // K, a multiple of 8
  uint32_t output_size[GGUF_FLOAT_PROJECTIONS]; // N, a multiple of 8; 0 past the last projection
  uint32_t out_stride[GGUF_FLOAT_PROJECTIONS];  // columns of a destination row
  uint32_t out_offset[GGUF_FLOAT_PROJECTIONS];  // first destination column
  uint32_t rows_first;                          // 1: the grid is (row tiles, column tiles); 0: the other way round
};
static_assert(sizeof(GgufFloatParams) == 36, "GGUF float parameters are 36 bytes on both sides");

// Int8 storage of a rotated input: int8 rows [rows][width], then fp32 scales [rows][width / GGUF_ROTATION_BLOCK].
// Input k of row r is int8 * scale[r][k / GGUF_ROTATION_BLOCK].
struct GgufRotationInt8Params {
  uint32_t width;  // K, the row stride of the input and of the int8 rows
  uint32_t rows;   // rows of int8 storage (the tile's height): the scales start at byte rows * K
};
static_assert(sizeof(GgufRotationInt8Params) == 8, "GGUF int8 rotation parameters are 8 bytes on both sides");
inline constexpr uint64_t gguf_rotation_int8_bytes(uint32_t width, uint64_t rows) {
  return uint64_t(width) * rows + uint64_t(width / GGUF_ROTATION_BLOCK) * rows * 4u;
}
// Where input t of a group of 32 is staged: byte 16 w + 4 e + k holds code e of byte k of chunk word w,
// which is input 16 (k & 1) + 4 (2 w + (k >> 1)) + e.
inline constexpr uint32_t gguf_decode_int8_position(uint32_t t) {
  return 16u * (((t & 15u) >> 2) >> 1) + 4u * (t & 3u) + ((t >> 4) | ((((t & 15u) >> 2) & 1u) << 1));
}
