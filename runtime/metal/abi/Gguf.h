#pragma once

// GGUF quantized projection parameters and tile geometry shared by host
// dispatch code and Metal kernels: the staged tiles of
// kernels/shared/gguf_linear.metal and kernels/shared/moe_gguf.metal, the
// Apple9 register tile of kernels/decode/linear_gguf_sgmatrix.metal, and the
// int8 prefill tile of kernels/prefill/gguf_prefill_int8.metal.
#include "metal/abi/QuantFormat.h"

// Vocabulary: a group is 32 inputs (the image's quantization unit), a span 64
// (Table16's); a plane tile is QUANT_TILE_ROWS rows of the weight image, a
// column tile the GGUF_TILE_COLUMNS output columns of one threadgroup (grid.x
// counts column tiles), and an expert tile the grouped rows of one MoE expert.
// The int8 prefill tile's activation group is the MLX weight group of 64
// inputs, two Q8_0 groups (GGUF_PREFILL_INT8_GROUP).
#define GGUF_TILE_COLUMNS 64u
// The rows of a fragment, which Apple10's and Apple11's matmuls compute at
// once (kernels/common/matmul_lanes.h lays out a fragment's lanes): a matrix
// tile's matmuls are a fragment each and its rows whole fragments
// (ops::matrixStorageRows, ops::trellisStorageRows), the int8 prefill tile's
// two, a staged prefill row group's three or two.
#define GGUF_FRAGMENT_ROWS 16u
// Decode tile of the staged kernels, which runs plans of up to
// GGUF_STAGED_ROWS rows, a decode step's or a prompt chunk's alike, and
// Apple9's of up to GGUF_FINE_STAGED_ROWS: two simdgroups, each staging its own
// GGUF_STAGED_COLUMNS columns GGUF_STAGED_STEP inputs at a time over 8, 16, 32,
// 48 or 64 rows (GGUF_ROW_GROUP_ROWS), on Apple9 whole 8 up to 56; a plan of
// more rows runs row groups of one height in one dispatch, grid.z
// (ops::stagedRowGroups).
#define GGUF_ROW_GROUP_ROWS 64u
#define GGUF_STAGED_ROWS (2u * GGUF_ROW_GROUP_ROWS)
#define GGUF_FINE_STAGED_ROWS 192u
#define GGUF_STAGED_COLUMNS 32u
#define GGUF_STAGED_STEP 32u
#define GGUF_STAGED_THREADS (GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS * 32u)
// The uint function constants of the GGUF projection pipelines, by index, which
// the host sets by these names (metal::CommandGraph::specialize):
// - GGUF_CONSTANT_FORMAT0-2: the formats a pipeline decodes of its dispatch's
//   segments (kernels/common/gguf_segments.h fused_formats), or the oQh codes
//   (metal/abi/Trellis.h) of a trellis one (trellis_codes): each once,
//   ascending, the last repeated past them;
// - GGUF_CONSTANT_INT8_ROW_GROUPS: the row groups of an int8 rotation's rows
//   and of the int8 fused tile's (ops::int8RowGroups);
// - GGUF_CONSTANT_DECODE_EPILOGUE: what a decode dispatch of one tensor stores
//   of its sums, one of GGUF_DECODE_* below.
#define GGUF_CONSTANT_FORMAT0 0
#define GGUF_CONSTANT_FORMAT1 1
#define GGUF_CONSTANT_FORMAT2 2
#define GGUF_CONSTANT_INT8_ROW_GROUPS 3
#define GGUF_CONSTANT_DECODE_EPILOGUE 4
// What a staged or register decode dispatch of one tensor stores of its sums
// (GGUF_CONSTANT_DECODE_EPILOGUE of its pipeline: gguf_decode_<format>_m<rows>,
// gguf_decode_sg_<format>_l<lanes>): bf16 of the sum, of the sum plus the
// residual, or of its bf16 value times silu of the gate, or the sum itself in
// fp32 rows (the logits). The function holds all four, which a function each
// would repeat the tile for: 29 KB a format and height of the staged tile,
// 12 KB a format and lane count of the register tile.
#define GGUF_DECODE_PLAIN 0u
#define GGUF_DECODE_RESIDUAL 1u
#define GGUF_DECODE_UP_WITH_GATE 2u
#define GGUF_DECODE_FLOAT32 3u
// Decode tile of a PQ2_0 gate/up pair in one pass
// (LinearConfig::oneGateUpPass): one simdgroup staging the same
// GGUF_STAGED_COLUMNS columns of both tensors.
#define GGUF_GATE_UP_THREADS 32u
// Prefill tile of the staged kernels: the decode tile's threadgroup, two
// simdgroups each staging its own GGUF_STAGED_COLUMNS columns, over one of the
// plan's row groups: the first `whole_groups` of GGUF_PREFILL_GROUP_ROWS rows,
// the rest of GGUF_PREFILL_SHORT_ROWS (ops::prefillWholeGroups), three and two
// fragments (GGUF_FRAGMENT_ROWS).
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
// The whole groups of the fewest groups that compute no 16-row fragment `rows`
// do not reach into: all but the last one or two where the rows' fragments are
// no multiple of three. A plan of at most 16 rows computes one short group.
inline constexpr uint32_t gguf_prefill_most_whole_groups(uint32_t rows) {
  const uint32_t fragments = rows > GGUF_FRAGMENT_ROWS ? (rows + GGUF_FRAGMENT_ROWS - 1u) / GGUF_FRAGMENT_ROWS : 2u,
                 short_groups = (3u - fragments % 3u) % 3u;
  return (fragments - 2u * short_groups) / 3u;
}
// The same tile for weights of 8 bits and more that its row groups would read
// faster than the memory delivers them (ops::prefillSharesStage):
// GGUF_PREFILL_SHARED_SIMDGROUPS simdgroups of 32 rows around one stage of
// GGUF_PREFILL_SHARED_STEP inputs of GGUF_TILE_COLUMNS columns, which all their
// threads fill, over whole tiles of GGUF_PREFILL_SHARED_ROWS rows.
#define GGUF_PREFILL_SHARED_SIMDGROUP_ROWS 32u
#define GGUF_PREFILL_SHARED_SIMDGROUPS 4u
#define GGUF_PREFILL_SHARED_STEP 64u
#define GGUF_PREFILL_SHARED_ROWS (GGUF_PREFILL_SHARED_SIMDGROUP_ROWS * GGUF_PREFILL_SHARED_SIMDGROUPS)
#define GGUF_PREFILL_SHARED_THREADS (GGUF_PREFILL_SHARED_SIMDGROUPS * 32u)
// Apple9 register tile: four simdgroups of GGUF_REGISTER_COLUMNS columns.
#define GGUF_REGISTER_COLUMNS 16u
#define GGUF_REGISTER_THREADS (GGUF_TILE_COLUMNS / GGUF_REGISTER_COLUMNS * 32u)
// Column tile (kernels/common/gguf_column_tile.h): a GEMV of at most
// GGUF_COLUMN_ROWS live rows in registers, which the MoE expert tiles run for
// an expert's only tile of that many rows and ops::Linear for a decode step of
// that many live rows (kernels/decode/linear_gguf_column.metal):
// GGUF_COLUMN_SPLITS simdgroups of GGUF_COLUMN_COLUMNS columns, one a lane,
// each summing its part of K.
#define GGUF_COLUMN_ROWS 2u
#define GGUF_COLUMN_COLUMNS 32u
#define GGUF_COLUMN_SPLITS 8u
#define GGUF_COLUMN_THREADS (GGUF_COLUMN_SPLITS * 32u)
// The matrix tile's parameters and the prefill tile's mix (GgufMatrixParams,
// GgufPrefillMixParams) hold these, `rows` the plan's live rows, any number.
struct GgufColumnParams {
  uint32_t rows;        // live rows, 1 to GGUF_COLUMN_ROWS on the column tile
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column of the tensor
  uint32_t format;      // the tensor's GGUF_FMT_*, a one-pass gate/up's both tensors'
  uint32_t splits;      // K partitions (grid.y); 1 = no cross-threadgroup reduction
};
static_assert(sizeof(GgufColumnParams) == 24, "GGUF column parameters are 24 bytes on both sides");
// A fused projection's segments on the column tile (gguf_column_fused), as
// GgufDecodeFusedParams's on the staged tile.
struct GgufColumnFusedParams {
  uint32_t rows;        // live rows, as GgufColumnParams'
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment; 0 past the last
  uint32_t fmt[3];      // GGUF_FMT_* per segment
  uint32_t offset[3];   // first destination column per segment
  uint32_t splits;      // K partitions of every segment
};
static_assert(sizeof(GgufColumnFusedParams) == 52, "GGUF column fused parameters are 52 bytes on both sides");
// The matrix tile's (gguf_matrix_*, gguf_matrix_fused_*): the column tile's of
// its rows, and the row groups a block of its walk holds (gguf_matrix::walk),
// 0 all of them.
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

// The register tile's activations, Table16 (kernels/common/gguf_sgmatrix.h):
// per eight-row tile of `width` inputs, the X^T table of width * 8 bfloat,
// then the fp32 chain seeds [width / 16][8 rows] and sums [width / 32][8
// rows]. Each 64-input span holds these values, seeds and sums per tile.
// A table tile holds GGUF_TABLE16_ROWS rows, the rows the register tile
// computes together; a plan's rows fill whole tiles, the last padded.
#define GGUF_TABLE16_ROWS 8u
#define GGUF_TABLE16_SPAN_INPUTS 64u
#define GGUF_TABLE16_SPAN_VALUES 512u
#define GGUF_TABLE16_SPAN_SEEDS 32u
#define GGUF_TABLE16_SPAN_SUMS 16u
inline constexpr uint64_t table16_sums32_offset(uint32_t width) { return uint64_t(width) / 16 * 8; }
inline constexpr uint64_t table16_sums_per_tile(uint32_t width) {
  return table16_sums32_offset(width) + uint64_t(width) / 32 * 8;
}

// The prefill kernels (gguf_prefill_<format>_<e>) and the int8 ones (GgufPrefillInt8Params) take up to three column
// segments of the kernel's format in one dispatch, tiles in segment order, as a fused decode dispatch takes them; a
// single tensor is one segment.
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
  uint32_t walk;              // row groups side by side beside a column tile (ops::prefillWalk)
  uint32_t plane_input_size;  // inputs a row of the planes holds (Projection::leadingInputs), K for none
};
static_assert(sizeof(GgufPrefillParams) == 48, "GGUF prefill parameters are 48 bytes on both sides");
// A fused projection's segments of several formats on the prefill tile
// (gguf_prefill_fused), as GgufDecodeFusedParams hold them.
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
// A hyper-connection mix's up projection on the prefill tile (gguf_prefill_u).
struct GgufPrefillMixParams {
  GgufColumnParams column;
  uint32_t whole_groups;
  uint32_t walk;
};
static_assert(sizeof(GgufPrefillMixParams) == 32, "GGUF prefill mix parameters are 32 bytes on both sides");

// Int8 prefill tile (kernels/prefill/gguf_prefill_int8.metal), MLX affine
// weights in groups of 64 and Q8_0: gguf_prefill_int8_quantize writes a
// chunk's rows as int8 activations (gguf_int8_rows_position);
// gguf_prefill_int8_<format>_<a|r|g> multiplies their codes by the weight codes
// in int8 and folds each group's affine correction (each Q8_0 32-group's d) in
// fp32. A simdgroup's tile is GGUF_PREFILL_INT8_ROWS rows by 32 columns,
// GGUF_PREFILL_INT8_SIMDGROUPS of them a column tile, for every format: af5g64
// on 64-row tiles lost to the bf16 tile at 65-96 rows (0.95x, 16-core M5 Pro,
// measured).
#define GGUF_PREFILL_INT8_GROUP 64u
#define GGUF_PREFILL_INT8_SIMDGROUPS (GGUF_TILE_COLUMNS / 32u)
#define GGUF_PREFILL_INT8_ROWS 32u
#define GGUF_PREFILL_INT8_THREADS (GGUF_PREFILL_INT8_SIMDGROUPS * 32u)
// The dispatch grid's width: its threadgroups in order of their index.
#define GGUF_PREFILL_INT8_GRID 16u
// gguf_prefill_int8_quantize: a simdgroup per pair of groups, this many per
// threadgroup, over this many rows; grid (blocks of pairs, blocks of rows).
#define GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS 8u
#define GGUF_PREFILL_INT8_QUANTIZE_ROWS 4u
struct GgufPrefillInt8QuantizeParams {
  uint32_t input_size;    // K
  uint32_t rows;          // rows of the chunk
  uint32_t storage_rows;  // row stride of the scales
};
static_assert(sizeof(GgufPrefillInt8QuantizeParams) == 12,
              "int8 prefill quantize parameters are 12 bytes on both sides");
// gguf_prefill_int8_<format>_<e>: up to three segments of the kernel's
// format in one dispatch, as the plain prefill kernels take them, at every
// epilogue; grid (GGUF_PREFILL_INT8_GRID, ceil(threadgroups / it)), each
// segment's threadgroups in turn, `walk` row tiles down a column before the
// next column, so that a column's weights stream once for all of them while
// their activations stay cached: walking every column of a row tile first
// re-streamed the weights per row tile, which left the M6's 2048-row af5g64
// down projection (K 17408) at 0.95x the bf16 tile.
struct GgufPrefillInt8Params {
  GgufPrefillSegmentsParams segments;
  uint32_t storage_rows;      // row stride of the scales
  uint32_t plane_input_size;  // inputs a row of the planes holds (Projection::leadingInputs), K for none
  uint32_t walk;              // row tiles down a column before the next, at least a stack (ops::int8PrefillWalk)
  uint32_t stack;             // row tiles a threadgroup holds (ops::int8PrefillStack)
};
static_assert(sizeof(GgufPrefillInt8Params) == 52, "int8 prefill parameters are 52 bytes on both sides");
// The int8 activations of `storage` rows of K inputs (ops::LinearInput::Int8),
// which Int8Rows writes (kernels/common/int8_activations.h): the codes
// [storage][K] in the table, a byte an input, and in the sums buffer float2
// [K / 64][storage], each 64-input group's scale and its scale times the sum
// of its codes.
inline constexpr uint64_t gguf_prefill_int8_table_bytes(uint32_t k, uint64_t storage) {
  return uint64_t(k) * storage;
}
inline constexpr uint64_t gguf_prefill_int8_scale_bytes(uint32_t k, uint64_t storage) {
  return uint64_t(k / GGUF_PREFILL_INT8_GROUP) * storage * 8u;
}
// The byte, within its row's 64-input group, of the code of the group's input
// k: each 32-group holds its inputs j and 16 + j side by side, the order in
// which the int8 tiles' fragment steps take the planes' chunk slots
// (kernels/prefill/gguf_prefill_int8.metal).
inline constexpr uint32_t gguf_int8_rows_position(uint32_t k) {
  return (k & 32u) + 2u * (k & 15u) + ((k >> 4) & 1u);
}

// Decode tiles: the register tile, of plans of up to 32 rows where the
// device's calibration takes it (RegisterBoundary, ops/KernelCalibration.hpp),
// and the staged tile, of the other plans of up to 64 rows, a decode step's or
// a prompt chunk's, and of more in row groups (ops::stagedRowGroups). One
// tensor per dispatch, over the dispatch's tiles (grid.x), K partitions
// (grid.y) and row groups (grid.z).
struct GgufDecodeParams {
  uint32_t input_size;  // K
  uint32_t splits;      // K partitions; 1 = no cross-threadgroup reduction
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column of the tensor
  uint32_t spread;      // staged tile: 1 = each column tile starts its K walk at its own step, 0 = lockstep
};
static_assert(sizeof(GgufDecodeParams) == 20, "GGUF decode parameters are 20 bytes on both sides");

// Decode of a fused projection: up to three column segments of any formats in
// one dispatch, tiles in segment order.
struct GgufDecodeFusedParams {
  uint32_t input_size;  // K
  uint32_t splits;      // K partitions of every segment
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment; 0 past the last
  uint32_t fmt[3];      // GGUF_FMT_* per segment
  uint32_t offset[3];   // first destination column per segment
  uint32_t spread;      // as GgufDecodeParams', each segment's tiles from their index in it
};
static_assert(sizeof(GgufDecodeFusedParams) == 52, "GGUF fused decode parameters are 52 bytes on both sides");

struct GgufEmbedParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t hidden;
};
static_assert(sizeof(GgufEmbedParams) == 12, "GGUF embedding parameters are 12 bytes on both sides");

// Prism ML's input rotation (kernels/shared/gguf_rotation.metal): weights
// stored for rotated inputs multiply H (D x), H the normalized Walsh-Hadamard
// transform of every block of GGUF_ROTATION_BLOCK inputs and D their int8
// signs (+1 or -1); an embedding row stored rotated gathers as D (H r).
// One threadgroup of GGUF_ROTATION_THREADS threads per block and row.
#define GGUF_ROTATION_BLOCK 1024u
#define GGUF_ROTATION_THREADS 256u
struct GgufRotationParams {
  uint32_t width; // a multiple of GGUF_ROTATION_BLOCK
};
static_assert(sizeof(GgufRotationParams) == 4, "GGUF rotation parameters are 4 bytes on both sides");

// fp32 projections of GGUF float tensors (kernels/shared/gguf_float.metal),
// up to GGUF_FLOAT_PROJECTIONS of one input in one dispatch, their column
// tiles in projection order: out_p[r][out_offset[p] + n] = sum_k x[r][k] *
// W_p[n][k] for rows r < rows, W_p the values as stored
// ([output_size[p]][input_size]).
#define GGUF_FLOAT_PROJECTIONS 2u
// The simdgroup tile (gguf_float_*): a threadgroup's GGUF_FLOAT_COLUMNS
// columns of GGUF_FLOAT_ROWS rows in GGUF_FLOAT_SPLITS K parts, a simdgroup
// each: a router's decode dispatch has few threadgroups (32 to 64), and 8
// parts are the fastest there, where 16 take up to 29% longer. The
// projections of few rows (gguf_float_few_*) take GGUF_FLOAT_FEW_ROWS rows a
// threadgroup in GGUF_FLOAT_FEW_SPLITS parts.
#define GGUF_FLOAT_COLUMNS 8u
#define GGUF_FLOAT_ROWS 32u
#define GGUF_FLOAT_SPLITS 8u
#define GGUF_FLOAT_THREADS (GGUF_FLOAT_SPLITS * 32u)
#define GGUF_FLOAT_FEW_ROWS 8u
#define GGUF_FLOAT_FEW_SPLITS 32u
// The neural accelerator's tile (gguf_float_na_*): a threadgroup's
// GGUF_FLOAT_NA_COLUMNS columns of GGUF_FLOAT_NA_ROWS rows, a fragment
// (GGUF_FRAGMENT_ROWS) a simdgroup, in K steps of GGUF_FLOAT_NA_STEP inputs,
// over a fragment's rows at least.
#define GGUF_FLOAT_NA_COLUMNS 32u
#define GGUF_FLOAT_NA_SIMDGROUPS 4u
#define GGUF_FLOAT_NA_ROWS (GGUF_FLOAT_NA_SIMDGROUPS * GGUF_FRAGMENT_ROWS)
#define GGUF_FLOAT_NA_STEP 32u
#define GGUF_FLOAT_NA_THREADS (GGUF_FLOAT_NA_SIMDGROUPS * 32u)
struct GgufFloatParams {
  uint32_t rows;
  uint32_t input_size;                          // K, a multiple of 8
  uint32_t output_size[GGUF_FLOAT_PROJECTIONS]; // N, a multiple of 8; 0 past the last projection
  uint32_t out_stride[GGUF_FLOAT_PROJECTIONS];  // columns of a destination row
  uint32_t out_offset[GGUF_FLOAT_PROJECTIONS];  // first destination column
  uint32_t rows_first;                          // the grid is (row tiles, column tiles) if 1, (column tiles, row tiles) if 0
};
static_assert(sizeof(GgufFloatParams) == 36, "GGUF float parameters are 36 bytes on both sides");
// A projection's segments on the column tile beside float projections of its
// input in one dispatch (gguf_column_fused_float_<w>_<t>,
// ops::Linear::addColumnFloats): the segments' parameters, then the float
// projections' (up to GGUF_FLOAT_PROJECTIONS of one weight type), whose
// GGUF_FLOAT_COLUMNS-column tiles follow the segments' column tiles in
// grid.x; their rows_first is 0.
struct GgufColumnFloatParams {
  GgufColumnFusedParams column;
  GgufFloatParams floats;
};
static_assert(sizeof(GgufColumnFloatParams) == 88, "GGUF column float parameters are 88 bytes on both sides");

// Int8-activation decode of rotated PQ2_0 projections (ops::LinearConfig::decodeInt8): gguf_rotate_int8
// (kernels/shared/gguf_rotation.metal) writes the rotated input as int8 rows [rows][width], each group of 32 inputs
// in the tile's stage order (gguf_decode_int8_position), then fp32 scales [rows][width / GGUF_ROTATION_BLOCK]:
// input k of row r is int8 * scale[r][k / GGUF_ROTATION_BLOCK]. The tiles (kernels/shared/gguf_linear.metal
// gguf_decode_int8_*) multiply them with the PQ2_0 codes in int8, taking the staged decode kernels' parameters
// (GgufDecodeParams, GgufDecodeFusedParams), each K partition of whole PQ2_0 blocks.
struct GgufRotationInt8Params {
  uint32_t width;  // K, the row stride of the input and of the int8 rows
  uint32_t rows;   // rows of int8 storage (the tile's height): the scales start at byte rows * K
};
static_assert(sizeof(GgufRotationInt8Params) == 8, "GGUF int8 rotation parameters are 8 bytes on both sides");
// The bytes of `rows` rows of int8 storage of `width` inputs: the int8 rows, then their scales.
inline constexpr uint64_t gguf_rotation_int8_bytes(uint32_t width, uint64_t rows) {
  return uint64_t(width) * rows + uint64_t(width / GGUF_ROTATION_BLOCK) * rows * 4u;
}
// The stage position, within its group of 32, of input t of the group: the PQ2_0 tile stages the codes of chunk
// word w (chunks 2w, 2w + 1) as four words (w >> 2e) & 0x03030303 (e = 0..3), so byte 16 w + 4 e + k holds code e
// of byte k of the word, which is input 16 (k & 1) + 4 (2 w + (k >> 1)) + e.
inline constexpr uint32_t gguf_decode_int8_position(uint32_t t) {
  return 16u * (((t & 15u) >> 2) >> 1) + 4u * (t & 3u) + ((t >> 4) | ((((t & 15u) >> 2) & 1u) << 1));
}
