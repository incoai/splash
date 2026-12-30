#pragma once

// Parameter layouts and constants of the GPU side of the ANE FFN split (ops/AneFfn.cpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Hadamard rotation blocks, in values; a simdgroup rotates ANE_FFN_ROTATION_UNIT at a time.
#define ANE_FFN_ROTATION_UNIT 128u
#define ANE_FFN_INPUT_BLOCK 128u
#define ANE_FFN_INTERMEDIATE_BLOCK 512u
// The fewest threads per row, the most simdgroups, and the most input blocks a simdgroup rotates.
#define ANE_FFN_ROTATE_THREADS 256u
#define ANE_FFN_ROTATE_SIMDGROUPS 32u
#define ANE_FFN_ROTATE_BLOCKS 8u
// ane_ffn_row_scale uses one simdgroup per weight row and ANE_FFN_SCALE_ROWS rows per threadgroup.
#define ANE_FFN_SCALE_ROWS 8u
#define ANE_FFN_SCALE_THREADS (ANE_FFN_SCALE_ROWS * 32u)
// ane_ffn_weights assigns ANE_FFN_WEIGHT_ROWS rows and one rotation block per threadgroup, with one thread per
// ANE_FFN_WEIGHT_RUN inputs per row.
#define ANE_FFN_WEIGHT_ROWS 64u
// On M4 Pro, a run of 32 processes 143 G weights/s; 128 spills and drops to 30 G weights/s. A run of 64 reaches 100 G
// weights/s.
#define ANE_FFN_WEIGHT_RUN 32u
#define ANE_FFN_WEIGHT_THREADS(block) (ANE_FFN_WEIGHT_ROWS * ((block) / ANE_FFN_WEIGHT_RUN))
// Tiles of ANE_FFN_TILE rows by ANE_FFN_TILE channels.
#define ANE_FFN_TILE 32u
// A panel has two matrix-unit vectors of CPU rows. ane_ffn_pack_panels uses one simdgroup per panel of rows in each
// threadgroup.
#define ANE_FFN_PANEL 32u
#define ANE_FFN_PANEL_GROUP_ROWS 8u
#define ANE_FFN_TILE_ROWS 8u
// The ANE dequantizes by 1 / ANE_FFN_INT8_UNIT so that fp16 cannot overflow; scales carry it back.
#define ANE_FFN_INT8_PEAK 127.0f
#define ANE_FFN_INT8_UNIT 128.0f
// fp16's least normal value: every scale stays a normal half with a finite inverse.
#define ANE_FFN_PEAK_FLOOR 0x1p-14f

struct AneFfnRotateParams {
  uint32_t hidden;
};

// Rows [rows][hidden] to channel-major int8 from `channel` on, stride bytes per channel.
struct AneFfnPackParams {
  uint32_t hidden;
  uint32_t channel;
  uint32_t stride;
};

// Rotated CPU-share rows [rows][hidden], stored as int8 in the same panels.
struct AneFfnPanelParams {
  uint32_t hidden;
  uint32_t rows;
};

#define ANE_FFN_CONSTANT_FORMAT 0
// Output rows [row, row + rows) and inputs [input, input + width), in groups of 32. Strides are bytes and scale_stride
// is in halves. A zero stride writes the CPU share in [width / 4][ANE_FFN_PANEL][4] panels.
struct AneFfnWeightParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t stride;
  uint32_t scale_stride;
  uint32_t rows;
};

// output[t][c] += partial[c][t] * partial[hidden][t] * token_scale[t]. Strides are in halves; cpu_stride is the CPU
// partial stride.
struct AneFfnJoinParams {
  uint32_t hidden;
  uint32_t stride;
  uint32_t rows;
  uint32_t cpu_stride;
};

// CPU attention-gate sums are [outputs / ANE_FFN_GATE_PIECE][rows][ANE_FFN_GATE_PIECE] int32 values. Scale each output
// and row, then write columns [column, column + outputs) in bf16 rows of `stride` values. One threadgroup handles 128
// outputs and ANE_FFN_GATE_ROWS rows. Sums follow descending weight-row blocks; output columns ascend.
#define ANE_FFN_GATE_PIECE 64u
#define ANE_FFN_GATE_ROWS 8u
struct AneFfnGateParams {
  uint32_t rows;
  uint32_t column;
  uint32_t stride;
  uint32_t outputs;
};

// GPU step between the ANE's constant-weight products. ane_ffn_turn handles ANE_FFN_TURN_ROWS rows per rotation block,
// with one simdgroup per four rows. `stride` counts half values per channel; rows are whole ANE_FFN_TURN_ROWS groups.
// `rows` counts float peaks per block. ane_ffn_turned_int8 writes 128-channel blocks from [channel, channel + 128 *
// grid.y), with `out_stride` bytes per channel. Each row's scale uses peaks across all channels.
#define ANE_FFN_TURN_ROWS 64u
#define ANE_FFN_TURN_THREADS (ANE_FFN_TURN_ROWS / 4u * 32u)
#define ANE_FFN_TURNED_ROWS 128u
#define ANE_FFN_TURNED_CHANNELS 128u
// Minimum peak used to quantize a turned row.
#define ANE_FFN_INTERMEDIATE_FLOOR 0x1p-9f
struct AneFfnTurnParams {
  uint32_t stride;
  uint32_t rows;
};
struct AneFfnTurnedParams {
  uint32_t channel;
  uint32_t stride;
  uint32_t out_stride;
  uint32_t blocks;
  uint32_t rows;
};


// ane_ffn_join_product adds a constant-weight product in fp32: output[t][c] = base[t][c] + partial[c][t] * row_scale[c]
// * middle[t] * token_scale[t]. The program leaves row scales unapplied; `middle` scales down's inputs. The CPU variant
// adds the CPU share; the projection variant has no base product or `middle`.
struct AneFfnProductParams {
  uint32_t outputs;
  uint32_t stride;
  uint32_t rows;
  uint32_t cpu_stride;
};

// ane_ffn_constant_rows_gguf writes rows [row, row + grid) as program constants, one threadgroup per row. Inputs
// [input, input + width) are rotated in power-of-two blocks from 128 through ANE_FFN_WIDE_BLOCK and quantized under one
// int8 scale per row. It writes `count` values starting at `begin` past `input`, with `stride` bytes per row. Rows and
// inputs ascend. Both this kernel and ane_ffn_rotate_wide use one sign per block value; rotate_wide uses
// ANE_FFN_WIDE_BLOCK blocks.
#define ANE_FFN_WIDE_BLOCK 4096u
#define ANE_FFN_CONSTANT_THREADS 256u
#define ANE_FFN_WIDE_THREADS 1024u
struct AneFfnConstantParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t begin;
  uint32_t count;
  uint32_t stride;
  uint32_t block;
};

static_assert(sizeof(AneFfnConstantParams) == 32, "ANE FFN constant parameters are 32 bytes");
static_assert(sizeof(AneFfnProductParams) == 16, "ANE FFN product parameters are 16 bytes");
static_assert(sizeof(AneFfnTurnParams) == 8, "ANE FFN turn parameters are 8 bytes");
static_assert(sizeof(AneFfnTurnedParams) == 20, "ANE FFN turned int8 parameters are 20 bytes");
static_assert(sizeof(AneFfnGateParams) == 16, "ANE FFN gate parameters are 16 bytes");
static_assert(sizeof(AneFfnRotateParams) == 4, "ANE FFN rotate parameters are 4 bytes");
static_assert(sizeof(AneFfnPackParams) == 12, "ANE FFN pack parameters are 12 bytes");
static_assert(sizeof(AneFfnPanelParams) == 8, "ANE FFN panel parameters are 8 bytes");
static_assert(sizeof(AneFfnWeightParams) == 28, "ANE FFN weight parameters are 28 bytes");
static_assert(sizeof(AneFfnJoinParams) == 16, "ANE FFN join parameters are 16 bytes");
