#pragma once

// Parameter layouts and constants of the GPU side of the ANE splits (ops/AneFfn.cpp, ops/AneMixers.cpp).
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
// One simdgroup per weight row, over ANE_FFN_INTERMEDIATE_BLOCK of its inputs.
#define ANE_FFN_WEIGHT_ROWS 8u
#define ANE_FFN_WEIGHT_THREADS (ANE_FFN_WEIGHT_ROWS * 32u)
// Tiles of ANE_FFN_TILE rows by ANE_FFN_TILE channels.
#define ANE_FFN_TILE 32u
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

#define ANE_FFN_CONSTANT_FORMAT 0
// Output rows [row, row + rows), inputs [input, input + width), in `groups` of 32; stride bytes, scale_stride halves.
struct AneFfnWeightParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t stride;
  uint32_t scale_stride;
  uint32_t rows;
};

// output[t][c] += partial[c][t] * partial[hidden][t] * token_scale[t]; stride in halves.
struct AneFfnJoinParams {
  uint32_t hidden;
  uint32_t stride;
  uint32_t rows;
};

// The GPU side of the mixers' input projections on the ANE (ops/AneMixers.cpp).
// Output rows [row, row + rows), inputs [input, input + width), times `factor`, into fp16 rows of `stride` halves;
// `groups` of 32 inputs in a row's block planes, or the values of a plain row.
struct AneMixerWeightParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t stride;
  uint32_t rows;
  float factor;
};

// Rows [rows][width], whose values from `channel` on are the channels of a surface of `stride` halves a channel.
struct AneMixerRowsParams {
  uint32_t width;
  uint32_t rows;
  uint32_t stride;
  uint32_t channel;
  float factor;  // of the channels
};

static_assert(sizeof(AneFfnRotateParams) == 4, "ANE FFN rotate parameters are 4 bytes");
static_assert(sizeof(AneFfnPackParams) == 12, "ANE FFN pack parameters are 12 bytes");
static_assert(sizeof(AneFfnWeightParams) == 28, "ANE FFN weight parameters are 28 bytes");
static_assert(sizeof(AneFfnJoinParams) == 12, "ANE FFN join parameters are 12 bytes");
static_assert(sizeof(AneMixerWeightParams) == 28, "ANE mixer weight parameters are 28 bytes");
static_assert(sizeof(AneMixerRowsParams) == 20, "ANE mixer rows parameters are 20 bytes");
