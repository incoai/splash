#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// A threadgroup's query rows of one head, and the keys of one tile.
#define SPLASH_DENSE_ATTENTION_ROWS 32u
#define SPLASH_DENSE_ATTENTION_KEYS 128u
// The same of the kernel that keeps its scores in matmul2d's lanes. Each of its simdgroups owns 16 of the rows.
#define SPLASH_DENSE_ATTENTION_LANE_ROWS 128u
#define SPLASH_DENSE_ATTENTION_LANE_THREADS 256u
#define SPLASH_DENSE_ATTENTION_LANE_KEYS 64u

// Queries and keys are zero-padded to a multiple of 16 dimensions, the K extent a matmul takes.
inline constexpr uint32_t splash_dense_attention_padded(uint32_t dimensions) {
  return (dimensions + 15u) / 16u * 16u;
}

// The threads of such a threadgroup: over 128, a lane would hold 32 sums of a 128-wide head's values, of which a build
// with shader validation loses some.
inline constexpr uint32_t splash_dense_attention_threads(uint32_t dimensions) {
  return dimensions > 96u ? 256u : 128u;
}

// Strides are in elements; `rows` is both the query rows and the keys.
struct DenseAttentionParams {
  uint32_t rows;
  float scale;
  uint32_t query_head_stride;
  uint32_t key_head_stride;
  uint32_t value_head_stride;
  uint32_t output_head_stride;
  uint32_t query_row_stride;
  uint32_t key_row_stride;
  uint32_t value_row_stride;
  uint32_t output_row_stride;
};

static_assert(sizeof(DenseAttentionParams) == 40,
              "dense attention parameters are 40 bytes on both sides");
