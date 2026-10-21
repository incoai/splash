#pragma once

// Parameters of the hyper-connection kernels, over `streams` parallel streams of `hidden` values per row.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The threads of a row's threadgroup, and of the mix norm's of a chunk's row.
#define HYPER_CONNECTION_ROW_THREADS 256u
#define HYPER_CONNECTION_LOADED_THREADS 512u
// The most streams a mix reads.
#define HYPER_CONNECTION_MAXIMUM_STREAMS 4u
// The widths, in values per stream, that the mix norm's kernels are compiled for.
#define HYPER_CONNECTION_NORM_WIDTHS(X) X(2048) X(2560)
#ifndef __METAL_VERSION__
inline constexpr bool hyper_connection_norm_compiled(uint32_t hidden) {
#define HYPER_CONNECTION_NORM_WIDTH_MATCHES(width) hidden == width ||
  return HYPER_CONNECTION_NORM_WIDTHS(HYPER_CONNECTION_NORM_WIDTH_MATCHES) false;
#undef HYPER_CONNECTION_NORM_WIDTH_MATCHES
}
#endif
// The most rows of a mix, and of a threadgroup, that the per-stream norm kernels take. An injecting mix also binds
// fp32 [rows][streams][streams] partials and a uint32 counter per group of rows, zero before and after.
#define HYPER_CONNECTION_NORM_STREAM_ROWS 64u
#define HYPER_CONNECTION_NORM_GROUP_ROWS 2u

// A coded mix's rows: int8 [whole row tiles][width] by gguf_int8_row_words, then at these offsets an fp32 scale for
// each 32 of them, the stream's inverse RMS in it, and that inverse, fp32 [rows][streams].
inline constexpr uint64_t hyper_code_scales(uint32_t width, uint32_t rows) {
  return (uint64_t(rows) + 31) / 32 * 32 * width;
}
inline constexpr uint64_t hyper_code_inverses(uint32_t width, uint32_t rows) {
  return hyper_code_scales(width, rows) / 8 * 9;
}

struct HyperConnectionParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t rank;
  uint32_t inject; // norm: whether to compute injection weights
};

static_assert(sizeof(HyperConnectionParams) == 20,
              "hyper-connection parameters are 20 bytes on both sides");

// Writes bf16 means at column `column` of row `row` + r, in rows of `stride` values.
struct HyperStreamMeanParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t row;
  uint32_t stride;
  uint32_t column;
};

static_assert(sizeof(HyperStreamMeanParams) == 24,
              "hyper-connection stream mean parameters are 24 bytes on both sides");

// A control vector's change to every stream of `rows` rows of `streams`
// streams of `hidden` fp32 values after a steered layer
// (hyper_connection_steer, model/ControlVector.hpp), with row `layer` of a
// table of directions of `hidden` fp32 values: each stream h becomes
// h + scale v (add), or h - scale (h . v) v (project, v of unit length).
#define HYPER_CONNECTION_STEER_ADD 0u
#define HYPER_CONNECTION_STEER_PROJECT 1u

struct HyperSteerParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t layer;
  uint32_t mode;
  float scale;
};

static_assert(sizeof(HyperSteerParams) == 24,
              "hyper-connection steer parameters are 24 bytes on both sides");
