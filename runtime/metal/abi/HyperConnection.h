#pragma once

// Parameters of the hyper-connection kernels (kernels/shared/hyper_connection.metal,
// ops/HyperConnection.cpp): a residual of `streams` parallel streams of
// `hidden` fp32 values per row, which a mix normalizes, gates by a low-rank
// projection of all of them and averages into a block's input, and to which
// the block's output is added back, scaled by each stream's injection weight.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Threads of the per-row kernels: one threadgroup per row.
#define HYPER_CONNECTION_ROW_THREADS 256u
// The most streams a mix reads.
#define HYPER_CONNECTION_MAXIMUM_STREAMS 4u
// The widths, in values per stream, the mix norm's kernels are compiled for
// (ops::HyperConnection::addNorm; model/Qwen4Exp.hpp asserts each Qwen4
// family's hidden size is one), each as X(width). For each width w and
// HYPER_CONNECTION_MAXIMUM_STREAMS streams: hyper_connection_norm_streams1_w
// and _streams2_w, a threadgroup of HYPER_CONNECTION_ROW_THREADS threads per
// stream of one or two rows, for a mix of at most
// HYPER_CONNECTION_NORM_STREAM_ROWS rows, and hyper_connection_norm_loaded_w,
// a threadgroup of HYPER_CONNECTION_ROW_THREADS per row, for the rest; and
// hyper_connection_combine_norm_streams1_w, _streams2_w and _loaded_w, which
// first add the block output before the mix into the streams.
#define HYPER_CONNECTION_NORM_WIDTHS(X) X(2048) X(2560)
#ifndef __METAL_VERSION__
// Whether the mix norm's kernels are compiled for `hidden` values per stream.
inline constexpr bool hyper_connection_norm_compiled(uint32_t hidden) {
#define HYPER_CONNECTION_NORM_WIDTH_MATCHES(width) hidden == width ||
  return HYPER_CONNECTION_NORM_WIDTHS(HYPER_CONNECTION_NORM_WIDTH_MATCHES) false;
#undef HYPER_CONNECTION_NORM_WIDTH_MATCHES
}
#endif
// The most rows of a mix the streams kernels take, and the most rows each of
// their threadgroups takes. An injecting mix of theirs binds a row's parts of
// its injection dots, fp32 [rows][streams][streams], and a counter for each
// group of rows (uint32, zero before and after).
#define HYPER_CONNECTION_NORM_STREAM_ROWS 64u
#define HYPER_CONNECTION_NORM_GROUP_ROWS 2u

// A mix over `streams` streams of `hidden` values per row: its norm and
// injection (norm), its low-rank gate (low, `rank` values) and its average
// (mix); or the injection of a block's output (combine) and the streams'
// start (init).
struct HyperConnectionParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t rank;
  uint32_t inject; // norm: whether to compute injection weights
};

static_assert(sizeof(HyperConnectionParams) == 20,
              "hyper-connection parameters are 20 bytes on both sides");

// The mean of each of `rows` rows of `streams` streams of `hidden` fp32
// values (hyper_connection_stream_mean), written as bf16 at column `column`
// of row `row` + r of rows of `stride` values.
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
