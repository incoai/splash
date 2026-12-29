#pragma once

// Parameters of the kernels that mix a row's residual streams by learned constants (ops/StreamMix.hpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define STREAM_MIX_MAXIMUM_STREAMS 4u
// The most outputs a pass writes into the streams, and the most rows it reads from them.
#define STREAM_MIX_BRANCHES 2u
// A stream is whole 64-value spans, which the threads of a row's threadgroup hold in registers by pairs.
#define STREAM_MIX_THREADS 256u
#define STREAM_MIX_MAXIMUM_HIDDEN 8192u

// Function constant indices. TABLES has bit i where read i also goes into its consumer's Table16, CODES where into its
// int8 rows by row tiles, which PLAIN's bit then says whether to store as they are too. No pass has both.
#define STREAM_MIX_CONSTANT_HIDDEN 0
#define STREAM_MIX_CONSTANT_TABLES 1
#define STREAM_MIX_CONSTANT_STREAMS 2
#define STREAM_MIX_CONSTANT_WRITES 3
#define STREAM_MIX_CONSTANT_READS 4
#define STREAM_MIX_CONSTANT_STORES 5
#define STREAM_MIX_CONSTANT_CODES 6
#define STREAM_MIX_CONSTANT_PLAIN 7

struct StreamMixParams {
  float keep[STREAM_MIX_MAXIMUM_STREAMS];
  float gain[STREAM_MIX_BRANCHES][STREAM_MIX_MAXIMUM_STREAMS];
  float read[STREAM_MIX_BRANCHES][STREAM_MIX_MAXIMUM_STREAMS];
  // Of the int8 rows: the rows their buffers hold, and the inputs a scale covers.
  uint32_t storage_rows, scale_inputs[STREAM_MIX_BRANCHES];
};

static_assert(sizeof(StreamMixParams) == 92, "stream mix parameters are 92 bytes on both sides");
