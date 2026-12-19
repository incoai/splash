#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/quant_formats.h"

// Fused projections (qkv|z|ab, q|k|v; ops::Linear): up to three column segments of any formats in one dispatch, so
// the small segments do not run as dispatches of their own, on the staged and prefill tiles
// (kernels/shared/gguf_linear.metal), the int8 prefill GEMMs (kernels/prefill/gguf_prefill_int8.metal) and the column
// tile (kernels/decode/linear_gguf_column.metal). The segments' planes bind from buffer 1, three each (GGUF_SEGMENTS),
// on Apple9's register tile (kernels/decode/linear_gguf_sgmatrix.metal) from buffer 2, after its table's two;
// the dispatch's threadgroups cover their columns in order, `width` columns a threadgroup, and each threadgroup decodes
// its segment's planes and format.
#define GGUF_SEGMENT(i, w0, w1, m) device uchar *w0 [[buffer(i)]], device uchar *w1 [[buffer(i + 1)]], device uchar *m [[buffer(i + 2)]]
#define GGUF_SEGMENTS GGUF_SEGMENT(1, w0a, w1a, ma), GGUF_SEGMENT(4, w0b, w1b, mb), GGUF_SEGMENT(7, w0c, w1c, mc)
// The segment s of threadgroup `tile` among the segments' threadgroups of `width` columns (cols, 0 past the last) and
// the threadgroup's index `local` within it; at width 1, cols may count any threadgroups of each segment, as the int8
// GEMMs pass each segment's own, its columns by the chunk's row tiles or stacks of them (GgufPrefillInt8Params::stack).
// GGUF_SEGMENT_PLANE the segment's `plane` of x##a, x##b and x##c; GGUF_SEGMENT_OF both, with the segment's planes w0,
// w1 and meta.
#define GGUF_SEGMENT_INDEX(tile, cols, width)                                                                      \
  const uint t0 = (cols)[0] / (width), t1 = t0 + (cols)[1] / (width);                                              \
  const uint s = (tile) < t0 ? 0 : (tile) < t1 ? 1 : 2, local = (tile) - (s == 0 ? 0 : s == 1 ? t0 : t1)
#define GGUF_SEGMENT_PLANE(plane, x) device uchar *plane = s == 0 ? x##a : s == 1 ? x##b : x##c
#define GGUF_SEGMENT_OF(tile, cols, width)                                                                         \
  GGUF_SEGMENT_INDEX(tile, cols, width);                                                                           \
  GGUF_SEGMENT_PLANE(w0, w0);                                                                                      \
  GGUF_SEGMENT_PLANE(w1, w1);                                                                                      \
  GGUF_SEGMENT_PLANE(meta, m)

// The formats a pipeline decodes, its function constants GGUF_CONSTANT_FORMAT0-2 (metal/abi/Gguf.h; ops::Linear: each
// of its dispatch's formats once, in ascending order, the last repeated past them): fused_constants<Switch> runs
// Switch()(c, body) with the constant c that `id` equals, its first where it equals none, so every id runs one body,
// one per distinct constant. The GPU compiler builds the code, and allocates the registers, of these formats alone.
constant uint kFusedFormat0 [[function_constant(GGUF_CONSTANT_FORMAT0)]];
constant uint kFusedFormat1 [[function_constant(GGUF_CONSTANT_FORMAT1)]];
constant uint kFusedFormat2 [[function_constant(GGUF_CONSTANT_FORMAT2)]];
template <class Switch> struct fused_constants {
  template <class Body> void operator()(uint id, Body body) const {
    if (kFusedFormat2 != kFusedFormat1 && id == kFusedFormat2) Switch::run(kFusedFormat2, body);
    else if (kFusedFormat1 != kFusedFormat0 && id == kFusedFormat1) Switch::run(kFusedFormat1, body);
    else Switch::run(kFusedFormat0, body);
  }
};
// body(c) with the oQh code (metal/abi/Trellis.h) c as it is.
struct trellis_code_value {
  template <class Body> __attribute__((always_inline)) static void run(uint code, thread const Body &body) {
    body(code);
  }
};
// body(F()) with the format type of a segment's format, of any format or among those Apple9's register tile takes
// (quant_register_format); body(code) with an oQh pipeline's code.
using fused_formats = fused_constants<any_quant_format>;
using fused_register_formats = fused_constants<register_quant_format>;
using trellis_codes = fused_constants<trellis_code_value>;
