#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/quant_formats.h"

// Fused projections: up to three column segments of any formats in one dispatch, three planes each.
#define GGUF_SEGMENT(i, w0, w1, m) device uchar *w0 [[buffer(i)]], device uchar *w1 [[buffer(i + 1)]], device uchar *m [[buffer(i + 2)]]
#define GGUF_SEGMENTS GGUF_SEGMENT(1, w0a, w1a, ma), GGUF_SEGMENT(4, w0b, w1b, mb), GGUF_SEGMENT(7, w0c, w1c, mc)
// s: the segment of threadgroup `tile` among segments of `cols` columns (0 past the last), `width` a threadgroup;
// local: the threadgroup's index within it.
#define GGUF_SEGMENT_INDEX(tile, cols, width)                                                                      \
  const uint t0 = (cols)[0] / (width), t1 = t0 + (cols)[1] / (width);                                              \
  const uint s = (tile) < t0 ? 0 : (tile) < t1 ? 1 : 2, local = (tile) - (s == 0 ? 0 : s == 1 ? t0 : t1)
#define GGUF_SEGMENT_PLANE(plane, x) device uchar *plane = s == 0 ? x##a : s == 1 ? x##b : x##c
#define GGUF_SEGMENT_OF(tile, cols, width)                                                                         \
  GGUF_SEGMENT_INDEX(tile, cols, width);                                                                           \
  GGUF_SEGMENT_PLANE(w0, w0);                                                                                      \
  GGUF_SEGMENT_PLANE(w1, w1);                                                                                      \
  GGUF_SEGMENT_PLANE(meta, m)

// The formats a pipeline decodes, ascending, the last repeated: only their code is compiled. An `id` equal to none runs
// the first.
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
// For the oQh codes of metal/abi/Trellis.h.
struct trellis_code_value {
  template <class Body> __attribute__((always_inline)) static void run(uint code, thread const Body &body) {
    body(code);
  }
};
using fused_formats = fused_constants<any_quant_format>;
// A vocabulary head's sums are stored in fp32.
template <class Out>
using output_formats = fused_constants<conditional_t<is_same_v<Out, float>, head_quant_format, any_quant_format>>;
using fused_register_formats = fused_constants<register_quant_format>;
using trellis_codes = fused_constants<trellis_code_value>;
