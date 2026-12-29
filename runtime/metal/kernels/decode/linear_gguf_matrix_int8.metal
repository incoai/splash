// The matrix tile on int8 rows: GGUF_COLUMN_SPLITS simdgroups take a group of 64 inputs in turn, and fold in order.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"

namespace gguf_matrix_int8 {

struct Shared {
  float parts[GGUF_COLUMN_SPLITS][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
};

template <uint F, GgufEpilogue Ep, ushort Fragments, class Out>
inline void project(Int8DeviceRows rows, device const uchar *w0, device const uchar *w1, device const uchar *meta,
                    device Out *output, device const bfloat *aux, constant GgufPrefillInt8Params &params,
                    uint out_offset, uint column0, uint row0, uint part, ushort lane, threadgroup Shared &shared) {
  float sums[Fragments][kInt8Elements];
  const bool short_tile = Fragments == 1 && rows.last - row0 < 8;
  if constexpr (Fragments == 1) {
    if (short_tile)
      int8_group_sums<F, true, 1, 8>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part,
                                     rows.input_size / GGUF_PREFILL_INT8_GROUP, GGUF_COLUMN_SPLITS, lane, sums);
    else
      int8_group_sums<F, true, 1, GGUF_FRAGMENT_ROWS>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part,
                                                      rows.input_size / GGUF_PREFILL_INT8_GROUP, GGUF_COLUMN_SPLITS,
                                                      lane, sums);
  } else {
    int8_group_sums<F, true, Fragments>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part,
                                        rows.input_size / GGUF_PREFILL_INT8_GROUP, GGUF_COLUMN_SPLITS, lane, sums);
  }
  const ushort2 coord = MatmulLaneQuads::at(lane);
#pragma unroll
  for (ushort f = 0; f < Fragments; ++f) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      if (short_tile && (e & 4) != 0) continue;
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      shared.parts[part][coord.y + offset.y][coord.x + offset.x] = sums[f][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint limit = short_tile ? 8u : uint(GGUF_FRAGMENT_ROWS);
    for (uint row = part; row < limit; row += GGUF_COLUMN_SPLITS) {
      const uint m = row0 + f * GGUF_FRAGMENT_ROWS + row;
      if (m > rows.last) continue;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][lane];
      const ulong at = ulong(m) * params.segments.out_stride + out_offset + column0 + lane;
      output[at] = gguf_epilogue<Ep, Out>(total, aux, at);
    }
  }
}

} // namespace gguf_matrix_int8

// Grid: the segments' columns / GGUF_COLUMN_COLUMNS, each beside itself for every group of _m16's or _m32's rows.
#define GGUF_MATRIX_INT8_KERNEL(F, f, ep, Ep, Out, Fragments, tile)                                              \
  kernel void gguf_matrix_int8_##f##_##ep##_##tile(                                                              \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                  \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                       \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint at [[threadgroup_position_in_grid]],           \
      ushort part [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {               \
    threadgroup gguf_matrix_int8::Shared shared;                                                                 \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                     \
    constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;                                                  \
    const uint groups = (p.rows + kGroupRows - 1) / kGroupRows;                                                  \
    GGUF_SEGMENT_OF(at / groups, p.cols, GGUF_COLUMN_COLUMNS);                                                   \
    gguf_matrix_int8::project<F, Ep, Fragments>(                                                                 \
        Int8DeviceRows{codes, scales, p.input_size, params.storage_rows, p.rows - 1}, w0, w1, meta, output, aux, \
        params, p.offset[s], local * GGUF_COLUMN_COLUMNS, at % groups * kGroupRows, part, lane, shared);         \
  }
#define GGUF_MATRIX_INT8_ROWS(F, f, Fragments, tile)                            \
  GGUF_MATRIX_INT8_KERNEL(F, f, a, EpNone, bfloat, Fragments, tile)             \
  GGUF_MATRIX_INT8_KERNEL(F, f, a_f32, EpNone, float, Fragments, tile)          \
  GGUF_MATRIX_INT8_KERNEL(F, f, r, EpResidual, bfloat, Fragments, tile)         \
  GGUF_MATRIX_INT8_KERNEL(F, f, c, EpClampedSquare, bfloat, Fragments, tile)    \
  GGUF_MATRIX_INT8_KERNEL(F, f, g, EpUpWithGate, bfloat, Fragments, tile)
#define GGUF_MATRIX_INT8_FORMAT(F, f, inputs)          \
  GGUF_MATRIX_INT8_ROWS(F, f, 1, m16)                  \
  GGUF_MATRIX_INT8_ROWS(F, f, 2, m32)
QUANT_PREFILL_INT8_PLANE_FORMATS(GGUF_MATRIX_INT8_FORMAT)
