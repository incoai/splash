#include "metal/abi/KernelABI.h"

template <class T> struct CopyVec4;
template <> struct CopyVec4<bfloat> {
  static inline bfloat4 load(device const bfloat *p) {
    return as_type<bfloat4>(ushort4(*reinterpret_cast<device const packed_ushort4 *>(p)));
  }
  static inline void store(device bfloat *p, bfloat4 v) {
    *reinterpret_cast<device packed_ushort4 *>(p) = packed_ushort4(as_type<ushort4>(v));
  }
};
template <> struct CopyVec4<float> {
  static inline float4 load(device const float *p) {
    return float4(*reinterpret_cast<device const packed_float4 *>(p));
  }
  static inline void store(device float *p, float4 v) {
    *reinterpret_cast<device packed_float4 *>(p) = packed_float4(v);
  }
};

// Four copied values per thread on a 2D (column-quad, row) grid (ops::RowCopy),
// from rows of S into rows of D: bf16 rows, the fp32 rows of a residual stream
// held in fp32, and the conversions where bf16 rows enter that stream (an
// image's embedding rows) or leave it (the draft's captured rows), each value
// rounded once. Packed 4-element vectors need only scalar element alignment.
template <class S, class D>
inline void copy_rows(device const S *source, device D *destination, constant RowCopyParams &p, uint2 gid) {
  const uint row = gid.y;
  const uint column = gid.x * 4u;
  if (row >= p.rows || column >= p.width)
    return;
  device const S *src = source + ulong(p.source_row + row) * p.source_stride + p.source_column + column;
  device D *dst = destination + ulong(p.destination_row + row) * p.destination_stride + p.destination_column + column;
  if (column + 4u <= p.width) {
    CopyVec4<D>::store(dst, vec<D, 4>(CopyVec4<S>::load(src)));
    return;
  }
  for (uint i = 0; column + i < p.width; ++i)
    dst[i] = D(src[i]);
}
#define COPY_ROWS(Name, S, D) \
  kernel void Name(device const S *source [[buffer(0)]], device D *destination [[buffer(1)]], \
                   constant RowCopyParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) { \
    copy_rows(source, destination, p, gid); \
  }
COPY_ROWS(copy_rows_bf16, bfloat, bfloat)
COPY_ROWS(copy_rows_f32, float, float)
COPY_ROWS(copy_rows_bf16_f32, bfloat, float)
COPY_ROWS(copy_rows_f32_bf16, float, bfloat)
#undef COPY_ROWS
