#include "metal/abi/KernelABI.h"

// One thread per copied value (ops::RowCopy), from rows of S into rows of D:
// bf16 rows, the fp32 rows of a residual stream held in fp32, and the
// conversions where bf16 rows enter that stream (an image's embedding rows)
// or leave it (the draft's captured rows), each value rounded once.
template <class S, class D>
inline void copy_rows(device const S *source, device D *destination, constant RowCopyParams &p, uint index) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride + p.destination_column + column] =
      D(source[ulong(p.source_row + row) * p.source_stride + p.source_column + column]);
}
#define COPY_ROWS(Name, S, D) \
  kernel void Name(device const S *source [[buffer(0)]], device D *destination [[buffer(1)]], \
                   constant RowCopyParams &p [[buffer(2)]], uint index [[thread_position_in_grid]]) { \
    copy_rows(source, destination, p, index); \
  }
COPY_ROWS(copy_rows_bf16, bfloat, bfloat)
COPY_ROWS(copy_rows_f32, float, float)
COPY_ROWS(copy_rows_bf16_f32, bfloat, float)
COPY_ROWS(copy_rows_f32_bf16, float, bfloat)
#undef COPY_ROWS
