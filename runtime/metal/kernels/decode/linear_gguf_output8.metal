// The eight first output matrices of DeepSeek-V4.1's attention in a decode step of up to 8 rows
// (ops::Linear::addGroupedOutputFold): the bits of gguf_matrix_output8_m16 with most of its threadgroups' meetings in
// device memory gone. kernels/common/gguf_output8.h has the order of the sums, the bindings and the grid. The chains
// are matrix_sums, over the groups its threadgroups give it.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_output8.h"

// Threads GGUF_COLUMN_THREADS, a chain a simdgroup.
#define GGUF_OUTPUT8_FOLD(Name, Rows, Slots)                                                                   \
  kernel void Name(GGUF_OUTPUT8_ARGS) { GGUF_OUTPUT8_FOLD_TILE(Rows, Slots) }
#define GGUF_OUTPUT8_FOLD_TILE(Rows, Slots)                                                                    \
    using namespace gguf_output8;                                                                              \
    threadgroup Shared<Slots> shared;                                                                          \
    const uint tiles = p.out_stride / GGUF_COLUMN_COLUMNS, matrix_tiles = tiles / kMatrices;                   \
    const Place at = place(group, grid, tiles);                                                                \
    const uint matrix = at.tile / matrix_tiles, column0 = at.tile % matrix_tiles * GGUF_COLUMN_COLUMNS;        \
    GGUF_OUTPUT8_PLANES(matrix)                                                                                \
    device const bfloat *x = input + matrix * p.input_size;                                                    \
    const uint live = live_rows<Rows>(p.rows), groups = p.input_size / 32;                                     \
    const float own = fold(live, at.first, at.last, sg, lane, shared,                                          \
                           [&](uint partition, auto park) __attribute__((always_inline)) {                     \
      matrix_sums<F, GGUF_FRAGMENT_ROWS, ushort(kMatrices)>(                                                           \
          x, p.input_size, planes.w0, planes.w1, planes.meta, column0, partition * groups / kPartitions + sg,  \
          (partition + 1) * groups / kPartitions, kChains, nullptr, ushort(lane),                              \
          [&](ushort, auto elements) __attribute__((always_inline)) {                                          \
            elements([&](uint row, uint column, float v) __attribute__((always_inline)) {                      \
              park(sg, row, column, v);                                                                        \
            });                                                                                                \
          });                                                                                                  \
    });                                                                                                        \
    store(own, live, at, output, partials, counters, p.out_stride, sg, lane, shared);

// Up to 8 rows, one, two or four partitions at a time.
GGUF_OUTPUT8_FOLD(gguf_matrix_output8_fold_many, 8, 8)

// The first with its parameters in its code, and the grid's threadgroups, which the GPU's cores decide, a function
// constant. Nothing is bound but the memory it reads and writes, so nothing waits for parameters before the first
// weights are asked for.
constant uint kFoldGrid [[function_constant(0)]];
kernel void gguf_matrix_output8_fold_fixed(GGUF_OUTPUT8_BUFFERS, uint group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
  const GgufColumnParams p{1, 4096, 8192, 0, GGUF_FMT_Q5K, 4};
  const uint grid = kFoldGrid;
  GGUF_OUTPUT8_FOLD_TILE(1, 4)
}
#undef GGUF_OUTPUT8_FOLD_TILE
#undef GGUF_OUTPUT8_FOLD
