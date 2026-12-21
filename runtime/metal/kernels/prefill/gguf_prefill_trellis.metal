// The prefill tile of an oQh projection (ops::LinearTile::GgufPrefill of an oQh plan, metal/abi/Trellis.h): what the
// matrix tile (gguf_matrix_trellis_*, kernels/decode/linear_gguf_matrix.metal) runs up to a decode tile's rows, this
// tile runs past them, as the GGUF prefill tile does the GGUF matrix tile's. A threadgroup takes a TRELLIS_PREFILL_ROWS-
// row tile of the chunk (grid.x) and an output block of TRELLIS_OUTPUT_BLOCK columns of the segments' (grid.y, as the
// plain prefill kernels take their column tiles). Each of its TRELLIS_PREFILL_SIMDGROUPS simdgroups owns two of the
// block's 16-column strips: it decodes each 64-input unit of their 16 x 16 tiles into a stage of its own ([column]
// [input] half, as trellis_strip_sums stages a strip) and runs matmul2d(32, 32, 64) of both 32-row fragments of the tile
// by it, behind simdgroup barriers alone, so that one simdgroup's decode overlaps another's matmuls: a weight is decoded
// once for the tile's rows. (A stage that the threadgroup shares behind threadgroup barriers took 88 to 97 ms of a
// 512-row prompt's projections against this tile's 63, 35B oQ3h on a 16-core M5 Pro; 32-row tiles 72, 128-row tiles,
// four fragments a simdgroup, 106.) After K, each fragment's rows meet in the stage as [row][block column] floats and
// each simdgroup transforms a quarter of them as project_trellis does (trellis_store_row): the rest of the centre times
// the row's input sum (codes up to T3), the column scales, H128 and the output signs; then bf16, fp32 for the indexer's
// rows (whose low parts it multiplies too, trellis_rotate_block Split), or bf16 plus the residual.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/trellis_tile.h"

// A simdgroup's columns of the output block (two strips) and the rows of each of its fragments.
constant constexpr ushort kTrellisPrefillColumns = TRELLIS_OUTPUT_BLOCK / TRELLIS_PREFILL_SIMDGROUPS;
constant constexpr ushort kTrellisPrefillFragment = TRELLIS_PREFILL_ROWS / 2;
static_assert(kTrellisPrefillColumns == 32, "a simdgroup stages two 16-column strips");

template <class Out, bool Residual, bool Split>
inline void trellis_prefill_tile(device const bfloat *input, device const uint *tiles, device const uint *signs,
                                 device const float *scales, device const bfloat *residual, device Out *output,
                                 constant GgufTrellisParams &p, uint segment, uint block, uint tile, uint sg,
                                 uint lane, threadgroup half *stage) {
  constexpr ushort kUnit = 64, kBlock = TRELLIS_OUTPUT_BLOCK, kColumns = kTrellisPrefillColumns;
  constexpr ushort kRows = kTrellisPrefillFragment;
  static_assert(kRows * kBlock * sizeof(float) <= TRELLIS_PREFILL_SIMDGROUPS * kColumns * kUnit * sizeof(half),
                "a fragment's rows of the block fit the stage");
  const uint K = p.input_size, units = K / kUnit;
  const uint tile0 = tile * TRELLIS_PREFILL_ROWS, tile_live = min(p.rows - tile0, uint(TRELLIS_PREFILL_ROWS));
  const uint local0 = block * kBlock, block0 = p.offset[segment] + local0, tensor_code = p.code[segment];
  device const uchar *bytes = reinterpret_cast<device const uchar *>(input);
  device const float *sums = reinterpret_cast<device const float *>(bytes + p.sums_offset);
  device const uint *output_signs = signs + K / 32;
  const uint blocks = K / p.block;
  // Split rows (the fp32 destination of the QSA indexer) carry their low parts (trellis_rotate_block Split).
  // The tile's rows, and their low parts, as tensors each fragment and unit slices: built once, outside the K loop.
  device bfloat *rows = const_cast<device bfloat *>(input) + ulong(tile0) * K;
  device bfloat *lows = reinterpret_cast<device bfloat *>(const_cast<device uchar *>(bytes) + p.low_offset) + ulong(tile0) * K;
  auto x = tensor(rows, dextents<int, 2>{int(K), int(TRELLIS_PREFILL_ROWS)}, array<int, 2>{1, int(K)});
  auto x_low = tensor(lows, dextents<int, 2>{int(K), int(TRELLIS_PREFILL_ROWS)}, array<int, 2>{1, int(K)});
  constexpr auto descriptor = matmul2d_descriptor(kRows, kColumns, kUnit, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  // The simdgroup's own stage of its 32 columns' unit ([column][input]), which it alone writes and reads.
  threadgroup half *own = stage + sg * kColumns * kUnit;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> staged(own, dextents<int, 2>{kUnit, kColumns},
                                                                   array<int, 2>{1, kUnit});
  auto right = staged.template slice<kUnit, kColumns>(0, 0);
  using Acc = decltype(op.template get_destination_cooperative_tensor<decltype(x.template slice<kUnit, kRows>(0, 0)),
                                                                      decltype(right), float>());
#define TRELLIS_PREFILL_ACC                                                                                           \
  op.template get_destination_cooperative_tensor<decltype(x.template slice<kUnit, kRows>(0, 0)), decltype(right), float>()
  Acc s0 = TRELLIS_PREFILL_ACC, s1 = TRELLIS_PREFILL_ACC;
#undef TRELLIS_PREFILL_ACC
#pragma unroll
  for (ushort e = 0; e < s0.get_capacity(); ++e) s0[e] = s1[e] = 0.0f;
  const bool second = tile_live > kRows;   // uniform per threadgroup
  trellis_codes()(tensor_code, [&](uint code) {
    const uint words = trellis_words(code), strip_words = K / 16 * words;
    const half centre = trellis_staged_centre(code);
    // Lane `lane` decodes column `lane` of the simdgroup's two strips, each quad of the unit's four tiles at once.
    device const uint *strip = tiles + ulong(local0 / 16 + sg * 2 + lane / 16) * strip_words;
    for (uint u = 0; u < units; ++u) {
      const auto unit = reinterpret_cast<device const uint4 *>(strip + ulong(u) * 4 * words);
#pragma unroll
      for (ushort quad = 0; quad < 4; ++quad) {
        const uint4 bits = trellis_bytes(unit, code, lane % 16, quad);
#pragma unroll
        for (ushort t = 0; t < 4; ++t)
          *reinterpret_cast<threadgroup half4 *>(own + lane * kUnit + 16 * t + 4 * quad) = trellis_half4(bits[t], centre);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto first_rows = x.template slice<kUnit, kRows>(u * kUnit, 0);
      op.run(first_rows, right, s0);
      if constexpr (Split) {
        auto first_lows = x_low.template slice<kUnit, kRows>(u * kUnit, 0);
        op.run(first_lows, right, s0);
      }
      if (second) {
        auto second_rows = x.template slice<kUnit, kRows>(u * kUnit, kRows);
        op.run(second_rows, right, s1);
        if constexpr (Split) {
          auto second_lows = x_low.template slice<kUnit, kRows>(u * kUnit, kRows);
          op.run(second_lows, right, s1);
        }
      }
      // The next unit's decode overwrites the stage the matmuls read.
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  });
  // Each fragment's rows meet in the stage as [row][block column] floats, every simdgroup its 32 columns, and each
  // simdgroup transforms a quarter of the rows (trellis_store_row).
  threadgroup float *fold = reinterpret_cast<threadgroup float *>(stage);
  const auto transform = [&](thread Acc &sums_of, uint f) __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < sums_of.get_capacity(); ++e) {
      if (!sums_of.is_valid_element(e)) continue;
      const auto index = sums_of.get_multidimensional_index(e);
      fold[uint(index[1]) * kBlock + sg * kColumns + uint(index[0])] = float(sums_of[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < kRows; r += TRELLIS_PREFILL_SIMDGROUPS) {
      const uint row = tile0 + f * kRows + r;
      if (f * kRows + r >= tile_live) break;
      float4 v;
#pragma unroll
      for (uint j = 0; j < 4; ++j) v[j] = fold[r * kBlock + j * 32 + lane];
      trellis_store_row<Out, Residual>(v, trellis_correction(tensor_code, sums + ulong(row) * blocks, blocks), scales,
                                       output_signs, local0, residual, output, ulong(row) * p.out_stride + block0,
                                       lane);
    }
  };
  transform(s0, 0);
  if (second) transform(s1, 1);
}

// Grid (the chunk's TRELLIS_PREFILL_ROWS-row tiles, its segments' output blocks), TRELLIS_PREFILL_THREADS threads.
// Bindings: the rotated rows (InputRotation), each segment's tiles, signs and row scales (GGUF_SEGMENTS), output, the
// residual (any buffer but for _r), then GgufTrellisParams; function constants GGUF_CONSTANT_FORMAT0-2 the codes, as
// the matrix tile's.
#define GGUF_PREFILL_TRELLIS(Name, Out, Residual, Split)                                                             \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],       \
                   device const bfloat *residual [[buffer(11)]], constant GgufTrellisParams &p [[buffer(12)]],        \
                   uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],          \
                   uint lane [[thread_index_in_simdgroup]]) {                                                         \
    alignas(16) threadgroup half stage[TRELLIS_OUTPUT_BLOCK * 64];   /* each simdgroup's 32 columns of a unit */                                                    \
    GGUF_SEGMENT_OF(group.y, p.cols, TRELLIS_OUTPUT_BLOCK);                                                           \
    trellis_prefill_tile<Out, Residual, Split>(input, reinterpret_cast<device const uint *>(w0),                       \
                                               reinterpret_cast<device const uint *>(w1),                              \
                                               reinterpret_cast<device const float *>(meta), residual, output, p, s,   \
                                               local, group.x, sg, lane, stage);                                       \
  }
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_a, bfloat, false, false)
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_a_f32, float, false, true)
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_a_sums, float, false, false)
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_r, bfloat, true, false)
#undef GGUF_PREFILL_TRELLIS
