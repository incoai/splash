// The prefill tile of an oQh projection (metal/abi/Trellis.h): TRELLIS_PREFILL_ROWS rows by one output block. Each
// simdgroup stages two 16-column strips of its own, so only simdgroup barriers order its decodes and matmuls.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/trellis_tile.h"

constant constexpr ushort kTrellisPrefillColumns = TRELLIS_OUTPUT_BLOCK / TRELLIS_PREFILL_SIMDGROUPS;
constant constexpr ushort kTrellisPrefillFragment = TRELLIS_PREFILL_ROWS / 2;
static_assert(kTrellisPrefillColumns == 32, "a simdgroup stages two 16-column strips");

template <class Out, bool Residual>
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
  // An fp32 destination's rows carry their low parts (trellis_rotate_block Split).
  constexpr bool Split = is_same_v<Out, float>;
  device bfloat *rows = const_cast<device bfloat *>(input) + ulong(tile0) * K;
  device bfloat *lows = reinterpret_cast<device bfloat *>(const_cast<device uchar *>(bytes) + p.low_offset) + ulong(tile0) * K;
  auto x = tensor(rows, dextents<int, 2>{int(K), int(TRELLIS_PREFILL_ROWS)}, array<int, 2>{1, int(K)});
  auto x_low = tensor(lows, dextents<int, 2>{int(K), int(TRELLIS_PREFILL_ROWS)}, array<int, 2>{1, int(K)});
  constexpr auto descriptor = matmul2d_descriptor(kRows, kColumns, kUnit, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  // Written and read by this simdgroup alone.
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
  // The stage now holds each fragment's rows as [row][block column] floats.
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

// Grid (the chunk's row tiles, its segments' output blocks), TRELLIS_PREFILL_THREADS threads.
#define GGUF_PREFILL_TRELLIS(Name, Out, Residual)                                                                    \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],       \
                   device const bfloat *residual [[buffer(11)]], constant GgufTrellisParams &p [[buffer(12)]],        \
                   uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],          \
                   uint lane [[thread_index_in_simdgroup]]) {                                                         \
    alignas(16) threadgroup half stage[TRELLIS_OUTPUT_BLOCK * 64];   /* each simdgroup's 32 columns of a unit */                                                    \
    GGUF_SEGMENT_OF(group.y, p.cols, TRELLIS_OUTPUT_BLOCK);                                                           \
    trellis_prefill_tile<Out, Residual>(input, reinterpret_cast<device const uint *>(w0),                             \
                                        reinterpret_cast<device const uint *>(w1),                                    \
                                        reinterpret_cast<device const float *>(meta), residual, output, p, s, local,  \
                                        group.x, sg, lane, stage);                                                    \
  }
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_a, bfloat, false)
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_a_f32, float, false)
GGUF_PREFILL_TRELLIS(gguf_prefill_trellis_r, bfloat, true)
#undef GGUF_PREFILL_TRELLIS
