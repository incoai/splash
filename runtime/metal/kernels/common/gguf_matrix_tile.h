#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/trellis.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// The matrix tile decodes weights into registers for matmul2d on 8-row (_m8) or 16-row fragments, with no stage and no
// barrier in the K loop. Includers set `#pragma clang fp reassociate(off)` first.

constant constexpr ushort kMatrixStep = 16;
// The runs of four columns that a lane holds of a row's sums.
constant constexpr ushort kMatrixRuns = GGUF_COLUMN_COLUMNS / MatmulLaneQuads::Stride;
// The short tile's rows (_m8 pipelines): quads 0 and 2 hold rows y < 8; quads 1 and 3 hold padding rows y + 8.
constant constexpr ushort kMatrixShortRows = 8;

static_assert(MatmulLaneQuads::Run == 4 && kMatrixRuns == 2, "a lane holds two runs of four columns a row");
static_assert(MatmulLaneQuads::elements(1, kMatrixRuns) == 16 && MatmulLaneQuads::elements(2, kMatrixRuns) == 16,
              "an 8-row and a 16-row destination both hold 16 elements a lane");
static_assert(MatmulLaneQuads::offset(0, kMatrixRuns).y < kMatrixShortRows &&
                  MatmulLaneQuads::offset(8, kMatrixRuns).y < kMatrixShortRows &&
                  MatmulLaneQuads::offset(4, kMatrixRuns).y >= kMatrixShortRows &&
                  MatmulLaneQuads::offset(12, kMatrixRuns).y >= kMatrixShortRows,
              "quads 0 and 2 hold rows below 8; quads 1 and 3 hold an 8-row destination's padding");

template <ushort Rows, class Sums, class Write>
inline void matrix_quads(thread Sums &sums, ushort f, ushort2 coord, Write write) {
  static_assert(Rows == kMatrixShortRows || Rows % GGUF_FRAGMENT_ROWS == 0);
#pragma unroll
  for (ushort q = 0; q < 4; ++q) {
    const uint2 offset = MatmulLaneQuads::offset(q * 4, kMatrixRuns);
    if (Rows == kMatrixShortRows && (q & 1)) continue;  // the padded half of an eight-row tile
    const ushort base = f * 16 + q * 4;
    write(uint(coord.y + offset.y), uint(coord.x + offset.x),
          float4(float(sums[base]), float(sums[base + 1]), float(sums[base + 2]), float(sums[base + 3])));
  }
}

// Lanes hold operands and sums where matmul2d puts them on Apple10 and Apple11 (MatmulLaneQuads). On Apple9 the sums
// would be wrong without an error, so its plans must refuse this tile.

// Sums groups g_begin, g_begin + stride, ... of K for the 32 columns from `column0`. For each fragment f it calls
// fold(f, elements), and elements(write) hands write(row, column, float4_sums) the lane's 4-column quad sums.
template <class F, ushort Rows, class Fold>
inline void matrix_sums(device const bfloat *x, uint input_size, device uchar *w0, device uchar *w1, device uchar *meta,
                        uint column0, uint g_begin, uint g_end, uint stride, threadgroup half2 *tl, ushort lane,
                        Fold fold) {
  // Each 32-input group runs one depth-32 matmul2d with a single right-input cooperative tensor. Q4_K holds both
  // fragments of a 32-row tile in one accumulator.
  static_assert(Rows == 8 || Rows == 16 || Rows == 32 || Rows == 48);
  constexpr bool split = Rows == 32 && F::Id != GGUF_FMT_Q4K;
  constexpr ushort height = split ? GGUF_FRAGMENT_ROWS : Rows, depth = 32;
  constexpr ushort batch = (height + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS;
  constexpr auto descriptor = matmul2d_descriptor(height, GGUF_COLUMN_COLUMNS, depth, false, true,
                                                  false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  // Static extents: no bounds to check.
  device bfloat *rows = const_cast<device bfloat *>(x);
  const array<int, 2> strides{1, int(input_size)};
  const auto step = [&](uint input, ushort fi) __attribute__((always_inline)) {
    return tensor(rows + input + ulong(fi) * GGUF_FRAGMENT_ROWS * input_size, extents<int, depth, height>(), strides);
  };
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice = step(0, 0);
  // Two variables because cooperative tensors cannot be array elements.
  auto s0 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    if constexpr (split) fn(ushort(1), s1);
  };
  each([&](ushort, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
  });
  // Right operand element 4 j + i is column y + 8 j, input x + i of the first 16 inputs; 16 + 4 j + i of the next 16.
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x / 4;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  // The lane's columns lie in one plane tile, so one address a plane serves all four.
  const uint plane_tile = column0 / QUANT_TILE_ROWS, plane_row = column0 % QUANT_TILE_ROWS + coord.y;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  for (uint g = g_begin; g < g_end; g += stride) {
    device uchar *g0 = c0 + ulong(g) * QUANT_TILE_ROWS * F::P0, *g1 = c1 + ulong(g) * QUANT_TILE_ROWS * F::P1,
                 *gm = cm + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const typename F::Chunk q = F::loadChunk(g0 + 8 * j * F::P0, g1 + 8 * j * F::P1, chunk);
      half4 lo, hi;
      dequant_chunk<F>(q, dequant_coef_at<F>(gm + 8 * j * F::MetaBytes, ushort(g % F::MetaGroups), q), tl, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        first[16 + 4 * j + i] = hi[i];
      }
    }
    each([&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
      auto a = step(g * 32, fi);
      op.run(a, first, sums);
    });
  }
  each([&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort f = 0; f < batch; ++f) {
      fold(fi + f, [&](auto write) __attribute__((always_inline)) { matrix_quads<height>(sums, f, coord, write); });
    }
  });
}

// Sums one 16-column strip of an oQh tensor, `stride` units of 64 inputs apart, decoding each unit once for all rows.
// Staged is for operands without runs of four inputs (Apple9); Split adds the rows' low parts, at `low`.
template <ushort Rows, bool Staged, bool Split, class Fold>
inline void trellis_strip_sums(device const bfloat *x, device const bfloat *low, uint input_size,
                               device const uint *strip, uint code, uint u_begin, uint u_end, uint stride, ushort lane,
                               threadgroup half *stage, Fold fold) {
  constexpr ushort kUnit = 64, kColumns = 16, Fragments = Rows / GGUF_FRAGMENT_ROWS, Last = Rows % GGUF_FRAGMENT_ROWS;
  static_assert(Fragments <= 4 && (!Last || (Staged && Last == TRELLIS_LAST_ROWS)), "fragments of 16 rows, then one of 8");
  constexpr auto descriptor = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kColumns, kUnit, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate),
                 last_descriptor = matmul2d_descriptor(TRELLIS_LAST_ROWS, kColumns, kUnit, false, true, false,
                                                       matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  matmul2d<last_descriptor, execution_simdgroup> last_op;
  device bfloat *rows = const_cast<device bfloat *>(x), *lows = const_cast<device bfloat *>(low);
  const array<int, 2> strides{1, int(input_size)};
  const auto unit_rows = [&](uint input, ushort fi) __attribute__((always_inline)) {
    return tensor(rows + input + ulong(fi) * GGUF_FRAGMENT_ROWS * input_size,
                  extents<int, kUnit, GGUF_FRAGMENT_ROWS>(), strides);
  };
  const auto unit_lows = [&](uint input, ushort fi) __attribute__((always_inline)) {
    return tensor(lows + input + ulong(fi) * GGUF_FRAGMENT_ROWS * input_size,
                  extents<int, kUnit, GGUF_FRAGMENT_ROWS>(), strides);
  };
  const auto last_rows = [&](device bfloat *from, uint input) __attribute__((always_inline)) {
    return tensor(from + input + ulong(Fragments) * GGUF_FRAGMENT_ROWS * input_size,
                  extents<int, kUnit, TRELLIS_LAST_ROWS>(), strides);
  };
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> staged(stage, dextents<int, 2>{kUnit, kColumns},
                                                                   array<int, 2>{1, kUnit});
  auto staged_right = staged.template slice<kUnit, kColumns>(0, 0);
  auto slice = unit_rows(0, 0);
  using Right = conditional_t<Staged, decltype(staged_right), decltype(right)>;
  using Acc = decltype(op.template get_destination_cooperative_tensor<decltype(slice), Right, float>());
  // Cooperative tensors cannot be array elements. The sums past Fragments stay unused.
#define TRELLIS_ACC op.template get_destination_cooperative_tensor<decltype(slice), Right, float>()
  Acc s0 = TRELLIS_ACC, s1 = TRELLIS_ACC, s2 = TRELLIS_ACC, s3 = TRELLIS_ACC;
#undef TRELLIS_ACC
  auto last = last_op.template get_destination_cooperative_tensor<decltype(last_rows(rows, 0)), Right, float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    if constexpr (Fragments > 0) fn(ushort(0), s0);
    if constexpr (Fragments > 1) fn(ushort(1), s1);
    if constexpr (Fragments > 2) fn(ushort(2), s2);
    if constexpr (Fragments > 3) fn(ushort(3), s3);
  };
  const auto zero = [&](ushort, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
  };
  each(zero);
  if constexpr (Last) zero(Fragments, last);
  const uint words = trellis_words(code);
  const half centre = trellis_staged_centre(code);
  for (uint u = u_begin; u < u_end; u += stride) {
    const auto unit = reinterpret_cast<device const uint4 *>(strip + ulong(u) * 4 * words);
    if constexpr (Staged) {
      const ushort column = lane % kColumns;
#pragma unroll
      for (ushort h = 0; h < 2; ++h) {
        const ushort quad = 2 * (lane / kColumns) + h;
        const uint4 bytes = trellis_bytes(unit, code, column, quad);
#pragma unroll
        for (ushort t = 0; t < 4; ++t)
          *reinterpret_cast<threadgroup half4 *>(stage + column * kUnit + 16 * t + 4 * quad) =
              trellis_half4(bytes[t], centre);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      each([&](ushort fi, thread Acc &sums) __attribute__((always_inline)) {
        auto a = unit_rows(u * kUnit, fi);
        op.run(a, staged_right, sums);
        if constexpr (Split) {
          auto b = unit_lows(u * kUnit, fi);
          op.run(b, staged_right, sums);
        }
      });
      if constexpr (Last) {
        auto a = last_rows(rows, u * kUnit);
        last_op.run(a, staged_right, last);
        if constexpr (Split) {
          auto b = last_rows(lows, u * kUnit);
          last_op.run(b, staged_right, last);
        }
      }
      // The next unit's decode overwrites the stage that the matmuls read.
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      // Right operand element 4 (2 t + j) + i is column y + 8 j, input 16 t + x + i.
      const ushort2 coord = MatmulLaneQuads::at(lane);
      const ushort quad = coord.x / 4;
#pragma unroll
      for (ushort j = 0; j < 2; ++j) {
        const uint4 bytes = trellis_bytes(unit, code, coord.y + 8 * j, quad);
#pragma unroll
        for (ushort t = 0; t < 4; ++t) {
          const half4 values = trellis_half4(bytes[t], centre);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) right[4 * (2 * t + j) + i] = values[i];
        }
      }
      each([&](ushort fi, thread Acc &sums) __attribute__((always_inline)) {
        auto a = unit_rows(u * kUnit, fi);
        op.run(a, right, sums);
        if constexpr (Split) {
          auto b = unit_lows(u * kUnit, fi);
          op.run(b, right, sums);
        }
      });
    }
  }
  const auto finish = [&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
    fold(fi, [&](auto write) __attribute__((always_inline)) {
#pragma unroll
      for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) continue;
        const auto index = sums.get_multidimensional_index(e);
        write(uint(index[1]), uint(index[0]), float(sums[e]));
      }
    });
  };
  each(finish);
  if constexpr (Last) finish(Fragments, last);
}

// At most GGUF_COLUMN_ROWS rows with no matmul, which would compute a whole fragment. Lanes l and l ^ 16 take
// alternate units of one column and add their sums.
template <bool Split, class Fold>
inline void trellis_strip_columns(device const bfloat *x, device const bfloat *low, uint input_size,
                                  device const uint *strip, uint code, uint live, uint u_begin, uint u_end, ushort lane,
                                  Fold fold) {
  const ushort column = lane % 16;
  const uint words = trellis_words(code);
  const half centre = trellis_staged_centre(code);
  float sums[GGUF_COLUMN_ROWS];
#pragma unroll
  for (ushort r = 0; r < GGUF_COLUMN_ROWS; ++r) sums[r] = 0.0f;
  for (uint u = u_begin + lane / 16; u < u_end; u += 2) {
    const auto unit = reinterpret_cast<device const uint4 *>(strip + ulong(u) * 4 * words);
    half4 weights[16];   // weights[i]: inputs 4 i to 4 i + 3 of the unit
#pragma unroll
    for (ushort quad = 0; quad < 4; ++quad) {
      const uint4 bytes = trellis_bytes(unit, code, column, quad);
#pragma unroll
      for (ushort t = 0; t < 4; ++t) weights[4 * t + quad] = trellis_half4(bytes[t], centre);
    }
#pragma unroll
    for (ushort r = 0; r < GGUF_COLUMN_ROWS; ++r) {
      if (r >= live) break;
      float sum = 0.0f;
#pragma unroll
      for (ushort part = 0; part < (Split ? 2 : 1); ++part) {
        const auto row = reinterpret_cast<device const uint4 *>((part ? low : x) + ulong(r) * input_size + u * 64);
#pragma unroll
        for (ushort i = 0; i < 16; ++i) {
          const uint4 eight = row[i / 2];
          const float4 a = float4(as_type<bfloat4>(i % 2 ? eight.zw : eight.xy)), w = float4(weights[i]);
          sum = sum + w.x * a.x;
          sum = sum + w.y * a.y;
          sum = sum + w.z * a.z;
          sum = sum + w.w * a.w;
        }
      }
      sums[r] += sum;
    }
  }
  fold(ushort(0), [&](auto write) __attribute__((always_inline)) {
#pragma unroll
    for (ushort r = 0; r < GGUF_COLUMN_ROWS; ++r) {
      const float sum = sums[r] + simd_shuffle_xor(sums[r], ushort(16));
      if (lane < 16) write(uint(r), uint(column), sum);
    }
  });
}
// `live` counts only where Rows is GGUF_COLUMN_ROWS.
template <ushort Rows, bool Staged, bool Split, class Fold>
inline void trellis_strip(device const bfloat *x, device const bfloat *low, uint input_size, device const uint *strip,
                          uint code, uint u_begin, uint u_end, uint stride, ushort lane, threadgroup half *stage,
                          uint live, Fold fold) {
  if constexpr (Rows == GGUF_COLUMN_ROWS) {
    static_assert(Staged, "column sums run where one simdgroup holds a strip");
    trellis_strip_columns<Split>(x, low, input_size, strip, code, live, u_begin, u_end, lane, fold);
  } else {
    trellis_strip_sums<Rows, Staged, Split>(x, low, input_size, strip, code, u_begin, u_end, stride, lane, stage, fold);
  }
}
