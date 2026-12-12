#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/trellis.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// The matrix tile (kernels/decode/linear_gguf_matrix.metal): the column tile's geometry, GGUF_COLUMN_SPLITS
// simdgroups along K over the same GGUF_COLUMN_COLUMNS columns, whose simdgroups run matmul2d(16, 32, 16) on
// fragments of 16 rows instead of a lane's FMAs: each lane decodes the chunks its right-operand elements hold from the
// planes into registers (dequant_chunk) and MPP reads the rows from device memory, with no stage and no barrier in the
// K loop. A plan costs the 16 rows of each fragment its rows fill, so 3 rows cost what 16 do.
// Includers set `#pragma clang fp reassociate(off)` first.

constant constexpr ushort kMatrixStep = 16;
// The runs of four columns a row of a fragment's sums holds in a lane (MatmulLaneQuads).
constant constexpr ushort kMatrixRuns = GGUF_COLUMN_COLUMNS / MatmulLaneQuads::Stride;

// The tile's lanes hold their operands and sums where matmul2d(16, 32, 16) lays them out on Apple10 and Apple11
// (MatmulLaneQuads; Metal 4 MPP for macOS 26.4, gguf-projection checks it): lane (x, y) = MatmulLaneQuads::at(lane)
// holds right operand element 4j + i, column y + 8j, input x + i of the 16-input step. So in a 32-input group, chunk
// x / 4 of each of the lane's four columns holds its elements of both steps: pairs 0, 1 the first step's, pairs 2, 3
// the second's. Apple9's lanes hold no runs of four inputs (MatmulLanePairs), where these sums are wrong; no Apple9 GPU
// runs them: ops::Linear::addGgufMatrix refuses a plan of the tile on a family whose matmul lanes are not quads, and
// ops::selectMoe plans its passes by them (ops::MatmulLanes).

// A simdgroup's sums over the groups g_begin, g_begin + stride, ... below g_end of K of the 32 columns from `column0`
// for Rows rows of `x` (8 or whole 16-row fragments, read from device memory by MPP), fragment by fragment:
// fold(f, elements) for each, where elements(write) hands write(row, column,
// sum) the lane's sums of fragment f (row within the fragment), so the caller can meet its simdgroups' barriers around
// them. Every row's sums are its own. Per group a lane loads and decodes the chunk of each of its four columns its
// elements hold (dequant_chunk). Measured against this on a 12-core M6 (Inkling-2-Mini's k, o and k|v at 3 to 16
// rows): the rows loaded into the left operand from registers, live rows alone and the next group's chunks loaded
// ahead took 10-39% more time; the four lanes of a column set sharing its coefficients by simd_shuffle (each decoding
// one column's) 3% more over six formats, Q4_K 9-14%; simdgroups on contiguous K rather than interleaved 2.5% more;
// four plane addresses a lane rather than one 8% more.
template <class F, ushort Rows, class Fold>
inline void matrix_sums(device const bfloat *x, uint input_size, device uchar *w0, device uchar *w1, device uchar *meta,
                        uint column0, uint g_begin, uint g_end, uint stride, threadgroup half2 *tl, ushort lane,
                        Fold fold) {
  // A short tile reads eight rows. Q4_K holds both fragments of a 32-row tile in one accumulator,
  // preserving the two 16-input steps of each group. The 48-row tile consumes a whole group at once.
  static_assert(Rows == 8 || Rows == 16 || Rows == 32 || Rows == 48);
  constexpr bool split = Rows == 32 && F::Id != GGUF_FMT_Q4K;
  constexpr ushort height = split ? GGUF_FRAGMENT_ROWS : Rows, depth = Rows == 48 ? 32 : kMatrixStep;
  constexpr ushort batch = (height + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS;
  constexpr auto descriptor = matmul2d_descriptor(height, GGUF_COLUMN_COLUMNS, depth, false, true,
                                                  false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  // A step of one batch of fragments, a tensor of static extents at its offset (no bounds to check).
  device bfloat *rows = const_cast<device bfloat *>(x);
  const array<int, 2> strides{1, int(input_size)};
  const auto step = [&](uint input, ushort fi) __attribute__((always_inline)) {
    return tensor(rows + input + ulong(fi) * GGUF_FRAGMENT_ROWS * input_size, extents<int, depth, height>(), strides);
  };
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice = step(0, 0);
  // Cooperative tensors cannot be array elements. Only the split 32-row tile needs both accumulators.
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
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x / 4;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  // The lane's columns y + 8 j of the 32 from column0 (a multiple of 32) lie in one plane tile of QUANT_TILE_ROWS
  // ([N / 64][G][64][P]): one address a plane, column j's 8 j plane rows on.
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
      const typename F::Meta m = F::loadMeta(gm + 8 * j * F::MetaBytes);
      QuantCoef k;
      if constexpr (F::ScaleInChunk) k = F::coef(m, q); else k = F::coef(m, ushort(g % F::MetaGroups));
      half4 lo, hi;
      if constexpr (F::Id == GGUF_FMT_Q4K) {
        k.s *= 0x1p24f;
        dequant_linear_chunk<F>(q, k, lo, hi);
      } else dequant_chunk<F>(q, k, tl, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        if constexpr (depth == 32) first[16 + 4 * j + i] = hi[i];
        else second[4 * j + i] = hi[i];
      }
    }
    each([&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
      auto a = step(g * 32, fi);
      op.run(a, first, sums);
      if constexpr (depth == kMatrixStep) {
        auto b = step(g * 32 + kMatrixStep, fi);
        op.run(b, second, sums);
      }
    });
  }
  each([&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort f = 0; f < batch; ++f) {
      fold(fi + f, [&](auto write) __attribute__((always_inline)) {
#pragma unroll
        for (ushort e = 0; e < 16; ++e) {
          const uint2 offset = MatmulLaneQuads::offset(e, kMatrixRuns);
          if (offset.y >= height) continue;  // the padded half of an eight-row tile
          write(uint(coord.y + offset.y), uint(coord.x + offset.x), float(sums[f * 16 + e]));
        }
      });
    }
  });
}

// A simdgroup's sums of one 16-column strip of an oQh tensor of `code` (metal/abi/Trellis.h) for Rows rows of x, the
// rotated rows, in fragments of 16 and, staged, a last one of TRELLIS_LAST_ROWS where they leave it: the strip's 16 x 16
// tiles (FITQ order, kernels/common/trellis.h) hold corresponding words of four adjacent tiles side by side (K a
// multiple of 64), and the simdgroup walks units u of 64 inputs from u_begin by `stride`, each unit decoded once for
// every fragment (q - centre in half, or q - 126 for the codes up to T3, trellis_staged_centre) into the right operand
// of matmul2d(16, 16, 64), or of the last one's matmul2d(8, 16, 64): a lane's two (column, quad) pairs decode
// their quad of the unit's four tiles at once (trellis_bytes over uint4 words). In registers (!Staged, Apple10 and
// Apple11), lane (x, y) = MatmulLaneQuads::at decodes columns y + 8 j (j < 2) at quad x / 4, which are its operand
// elements 4 (2 t + j) + i, column y + 8 j and input 16 t + x + i; elsewhere a family's operand holds no runs of four
// inputs (Apple9's, inputs 8 apart) and the lanes decode into the simdgroup's `stage` ([column][input], 16 x 64 half),
// which the matmul reads (Staged), lane l columns l % 16 at quads 2 (l / 16) and the next. fold(fi, elements) as
// matrix_sums, columns within the strip. Split, x's rows have low parts at `low` (trellis_rotate_block), each unit's
// matmuls run on both.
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
  // A fragment's sums (no array of cooperative tensors); those past Fragments unused.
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
      // The next unit's decode overwrites the stage the matmuls read.
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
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

// trellis_strip_sums for `live` rows, GGUF_COLUMN_ROWS at most, with no matmul, which would compute a whole fragment:
// lane l sums column l % 16 over every second unit of [u_begin, u_end), from the (l / 16)-th on, its weights and sums in
// registers, and lanes l and l ^ 16 add theirs.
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
    half4 weights[16];   // weights[i]: the unit's inputs 4 i .. 4 i + 3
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
// A strip's sums over Rows rows (trellis_strip_sums), or, staged, over its `live` ones where Rows is GGUF_COLUMN_ROWS, a
// column a lane (trellis_strip_columns).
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

// One-pass gate/up sums of two tensors of the same format F over one fragment
// (Rows = 8 short tile or GGUF_FRAGMENT_ROWS = 16, kMaximumMatrixPairRows = 16),
// sharing the input rows loaded into L1 across both matmuls per 32-input group.
template <class F, ushort Rows, class Fold>
inline void matrix_sums_gate_up(device const bfloat *x, uint input_size,
                                device uchar *g_w0, device uchar *g_w1, device uchar *g_meta,
                                device uchar *u_w0, device uchar *u_w1, device uchar *u_meta,
                                uint column0, uint g_begin, uint g_end, uint stride, threadgroup half2 *tl,
                                ushort lane, Fold fold) {
  static_assert(Rows == 8 || Rows == GGUF_FRAGMENT_ROWS);
  constexpr auto descriptor = matmul2d_descriptor(Rows, GGUF_COLUMN_COLUMNS, kMatrixStep, false, true,
                                                  false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  device bfloat *rows = const_cast<device bfloat *>(x);
  const array<int, 2> strides{1, int(input_size)};
  const auto step = [&](uint input) __attribute__((always_inline)) {
    return tensor(rows + input, extents<int, kMatrixStep, Rows>(), strides);
  };
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice = step(0);
  auto g0 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
  auto u0 = op.template get_destination_cooperative_tensor<decltype(slice), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < g0.get_capacity(); ++e) {
    g0[e] = 0.0f;
    u0[e] = 0.0f;
  }
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x / 4;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column0 / QUANT_TILE_ROWS, plane_row = column0 % QUANT_TILE_ROWS + coord.y;
  const ulong row0 = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong rowm = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *gc0 = g_w0 + row0 * F::P0, *gc1 = g_w1 + row0 * F::P1, *gcm = g_meta + rowm * F::MetaBytes;
  device uchar *uc0 = u_w0 + row0 * F::P0, *uc1 = u_w1 + row0 * F::P1, *ucm = u_meta + rowm * F::MetaBytes;
  const auto decode_weights = [&](device uchar *c0, device uchar *c1, device uchar *cm, uint g) __attribute__((always_inline)) {
    device uchar *p0 = c0 + ulong(g) * QUANT_TILE_ROWS * F::P0;
    device uchar *p1 = c1 + ulong(g) * QUANT_TILE_ROWS * F::P1;
    device uchar *pm = cm + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const typename F::Chunk q = F::loadChunk(p0 + 8 * j * F::P0, p1 + 8 * j * F::P1, chunk);
      const typename F::Meta m = F::loadMeta(pm + 8 * j * F::MetaBytes);
      QuantCoef k;
      if constexpr (F::ScaleInChunk) k = F::coef(m, q); else k = F::coef(m, ushort(g % F::MetaGroups));
      half4 lo, hi;
      if constexpr (F::Id == GGUF_FMT_Q4K) {
        k.s *= 0x1p24f;
        dequant_linear_chunk<F>(q, k, lo, hi);
      } else dequant_chunk<F>(q, k, tl, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4 * j + i] = lo[i];
        second[4 * j + i] = hi[i];
      }
    }
  };
  for (uint g = g_begin; g < g_end; g += stride) {
    auto a = step(g * 32);
    auto b = step(g * 32 + kMatrixStep);
    decode_weights(gc0, gc1, gcm, g);
    op.run(a, first, g0);
    op.run(b, second, g0);
    decode_weights(uc0, uc1, ucm, g);
    op.run(a, first, u0);
    op.run(b, second, u0);
  }
  const auto emit = [&](ushort t, thread auto &sums) __attribute__((always_inline)) {
    fold(t, [&](auto write) __attribute__((always_inline)) {
#pragma unroll
      for (ushort e = 0; e < 16; ++e) {
        const uint2 offset = MatmulLaneQuads::offset(e, kMatrixRuns);
        if (offset.y >= Rows) continue;
        write(uint(coord.y + offset.y), uint(coord.x + offset.x), float(sums[e]));
      }
    });
  };
  emit(ushort(0), g0);
  emit(ushort(1), u0);
}
