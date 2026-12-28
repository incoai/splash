// GEMMs of GGUF weights. Weights decode with FP32 group coefficients and round once to half, matching llama.cpp Metal
// dequantize.h / mul_mm.metal (MIT notice in THIRD_PARTY_NOTICES).

// Metal's fast math would otherwise reorder float sums. It must stand before the includes to cover them too.
#pragma clang fp reassociate(off)
#include "metal/abi/DenseLinear.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/row_walk.h"
#include "metal/kernels/common/split_reduce.h"

constant uint kStagedSplit [[function_constant(GGUF_CONSTANT_STAGED_SPLIT)]];
constant uint kStagedRows [[function_constant(GGUF_CONSTANT_STAGED_ROWS)]];
// The last partition to arrive adds the partials [split][rows][column] in split order. `first`: the simdgroup's row and
// column. Each threadgroup needs its own `counter`. `stage` is free and takes the arrival: a word of its own slows the loop.
template <uint Columns, uint Rows, uint Threads, class Acc, class Store>
inline void gguf_store_sums(thread Acc &acc, uint rows, uint splits, uint split, device coherent(device) float *partials,
                            device atomic_uint *counter, uint stride, uint column0, uint2 first, uint thread_index,
                            threadgroup void *stage, Store store) {
  // Without this barrier the driver of macOS 26.5 gives wrong rows. Every simdgroup must reach it.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!kStagedSplit) {
    gguf_elements(acc, [&](uint row, uint column, float v) { store(first.x + row, first.y + column, v); });
    return;
  }
  const auto at = [&](uint s, uint row, uint column) { return (ulong(s) * rows + row) * stride + column0 + column; };
  gguf_elements(acc, [&](uint row, uint column, float v) { partials[at(split, first.x + row, first.y + column)] = v; });
  if (!split_arrive_last(counter, splits, thread_index, static_cast<threadgroup uint *>(stage))) return;
  split_add<Columns, Rows, Threads>(
      splits, rows, thread_index, [&](uint s, uint row, uint column, uint) { return partials + at(s, row, column); }, store);
  split_release(counter, thread_index);
}
// Stores bf16(up) * silu(bf16(gate)). Partials are [split][Rows][2 * stride], the gate's first, a `counter` a simdgroup.
template <ushort Rows, class Acc>
inline void gguf_store_gate_up(thread Acc &gate, thread Acc &up, uint splits, uint split,
                               device coherent(device) float *partials, device atomic_uint *counter, uint stride,
                               uint column0, uint lane, threadgroup void *stage, device bfloat *output) {
  const auto store = [&](uint row, uint column, float g, float u) {
    output[ulong(row) * stride + column0 + column] = bfloat(float(bfloat(u)) * splash_silu(float(bfloat(g))));
  };
  // The barrier that macOS 26.5's driver needs after the matmuls.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto at = [&](uint s, uint row, uint column) {
    return (ulong(s) * Rows + row) * (2 * stride) + column0 + column;
  };
  const auto each = [&](auto take) __attribute__((always_inline)) {
#pragma unroll
    for (ushort i = 0; i < gate.get_capacity(); ++i) {
      if (!gate.is_valid_element(i)) continue;
      const auto index = gate.get_multidimensional_index(i);
      take(uint(index[1]), uint(index[0]), float(gate[i]), float(up[i]));
    }
  };
  if (!kStagedSplit) {
    each(store);
    return;
  }
  each([&](uint row, uint column, float g, float u) {
    partials[at(split, row, column)] = g;
    partials[at(split, row, column) + stride] = u;
  });
  if (!split_arrive_last(counter, splits, lane, static_cast<threadgroup uint *>(stage))) return;
  split_add<GGUF_STAGED_COLUMNS, Rows, GGUF_GATE_UP_THREADS, 2>(splits, Rows, lane, [&](uint s, uint row, uint column, uint t) {
    return partials + at(s, row, column) + t * stride;
  }, store);
  split_release(counter, lane);
}

// Prefill tile: row groups of any plan. store(row, column, sum) counts rows from the group's first and columns from the
// tile's. A dispatch sums all of K or one of `splits` partitions: as types, so that the unsplit kernels compile as if
// they knew no partitions. With the range as arguments their iq4xs sums were wrong under shader validation on Apple9.
struct GgufWholeK {
  uint begin(uint) const { return 0; }
  uint end(uint input_size) const { return input_size / GGUF_STAGED_STEP; }
};
struct GgufPartOfK {
  uint split, splits;
  uint begin(uint input_size) const { return split * (input_size / GGUF_STAGED_STEP / splits); }
  uint end(uint input_size) const { return (split + 1) * (input_size / GGUF_STAGED_STEP / splits); }
};
template <class F, ushort Rows, class Store, class Steps = GgufWholeK>
inline void gguf_prefill_rows(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                              uint input_size, uint origin, threadgroup half *stage, threadgroup half2 *tl,
                              uint simd_lane, uint simd_group, Store store, Steps steps = Steps()) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS;
  static_assert(Rows * Cols * sizeof(float) <= kStagedStages * sizeof(half), "the stages hold a simdgroup's sums");
  const uint column0 = simd_group * Cols;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, Cols, GGUF_STAGED_STEP>(input, input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, Rows, Cols, GGUF_STAGED_STEP>(input, w0, w1, meta, input_size, origin + column0, my, tl, simd_lane,
                                                     steps.begin(input_size), steps.end(input_size), steps.begin(input_size), acc);
  // The simdgroups take turns on all of the stages: with each lane storing sums from its own registers, shader
  // validation loses some of them. Read each sum at one place only, or it moves to slow thread memory.
  threadgroup float *sums = reinterpret_cast<threadgroup float *>(stage);
  for (uint turn = 0; turn < GGUF_TILE_COLUMNS / Cols; ++turn) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (turn != simd_group) continue;
    gguf_elements(acc, [&](uint row, uint column, float v) { sums[row * Cols + column] = v; });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = simd_lane; row < Rows; row += 32)
#pragma unroll
      for (ushort column = 0; column < Cols; ++column) store(row, column0 + column, sums[row * Cols + column]);
  }
}
// `origin` is the tile's first column in the planes. The two loops differ only in the rows their matmuls hold.
template <class F, class Store, class Steps = GgufWholeK>
inline void gguf_prefill_group(bool whole, device bfloat *input, device uchar *w0, device uchar *w1,
                               device uchar *meta, uint input_size, uint origin, threadgroup half *stage,
                               threadgroup half2 *tl, uint simd_lane, uint simd_group, Store store,
                               Steps steps = Steps()) {
  if (whole)
    gguf_prefill_rows<F, GGUF_PREFILL_GROUP_ROWS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane,
                                                  simd_group, store, steps);
  else
    gguf_prefill_rows<F, GGUF_PREFILL_SHORT_ROWS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane,
                                                  simd_group, store, steps);
}

template <class F> struct one_quant_format {
  template <class Body> void operator()(uint, Body body) const { body(F()); }
};
constant uint kDecodeEpilogue [[function_constant(GGUF_CONSTANT_DECODE_EPILOGUE)]];
// `Team` simdgroups share the rows of 32 columns; the stage holds `Stages` steps.
template <ushort Rows, ushort Simdgroups> struct FragmentTile {
  static constexpr constant ushort Columns = GGUF_STAGED_COLUMNS, Most = Rows * Simdgroups, Team = Simdgroups,
                                   Stages = 2 * Simdgroups;
  static StagedFragments<Rows> sums(uint lane, uint live) {
    return {{}, sgmatrix::lane_map(lane), live / 8};
  }
  template <class F, class Acc>
  static void accumulate(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size,
                         uint origin, threadgroup half *stage, threadgroup half2 *tl, uint lane, uint part, uint begin,
                         uint end, thread Acc &acc) {
    gguf_fragment_steps<F, Simdgroups>(input, w0, w1, meta, input_size, origin, stage, tl, lane, part, begin, end, acc);
  }
};
template <class Tile> constant constexpr uint kDecodeStage = Tile::Stages * Tile::Columns * GGUF_STAGED_STEP;
// Threadgroup (column tile, K partition, row group) of a decode tile; each row group has its own partials and counters.
// Padding rows are computed and thrown away; a row has the same bits at every tile height.
template <class Tile, class Formats, class Store>
inline void gguf_decode_tile(uint format, Formats formats, device bfloat *input, device uchar *w0, device uchar *w1,
                             device uchar *meta, uint input_size, uint splits, uint3 group, uint stride, uint column0,
                             device coherent(device) float *partials, device atomic_uint *counters, uint simd_lane,
                             uint simd_group, threadgroup half *stage, threadgroup half2 *tl, Store store) {
  constexpr ushort Team = Tile::Team, Columns = Tile::Columns, Threads = Team * Columns;
  const uint rows = kStagedRows, group_row = group.z * rows, part = simd_group % Team,
             part_rows = (rows / 8 + Team - 1) / Team * 8, side = simd_group / Team,
             thread_index = simd_group * 32 + simd_lane;
  // The walk of an unsplit tile's steps is constant, which leaves the loop registers.
  const uint per = input_size / GGUF_STAGED_STEP / (kStagedSplit ? splits : 1),
             begin = kStagedSplit ? group.y * per : 0, end = begin + per;
  // The offsets are taken past the first group alone: computed in every dispatch, shader validation rejects valid loads
  // and they read as zero.
  if (group.z != 0) {
    input += ulong(group_row) * input_size;
    partials += ulong(group_row) * splits * stride;
    counters += group.z * (stride / Columns);
  }
  const uint2 first(part * part_rows, side * GGUF_STAGED_COLUMNS);
  const uint origin = group.x * Columns + first.y;
  threadgroup half *my = stage + first.y * Tile::Stages * GGUF_STAGED_STEP;
  input += first.x * input_size;
  auto acc = Tile::sums(simd_lane, part + 1 < Team ? part_rows : rows - (Team - 1) * part_rows);
  gguf_zero(acc);
  formats(format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, thread_index, Threads);
    Tile::template accumulate<F>(input, w0, w1, meta, input_size, origin, my, tl, simd_lane, part, begin, end, acc);
  });
  gguf_store_sums<Columns, Tile::Most, Threads>(
      acc, rows, splits, group.y, partials, counters + column0 / Columns, stride, column0, first, thread_index, stage,
      [&](uint row, uint column, float v) { store(group_row + row, column, v); });
}
template <class F, class Tile>
kernel void gguf_decode(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                        device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],
                        device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                        device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                        uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  alignas(uint) threadgroup half stage[kDecodeStage<Tile>];
  const uint column0 = p.out_offset + group.x * Tile::Columns;
  gguf_decode_tile<Tile>(F::Id, one_quant_format<F>(), input, w0, w1, meta, p.input_size, p.splits, group,
                         p.out_stride, column0, partials, counters, simd_lane, simd_group, stage, tl,
                         [&](uint row, uint column, float v) {
    gguf_decode_store(output, v, aux, ulong(row) * p.out_stride + column0 + column, kDecodeEpilogue);
  });
}
using GgufDecodeKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device bfloat *,
                              device coherent(device) float *, device atomic_uint *, device bfloat *,
                              constant GgufDecodeParams &, uint3, uint, uint);
using FragmentTile1 = FragmentTile<GGUF_FRAGMENT_SIMDGROUP_ROWS, 1>;
using FragmentTile2 = FragmentTile<GGUF_ROW_GROUP_ROWS / 2, 2>;
#define GGUF_DECODE_TILES(TILE, ...)                                                                               \
  TILE(s1, FragmentTile1, __VA_ARGS__) TILE(s2, FragmentTile2, __VA_ARGS__)
static_assert(gguf_fragment_simdgroups(GGUF_ROW_GROUP_ROWS) == 2, "two simdgroups share the highest tile");
#define GGUF_DECODE(tile, Tile, F, f) \
  template [[host_name("gguf_decode_" #f "_" #tile)]] kernel GgufDecodeKernel gguf_decode<F, Tile>;
#define GGUF_DECODE_FORMAT(F, f) GGUF_DECODE_TILES(GGUF_DECODE, F, f)
QUANT_FORMATS(GGUF_DECODE_FORMAT)
GGUF_DECODE_FORMAT(FmtQ4KUniform, q4ku)
#undef GGUF_DECODE_FORMAT
#undef GGUF_DECODE

// A fused projection: the column tile picks its segment, whose format picks the decode. These stay plain kernels, as
// templates compile worse, and a pipeline decodes only its own segments' formats, or it takes seconds to build.
#define GGUF_DECODE_FUSED(tile, Tile, ...)                                                                          \
  kernel void gguf_decode_fused_##tile(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                          \
                                       device bfloat *output [[buffer(10)]],                                      \
                                       device coherent(device) float *partials [[buffer(11)]],                    \
                                       device atomic_uint *counters [[buffer(12)]],                               \
                                       constant GgufDecodeFusedParams &p [[buffer(13)]],                          \
                                       uint3 group [[threadgroup_position_in_grid]],                              \
                                       uint simd_lane [[thread_index_in_simdgroup]],                              \
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {                      \
    alignas(uint) threadgroup half stage[kDecodeStage<Tile>];                                                     \
    threadgroup half2 tl[kQuantPairTableEntries];                                                                 \
    GGUF_SEGMENT_OF(group.x, p.cols, Tile::Columns);                                                              \
    const uint column0 = p.offset[s] + local * Tile::Columns;                                                     \
    gguf_decode_tile<Tile>(p.fmt[s], fused_formats(), input, w0, w1, meta, p.input_size, p.splits,                  \
                           uint3(local, group.yz), p.out_stride, column0, partials, counters, simd_lane, simd_group, \
                           stage, tl, [&](uint row, uint column, float v) {                                         \
      output[ulong(row) * p.out_stride + column0 + column] = bfloat(v);                                           \
    });                                                                                                           \
  }
GGUF_DECODE_TILES(GGUF_DECODE_FUSED, )
#undef GGUF_DECODE_FUSED
#undef GGUF_DECODE_TILES

// Skips what a view of a wider weight's leading inputs leaves unread in the plane tiles before `origin`.
template <class F>
inline void gguf_leading_planes(thread device uchar *&w0, thread device uchar *&w1, thread device uchar *&meta, uint origin,
                                uint input_size, uint plane_input_size) {
  const uint groups = input_size / 32, plane_groups = plane_input_size / 32;
  const ulong before = ulong(origin / QUANT_TILE_ROWS) * QUANT_TILE_ROWS, unread = before * (plane_groups - groups);
  w0 += unread * F::P0;
  w1 += unread * F::P1;
  meta += before * (plane_groups / F::MetaGroups - groups / F::MetaGroups) * F::MetaBytes;
}
#define GGUF_PREFILL_THREAD                                                                                        \
  uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],                              \
      uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]
#define GGUF_PREFILL_TABLES(F)                                                                                     \
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                     \
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);                                       \
  alignas(float) threadgroup half stage[kStagedStages]
// Grid (column tiles of up to three segments, each by the plan's row groups). Offsets are taken past the first group
// alone, or shader validation reads row 0 as zero.
#define GGUF_PREFILL(F, f, ep, Ep, Out)                                                                            \
  kernel void gguf_prefill_##f##_##ep(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                         \
                                      device Out *output [[buffer(10)]], device bfloat *aux [[buffer(11)]],        \
                                      constant GgufPrefillParams &params [[buffer(12)]], GGUF_PREFILL_THREAD) {    \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                       \
    const uint whole_groups = params.whole_groups;                                                                 \
    const uint2 at = row_group_walk(group.x, grid.x, gguf_prefill_groups(p.rows, whole_groups), params.walk);      \
    GGUF_SEGMENT_OF(at.x, p.cols, GGUF_TILE_COLUMNS);                                                              \
    const uint origin = local * GGUF_TILE_COLUMNS, column0 = p.offset[s] + origin;                                 \
    if (at.y != 0) {                                                                                               \
      const ulong first = gguf_prefill_group_row(at.y, whole_groups);                                              \
      input += first * p.input_size;                                                                               \
      output += first * p.out_stride;                                                                              \
      aux += first * p.out_stride;                                                                                 \
    }                                                                                                              \
    if (Ep == EpResidual) gguf_leading_planes<F>(w0, w1, meta, origin, p.input_size, params.plane_input_size);     \
    gguf_prefill_group<F>(at.y < whole_groups, input, w0, w1, meta, p.input_size, origin, stage, tl, simd_lane,    \
                          simd_group, [&](uint row, uint column, float v) {                                        \
                            const ulong o = ulong(row) * p.out_stride + column0 + column;                          \
                            output[o] = gguf_epilogue<Ep, Out>(v, aux, o);                                         \
                          });                                                                                      \
  }
#define GGUF_PREFILL_FORMAT(F, f)                                                                                  \
  GGUF_PREFILL(F, f, a, EpNone, bfloat) GGUF_PREFILL(F, f, a_f32, EpNone, float)                                   \
  GGUF_PREFILL(F, f, r, EpResidual, bfloat) GGUF_PREFILL(F, f, g, EpUpWithGate, bfloat)                            \
  GGUF_PREFILL(F, f, c, EpClampedSquare, bfloat)
QUANT_FORMATS(GGUF_PREFILL_FORMAT)
GGUF_PREFILL_FORMAT(FmtQ4KUniform, q4ku)
#undef GGUF_PREFILL_FORMAT
// A vocabulary head's split planes, and the leading ones alone.
#define GGUF_PREFILL_SPLIT_FORMAT(F, f)                                                                            \
  GGUF_PREFILL(FmtSplitWhole<F>, f##_split, a_f32, EpNone, float)                                                  \
  GGUF_PREFILL(FmtSplitLeading<F>, f##_leading, a_f32, EpNone, float)
QUANT_SPLIT_FORMATS(GGUF_PREFILL_SPLIT_FORMAT)
#undef GGUF_PREFILL_SPLIT_FORMAT
#undef GGUF_PREFILL

// gguf_prefill_<format>_a over partitions of K (grid.y; ops::prefillSplits), for a projection of few columns and a long K.
// The last partition of a row group to arrive adds the fp32 sums, [splits][group rows][destination column] after the
// groups before it. A kernel a format: one that picked its format at run time summed Q4_1 and MLX 4-bit wrongly under
// shader validation on Apple9.
#define GGUF_PREFILL_SPLIT(F, f)                                                                                       \
  kernel void gguf_prefill_split_##f(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                                \
                                     device bfloat *output [[buffer(10)]],                                             \
                                     device coherent(device) float *partials [[buffer(11)]],                           \
                                     device atomic_uint *counters [[buffer(12)]],                                      \
                                     constant GgufPrefillSplitParams &params [[buffer(13)]], GGUF_PREFILL_THREAD) {    \
    GGUF_PREFILL_TABLES(F);                                                                                            \
    threadgroup uint arrival;                                                                                          \
    constant GgufPrefillSegmentsParams &p = params.plan.segments;                                                      \
    const uint whole_groups = params.plan.whole_groups, splits = params.splits;                                        \
    const uint2 tile = row_group_walk(group.x, grid.x, gguf_prefill_groups(p.rows, whole_groups), params.plan.walk);   \
    GGUF_SEGMENT_OF(tile.x, p.cols, GGUF_TILE_COLUMNS);                                                                \
    const uint origin = local * GGUF_TILE_COLUMNS, column0 = p.offset[s] + origin;                                     \
    const bool whole = tile.y < whole_groups;                                                                          \
    const uint group_rows = whole ? GGUF_PREFILL_GROUP_ROWS : GGUF_PREFILL_SHORT_ROWS;                                 \
    if (tile.y != 0) {                                                                                                 \
      const ulong first = gguf_prefill_group_row(tile.y, whole_groups);                                                \
      input += first * p.input_size;                                                                                   \
      output += first * p.out_stride;                                                                                  \
      partials += first * splits * p.out_stride;                                                                       \
    }                                                                                                                  \
    const auto partial = [&](uint split, uint row, uint column) {                                                      \
      return (ulong(split) * group_rows + row) * p.out_stride + column0 + column;                                      \
    };                                                                                                                 \
    gguf_prefill_group<F>(whole, input, w0, w1, meta, p.input_size, origin, stage, tl, simd_lane, simd_group,          \
                          [&](uint row, uint column, float v) { partials[partial(group.y, row, column)] = v; },        \
                          GgufPartOfK{group.y, splits});                                                               \
    const uint thread_index = simd_group * 32 + simd_lane;                                                             \
    device atomic_uint *counter = counters + (tile.y * p.out_stride + column0) / GGUF_TILE_COLUMNS;                    \
    if (!split_arrive_last(counter, splits, thread_index, &arrival)) return;                                           \
    const auto at = [&](uint split, uint row, uint column, uint) { return partials + partial(split, row, column); };   \
    const auto store = [&](uint row, uint column, float v) { output[ulong(row) * p.out_stride + column0 + column] = bfloat(v); }; \
    if (whole) split_add<GGUF_TILE_COLUMNS, GGUF_PREFILL_GROUP_ROWS, GGUF_STAGED_THREADS>(splits, group_rows, thread_index, at, store); \
    else split_add<GGUF_TILE_COLUMNS, GGUF_PREFILL_SHORT_ROWS, GGUF_STAGED_THREADS>(splits, group_rows, thread_index, at, store); \
    split_release(counter, thread_index);                                                                              \
  }
QUANT_FORMATS(GGUF_PREFILL_SPLIT)
GGUF_PREFILL_SPLIT(FmtQ4KUniform, q4ku)
#undef GGUF_PREFILL_SPLIT

// The plain tile over segments of several formats, in one dispatch.
kernel void gguf_prefill_fused(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]],
                               constant GgufPrefillFusedParams &p [[buffer(11)]], GGUF_PREFILL_THREAD) {
  threadgroup half2 tl[kQuantPairTableEntries];
  alignas(float) threadgroup half stage[kStagedStages];
  const uint whole_groups = p.whole_groups;
  const uint2 at = row_group_walk(group.x, grid.x, gguf_prefill_groups(p.rows, whole_groups), p.walk);
  GGUF_SEGMENT_OF(at.x, p.cols, GGUF_TILE_COLUMNS);
  const uint origin = local * GGUF_TILE_COLUMNS, column0 = p.offset[s] + origin;
  if (at.y != 0) {
    const ulong first = gguf_prefill_group_row(at.y, whole_groups);
    input += first * p.input_size;
    output += first * p.out_stride;
  }
  fused_formats()(p.fmt[s], [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    gguf_prefill_group<F>(at.y < whole_groups, input, w0, w1, meta, p.input_size, origin, stage, tl, simd_lane, simd_group,
                          [&](uint row, uint column, float v) {
                            output[ulong(row) * p.out_stride + column0 + column] = bfloat(v);
                          });
  });
}

// Four simdgroups share one stage of 64 columns; those past the plan's rows still help to fill it.
#define GGUF_PREFILL_SHARED(F, f, ep, Ep, Out)                                                                     \
  kernel void gguf_prefill_shared_##f##_##ep(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                  \
                                             device Out *output [[buffer(10)]], device bfloat *aux [[buffer(11)]], \
                                             constant GgufPrefillParams &params [[buffer(12)]],                    \
                                             uint2 group [[threadgroup_position_in_grid]],                         \
                                             uint simd_lane [[thread_index_in_simdgroup]],                         \
                                             uint simd_group [[simdgroup_index_in_threadgroup]]) {                 \
    constexpr ushort Rows = GGUF_PREFILL_SHARED_SIMDGROUP_ROWS, Cols = GGUF_TILE_COLUMNS,                          \
                     KS = GGUF_PREFILL_SHARED_STEP;                                                                \
    static_assert(F::Kind != QuantCodebook, "a format of 8 bits and more reads no pair table");                    \
    threadgroup half2 tl[1];                                                                                       \
    threadgroup half stage[2 * Cols * KS];                                                                         \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                       \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint origin = local * GGUF_TILE_COLUMNS, column0 = p.offset[s] + origin,                                 \
               first = group.x * GGUF_PREFILL_SHARED_ROWS + simd_group * Rows;                                     \
    const bool owns_rows = first < p.rows;                                                                         \
    if (first != 0) {                                                                                              \
      input += ulong(first) * p.input_size;                                                                        \
      output += ulong(first) * p.out_stride;                                                                       \
      aux += ulong(first) * p.out_stride;                                                                          \
    }                                                                                                              \
    if (Ep == EpResidual) gguf_leading_planes<F>(w0, w1, meta, origin, p.input_size, params.plane_input_size);     \
    auto acc = staged_accumulator<Rows, Cols, KS>(input, p.input_size, stage);                                     \
    gguf_zero(acc);                                                                                                \
    gguf_staged_steps<F, Rows, Cols, KS, GGUF_PREFILL_SHARED_THREADS>(                                             \
        input, w0, w1, meta, p.input_size, origin, stage, tl, simd_group * 32 + simd_lane, 0, p.input_size / KS, 0, \
        owns_rows, acc);                                                                                           \
    if (!owns_rows) return;                                                                                        \
    gguf_elements(acc, [&](uint row, uint column, float v) {                                                       \
      const ulong o = ulong(row) * p.out_stride + column0 + column;                                                \
      output[o] = gguf_epilogue<Ep, Out>(v, aux, o);                                                               \
    });                                                                                                            \
  }
#define GGUF_PREFILL_SHARED_FORMAT(F, f)                                                                           \
  GGUF_PREFILL_SHARED(F, f, a, EpNone, bfloat) GGUF_PREFILL_SHARED(F, f, a_f32, EpNone, float)                     \
  GGUF_PREFILL_SHARED(F, f, r, EpResidual, bfloat) GGUF_PREFILL_SHARED(F, f, g, EpUpWithGate, bfloat)              \
  GGUF_PREFILL_SHARED(F, f, c, EpClampedSquare, bfloat)
QUANT_WIDE_FORMATS(GGUF_PREFILL_SHARED_FORMAT)
#undef GGUF_PREFILL_SHARED_FORMAT
#define GGUF_PREFILL_SHARED_SPLIT_FORMAT(F, f) GGUF_PREFILL_SHARED(FmtSplitWhole<F>, f##_split, a_f32, EpNone, float)
QUANT_SPLIT_FORMATS(GGUF_PREFILL_SHARED_SPLIT_FORMAT)
#undef GGUF_PREFILL_SHARED_SPLIT_FORMAT
#undef GGUF_PREFILL_SHARED

// A hyper-connection mix's up projection that applies the mix at once, so that no gate rows reach memory.
// normalized(row, column, stream) gives four values from `column` on.
constant constexpr ushort kMixColumns = GGUF_STAGED_COLUMNS / HYPER_CONNECTION_MAXIMUM_STREAMS;
template <class F, ushort Rows, class Normalized>
__attribute__((always_inline)) inline void gguf_prefill_mix_rows(
    device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, Normalized normalized,
    device bfloat *output, uint input_size, uint width, uint column0, uint rows, threadgroup half *stage,
    threadgroup half2 *tl, uint lane) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  static_assert(Rows * Cols <= kStagedSimdgroupStage, "a group's gates fit in its simdgroup's stages");
  const uint hidden = width / HYPER_CONNECTION_MAXIMUM_STREAMS;
  auto acc = staged_accumulator<Rows, Cols, KS>(input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_group_steps<F, Rows, kMixColumns>(input, w0, w1, meta, input_size, column0, hidden, stage, tl, lane, acc);
  threadgroup bfloat *gates = reinterpret_cast<threadgroup bfloat *>(stage);
  // Without a threadgroup barrier here the driver of macOS 26.5 gives wrong rows.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gguf_elements(acc, [&](uint row, uint column, float v) { gates[row * Cols + column] = bfloat(v); });
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < rows * kMixColumns / 4; i += 32) {
    const uint row = i / (kMixColumns / 4), column = i % (kMixColumns / 4) * 4;
    float4 sum = 0.0f;
    for (uint s = 0; s < HYPER_CONNECTION_MAXIMUM_STREAMS; ++s)
      sum = hyper_mix_accum(sum, normalized(row, column0 + column, s),
                            float4(*reinterpret_cast<threadgroup bfloat4 *>(gates + row * Cols + s * kMixColumns + column)));
    *reinterpret_cast<device bfloat4 *>(output + ulong(row) * hidden + column0 + column) = hyper_mix_finish(sum);
  }
}
// Grid (hidden columns / (2 kMixColumns), each by the plan's row groups); p.out_stride is the streams' width.
template <class F, class Normalized>
__attribute__((always_inline)) inline void gguf_prefill_mix(
    device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device bfloat *output,
    Normalized normalized, constant GgufPrefillMixParams &params, uint x, uint grid, uint simd_group, uint simd_lane,
    threadgroup half *stage, threadgroup half2 *tl) {
  constant GgufColumnParams &p = params.column;
  const uint whole_groups = params.whole_groups;
  const uint2 at = row_group_walk(x, grid, gguf_prefill_groups(p.rows, whole_groups), params.walk);
  const uint first = gguf_prefill_group_row(at.y, whole_groups), column0 = (2 * at.x + simd_group) * kMixColumns;
  const auto mix = [&](auto rows) __attribute__((always_inline)) {
    constexpr ushort Rows = decltype(rows)::value;
    gguf_prefill_mix_rows<F, Rows>(
        input + ulong(first) * p.input_size, w0, w1, meta,
        [&](uint row, uint column, uint s) __attribute__((always_inline)) { return normalized(first + row, column, s); },
        output + ulong(first) * (p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS), p.input_size, p.out_stride, column0,
        min(p.rows - first, uint(Rows)), stage + simd_group * kStagedSimdgroupStage, tl, simd_lane);
  };
  if (at.y < whole_groups) mix(integral_constant<ushort, GGUF_PREFILL_GROUP_ROWS>());
  else mix(integral_constant<ushort, GGUF_PREFILL_SHORT_ROWS>());
}
#define GGUF_PREFILL_MIX_ARGS                                                                                      \
  device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],             \
      device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]]
// A kernel for each format: macOS 27.3 compiles this tile to slower code where a function constant names the format.
#define GGUF_PREFILL_MIX(F, f)                                                                                     \
  kernel void gguf_prefill_##f##_u(GGUF_PREFILL_MIX_ARGS, device const bfloat *rows [[buffer(5)]],                \
                                   constant GgufPrefillMixParams &params [[buffer(6)]], GGUF_PREFILL_THREAD) {     \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint width = params.column.out_stride, hidden = width / HYPER_CONNECTION_MAXIMUM_STREAMS;                \
    gguf_prefill_mix<F>(input, w0, w1, meta, output, [&](uint row, uint column, uint s) __attribute__((always_inline)) { \
      return float4(*reinterpret_cast<device const bfloat4 *>(rows + ulong(row) * width + s * hidden + column));   \
    }, params, group.x, grid.x, simd_group, simd_lane, stage, tl);                                                 \
  }
QUANT_FORMATS(GGUF_PREFILL_MIX)
GGUF_PREFILL_MIX(FmtQ4KUniform, q4ku)
#undef GGUF_PREFILL_MIX
// Over the bf16 streams of a coded norm, which left no normalized rows, plus a block output yet to be added.
template <bool Adds>
kernel void gguf_prefill_q80_u_streams(
    GGUF_PREFILL_MIX_ARGS, device const bfloat *streams [[buffer(5)]], device const float *norm [[buffer(6)]],
    device const uchar *codes [[buffer(7)]], device const bfloat *branch [[buffer(8)]],
    device const float *branch_weights [[buffer(9)]], constant GgufPrefillMixParams &params [[buffer(10)]],
    GGUF_PREFILL_THREAD) {
  GGUF_PREFILL_TABLES(FmtQ80);
  const uint width = params.column.out_stride, hidden = width / HYPER_CONNECTION_MAXIMUM_STREAMS;
  device const float *inverses =
      reinterpret_cast<device const float *>(codes + hyper_code_inverses(width, params.column.rows));
  gguf_prefill_mix<FmtQ80>(input, w0, w1, meta, output, [&](uint row, uint column, uint s) __attribute__((always_inline)) {
    const uint of_stream = row * HYPER_CONNECTION_MAXIMUM_STREAMS + s, value = s * hidden + column;
    float4 x = float4(*reinterpret_cast<device const bfloat4 *>(streams + ulong(row) * width + value));
    if (Adds) {
      const float4 added = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * hidden + column));
      x = float4(bfloat4(hyper_combined(x, added, branch_weights[of_stream])));
    }
    return x * *reinterpret_cast<device const float4 *>(norm + value) * inverses[of_stream];
  }, params, group.x, grid.x, simd_group, simd_lane, stage, tl);
}
template [[host_name("gguf_prefill_q80_u_streams")]] kernel decltype(gguf_prefill_q80_u_streams<false>)
    gguf_prefill_q80_u_streams<false>;
template [[host_name("gguf_prefill_q80_u_streams_branch")]] kernel decltype(gguf_prefill_q80_u_streams<true>)
    gguf_prefill_q80_u_streams<true>;
#undef GGUF_PREFILL_MIX_ARGS

// Dense projections, which store the plan's rows alone.
#define GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output)                                                             \
  kernel void gguf_prefill_##f##_dense##ep(                                                                       \
      device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],         \
      device uchar *meta [[buffer(3)]], device Output *output [[buffer(4)]],                                      \
      device const bfloat *bias [[buffer(5)]], device const bfloat *scale [[buffer(6)]],                          \
      constant DenseLinearParams &p [[buffer(7)]], GGUF_PREFILL_THREAD) {                                          \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint whole_groups = gguf_prefill_most_whole_groups(p.rows);                                              \
    const uint2 at = row_group_walk(group.x, grid.x, gguf_prefill_groups(p.rows, whole_groups), 2);                \
    const uint first = gguf_prefill_group_row(at.y, whole_groups), origin = at.x * GGUF_TILE_COLUMNS;              \
    device Output *out = output + ulong(first) * p.output_size + origin;                                           \
    gguf_prefill_group<F>(at.y < whole_groups, input + ulong(first) * p.input_size, w0, w1, meta, p.input_size,    \
                          origin, stage, tl, simd_lane, simd_group, [&](uint row, uint column, float v) {          \
                            if (first + row < p.rows)                                                              \
                              dense_epilogue_store<Epilogue>(v, bias, scale, out + ulong(row) * p.output_size + column, \
                                                             origin + column);                                     \
                          });                                                                                      \
  }
#define GGUF_PREFILL_DENSE_FORMAT(F, f)                                                                            \
  GGUF_PREFILL_DENSE(F, f, , DenseNone, bfloat)                                                                    \
  GGUF_PREFILL_DENSE(F, f, _gelu_tanh, DenseGeluTanh, bfloat)                                                      \
  GGUF_PREFILL_DENSE(F, f, _gelu_erf, DenseGeluErf, bfloat)                                                        \
  GGUF_PREFILL_DENSE(F, f, _silu_gated, DenseSiluGated, bfloat)                                                    \
  GGUF_PREFILL_DENSE(F, f, _residual, DenseResidual, float)                                                        \
  GGUF_PREFILL_DENSE(F, f, _scaled_residual, DenseScaledResidual, float)
QUANT_DENSE_FORMATS(GGUF_PREFILL_DENSE_FORMAT)
#undef GGUF_PREFILL_DENSE_FORMAT
#undef GGUF_PREFILL_DENSE
#undef GGUF_PREFILL_TABLES
#undef GGUF_PREFILL_THREAD

// Int8 decode of rotated two-bit projections: codes q staged as q - 1, int8 rows with one scale a row and rotation
// block. Int32 sums are exact within a block, so a tile must start at its block's first step.

// Must run before the walk's load moves the column's meta to the next block.
template <class F>
inline void gguf_int8_stage(thread const StagedColumn<F> &column, uint step, threadgroup char *stage,
                            threadgroup float *d, uint lane) {
  static_assert(F::Kind == QuantLinear && F::Zero == 1 && F::P0 == 8 && F::P1 == 0,
                "the int8 stage takes two-bit codes of value d (q - 1)");
  threadgroup uint *dst = (threadgroup uint *)(stage + lane * GGUF_STAGED_STEP);
#pragma unroll
  for (ushort e = 0; e < 4; ++e) {
    dst[e] = (((column.packed.a.x >> (2 * e)) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u;
    dst[4 + e] = (((column.packed.a.y >> (2 * e)) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u;
  }
  if (step % F::MetaGroups == F::MetaGroups - 1) d[lane] = F::coef(column.hdr, 0).s.x;
}
// sums += acc * d[column] * s[row][block]. Element i is the same place in `acc` and `sums`.
template <class Acc, class Sums>
inline void gguf_int8_fold(thread Acc &acc, thread Sums &sums, threadgroup const float *d, device const float *s,
                           uint blocks, uint block) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto index = acc.get_multidimensional_index(i);
      sums[i] = fma(float(acc[i]), d[index[0]] * s[uint(index[1]) * blocks + block], float(sums[i]));
    }
    acc[i] = 0;
  }
}
// Input is [Rows][K] int8, then the rows' scales.
template <ushort Rows> inline auto gguf_int8_rows(device char *input, uint input_size) {
  return tensor<device int8_t, dextents<int, 2>, tensor_inline>((device int8_t *)input, dextents<int, 2>{int(input_size), Rows},
                                                               array<int, 2>{1, int(input_size)});
}
inline auto gguf_int8_operand(threadgroup char *stage) {
  return tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
             (threadgroup int8_t *)stage, dextents<int, 2>{GGUF_STAGED_STEP, GGUF_STAGED_COLUMNS}, array<int, 2>{1, GGUF_STAGED_STEP})
      .template slice<GGUF_STAGED_STEP, GGUF_STAGED_COLUMNS>(0, 0);
}
template <ushort Rows>
using GgufInt8Matmul = matmul2d<matmul2d_descriptor(Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate),
                                execution_simdgroups<1>>;
// Not initialized.
template <ushort Rows, class T> inline auto gguf_int8_destination(device char *input, uint input_size, threadgroup char *stage) {
  GgufInt8Matmul<Rows> op;
  auto a0 = gguf_int8_rows<Rows>(input, input_size).template slice<GGUF_STAGED_STEP, Rows>(0, 0);
  auto b0 = gguf_int8_operand(stage);
  return op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
}

// Must be inlined: with the loop out of line, shader validation corrupts columns now and then. `stages` holds two
// stages.
template <class F, ushort Rows, class Sums>
__attribute__((always_inline))
inline void gguf_int8_accumulate(device char *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                 uint input_size, uint origin, threadgroup char *stages, threadgroup float *d,
                                 uint lane, uint step_begin, uint step_end, thread Sums &sums) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
  auto rows = gguf_int8_rows<Rows>(input, input_size);
  GgufInt8Matmul<Rows> op;
  auto b0 = gguf_int8_operand(stages), b1 = gguf_int8_operand(stages + Stage);
  auto acc = gguf_int8_destination<Rows, int>(input, input_size, stages);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
  device const float *scales = (device const float *)(input + ulong(Rows) * input_size);
  StagedColumn<F> column;
  column.begin(w0, w1, meta, input_size, origin, lane, step_begin, true);
  for (uint step = step_begin; step < step_end; ++step) {
    gguf_int8_stage(column, step, stages + step % 2 * Stage, d, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < step_end) column.load(step, step + 1);
    auto a = rows.template slice<GGUF_STAGED_STEP, Rows>(step * GGUF_STAGED_STEP, 0);
    if (step % 2) op.run(a, b1, acc); else op.run(a, b0, acc);
    if (step % F::MetaGroups == F::MetaGroups - 1)
      gguf_int8_fold(acc, sums, d, scales, input_size / GGUF_ROTATION_BLOCK, step * GGUF_STAGED_STEP / GGUF_ROTATION_BLOCK);
  }
}
// The stores below capture their parameters by value: under shader validation a load through the captured address of
// the constant parameters sometimes read 0.
template <class F, ushort Rows>
kernel void gguf_decode_int8(device char *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                             device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],
                             device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                             device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                             uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(uint) threadgroup char stages[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup float d[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][GGUF_STAGED_COLUMNS];
  const ulong group_rows = ulong(group.z) * Rows;
  input += group.z * gguf_rotation_int8_bytes(p.input_size, Rows);
  output += group_rows * p.out_stride * (kDecodeEpilogue == GGUF_DECODE_FLOAT32 ? sizeof(float) / sizeof(bfloat) : 1);
  aux += group_rows * p.out_stride;
  partials += group_rows * p.splits * p.out_stride;
  counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             side = simd_group * GGUF_STAGED_COLUMNS, origin = group.x * GGUF_TILE_COLUMNS + side,
             column0 = p.out_offset + group.x * GGUF_TILE_COLUMNS;
  auto sums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[simd_group]);
  gguf_zero(sums);
  gguf_int8_accumulate<F, Rows>(input, w0, w1, meta, p.input_size, origin, stages[simd_group], d[simd_group], simd_lane,
                                sb, se, sums);
  const uint stride = p.out_stride;
  gguf_store_sums<GGUF_TILE_COLUMNS, Rows, GGUF_STAGED_THREADS>(
      sums, Rows, p.splits, group.y, partials, counters + column0 / GGUF_TILE_COLUMNS, stride, column0, {0, side},
      simd_group * 32 + simd_lane, stages[0], [=](uint row, uint column, float v) {
    gguf_decode_store(output, v, aux, ulong(row) * stride + column0 + column, kDecodeEpilogue);
  });
}
// Lets a pipeline of one row group skip the group offsets, which cost time. The host sets it on every dispatch.
constant uint kInt8RowGroups [[function_constant(GGUF_CONSTANT_INT8_ROW_GROUPS)]];
template <class F, ushort Rows>
kernel void gguf_decode_int8_fused(device char *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]],
                                   device coherent(device) float *partials [[buffer(11)]],
                                   device atomic_uint *counters [[buffer(12)]],
                                   constant GgufDecodeFusedParams &p [[buffer(13)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(uint) threadgroup char stages[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup float d[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][GGUF_STAGED_COLUMNS];
  if (kInt8RowGroups > 1) {
    const ulong group_rows = ulong(group.z) * Rows;
    input += group.z * gguf_rotation_int8_bytes(p.input_size, Rows);
    output += group_rows * p.out_stride;
    partials += group_rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
  }
  GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             side = simd_group * GGUF_STAGED_COLUMNS, origin = local * GGUF_TILE_COLUMNS + side,
             column0 = p.offset[s] + local * GGUF_TILE_COLUMNS;
  auto sums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[simd_group]);
  gguf_zero(sums);
  gguf_int8_accumulate<F, Rows>(input, w0, w1, meta, p.input_size, origin, stages[simd_group], d[simd_group], simd_lane,
                                sb, se, sums);
  const uint stride = p.out_stride;
  gguf_store_sums<GGUF_TILE_COLUMNS, Rows, GGUF_STAGED_THREADS>(
      sums, Rows, p.splits, group.y, partials, counters + column0 / GGUF_TILE_COLUMNS, stride, column0, {0, side},
      simd_group * 32 + simd_lane, stages[0],
      [=](uint row, uint column, float v) { output[ulong(row) * stride + column0 + column] = bfloat(v); });
}
// Gate and up in one dispatch, for a pair of one format: grid (32-column tiles, K partitions), one simdgroup that
// stages both tensors. Its output has the bits of the two separate passes.
template <class F, ushort Rows>
kernel void gguf_decode_int8_gate_up(device char *input [[buffer(0)]], device uchar *gw0 [[buffer(1)]],
                                     device uchar *gw1 [[buffer(2)]], device uchar *gmeta [[buffer(3)]],
                                     device uchar *uw0 [[buffer(4)]], device uchar *uw1 [[buffer(5)]],
                                     device uchar *umeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                     device coherent(device) float *partials [[buffer(8)]],
                                     device atomic_uint *counters [[buffer(9)]], constant GgufDecodeParams &p [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
  alignas(uint) threadgroup char stages[2][2 * Stage]; // [gate, up][stage]
  threadgroup float d[2][GGUF_STAGED_COLUMNS];
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  auto rows = gguf_int8_rows<Rows>(input, p.input_size);
  GgufInt8Matmul<Rows> op;
  auto g0 = gguf_int8_operand(stages[0]), g1 = gguf_int8_operand(stages[0] + Stage);
  auto u0 = gguf_int8_operand(stages[1]), u1 = gguf_int8_operand(stages[1] + Stage);
  auto gate = gguf_int8_destination<Rows, int>(input, p.input_size, stages[0]);
  auto up = gguf_int8_destination<Rows, int>(input, p.input_size, stages[0]);
  auto gateSums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[0]);
  auto upSums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[0]);
  gguf_zero(gateSums);
  gguf_zero(upSums);
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    gate[i] = 0;
    up[i] = 0;
  }
  device const float *scales = (device const float *)(input + ulong(Rows) * p.input_size);
  StagedColumn<F> g, u;
  g.begin(gw0, gw1, gmeta, p.input_size, origin, lane, sb, true);
  u.begin(uw0, uw1, umeta, p.input_size, origin, lane, sb, true);
  for (uint step = sb; step < se; ++step) {
    gguf_int8_stage(g, step, stages[0] + step % 2 * Stage, d[0], lane);
    gguf_int8_stage(u, step, stages[1] + step % 2 * Stage, d[1], lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < se) {
      g.load(step, step + 1);
      u.load(step, step + 1);
    }
    auto a = rows.template slice<GGUF_STAGED_STEP, Rows>(step * GGUF_STAGED_STEP, 0);
    if (step % 2) {
      op.run(a, g1, gate);
      op.run(a, u1, up);
    } else {
      op.run(a, g0, gate);
      op.run(a, u0, up);
    }
    // The barrier that macOS 26.5's driver needs after the matmuls.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step % F::MetaGroups == F::MetaGroups - 1) {
      const uint blocks = p.input_size / GGUF_ROTATION_BLOCK, block = step * GGUF_STAGED_STEP / GGUF_ROTATION_BLOCK;
      gguf_int8_fold(gate, gateSums, d[0], scales, blocks, block);
      gguf_int8_fold(up, upSums, d[1], scales, blocks, block);
    }
  }
  gguf_store_gate_up<Rows>(gateSums, upSums, p.splits, group.y, partials,
                           counters + p.out_offset / GGUF_STAGED_COLUMNS + group.x, p.out_stride, column0, lane,
                           stages[0], output);
}
using GgufDecodeInt8Kernel = void(device char *, device uchar *, device uchar *, device uchar *, device bfloat *,
                                  device coherent(device) float *, device atomic_uint *, device bfloat *,
                                  constant GgufDecodeParams &, uint3, uint, uint);
using GgufDecodeInt8GateUpKernel = void(device char *, device uchar *, device uchar *, device uchar *, device uchar *,
                                        device uchar *, device uchar *, device bfloat *, device coherent(device) float *,
                                        device atomic_uint *, constant GgufDecodeParams &, uint2, uint);
using GgufDecodeInt8FusedKernel = void(device char *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device bfloat *, device coherent(device) float *, device atomic_uint *,
                                       constant GgufDecodeFusedParams &, uint3, uint, uint);
#define GGUF_DECODE_INT8_ROWS(F, f, R)                                                                             \
  template [[host_name("gguf_decode_int8_" #f "_m" #R)]] kernel GgufDecodeInt8Kernel gguf_decode_int8<F, R>;       \
  template [[host_name("gguf_decode_int8_" #f "_fused_m" #R)]] kernel GgufDecodeInt8FusedKernel                    \
      gguf_decode_int8_fused<F, R>;
// The formats that quant_decode_int8_format names. A pair shares a pass up to 16 rows (ops::kMaximumPairRows).
#define GGUF_DECODE_INT8_FORMAT(F, f)                                                                              \
  GGUF_DECODE_INT8_ROWS(F, f, 16) GGUF_DECODE_INT8_ROWS(F, f, 32)                                                  \
  template [[host_name("gguf_decode_int8_" #f "_m16_gate_up")]] kernel GgufDecodeInt8GateUpKernel                  \
      gguf_decode_int8_gate_up<F, 16>;
GGUF_DECODE_INT8_FORMAT(FmtPQ20, pq20)
#undef GGUF_DECODE_INT8_FORMAT
#undef GGUF_DECODE_INT8_ROWS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
