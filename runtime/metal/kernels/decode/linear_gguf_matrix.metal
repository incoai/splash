// Projections of 3 rows and more, a decode step's or a prompt chunk's (ops::LinearTile::GgufMatrix): the column tile's
// grid, a threadgroup of GGUF_COLUMN_SPLITS simdgroups along K over GGUF_COLUMN_COLUMNS columns of one K partition
// (grid.y), whose simdgroups run matmul2d on 16-row fragments with the weights decoded into registers (kernels/common/
// gguf_matrix_tile.h), in the format its tensor holds at run time (fused_formats, kernels/common/gguf_segments.h).
// The staged tile stages each 32-input step in threadgroup memory behind a barrier; the matrix tile streams the planes
// as the column tile does and keeps every simdgroup's chain to its share of K.
//
// After K, each fi's sums meet in threadgroup memory and fold in simdgroup order, so a value depends on its K
// partitions alone, not on the other columns or rows. Unsplit, the threadgroup stores it as the tiles do (kernels/
// common/gguf_tile.h): bf16, or fp32 (the plain epilogue's logits), plus the residual, bf16(v) * silu(gate) (_g, the
// up pass of a gate/up pair), or a hyper-connection mix's low step of v (_l); split, it stores its fp32 partials
// [split][row][destination column] and the last partition to arrive adds them in partition order
// (kernels/common/split_reduce.h).
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/row_walk.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/trellis_tile.h"

namespace gguf_matrix {

// A tensor's planes, bound in slots (w0, w1, meta).
struct Planes {
  device uchar *w0, *w1, *meta;
};

// A threadgroup's memory: the codebook formats' pair table, each simdgroup's sums of one fragment, and the split's
// arrival. (Folding them in two rounds through half of it, the upper simdgroups' sums added into the lower ones'
// first, took 6% more time over Inkling-2-Mini's k, o and k|v at 3 to 16 rows on a 12-core M6.)
struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
  uint arrival;
};

union Shared4 {
  half2 table[kQuantPairTableEntries];
  float parts[4][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
  uint arrival;
};
static_assert(sizeof(Shared4) == 8192, "Shared4 must fit in 8 KiB");

constant constexpr uint kMatrix4Threads = 128;
constant constexpr uint kMatrix4Outputs = GGUF_FRAGMENT_ROWS * GGUF_COLUMN_COLUMNS / kMatrix4Threads;

template <GgufEpilogue Ep, ushort Fragments, bool Walked, class Out>
inline void project_4sg(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                        device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                        uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared4 &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[Fragments][kMatrix4Outputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, kMatrix4Threads);
    const auto fold = [&](ushort fi, auto elements) __attribute__((always_inline)) {
      const uint first = uint(fi) * GGUF_FRAGMENT_ROWS,
                 rows = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
        if (row < rows) shared.parts[sg][row][column] = v;
      });
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint o = 0; o < kMatrix4Outputs; ++o) {
        const uint index = tid + o * kMatrix4Threads, row = index / GGUF_COLUMN_COLUMNS,
                   column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
        if (row >= rows) continue;
        float total = shared.parts[0][row][column] + shared.parts[1][row][column] +
                      shared.parts[2][row][column] + shared.parts[3][row][column];
        own[fi][o] = total;
        if (p.splits > 1) partials[partial(split, r, column)] = total;
        else output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
      }
    };
    const auto sums = [&](auto fragments) __attribute__((always_inline)) {
      matrix_sums_4sg<F, decltype(fragments)::value>(input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta,
                                                     column0, begin, end, sg, shared.table, ushort(lane), fold);
    };
    if (Walked && live <= GGUF_FRAGMENT_ROWS) sums(integral_constant<ushort, 1>());
    else sums(integral_constant<ushort, Fragments>());
  });
  if (p.splits == 1) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kMatrix4Outputs; ++o) {
      const uint index = tid + o * kMatrix4Threads, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + fi * GGUF_FRAGMENT_ROWS + row;
      if (r >= row0 + live) continue;
      const float total =
          split_sum(own[fi][o], split, p.splits, [&](uint s) { return partials[partial(s, r, column)]; });
      output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
    }
  split_release(counter, tid);
}

// The outputs a thread folds of a fi: elements t and t + 256 of its 16 x 32.
constant constexpr uint kOutputs = GGUF_FRAGMENT_ROWS * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;

// The (column tile, row group) of threadgroup x. A Walked kernel's plans hold more than one row group of Fragments
// fragments, which walk grid.x beside the column tiles (ops::matrixRowGroups) in blocks of `block` groups, 0 all of
// them (ops::matrixWalkGroups).
template <ushort Fragments, bool Walked> inline uint2 walk(uint x, uint width, uint rows, uint block) {
  if (!Walked) return uint2(x, 0);
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  return row_group_walk(x, width, (rows + kGroupRows - 1) / kGroupRows, block);
}

template <GgufEpilogue Ep, ushort Fragments, bool Walked, class Out>
inline void project(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                    device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                    uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  // The row group's rows: [row0, row0 + live) of the plan's, Fragments fragments' worth each.
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  // The partition's groups, simdgroup s taking every GGUF_COLUMN_SPLITS-th from its s-th: the threadgroup's
  // simdgroups read adjacent groups at once, one stream of the planes a threadgroup rather than one a simdgroup.
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[Fragments][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    const auto fold = [&](ushort fi, auto elements) __attribute__((always_inline)) {
      // The fragment's live rows, which alone meet: a plan's rows past them are padding.
      const uint first = uint(fi) * GGUF_FRAGMENT_ROWS,
                 rows = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
        if (row < rows) shared.parts[sg][row][column] = v;
      });
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint o = 0; o < kOutputs; ++o) {
        const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                   column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
        if (row >= rows) continue;
        float total = 0.0f;
        for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
        own[fi][o] = total;
        if (p.splits > 1) partials[partial(split, r, column)] = total;
        else output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
      }
    };
    const auto sums = [&](auto fragments) __attribute__((always_inline)) {
      matrix_sums<F, decltype(fragments)::value, GGUF_COLUMN_SPLITS>(
          input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, begin + sg, end, shared.table,
          ushort(lane), fold);
    };
    // A walked plan's last group of at most one fragment's live rows runs that fragment alone, which computes what it
    // would beside another. The branch is uniform and outside the loop of K: inside it, a test a group cost 1-2%. A
    // kernel of one group has none: both loops in it cost a plan of 17 to 32 rows, which never takes the branch, 1%.
    if (Walked && live <= GGUF_FRAGMENT_ROWS) sums(integral_constant<ushort, 1>());
    else sums(integral_constant<ushort, Fragments>());
  });
  if (p.splits == 1) return;
  // One counter per 32 destination columns of each row group.
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + fi * GGUF_FRAGMENT_ROWS + row;
      if (r >= row0 + live) continue;
      const float total =
          split_sum(own[fi][o], split, p.splits, [&](uint s) { return partials[partial(s, r, column)]; });
      output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
    }
  split_release(counter, tid);
}

// Single-fragment 64-column projection (one QUANT_TILE_ROWS=64 plane tile per
// threadgroup): shares input rows across both 32-column halves and reduces in
// exact gguf_matrix_a order.
template <GgufEpilogue Ep, class Out>
inline void project_64(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                       device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                       uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint row0 = rows_group * GGUF_FRAGMENT_ROWS, live = min(p.rows - row0, GGUF_FRAGMENT_ROWS);
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * QUANT_TILE_ROWS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[2][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums_64<F, GGUF_COLUMN_SPLITS>(
        input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, begin + sg, end, shared.table,
        ushort(lane), [&](ushort half_idx, auto elements) __attribute__((always_inline)) {
          const uint col_base = uint(half_idx) * GGUF_COLUMN_COLUMNS;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < live) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS, r = row0 + row;
            if (row >= live) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[half_idx][o] = total;
            const uint col = col_base + column;
            if (p.splits > 1) partials[partial(split, r, col)] = total;
            else output[at(r, col)] = gguf_epilogue<Ep, Out>(total, aux, at(r, col));
          }
        });
  });
  if (p.splits == 1) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort half_idx = 0; half_idx < 2; ++half_idx)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + row;
      if (row >= live) continue;
      const uint col = uint(half_idx) * GGUF_COLUMN_COLUMNS + column;
      const float total =
          split_sum(own[half_idx][o], split, p.splits, [&](uint s) { return partials[partial(s, r, col)]; });
      output[at(r, col)] = gguf_epilogue<Ep, Out>(total, aux, at(r, col));
    }
  split_release(counter, tid);
}

// A hyper-connection mix's up projection with the stream average as its epilogue (LinearEpilogue::HyperMix), on
// project's row groups and walk: for each stream s = 0..3 of the mix's `hidden` columns the simdgroups walk all of K
// as project does over columns s * hidden + 32 tile .. of the planes, and each fi's sums meet in threadgroup memory as
// there, where the threadgroup adds normalized * sigmoid(bf16(sum)) into each output's running average in registers: no
// gate rows in memory. A row's sums are its own (matrix_sums) and the streams add in order, so a value is the same bits
// on any grouping.
template <ushort Fragments, bool Walked>
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint rows_group, uint sg,
                              uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  const uint out_col0 = tile * GGUF_COLUMN_COLUMNS;
  // The live rows of fragment fi.
  const auto live_rows = [&](ushort fi) {
    const uint first = uint(fi) * GGUF_FRAGMENT_ROWS;
    return live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
  };
  float mix_sum[Fragments][kOutputs];
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) mix_sum[fi][o] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    for (uint stream = 0; stream < HYPER_CONNECTION_MAXIMUM_STREAMS; ++stream) {
      const uint stream_col0 = stream * hidden + out_col0;
      const auto fold = [&](ushort fi, auto elements) __attribute__((always_inline)) {
        const uint rows = live_rows(fi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        elements([&](uint row, uint col, float v) __attribute__((always_inline)) {
          if (row < rows) shared.parts[sg][row][col] = v;
        });
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint o = 0; o < kOutputs; ++o) {
          const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                     col = index % GGUF_COLUMN_COLUMNS;
          if (row >= rows) continue;
          float total = 0.0f;
          for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][col];
          const ulong norm_at = ulong(row0 + fi * GGUF_FRAGMENT_ROWS + row) * p.out_stride + stream_col0 + col;
          mix_sum[fi][o] = hyper_mix_accum(mix_sum[fi][o], float(normalized[norm_at]), float(bfloat(total)));
        }
      };
      const auto sums = [&](auto fragments) __attribute__((always_inline)) {
        matrix_sums<F, decltype(fragments)::value, GGUF_COLUMN_SPLITS>(
            input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, stream_col0, sg, groups, shared.table,
            ushort(lane), fold);
      };
      // As project's: a walked plan's last group of at most one fragment's live rows runs that fragment alone.
      if (Walked && live <= GGUF_FRAGMENT_ROWS) sums(integral_constant<ushort, 1>());
      else sums(integral_constant<ushort, Fragments>());
    }
  });
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 col = index % GGUF_COLUMN_COLUMNS;
      if (row >= live_rows(fi)) continue;
      output[ulong(row0 + fi * GGUF_FRAGMENT_ROWS + row) * hidden + out_col0 + col] = hyper_mix_finish(mix_sum[fi][o]);
    }
}


// An oQh projection on the matrix tile (ops::Linear, metal/abi/Trellis.h): its input the rotated rows
// (InputRotation), its plan's K partitions (grid.y) as project's and its rows one row group, a threadgroup per output
// block of TRELLIS_OUTPUT_BLOCK columns of segment `segment` (`block` within it, grid.x over the segments' blocks as a
// fused projection's, kernels/common/gguf_segments.h), whose output transform mixes the block's columns: a 16-column
// strip per simdgroup, trellis_tile_parts(Staged) simdgroups along K of each (trellis_strip), each 64-input unit
// decoded once for every fragment of the rows. Unsplit, the threadgroup holds the whole K and transforms each
// fragment's rows itself; split, it stores its fp32 partials and the last partition to arrive adds them in split
// order and transforms. The transform adds the rest of the centre times the row's input sum (codes up to T3), scales
// the columns, runs H128 and applies the output signs, then stores as project does (bf16, fp32 for the indexer's
// rows, or bf16 plus the residual). Function constants GGUF_CONSTANT_FORMAT0-2 hold the codes of the pipeline, as the
// fused formats do.
// A threadgroup's memory: each K part's sums of a fragment over the block, each simdgroup's stage of a unit's 16 x 64
// weights (Staged, trellis_strip_sums), which the lanes store as half4, and the split's arrival.
template <bool Staged> struct TrellisShared {
  float parts[trellis_tile_parts(Staged)][GGUF_FRAGMENT_ROWS][TRELLIS_OUTPUT_BLOCK];
  alignas(half4) half stage[Staged ? TRELLIS_TILE_STRIPS : 1][Staged ? 16 * 64 : 1];
  uint arrival;
};
static_assert(alignof(TrellisShared<true>) % alignof(half4) == 0 &&
                  __builtin_offsetof(TrellisShared<true>, stage) % alignof(half4) == 0,
              "the lanes store half4 into the stage");

template <ushort Rows, class Out, bool Residual, bool Staged>
inline void project_trellis(device const bfloat *input, device const uint *tiles, device const uint *signs,
                            device const float *scales, device const bfloat *residual, device Out *output,
                            device coherent(device) float *partials, device atomic_uint *counters,
                            constant GgufTrellisParams &p, uint segment, uint block, uint split, uint sg, uint lane,
                            threadgroup TrellisShared<Staged> &shared) {
  constexpr uint kParts = trellis_tile_parts(Staged), kThreads = trellis_tile_threads(Staged),
                 kSimdgroups = kThreads / 32;
  const uint tid = sg * 32 + lane, K = p.input_size, units = K / 64;
  const uint live = min(p.rows, uint(Rows));
  const uint strip = sg % TRELLIS_TILE_STRIPS, part = sg / TRELLIS_TILE_STRIPS;
  const uint begin = split * units / p.splits, end = (split + 1) * units / p.splits;
  const uint local0 = block * TRELLIS_OUTPUT_BLOCK, block0 = p.offset[segment] + local0, tensor_code = p.code[segment];
  device const float *sums =
      reinterpret_cast<device const float *>(reinterpret_cast<device const uchar *>(input) + p.sums_offset);
  device const uint *output_signs = signs + K / 32;
  const uint blocks = K / p.block;
  const auto correction = [&](uint row) { return trellis_correction(tensor_code, sums + ulong(row) * blocks, blocks); };
  const auto partial = [&](uint s, uint row, uint column) { return (ulong(s) * p.rows + row) * p.out_stride + column; };
  trellis_codes()(tensor_code, [&](uint code) {
    const uint strip_words = K / 16 * trellis_words(code);
    // An fp32 destination's rows carry their low parts (trellis_rotate_block Split).
    constexpr bool Split = is_same_v<Out, float>;
    device const bfloat *low =
        reinterpret_cast<device const bfloat *>(reinterpret_cast<device const uchar *>(input) + p.low_offset);
    trellis_strip<Rows, Staged, Split>(
        input, low, K, tiles + ulong(local0 / 16 + strip) * strip_words, code, begin + part, end, kParts,
        ushort(lane), shared.stage[Staged ? strip : 0], live,
        [&](ushort fi, auto elements) __attribute__((always_inline)) {
          const uint first = uint(fi) * GGUF_FRAGMENT_ROWS,
                     rows = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < rows) shared.parts[part][row][strip * 16 + column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (p.splits == 1) {
            for (uint r = sg; r < rows; r += kSimdgroups) {
              float4 v;
#pragma unroll
              for (uint j = 0; j < 4; ++j) {
                const uint c = j * 32 + lane;
                float total = 0.0f;
                for (uint q = 0; q < kParts; ++q) total += shared.parts[q][r][c];
                v[j] = total;
              }
              const uint row = first + r;
              trellis_store_row<Out, Residual>(v, correction(row), scales, output_signs, local0, residual, output,
                                               ulong(row) * p.out_stride + block0, lane);
            }
          } else {
            for (uint i = tid; i < rows * TRELLIS_OUTPUT_BLOCK; i += kThreads) {
              const uint r = i / TRELLIS_OUTPUT_BLOCK, c = i % TRELLIS_OUTPUT_BLOCK;
              float total = 0.0f;
              for (uint q = 0; q < kParts; ++q) total += shared.parts[q][r][c];
              partials[partial(split, first + r, block0 + c)] = total;
            }
          }
        });
  });
  if (p.splits == 1) return;
  // One counter per output block, which every partition reaches.
  device atomic_uint *counter = counters + block0 / TRELLIS_OUTPUT_BLOCK;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
  for (uint row = sg; row < live; row += kSimdgroups) {
    float4 v;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      float total = 0.0f;
      for (uint s = 0; s < p.splits; ++s) total += partials[partial(s, row, block0 + j * 32 + lane)];
      v[j] = total;
    }
    trellis_store_row<Out, Residual>(v, correction(row), scales, output_signs, local0, residual, output,
                                     ulong(row) * p.out_stride + block0, lane);
  }
  split_release(counter, tid);
}

} // namespace gguf_matrix

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS x row groups (gguf_matrix::walk), K partitions), a mix's (_u) its
// output's hidden columns and one partition; GGUF_COLUMN_THREADS threads; a plan of up to 16 rows runs one group of one
// fragment (_m16), up to 32 one of two (_m32), and more walked pairs (_w32) or one triple (_m48). The input buffer
// holds the fragments the rows fill (ops::matrixStorageRows). Bindings: input, the tensor's planes (w0, w1, meta),
// output; then the residual (_r), the gate scratch (_g) or the normalized streams (_u), none for _a and _l; then the
// split partials and counters (any buffer when unsplit) and GgufMatrixParams.
#define GGUF_MATRIX_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_MATRIX_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_MATRIX_THREAD_ARGS                                                                                \
  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_MATRIX_WALK_ARGS uint3 grid [[threadgroups_per_grid]], GGUF_MATRIX_THREAD_ARGS
#define GGUF_MATRIX_PLAIN(Name, Ep, Out, F, W)                                                                 \
  kernel void Name(GGUF_MATRIX_ARGS, device Out *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),              \
                   constant GgufMatrixParams &p [[buffer(7)]], GGUF_MATRIX_WALK_ARGS) {                        \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    gguf_matrix::project<Ep, F, W, Out>(input, {w0, w1, meta}, input, output, partials, counters, p.column,     \
                                        at.x, group.y, at.y, sg, lane, shared);                                \
  }
#define GGUF_MATRIX_AUX(Name, Ep, F, W)                                                                        \
  kernel void Name(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]], device const bfloat *aux [[buffer(5)]], \
                   GGUF_MATRIX_SPLIT_ARGS(6), constant GgufMatrixParams &p [[buffer(8)]], GGUF_MATRIX_WALK_ARGS) { \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    gguf_matrix::project<Ep, F, W, bfloat>(input, {w0, w1, meta}, aux, output, partials, counters, p.column,    \
                                           at.x, group.y, at.y, sg, lane, shared);                             \
  }
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), as gguf_column_fused runs them: the
// threadgroup's columns pick their segment, whose planes and format they decode as the segment's own dispatch does.
// Grid (the segments' columns / GGUF_COLUMN_COLUMNS x row groups, K partitions). Bindings: input, the segments'
// planes, output, the split partials and counters; then GgufMatrixFusedParams.
#define GGUF_MATRIX_FUSED(Name, F, W)                                                                          \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   GGUF_MATRIX_SPLIT_ARGS(11), constant GgufMatrixFusedParams &p [[buffer(13)]],               \
                   GGUF_MATRIX_WALK_ARGS) {                                                                    \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    GGUF_SEGMENT_OF(at.x, p.column.cols, GGUF_COLUMN_COLUMNS);                                                 \
    const GgufColumnParams segment{p.column.rows,      p.column.input_size, p.column.out_stride,               \
                                   p.column.offset[s], p.column.fmt[s],     p.column.splits};                  \
    gguf_matrix::project<EpNone, F, W, bfloat>(input, {w0, w1, meta}, input, output, partials, counters,       \
                                               segment, local, group.y, at.y, sg, lane, shared);               \
  }
#define GGUF_MATRIX_MIX(Name, F, W)                                                                            \
  kernel void Name(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],                                      \
                   device const bfloat *normalized [[buffer(5)]], GGUF_MATRIX_SPLIT_ARGS(6),                   \
                   constant GgufMatrixParams &p [[buffer(8)]], GGUF_MATRIX_WALK_ARGS) {                        \
    (void)partials;                                                                                            \
    (void)counters;                                                                                            \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    gguf_matrix::project_hyper_mix<F, W>(input, {w0, w1, meta}, normalized, output, p.column, at.x, at.y, sg,  \
                                         lane, shared);                                                        \
  }
kernel void gguf_matrix_64_a_m16(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),
                                 constant GgufMatrixParams &p [[buffer(7)]], GGUF_MATRIX_WALK_ARGS) {
  (void)grid;
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_64<EpNone, bfloat>(input, {w0, w1, meta}, input, output, partials, counters, p.column, group.x,
                                          group.y, 0, sg, lane, shared);
}
kernel void gguf_matrix_64_g_m16(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],
                                 device const bfloat *aux [[buffer(5)]], GGUF_MATRIX_SPLIT_ARGS(6),
                                 constant GgufMatrixParams &p [[buffer(8)]], GGUF_MATRIX_WALK_ARGS) {
  (void)grid;
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_64<EpUpWithGate, bfloat>(input, {w0, w1, meta}, aux, output, partials, counters, p.column,
                                                group.x, group.y, 0, sg, lane, shared);
}
kernel void gguf_matrix_64_a_f32_m16(GGUF_MATRIX_ARGS, device float *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),
                                     constant GgufMatrixParams &p [[buffer(7)]], GGUF_MATRIX_WALK_ARGS) {
  (void)grid;
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_64<EpNone, float>(input, {w0, w1, meta}, input, output, partials, counters, p.column, group.x,
                                         group.y, 0, sg, lane, shared);
}
kernel void gguf_matrix_64_fused_m16(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS,
                                     device bfloat *output [[buffer(10)]], GGUF_MATRIX_SPLIT_ARGS(11),
                                     constant GgufMatrixFusedParams &p [[buffer(13)]], GGUF_MATRIX_WALK_ARGS) {
  (void)grid;
  threadgroup gguf_matrix::Shared shared;
  GGUF_SEGMENT_OF(group.x, p.column.cols, QUANT_TILE_ROWS);
  const GgufColumnParams segment{p.column.rows,      p.column.input_size, p.column.out_stride,
                                 p.column.offset[s], p.column.fmt[s],     p.column.splits};
  gguf_matrix::project_64<EpNone, bfloat>(input, {w0, w1, meta}, input, output, partials, counters, segment, local,
                                          group.y, 0, sg, lane, shared);
}
#define GGUF_MATRIX4_PLAIN(Name, Ep, Out, F, W)                                                                \
  kernel void Name(GGUF_MATRIX_ARGS, device Out *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),              \
                   constant GgufMatrixParams &p [[buffer(7)]], GGUF_MATRIX_WALK_ARGS) {                        \
    threadgroup gguf_matrix::Shared4 shared;                                                                   \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    gguf_matrix::project_4sg<Ep, F, W, Out>(input, {w0, w1, meta}, input, output, partials, counters,          \
                                            p.column, at.x, group.y, at.y, sg, lane, shared);                  \
  }
#define GGUF_MATRIX4_FUSED(Name, F, W)                                                                         \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   GGUF_MATRIX_SPLIT_ARGS(11), constant GgufMatrixFusedParams &p [[buffer(13)]],               \
                   GGUF_MATRIX_WALK_ARGS) {                                                                    \
    threadgroup gguf_matrix::Shared4 shared;                                                                   \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    GGUF_SEGMENT_OF(at.x, p.column.cols, GGUF_COLUMN_COLUMNS);                                                 \
    const GgufColumnParams segment{p.column.rows,      p.column.input_size, p.column.out_stride,               \
                                   p.column.offset[s], p.column.fmt[s],     p.column.splits};                  \
    gguf_matrix::project_4sg<EpNone, F, W, bfloat>(input, {w0, w1, meta}, input, output, partials, counters,   \
                                                   segment, local, group.y, at.y, sg, lane, shared);           \
  }
#define GGUF_MATRIX_ROWS(F, W, R)                                                                              \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_##R, EpNone, bfloat, F, W)                                                   \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_f32_##R, EpNone, float, F, W)                                                \
  GGUF_MATRIX_PLAIN(gguf_matrix_l_##R, EpHyperLow, bfloat, F, W)                                               \
  GGUF_MATRIX_AUX(gguf_matrix_r_##R, EpResidual, F, W)                                                         \
  GGUF_MATRIX_AUX(gguf_matrix_g_##R, EpUpWithGate, F, W)                                                       \
  GGUF_MATRIX_MIX(gguf_matrix_u_##R, F, W)                                                                     \
  GGUF_MATRIX_FUSED(gguf_matrix_fused_##R, F, W)
#define GGUF_MATRIX4_ROWS(F, W, R)                                                                             \
  GGUF_MATRIX4_PLAIN(gguf_matrix_4_a_##R, EpNone, bfloat, F, W)                                                \
  GGUF_MATRIX4_PLAIN(gguf_matrix_4_a_f32_##R, EpNone, float, F, W)                                             \
  GGUF_MATRIX4_FUSED(gguf_matrix_4_fused_##R, F, W)
GGUF_MATRIX_ROWS(1, false, m16)
GGUF_MATRIX_ROWS(2, false, m32)
GGUF_MATRIX_ROWS(2, true, w32)
GGUF_MATRIX4_ROWS(1, false, m16)
GGUF_MATRIX4_ROWS(2, false, m32)
GGUF_MATRIX4_ROWS(2, true, w32)
// Unsplit plain Q4_K projections of 33-48 rows can share one group instead of walking two.
GGUF_MATRIX_PLAIN(gguf_matrix_a_m48, EpNone, bfloat, 3, false)
GGUF_MATRIX_FUSED(gguf_matrix_fused_m48, 3, false)
GGUF_MATRIX4_PLAIN(gguf_matrix_4_a_m48, EpNone, bfloat, 3, false)
GGUF_MATRIX4_FUSED(gguf_matrix_4_fused_m48, 3, false)
#undef GGUF_MATRIX4_ROWS
#undef GGUF_MATRIX_ROWS
#undef GGUF_MATRIX4_FUSED
#undef GGUF_MATRIX4_PLAIN
// An oQh projection (gguf_matrix::project_trellis): grid (its segments' output blocks, K partitions),
// trellis_tile_threads(Staged) threads; of up to R rows (_m<R>, ops::trellisKernelRows), the instances `s` staging their
// weights (Staged), of each whole 8 and, of one or two, on column sums (trellis_strip). Bindings: the rotated rows
// (InputRotation), each segment's tiles, signs and row scales (GGUF_SEGMENTS), output, the residual (any buffer but for
// _r), the partials and counters, then GgufTrellisParams.
#define GGUF_MATRIX_TRELLIS(Name, Out, Residual, R, Staged)                                                    \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]], \
                   device const bfloat *residual [[buffer(11)]], GGUF_MATRIX_SPLIT_ARGS(12),                  \
                   constant GgufTrellisParams &p [[buffer(14)]], GGUF_MATRIX_THREAD_ARGS) {                   \
    threadgroup gguf_matrix::TrellisShared<Staged> shared;                                                     \
    GGUF_SEGMENT_OF(group.x, p.cols, TRELLIS_OUTPUT_BLOCK);                                                    \
    gguf_matrix::project_trellis<R, Out, Residual, Staged>(                                                    \
        input, reinterpret_cast<device const uint *>(w0), reinterpret_cast<device const uint *>(w1),          \
        reinterpret_cast<device const float *>(meta), residual, output, partials, counters, p, s, local, group.y, \
        sg, lane, shared);                                                                                     \
  }
#define GGUF_MATRIX_TRELLIS_REGISTERS(R)                                                                       \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_a_m##R, bfloat, false, R, false)                                     \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_a_f32_m##R, float, false, R, false)                                  \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_r_m##R, bfloat, true, R, false)
#define GGUF_MATRIX_TRELLIS_STAGED(R)                                                                          \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_sa_m##R, bfloat, false, R, true)                                     \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_sa_f32_m##R, float, false, R, true)                                  \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_sr_m##R, bfloat, true, R, true)
GGUF_MATRIX_TRELLIS_REGISTERS(16) GGUF_MATRIX_TRELLIS_REGISTERS(32)
GGUF_MATRIX_TRELLIS_REGISTERS(48) GGUF_MATRIX_TRELLIS_REGISTERS(64)
GGUF_MATRIX_TRELLIS_STAGED(2) GGUF_MATRIX_TRELLIS_STAGED(8) GGUF_MATRIX_TRELLIS_STAGED(16)
GGUF_MATRIX_TRELLIS_STAGED(24) GGUF_MATRIX_TRELLIS_STAGED(32) GGUF_MATRIX_TRELLIS_STAGED(40)
GGUF_MATRIX_TRELLIS_STAGED(48) GGUF_MATRIX_TRELLIS_STAGED(56) GGUF_MATRIX_TRELLIS_STAGED(64)
#undef GGUF_MATRIX_TRELLIS_STAGED
#undef GGUF_MATRIX_TRELLIS_REGISTERS
#undef GGUF_MATRIX_TRELLIS
#undef GGUF_MATRIX_FUSED
#undef GGUF_MATRIX_MIX
#undef GGUF_MATRIX_AUX
#undef GGUF_MATRIX_PLAIN
#undef GGUF_MATRIX_THREAD_ARGS
#undef GGUF_MATRIX_SPLIT_ARGS
#undef GGUF_MATRIX_ARGS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
