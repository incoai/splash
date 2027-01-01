// Projections of 3 rows and more: GGUF_COLUMN_SPLITS simdgroups along K over GGUF_COLUMN_COLUMNS columns. Sums fold
// in simdgroup, then partition order, so a value does not depend on the other columns or rows.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufInputs.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/logit_key.h"
#include "metal/kernels/common/row_walk.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/trellis_tile.h"

namespace gguf_matrix {

struct Planes {
  device uchar *w0, *w1, *meta;
};

struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
  uint arrival;
};

// Elements t and t + 256 of a fragment's 16 x 32.
constant constexpr uint kOutputs = GGUF_FRAGMENT_ROWS * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;

// The (column tile, row group) of threadgroup x; Walked, the row groups go in blocks of `block`, 0 all of them.
template <ushort Fragments, bool Walked> inline uint2 walk(uint x, uint width, uint rows, uint block) {
  if (!Walked) return uint2(x, 0);
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  return row_group_walk(x, width, (rows + kGroupRows - 1) / kGroupRows, block);
}

// The live rows' sums over groups [begin, end) of K; own[f][o]: element tid + o * GGUF_COLUMN_THREADS of fragment f.
template <class F, ushort Fragments, bool Walked, ushort InputGroups = 1>
inline void tile_sums(device const bfloat *rows, uint K, Planes planes, uint column0, uint begin, uint end, uint live,
                      uint sg, uint lane, threadgroup Shared &shared, thread float (&own)[Fragments][kOutputs]) {
  const uint tid = sg * 32 + lane;
  quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
  const auto fold = [&](ushort fi, auto elements) __attribute__((always_inline)) {
    // Rows past the live ones are padding.
    const uint first = uint(fi) * GGUF_FRAGMENT_ROWS, count = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
      if (row < count) shared.parts[sg][row][column] = v;
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS;
      if (row >= count) continue;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][index % GGUF_COLUMN_COLUMNS];
      own[fi][o] = total;
    }
  };
  const auto sums = [&](auto tile_rows) __attribute__((always_inline)) {
    matrix_sums<F, decltype(tile_rows)::value, InputGroups>(rows, K, planes.w0, planes.w1, planes.meta, column0,
                                                            begin + sg, end,
                                               GGUF_COLUMN_SPLITS, shared.table, ushort(lane), fold);
  };
  // Selected once, outside the K loop.
  constexpr bool shortTile = Fragments == 1 && (F::Id == GGUF_FMT_Q4K || is_same<F, FmtAF4G64>::value ||
                                                is_same<F, FmtAF4G128>::value);
  if (shortTile && live <= 8)
    sums(integral_constant<ushort, 8>());
  else if (Walked && live <= GGUF_FRAGMENT_ROWS)
    sums(integral_constant<ushort, GGUF_FRAGMENT_ROWS>());
  else
    sums(integral_constant<ushort, Fragments * GGUF_FRAGMENT_ROWS>());
}
// Calls fn(row of the group, column of the tile, element).
template <ushort Fragments, class Fn>
inline void each_element(uint live, uint tid, thread float (&own)[Fragments][kOutputs], Fn fn) {
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = fi * GGUF_FRAGMENT_ROWS + index / GGUF_COLUMN_COLUMNS;
      if (row < live) fn(row, index % GGUF_COLUMN_COLUMNS, own[fi][o]);
    }
}

// InputGroups: `input` holds that many matrices' rows side by side, a row of each after the other.
template <GgufEpilogue Ep, ushort Fragments, bool Walked, class Out, ushort InputGroups = 1>
inline void project(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                    device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                    uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  // Simdgroup s takes every GGUF_COLUMN_SPLITS-th group from its s-th: one stream of the planes a threadgroup.
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row0 + row) * p.out_stride + destination0 + column;
  };
  const auto store = [&](uint row, uint column, float total) {
    const ulong at = ulong(row0 + row) * p.out_stride + destination0 + column;
    output[at] = gguf_epilogue<Ep, Out>(total, aux, at);
  };
  float own[Fragments][kOutputs];
  output_formats<Out>()(p.format, [&](auto f) {
    tile_sums<decltype(f), Fragments, Walked, InputGroups>(input + ulong(row0) * K * InputGroups, K, planes, column0,
                                                           begin, end, live, sg, lane,
                                              shared, own);
  });
  each_element(live, tid, own, [&](uint row, uint column, float total) {
    if (p.splits > 1) partials[partial(split, row, column)] = total;
    else store(row, column, total);
  });
  if (p.splits == 1) return;
  // One counter per 32 destination columns of each row group.
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
  split_add<GGUF_COLUMN_COLUMNS, kGroupRows, GGUF_COLUMN_THREADS>(
      p.splits, live, tid, [&](uint s, uint row, uint column, uint) { return partials + partial(s, row, column); }, store);
  split_release(counter, tid);
}

struct RankedRow {
  atomic_uint floor;
  float norm;
  atomic_uint best[GGUF_RANKED_TOKENS];
};
static_assert(sizeof(RankedRow) == sizeof(GgufRankedRow), "a ranked row is the same on both sides");
// A simdgroup adds a tile's greatest key to the row's best. Those are of different tiles, so their least is a floor.
inline void rank(device RankedRow &row, uint most, uint key, uint lane) {
  for (bool placed = false;;) {
    uint held = ~0u, at = 0;
    for (uint i = lane; i < most; i += 32) {
      const uint best = atomic_load_explicit(&row.best[i], memory_order_relaxed);
      if (best < held) held = best, at = i;
    }
    uint least = simd_min(held);
    if (lane == 0) atomic_fetch_max_explicit(&row.floor, least, memory_order_relaxed);
    if (placed || key <= least) return;
    const bool first = simd_min(held == least ? lane : 32u) == lane;
    placed = simd_or(uint(first && atomic_compare_exchange_weak_explicit(&row.best[at], &least, key, memory_order_relaxed,
                                                                         memory_order_relaxed)));
  }
}
// The leading bits give each logit to within `norms` times the row's norm. Where that reaches a row's floor, the tile
// reads its whole codes: every logit at or above the last floor is then the whole head's, bit for bit.
template <ushort Fragments>
inline void project_ranked(device const bfloat *input, Planes planes, device const float *norms,
                           device RankedRow *ranked, device float *output, constant GgufRankedParams &params, uint tile,
                           uint sg, uint lane, threadgroup Shared &shared) {
  const GgufColumnParams p = params.column;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32, live = p.rows;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS;
  float own[Fragments][kOutputs];
  output_formats<float>()(p.format, [&](auto f) {
    typedef decltype(f) F;
    if constexpr (F::Id & GGUF_FMT_SPLIT) {
      tile_sums<typename F::Leading, Fragments, false>(input, K, planes, column0, 0, groups, live, sg, lane, shared, own);
      bool reaches = false;
      each_element(live, tid, own, [&](uint row, uint column, float value) {
        const float most = value + norms[column0 + column] * ranked[row].norm;
        reaches |= logit_key(most) >= atomic_load_explicit(&ranked[row].floor, memory_order_relaxed);
      });
      const uint any = simd_or(uint(reaches));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) shared.parts[sg][0][0] = float(any);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float reached = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) reached += shared.parts[s][0][0];
      if (reached == 0.0f) return;
      tile_sums<F, Fragments, false>(input, K, planes, column0, 0, groups, live, sg, lane, shared, own);
      // A simdgroup's elements o are a row's columns.
#pragma unroll
      for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
        for (uint o = 0; o < kOutputs; ++o) {
          const uint row = fi * GGUF_FRAGMENT_ROWS + o * GGUF_COLUMN_SPLITS + sg;
          if (row >= live) continue;
          const uint key = simd_max(column0 + lane < params.tokens ? logit_key(own[fi][o]) : kNoKey);
          rank(ranked[row], params.most, key, lane);
        }
    }
  });
  each_element(live, tid, own, [&](uint row, uint column, float value) {
    output[ulong(row) * p.out_stride + column0 + column] = value;
  });
}

// A hyper-connection mix's up projection (LinearEpilogue::HyperMix): adds normalized * sigmoid(sum) of streams 0..3,
// in order, into each output's running average, so a value is the same bits on any grouping.
template <ushort Fragments, bool Walked>
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint rows_group, uint sg,
                              uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  const uint out_col0 = tile * GGUF_COLUMN_COLUMNS;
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
        constexpr ushort rows = decltype(fragments)::value * GGUF_FRAGMENT_ROWS;
        matrix_sums<F, rows>(input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, stream_col0, sg,
                             groups, GGUF_COLUMN_SPLITS, shared.table, ushort(lane), fold);
      };
      // A last group of at most one fragment's live rows runs that fragment alone.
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

// A tile of one of two projections of one input (gguf_matrix_inputs_whole_m16), its whole K in one threadgroup. In
// project() each of the tile's K partitions has GGUF_COLUMN_SPLITS simdgroups, each summing a chain of groups, whose
// sums a threadgroup adds in simdgroup order and the last one to arrive in partition order. Here kWholeSimdgroups
// simdgroups walk those same chains (matrix_sums, each over the groups project() gives it), up to kWholePasses in turn,
// every other pass from the last simdgroup down, so that the chains one group longer fall evenly; the threadgroup then
// adds them in those orders from its own memory, with no partials in device memory and no arrival to wait for. It takes
// the rows of a decode step alone, at most GGUF_INPUTS_ROWS, of which each lane's sums hold one.
constant constexpr uint kWholeChains = GGUF_COLUMN_SPLITS * GGUF_COLUMN_SPLITS;   // the most a tile has
constant constexpr uint kWholeSimdgroups = GGUF_INPUTS_THREADS / 32, kWholePasses = kWholeChains / kWholeSimdgroups;
constant constexpr uint kWholeSums = GGUF_INPUTS_ROWS * GGUF_COLUMN_COLUMNS / 32;   // a lane's of a chain
constant constexpr uint kWholeHeld = 2 * kWholeChains;   // the chains' rows the threadgroup's memory holds
struct WholeShared {
  half2 table[kQuantPairTableEntries];
  float parts[kWholeHeld * GGUF_COLUMN_COLUMNS];
};
static_assert(kWholeSums == 8 && GGUF_FRAGMENT_ROWS == 2 * GGUF_INPUTS_ROWS, "a lane sums eight columns of one row");
static_assert(kWholeSimdgroups * kWholePasses == kWholeChains, "every chain has its simdgroup and pass");
// The chain (K partition x GGUF_COLUMN_SPLITS + the partition's simdgroup) that simdgroup `sg` walks in `pass`.
inline uint whole_chain(uint pass, uint sg) {
  return pass * kWholeSimdgroups + ((pass & 1) != 0 ? kWholeSimdgroups - 1 - sg : sg);
}
inline void project_whole(device const bfloat *input, Planes planes, device bfloat *output, const GgufColumnParams p,
                          uint tile, uint sg, uint lane, threadgroup WholeShared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32, chains = p.splits * GGUF_COLUMN_SPLITS;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS;
  float own[kWholePasses][kWholeSums];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_INPUTS_THREADS);
#pragma unroll
    for (uint pass = 0; pass < kWholePasses; ++pass) {
      const uint chain = whole_chain(pass, sg), split = chain / GGUF_COLUMN_SPLITS;
      if (chain >= chains) continue;
      const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
      matrix_sums<F, GGUF_FRAGMENT_ROWS>(
          input, K, planes.w0, planes.w1, planes.meta, column0, begin + chain % GGUF_COLUMN_SPLITS, end,
          GGUF_COLUMN_SPLITS, shared.table, ushort(lane), [&](ushort, auto elements) __attribute__((always_inline)) {
            elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
              if (row < GGUF_INPUTS_ROWS) own[pass][column / 16 * 4 + column % 4] = v;
            });
          });
    }
  });
  const ushort2 coord = MatmulLaneQuads::at(ushort(lane));
  // `held` rows at a time: a round's lanes store their chains, then a thread an output adds them.
  const uint held = kWholeHeld / chains, x = coord.x, y = coord.y;
  for (uint first = 0; first < p.rows; first += held) {
    const uint end = min(first + held, p.rows);
    if (y >= first && y < end) {
#pragma unroll
      for (uint pass = 0; pass < kWholePasses; ++pass) {
        const uint chain = whole_chain(pass, sg);
        if (chain >= chains) continue;
#pragma unroll
        for (uint i = 0; i < kWholeSums; ++i)
          shared.parts[(chain * held + y - first) * GGUF_COLUMN_COLUMNS + x + 16 * (i / 4) + i % 4] = own[pass][i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = first + tid / GGUF_COLUMN_COLUMNS, column = tid % GGUF_COLUMN_COLUMNS;
    if (row < end) {
      // Four partitions' sums side by side, each its simdgroups' in order from zero, then the partitions' in order from
      // zero (split_sums), an only one's as it is.
      float total = 0.0f;
      for (uint block = 0; block < p.splits; block += 4) {
        float4 sums = float4(0.0f);
#pragma unroll
        for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) {
          float4 parts;
#pragma unroll
          for (uint i = 0; i < 4; ++i)
            parts[i] = block + i < p.splits
                           ? shared.parts[(((block + i) * GGUF_COLUMN_SPLITS + s) * held + row - first) *
                                              GGUF_COLUMN_COLUMNS + column]
                           : 0.0f;
          sums += parts;
        }
#pragma unroll
        for (uint i = 0; i < 4; ++i)
          if (block + i < p.splits) total = p.splits == 1 ? sums[i] : total + sums[i];
      }
      const ulong at = ulong(row) * p.out_stride + p.out_offset + column0 + column;
      output[at] = gguf_epilogue<EpNone, bfloat>(total, input, at);
    }
    // The next round's chains overwrite what this one's threads read.
    if (end < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// An oQh projection (metal/abi/Trellis.h): a threadgroup per output block, a 16-column strip per simdgroup. The
// output transform adds the centre times the row's input sum, scales the columns, runs H128 and applies the signs.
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
  // One counter per output block.
  device atomic_uint *counter = counters + block0 / TRELLIS_OUTPUT_BLOCK;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
  for (uint row = sg; row < live; row += kSimdgroups) {
    float v[4];
    split_sums(v, p.splits, 4, [&](uint s, uint j) { return partials[partial(s, row, block0 + j * 32 + lane)]; });
    trellis_store_row<Out, Residual>(float4(v[0], v[1], v[2], v[3]), correction(row), scales, output_signs, local0,
                                     residual, output, ulong(row) * p.out_stride + block0, lane);
  }
  split_release(counter, tid);
}

} // namespace gguf_matrix

// One grid covers the eight independent DeepSeek output projections. The group selects the input columns and a disjoint
// output and scratch range.
kernel void gguf_matrix_output8_m16(
    device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
    device coherent(device) float *partials [[buffer(2)]], device atomic_uint *counters [[buffer(3)]],
    device uchar *a0 [[buffer(4)]], device uchar *b0 [[buffer(5)]], device uchar *m0 [[buffer(6)]],
    device uchar *a1 [[buffer(7)]], device uchar *b1 [[buffer(8)]], device uchar *m1 [[buffer(9)]],
    device uchar *a2 [[buffer(10)]], device uchar *b2 [[buffer(11)]], device uchar *m2 [[buffer(12)]],
    device uchar *a3 [[buffer(13)]], device uchar *b3 [[buffer(14)]], device uchar *m3 [[buffer(15)]],
    device uchar *a4 [[buffer(16)]], device uchar *b4 [[buffer(17)]], device uchar *m4 [[buffer(18)]],
    device uchar *a5 [[buffer(19)]], device uchar *b5 [[buffer(20)]], device uchar *m5 [[buffer(21)]],
    device uchar *a6 [[buffer(22)]], device uchar *b6 [[buffer(23)]], device uchar *m6 [[buffer(24)]],
    device uchar *a7 [[buffer(25)]], device uchar *b7 [[buffer(26)]], device uchar *m7 [[buffer(27)]],
    constant GgufColumnParams &params [[buffer(28)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::Planes planes;
  switch (group.z) {
    case 0: planes = {a0, b0, m0}; break;
    case 1: planes = {a1, b1, m1}; break;
    case 2: planes = {a2, b2, m2}; break;
    case 3: planes = {a3, b3, m3}; break;
    case 4: planes = {a4, b4, m4}; break;
    case 5: planes = {a5, b5, m5}; break;
    case 6: planes = {a6, b6, m6}; break;
    case 7: planes = {a7, b7, m7}; break;
    default: return;
  }
  GgufColumnParams p = params;
  p.out_offset = group.z * (p.out_stride / 8);
  gguf_matrix::project<EpNone, 1, false, bfloat, 8>(input + group.z * p.input_size, planes, input, output,
                                            partials, counters, p, group.x, group.y, 0, sg, lane, shared);
}

// Grid (column tiles x row groups, K partitions). _m16, _m32 and _m48 take up to that many rows, _w32 walks pairs of
// fragments; _r adds the residual, _g the gate, _u the hyper-connection mix, _l stores a mix's low step, _c the clamped square.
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
// Grid (the segments' columns / GGUF_COLUMN_COLUMNS x row groups, K partitions).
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
                   device const bfloat *normalized [[buffer(5)]], constant GgufMatrixParams &p [[buffer(6)]],  \
                   GGUF_MATRIX_WALK_ARGS) {                                                                    \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    const uint2 at = gguf_matrix::walk<F, W>(group.x, grid.x, p.column.rows, p.walk);                          \
    gguf_matrix::project_hyper_mix<F, W>(input, {w0, w1, meta}, normalized, output, p.column, at.x, at.y, sg,  \
                                         lane, shared);                                                        \
  }
#define GGUF_MATRIX_ROWS(F, W, R)                                                                              \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_##R, EpNone, bfloat, F, W)                                                   \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_f32_##R, EpNone, float, F, W)                                                \
  GGUF_MATRIX_PLAIN(gguf_matrix_l_##R, EpHyperLow, bfloat, F, W)                                               \
  GGUF_MATRIX_PLAIN(gguf_matrix_c_##R, EpClampedSquare, bfloat, F, W)                                          \
  GGUF_MATRIX_AUX(gguf_matrix_r_##R, EpResidual, F, W)                                                         \
  GGUF_MATRIX_AUX(gguf_matrix_g_##R, EpUpWithGate, F, W)                                                       \
  GGUF_MATRIX_MIX(gguf_matrix_u_##R, F, W)                                                                     \
  GGUF_MATRIX_FUSED(gguf_matrix_fused_##R, F, W)
#define GGUF_MATRIX_RANKED(Name, F)                                                                            \
  kernel void Name(GGUF_MATRIX_ARGS, device const float *norms [[buffer(4)]],                                  \
                   device gguf_matrix::RankedRow *ranked [[buffer(5)]], device float *output [[buffer(6)]],    \
                   constant GgufRankedParams &p [[buffer(7)]], GGUF_MATRIX_THREAD_ARGS) {                      \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    gguf_matrix::project_ranked<F>(input, {w0, w1, meta}, norms, ranked, output, p, group.x, sg, lane, shared); \
  }
GGUF_MATRIX_RANKED(gguf_matrix_ranked_m16, 1)
GGUF_MATRIX_RANKED(gguf_matrix_ranked_m32, 2)
#undef GGUF_MATRIX_RANKED
// Empties a row's ranks and takes its input's norm.
kernel void gguf_rank_rows(device const bfloat *input [[buffer(0)]], device GgufRankedRow *ranked [[buffer(1)]],
                           constant uint &inputs [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[GGUF_COLUMN_SPLITS];
  float sum = 0.0f;
  for (uint i = tid; i < inputs; i += GGUF_COLUMN_THREADS) {
    const float x = float(input[ulong(row) * inputs + i]);
    sum += x * x;
  }
  sum = simd_sum(sum);
  if (lane == 0) parts[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < GGUF_RANKED_TOKENS) ranked[row].best[tid] = kNoKey;
  if (tid) return;
  float total = 0.0f;
  for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += parts[s];
  ranked[row].floor = kNoKey;
  ranked[row].norm = sqrt(total);
}
// The most a unit input moves a logit past its leading bits' sum (Cauchy-Schwarz), and 2^-11 |W| for the rounding.
kernel void gguf_split_norms(device uchar *w0 [[buffer(0)]], device uchar *w1 [[buffer(1)]],
                             device uchar *meta [[buffer(2)]], device float *norms [[buffer(3)]],
                             constant GgufColumnParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint groups = p.input_size / 32;
  float moved = 0.0f, whole = 0.0f;
  output_formats<float>()(p.format, [&](auto f) {
    typedef decltype(f) W;
    if constexpr (W::Id & GGUF_FMT_SPLIT) {
      typedef typename W::Leading L;
      for (uint i = lane; i < 4 * groups; i += 32) {
        const uint g = i / 4;
        const ulong at = quant_tile_index(row, g, groups);
        device uchar *m = meta + quant_tile_index(row, g / W::MetaGroups, groups / W::MetaGroups) * W::MetaBytes;
        const auto q = W::loadChunk(w0 + at * W::P0, w1 + at * W::P1, i % 4);
        const auto leading = L::loadChunk(w0 + at * L::P0, w1, i % 4);
        half4 lo, hi, near, far;
        threadgroup half2 *none = nullptr;
        dequant_chunk<W>(q, dequant_coef_at<W>(m, g % W::MetaGroups, q), none, lo, hi);
        dequant_chunk<L>(leading, dequant_coef_at<L>(m, g % L::MetaGroups, leading), none, near, far);
        const float4 a = float4(lo) - float4(near), b = float4(hi) - float4(far);
        moved += dot(a, a) + dot(b, b);
        whole += dot(float4(lo), float4(lo)) + dot(float4(hi), float4(hi));
      }
    }
  });
  moved = simd_sum(moved), whole = simd_sum(whole);
  if (lane == 0) norms[row] = sqrt(moved) * (1.0f + 0x1p-10f) + sqrt(whole) * 0x1p-11f;
}
GGUF_MATRIX_ROWS(1, false, m16)
GGUF_MATRIX_ROWS(2, false, m32)
GGUF_MATRIX_ROWS(2, true, w32)
// Unsplit plain Q4_K projections of 33-48 rows can share one group instead of walking two.
GGUF_MATRIX_PLAIN(gguf_matrix_a_m48, EpNone, bfloat, 3, false)
GGUF_MATRIX_FUSED(gguf_matrix_fused_m48, 3, false)
#undef GGUF_MATRIX_ROWS
// gguf_matrix_a_m16 for one live row of an unsplit matrix of K inputs and Columns outputs, with these numbers in the
// code (ops::Linear::addProjectionFixed): no parameters are bound, so nothing waits for them before the first weights
// are asked for. The same function computes it. Bindings: input, the tensor's planes, output.
#define GGUF_MATRIX_FIXED(K, Columns)                                                                          \
  kernel void gguf_matrix_a_fixed_##K##_##Columns(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],       \
                                                  GGUF_MATRIX_THREAD_ARGS) {                                   \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    const GgufColumnParams p{1, K, Columns, 0, kFusedFormat0, 1};                                              \
    gguf_matrix::project<EpNone, 1, false, bfloat>(input, {w0, w1, meta}, input, output, nullptr, nullptr, p, group.x, \
                                            0, 0, sg, lane, shared);                                           \
  }
// DeepSeek-V4.1's second output matrix, and the keys and values of its Engram.
GGUF_MATRIX_FIXED(8192, 5120)
GGUF_MATRIX_FIXED(6144, 25600)
#undef GGUF_MATRIX_FIXED
// The same two projections, a tile's whole K in one threadgroup of GGUF_INPUTS_THREADS (gguf_matrix::project_whole):
// the same chains, added in the same order. The grid is the projections' tiles in turn. Bindings: input, each
// projection's planes and output; then GgufInputsParams, of at most GGUF_INPUTS_ROWS rows.
[[max_total_threads_per_threadgroup(GGUF_INPUTS_THREADS)]] kernel void gguf_matrix_inputs_whole_m16(
    device const bfloat *input [[buffer(0)]], device uchar *a0 [[buffer(1)]], device uchar *b0 [[buffer(2)]],
    device uchar *m0 [[buffer(3)]], device bfloat *output0 [[buffer(4)]], device uchar *a1 [[buffer(5)]],
    device uchar *b1 [[buffer(6)]], device uchar *m1 [[buffer(7)]], device bfloat *output1 [[buffer(8)]],
    constant GgufInputsParams &p [[buffer(9)]], GGUF_MATRIX_THREAD_ARGS) {
  threadgroup gguf_matrix::WholeShared shared;
  const uint tiles0 = p.cols[0] / GGUF_COLUMN_COLUMNS, s = group.x < tiles0 ? 0 : 1;
  const gguf_matrix::Planes planes{s ? a1 : a0, s ? b1 : b0, s ? m1 : m0};
  const GgufColumnParams segment{p.rows, p.input_size, p.cols[s], 0, p.fmt[s], p.splits[s]};
  gguf_matrix::project_whole(input, planes, s ? output1 : output0, segment, group.x - (s ? tiles0 : 0), sg, lane,
                             shared);
}
// Grid (the segments' output blocks, K partitions); _m<R> takes up to R rows, `s` stages its weights.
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
