// Decode projections of 3 to 64 rows (ops::LinearTile::GgufMatrix): the column tile's grid, a threadgroup of
// GGUF_COLUMN_SPLITS simdgroups along K over GGUF_COLUMN_COLUMNS columns of one K partition (grid.y), whose
// simdgroups run matmul2d on 16-row fragments with the weights decoded into registers (kernels/common/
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
  float parts[GGUF_COLUMN_SPLITS][kMatrixFragmentRows][GGUF_COLUMN_COLUMNS];
  uint arrival;
};

// The outputs a thread folds of a fi: elements t and t + 256 of its 16 x 32.
constant constexpr uint kOutputs = kMatrixFragmentRows * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;

template <GgufEpilogue Ep, ushort Fragments, class Out>
inline void project(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                    device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                    uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  // The row group's rows: [row0, row0 + live) of the plan's, Fragments fragments' worth each.
  constexpr uint kGroupRows = Fragments * kMatrixFragmentRows;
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
    matrix_sums<F, Fragments>(
        input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS,
        shared.table, ushort(lane), [&](ushort fi, auto elements) __attribute__((always_inline)) {
          // The fragment's live rows, which alone meet: a plan's rows past them are padding.
          const uint first = uint(fi) * kMatrixFragmentRows,
                     rows = live > first ? min(live - first, uint(kMatrixFragmentRows)) : 0;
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
        });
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
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + fi * kMatrixFragmentRows + row;
      if (r >= row0 + live) continue;
      const float total =
          split_sum(own[fi][o], split, p.splits, [&](uint s) { return partials[partial(s, r, column)]; });
      output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
    }
  split_release(counter, tid);
}

// One-pass gate/up (LinearConfig::oneGateUpPass, up to kMaximumMatrixPairRows = 16
// rows): both tensors share the input rows loaded into L1 per 32-input group
// and reduce in exact gguf_matrix_a / gguf_matrix_g order, writing
// bf16(up) * silu(bf16(gate)) directly to output with zero gate scratch traffic.
inline void project_gate_up(device const bfloat *input, Planes gate_planes, Planes up_planes, device bfloat *output,
                            device coherent(device) float *partials, device atomic_uint *counters,
                            const GgufColumnParams p, uint tile, uint split, uint sg, uint lane,
                            threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint live = min(p.rows, uint(kMatrixFragmentRows));
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const uint partial_width = 2 * p.out_stride;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, ushort t, uint row, uint column) {
    return (ulong(s) * p.rows + row) * partial_width + ulong(t) * p.out_stride + destination0 + column;
  };
  float own[2][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums_gate_up<F>(
        input, K, gate_planes.w0, gate_planes.w1, gate_planes.meta, up_planes.w0, up_planes.w1,
        up_planes.meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS, shared.table, ushort(lane),
        [&](ushort t, auto elements) __attribute__((always_inline)) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < live) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS;
            if (row >= live) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[t][o] = total;
            if (p.splits > 1) {
              partials[partial(split, t, row, column)] = total;
            } else if (t == 1) {
              output[at(row, column)] = bfloat(float(bfloat(total)) * splash_silu(float(bfloat(own[0][o]))));
            }
          }
        });
  });
  if (p.splits == 1) return;
  device atomic_uint *counter = counters + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) {
    const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
               column = index % GGUF_COLUMN_COLUMNS;
    if (row >= live) continue;
    const float g_total =
        split_sum(own[0][o], split, p.splits, [&](uint s) { return partials[partial(s, 0, row, column)]; });
    const float u_total =
        split_sum(own[1][o], split, p.splits, [&](uint s) { return partials[partial(s, 1, row, column)]; });
    output[at(row, column)] = bfloat(float(bfloat(u_total)) * splash_silu(float(bfloat(g_total))));
  }
  split_release(counter, tid);
}

// Fused hyper-connection up projection + stream average (LinearEpilogue::HyperMix):
// all GGUF_COLUMN_SPLITS simdgroups (256 threads) run one 16-row fragment per
// threadgroup (grid.z = ceil(rows / 16)) over the 32 output columns of `mixed`,
// walking K in exact gguf_matrix_a order for each stream s = 0..3 and folding
// normalized * sigmoid(bf16(gate)) directly into registers with zero gate DRAM
// traffic.
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint rows_group, uint sg,
                              uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  const uint row0 = rows_group * kMatrixFragmentRows, live = min(p.rows - row0, uint(kMatrixFragmentRows));
  const uint out_col0 = tile * GGUF_COLUMN_COLUMNS;
  float mix_sum[kOutputs];
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) mix_sum[o] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    for (uint stream = 0; stream < HYPER_CONNECTION_MAXIMUM_STREAMS; ++stream) {
      const uint stream_col0 = stream * hidden + out_col0;
      matrix_sums<F, 1>(
          input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, stream_col0, sg, groups, GGUF_COLUMN_SPLITS,
          shared.table, ushort(lane), [&](ushort, auto elements) __attribute__((always_inline)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            elements([&](uint row, uint col, float v) __attribute__((always_inline)) {
              if (row < live) shared.parts[sg][row][col] = v;
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint o = 0; o < kOutputs; ++o) {
              const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                         col = index % GGUF_COLUMN_COLUMNS;
              if (row >= live) continue;
              float total = 0.0f;
              for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][col];
              const ulong norm_at = ulong(row0 + row) * p.out_stride + stream_col0 + col;
              mix_sum[o] = hyper_mix_accum(mix_sum[o], float(normalized[norm_at]), float(bfloat(total)));
            }
          });
    }
  });
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) {
    const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
               col = index % GGUF_COLUMN_COLUMNS;
    if (row >= live) continue;
    output[ulong(row0 + row) * hidden + out_col0 + col] = hyper_mix_finish(mix_sum[o]);
  }
}


// An oQh projection on the matrix tile (ops::Linear, metal/abi/Trellis.h): its input the rotated rows
// (InputRotation), its plan's K partitions (grid.y) as project's and its rows one row group, a threadgroup per output
// block of TRELLIS_OUTPUT_BLOCK columns of segment `segment` (`block` within it, grid.x over the segments' blocks as a
// fused projection's, kernels/common/gguf_segments.h), whose output transform mixes the block's columns: a 16-column
// strip per simdgroup, trellis_tile_parts(Staged) simdgroups along K of each (trellis_strip_sums), each 64-input unit
// decoded once for every fragment of the rows. Unsplit, the threadgroup holds the whole K and transforms each
// fragment's rows itself; split, it stores its fp32 partials and the last partition to arrive adds them in split
// order and transforms. The transform adds the rest of the centre times the row's input sum (codes up to T3), scales
// the columns, runs H128 and applies the output signs, then stores as project does (bf16, fp32 for the indexer's
// rows, or bf16 plus the residual). Function constants 0 to 2 hold the codes of the pipeline, as the fused formats do.
// A threadgroup's memory: each K part's sums of a fragment over the block, each simdgroup's stage of a unit's 16 x 64
// weights (Staged, trellis_strip_sums), which the lanes store as half4, and the split's arrival.
template <bool Staged> struct TrellisShared {
  float parts[trellis_tile_parts(Staged)][kMatrixFragmentRows][TRELLIS_OUTPUT_BLOCK];
  alignas(half4) half stage[Staged ? TRELLIS_TILE_STRIPS : 1][Staged ? 16 * 64 : 1];
  uint arrival;
};
static_assert(alignof(TrellisShared<true>) % alignof(half4) == 0 &&
                  __builtin_offsetof(TrellisShared<true>, stage) % alignof(half4) == 0,
              "the lanes store half4 into the stage");

template <ushort Fragments, class Out, bool Residual, bool Staged>
inline void project_trellis(device const bfloat *input, device const uint *tiles, device const uint *signs,
                            device const float *scales, device const bfloat *residual, device Out *output,
                            device coherent(device) float *partials, device atomic_uint *counters,
                            constant GgufTrellisParams &p, uint segment, uint block, uint split, uint sg, uint lane,
                            threadgroup TrellisShared<Staged> &shared) {
  constexpr uint kParts = trellis_tile_parts(Staged), kThreads = trellis_tile_threads(Staged),
                 kSimdgroups = kThreads / 32;
  const uint tid = sg * 32 + lane, K = p.input_size, units = K / 64;
  constexpr uint kGroupRows = Fragments * kMatrixFragmentRows;
  const uint live = min(p.rows, kGroupRows);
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
    trellis_strip_sums<Fragments, Staged, Split>(
        input, low, K, tiles + ulong(local0 / 16 + strip) * strip_words, code, begin + part, end, kParts,
        ushort(lane), shared.stage[Staged ? strip : 0],
        [&](ushort fi, auto elements) __attribute__((always_inline)) {
          const uint first = uint(fi) * kMatrixFragmentRows,
                     rows = live > first ? min(live - first, uint(kMatrixFragmentRows)) : 0;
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

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS, K partitions, row groups), GGUF_COLUMN_THREADS threads; a row
// group holds up to 16 F rows (F fragments: _m16, _m32, _m48, _m64), and the input buffer holds as many a row group
// (ops::matrixRowGroups: a decode step of 65 to 128 rows runs two). Bindings: input, the
// tensor's planes (w0, w1, meta), output; then the residual (_r) or the gate scratch (_g), none for _a and _l; then the
// split partials and counters (any buffer when unsplit) and GgufColumnParams.
#define GGUF_MATRIX_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_MATRIX_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_MATRIX_THREAD_ARGS                                                                                \
  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_MATRIX_PLAIN(Name, Ep, Out, F)                                                                    \
  kernel void Name(GGUF_MATRIX_ARGS, device Out *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_MATRIX_THREAD_ARGS) {                      \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    gguf_matrix::project<Ep, F, Out>(input, {w0, w1, meta}, input, output, partials, counters, p, group.x,     \
                                     group.y, group.z, sg, lane, shared);                                      \
  }
#define GGUF_MATRIX_AUX(Name, Ep, F)                                                                           \
  kernel void Name(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]], device const bfloat *aux [[buffer(5)]], \
                   GGUF_MATRIX_SPLIT_ARGS(6), constant GgufColumnParams &p [[buffer(8)]], GGUF_MATRIX_THREAD_ARGS) { \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    gguf_matrix::project<Ep, F, bfloat>(input, {w0, w1, meta}, aux, output, partials, counters, p, group.x,    \
                                        group.y, group.z, sg, lane, shared);                                   \
  }
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), as gguf_column_fused runs them:
// the threadgroup's columns pick their segment, whose planes and format they decode as the segment's own dispatch
// does. Grid (the segments' columns / GGUF_COLUMN_COLUMNS, K partitions). Bindings: input, the segments' planes,
// output, the split partials and counters; then GgufColumnFusedParams.
#define GGUF_MATRIX_FUSED(Name, F)                                                                             \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   GGUF_MATRIX_SPLIT_ARGS(11), constant GgufColumnFusedParams &p [[buffer(13)]],               \
                   GGUF_MATRIX_THREAD_ARGS) {                                                                  \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);                                                     \
    const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};      \
    gguf_matrix::project<EpNone, F, bfloat>(input, {w0, w1, meta}, input, output, partials, counters, segment, \
                                            local, group.y, group.z, sg, lane, shared);                        \
  }
kernel void gguf_matrix_u_m16(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],
                              device const bfloat *normalized [[buffer(5)]], GGUF_MATRIX_SPLIT_ARGS(6),
                              constant GgufColumnParams &p [[buffer(8)]], GGUF_MATRIX_THREAD_ARGS) {
  (void)partials;
  (void)counters;
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_hyper_mix(input, {w0, w1, meta}, normalized, output, p, group.x, group.z, sg, lane, shared);
}
kernel void gguf_matrix_gate_up_m16(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],
                                    device uchar *uw0 [[buffer(5)]], device uchar *uw1 [[buffer(6)]],
                                    device uchar *umeta [[buffer(7)]], GGUF_MATRIX_SPLIT_ARGS(8),
                                    constant GgufColumnParams &p [[buffer(10)]], GGUF_MATRIX_THREAD_ARGS) {
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_gate_up(input, {w0, w1, meta}, {uw0, uw1, umeta}, output, partials, counters, p, group.x,
                               group.y, sg, lane, shared);
}
#define GGUF_MATRIX_ROWS(F, R)                                                                                 \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_m##R, EpNone, bfloat, F)                                                     \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_f32_m##R, EpNone, float, F)                                                  \
  GGUF_MATRIX_PLAIN(gguf_matrix_l_m##R, EpHyperLow, bfloat, F)                                                 \
  GGUF_MATRIX_AUX(gguf_matrix_r_m##R, EpResidual, F)                                                           \
  GGUF_MATRIX_AUX(gguf_matrix_g_m##R, EpUpWithGate, F)                                                         \
  GGUF_MATRIX_FUSED(gguf_matrix_fused_m##R, F)
GGUF_MATRIX_ROWS(1, 16)
GGUF_MATRIX_ROWS(2, 32)
GGUF_MATRIX_ROWS(3, 48)
GGUF_MATRIX_ROWS(4, 64)
#undef GGUF_MATRIX_ROWS
// An oQh projection (gguf_matrix::project_trellis): grid (its segments' output blocks, K partitions),
// trellis_tile_threads(Staged) threads; the instances `s` stage their weights (Staged, trellis_strip_sums).
// Bindings: the rotated rows (InputRotation), each segment's tiles, signs and row scales (GGUF_SEGMENTS), output, the
// residual (any buffer but for _r), the partials and counters, then GgufTrellisParams.
#define GGUF_MATRIX_TRELLIS(Name, Out, Residual, F, Staged)                                                    \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]], \
                   device const bfloat *residual [[buffer(11)]], GGUF_MATRIX_SPLIT_ARGS(12),                  \
                   constant GgufTrellisParams &p [[buffer(14)]], GGUF_MATRIX_THREAD_ARGS) {                   \
    threadgroup gguf_matrix::TrellisShared<Staged> shared;                                                     \
    GGUF_SEGMENT_OF(group.x, p.cols, TRELLIS_OUTPUT_BLOCK);                                                    \
    gguf_matrix::project_trellis<F, Out, Residual, Staged>(                                                    \
        input, reinterpret_cast<device const uint *>(w0), reinterpret_cast<device const uint *>(w1),          \
        reinterpret_cast<device const float *>(meta), residual, output, partials, counters, p, s, local, group.y, \
        sg, lane, shared);                                                                                     \
  }
#define GGUF_MATRIX_TRELLIS_ROWS(F, R)                                                                         \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_a_m##R, bfloat, false, F, false)                                     \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_a_f32_m##R, float, false, F, false)                                  \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_r_m##R, bfloat, true, F, false)                                      \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_sa_m##R, bfloat, false, F, true)                                     \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_sa_f32_m##R, float, false, F, true)                                  \
  GGUF_MATRIX_TRELLIS(gguf_matrix_trellis_sr_m##R, bfloat, true, F, true)
GGUF_MATRIX_TRELLIS_ROWS(1, 16)
GGUF_MATRIX_TRELLIS_ROWS(2, 32)
GGUF_MATRIX_TRELLIS_ROWS(3, 48)
GGUF_MATRIX_TRELLIS_ROWS(4, 64)
#undef GGUF_MATRIX_TRELLIS_ROWS
#undef GGUF_MATRIX_TRELLIS
#undef GGUF_MATRIX_FUSED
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
