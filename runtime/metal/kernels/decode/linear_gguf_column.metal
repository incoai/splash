// Decode projections of a few live rows (ops::LinearTile::GgufColumn): a GEMV in registers, a lane an output column.
// Parts add in simdgroup order, then partitions in theirs, so a column's value depends on its K partitions alone.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_float_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_column {

struct Planes {
  device uchar *w0, *w1, *meta;
};

// The codebook formats' pair table and each simdgroup's parts of the live rows' sums.
template <bool GateUp> struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GateUp ? 2 : 1][GGUF_COLUMN_ROWS][32];
};

template <GgufEpilogue Ep, bool GateUp, class Out>
inline void project(device const bfloat *input, Planes planes, Planes up, device const bfloat *aux,
                    device Out *output, device coherent(device) float *partials, device atomic_uint *counters,
                    const GgufColumnParams p, uint tile, uint split, uint sg, uint lane,
                    threadgroup Shared<GateUp> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS, Tensors = GateUp ? 2 : 1;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint first = begin + sg * (end - begin) / GGUF_COLUMN_SPLITS,
             last = begin + (sg + 1) * (end - begin) / GGUF_COLUMN_SPLITS;
  const uint column = tile * GGUF_COLUMN_COLUMNS + lane;
  float sums[Tensors][Rows];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table,
                        sums[0]);
    if constexpr (GateUp)
      column_dot<F, Rows>(input, p.rows, K, up.w0, up.w1, up.meta, column, first, last, shared.table, sums[1]);
  });
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) shared.parts[sg][t][r][lane] = sums[t][r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= p.rows) break;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][t][r][lane];
      sums[t][r] = total;
    }
  const uint destination = p.out_offset + column;
  if (p.splits > 1) {
    // [split][row][column]; the last partition to arrive adds them in split order (kernels/common/split_reduce.h).
    const uint width = Tensors * p.out_stride;
    const auto at = [&](uint s, uint t, uint r) { return (ulong(s) * p.rows + r) * width + t * p.out_stride + destination; };
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        partials[at(split, t, r)] = sums[t][r];
      }
    device atomic_uint *counter = counters + p.out_offset / GGUF_COLUMN_COLUMNS + tile;
    if (!split_arrive_last_simdgroup(counter, p.splits, lane)) return;
    float totals[Rows * Tensors];
    split_sums(totals, p.splits, p.rows * Tensors, [&](uint s, uint i) {
      const uint t = i % Tensors, r = i / Tensors;
      return s == split ? sums[t][r] : partials[at(s, t, r)];
    });
#pragma unroll
    for (ushort i = 0; i < Rows * Tensors; ++i) sums[i % Tensors][i / Tensors] = totals[i];
    split_release(counter, lane);
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    const ulong at = ulong(r) * p.out_stride + destination;
    if constexpr (GateUp)
      output[at] = Out(float(bfloat(sums[1][r])) * splash_silu(float(bfloat(sums[0][r]))));
    else
      output[at] = gguf_epilogue<Ep, Out>(sums[0][r], aux, at);
  }
}

// Fused hyper-connection up projection and stream average (LinearEpilogue::HyperMix), bit for bit gguf_column_a's.
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint sg, uint lane,
                              threadgroup Shared<false> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint first = sg * groups / GGUF_COLUMN_SPLITS, last = (sg + 1) * groups / GGUF_COLUMN_SPLITS;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  const uint out_col = tile * GGUF_COLUMN_COLUMNS + lane;
  float mix_sum[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) mix_sum[r] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    for (uint stream = 0; stream < HYPER_CONNECTION_MAXIMUM_STREAMS; ++stream) {
      const uint column = stream * hidden + out_col;
      float sums[Rows];
      column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table,
                          sums);
      if (stream > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) shared.parts[sg][0][r][lane] = sums[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!sg) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          if (r >= p.rows) break;
          float total = 0.0f;
          for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][0][r][lane];
          const ulong norm_at = ulong(r) * p.out_stride + column;
          mix_sum[r] = hyper_mix_accum(mix_sum[r], float(normalized[norm_at]), float(bfloat(total)));
        }
      }
    }
  });
  if (sg) return;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    output[ulong(r) * hidden + out_col] = hyper_mix_finish(mix_sum[r]);
  }
}

} // namespace gguf_column

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS, K partitions), GGUF_COLUMN_THREADS threads.
#define GGUF_COLUMN_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_COLUMN_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_COLUMN_THREAD_ARGS                                                                                \
  uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_COLUMN_PLAIN(Name, Ep, Out)                                                                       \
  kernel void Name(GGUF_COLUMN_ARGS, device Out *output [[buffer(4)]], GGUF_COLUMN_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_COLUMN_THREAD_ARGS) {                      \
    threadgroup gguf_column::Shared<false> shared;                                                             \
    gguf_column::project<Ep, false, Out>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,       \
                                         counters, p, group.x, group.y, sg, lane, shared);                     \
  }
GGUF_COLUMN_PLAIN(gguf_column_a, EpNone, bfloat)
GGUF_COLUMN_PLAIN(gguf_column_a_f32, EpNone, float)
GGUF_COLUMN_PLAIN(gguf_column_l, EpHyperLow, bfloat)
GGUF_COLUMN_PLAIN(gguf_column_c, EpClampedSquare, bfloat)
kernel void gguf_column_gate_up(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                                device uchar *up_w0 [[buffer(5)]], device uchar *up_w1 [[buffer(6)]],
                                device uchar *up_meta [[buffer(7)]], GGUF_COLUMN_SPLIT_ARGS(8),
                                constant GgufColumnParams &p [[buffer(10)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<true> shared;
  gguf_column::project<EpNone, true, bfloat>(input, {w0, w1, meta}, {up_w0, up_w1, up_meta}, input, output, partials,
                                             counters, p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_r(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                          device const bfloat *residual [[buffer(5)]], GGUF_COLUMN_SPLIT_ARGS(6),
                          constant GgufColumnParams &p [[buffer(8)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  gguf_column::project<EpResidual, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, residual, output, partials,
                                                  counters, p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_u(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                          device const bfloat *normalized [[buffer(5)]], constant GgufColumnParams &p [[buffer(6)]],
                          GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  gguf_column::project_hyper_mix(input, {w0, w1, meta}, normalized, output, p, group.x, sg, lane, shared);
}
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), bit for bit as in their own.
kernel void gguf_column_fused(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS,
                              device bfloat *output [[buffer(10)]], GGUF_COLUMN_SPLIT_ARGS(11),
                              constant GgufColumnFusedParams &p [[buffer(13)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);
  const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};
  gguf_column::project<EpNone, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,
                                              counters, segment, local, group.y, sg, lane, shared);
}
#undef GGUF_COLUMN_PLAIN
// The same with float projections of the input beside the segments (ops::Linear::addColumnFloats): their 8-column tiles
// follow the segments' in the grid and run in partition 0. Every output is its own kernel's bit for bit.
static_assert(GGUF_COLUMN_THREADS == 32 * GGUF_FLOAT_SPLITS, "the column and float tiles take one threadgroup size");
static_assert(GGUF_COLUMN_ROWS <= 8, "the column tile's rows fit one float fragment");
namespace gguf_column {
union FloatShared {
  Shared<false> column;
  float2 parts[GGUF_FLOAT_SPLITS * 32];  // of one 8-row fragment
};
} // namespace gguf_column

// A float slot past the last binds the last's buffers again and takes no tiles.
#define GGUF_COLUMN_FUSED_FLOAT(Name, W, T)                                                                      \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   GGUF_COLUMN_SPLIT_ARGS(11), device const uchar *fw0 [[buffer(13)]], device T *fo0 [[buffer(14)]], \
                   device const uchar *fw1 [[buffer(15)]], device T *fo1 [[buffer(16)]],                         \
                   constant GgufColumnFloatParams &both [[buffer(17)]], GGUF_COLUMN_THREAD_ARGS) {                \
    threadgroup gguf_column::FloatShared shared;                                                                 \
    constant GgufColumnFusedParams &p = both.column;                                                             \
    const uint tiles = (p.cols[0] + p.cols[1] + p.cols[2]) / GGUF_COLUMN_COLUMNS;                                \
    if (group.x >= tiles) {                                                                                      \
      if (group.y) return;                                                                                       \
      gguf_float::project<W, T, 1>(                                                                              \
          input, float_projection(both.floats, group.x - tiles, GGUF_FLOAT_COLUMNS, fw0, fo0, fw1, fo1),         \
          both.floats, 0, sg, lane, shared.parts);                                                               \
      return;                                                                                                    \
    }                                                                                                            \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);                                                       \
    const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};         \
    gguf_column::project<EpNone, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,  \
                                                counters, segment, local, group.y, sg, lane, shared.column);     \
  }
GGUF_COLUMN_FUSED_FLOAT(gguf_column_fused_float_f32_bf16, float, bfloat)
GGUF_COLUMN_FUSED_FLOAT(gguf_column_fused_float_f32_f32, float, float)
GGUF_COLUMN_FUSED_FLOAT(gguf_column_fused_float_bf16_bf16, bfloat, bfloat)
GGUF_COLUMN_FUSED_FLOAT(gguf_column_fused_float_bf16_f32, bfloat, float)
#undef GGUF_COLUMN_FUSED_FLOAT
#undef GGUF_COLUMN_THREAD_ARGS
#undef GGUF_COLUMN_SPLIT_ARGS
#undef GGUF_COLUMN_ARGS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
