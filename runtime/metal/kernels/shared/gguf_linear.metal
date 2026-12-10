// GGUF quantized GEMMs (K-quants, i-quants, Q8_0) for Apple9 and Apple10.
// Decode weights with FP32 group coefficients, then round once to the half tile,
// matching llama.cpp Metal dequantize.h / mul_mm.metal (MIT notice in THIRD_PARTY_NOTICES). Keep activations BF16.
// Weight planes and meta in the MDGG0001 layout (metal/abi/QuantFormat.h), decoded by kernels/common/quant_formats.h.
// Activations bf16 [rows][K]; weights staged as fp16 in threadgroup memory; fp32 accumulation; bf16 output (fp32 from
// the _a_f32 instances, the logits). Rotated PQ2_0 decode also runs in int8 activations (gguf_decode_int8_*, below):
// int8 codes, int32 accumulation per 128-input block.
// Keep the source order of float operations, which Metal's default fast math lets the compiler reassociate. Set
// before the includes, so it also holds for the shared format and reduction code compiled here.
#pragma clang fp reassociate(off)
#include "metal/abi/DenseLinear.h"
#include "metal/abi/Lora.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/split_reduce.h"

// A tile's sums over every K partition, handed to store(row, column, sum). One partition stores its own; more publish
// fp32 partials [split][Rows][destination column] (kernels/common/split_reduce.h) and the last arriving partition adds
// them in split order. `column0` is the simdgroup's first destination column, `counter` its threadgroup's (one per 64
// destination columns: the segments of a projection never share one).
template <ushort Rows, class Acc, class Store>
inline void gguf_store_sums(thread Acc &acc, uint splits, uint split, device coherent(device) float *partials,
                            device atomic_uint *counter, uint stride, uint column0, uint thread_index,
                            threadgroup uint *arrival, Store store) {
  if (splits == 1) { gguf_elements(acc, store); return; }
  const auto at = [&](uint s, uint row, uint column) { return (ulong(s) * Rows + row) * stride + column0 + column; };
  gguf_elements(acc, [&](uint row, uint column, float v) { partials[at(split, row, column)] = v; });
  if (!split_arrive_last(counter, splits, thread_index, arrival)) return;
  gguf_elements(acc, [&](uint row, uint column, float v) {
    store(row, column, split_sum(v, split, splits, [&](uint s) { return partials[at(s, row, column)]; }));
  });
  split_release(counter, thread_index);
}
// A gate/up pair's sums over every K partition, stored as bf16(up) * silu(bf16(gate)). One partition stores its own;
// more publish fp32 partials [split][Rows][2 * stride], the gate's columns then the up's at stride on, and the last
// arriving partition adds each in split order. `counter` is the simdgroup's (one per 32 destination columns).
template <ushort Rows, class Acc>
inline void gguf_store_gate_up(thread Acc &gate, thread Acc &up, uint splits, uint split,
                               device coherent(device) float *partials, device atomic_uint *counter, uint stride,
                               uint column0, uint lane, threadgroup uint *arrival, device bfloat *output) {
  const auto value = [](float g, float u) { return bfloat(float(bfloat(u)) * splash_silu(float(bfloat(g)))); };
  const auto out = [&](uint row, uint column) { return ulong(row) * stride + column0 + column; };
  if (splits == 1) {
#pragma unroll
    for (ushort i = 0; i < gate.get_capacity(); ++i) {
      if (!gate.is_valid_element(i)) continue;
      const auto index = gate.get_multidimensional_index(i);
      output[out(index[1], index[0])] = value(gate[i], up[i]);
    }
    return;
  }
  const auto at = [&](uint s, uint row, uint column) {
    return (ulong(s) * Rows + row) * (2 * stride) + column0 + column;
  };
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    if (!gate.is_valid_element(i)) continue;
    const auto index = gate.get_multidimensional_index(i);
    partials[at(split, index[1], index[0])] = gate[i];
    partials[at(split, index[1], index[0]) + stride] = up[i];
  }
  if (!split_arrive_last(counter, splits, lane, arrival)) return;
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    if (!gate.is_valid_element(i)) continue;
    const auto index = gate.get_multidimensional_index(i);
    const uint row = index[1], column = index[0];
    const float g = split_sum(float(gate[i]), split, splits, [&](uint s) { return partials[at(s, row, column)]; });
    const float u = split_sum(float(up[i]), split, splits,
                              [&](uint s) { return partials[at(s, row, column) + stride]; });
    output[out(row, column)] = value(g, u);
  }
  split_release(counter, lane);
}

// ---------------- prefill tiles: a shared B stage (TileN x KS, all threads dequantize), each simdgroup owns RowsPerSG
// rows. `rows` counts the chunk's rows from the tile's first: simdgroups past them (the last tile of a chunk that is
// not a multiple of the tile) skip their matmuls and stores, so a chunk costs its rows rounded up to RowsPerSG rather
// than to the tile (a 33-row chunk: 1.7x faster than a 128-row tile). Full tiles run this loop too; a branch-free copy
// for them is no faster.
// gguf_prefill_sums hands store(row, column, sum) each sum of the simdgroups' rows, padding rows past `rows` in a
// simdgroup that owns some among them, the row from the tile's first and the column from output_origin's tile's
// first of the segment; gguf_prefill_tile stores them into bf16 rows through the GGUF epilogue.
template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, class Store>
inline void gguf_prefill_sums(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                              uint input_size, uint output_origin, uint rows, threadgroup half *stage,
                              threadgroup half2 *tl, uint simd_lane, uint simd_group, Store store) {
  const bool owns_rows = simd_group * RowsPerSG < rows;   // uniform per simdgroup
  device bfloat *rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
  auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_steps<F, RowsPerSG, TileN, KS, Simdgroups * 32>(rows_input, w0, w1, meta, input_size, output_origin, stage, tl,
                                                              simd_group * 32 + simd_lane, 0, input_size / KS, 0, owns_rows,
                                                              acc);
  if (!owns_rows) return;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto index = acc.get_multidimensional_index(i);
    store(simd_group * RowsPerSG + index[1], output_origin + index[0], acc[i]);
  }
}
template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, GgufEpilogue Ep = EpNone>
inline void gguf_prefill_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device bfloat *output,
                    uint input_size, uint output_origin, uint rows, threadgroup half *stage, threadgroup half2 *tl,
                    uint simd_lane, uint simd_group, uint out_stride, uint out_offset, device bfloat *aux = nullptr) {
  gguf_prefill_sums<F, RowsPerSG, Simdgroups, TileN, KS>(input, w0, w1, meta, input_size, output_origin, rows, stage, tl,
                                                         simd_lane, simd_group, [&](uint row, uint column, float v) {
    const ulong o = ulong(row) * out_stride + out_offset + column;
    output[o] = gguf_epilogue<Ep>(v, aux, o);
  });
}

// A hyper-connection mix's up projection with the mix as its epilogue (ops::LinearEpilogue::HyperMix) on a prefill
// tile of rows: the tile's GGUF_TILE_COLUMNS columns are kMixColumns hidden columns from column0 of each stream, s *
// hidden + column0 on (gguf_staged_group_steps), summed as gguf_prefill_tile sums any column tile. Each sum, rounded
// to the bf16 gate the plain tile would store, goes to the stage once every simdgroup has run its last matmul, and
// the threadgroup folds each row's and hidden column's gates with the normalized streams [rows][width] in stream order
// as hyper_connection_mix does (hyper_mix_accum), into `output` [rows][hidden]: no gate rows in memory.
constant constexpr ushort kMixColumns = GGUF_TILE_COLUMNS / HYPER_CONNECTION_MAXIMUM_STREAMS;
template <class F>
inline void gguf_prefill_hyper_mix(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                   device const bfloat *normalized, device bfloat *output, uint input_size,
                                   uint width, uint column0, uint rows, threadgroup half *stage,
                                   threadgroup half2 *tl, uint simd_lane, uint simd_group) {
  constexpr ushort RowsPerSG = GGUF_PREFILL_SIMDGROUP_ROWS, TileN = GGUF_TILE_COLUMNS, KS = GGUF_PREFILL_STEP;
  constexpr uint Threads = GGUF_PREFILL_THREADS, TileRows = GGUF_PREFILL_ROWS;
  static_assert(TileRows * TileN <= 2 * TileN * KS, "a tile's gates fit in its stages");
  const uint hidden = width / HYPER_CONNECTION_MAXIMUM_STREAMS, thread_index = simd_group * 32 + simd_lane;
  const bool owns_rows = simd_group * RowsPerSG < rows;   // uniform per simdgroup
  device bfloat *rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
  auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_group_steps<F, RowsPerSG, TileN, KS, Threads, kMixColumns>(rows_input, w0, w1, meta, input_size,
                                                                         column0, stage, tl, thread_index, 0,
                                                                         input_size / KS, 0, owns_rows, acc, hidden);
  threadgroup bfloat *gates = reinterpret_cast<threadgroup bfloat *>(stage);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (owns_rows)
    gguf_elements(acc, [&](uint row, uint column, float v) {
      gates[(simd_group * RowsPerSG + row) * TileN + column] = bfloat(v);
    });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < min(rows, TileRows) * kMixColumns; i += Threads) {
    const uint row = i / kMixColumns, column = i % kMixColumns;
    device const bfloat *streams = normalized + ulong(row) * width + column0 + column;
    float sum = 0.0f;
    for (uint s = 0; s < HYPER_CONNECTION_MAXIMUM_STREAMS; ++s)
      sum = hyper_mix_accum(sum, float(streams[s * hidden]), float(gates[row * TileN + s * kMixColumns + column]));
    output[ulong(row) * hidden + column0 + column] = hyper_mix_finish(sum);
  }
}

// The two stages of a prefill tile.
constant constexpr uint kPrefillStages = 2 * GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP;

// ---------------- decode dispatches over (64-column tiles, K partitions): two simdgroups of 32 columns per
// threadgroup, every row of the plan in its tile, `splits` partitions of K (grid.y; kernels/common/split_reduce.h).
// MPP computes 16-row fragments, so a tile holds 8, 16, 32, 48 or 64 rows, the fewest that hold the plan's (these
// kernels and the fused ones): 24 rows run the 32-row tile, 33 to 48 the 48-row tile, 49 to 64 the 64-row tile, and a
// plan of at most 8 may run the 16-row tile (LinearPlan::storageRows); the padding rows are computed and discarded.
// Rows are independent, so every active row is the bits of any other tile height (gguf-projection checks it); the
// 32-row tile at 24 rows costs what it costs at 32, 3-15% less than a 16-row plus an 8-row matmul per stage.
// Gate/up runs as a gate pass (a) into the gate scratch and an up pass (g) whose epilogue applies silu(gate) to the bf16
// up value, as the Apple9 register kernels do. The destination's type Out is bf16, or fp32 for the plain epilogue's
// logits (a_f32, ops::Projection::destination). Each column tile walks its partition from the step staged_first_step
// gives it (kernels/common/gguf_staged_tile.h): in lockstep, or spread when p.spread is set.
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
inline void gguf_decode_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device Out *output,
                             device coherent(device) float *partials, device atomic_uint *counters, device bfloat *aux,
                             constant GgufDecodeParams &p, uint2 group, uint simd_lane, uint simd_group,
                             threadgroup half *stage, threadgroup half2 *tl, threadgroup uint *arrival) {
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, w0, w1, meta, p.input_size, origin, my, tl, simd_lane, sb, se,
                                          staged_first_step(group.x, sb, se, p.spread), acc);
  gguf_store_sums<Rows>(acc, p.splits, group.y, partials, counters + p.out_offset / GGUF_TILE_COLUMNS + group.x, p.out_stride, column0,
                        simd_group * 32 + simd_lane, arrival, [&](uint row, uint column, float v) {
    const ulong o = ulong(row) * p.out_stride + column0 + column;
    output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
  });
}
// The staged decode kernels: grid (column tiles, K partitions, row groups), two simdgroups. A plan of more rows than
// a tile holds runs two row groups of the tile of half its rows in one dispatch (ops::stagedRowGroups): row group z
// computes rows [z Rows, (z + 1) Rows) with its own split partials (after the groups before it, splits x Rows rows
// each) and counters (one per 64 destination columns each), so a row is the bits of its row on any other tile
// height. On a 12-core M6, the 27B's [16640 x 5120] af4g64 projection took 0.80 ms at 65-96 rows on two groups of
// 48 rows and 1.12 at 97-128 on two of 64, against 1.07 and 1.32 on the 128-row prefill tile and 0.90-0.96 and
// 1.04-1.19 as two dispatches of the decode tiles (64 rows and the rest), in one run. The groups of a
// column tile in one threadgroup, whose simdgroups then wait on each other, were no faster.
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
kernel void gguf_decode(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                        device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]],
                        device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                        device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                        uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half stage[kStagedStages];
  threadgroup uint arrival;
  // Row group z's rows, outputs, partials and counters, taken past the first group alone. With the offsets computed
  // in every dispatch, shader validation rejected loads inside an IQ4_NL plane on the 16- and 32-row tiles of a
  // 16-core M5 Pro, and the rejected codes read as zero (a two-pass gate/up of 32 rows in 16 partitions differed
  // from its lanes' own projections in 600 of 600 runs, and in none with the offsets taken so).
  if (group.z != 0) {
    const ulong rows = ulong(group.z) * Rows;
    input += rows * p.input_size;
    output += rows * p.out_stride;
    partials += rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
    aux += rows * p.out_stride;
  }
  gguf_decode_tile<F, Rows, Ep>(input, w0, w1, meta, output, partials, counters, aux, p, group.xy, simd_lane, simd_group,
                                stage, tl, &arrival);
}
template <class Out>
using GgufDecodeKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device Out *,
                              device coherent(device) float *, device atomic_uint *, device bfloat *,
                              constant GgufDecodeParams &, uint3, uint, uint);
#define GGUF_DECODE(F, f, R, ep, Ep, Out) \
  template [[host_name("gguf_decode_" #f "_m" #R "_" #ep)]] kernel GgufDecodeKernel<Out> gguf_decode<F, R, Ep, Out>;
#define GGUF_DECODE_ROWS(F, f, ep, Ep, Out)                                                                     \
  GGUF_DECODE(F, f, 8, ep, Ep, Out) GGUF_DECODE(F, f, 16, ep, Ep, Out) GGUF_DECODE(F, f, 32, ep, Ep, Out)       \
  GGUF_DECODE(F, f, 48, ep, Ep, Out) GGUF_DECODE(F, f, 64, ep, Ep, Out)
#define GGUF_DECODE_FORMAT(F, f)                                                                                  \
  GGUF_DECODE_ROWS(F, f, a, EpNone, bfloat) GGUF_DECODE_ROWS(F, f, a_f32, EpNone, float)                          \
  GGUF_DECODE_ROWS(F, f, r, EpResidual, bfloat) GGUF_DECODE_ROWS(F, f, g, EpUpWithGate, bfloat)
QUANT_FORMATS(GGUF_DECODE_FORMAT)
#undef GGUF_DECODE_FORMAT
#undef GGUF_DECODE_ROWS
#undef GGUF_DECODE

// Gate/up in one dispatch, where gate and up share their format (ops::Linear, LinearConfig::oneGateUpPass): grid
// (32-column tiles, K partitions), threadgroups of one simdgroup that stages the gate's and the up's same 32 columns
// (gguf_staged_pair_steps), so the per-step latency of a tile's chain serves both tensors. Its simdgroup holds both
// tensors' sums of every row, so the pair holds up to 32 rows (kMaximumPairRows); 64 run two passes. Each walks from the step its
// 64-column tile walks from in the two passes, so at the same K split gate and up are the bits of the gate pass's and
// of the up pass's sums, and the output is bf16(up) * silu(bf16(gate)) as the up pass writes it (gguf_store_gate_up).
template <class F, ushort Rows>
kernel void gguf_decode_gate_up(device bfloat *input [[buffer(0)]], device uchar *gw0 [[buffer(1)]],
                                device uchar *gw1 [[buffer(2)]], device uchar *gmeta [[buffer(3)]],
                                device uchar *uw0 [[buffer(4)]], device uchar *uw1 [[buffer(5)]],
                                device uchar *umeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                device coherent(device) float *partials [[buffer(8)]],
                                device atomic_uint *counters [[buffer(9)]], constant GgufDecodeParams &p [[buffer(10)]],
                                uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  quant_pair_table<F>(tl, lane, GGUF_GATE_UP_THREADS);
  threadgroup half stage[2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup uint arrival;
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  auto gate = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, stage);
  auto up = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, stage);
  gguf_zero(gate);
  gguf_zero(up);
  gguf_staged_pair_steps<F, Rows>(input, gw0, gw1, gmeta, uw0, uw1, umeta, p.input_size, origin, stage, tl, lane, sb,
                                  se, staged_first_step(group.x / 2, sb, se, p.spread), gate, up);
  gguf_store_gate_up<Rows>(gate, up, p.splits, group.y, partials,
                           counters + p.out_offset / GGUF_STAGED_COLUMNS + group.x, p.out_stride, column0, lane,
                           &arrival, output);
}
using GgufDecodeGateUpKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device uchar *,
                                    device uchar *, device uchar *, device bfloat *, device coherent(device) float *,
                                    device atomic_uint *, constant GgufDecodeParams &, uint2, uint);
#define GGUF_DECODE_GATE_UP(F, f, R) \
  template [[host_name("gguf_decode_" #f "_m" #R "_gate_up")]] kernel GgufDecodeGateUpKernel gguf_decode_gate_up<F, R>;
#define GGUF_DECODE_GATE_UP_FORMAT(F, f) GGUF_DECODE_GATE_UP(F, f, 8) GGUF_DECODE_GATE_UP(F, f, 16) GGUF_DECODE_GATE_UP(F, f, 32)
QUANT_FORMATS(GGUF_DECODE_GATE_UP_FORMAT)
#undef GGUF_DECODE_GATE_UP_FORMAT
#undef GGUF_DECODE_GATE_UP

// Fused projections (kernels/common/gguf_segments.h) on the staged tile: the threadgroup's column tile picks its
// segment, and the segment's format picks the decode; every segment takes the same K splits, and its tiles walk as its
// projection alone would, from the step staged_first_step gives the tile's index within the segment. The fused and
// prefill kernels stay plain kernels: as template instantiations (weak_odr) the compiler infers fewer parameter
// attributes and inlines differently.
// A fused pipeline decodes its dispatch's segment formats alone (fused_formats, kernels/common/gguf_segments.h): the
// GPU compiler builds a staged loop for each format a pipeline decodes, and a cold 16-row fused pipeline took 18 s to
// build with all 44 on the 16-core M5 Pro, 0.5 s with three.
#define GGUF_DECODE_FUSED(R)                                                                                       \
  kernel void gguf_decode_fused_m##R(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                          \
                                     device bfloat *output [[buffer(10)]],                                        \
                                     device coherent(device) float *partials [[buffer(11)]],                      \
                                     device atomic_uint *counters [[buffer(12)]],                                 \
                                     constant GgufDecodeFusedParams &p [[buffer(13)]],                            \
                                     uint2 group [[threadgroup_position_in_grid]],                                \
                                     uint simd_lane [[thread_index_in_simdgroup]],                                \
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {                        \
    threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries]; threadgroup uint arrival; \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint per = p.input_size / GGUF_STAGED_STEP / p.splits;                                                  \
    const uint sb = group.y * per, se = sb + per;                                                                 \
    const uint origin = local * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.offset[s] + origin; \
    threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;                                            \
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);                                         \
    gguf_zero(acc);                                                                                               \
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(p.fmt[s], input, w0, w1, meta, p.input_size, origin, my, tl, \
                                            simd_group * 32 + simd_lane, simd_lane, sb, se,                       \
                                            staged_first_step(local, sb, se, p.spread), acc, fused_formats());    \
    gguf_store_sums<R>(acc, p.splits, group.y, partials, counters + p.offset[s] / GGUF_TILE_COLUMNS + local,       \
                       p.out_stride, column0, simd_group * 32 + simd_lane, &arrival,                              \
                       [&](uint row, uint column, float v) { output[ulong(row) * p.out_stride + column0 + column] = bfloat(v); }); \
  }
GGUF_DECODE_FUSED(8) GGUF_DECODE_FUSED(16) GGUF_DECODE_FUSED(32) GGUF_DECODE_FUSED(48) GGUF_DECODE_FUSED(64)
#undef GGUF_DECODE_FUSED

// ---------------- LoRA (ops::ProjectionLora): the staged decode kernels above with a correction B t in each sum
// (GgufLora).
// B t over a tile's columns is the matmul of the rows t = A x, which a dispatch before wrote as bf16, with the
// columns' rows of B, so the tile adds it as further steps of its accumulation: `rank` more inputs, B staged as half
// like a step's weights. The sum a tile stores is then the one it would hold with those inputs and weights appended
// to its own, and its store and epilogue are the plain kernel's. Of a K split, partition 0 adds the correction.
template <ushort Rows, class Acc>
inline void gguf_lora_steps(device const bfloat *t, device const bfloat4 *b, GgufLora l, uint index, uint origin,
                            uint lane, threadgroup half *stage, thread Acc &acc) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  auto a = tensor(const_cast<device bfloat *>(t) + l.t_offset[index], dextents<int, 2>{int(l.rank), Rows},
                  array<int, 2>{1, int(l.t_stride)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto staged = bt.slice<KS, Cols>(0, 0);
  // Lane l stages column l, as a step's weights are staged.
  device const bfloat4 *row = b + ulong(origin + lane) * (l.rank / 4);
  for (uint step = 0; step * KS < l.rank; ++step) {
#pragma unroll
    for (ushort i = 0; i < KS / 4; ++i) {
      const half4 values = half4(float4(row[step * (KS / 4) + i]));
      threadgroup half *out = stage + lane * KS + 4 * i;
      out[0] = values.x;
      out[1] = values.y;
      out[2] = values.z;
      out[3] = values.w;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
    operation.run(a_slice, staged, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// gguf_decode with a correction: the plain, residual and up-with-gate epilogues.
template <class F, ushort Rows, GgufEpilogue Ep>
kernel void gguf_decode_lora(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                             device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                             device bfloat *output [[buffer(4)]],
                             device coherent(device) float *partials [[buffer(5)]],
                             device atomic_uint *counters [[buffer(6)]], device bfloat *aux [[buffer(7)]],
                             device const bfloat *t [[buffer(8)]], device const bfloat4 *lb [[buffer(9)]],
                             constant GgufDecodeLoraParams &q [[buffer(10)]],
                             uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half stage[kStagedStages];
  threadgroup uint arrival;
  const GgufDecodeParams p = q.base;
  // Row group z (gguf_decode): its rows of the input and of t, its outputs, partials and counters.
  if (group.z != 0) {
    const ulong group_rows = ulong(group.z) * Rows;
    input += group_rows * p.input_size;
    output += group_rows * p.out_stride;
    aux += group_rows * p.out_stride;
    partials += group_rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
    t += group_rows * q.lora.t_stride;
  }
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, w0, w1, meta, p.input_size, origin, my, tl,
                                                                    simd_lane, sb, se,
                                                                    staged_first_step(group.x, sb, se, p.spread), acc);
  if (group.y == 0) gguf_lora_steps<Rows>(t, lb, q.lora, 0, origin, simd_lane, my, acc);
  gguf_store_sums<Rows>(acc, p.splits, group.y, partials, counters + p.out_offset / GGUF_TILE_COLUMNS + group.x,
                        p.out_stride, column0, simd_group * 32 + simd_lane, &arrival,
                        [&](uint row, uint column, float v) {
    const ulong o = ulong(row) * p.out_stride + column0 + column;
    output[o] = gguf_epilogue<Ep, bfloat>(v, aux, o);
  });
}
using GgufDecodeLoraKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device bfloat *,
                                  device coherent(device) float *, device atomic_uint *, device bfloat *,
                                  device const bfloat *, device const bfloat4 *, constant GgufDecodeLoraParams &,
                                  uint3, uint, uint);
#define GGUF_DECODE_LORA(F, f, R, ep, Ep) \
  template [[host_name("gguf_decode_lora_" #f "_m" #R "_" #ep)]] kernel GgufDecodeLoraKernel gguf_decode_lora<F, R, Ep>;
#define GGUF_DECODE_LORA_ROWS(F, f, ep, Ep)                                                                       \
  GGUF_DECODE_LORA(F, f, 8, ep, Ep) GGUF_DECODE_LORA(F, f, 16, ep, Ep) GGUF_DECODE_LORA(F, f, 32, ep, Ep)         \
  GGUF_DECODE_LORA(F, f, 48, ep, Ep) GGUF_DECODE_LORA(F, f, 64, ep, Ep)
#define GGUF_DECODE_LORA_FORMAT(F, f)                                                                             \
  GGUF_DECODE_LORA_ROWS(F, f, a, EpNone) GGUF_DECODE_LORA_ROWS(F, f, r, EpResidual)                               \
  GGUF_DECODE_LORA_ROWS(F, f, g, EpUpWithGate)
QUANT_FORMATS(GGUF_DECODE_LORA_FORMAT)
#undef GGUF_DECODE_LORA_FORMAT
#undef GGUF_DECODE_LORA_ROWS
#undef GGUF_DECODE_LORA

// gguf_decode_gate_up with the gate's correction (0) and the up's (1).
template <class F, ushort Rows>
kernel void gguf_decode_gate_up_lora(device bfloat *input [[buffer(0)]], device uchar *gw0 [[buffer(1)]],
                                     device uchar *gw1 [[buffer(2)]], device uchar *gmeta [[buffer(3)]],
                                     device uchar *uw0 [[buffer(4)]], device uchar *uw1 [[buffer(5)]],
                                     device uchar *umeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                     device coherent(device) float *partials [[buffer(8)]],
                                     device atomic_uint *counters [[buffer(9)]],
                                     device const bfloat *t [[buffer(10)]],
                                     device const bfloat4 *gb [[buffer(11)]], device const bfloat4 *ub [[buffer(12)]],
                                     constant GgufDecodeLoraParams &q [[buffer(13)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  quant_pair_table<F>(tl, lane, GGUF_GATE_UP_THREADS);
  threadgroup half stage[2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup uint arrival;
  const GgufDecodeParams p = q.base;
  const GgufLora l = q.lora;
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  auto gate = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, stage);
  auto up = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, stage);
  gguf_zero(gate);
  gguf_zero(up);
  gguf_staged_pair_steps<F, Rows>(input, gw0, gw1, gmeta, uw0, uw1, umeta, p.input_size, origin, stage, tl, lane, sb,
                                  se, staged_first_step(group.x / 2, sb, se, p.spread), gate, up);
  if (group.y == 0) {
    if (l.flags & 1u) gguf_lora_steps<Rows>(t, gb, l, 0, origin, lane, stage, gate);
    if (l.flags & 2u) gguf_lora_steps<Rows>(t, ub, l, 1, origin, lane, stage, up);
  }
  gguf_store_gate_up<Rows>(gate, up, p.splits, group.y, partials,
                           counters + p.out_offset / GGUF_STAGED_COLUMNS + group.x, p.out_stride, column0, lane,
                           &arrival, output);
}
using GgufDecodeGateUpLoraKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *,
                                        device uchar *, device uchar *, device uchar *, device bfloat *,
                                        device coherent(device) float *, device atomic_uint *, device const bfloat *,
                                        device const bfloat4 *, device const bfloat4 *,
                                        constant GgufDecodeLoraParams &, uint2, uint);
#define GGUF_DECODE_GATE_UP_LORA(F, f, R)                                                                         \
  template [[host_name("gguf_decode_lora_" #f "_m" #R "_gate_up")]] kernel GgufDecodeGateUpLoraKernel            \
      gguf_decode_gate_up_lora<F, R>;
#define GGUF_DECODE_GATE_UP_LORA_FORMAT(F, f) \
  GGUF_DECODE_GATE_UP_LORA(F, f, 8) GGUF_DECODE_GATE_UP_LORA(F, f, 16) GGUF_DECODE_GATE_UP_LORA(F, f, 32)
QUANT_FORMATS(GGUF_DECODE_GATE_UP_LORA_FORMAT)
#undef GGUF_DECODE_GATE_UP_LORA_FORMAT
#undef GGUF_DECODE_GATE_UP_LORA

// gguf_decode_fused_m* with a correction per segment of the dispatch.
#define GGUF_DECODE_FUSED_LORA(R)                                                                                  \
  kernel void gguf_decode_fused_lora_m##R(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                     \
                                          device bfloat *output [[buffer(10)]],                                   \
                                          device coherent(device) float *partials [[buffer(11)]],                 \
                                          device atomic_uint *counters [[buffer(12)]],                            \
                                          device const bfloat *t [[buffer(13)]],                                  \
                                          device const bfloat4 *lba [[buffer(14)]],                               \
                                          device const bfloat4 *lbb [[buffer(15)]],                               \
                                          device const bfloat4 *lbc [[buffer(16)]],                               \
                                          constant GgufDecodeFusedLoraParams &q [[buffer(17)]],                   \
                                          uint2 group [[threadgroup_position_in_grid]],                           \
                                          uint simd_lane [[thread_index_in_simdgroup]],                           \
                                          uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries]; threadgroup uint arrival; \
    const GgufDecodeFusedParams p = q.base;                                                                       \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);                                                          \
    device const bfloat4 *lb = s == 0 ? lba : s == 1 ? lbb : lbc;                                                 \
    const uint per = p.input_size / GGUF_STAGED_STEP / p.splits;                                                  \
    const uint sb = group.y * per, se = sb + per;                                                                 \
    const uint origin = local * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.offset[s] + origin; \
    threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;                                            \
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);            \
    gguf_zero(acc);                                                                                               \
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(p.fmt[s], input, w0, w1, meta, p.input_size, origin, my, tl, \
                                            simd_group * 32 + simd_lane, simd_lane, sb, se,                       \
                                            staged_first_step(local, sb, se, p.spread), acc, fused_formats());    \
    if (group.y == 0 && ((q.lora.flags >> s) & 1u)) gguf_lora_steps<R>(t, lb, q.lora, s, origin, simd_lane, my, acc); \
    gguf_store_sums<R>(acc, p.splits, group.y, partials, counters + p.offset[s] / GGUF_TILE_COLUMNS + local,       \
                       p.out_stride, column0, simd_group * 32 + simd_lane, &arrival,                              \
                       [&](uint row, uint column, float v) { output[ulong(row) * p.out_stride + column0 + column] = bfloat(v); }); \
  }
GGUF_DECODE_FUSED_LORA(8) GGUF_DECODE_FUSED_LORA(16) GGUF_DECODE_FUSED_LORA(32) GGUF_DECODE_FUSED_LORA(48)
GGUF_DECODE_FUSED_LORA(64)
#undef GGUF_DECODE_FUSED_LORA

// A projection's LoRA update where its plan's tile does not add it (Linear::add): the plan writes its sums, rounded,
// and these kernels add B t to them as the decode tiles do, a matmul of the rows t with the tile's rows of B, before
// the value that depends on the sum is rounded. Grid (32-column tiles of the update's segment, kLoraTileRows-row
// tiles of the rows), one simdgroup each; the rows t hold whole tiles of rows.
constant constexpr ushort kLoraTileRows = 32;
// A dither of one unit of `base`'s bf16 rounding, a hash of the value's place and the seed, so that it repeats.
// Uses exact IEEE exponent bits instead of fast-math log2/exp2.
inline float lora_dither(float base, ulong at, uint seed) {
  const uint exp_bits = (as_type<uint>(fabs(base)) >> 23) & 0xFFu;
  const float unit = exp_bits > 8u ? as_type<float>((exp_bits - 7u) << 23) : 0x1p-126f;
  uint h = (uint(at) + 0x9E3779B9u) ^ (seed * 0x85EBCA6Bu);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return (float(h >> 8) * (1.0f / 16777216.0f) - 0.5f) * unit;
}
// y = bf16(sums + B t), with the residual rows under LORA_TILE_RESIDUAL; without a correction (lora.flags) the sums
// alone take them. `sums` may be `y`: each thread reads a value before it writes it. Sums that take no residual were
// rounded to the grid y is rounded to, on which a correction below half a unit would be lost whole and one above it
// rounded up whole: LORA_TILE_DITHER rounds with a uniform dither of one unit, which keeps the correction in
// expectation, as rounding the unrounded sum would.
// The fp32 instance below (lora_tile_f32) adds the same correction to a vocabulary head's unrounded fp32 sums.
kernel void lora_tile(device const bfloat *sums [[buffer(0)]], device const bfloat *t [[buffer(1)]],
                      device const bfloat4 *b [[buffer(2)]], device const bfloat *residual [[buffer(3)]],
                      device bfloat *y [[buffer(4)]], constant LoraTileParams &p [[buffer(5)]],
                      uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  const uint origin = tile.x * GGUF_STAGED_COLUMNS, row0 = tile.y * kLoraTileRows;
  auto acc = staged_accumulator<kLoraTileRows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
      const_cast<device bfloat *>(t), p.lora.t_stride, stage);
  gguf_zero(acc);
  if (p.lora.flags & 1u)
    gguf_lora_steps<kLoraTileRows>(t + ulong(row0) * p.lora.t_stride, b, p.lora, 0, origin, lane, stage, acc);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint row = row0 + index[1];
    if (row >= p.rows) continue;
    const ulong at = ulong(row) * p.row_stride + p.column + origin + index[0];
    const float base = float(sums[at]);
    const float delta = float(acc[i]);
    float sum = base + delta;
    if (p.flags & LORA_TILE_RESIDUAL) sum += float(residual[at]);
    if ((p.flags & LORA_TILE_DITHER) && delta != 0.0f) sum += lora_dither(base, at, p.seed);
    y[at] = bfloat(sum);
  }
}
// y = float(sums + B t), with the residual rows under LORA_TILE_RESIDUAL: lora_tile over fp32 rows (a
// FloatOutput::Float32 destination), whose sums were never rounded, so no dither is taken.
kernel void lora_tile_f32(device const float *sums [[buffer(0)]], device const bfloat *t [[buffer(1)]],
                      device const bfloat4 *b [[buffer(2)]], device const float *residual [[buffer(3)]],
                      device float *y [[buffer(4)]], constant LoraTileParams &p [[buffer(5)]],
                      uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  const uint origin = tile.x * GGUF_STAGED_COLUMNS, row0 = tile.y * kLoraTileRows;
  auto acc = staged_accumulator<kLoraTileRows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
      const_cast<device bfloat *>(t), p.lora.t_stride, stage);
  gguf_zero(acc);
  if (p.lora.flags & 1u)
    gguf_lora_steps<kLoraTileRows>(t + ulong(row0) * p.lora.t_stride, b, p.lora, 0, origin, lane, stage, acc);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint row = row0 + index[1];
    if (row >= p.rows) continue;
    const ulong at = ulong(row) * p.row_stride + p.column + origin + index[0];
    const float base = float(sums[at]);
    const float delta = float(acc[i]);
    float sum = base + delta;
    if (p.flags & LORA_TILE_RESIDUAL) sum += float(residual[at]);
    y[at] = sum;
  }
}
// The FFN's intermediate rows: h = bf16((up + B t) * silu(gate + B t)), gate and up the rows their plans wrote; `up`
// may be `h`.
kernel void lora_swiglu_tile(device const bfloat *gate [[buffer(0)]], device const bfloat *up [[buffer(1)]],
                             device const bfloat *t [[buffer(2)]], device const bfloat4 *gate_b [[buffer(3)]],
                             device const bfloat4 *up_b [[buffer(4)]], device bfloat *h [[buffer(5)]],
                             constant LoraTileParams &p [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  const uint origin = tile.x * GGUF_STAGED_COLUMNS, row0 = tile.y * kLoraTileRows;
  device const bfloat *rows = t + ulong(row0) * p.lora.t_stride;
  auto g = staged_accumulator<kLoraTileRows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
      const_cast<device bfloat *>(t), p.lora.t_stride, stage);
  auto u = staged_accumulator<kLoraTileRows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
      const_cast<device bfloat *>(t), p.lora.t_stride, stage);
  gguf_zero(g);
  gguf_zero(u);
  if (p.lora.flags & 1u) gguf_lora_steps<kLoraTileRows>(rows, gate_b, p.lora, 0, origin, lane, stage, g);
  if (p.lora.flags & 2u) gguf_lora_steps<kLoraTileRows>(rows, up_b, p.lora, 1, origin, lane, stage, u);
#pragma unroll
  for (ushort i = 0; i < g.get_capacity(); ++i) {
    if (!g.is_valid_element(i)) continue;
    const auto index = g.get_multidimensional_index(i);
    const uint row = row0 + index[1];
    if (row >= p.rows) continue;
    const ulong at = ulong(row) * p.row_stride + p.column + origin + index[0];
    h[at] = bfloat((float(up[at]) + float(u[i])) * splash_silu(float(gate[at]) + float(g[i])));
  }
}

// The prefill kernels: grid (GGUF_PREFILL_ROWS-row tiles of the chunk, column tiles), four simdgroups; the residual
// and gate kernels run one tensor and read aux at buffer 5.
#define GGUF_PREFILL_BUFFERS                                                                                       \
  device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],             \
      device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]]
#define GGUF_PREFILL_THREAD                                                                                        \
  uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
      uint simd_group [[simdgroup_index_in_threadgroup]]
#define GGUF_PREFILL_TABLES(F)                                                                                     \
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                     \
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_PREFILL_THREADS);                                      \
  threadgroup half stage[kPrefillStages]
// The plain kernel takes up to three segments of its format (GgufPrefillSegmentsParams), so the segments of a fused
// projection that share a format run as one dispatch, grid.y over their column tiles in segment order. A row tile's
// input and output rows are offset past the first tile alone, as gguf_decode's row groups are (#807, #844): with the
// offsets computed in every tile, shader validation on a 40-core M4 Max read row 0 of a q6k|iq3s|iq3xxs prefill of 8
// to 168 rows as zero (#981). Every tile reads and writes the addresses it did before.
#define GGUF_PREFILL(F, f)                                                                                         \
  kernel void gguf_prefill_##f##_a(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                            \
                                   device bfloat *output [[buffer(10)]],                                          \
                                   constant GgufPrefillSegmentsParams &p [[buffer(11)]], GGUF_PREFILL_THREAD) {    \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    device bfloat *tile_input = input, *tile_output = output;                                                      \
    if (group.x != 0) {                                                                                            \
      tile_input += ulong(first) * p.input_size;                                                                   \
      tile_output += ulong(first) * p.out_stride;                                                                  \
    }                                                                                                              \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>(tile_input, w0, w1, meta,                                                    \
                                         tile_output, p.input_size,                                                \
                                         local * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane, simd_group,        \
                                         p.out_stride, p.offset[s]);                                               \
  }
#define GGUF_PREFILL_EPILOGUE(F, f, ep, Ep)                                                                        \
  kernel void gguf_prefill_##f##_##ep(GGUF_PREFILL_BUFFERS, device bfloat *aux [[buffer(5)]],                    \
                                      constant GgufPrefillParams &p [[buffer(6)]], GGUF_PREFILL_THREAD) {          \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP, Ep>(input + ulong(first) * p.input_size, w0, w1, meta,                    \
                                             output + ulong(first) * p.out_stride, p.input_size,                   \
                                             group.y * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane, simd_group,  \
                                             p.out_stride, p.out_offset, aux + ulong(first) * p.out_stride);       \
  }
// The plain kernel on the narrow tile (GGUF_PREFILL_NARROW_COLUMNS columns, GGUF_PREFILL_NARROW_STEP-input steps), for
// a dispatch whose 64-column grid leaves cores idle (ops::prefillColumns): grid (row tiles, its narrow column tiles).
// Its row offsets are the plain kernel's, past the first tile alone (#981).
#define GGUF_PREFILL_NARROW(F, f)                                                                                  \
  kernel void gguf_prefill_##f##_a_n32(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                       \
                                       device bfloat *output [[buffer(10)]],                                      \
                                       constant GgufPrefillSegmentsParams &p [[buffer(11)]], GGUF_PREFILL_THREAD) { \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_PREFILL_NARROW_COLUMNS);                                                 \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    device bfloat *tile_input = input, *tile_output = output;                                                      \
    if (group.x != 0) {                                                                                            \
      tile_input += ulong(first) * p.input_size;                                                                   \
      tile_output += ulong(first) * p.out_stride;                                                                  \
    }                                                                                                              \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_PREFILL_NARROW_COLUMNS,       \
                      GGUF_PREFILL_NARROW_STEP>(tile_input, w0, w1, meta,                                         \
                                                tile_output, p.input_size,                                         \
                                                local * GGUF_PREFILL_NARROW_COLUMNS, rows, stage, tl, simd_lane,   \
                                                simd_group, p.out_stride, p.offset[s]);                            \
  }
static_assert(GGUF_PREFILL_NARROW_COLUMNS * GGUF_PREFILL_NARROW_STEP == GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP,
              "the narrow prefill tile's stage holds the prefill tile's bytes");
#define GGUF_PREFILL_FORMAT(F, f)                                                                                  \
  GGUF_PREFILL(F, f) GGUF_PREFILL_NARROW(F, f) GGUF_PREFILL_EPILOGUE(F, f, r, EpResidual)                          \
  GGUF_PREFILL_EPILOGUE(F, f, g, EpUpWithGate)
QUANT_FORMATS(GGUF_PREFILL_FORMAT)
#undef GGUF_PREFILL_FORMAT
#undef GGUF_PREFILL_NARROW

// A hyper-connection mix's up projection and mix (gguf_prefill_hyper_mix): grid (GGUF_PREFILL_ROWS-row tiles of the
// chunk, hidden / kMixColumns), the plain tile's threads, in the format its tensor holds at run time (fused_formats),
// as the column and matrix tiles' instances. Bindings: the low rows, the planes, the mix rows, the normalized streams;
// p.out_stride is the projection's width, the streams'.
kernel void gguf_prefill_u(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                           device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                           device bfloat *output [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
                           constant GgufColumnParams &p [[buffer(6)]], GGUF_PREFILL_THREAD) {
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup half stage[kPrefillStages];
  const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_PREFILL_THREADS);
    gguf_prefill_hyper_mix<F>(input + ulong(first) * p.input_size, w0, w1, meta,
                              normalized + ulong(first) * p.out_stride,
                              output + ulong(first) * (p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS), p.input_size,
                              p.out_stride, group.y * kMixColumns, rows, stage, tl, simd_lane, simd_group);
  });
}

// The dense instances (ops::DenseLinear), of a vision image's quantized format, Q8_0: each sum through the dense
// epilogue (kernels/common/dense_epilogue.h) with the output's bias, and LayerScale for the scaled residual (buffer
// 6, bias for the rest, which read none), into bf16 rows or the fp32 residual rows of p.output_size columns, for
// rows p.first_row <= r < p.rows. The plain instances store every row of each simdgroup that owns one, so their
// rows end on a simdgroup's 32; the _bounded ones store the rows below p.rows alone, testing each: run over all
// the rows of a Q8_0 [3072 x 1024] projection of 2048 rows, they took 721 us against 550 (20-core M5 Pro), so
// ops::DenseLinear runs them on the rows past the last whole 32 alone.
#define GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, bounded, Bounded)                                           \
  kernel void gguf_prefill_##f##_dense##ep##bounded(                                                              \
      device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],         \
      device uchar *meta [[buffer(3)]], device Output *output [[buffer(4)]],                                      \
      device const bfloat *bias [[buffer(5)]], device const bfloat *scale [[buffer(6)]],                          \
      constant DenseQuantizedParams &p [[buffer(7)]], GGUF_PREFILL_THREAD) {                                       \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint first = p.first_row + group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;      \
    device Output *out = output + ulong(first) * p.output_size;                                                    \
    gguf_prefill_sums<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>( \
        input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, group.y * GGUF_TILE_COLUMNS, rows, stage,  \
        tl, simd_lane, simd_group, [&](uint row, uint column, float v) {                                           \
          if (!Bounded || row < rows)                                                                              \
            dense_epilogue_store<Epilogue>(v, bias, scale, out + ulong(row) * p.output_size + column, column);     \
        });                                                                                                        \
  }
#define GGUF_PREFILL_DENSE_EPILOGUE(F, f, ep, Epilogue, Output)                                                    \
  GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, , false) GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, _bounded, true)
#define GGUF_PREFILL_DENSE_FORMAT(F, f)                                                                            \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, , DenseNone, bfloat)                                                           \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _gelu_tanh, DenseGeluTanh, bfloat)                                             \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _gelu_erf, DenseGeluErf, bfloat)                                               \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _residual, DenseResidual, float)                                               \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _scaled_residual, DenseScaledResidual, float)
GGUF_PREFILL_DENSE_FORMAT(FmtQ80, q80)
#undef GGUF_PREFILL_DENSE_FORMAT
#undef GGUF_PREFILL_DENSE_EPILOGUE
#undef GGUF_PREFILL_DENSE

// The residual kernels over a view of the leading inputs of wider weight rows, for the Neural Engine FFN split's down
// projection, one per format. Each runs the tile of its residual kernel on the planes advanced past the groups and
// meta units the view leaves unread in the rows of the plane tiles before its column tile, which the tile then
// addresses as rows of input_size inputs.
#define GGUF_PREFILL_LEADING_INPUTS(F, f)                                                                          \
  kernel void gguf_prefill_##f##_r_leading_inputs(GGUF_PREFILL_BUFFERS, device bfloat *aux [[buffer(5)]],          \
                                                  constant GgufPrefillLeadingParams &leading [[buffer(6)]],        \
                                                  GGUF_PREFILL_THREAD) {                                           \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    constant GgufPrefillParams &p = leading.prefill;                                                               \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    const ulong before = ulong(group.y * GGUF_TILE_COLUMNS / QUANT_TILE_ROWS) * QUANT_TILE_ROWS;                   \
    const uint groups = p.input_size / 32, plane_groups = leading.plane_input_size / 32;                           \
    const ulong unread = before * (plane_groups - groups),                                                         \
                unread_units = before * (plane_groups / F::MetaGroups - groups / F::MetaGroups);                   \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP, \
                      EpResidual>(input + ulong(first) * p.input_size, w0 + unread * F::P0, w1 + unread * F::P1,   \
                                  meta + unread_units * F::MetaBytes, output + ulong(first) * p.out_stride,        \
                                  p.input_size, group.y * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane,           \
                                  simd_group, p.out_stride, p.out_offset, aux + ulong(first) * p.out_stride);      \
  }
QUANT_FORMATS(GGUF_PREFILL_LEADING_INPUTS)
#undef GGUF_PREFILL_LEADING_INPUTS
#undef GGUF_PREFILL_EPILOGUE
#undef GGUF_PREFILL
#undef GGUF_PREFILL_TABLES
#undef GGUF_PREFILL_THREAD
#undef GGUF_PREFILL_BUFFERS

// ---------------- int8-activation decode of rotated projections (ops::Linear, LinearConfig::decodeInt8) in a format
// whose codes are int8 exactly (quant_decode_int8_format: PQ2_0). gguf_rotate_int8 writes the rotated input as int8
// rows with one scale s per row and rotation block (metal/abi/Gguf.h). The tiles are the staged decode tiles on int8
// stages: their columns (StagedColumn), walks (gguf_staged_tile_walk, gguf_staged_walk), K splits, split reductions
// (gguf_store_sums, gguf_store_gate_up), pass modes, epilogues, parameters and bindings; per step each lane stages its
// column's 32 two-bit codes q as int8 q - 1 in {-1, 0, 1, 2} in the order of the int8 rows
// (gguf_decode_int8_position), and one int8 matmul2d accumulates in int32 over a block's steps (|acc| <= 2 * 128 * 127
// for PQ2_0's 128 inputs, exact); the block's last step folds it into the fp32 sums as acc * d * s, so a tile walks
// from its block's first step. The tiles hold 16 or 32 rows (a plan of at most 8 on the 16-row tile), the 8-row int8
// matmul taking longer than the 16-row one. At 64 rows a simdgroup's int32 and fp32 sums of every row spill: Bonsai's
// GDN input took 1.12 ms on such a tile against 0.60 on the bf16 64-row tile and 0.21 on the int8 32-row tile (M6).

// Stages `step` of `column` as int8: its 32 codes q as q - 1 ((q + 0x7F) ^ 0x80 a byte: bytes 0x7F..0x82 before the
// xor, no carries) at the lane's 32 bytes of `stage`, and at a block's last step the block's d at d[lane], before the
// walk's load moves the column's meta to the next block.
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
// The step an int8 tile starts at: its staged_first_step, back to the first step of its block, so that each block's
// steps run in order and fold once.
template <class F> inline uint gguf_int8_first_step(uint tile, uint step_begin, uint step_end, uint spread) {
  return step_begin + (staged_first_step(tile, step_begin, step_end, spread) - step_begin) / F::MetaGroups * F::MetaGroups;
}
// A block's int32 sums into the fp32 sums, sums += acc * d[column] * s[row][block], acc reset. The two cooperative
// tensors are destinations of one matmul2d, element i the same (row, column) in both.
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
// The int8 rows of a Rows-row tile (input [Rows][K] int8, then their scales) and a stage of 32 columns, as matmul2d
// operands.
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
// The destination of a Rows-row int8 tile, of int (a block's sums) or float (the folded sums), not initialized, as
// staged_accumulator's.
template <ushort Rows, class T> inline auto gguf_int8_destination(device char *input, uint input_size, threadgroup char *stage) {
  GgufInt8Matmul<Rows> op;
  auto a0 = gguf_int8_rows<Rows>(input, input_size).template slice<GGUF_STAGED_STEP, Rows>(0, 0);
  auto b0 = gguf_int8_operand(stage);
  return op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
}

// The int8 decode tile loop of one simdgroup without the store, as staged_accumulate's: its GGUF_STAGED_COLUMNS
// columns from `origin` over steps [step_begin, step_end) of K from block-aligned step_first, folded into `sums`;
// `stages` holds two stages, d a block's scale of each column.
template <class F, ushort Rows, class Sums>
inline void gguf_int8_accumulate(device char *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                 uint input_size, uint origin, threadgroup char *stages, threadgroup float *d,
                                 uint lane, uint step_begin, uint step_end, uint step_first, thread Sums &sums) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
  auto rows = gguf_int8_rows<Rows>(input, input_size);
  GgufInt8Matmul<Rows> op;
  auto b0 = gguf_int8_operand(stages), b1 = gguf_int8_operand(stages + Stage);
  auto acc = gguf_int8_destination<Rows, int>(input, input_size, stages);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
  device const float *scales = (device const float *)(input + ulong(Rows) * input_size);
  StagedColumn<F> column;
  column.begin(w0, w1, meta, input_size, origin, lane, step_first, step_begin < step_end);
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    gguf_int8_stage(column, step, stages + buffer * Stage, d, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (more) column.load(step, next);
    auto a = rows.template slice<GGUF_STAGED_STEP, Rows>(step * GGUF_STAGED_STEP, 0);
    if (buffer) op.run(a, b1, acc); else op.run(a, b0, acc);
    if (step % F::MetaGroups == F::MetaGroups - 1)
      gguf_int8_fold(acc, sums, d, scales, input_size / GGUF_ROTATION_BLOCK, step * GGUF_STAGED_STEP / GGUF_ROTATION_BLOCK);
  };
  gguf_staged_tile_walk(step_begin, step_end, step_first, run_step);
}
// The int8 decode kernels, as gguf_decode's: grid (column tiles, K partitions, row groups), two simdgroups. Their
// stores take the parameters they need by value: gguf_store_sums is not inlined into them, and under shader validation
// a load through the constant parameters' address that its closure held read as 0 in 1 run of 30 (a fused plan's
// p.out_stride).
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
kernel void gguf_decode_int8(device char *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                             device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]],
                             device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                             device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                             uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup char stages[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup float d[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][GGUF_STAGED_COLUMNS];
  threadgroup uint arrival;
  // Row group z (gguf_decode): its int8 rows and scales (gguf_rotate_int8), outputs, partials and counters.
  const ulong group_rows = ulong(group.z) * Rows;
  input += group.z * gguf_rotation_int8_bytes(p.input_size, Rows);
  output += group_rows * p.out_stride;
  aux += group_rows * p.out_stride;
  partials += group_rows * p.splits * p.out_stride;
  counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  auto sums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[simd_group]);
  gguf_zero(sums);
  gguf_int8_accumulate<F, Rows>(input, w0, w1, meta, p.input_size, origin, stages[simd_group], d[simd_group], simd_lane,
                                sb, se, gguf_int8_first_step<F>(group.x, sb, se, p.spread), sums);
  const uint stride = p.out_stride;
  gguf_store_sums<Rows>(sums, p.splits, group.y, partials, counters + p.out_offset / GGUF_TILE_COLUMNS + group.x,
                        stride, column0, simd_group * 32 + simd_lane, &arrival, [=](uint row, uint column, float v) {
    const ulong o = ulong(row) * stride + column0 + column;
    output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
  });
}
// The int8 fused tile's row groups (ops::int8RowGroups), function constant 3, which the host sets on every dispatch: a
// pipeline of one group takes no group offsets (on a 20-core M5 Pro they took the tile 6.50 ms of a Ternary-Bonsai
// 16-row cycle against 1.7.0's 6.11).
constant uint kInt8RowGroups [[function_constant(3)]];
// A fused projection's segments in one dispatch, as gguf_decode_fused_m<rows> runs them, each of the kernel's format:
// the threadgroup's tile picks its segment, whose tiles walk as its projection alone would.
template <class F, ushort Rows>
kernel void gguf_decode_int8_fused(device char *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]],
                                   device coherent(device) float *partials [[buffer(11)]],
                                   device atomic_uint *counters [[buffer(12)]],
                                   constant GgufDecodeFusedParams &p [[buffer(13)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup char stages[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup float d[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][GGUF_STAGED_COLUMNS];
  threadgroup uint arrival;
  // Row group z, as gguf_decode_int8's, in a pipeline of several.
  if (kInt8RowGroups > 1) {
    const ulong group_rows = ulong(group.z) * Rows;
    input += group.z * gguf_rotation_int8_bytes(p.input_size, Rows);
    output += group_rows * p.out_stride;
    partials += group_rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
  }
  GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = local * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.offset[s] + origin;
  auto sums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[simd_group]);
  gguf_zero(sums);
  gguf_int8_accumulate<F, Rows>(input, w0, w1, meta, p.input_size, origin, stages[simd_group], d[simd_group], simd_lane,
                                sb, se, gguf_int8_first_step<F>(local, sb, se, p.spread), sums);
  const uint stride = p.out_stride;
  gguf_store_sums<Rows>(sums, p.splits, group.y, partials, counters + p.offset[s] / GGUF_TILE_COLUMNS + local,
                        stride, column0, simd_group * 32 + simd_lane, &arrival,
                        [=](uint row, uint column, float v) { output[ulong(row) * stride + column0 + column] = bfloat(v); });
}
// A gate/up pair in one pass, as gguf_decode_gate_up runs the bf16 pair: grid (32-column tiles, K partitions), one
// simdgroup staging both tensors' same 32 columns on stages of their own, two each; the output is
// bf16(up) * silu(bf16(gate)).
template <class F, ushort Rows>
kernel void gguf_decode_int8_gate_up(device char *input [[buffer(0)]], device uchar *gw0 [[buffer(1)]],
                                     device uchar *gw1 [[buffer(2)]], device uchar *gmeta [[buffer(3)]],
                                     device uchar *uw0 [[buffer(4)]], device uchar *uw1 [[buffer(5)]],
                                     device uchar *umeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                     device coherent(device) float *partials [[buffer(8)]],
                                     device atomic_uint *counters [[buffer(9)]], constant GgufDecodeParams &p [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
  threadgroup char stages[2][2 * Stage];   // [gate, up][stage]
  threadgroup float d[2][GGUF_STAGED_COLUMNS];
  threadgroup uint arrival;
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  const uint first = gguf_int8_first_step<F>(group.x / 2, sb, se, p.spread);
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
  g.begin(gw0, gw1, gmeta, p.input_size, origin, lane, first, sb < se);
  u.begin(uw0, uw1, umeta, p.input_size, origin, lane, first, sb < se);
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    gguf_int8_stage(g, step, stages[0] + buffer * Stage, d[0], lane);
    gguf_int8_stage(u, step, stages[1] + buffer * Stage, d[1], lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (more) {
      g.load(step, next);
      u.load(step, next);
    }
    auto a = rows.template slice<GGUF_STAGED_STEP, Rows>(step * GGUF_STAGED_STEP, 0);
    if (buffer) {
      op.run(a, g1, gate);
      op.run(a, u1, up);
    } else {
      op.run(a, g0, gate);
      op.run(a, u0, up);
    }
    if (step % F::MetaGroups == F::MetaGroups - 1) {
      const uint blocks = p.input_size / GGUF_ROTATION_BLOCK, block = step * GGUF_STAGED_STEP / GGUF_ROTATION_BLOCK;
      gguf_int8_fold(gate, gateSums, d[0], scales, blocks, block);
      gguf_int8_fold(up, upSums, d[1], scales, blocks, block);
    }
  };
  gguf_staged_walk(sb, se, first, run_step);
  gguf_store_gate_up<Rows>(gateSums, upSums, p.splits, group.y, partials,
                           counters + p.out_offset / GGUF_STAGED_COLUMNS + group.x, p.out_stride, column0, lane,
                           &arrival, output);
}
template <class Out>
using GgufDecodeInt8Kernel = void(device char *, device uchar *, device uchar *, device uchar *, device Out *,
                                  device coherent(device) float *, device atomic_uint *, device bfloat *,
                                  constant GgufDecodeParams &, uint3, uint, uint);
using GgufDecodeInt8GateUpKernel = void(device char *, device uchar *, device uchar *, device uchar *, device uchar *,
                                        device uchar *, device uchar *, device bfloat *, device coherent(device) float *,
                                        device atomic_uint *, constant GgufDecodeParams &, uint2, uint);
using GgufDecodeInt8FusedKernel = void(device char *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device bfloat *, device coherent(device) float *, device atomic_uint *,
                                       constant GgufDecodeFusedParams &, uint3, uint, uint);
#define GGUF_DECODE_INT8(F, f, R, ep, Ep, Out)                                                                     \
  template [[host_name("gguf_decode_int8_" #f "_m" #R "_" #ep)]] kernel GgufDecodeInt8Kernel<Out>                  \
      gguf_decode_int8<F, R, Ep, Out>;
#define GGUF_DECODE_INT8_ROWS(F, f, R)                                                                             \
  GGUF_DECODE_INT8(F, f, R, a, EpNone, bfloat) GGUF_DECODE_INT8(F, f, R, r, EpResidual, bfloat)                    \
  GGUF_DECODE_INT8(F, f, R, g, EpUpWithGate, bfloat) GGUF_DECODE_INT8(F, f, R, a_f32, EpNone, float)               \
  template [[host_name("gguf_decode_int8_" #f "_m" #R "_gate_up")]] kernel GgufDecodeInt8GateUpKernel              \
      gguf_decode_int8_gate_up<F, R>;                                                                              \
  template [[host_name("gguf_decode_int8_" #f "_fused_m" #R)]] kernel GgufDecodeInt8FusedKernel                    \
      gguf_decode_int8_fused<F, R>;
// The formats the int8 tiles take (quant_decode_int8_format).
#define GGUF_DECODE_INT8_FORMAT(F, f) GGUF_DECODE_INT8_ROWS(F, f, 16) GGUF_DECODE_INT8_ROWS(F, f, 32)
GGUF_DECODE_INT8_FORMAT(FmtPQ20, pq20)
#undef GGUF_DECODE_INT8_FORMAT
#undef GGUF_DECODE_INT8_ROWS
#undef GGUF_DECODE_INT8
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT

// The shared expert's activation rows of a dense FFN a LoRA adapter runs
// outside the MoE passes (model/LoraAdapter): inter = bf16(float(inter) *
// silu(float(gate)) * (gated ? sigmoid(scalars[row]) : 1)), the scalar gate
// product a block's routing weights the shared slices by (ops::MoeShape).
kernel void shared_swiglu_scale(device const bfloat *gate [[buffer(0)]], device bfloat *inter [[buffer(1)]],
                                device const float *scalars [[buffer(2)]],
                                constant SharedSwigluParams &p [[buffer(3)]],
                                uint2 position [[thread_position_in_grid]]) {
  const uint column = position.x, row = position.y;
  if (row >= p.rows || column >= p.width) return;
  const ulong index = ulong(row) * p.width + column;
  float value = float(inter[index]) * splash_silu(float(gate[index]));
  if (p.gated) value *= splash_sigmoid(scalars[row]);
  inter[index] = bfloat(value);
}

// The shared expert scalar gate's product per row: y[row] = sum over hidden
// of x[row] * w, x bf16 rows, w the block's F32 scalar gate row. One
// threadgroup of 256 per row, partials across its 8 simdgroups.
kernel void shared_scalar_gate(device const bfloat *x [[buffer(0)]], device const float *w [[buffer(1)]],
                               device float *y [[buffer(2)]], constant SharedScalarParams &p [[buffer(3)]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint row [[threadgroup_position_in_grid]]) {
  threadgroup float partials[8];
  float sum = 0.0f;
  for (uint d = sg * 32 + lane; p.hidden > d; d += 256) sum += float(x[ulong(row) * p.hidden + d]) * w[d];
  sum = simd_sum(sum);
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float total = lane < 8 ? partials[lane] : 0.0f;
    total = simd_sum(total);
    if (lane == 0) y[row] = total;
  }
}
