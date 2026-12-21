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
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/row_walk.h"
#include "metal/kernels/common/split_reduce.h"

// A tile's sums over every K partition, handed to store(row, column, sum). One partition stores its own; more publish
// fp32 partials [split][Rows][destination column] (kernels/common/split_reduce.h) and the last arriving partition adds
// them in split order. `column0` is the simdgroup's first destination column, `counter` its threadgroup's (one per 64
// destination columns: the segments of a projection never share one).
template <ushort Rows, class Acc, class Store>
inline void gguf_store_sums(thread Acc &acc, uint splits, uint split, device coherent(device) float *partials,
                            device atomic_uint *counter, uint stride, uint column0, uint thread_index,
                            threadgroup uint *arrival, Store store) {
  // Past the tile's products, of its threadgroup's stages, a barrier before the lanes go on, as the prompt attention's
  // steps (splash_attention_chunk_split). Every simdgroup of a tile stores its sums.
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
  // As gguf_store_sums': past the products a barrier, before the lanes go on.
  threadgroup_barrier(mem_flags::mem_threadgroup);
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

// ---------------- prefill tile: the decode tile below, unsplit, over the row groups of a plan of any rows
// (metal/abi/Gguf.h). Until they store their sums, its simdgroups wait for nothing but their own matmuls: the tile before
// it, four simdgroups of 32 rows behind one stage of 64 columns that all their threads dequantized, met them at a barrier
// a step, held twice a simdgroup's sums and computed whole tiles of 128 rows. A row is the same bits on either, and on any
// group.
// gguf_prefill_group hands store(row, column, sum) each sum of a simdgroup's columns, the row from the group's first and
// the column from the tile's.
template <class F, ushort Rows, class Store>
inline void gguf_prefill_rows(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                              uint input_size, uint origin, threadgroup half *stage, threadgroup half2 *tl,
                              uint simd_lane, uint simd_group, Store store) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS;
  static_assert(Rows * Cols * sizeof(float) <= kStagedStages * sizeof(half), "the stages hold a simdgroup's sums");
  const uint column0 = simd_group * Cols;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, Cols, GGUF_STAGED_STEP>(input, input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, Rows, Cols, GGUF_STAGED_STEP>(input, w0, w1, meta, input_size, origin + column0, my, tl, simd_lane, 0,
                                                     input_size / GGUF_STAGED_STEP, 0, acc);
  // The simdgroups take turns on all of the stages: each gathers its sums there and stores them a row a lane. With every
  // lane storing its own sums from the registers that held them, shader validation on a 12-core M6 lost sums of 48-row
  // groups, stored as zero, in up to 48 of 100 runs of a [4096 x 256] projection of 200 rows, in other formats with each
  // change of the code, and none of 118,800 runs lost any without validation. So, 57,200 validated runs of that projection
  // at 48 to 200 rows, in all 55 formats, lost none, for at most 1% more time from 4096 inputs on a 32-core M5 Max. A lane
  // reads its sums at one place: with a second it keeps them in thread memory, for 5-70% more time there.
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
// The group's rows from its first: one of two loops, whose matmuls hold a whole group's GGUF_PREFILL_GROUP_ROWS or a
// short one's GGUF_PREFILL_SHORT_ROWS rows. `origin` is the first column of its tile in the planes.
template <class F, class Store>
inline void gguf_prefill_group(bool whole, device bfloat *input, device uchar *w0, device uchar *w1,
                               device uchar *meta, uint input_size, uint origin, threadgroup half *stage,
                               threadgroup half2 *tl, uint simd_lane, uint simd_group, Store store) {
  if (whole)
    gguf_prefill_rows<F, GGUF_PREFILL_GROUP_ROWS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane,
                                                  simd_group, store);
  else
    gguf_prefill_rows<F, GGUF_PREFILL_SHORT_ROWS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane,
                                                  simd_group, store);
}

// ---------------- decode dispatches over (64-column tiles, K partitions): two simdgroups of 32 columns per
// threadgroup, every row of the plan in its tile, `splits` partitions of K (grid.y; kernels/common/split_reduce.h).
// A tile holds whole 8 rows up to 64, the fewest of its device's heights that hold the plan's (these kernels and the
// fused ones, ops::stagedGroupRows): Apple10 and Apple11 compute 16-row fragments, so there 24 rows run the 32-row tile,
// 33 to 48 the 48-row tile and 49 to 64 the 64-row tile, where Apple9 computes 8-row ones as fast a row; a plan of at
// most 8 may run the 16-row tile (LinearPlan::storageRows). The padding rows are computed and discarded.
// Rows are independent, so every active row is the bits of any other tile height (gguf-projection checks it); the
// 32-row tile at 24 rows costs what it costs at 32, 3-15% less than a 16-row plus an 8-row matmul per stage.
// Gate/up runs as a gate pass into the gate scratch and an up pass whose epilogue applies silu(gate) to the bf16 up
// value, as the Apple9 register kernels do. Each column tile walks its partition from the step staged_first_step
// gives it (kernels/common/gguf_staged_tile.h): in lockstep, or spread when p.spread is set.
constant uint kDecodeEpilogue [[function_constant(GGUF_CONSTANT_DECODE_EPILOGUE)]];
template <class F, ushort Rows>
inline void gguf_decode_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device bfloat *output,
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
    gguf_decode_store(output, v, aux, ulong(row) * p.out_stride + column0 + column, kDecodeEpilogue);
  });
}
// The staged decode kernels: grid (column tiles, K partitions, row groups), two simdgroups. A plan of more rows than
// a tile holds runs row groups of one height in one dispatch (ops::stagedRowGroups): row group z
// computes rows [z Rows, (z + 1) Rows) with its own split partials (after the groups before it, splits x Rows rows
// each) and counters (one per 64 destination columns each), so a row is the bits of its row on any other tile
// height. On a 12-core M6, the 27B's [16640 x 5120] af4g64 projection took 0.80 ms at 65-96 rows on two groups of
// 48 rows and 1.12 at 97-128 on two of 64, against 1.07 and 1.32 on the prefill tile then, of 128 rows, and 0.90-0.96 and
// 1.04-1.19 as two dispatches of the decode tiles (64 rows and the rest), in one run. The groups of a
// column tile in one threadgroup, whose simdgroups then wait on each other, were no faster.
template <class F, ushort Rows>
kernel void gguf_decode(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                        device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],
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
    output += rows * p.out_stride * (kDecodeEpilogue == GGUF_DECODE_FLOAT32 ? sizeof(float) / sizeof(bfloat) : 1);
    partials += rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
    aux += rows * p.out_stride;
  }
  gguf_decode_tile<F, Rows>(input, w0, w1, meta, output, partials, counters, aux, p, group.xy, simd_lane, simd_group,
                                stage, tl, &arrival);
}
using GgufDecodeKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device bfloat *,
                              device coherent(device) float *, device atomic_uint *, device bfloat *,
                              constant GgufDecodeParams &, uint3, uint, uint);
#define GGUF_DECODE(F, f, R) \
  template [[host_name("gguf_decode_" #f "_m" #R)]] kernel GgufDecodeKernel gguf_decode<F, R>;
#define GGUF_DECODE_FORMAT(F, f)                                                                                  \
  GGUF_DECODE(F, f, 8) GGUF_DECODE(F, f, 16) GGUF_DECODE(F, f, 24) GGUF_DECODE(F, f, 32) GGUF_DECODE(F, f, 40)    \
  GGUF_DECODE(F, f, 48) GGUF_DECODE(F, f, 56) GGUF_DECODE(F, f, 64)
QUANT_FORMATS(GGUF_DECODE_FORMAT)
GGUF_DECODE_FORMAT(FmtQ4KUniform, q4ku)
#undef GGUF_DECODE_FORMAT
#undef GGUF_DECODE

// Gate/up in one dispatch (ops::Linear, LinearConfig::oneGateUpPass), where gate and up share their format: PQ2_0 alone,
// whose rotated pairs stay on the staged tile on every GPU. Grid (32-column tiles, K partitions), threadgroups of one
// simdgroup that stages the gate's and the up's same 32 columns (gguf_staged_pair_steps), so the per-step latency of a
// tile's chain serves both tensors. Its simdgroup holds both tensors' sums of every row, so the pair holds up to 32 rows
// (kMaximumPairRows); 64 run two passes. Each walks from the step its 64-column tile walks from in the two passes, so at
// the same K split gate and up are the bits of the gate pass's and of the up pass's sums, and the output is bf16(up) *
// silu(bf16(gate)) as the up pass writes it (gguf_store_gate_up).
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
template [[host_name("gguf_decode_pq20_m8_gate_up")]] kernel GgufDecodeGateUpKernel gguf_decode_gate_up<FmtPQ20, 8>;
template [[host_name("gguf_decode_pq20_m16_gate_up")]] kernel GgufDecodeGateUpKernel gguf_decode_gate_up<FmtPQ20, 16>;
template [[host_name("gguf_decode_pq20_m32_gate_up")]] kernel GgufDecodeGateUpKernel gguf_decode_gate_up<FmtPQ20, 32>;

// Fused projections (kernels/common/gguf_segments.h) on the staged tile: the threadgroup's column tile picks its
// segment, and the segment's format picks the decode; every segment takes the same K splits, and its tiles walk as its
// projection alone would, from the step staged_first_step gives the tile's index within the segment. The fused and
// prefill kernels stay plain kernels: as template instantiations (weak_odr) the compiler infers fewer parameter
// attributes and inlines differently.
// A fused pipeline decodes its dispatch's segment formats alone (fused_formats, kernels/common/gguf_segments.h): the
// GPU compiler builds a staged loop for each format a pipeline decodes, and a cold 16-row fused pipeline took 18 s to
// build with all 44 on the 16-core M5 Pro, 0.5 s with three.
#define GGUF_DECODE_FUSED(R)                                                                                       \
  kernel void gguf_decode_fused_m##R(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                            \
                                     device bfloat *output [[buffer(10)]],                                         \
                                     device coherent(device) float *partials [[buffer(11)]],                       \
                                     device atomic_uint *counters [[buffer(12)]],                                  \
                                     constant GgufDecodeFusedParams &p [[buffer(13)]],                             \
                                     uint2 group [[threadgroup_position_in_grid]],                                 \
                                     uint simd_lane [[thread_index_in_simdgroup]],                                 \
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {                         \
    threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries]; threadgroup uint arrival; \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint per = p.input_size / GGUF_STAGED_STEP / p.splits;                                                   \
    const uint sb = group.y * per, se = sb + per;                                                                  \
    const uint origin = local * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.offset[s] + origin; \
    threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;                                             \
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);              \
    gguf_zero(acc);                                                                                                \
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(p.fmt[s], input, w0, w1, meta, p.input_size, origin, my, tl, \
                                            simd_group * 32 + simd_lane, simd_lane, sb, se,                        \
                                            staged_first_step(local, sb, se, p.spread), acc, fused_formats());     \
    gguf_store_sums<R>(acc, p.splits, group.y, partials, counters + p.offset[s] / GGUF_TILE_COLUMNS + local,       \
                       p.out_stride, column0, simd_group * 32 + simd_lane, &arrival,                               \
                       [&](uint row, uint column, float v) {                                                       \
                         gguf_decode_store(output, v, nullptr, ulong(row) * p.out_stride + column0 + column,       \
                                           kDecodeEpilogue);                                                       \
                       });                                                                                         \
  }
GGUF_DECODE_FUSED(8) GGUF_DECODE_FUSED(16) GGUF_DECODE_FUSED(24) GGUF_DECODE_FUSED(32)
GGUF_DECODE_FUSED(40) GGUF_DECODE_FUSED(48) GGUF_DECODE_FUSED(56) GGUF_DECODE_FUSED(64)
#undef GGUF_DECODE_FUSED

// The prefill kernels, one a format and epilogue: grid (the column tiles of up to three segments of the format, each by
// the plan's row groups (row_group_walk, ops::prefillWalk)), so that the segments of a fused projection that share a format
// run as one dispatch. Bindings: input, the segments' planes (GGUF_SEGMENTS), output, aux (the residual or the gate,
// the output for the plain epilogue, which reads none), then GgufPrefillParams. A group's rows are offset past the first
// group alone, as gguf_decode's are (#807, #844): with the offsets computed in every threadgroup, shader validation on a
// 40-core M4 Max read row 0 of a q6k|iq3s|iq3xxs prefill of 8 to 168 rows as zero (#981). The plain kernel's _f32
// instance writes the fp32 sums of a projection whose LoRA update a kernel after it adds (ops::Linear::add, lora_tile).
// The residual kernel also takes a view of the leading inputs of wider weight rows, the Neural Engine FFN split's down
// projection: gguf_leading_planes advances its planes past the groups and meta units the view leaves unread in the rows
// of the plane tiles before its column tile, which the tile then addresses as rows of input_size inputs.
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
  GGUF_PREFILL(F, f, r, EpResidual, bfloat) GGUF_PREFILL(F, f, g, EpUpWithGate, bfloat)
QUANT_FORMATS(GGUF_PREFILL_FORMAT)
GGUF_PREFILL_FORMAT(FmtQ4KUniform, q4ku)
#undef GGUF_PREFILL_FORMAT
#undef GGUF_PREFILL

// The plain tile over the segments of a fused projection that hold several formats, in one dispatch: the column tile picks
// its segment, and the segment's format the decode (fused_formats), as in gguf_decode_fused_m*.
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

// The same kernels of formats of 8 bits and more on the shared stage (ops::prefillSharesStage), with the same bindings:
// grid (the plan's tiles of GGUF_PREFILL_SHARED_ROWS rows, the segments' column tiles). The tile's simdgroups each own
// GGUF_PREFILL_SHARED_SIMDGROUP_ROWS of its rows, dequantize each step of its 64 columns together and meet at a barrier
// before its matmuls, so that 128 rows read a weight once; simdgroups past the plan's rows fill the stage and skip their
// matmuls and stores. A row is the bits of its row on the tile above.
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
  GGUF_PREFILL_SHARED(F, f, r, EpResidual, bfloat) GGUF_PREFILL_SHARED(F, f, g, EpUpWithGate, bfloat)
QUANT_WIDE_FORMATS(GGUF_PREFILL_SHARED_FORMAT)
#undef GGUF_PREFILL_SHARED_FORMAT
#undef GGUF_PREFILL_SHARED

// A hyper-connection mix's up projection with the mix as its epilogue (ops::LinearEpilogue::HyperMix) on the prefill
// tile: a simdgroup's GGUF_STAGED_COLUMNS columns are kMixColumns hidden columns from column0 of each stream, s *
// hidden + column0 on (gguf_staged_group_steps), summed as gguf_prefill_rows sums any columns. Each sum, rounded to the
// bf16 gate the plain tile would store, goes to the simdgroup's stages after its last matmul, and its lanes fold each
// row's and hidden column's gates with the normalized streams [rows][width] in stream order as hyper_connection_mix
// does (hyper_mix_accum), into `output` [rows][hidden]: no gate rows in memory.
constant constexpr ushort kMixColumns = GGUF_STAGED_COLUMNS / HYPER_CONNECTION_MAXIMUM_STREAMS;
template <class F, ushort Rows>
inline void gguf_prefill_mix_rows(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                  device const bfloat *normalized, device bfloat *output, uint input_size, uint width,
                                  uint column0, uint rows, threadgroup half *stage, threadgroup half2 *tl, uint lane) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  static_assert(Rows * Cols <= kStagedSimdgroupStage, "a group's gates fit in its simdgroup's stages");
  const uint hidden = width / HYPER_CONNECTION_MAXIMUM_STREAMS;
  auto acc = staged_accumulator<Rows, Cols, KS>(input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_group_steps<F, Rows, Cols, KS, 32, kMixColumns>(input, w0, w1, meta, input_size, column0, stage, tl, lane, 0,
                                                              input_size / KS, 0, true, acc, hidden);
  threadgroup bfloat *gates = reinterpret_cast<threadgroup bfloat *>(stage);
  // Past the products, of the stages the gates take, a threadgroup barrier before the lanes go on, as the prompt
  // attention's steps (splash_attention_chunk_split): both simdgroups of a tile mix, in its one format and row group.
  // Qwen4-35B-A3B's prompt chunks run this tile twice a layer on Apple10, where macOS 26.5's driver got those steps
  // wrong. The barrier past the gates stays a simdgroup's: its own lanes alone read them.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gguf_elements(acc, [&](uint row, uint column, float v) { gates[row * Cols + column] = bfloat(v); });
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < rows * kMixColumns; i += 32) {
    const uint row = i / kMixColumns, column = i % kMixColumns;
    device const bfloat *streams = normalized + ulong(row) * width + column0 + column;
    float sum = 0.0f;
    for (uint s = 0; s < HYPER_CONNECTION_MAXIMUM_STREAMS; ++s)
      sum = hyper_mix_accum(sum, float(streams[s * hidden]), float(gates[row * Cols + s * kMixColumns + column]));
    output[ulong(row) * hidden + column0 + column] = hyper_mix_finish(sum);
  }
}
// Grid (hidden columns / (2 kMixColumns), each by the plan's row groups), the prefill tile's threads, in the format its
// tensor holds at run time (fused_formats), as the column and matrix tiles' instances. Bindings: the low rows, the
// planes, the mix rows, the normalized streams; p.out_stride is the projection's width, the streams'.
kernel void gguf_prefill_u(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                           device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                           device bfloat *output [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
                           constant GgufPrefillMixParams &params [[buffer(6)]], GGUF_PREFILL_THREAD) {
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup half stage[kStagedStages];
  constant GgufColumnParams &p = params.column;
  const uint whole_groups = params.whole_groups;
  const uint2 at = row_group_walk(group.x, grid.x, gguf_prefill_groups(p.rows, whole_groups), params.walk);
  const uint first = gguf_prefill_group_row(at.y, whole_groups), column0 = (2 * at.x + simd_group) * kMixColumns,
             hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    device bfloat *rows_input = input + ulong(first) * p.input_size, *rows_output = output + ulong(first) * hidden;
    device const bfloat *rows_normalized = normalized + ulong(first) * p.out_stride;
    if (at.y < whole_groups)
      gguf_prefill_mix_rows<F, GGUF_PREFILL_GROUP_ROWS>(rows_input, w0, w1, meta, rows_normalized, rows_output,
                                                        p.input_size, p.out_stride, column0,
                                                        min(p.rows - first, GGUF_PREFILL_GROUP_ROWS), my, tl, simd_lane);
    else
      gguf_prefill_mix_rows<F, GGUF_PREFILL_SHORT_ROWS>(rows_input, w0, w1, meta, rows_normalized, rows_output,
                                                        p.input_size, p.out_stride, column0,
                                                        min(p.rows - first, GGUF_PREFILL_SHORT_ROWS), my, tl, simd_lane);
  });
}

// The dense instances (ops::DenseLinear), of a vision image's quantized formats, Q8_0 and Q4_1: each sum through the dense
// epilogue (kernels/common/dense_epilogue.h) with the output's bias, and LayerScale for the scaled residual (buffer
// 6, bias for the rest, which read none), into bf16 rows or the fp32 residual rows of p.output_size columns, for
// rows p.first_row <= r < p.rows. The plain instances store every row of their groups; the _bounded ones store the rows
// below p.rows alone, testing each: run over all the rows of a Q8_0 [3072 x 1024] projection of 2048 rows, they took
// 721 us against 550 (20-core M5 Pro), so ops::DenseLinear runs them on the rows past the last whole
// GGUF_PREFILL_SHORT_ROWS alone.
#define GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, bounded, Bounded)                                           \
  kernel void gguf_prefill_##f##_dense##ep##bounded(                                                              \
      device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],         \
      device uchar *meta [[buffer(3)]], device Output *output [[buffer(4)]],                                      \
      device const bfloat *bias [[buffer(5)]], device const bfloat *scale [[buffer(6)]],                          \
      constant DenseQuantizedParams &p [[buffer(7)]], GGUF_PREFILL_THREAD) {                                       \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint plan = p.rows - p.first_row, whole_groups = gguf_prefill_most_whole_groups(plan);                   \
    const uint2 at = row_group_walk(group.x, grid.x, gguf_prefill_groups(plan, whole_groups), 2);                  \
    const uint first = p.first_row + gguf_prefill_group_row(at.y, whole_groups), origin = at.x * GGUF_TILE_COLUMNS; \
    device Output *out = output + ulong(first) * p.output_size + origin;                                           \
    gguf_prefill_group<F>(at.y < whole_groups, input + ulong(first) * p.input_size, w0, w1, meta, p.input_size,    \
                          origin, stage, tl, simd_lane, simd_group, [&](uint row, uint column, float v) {          \
                            if (!Bounded || first + row < p.rows)                                                  \
                              dense_epilogue_store<Epilogue>(v, bias, scale, out + ulong(row) * p.output_size + column, \
                                                             origin + column);                                     \
                          });                                                                                      \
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
GGUF_PREFILL_DENSE_FORMAT(FmtQ41, q41)
#undef GGUF_PREFILL_DENSE_FORMAT
#undef GGUF_PREFILL_DENSE_EPILOGUE
#undef GGUF_PREFILL_DENSE
#undef GGUF_PREFILL_TABLES
#undef GGUF_PREFILL_THREAD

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
// The int8 decode kernels, as gguf_decode's: grid (column tiles, K partitions, row groups), two simdgroups, which store
// their sums with the epilogue their pipeline's constant names (gguf_decode_store). Their stores take the parameters
// they need by value: gguf_store_sums is not inlined into them, and under shader validation a load through the constant
// parameters' address that its closure held read as 0 in 1 run of 30 (a fused plan's p.out_stride).
template <class F, ushort Rows>
kernel void gguf_decode_int8(device char *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                             device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],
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
  output += group_rows * p.out_stride * (kDecodeEpilogue == GGUF_DECODE_FLOAT32 ? sizeof(float) / sizeof(bfloat) : 1);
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
    gguf_decode_store(output, v, aux, ulong(row) * stride + column0 + column, kDecodeEpilogue);
  });
}
// The int8 fused tile's row groups (ops::int8RowGroups), function constant GGUF_CONSTANT_INT8_ROW_GROUPS, which the
// host sets on every dispatch: a pipeline of one group takes no group offsets (on a 20-core M5 Pro they took the tile
// 6.50 ms of a Ternary-Bonsai 16-row cycle against 1.7.0's 6.11).
constant uint kInt8RowGroups [[function_constant(GGUF_CONSTANT_INT8_ROW_GROUPS)]];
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
    output += group_rows * p.out_stride * (kDecodeEpilogue == GGUF_DECODE_FLOAT32 ? sizeof(float) / sizeof(bfloat) : 1);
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
                        [=](uint row, uint column, float v) {
                          gguf_decode_store(output, v, nullptr, ulong(row) * stride + column0 + column,
                                            kDecodeEpilogue);
                        });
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
    // Past the products a barrier, before the lanes go on, as the prompt attention's steps
    // (splash_attention_chunk_split): the threadgroup is this simdgroup alone.
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
  template [[host_name("gguf_decode_int8_" #f "_m" #R "_gate_up")]] kernel GgufDecodeInt8GateUpKernel              \
      gguf_decode_int8_gate_up<F, R>;                                                                              \
  template [[host_name("gguf_decode_int8_" #f "_fused_m" #R)]] kernel GgufDecodeInt8FusedKernel                    \
      gguf_decode_int8_fused<F, R>;
// The formats the int8 tiles take (quant_decode_int8_format).
#define GGUF_DECODE_INT8_FORMAT(F, f) GGUF_DECODE_INT8_ROWS(F, f, 16) GGUF_DECODE_INT8_ROWS(F, f, 32)
GGUF_DECODE_INT8_FORMAT(FmtPQ20, pq20)
#undef GGUF_DECODE_INT8_FORMAT
#undef GGUF_DECODE_INT8_ROWS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
