#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/gguf_tile.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// The staged tiles of kernels/shared/gguf_linear.metal and kernels/shared/moe_gguf.metal: dequantize the weights into
// a half stage and run matmul2d on it, in the decode, prefill and expert tiles each simdgroup its own columns alone
// (an expert tile's simdgroup its 32 in its own stage), in the shared-stage prefill tile (gguf_prefill_shared_*) every
// thread for the columns all simdgroups share. Includers set `#pragma clang fp reassociate(off)` first.

// The two stages of a simdgroup, and of the threadgroup's GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS simdgroups.
constant constexpr uint kStagedSimdgroupStage = 2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
constant constexpr uint kStagedStages = GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS * kStagedSimdgroupStage;

// For coherent inputs the second weight stage holds the left operand instead.
// MPP reads that threadgroup slice after the explicit coherent loads below.
template <ushort Rows, ushort Cols, ushort KS>
inline auto staged_left(threadgroup half *stage) {
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> a(
      reinterpret_cast<threadgroup bfloat *>(stage + KS * Cols), dextents<int, 2>{KS, Rows}, array<int, 2>{1, KS});
  return a.slice<KS, Rows>(0, 0);
}

// A plain input's rows as one tensor, which each step slices: built once, outside the step loop, as 1.8.1 built it.
// Built in each step instead, every plain staged tile compiled differently, and under shader validation the M6's
// (Apple11) iq2s prefill tile stalled the GPU. A coherent input has no device tensor: each step stages its rows.
struct staged_coherent_input {};
template <ushort Rows, class Input> inline auto staged_input(Input input, uint input_size) {
  if constexpr (kCoherentInput<Input>) return staged_coherent_input{};
  else return tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
}

// The destination of a Rows-row tile, zeroed by the caller: returning an initialized cooperative tensor loses its
// initial values on Apple9 in runtime-format kernels (also with shader validation).
template <ushort Rows, ushort Cols, ushort KS, class Input>
inline auto staged_accumulator(Input input, uint input_size, threadgroup half *stage) {
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0);
  if constexpr (kCoherentInput<Input>) {
    using A = decltype(staged_left<Rows, Cols, KS>(stage));
    return operation.template get_destination_cooperative_tensor<A, decltype(b0), float>();
  } else {
    auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
    auto a0 = a.template slice<KS, Rows>(0, 0);
    return operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  }
}
template <class Acc> inline void gguf_zero(thread Acc &acc) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
}
// fn(row, column, value) for every element of a tile's destination.
template <class Acc, class Fn> inline void gguf_elements(thread Acc &acc, Fn fn) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    fn(uint(index[1]), uint(index[0]), float(acc[i]));
  }
}

// The step at which a decode tile starts its walk over steps [step_begin, step_end) of K. Walking in lockstep
// (spread 0), every column tile of a projection fetches the same slice of the input at each step, which the operator
// before has just written and no cache holds yet, so the fetch sits on every tile's critical path. Spread (1), tile t
// starts (t * 40503 mod 2^16) / 2^16 of the way in, the golden ratio's fraction in 16 bits, which spreads the starts
// of any run of tiles evenly over the partition, and most tiles find their slice brought in by others. ops::Linear
// picks the walk (LinearConfig::spread); the MoE expert tiles and the prefill tile walk in lockstep.
inline uint staged_first_step(uint tile, uint step_begin, uint step_end, uint spread) {
  if (!spread) return step_begin;
  return step_begin + uint(ulong((tile * 40503u) & 0xFFFFu) * (step_end - step_begin) >> 16);
}

// The walk of a staged tile over steps [step_begin, step_end) of K from step_first, wrapping: two runs, [step_first,
// step_end) then [step_begin, step_first), the stages alternating per step walked. step(s, next, more, buffer) runs
// step s on stage `buffer` (0 or 1) and loads `next`, the step walked after it, when `more`: the last step of the
// first run loads step_begin. The one-pass gate/up pairs walk so, with one copy of the step's body: a second, for
// walks from step_begin, took them up to 27% more time (int8, 32 rows; bf16 1-5%; 32-core M5 Max).
template <class Step>
__attribute__((always_inline)) inline void gguf_staged_walk(uint step_begin, uint step_end, uint step_first, Step step) {
  uint walked = 0;
  for (uint run = 0; run < 2; ++run) {
    const uint from = run ? step_begin : step_first, to = run ? step_first : step_end;
    for (uint s = from; s < to; ++s, ++walked)
      step(s, s + 1 < to ? s + 1 : step_begin, walked + 1 < step_end - step_begin, walked & 1);
  }
}
// The walk of a one-tensor tile: a lockstep walk (spread 0: the prefill and MoE tiles') as one loop, without the
// wrap's bookkeeping, any other as gguf_staged_walk. The int8 decode tile without the loop of its own took up to 10%
// more time at 32 rows in 8 partitions (32-core M5 Max).
template <class Step>
__attribute__((always_inline)) inline void gguf_staged_tile_walk(uint step_begin, uint step_end, uint step_first,
                                                                Step step) {
  if (step_first == step_begin) {
    for (uint s = step_begin; s < step_end; ++s) step(s, s + 1, s + 1 < step_end, s & 1);
    return;
  }
  gguf_staged_walk(step_begin, step_end, step_first, step);
}

// The staged tile loop without the store, over steps [step_begin, step_end) of K from step_first, wrapping: the
// Threads threads (thread_index among them) dequantize one KS-input step of the Cols columns into the stage, meet at a
// barrier (a simdgroup's when one simdgroup stages alone, the threadgroup's otherwise), and, when `matmuls`, run the
// Rows-row matmul2d of `input` on the stage. Threads that run no matmuls still stage and meet every barrier: in MSL a
// barrier inside a conditional must be reached by every thread of the threadgroup. Each thread loads the next step's
// payload while the step's matmul runs, and so its meta unit when the next step enters a new one (a unit spans
// F::MetaGroups groups): both DRAM round trips overlap a matmul. Both go to the registers the step has just
// dequantized from, so the prefetch holds no second meta unit. input_rows bounds the rows of a coherent input
// (kCoherentInput) that each step stages, the rest zero: a static Rows by default, or dynamic_extent for the live rows
// of a chained down tile, whose next expert may still be writing the rows past them. The matmul of any other input
// reads all Rows rows.
template <class F, ushort Rows, ushort Cols, ushort KS, ushort Threads, class Acc, size_t InputRows = Rows, class Input>
inline void gguf_staged_steps(Input input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size,
                              uint output_origin, threadgroup half *stage, threadgroup half2 *tl, uint thread_index,
                              uint step_begin, uint step_end, uint step_first, bool matmuls, thread Acc &acc,
                              extents<int, InputRows> input_rows = {}) {
  static_assert(kCoherentInput<Input> || InputRows == Rows, "only a coherent input stages fewer than Rows rows");
  constexpr ushort GPS = KS / 32, Items = Cols * GPS, IPT = (Items + Threads - 1) / Threads;
  auto a = staged_input<Rows>(input, input_size);
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = output_origin / QUANT_TILE_ROWS, plane_row = output_origin % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0), b1 = bt1.slice<KS, Cols>(0, 0);
  // Per item: the payload of the step it stages next and that step's meta unit.
  typename F::Payload packed[IPT]; typename F::Meta hdr[IPT];
#pragma unroll
  for (ushort it = 0; it < IPT; ++it) {
    const uint item = thread_index + it * Threads; const bool live = item < Items;
    const uint col = live ? item % Cols : 0, gi = live ? item / Cols : 0;
    const ulong g = ulong(step_first) * GPS + gi;
    if (live && step_begin < step_end) packed[it] = F::load(tw0 + (g * QUANT_TILE_ROWS + col) * F::P0, tw1 + (g * QUANT_TILE_ROWS + col) * F::P1);
    hdr[it] = F::loadMeta(tmeta + (ulong(g / F::MetaGroups) * QUANT_TILE_ROWS + col) * F::MetaBytes);
  }
  // One step: dequantize `step` into stage `buffer`, load `next`'s payload and meta unit when there is a next step
  // (`more`), and run the step's matmul.
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    threadgroup half *buf = kCoherentInput<Input> ? stage : stage + buffer * (KS * Cols);
    if constexpr (kCoherentInput<Input>) {
      static_assert(Threads == 32 && KS == 32 && Rows <= Cols, "one input tile fits the second stage");
      // Four lanes copy one row. Zero the tail without reading the next expert.
      auto left = reinterpret_cast<threadgroup uint4 *>(stage + KS * Cols);
      auto source = reinterpret_cast<device coherent(device) const uint4 *>(input + step * KS);
      const uint col = thread_index % 4;
#pragma unroll
      for (uint row = thread_index / 4; row < Rows; row += 8)
        left[row * 4 + col] = row < uint(input_rows.extent(0)) ? source[ulong(row) * (input_size / 8) + col] : uint4(0);
    }
#pragma unroll
    for (ushort it = 0; it < IPT; ++it) {
      const uint item = thread_index + it * Threads; if (item >= Items) break;
      const uint col = item % Cols, gi = item / Cols, g = step * GPS + gi;
      dequant32<F, (Rows >= 32)>(packed[it], hdr[it], g % F::MetaGroups, tl, buf + col * KS + gi * 32);
    }
    if constexpr (Threads == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    if (more) {
#pragma unroll
      for (ushort it = 0; it < IPT; ++it) {
        const uint item = thread_index + it * Threads; if (item >= Items) break;
        const uint col = item % Cols, gi = item / Cols; const ulong g = ulong(next) * GPS + gi;
        packed[it] = F::load(tw0 + (g * QUANT_TILE_ROWS + col) * F::P0, tw1 + (g * QUANT_TILE_ROWS + col) * F::P1);
        const uint unit = uint(g / F::MetaGroups);
        if (unit != (step * GPS + gi) / F::MetaGroups)
          hdr[it] = F::loadMeta(tmeta + (ulong(unit) * QUANT_TILE_ROWS + col) * F::MetaBytes);
      }
    }
    if (matmuls) {
      if constexpr (kCoherentInput<Input>) {
        auto left = staged_left<Rows, Cols, KS>(stage);
        operation.run(left, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
        if (buffer) operation.run(a_slice, b1, acc); else operation.run(a_slice, b0, acc);
      }
    }
  };
  gguf_staged_tile_walk(step_begin, step_end, step_first, run_step);
}

// gguf_staged_steps for a hyper-connection mix's prefill tile (gguf_prefill_mix_rows): the Cols columns are Cols /
// GroupCols groups of GroupCols from output_origin, group_stride apart, each group inside one plane tile (group_stride
// a multiple of QUANT_TILE_ROWS), the mix's columns of every stream. A loop of its own rather than a parameter of
// gguf_staged_steps: with the groups in that loop, the 10-core M4's (Apple9) compile under shader validation of the
// run-time-format fused decode tiles (gguf_decode_fused_m32 and _m48) summed wrongly, though their arithmetic was
// unchanged.
template <class F, ushort Rows, ushort Cols, ushort KS, ushort Threads, ushort GroupCols, class Acc>
inline void gguf_staged_group_steps(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                    uint input_size, uint output_origin, threadgroup half *stage, threadgroup half2 *tl,
                                    uint thread_index, uint step_begin, uint step_end, uint step_first, bool matmuls,
                                    thread Acc &acc, uint group_stride) {
  constexpr ushort GPS = KS / 32, Items = Cols * GPS, IPT = (Items + Threads - 1) / Threads;
  static_assert(GroupCols < Cols && Cols % GroupCols == 0, "the tile's columns are whole groups");
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = output_origin / QUANT_TILE_ROWS, plane_row = output_origin % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  // Tile column col's entries from the tile's first column's, in a plane's rows and in the meta's.
  const auto plane_column = [&](uint col) { return col / GroupCols * group_stride * groups + col % GroupCols; };
  const auto meta_column = [&](uint col) { return col / GroupCols * group_stride * units + col % GroupCols; };
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0), b1 = bt1.slice<KS, Cols>(0, 0);
  typename F::Payload packed[IPT]; typename F::Meta hdr[IPT];
#pragma unroll
  for (ushort it = 0; it < IPT; ++it) {
    const uint item = thread_index + it * Threads; const bool live = item < Items;
    const uint col = live ? item % Cols : 0, gi = live ? item / Cols : 0;
    const ulong g = ulong(step_first) * GPS + gi;
    const ulong entry = g * QUANT_TILE_ROWS + plane_column(col);
    if (live && step_begin < step_end) packed[it] = F::load(tw0 + entry * F::P0, tw1 + entry * F::P1);
    hdr[it] = F::loadMeta(tmeta + (ulong(g / F::MetaGroups) * QUANT_TILE_ROWS + meta_column(col)) * F::MetaBytes);
  }
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    threadgroup half *buf = stage + buffer * (KS * Cols);
#pragma unroll
    for (ushort it = 0; it < IPT; ++it) {
      const uint item = thread_index + it * Threads; if (item >= Items) break;
      const uint col = item % Cols, gi = item / Cols, g = step * GPS + gi;
      dequant32<F, (Rows >= 32)>(packed[it], hdr[it], g % F::MetaGroups, tl, buf + col * KS + gi * 32);
    }
    if constexpr (Threads == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    if (more) {
#pragma unroll
      for (ushort it = 0; it < IPT; ++it) {
        const uint item = thread_index + it * Threads; if (item >= Items) break;
        const uint col = item % Cols, gi = item / Cols; const ulong g = ulong(next) * GPS + gi;
        const ulong entry = g * QUANT_TILE_ROWS + plane_column(col);
        packed[it] = F::load(tw0 + entry * F::P0, tw1 + entry * F::P1);
        const uint unit = uint(g / F::MetaGroups);
        if (unit != (step * GPS + gi) / F::MetaGroups)
          hdr[it] = F::loadMeta(tmeta + (ulong(unit) * QUANT_TILE_ROWS + meta_column(col)) * F::MetaBytes);
      }
    }
    if (matmuls) {
      auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
      if (buffer) operation.run(a_slice, b1, acc); else operation.run(a_slice, b0, acc);
    }
  };
  gguf_staged_tile_walk(step_begin, step_end, step_first, run_step);
}

// The decode tile loop of one simdgroup without the store: its Cols columns over steps [step_begin, step_end) of K
// from step_first.
template <class F, ushort Rows, ushort Cols, ushort KS, class Acc, size_t InputRows = Rows, class Input>
inline void staged_accumulate(Input input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size, uint output_origin,
                     threadgroup half *stage, threadgroup half2 *tl, uint simd_lane, uint step_begin, uint step_end,
                     uint step_first, thread Acc &acc, extents<int, InputRows> input_rows = {}) {
  gguf_staged_steps<F, Rows, Cols, KS, 32>(input, w0, w1, meta, input_size, output_origin, stage, tl, simd_lane, step_begin,
                                           step_end, step_first, true, acc, input_rows);
  simdgroup_barrier(mem_flags::mem_threadgroup);   // the stage may be reused by a following accumulate
}

// One tensor's weights in a one-simdgroup decode tile of GGUF_STAGED_COLUMNS columns: lane l stages column l, one
// 32-input group per step, as gguf_staged_steps does at 32 threads. It holds the payload of the step it stages next
// and that step's meta unit.
static_assert(GGUF_GATE_UP_THREADS == 32 && GGUF_STAGED_COLUMNS == 32 && GGUF_STAGED_STEP == 32,
              "lane l of one simdgroup stages column l, one 32-input group per step");
template <class F> struct StagedColumn {
  device uchar *w0, *w1, *meta;
  typename F::Payload packed;
  typename F::Meta hdr;
  // The planes of column `origin + lane`, and step `first`'s payload (when the walk has a step) and meta unit.
  void begin(device uchar *p0, device uchar *p1, device uchar *m, uint input_size, uint origin, uint lane, uint first,
             bool any) thread {
    const uint groups = input_size / 32, units = groups / F::MetaGroups;
    const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + lane;
    w0 = p0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
    w1 = p1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
    meta = m + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
    if (any) packed = F::load(w0 + ulong(first) * QUANT_TILE_ROWS * F::P0, w1 + ulong(first) * QUANT_TILE_ROWS * F::P1);
    hdr = F::loadMeta(meta + ulong(first / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  }
  // Dequantizes `step` into the lane's column of `stage`.
  void stage(uint step, threadgroup half2 *tl, threadgroup half *stage, uint lane) thread {
    dequant32<F>(packed, hdr, step % F::MetaGroups, tl, stage + lane * GGUF_STAGED_STEP);
  }
  // After `step` is staged: loads `next`'s payload, and its meta unit when it enters a new one.
  void load(uint step, uint next) thread {
    packed = F::load(w0 + ulong(next) * QUANT_TILE_ROWS * F::P0, w1 + ulong(next) * QUANT_TILE_ROWS * F::P1);
    const uint unit = next / F::MetaGroups;
    if (unit != step / F::MetaGroups) hdr = F::loadMeta(meta + ulong(unit) * QUANT_TILE_ROWS * F::MetaBytes);
  }
};

// A gate/up pair's decode tile in one simdgroup: the gate's and the up's same GGUF_STAGED_COLUMNS columns over steps
// [step_begin, step_end) of K from step_first, wrapping (gguf_staged_walk). Each step dequantizes both tensors
// into their stages (one each), meets at a barrier, loads both tensors' next payloads, runs both matmuls on the step's
// input and meets again, at a threadgroup barrier, before the stages are rewritten. Each tensor sums its steps in the
// order of its own decode tile, so gate and up hold the bits of the gate and up passes over the same steps.
template <class F, ushort Rows, class Acc>
inline void gguf_staged_pair_steps(device bfloat *input, device uchar *gw0, device uchar *gw1, device uchar *gmeta,
                                   device uchar *uw0, device uchar *uw1, device uchar *umeta, uint input_size,
                                   uint origin, threadgroup half *stage, threadgroup half2 *tl, uint lane,
                                   uint step_begin, uint step_end, uint step_first, thread Acc &gate, thread Acc &up) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto bg = bt0.slice<KS, Cols>(0, 0), bu = bt1.slice<KS, Cols>(0, 0);
  StagedColumn<F> g, u;
  g.begin(gw0, gw1, gmeta, input_size, origin, lane, step_first, step_begin < step_end);
  u.begin(uw0, uw1, umeta, input_size, origin, lane, step_first, step_begin < step_end);
  // One stage per tensor, rewritten after the step's second barrier, whatever stage the walk names.
  const auto run_step = [&](uint step, uint next, bool more, uint) __attribute__((always_inline)) {
    g.stage(step, tl, stage, lane);
    u.stage(step, tl, stage + KS * Cols, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (more) { g.load(step, next); u.load(step, next); }
    auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
    operation.run(a_slice, bg, gate);
    operation.run(a_slice, bu, up);
    // Past the products, of the stages, a threadgroup barrier before the lanes go on, as the prompt attention's steps
    // (splash_attention_chunk_split) and the int8 pair's (gguf_decode_int8_gate_up): the threadgroup is this
    // simdgroup alone.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  gguf_staged_walk(step_begin, step_end, step_first, run_step);
}

// runtime dequantizer selection (uniform per threadgroup): the format's pair table, which every thread of the
// threadgroup fills, then its tile loop, for each format `formats` switches to
template <ushort Rows, ushort Cols, ushort KS, class Acc, class Formats = any_quant_format, size_t InputRows = Rows,
          class Input>
inline void staged_accumulate_any(uint fmt, Input input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size, uint origin,
                           threadgroup half *stage, threadgroup half2 *tl, uint thread_index, uint simd_lane, uint sb, uint se,
                           uint sf, thread Acc &acc, Formats formats = Formats(),
                           extents<int, InputRows> input_rows = {}) {
  formats(fmt, [&](auto format) {
    typedef decltype(format) F;
    quant_pair_table<F>(tl, thread_index, GGUF_STAGED_THREADS);
    staged_accumulate<F, Rows, Cols, KS>(input, w0, w1, meta, input_size, origin, stage, tl, simd_lane, sb, se, sf,
                                          acc, input_rows);
  });
}
