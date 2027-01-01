#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/sgmatrix.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

// Staged tiles: dequantize the weights into a half stage and multiply it.
// Includers set `#pragma clang fp reassociate(off)` first.

constant constexpr uint kStagedSimdgroupStage = 2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
constant constexpr uint kStagedStages = GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS * kStagedSimdgroupStage;

// For coherent inputs the second weight stage holds the left operand instead.
template <ushort Rows, ushort Cols, ushort KS>
inline auto staged_left(threadgroup half *stage) {
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> a(
      reinterpret_cast<threadgroup bfloat *>(stage + KS * Cols), dextents<int, 2>{KS, Rows}, array<int, 2>{1, KS});
  return a.slice<KS, Rows>(0, 0);
}

// Build the tensor once, outside the step loop: built in each step, it stalled an Apple11 GPU under shader validation.
struct staged_coherent_input {};
template <ushort Rows, class Input> inline auto staged_input(Input input, uint input_size) {
  if constexpr (kCoherentInput<Input>) return staged_coherent_input{};
  else return tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
}

// Zeroed by the caller: a returned cooperative tensor loses its initial values on Apple9.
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

// A lane's sums of `live` 8 x 8 fragments by 32 columns, for Apple9, which has no unit for matmul2d.
template <ushort Rows> struct StagedFragments {
  float2 at[Rows / 8][GGUF_STAGED_COLUMNS / 8];
  sgmatrix::Lane lane;
  uint live;
};
// fn(0) to fn(N - 1): the compiler leaves loops as large as these rolled, with their values in thread memory.
template <ushort N, class Fn> __attribute__((always_inline)) inline void staged_opened(Fn fn) {
  if constexpr (N > 1) staged_opened<N - 1>(fn);
  fn(ushort(N - 1));
}
template <ushort Rows> inline void gguf_zero(thread StagedFragments<Rows> &acc) {
#pragma unroll
  for (ushort r = 0; r < Rows / 8; ++r)
#pragma unroll
    for (ushort c = 0; c < GGUF_STAGED_COLUMNS / 8; ++c) acc.at[r][c] = 0.0f;
}
template <ushort Rows, class Fn>
__attribute__((always_inline)) inline void gguf_elements(thread StagedFragments<Rows> &acc, Fn fn) {
  staged_opened<Rows / 8>([&](ushort r) __attribute__((always_inline)) {
    if (r >= acc.live) return;
#pragma unroll
    for (ushort i = 0; i < GGUF_STAGED_COLUMNS / 4; ++i)
      fn(uint(r * 8 + acc.lane.fm), uint(i / 2 * 8 + acc.lane.fn + i % 2), acc.at[r][i / 2][i % 2]);
  });
}

// Walks steps [step_begin, step_end) from step_first, wrapping: step(s, next, more, buffer) runs step s on stage
// `buffer` and preloads `next` when `more`.
template <class Step>
__attribute__((always_inline)) inline void gguf_staged_walk(uint step_begin, uint step_end, uint step_first, Step step) {
  uint walked = 0;
  for (uint run = 0; run < 2; ++run) {
    const uint from = run ? step_begin : step_first, to = run ? step_first : step_end;
    for (uint s = from; s < to; ++s, ++walked)
      step(s, s + 1 < to ? s + 1 : step_begin, walked + 1 < step_end - step_begin, walked & 1);
  }
}
// gguf_staged_walk, with a plain loop for a walk that does not wrap.
template <class Step>
__attribute__((always_inline)) inline void gguf_staged_tile_walk(uint step_begin, uint step_end, uint step_first,
                                                                Step step) {
  if (step_first == step_begin) {
    for (uint s = step_begin; s < step_end; ++s) step(s, s + 1, s + 1 < step_end, s & 1);
    return;
  }
  gguf_staged_walk(step_begin, step_end, step_first, step);
}

// The staged tile loop without the store. Threads that run no matmuls still stage and meet every barrier.
// input_rows bounds the rows of a coherent input that each step stages, the rest zero.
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

template <class F, ushort Rows, ushort Cols, ushort KS, class Acc, size_t InputRows = Rows, class Input>
inline void staged_accumulate(Input input, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size, uint output_origin,
                     threadgroup half *stage, threadgroup half2 *tl, uint simd_lane, uint step_begin, uint step_end,
                     uint step_first, thread Acc &acc, extents<int, InputRows> input_rows = {}) {
  gguf_staged_steps<F, Rows, Cols, KS, 32>(input, w0, w1, meta, input_size, output_origin, stage, tl, simd_lane, step_begin,
                                           step_end, step_first, true, acc, input_rows);
  simdgroup_barrier(mem_flags::mem_threadgroup);   // the stage may be reused by a following accumulate
}

// The weights of the one column a lane of a staged tile holds, a 32-input group a step. `column` counts from `origin`.
static_assert(GGUF_GATE_UP_THREADS == 32 && GGUF_STAGED_COLUMNS == 32 && GGUF_STAGED_STEP == 32,
              "lane l of one simdgroup stages column l, one 32-input group per step");
template <class F> struct StagedColumn {
  device uchar *w0, *w1, *meta;
  typename F::Payload packed;
  typename F::Meta hdr;
  void begin(device uchar *p0, device uchar *p1, device uchar *m, uint input_size, uint origin, uint column, uint first,
             bool any) thread {
    const uint groups = input_size / 32, units = groups / F::MetaGroups;
    const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + column;
    w0 = p0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
    w1 = p1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
    meta = m + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
    if (any) packed = F::load(w0 + ulong(first) * QUANT_TILE_ROWS * F::P0, w1 + ulong(first) * QUANT_TILE_ROWS * F::P1);
    hdr = F::loadMeta(meta + ulong(first / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  }
  template <bool Wide = false> void stage(uint step, threadgroup half2 *tl, threadgroup half *stage, uint lane) thread {
    dequant32<F, Wide>(packed, hdr, step % F::MetaGroups, tl, stage + lane * GGUF_STAGED_STEP);
  }
  // `next`'s meta unit is loaded only when it enters a new one.
  void load(uint step, uint next) thread {
    packed = F::load(w0 + ulong(next) * QUANT_TILE_ROWS * F::P0, w1 + ulong(next) * QUANT_TILE_ROWS * F::P1);
    const uint unit = next / F::MetaGroups;
    if (unit != step / F::MetaGroups) hdr = F::loadMeta(meta + ulong(unit) * QUANT_TILE_ROWS * F::MetaBytes);
  }
};

// A mix's prefill tile, one simdgroup's, over all of K: its columns are groups of GroupCols, group_stride apart. Not in
// gguf_staged_steps, which Apple9 miscompiled with the groups in it under shader validation.
template <class F, ushort Rows, ushort GroupCols, class Acc>
inline void gguf_staged_group_steps(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                    uint input_size, uint origin, uint group_stride, threadgroup half *stage,
                                    threadgroup half2 *tl, uint lane, thread Acc &acc) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  static_assert(GroupCols < Cols && Cols % GroupCols == 0, "the tile's columns are whole groups");
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0), b1 = bt1.slice<KS, Cols>(0, 0);
  StagedColumn<F> weights;
  weights.begin(w0, w1, meta, input_size, origin + lane / GroupCols * group_stride, lane % GroupCols, 0, true);
  const uint steps = input_size / KS;
  for (uint step = 0; step < steps; ++step) {
    weights.template stage<(Rows >= 32)>(step, tl, stage + step % 2 * (KS * Cols), lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) weights.load(step, step + 1);
    auto a_slice = a.template slice<KS, Rows>(step * KS, 0);
    if (step % 2) operation.run(a_slice, b1, acc); else operation.run(a_slice, b0, acc);
  }
}

// The simdgroups stage a step each and multiply all, by two input fragments at a time: a whole step's would spill.
template <class F, ushort Simdgroups, ushort Rows>
inline void gguf_fragment_steps(device const bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                uint input_size, uint origin, threadgroup half *stages, threadgroup half2 *tl, uint lane,
                                uint simdgroup, uint step_begin, uint step_end, thread StagedFragments<Rows> &acc) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP, Columns = GGUF_STAGED_COLUMNS / 8, Inputs = 2;
  const sgmatrix::Lane l = acc.lane;
  input += ulong(l.fm) * input_size + l.fn;
  const auto multiply = [&](uint step, threadgroup const half *stage) __attribute__((always_inline)) {
    staged_opened<GGUF_STAGED_STEP / (8 * Inputs)>([&](ushort part) __attribute__((always_inline)) {
      const uint first = part * 8 * Inputs;
      half2 b[Inputs][Columns];
#pragma unroll
      for (ushort k = 0; k < Inputs; ++k)
#pragma unroll
        for (ushort c = 0; c < Columns; ++c) {
          threadgroup const half *at = stage + (c * 8 + l.fn) * GGUF_STAGED_STEP + first + k * 8 + l.fm;
          b[k][c] = half2(at[0], at[GGUF_STAGED_STEP]);
        }
      staged_opened<Rows / 8>([&](ushort r) __attribute__((always_inline)) {
        if (r >= acc.live) return;
        device const bfloat2 *a =
            reinterpret_cast<device const bfloat2 *>(input + (r * 8 * input_size + step * GGUF_STAGED_STEP + first));
#pragma unroll
        for (ushort c = 0; c < Columns; ++c)
#pragma unroll
          for (ushort k = 0; k < Inputs; ++k) sgmatrix::mma_acc(acc.at[r][c], a[k * 4], b[k][c]);
      });
    });
  };
  StagedColumn<F> weights;
  weights.begin(w0, w1, meta, input_size, origin, lane, min(step_begin + simdgroup, step_end - 1), true);
  for (uint round = step_begin; round < step_end; round += Simdgroups) {
    const uint own = round + simdgroup;
    threadgroup half *stage = stages + (round - step_begin) / Simdgroups % 2 * Simdgroups * Stage;
    if (own < step_end) weights.template stage<true>(own, tl, stage + simdgroup * Stage, lane);
    if constexpr (Simdgroups == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    if (own + Simdgroups < step_end) weights.load(own, own + Simdgroups);
    staged_opened<Simdgroups>([&](ushort s) __attribute__((always_inline)) {
      if (round + s < step_end) multiply(round + s, stage + s * Stage);
    });
  }
}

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
