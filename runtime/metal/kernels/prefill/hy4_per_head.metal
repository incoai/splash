// Hy4's per-head latent projections of a prefill tile (k_b absorption and the gated v_b), on the matmul units:
// grid (HY4_HEAD_MPP_ROWS-row tiles, HY4_HEAD_MPP_COLUMNS-column tiles, heads), HY4_HEAD_MPP_THREADS threads.
// Each simdgroup owns HY4_HEAD_MPP_SIMDGROUP_ROWS rows of the tile; all threads stage the head's weights for the
// tile's columns, HY4_HEAD_MPP_STEP inputs at a time in two BF16 stages (half stages, as the GGUF prefill tile
// uses, moved AngelSlim 8K NLL by +0.012 against the FP32 reference; BF16 stages hold it at -0.005), while the
// matmul reads the activations in place through a strided tensor: row r of head h starts at
// (r * heads + h) * input_stride. The tile's rows past the step's read the scratch's padding and are not stored, so
// the activations' buffer holds whole tiles of rows (ops::Hy4Latent::addPerHead).
#pragma clang fp reassociate(off)
#include "metal/abi/Hy4Forward.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

namespace hy4_head_mpp {

constant constexpr ushort kRows = HY4_HEAD_MPP_SIMDGROUP_ROWS, kCols = HY4_HEAD_MPP_COLUMNS,
                          kStep = HY4_HEAD_MPP_STEP, kThreads = HY4_HEAD_MPP_THREADS;
// Each thread stages these 8-input pieces of a step's weights.
constant constexpr ushort kPieces = kCols * kStep / 8 / kThreads;

inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }

template <class Out, bool Gate>
inline void project(device const bfloat *input, device const bfloat *weight, device Out *out,
                    device const uchar *gate, constant Hy4PerHeadParams &p, uint3 group, uint tid, uint sg,
                    threadgroup bfloat *stage) {
  const uint head = group.z, first = group.x * HY4_HEAD_MPP_ROWS + sg * kRows, column0 = group.y * kCols;
  const uint K = p.input_width, steps = K / kStep, row_stride = p.heads * p.input_stride;
  // matmul2d takes a mutable operand; the activations are only read.
  auto a = tensor(const_cast<device bfloat *>(input) + (ulong(first) * p.heads + head) * p.input_stride, dextents<int, 2>{int(K), kRows},
                  array<int, 2>{1, int(row_stride)});
  constexpr auto descriptor =
      matmul2d_descriptor(kRows, kCols, kStep, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{kStep, kCols},
                                                                array<int, 2>{1, kStep});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(stage + kStep * kCols, dextents<int, 2>{kStep, kCols},
                                                                array<int, 2>{1, kStep});
  auto b0 = bt0.slice<kStep, kCols>(0, 0), b1 = bt1.slice<kStep, kCols>(0, 0);
  auto acc = operation.template get_destination_cooperative_tensor<decltype(a.template slice<kStep, kRows>(0, 0)),
                                                                   decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  const bool owns = first < p.rows;   // uniform per simdgroup
  // The head's weight rows of the tile's columns, row c holding input k at c * K + k.
  device const bfloat *head_weight = weight + (ulong(head) * p.output_width + column0) * K;
  // Piece i of thread tid: column (tid + i * kThreads) / (kStep / 8), its 8 inputs at the piece's place in the step.
  bfloat4 next[kPieces][2];
  const auto load = [&](uint step) __attribute__((always_inline)) {
#pragma unroll
    for (ushort i = 0; i < kPieces; ++i) {
      const uint piece = tid + i * kThreads, column = piece / (kStep / 8), offset = piece % (kStep / 8) * 8;
      const bool live = column0 + column < p.output_width;
      device const bfloat4 *at = reinterpret_cast<device const bfloat4 *>(head_weight + ulong(column) * K +
                                                                           step * kStep + offset);
      next[i][0] = live ? at[0] : bfloat4(bfloat(0.0f));
      next[i][1] = live ? at[1] : bfloat4(bfloat(0.0f));
    }
  };
  load(0);
  for (uint step = 0; step < steps; ++step) {
    threadgroup bfloat *buf = stage + (step & 1) * (kStep * kCols);
#pragma unroll
    for (ushort i = 0; i < kPieces; ++i) {
      const uint piece = tid + i * kThreads, column = piece / (kStep / 8), offset = piece % (kStep / 8) * 8;
      *reinterpret_cast<threadgroup bfloat4 *>(buf + column * kStep + offset) = next[i][0];
      *reinterpret_cast<threadgroup bfloat4 *>(buf + column * kStep + offset + 4) = next[i][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) load(step + 1);
    if (owns) {
      auto a_slice = a.template slice<kStep, kRows>(step * kStep, 0);
      if (step & 1) operation.run(a_slice, b1, acc); else operation.run(a_slice, b0, acc);
    }
    // The stage this step read is rewritten two steps on, after the next step's barrier.
  }
  if (!owns) return;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const uint row = first + index[1], column = column0 + index[0];
    if (row >= p.rows || column >= p.output_width) continue;
    const ulong at = (ulong(row) * p.heads + head) * p.output_stride + column;
    float value = acc[i];
    if constexpr (Gate) {
      const float g = p.gate_bf16 ? float(reinterpret_cast<device const bfloat *>(gate)[at])
                                  : reinterpret_cast<device const float *>(gate)[at];
      value *= logistic(g);
    }
    out[at] = Out(value);
  }
}

} // namespace hy4_head_mpp

#define HY4_HEAD_MPP_KERNEL(NAME, OUT, GATE)                                                                       \
  kernel void NAME(device const bfloat *input [[buffer(0)]], device const bfloat *weight [[buffer(1)]],          \
                   device OUT *out [[buffer(2)]], device const uchar *gate [[buffer(3)]],                        \
                   constant Hy4PerHeadParams &p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],     \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {       \
    threadgroup bfloat stage[2 * HY4_HEAD_MPP_STEP * HY4_HEAD_MPP_COLUMNS];                                        \
    hy4_head_mpp::project<OUT, GATE>(input, weight, out, gate, p, group, tid, sg, stage);                        \
  }
HY4_HEAD_MPP_KERNEL(hy4_per_head_mpp_bf16, bfloat, false)
HY4_HEAD_MPP_KERNEL(hy4_per_head_mpp_f32, float, false)
HY4_HEAD_MPP_KERNEL(hy4_per_head_mpp_gate, bfloat, true)
#undef HY4_HEAD_MPP_KERNEL
