#pragma clang fp reassociate(off)
// Fused multiply-adds are written out: left to the compiler they differ between kernels, and so do the rows' last bits.
#pragma clang fp contract(off)
#include "metal/abi/KernelABI.h"
#include "metal/abi/MessageGate.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/message_gate.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Message gates of BF16 weights on Apple10 and Apple11. In MatmulLaneQuads' layout quad 2 t + r of an operand holds row
// y + 8 r and columns 16 t + x to 16 t + x + 3.
constant constexpr uint kRows = 16;
constant constexpr ushort kRank = MESSAGE_GATE_RANK, kInputs = 64, kColumns = 32;
static_assert(kRank == kInputs, "both passes run one shape");
constant constexpr auto kGateProduct = matmul2d_descriptor(kRows, kColumns, kInputs, false, true, false,
                                                           matmul2d_descriptor::mode::multiply);
constant constexpr auto kGateSums = matmul2d_descriptor(kRows, kColumns, kInputs, false, true, false,
                                                        matmul2d_descriptor::mode::multiply_accumulate);
// A lane's quads of `width` values a row.
constexpr ushort gate_quads(ushort width) { return width / 8; }

template <class Tensor> inline float4 gate_quad(thread Tensor &tensor, ushort quad) {
  return float4(tensor[4 * quad], tensor[4 * quad + 1], tensor[4 * quad + 2], tensor[4 * quad + 3]);
}
template <class Tensor, class Values> inline void gate_put(thread Tensor &tensor, ushort quad, Values values) {
#pragma unroll
  for (ushort i = 0; i < 4; ++i) tensor[4 * quad + i] = values[i];
}
// The lane's two rows; past the last live row they repeat it.
inline uint2 gate_rows_of(uint first, uint live, uint y) { return first + min(uint2(y, y + 8), live - 1); }

// The rank values of 16 rows of a gate, one simdgroup each and no barrier. Work goes by gate, then tile, then split.
kernel void message_gate_down_matrix_m16(
    device const float *x [[buffer(0)]], device const bfloat *states [[buffer(1)]],
    device const MessageGateRow *rows [[buffer(2)]], device bfloat *down0 [[buffer(3)]],
    device bfloat *down1 [[buffer(4)]], device bfloat *down2 [[buffer(5)]], device float *sums [[buffer(6)]],
    constant MessageGateParams &p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tiles = (p.rows + kRows - 1) / kRows, work = group * sgs + sg;
  const uint g = work % p.gates, tile = work / p.gates % tiles, split = work / p.gates / tiles;
  if (split >= p.splits) return;
  const uint first = tile * kRows, live = min(kRows, p.rows - first);
  const ushort2 at = MatmulLaneQuads::at(ushort(lane));
  const uint2 row = gate_rows_of(first, live, at.y);
  const MessageGateScales scales[2] = {message_gate_scales(rows, row.x, p, g), message_gate_scales(rows, row.y, p, g)};
  device bfloat *down = message_gate_pick(g, down0, down1, down2);
  matmul2d<kGateSums, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  // The weights of 32 rank values from `rank`.
  const auto weights = [&](uint input, ushort rank) __attribute__((always_inline)) {
    return tensor(down + ulong(rank) * 2 * p.hidden + input, extents<int, kInputs, kColumns>(),
                  array<int, 2>{1, int(2 * p.hidden)});
  };
  using Weights = decltype(weights(0, 0));
  auto low = op.template get_destination_cooperative_tensor<decltype(left), Weights, float>();
  auto high = op.template get_destination_cooperative_tensor<decltype(left), Weights, float>();
  static_assert(kRank == 2 * kColumns, "a rank's values are two products");
#pragma unroll
  for (ushort q = 0; q < gate_quads(kColumns); ++q) {
    gate_put(low, q, float4(0.0f));
    gate_put(high, q, float4(0.0f));
  }
  static_assert(MESSAGE_GATE_PART_INPUTS % kInputs == 0, "a part is whole products");
  const uint2 parts = message_gate_parts(p, split) * MESSAGE_GATE_PART_INPUTS;
  // Called for x's inputs and the message's apart, so that a thread holds the addresses of one alone.
  const auto add = [&](uint begin, uint end, auto value) __attribute__((always_inline)) {
    for (uint input = begin; input < end; input += kInputs) {
#pragma unroll
      for (ushort q = 0; q < gate_quads(kInputs); ++q) gate_put(left, q, value(q & 1, input + 16 * (q >> 1) + at.x));
      auto first_ranks = weights(input, 0), last_ranks = weights(input, kColumns);
      op.run(left, first_ranks, low);
      op.run(left, last_ranks, high);
    }
  };
  add(parts.x, min(parts.y, p.hidden), [&](ushort r, uint column) __attribute__((always_inline)) {
    return bfloat4(*reinterpret_cast<device const float4 *>(x + ulong(row[r]) * p.x_stride + p.inputs[g] * p.hidden +
                                                            column) *
                   scales[r].input);
  });
  add(max(parts.x, p.hidden), parts.y, [&](ushort r, uint column) __attribute__((always_inline)) {
    device const bfloat *state = states + ulong(row[r]) * p.hidden + (column - p.hidden);
    return bfloat4(message_gate_mix(scales[r].message, float4(*reinterpret_cast<device const bfloat4 *>(state)),
                                    float4(*reinterpret_cast<device const bfloat4 *>(state + p.state_plane))));
  });
#pragma unroll
  for (ushort q = 0; q < gate_quads(kColumns); ++q) {
    const uint to = at.y + 8 * (q & 1);
    if (to >= live) continue;
    device float *row_sums =
        sums + (ulong(split * p.gates + g) * p.rows + first + to) * MESSAGE_GATE_RANK + 16 * (q >> 1) + at.x;
    *reinterpret_cast<device float4 *>(row_sums) = gate_quad(low, q);
    *reinterpret_cast<device float4 *>(row_sums + kColumns) = gate_quad(high, q);
  }
}

// Grid: (gates, tiles). The values stay in three named tensors across the barrier, not in an array.
kernel void message_gate_apply_matrix_m16(
    device const float *x [[buffer(0)]], device const bfloat *states [[buffer(1)]],
    device const MessageGateRow *rows [[buffer(2)]], device const float *sums [[buffer(3)]],
    device bfloat *forget0 [[buffer(4)]], device bfloat *forget1 [[buffer(5)]], device bfloat *forget2 [[buffer(6)]],
    device bfloat *gain0 [[buffer(7)]], device bfloat *gain1 [[buffer(8)]], device bfloat *gain2 [[buffer(9)]],
    device const float *norm0 [[buffer(10)]], device const float *norm1 [[buffer(11)]],
    device const float *norm2 [[buffer(12)]], device bfloat *output0 [[buffer(13)]],
    device bfloat *output1 [[buffer(14)]], device bfloat *output2 [[buffer(15)]],
    constant MessageGateParams &p [[buffer(16)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup MessageGateShared<kRows> shared;
  const uint g = group.x, first = group.y * kRows;
  if (g >= p.gates || first >= p.rows) return;
  const uint live = min(kRows, p.rows - first);
  const ushort2 at = MatmulLaneQuads::at(ushort(lane));
  const uint2 row = gate_rows_of(first, live, at.y);
  message_gate_stage_ranks(sums, p, g, first, live, 32 * sg + lane, 32 * sgs, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  matmul2d<kGateProduct, execution_simdgroup> op;
  // Rows past the call's may hold anything; their outputs go nowhere.
  auto low = tensor(&shared.ranks[0][0], extents<int, kRank, kRows>(), array<int, 2>{1, kRank});
  const float2 coefficients[2] = {message_gate_coefficients(rows, row.x, p, g),
                                  message_gate_coefficients(rows, row.y, p, g)};
  device bfloat *forget = message_gate_pick(g, forget0, forget1, forget2),
                *gain = message_gate_pick(g, gain0, gain1, gain2);
  const auto weights = [&](device bfloat *of, uint column) __attribute__((always_inline)) {
    return tensor(of + column * kRank, extents<int, kRank, kColumns>(), array<int, 2>{1, int(kRank)});
  };
  using Weights = decltype(weights(forget, 0));
#define MESSAGE_GATE_VALUES op.template get_destination_cooperative_tensor<decltype(low), Weights, float>()
  static_assert(MESSAGE_GATE_WORKER_COLUMNS == 3 * kColumns && MESSAGE_GATE_PIECE_COLUMNS == kColumns,
                "a worker's pieces are its three named tensors");
  auto v0 = MESSAGE_GATE_VALUES, v1 = MESSAGE_GATE_VALUES, v2 = MESSAGE_GATE_VALUES;
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    const uint column = sg * MESSAGE_GATE_WORKER_COLUMNS;
    fn(column, v0);
    fn(column + kColumns, v1);
    fn(column + 2 * kColumns, v2);
  };
  each([&](uint column, thread auto &values) __attribute__((always_inline)) {
    auto forgets = weights(forget, column), gains = weights(gain, column);
    auto gained = MESSAGE_GATE_VALUES;
    op.run(low, forgets, values);
    op.run(low, gains, gained);
    float2 squares = 0.0f;
#pragma unroll
    for (ushort q = 0; q < gate_quads(kColumns); ++q) {
      const ushort r = q & 1;
      const uint c = column + 16 * (q >> 1) + at.x;
      device const bfloat *state = states + ulong(row[r]) * p.hidden + c;
      const float4 message =
          message_gate_mix(coefficients[r], float4(*reinterpret_cast<device const bfloat4 *>(state)),
                           float4(*reinterpret_cast<device const bfloat4 *>(state + p.state_plane)));
      const float4 v = message_gated(
          gate_quad(values, q), gate_quad(gained, q),
          *reinterpret_cast<device const float4 *>(x + ulong(row[r]) * p.x_stride + p.inputs[g] * p.hidden + c), message);
      squares[r] += dot(v, v);
      gate_put(values, q, v);
    }
    squares = matmul_row_sum(squares);
#pragma unroll
    for (ushort r = 0; r < 2; ++r)
      if (at.x == 0) shared.squares[at.y + 8 * r][column / MESSAGE_GATE_PIECE_COLUMNS] = squares[r];
  });
#undef MESSAGE_GATE_VALUES
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto inverse_of = [&](uint r) __attribute__((always_inline)) {
    return message_gate_inverse(reinterpret_cast<threadgroup const float4 *>(shared.squares[r]), p.hidden);
  };
  const float2 inverse(inverse_of(at.y), inverse_of(at.y + 8));
  device const float *norm = message_gate_pick(g, norm0, norm1, norm2);
  device bfloat *output = message_gate_pick(g, output0, output1, output2) + ulong(first) * p.hidden;
  each([&](uint column, thread auto &values) __attribute__((always_inline)) {
#pragma unroll
    for (ushort q = 0; q < gate_quads(kColumns); ++q) {
      const ushort r = q & 1;
      const uint c = column + 16 * (q >> 1) + at.x;
      if (at.y + 8 * r < live)
        *reinterpret_cast<device bfloat4 *>(output + (at.y + 8 * r) * p.hidden + c) =
            bfloat4((gate_quad(values, q) * inverse[r]) * *reinterpret_cast<device const float4 *>(norm + c));
    }
  });
}
