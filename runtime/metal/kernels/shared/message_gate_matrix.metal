#pragma clang fp reassociate(off)
// Contraction is spelled (fma): left to the compiler it differed between
// kernels of the same sums on Apple11, whose rows then differed by a last bit.
#pragma clang fp contract(off)
#include "metal/abi/KernelABI.h"
#include "metal/abi/MessageGate.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/message_gate.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// The message gates (metal/abi/MessageGate.h) of BF16 weights on the neural
// accelerators (Apple10, Apple11): every operand of their products is bf16 as
// the source rounds it, and the accelerator adds the exact products in fp32.
// A simdgroup's products are matmul2d(16, 32, 64), 16 rows, a tile's, whose
// operands lie in its lanes as MatmulLaneQuads has them (matmul_lanes.h): a
// left operand's quad 2 t + r is row y + 8 r, inputs 16 t + x to 16 t + x + 3,
// a destination's quad 2 h + r row y + 8 r, columns 16 h + x to 16 h + x + 3
// (convolution-mix-kernels checks both). Wider and deeper products took
// longer on a 12-core M6, and their operands lie otherwise.
constant constexpr uint kRows = 16;
constant constexpr ushort kRank = MESSAGE_GATE_RANK, kInputs = 64, kColumns = 32;
static_assert(kRank == kInputs, "both passes run one shape");
constant constexpr auto kGateProduct = matmul2d_descriptor(kRows, kColumns, kInputs, false, true, false,
                                                           matmul2d_descriptor::mode::multiply);
constant constexpr auto kGateSums = matmul2d_descriptor(kRows, kColumns, kInputs, false, true, false,
                                                        matmul2d_descriptor::mode::multiply_accumulate);
// A lane's quads of an operand or a destination of `width` values a row.
constexpr ushort gate_quads(ushort width) { return width / 8; }

template <class Tensor> inline float4 gate_quad(thread Tensor &tensor, ushort quad) {
  return float4(tensor[4 * quad], tensor[4 * quad + 1], tensor[4 * quad + 2], tensor[4 * quad + 3]);
}
template <class Tensor, class Values> inline void gate_put(thread Tensor &tensor, ushort quad, Values values) {
#pragma unroll
  for (ushort i = 0; i < 4; ++i) tensor[4 * quad + i] = values[i];
}
// The lane's two rows of a tile from `first`, the last live one's past them.
inline uint2 gate_rows_of(uint first, uint live, uint y) { return first + min(uint2(y, y + 8), live - 1); }

// The rank values of a tile of 16 rows of a gate, a worker a simdgroup, which
// meets no other: each lane normalizes the inputs its elements of the left
// operand hold where it reads them, x's and then the message's, so that
// nothing is staged and no barrier waits. A split's products are added in
// order and their sum goes to `sums` [split][gate][row][rank]. Work: the gates of a
// tile beside one another, which read its rows together, then tiles, then
// splits, over any simdgroups a threadgroup.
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
  // The weights of 32 rank values from `rank`, a row of 2 hidden each.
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
  // The inputs [begin, end) of a row, `value(r, column)` the lane's quad of
  // them of its row r: x's and the message's apart, so that a thread holds
  // the addresses and scales of one alone.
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

// A tile of 16 rows of a gate in one threadgroup, a worker a simdgroup of
// MESSAGE_GATE_WORKER_COLUMNS columns: the rows' rank values
// (message_gate_stage_ranks) into its left operand, then three pieces of 32
// columns, each its forget and gain products, the gated values and their
// squares. The values stay in the forget products' own tensors,
// named and not an array, across the barrier that gathers the rows' squares.
// Rows past the call's read its last and store nothing. Grid: (gates, tiles).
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
  // The rank values where they lie, the rows past the call's whatever they
  // hold, whose outputs go nowhere.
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
  // Each piece of 32 columns, by its first.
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
    // The four lanes that share rows y and y + 8.
    squares += simd_shuffle_xor(squares, 1);
    squares += simd_shuffle_xor(squares, 8);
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
