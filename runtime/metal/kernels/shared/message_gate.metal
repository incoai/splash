#pragma clang fp reassociate(off)
// Contraction is spelled (fma): left to the compiler it differed between
// kernels of the same sums on Apple11, whose rows then differed by a last bit.
#pragma clang fp contract(off)
#include "metal/abi/KernelABI.h"
#include "metal/abi/MessageGate.h"
#include "metal/kernels/common/message_gate.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>

using namespace metal;

// The message gates (metal/abi/MessageGate.h) on simdgroup float 8x8 MMA, of
// F32 or BF16 weights (the _f32 and _bf16 instances): every weight on Apple9,
// F32 ones everywhere, and BF16 ones on Apple10 and Apple11 below the rows the
// accelerators' form takes them from (MessageGateCalibration::matrixFromRows,
// message_gate_matrix.metal). Operands are exact, bf16 values widened. A
// step's MMA j multiplies inputs 8 i + j over its index i, so that a lane's
// operands are whole runs of 8: lane (fm, fn) (sgmatrix::lane_map) reads a
// row's inputs [8 fn, 8 fn + 16) and a weights' row's [8 fm, 8 fm + 8), and
// holds row fm's columns fn and fn + 1 of the 8x8 destination. A tile is one
// fragment of 8 rows or two. What a lane holds of them across a barrier are
// named fields of functions always inlined, not arrays, which are memory that
// shader validation has been seen to lose.
#define GATE_INLINE __attribute__((always_inline)) inline
constant constexpr uint kDownThreads = 32 * (MESSAGE_GATE_RANK / 8);
// The inputs a step of the down projection multiplies, two steps a part, and a
// staged row of them, padded by 8 so that the rows of a fragment start in
// other banks.
constant constexpr uint kStep = 64, kPartSteps = MESSAGE_GATE_PART_INPUTS / kStep, kStageStride = kStep + 8;

// Eight consecutive values widened to fp32, as two quads.
struct GateEight {
  float4 low, high;
  GATE_INLINE float operator[](uint i) const thread { return i < 4 ? low[i] : high[i - 4]; }
};
template <typename Weight> GATE_INLINE GateEight gate_eight(device const Weight *values) {
  device const vec<Weight, 4> *quads = reinterpret_cast<device const vec<Weight, 4> *>(values);
  return {float4(quads[0]), float4(quads[1])};
}
GATE_INLINE GateEight gate_eight(threadgroup const bfloat *values) {
  threadgroup const bfloat4 *quads = reinterpret_cast<threadgroup const bfloat4 *>(values);
  return {float4(quads[0]), float4(quads[1])};
}

// What a tile keeps of each of its fragments, and `run(f, its)` for each that
// holds a live row.
template <class Each> struct GateFragments {
  Each first, second;
  template <class Run> GATE_INLINE void each(uint rows, uint live, Run run) thread {
    run(0u, first);
    if (rows > 8 && live > 8) run(1u, second);
  }
};

// The rank values of a tile of 16 rows of a gate: simdgroup s rank values
// [8 s, 8 s + 8) against the rows' normalized inputs, x's and then the
// message's, which the threads stage a step ahead in threadgroup memory, two
// steps' stages alternating. A part's even and odd MMAs accumulate apart; a
// split's parts are added in order and its sum goes to `sums`
// [split][gate][row][rank]. Grid: (gates, tiles, splits), the gates of a tile
// beside one another, which read its rows together.
struct GateSums {
  float2 even, odd, total;
};
template <typename Weight>
kernel void message_gate_down(device const float *x [[buffer(0)]], device const bfloat *states [[buffer(1)]],
                              device const MessageGateRow *rows [[buffer(2)]], device const Weight *down0 [[buffer(3)]],
                              device const Weight *down1 [[buffer(4)]], device const Weight *down2 [[buffer(5)]],
                              device float *sums [[buffer(6)]], constant MessageGateParams &p [[buffer(7)]],
                              uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = 16;
  static_assert(Rows * kStep / 8 <= kDownThreads, "a thread stages at most a run of 8 inputs a step");
  threadgroup bfloat stages[2][Rows * kStageStride];
  const uint g = group.x, first = group.y * Rows;
  if (g >= p.gates || first >= p.rows || group.z >= p.splits) return;
  const uint live = min(Rows, p.rows - first);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  // The thread's run of a step's inputs, where it has one: row tid / 8's from 8 (tid % 8).
  const bool stages_run = tid < Rows * kStep / 8;
  const uint r = tid / 8, k = 8 * (tid % 8), row = first + min(r, live - 1);
  const MessageGateScales scales = message_gate_scales(rows, row, p, g);
  device const float4 *own =
      reinterpret_cast<device const float4 *>(x + ulong(row) * p.x_stride + p.inputs[g] * p.hidden + k);
  device const bfloat4 *earlier = reinterpret_cast<device const bfloat4 *>(states + ulong(row) * p.hidden + k),
                       *later = earlier + p.state_plane / 4;
  const uint half_steps = p.hidden / kStep;
  const auto stage = [&](uint step) __attribute__((always_inline)) {
    if (!stages_run) return;
    threadgroup bfloat4 *out = reinterpret_cast<threadgroup bfloat4 *>(stages[step % 2] + r * kStageStride + k);
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
      const uint quad = (step < half_steps ? step : step - half_steps) * (kStep / 4) + i;
      out[i] = bfloat4(step < half_steps
                           ? own[quad] * scales.input
                           : message_gate_mix(scales.message, float4(earlier[quad]), float4(later[quad])));
    }
  };
  device const Weight *w0 = message_gate_pick(g, down0, down1, down2) + ulong(8 * sg + l.fn) * 2 * p.hidden + 8 * l.fm,
                      *w1 = w0 + 2 * p.hidden;
  GateFragments<GateSums> fragments{};
  const uint2 parts = message_gate_parts(p, group.z);
  const uint begin = parts.x * kPartSteps, end = parts.y * kPartSteps;
  stage(begin);
  GateEight next0 = gate_eight(w0 + begin * kStep), next1 = gate_eight(w1 + begin * kStep);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = begin; step < end; ++step) {
    const GateEight b0 = next0, b1 = next1;
    if (step + 1 < end) {
      next0 = gate_eight(w0 + (step + 1) * kStep);
      next1 = gate_eight(w1 + (step + 1) * kStep);
      stage(step + 1);
    }
    fragments.each(Rows, live, [&](uint f, thread GateSums &of) __attribute__((always_inline)) {
      threadgroup const bfloat *a = stages[step % 2] + (8 * f + l.fm) * kStageStride + 8 * l.fn;
      const GateEight low = gate_eight(a), high = gate_eight(a + 8);
#pragma unroll
      for (uint j = 0; j < 8; j += 2) {
        sgmatrix::mma_acc<float>(of.even, float2(low[j], high[j]), float2(b0[j], b1[j]));
        sgmatrix::mma_acc<float>(of.odd, float2(low[j + 1], high[j + 1]), float2(b0[j + 1], b1[j + 1]));
      }
      if (step % kPartSteps == kPartSteps - 1) {
        of.total += of.even + of.odd;
        of.even = of.odd = 0.0f;
      }
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  fragments.each(Rows, live, [&](uint f, thread GateSums &of) __attribute__((always_inline)) {
    if (8 * f + l.fm < live)
      *reinterpret_cast<device float2 *>(sums +
                                         (ulong(group.z * p.gates + g) * p.rows + first + 8 * f + l.fm) * MESSAGE_GATE_RANK +
                                         8 * sg + l.fn) = of.total;
  });
}

// A lane's row of a fragment: its place, its message's coefficients, where its
// 16 rank values lie, its sums of the forget and the gain projection, and the
// squares of its gated values of a piece of its columns. A row past the call's
// is its last. The rank values are read again for each product: held, they and
// a worker's values took more than a thread's registers.
struct GateRow {
  uint row;
  float2 coefficients;
  threadgroup const bfloat *ranks;
  float2 forgets, gains;
  float squares;
};
template <uint Rows>
GATE_INLINE GateFragments<GateRow> gate_rows(device const MessageGateRow *rows,
                                             threadgroup const MessageGateShared<Rows> &shared,
                                             constant MessageGateParams &p, uint g, uint first, uint live,
                                             sgmatrix::Lane l) {
  GateFragments<GateRow> fragments{};
  fragments.each(Rows, live, [&](uint f, thread GateRow &of) __attribute__((always_inline)) {
    const uint row = min(uint(8 * f + l.fm), live - 1);
    of.row = first + row;
    of.coefficients = message_gate_coefficients(rows, of.row, p, g);
    of.ranks = shared.ranks[row] + 8 * l.fn;
  });
  return fragments;
}

// The bindings of a gate the apply reads, and its block of 8 columns from
// `column` of each fragment: the forget and gain MMAs, and
// `value(f, its, gated)` of the lane's two gated values, whose squares the row
// adds up.
template <typename Weight> struct GateApply {
  device const float *x;
  device const bfloat *states;
  device const Weight *forget, *gain;
  uint x_stride, hidden, state_plane;
  template <class Value>
  GATE_INLINE void block(thread GateFragments<GateRow> &fragments, uint tile_rows, uint live, uint column,
                         sgmatrix::Lane l, Value value) const thread {
    const uint at = column + l.fn;
    const ulong weight = ulong(at) * MESSAGE_GATE_RANK + 8 * l.fm;
    device const Weight *projections[2] = {forget + weight, gain + weight};
    fragments.each(tile_rows, live, [&](uint, thread GateRow &of) __attribute__((always_inline)) {
      of.forgets = 0.0f;
      of.gains = 0.0f;
    });
    // The products of a row's rank values by the lane's weights of columns `at`
    // and at + 1, a projection after the other, four of the eight MMAs a part.
#pragma unroll
    for (uint part = 0; part < 4; ++part) {
      const uint from = part % 2 * 4;
      device const vec<Weight, 4> *w = reinterpret_cast<device const vec<Weight, 4> *>(projections[part / 2] + from);
      const float4 w0 = float4(w[0]), w1 = float4(w[MESSAGE_GATE_RANK / 4]);
      fragments.each(tile_rows, live, [&](uint, thread GateRow &of) __attribute__((always_inline)) {
        threadgroup const bfloat4 *ranks = reinterpret_cast<threadgroup const bfloat4 *>(of.ranks + from);
        const float4 low = float4(ranks[0]), high = float4(ranks[2]);
#pragma unroll
        for (uint j = 0; j < 4; ++j)
          sgmatrix::mma_acc<float>(part < 2 ? of.forgets : of.gains, float2(low[j], high[j]), float2(w0[j], w1[j]));
      });
    }
    fragments.each(tile_rows, live, [&](uint f, thread GateRow &of) __attribute__((always_inline)) {
      const float2 xv = *reinterpret_cast<device const float2 *>(x + ulong(of.row) * x_stride + at);
      device const bfloat *state = states + ulong(of.row) * hidden + at;
      const float2 message =
          message_gate_mix(of.coefficients, float2(*reinterpret_cast<device const bfloat2 *>(state)),
                           float2(*reinterpret_cast<device const bfloat2 *>(state + state_plane)));
      const float2 v = message_gated(of.forgets, of.gains, xv, message);
      of.squares += dot(v, v);
      value(f, of, v);
    });
  }
  // Each row's squares of piece `piece`, the four lanes' that share it, to
  // `to(row of the tile, piece)`, and from zero again.
  template <class To>
  GATE_INLINE void piece(thread GateFragments<GateRow> &fragments, uint tile_rows, uint live, uint piece,
                         sgmatrix::Lane l, To to) const thread {
    fragments.each(tile_rows, live, [&](uint f, thread GateRow &of) __attribute__((always_inline)) {
      float sum = of.squares;
      sum += simd_shuffle_xor(sum, 1);
      sum += simd_shuffle_xor(sum, 8);
      if (l.fn == 0) to(8 * f + l.fm, piece, sum);
      of.squares = 0.0f;
    });
  }
};
constant constexpr uint kPieceBlocks = MESSAGE_GATE_PIECE_COLUMNS / 8;

// The bindings both forms of the apply begin with.
#define MESSAGE_GATE_APPLY_BINDINGS                                                                                  \
  device const float *x [[buffer(0)]], device const bfloat *states [[buffer(1)]],                                    \
      device const MessageGateRow *rows [[buffer(2)]], device const float *sums [[buffer(3)]],                       \
      device const Weight *forget0 [[buffer(4)]], device const Weight *forget1 [[buffer(5)]],                        \
      device const Weight *forget2 [[buffer(6)]], device const Weight *gain0 [[buffer(7)]],                          \
      device const Weight *gain1 [[buffer(8)]], device const Weight *gain2 [[buffer(9)]],                            \
      device const float *norm0 [[buffer(10)]], device const float *norm1 [[buffer(11)]],                            \
      device const float *norm2 [[buffer(12)]], device bfloat *output0 [[buffer(13)]],                               \
      device bfloat *output1 [[buffer(14)]], device bfloat *output2 [[buffer(15)]]

// A tile of 16 rows of a gate in one threadgroup, a simdgroup
// MESSAGE_GATE_WORKER_COLUMNS columns, a block of 8 after another, whose gated
// values stay in registers across the barrier that gathers the rows' squares:
// a lane's two columns of each fragment a block, named fields. Grid: (gates,
// tiles).
static_assert(MESSAGE_GATE_WORKER_COLUMNS == 12 * 8, "a worker's blocks are GateValues' fields");
struct GateValues {
  float4 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3;
  template <class Block> GATE_INLINE void each(Block block) thread {
    block(0u, a0), block(1u, a1), block(2u, a2), block(3u, a3);
    block(4u, b0), block(5u, b1), block(6u, b2), block(7u, b3);
    block(8u, c0), block(9u, c1), block(10u, c2), block(11u, c3);
  }
};
template <typename Weight>
kernel void message_gate_apply(MESSAGE_GATE_APPLY_BINDINGS, constant MessageGateParams &p [[buffer(16)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint Rows = 16;
  threadgroup MessageGateShared<Rows> shared;
  const uint g = group.x, first = group.y * Rows, columns = sg * MESSAGE_GATE_WORKER_COLUMNS;
  if (g >= p.gates || first >= p.rows) return;
  const uint live = min(Rows, p.rows - first);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  message_gate_stage_ranks(sums, p, g, first, live, 32 * sg + lane, 32 * sgs, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GateFragments<GateRow> fragments = gate_rows<Rows>(rows, shared, p, g, first, live, l);
  const GateApply<Weight> gate{x + p.inputs[g] * p.hidden, states, message_gate_pick(g, forget0, forget1, forget2),
                               message_gate_pick(g, gain0, gain1, gain2), p.x_stride, p.hidden, p.state_plane};
  GateValues kept{};
  kept.each([&](uint block, thread float4 &values) __attribute__((always_inline)) {
    gate.block(fragments, Rows, live, columns + 8 * block, l,
               [&](uint f, thread const GateRow &, float2 v) __attribute__((always_inline)) {
                 if (f == 0) values.xy = v;
                 else values.zw = v;
               });
    if (block % kPieceBlocks == kPieceBlocks - 1)
      gate.piece(fragments, Rows, live, (columns + 8 * block) / MESSAGE_GATE_PIECE_COLUMNS, l,
                 [&](uint r, uint piece, float sum) __attribute__((always_inline)) { shared.squares[r][piece] = sum; });
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto inverse_of = [&](uint r) __attribute__((always_inline)) {
    return message_gate_inverse(reinterpret_cast<threadgroup const float4 *>(shared.squares[r]), p.hidden);
  };
  const float2 inverse(inverse_of(l.fm), inverse_of(8 + l.fm));
  device const float *norm = message_gate_pick(g, norm0, norm1, norm2);
  device bfloat *output = message_gate_pick(g, output0, output1, output2) + ulong(first) * p.hidden;
  kept.each([&](uint block, thread float4 &values) __attribute__((always_inline)) {
    const uint column = columns + 8 * block + l.fn;
    const float2 weight = *reinterpret_cast<device const float2 *>(norm + column);
    if (l.fm < live)
      *reinterpret_cast<device bfloat2 *>(output + l.fm * p.hidden + column) = bfloat2((values.xy * inverse.x) * weight);
    if (8 + l.fm < live)
      *reinterpret_cast<device bfloat2 *>(output + (8 + l.fm) * p.hidden + column) =
          bfloat2((values.zw * inverse.y) * weight);
  });
}

// A tile of 8 rows of a gate in p.slices threadgroups, a simdgroup a piece of
// columns: the gated values go to `gated` and the pieces' squares to
// `squares`, and the slice that arrives last (`counters`, zero before and
// after) writes the rows. Few rows read as many bytes of weights as
// a whole tile's, which a threadgroup of few simdgroups would wait on block
// after block. Grid: (gates, tiles, slices).
template <typename Weight>
kernel void message_gate_apply_split(
    MESSAGE_GATE_APPLY_BINDINGS, device coherent(device) float *gated [[buffer(16)]],
    device coherent(device) float *squares [[buffer(17)]], device atomic_uint *counters [[buffer(18)]],
    constant MessageGateParams &p [[buffer(19)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint Rows = 8;
  threadgroup MessageGateShared<Rows> shared;
  const uint g = group.x, first = group.y * Rows, piece = group.z * sgs + sg;
  if (g >= p.gates || first >= p.rows || group.z >= p.slices) return;
  const uint live = min(Rows, p.rows - first);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const MessageGateTile tile = message_gate_tile(p, g, group.y, Rows);
  message_gate_stage_ranks(sums, p, g, first, live, 32 * sg + lane, 32 * sgs, shared);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GateFragments<GateRow> fragments = gate_rows<Rows>(rows, shared, p, g, first, live, l);
  const GateApply<Weight> gate{x + p.inputs[g] * p.hidden, states, message_gate_pick(g, forget0, forget1, forget2),
                               message_gate_pick(g, gain0, gain1, gain2), p.x_stride, p.hidden, p.state_plane};
#pragma unroll
  for (uint block = 0; block < kPieceBlocks; ++block) {
    const uint column = piece * MESSAGE_GATE_PIECE_COLUMNS + 8 * block;
    gate.block(fragments, Rows, live, column, l,
               [&](uint, thread const GateRow &, float2 v) __attribute__((always_inline)) {
                 *reinterpret_cast<device coherent(device) float2 *>(gated + tile.values + l.fm * p.hidden + column + l.fn) = v;
               });
  }
  gate.piece(fragments, Rows, live, piece, l, [&](uint r, uint of, float sum) __attribute__((always_inline)) {
    squares[tile.squares + r * MESSAGE_GATE_MAXIMUM_PIECES + of] = sum;
  });
  message_gate_finish(gated + tile.values, squares + tile.squares, counters + tile.index,
                      message_gate_pick(g, norm0, norm1, norm2),
                      message_gate_pick(g, output0, output1, output2) + ulong(first) * p.hidden, p, live, 32 * sg + lane,
                      32 * sgs, shared);
}
#undef MESSAGE_GATE_APPLY_BINDINGS

// The instances: F32 weights (_f32) and BF16 (_bf16), as a GGUF stores the
// gates' projections.
#define MESSAGE_GATE_DOWN_INSTANCE(Weight, suffix)                                                               \
  template [[host_name("message_gate_down" suffix "_m16")]] kernel void message_gate_down<Weight>(                 \
      device const float *, device const bfloat *, device const MessageGateRow *, device const Weight *,           \
      device const Weight *, device const Weight *, device float *, constant MessageGateParams &, uint3, uint, uint, \
      uint);
#define MESSAGE_GATE_APPLY_ARGUMENTS(Weight)                                                                     \
  device const float *, device const bfloat *, device const MessageGateRow *, device const float *,                \
      device const Weight *, device const Weight *, device const Weight *, device const Weight *,                  \
      device const Weight *, device const Weight *, device const float *, device const float *, device const float *, \
      device bfloat *, device bfloat *, device bfloat *
#define MESSAGE_GATE_APPLY_INSTANCES(Weight, suffix)                                                             \
  template [[host_name("message_gate_apply" suffix "_m16")]] kernel void message_gate_apply<Weight>(               \
      MESSAGE_GATE_APPLY_ARGUMENTS(Weight), constant MessageGateParams &, uint3, uint, uint, uint);                \
  template [[host_name("message_gate_apply" suffix "_m8_split")]] kernel void message_gate_apply_split<Weight>(    \
      MESSAGE_GATE_APPLY_ARGUMENTS(Weight), device coherent(device) float *, device coherent(device) float *,      \
      device atomic_uint *, constant MessageGateParams &, uint3, uint, uint, uint);
#define MESSAGE_GATE_INSTANCES(Weight, suffix)                                                                   \
  MESSAGE_GATE_DOWN_INSTANCE(Weight, suffix)                                                                       \
  MESSAGE_GATE_APPLY_INSTANCES(Weight, suffix)
MESSAGE_GATE_INSTANCES(float, "_f32")
MESSAGE_GATE_INSTANCES(bfloat, "_bf16")
#undef MESSAGE_GATE_INSTANCES
#undef MESSAGE_GATE_APPLY_INSTANCES
#undef MESSAGE_GATE_APPLY_ARGUMENTS
#undef MESSAGE_GATE_DOWN_INSTANCE
#undef GATE_INLINE
