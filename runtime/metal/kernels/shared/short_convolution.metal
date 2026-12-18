#include "metal/abi/KernelABI.h"
#include "metal/abi/ShortConvolution.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/short_convolution_row.h"
#include "metal/kernels/common/verify_tree.h"

#include <metal_stdlib>

using namespace metal;

// The short convolution (metal/abi/ShortConvolution.h): a threadgroup a tile
// of rows of a sequence, a thread a quad of its channels, row after row.
constant constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
constant constexpr uint kCaptures = SHORT_CONVOLUTION_CAPTURES;

// The buffers of a dispatch's captures.
struct ShortConvolutionCaptured {
  device bfloat *state[kCaptures];
};

// The convolution over each of a command's sequences' rows (a prompt
// chunk's sequences, or a verify step's lanes), threadgroup (tile, channel
// group, sequence) of sequence s's rows its entry of the command's layout:
// tap k of channel c reads the input k rows back (`input` its channel 0 of the
// command's first row, rows p.input_stride values apart), before the
// sequence's first row from its state (its channels from `state_column`, the
// tape's too). The sum of the taps' products and the row's input, over the
// divisor, is rounded to bf16 and written as the output asks: Out bf16
// (SHORT_CONVOLUTION_OUTPUT_PLAIN, or ROUNDED_SUM of an fp32 residual) or fp32
// (SUM of a bf16 residual or none); Residual is the other type. A prompt's
// rows are a chain, whose inputs a thread reads once and passes down its
// tile; the tile that holds a sequence's last row writes its state after its
// rows (write_state), and one that holds the last of a capture's rows the
// capture's. A verify block's rows (p.tree, a row's place in `tree`) count
// back along their paths and copy their input into the tape, which the commit
// reads; a prompt's bind another buffer for the tree and the tape, which they
// do not touch. A sequence whose rows run past the command's writes nothing.
// `lanes` holds each sequence's state before its rows, then with write_state
// its state after them.
template <class Out, class Residual>
inline void short_convolution_tile(device const bfloat *input, uint state_column, constant ulong *lanes,
                                   device const float *taps, device const bfloat *dynamic_taps,
                                   device const Residual *residual, device Out *output,
                                   device const SplashLaneRows *layout, device const SplashTreeRow *tree,
                                   device bfloat *tape, ShortConvolutionCaptured captured,
                                   constant ShortConvolutionParams &p, uint tile, uint s, uint quad) {
  const uint c = 4 * quad, begin = tile * p.tile_rows;
  if (c >= p.channels || s >= p.sequences) return;
  const SplashLaneRows rows = layout[s];
  if (begin >= rows.rows || ulong(rows.first) + rows.rows > p.rows) return;
  const uint end = min(begin + p.tile_rows, rows.rows);
  const uint sets = 1 + p.write_state;
  const ulong column = state_column + c;
  device const bfloat *sequence = input + ulong(rows.first) * p.input_stride + c;
  device const bfloat *state = splash_lane_buffer<const bfloat>(lanes, s, sets, 0) + column;
  // Row t of the sequence, or before its first of its state.
  const auto at = [&](int t) __attribute__((always_inline)) {
    return *reinterpret_cast<device const bfloat4 *>(t >= 0 ? sequence + ulong(t) * p.input_stride
                                                            : state + ulong(kStateRows + t) * p.state_stride);
  };
  if (!p.captures_only) {
    const ShortConvolutionTaps weights(taps, c);
    // Every channel of a dynamic head shares the row's taps of the head.
    device const bfloat *dynamic = dynamic_taps + (p.heads ? c / (p.channels / p.heads) : 0u) * SHORT_CONVOLUTION_TAPS;
    bfloat4 back1 = 0.0bf, back2 = 0.0bf, back3 = 0.0bf;
    if (!p.tree) {
      back3 = at(int(begin) - 3);
      back2 = at(int(begin) - 2);
      back1 = at(int(begin) - 1);
    }
    for (uint row = begin; row < end; ++row) {
      const uint packed = rows.first + row;
      const bfloat4 own = at(int(row));
      if (p.tree) {
        const uint path = tree[packed].ancestors;
        const int depth = int(tree[packed].depth);
        const auto along = [&](int k) __attribute__((always_inline)) {
          return at(depth >= k ? int(splash_path_row(path, uint(depth - k))) : depth - k);
        };
        back1 = along(1);
        back2 = along(2);
        back3 = along(3);
      }
      const float4 row_taps =
          p.heads ? float4(*reinterpret_cast<device const bfloat4 *>(dynamic + ulong(packed) * p.dynamic_stride))
                  : float4(0.0f);
      const float4 y = short_convolution_quad(weights, row_taps, own, back1, back2, back3, p.divisor);
      const ulong i = ulong(packed) * p.channels + c;
      const float4 before =
          p.residual ? float4(*reinterpret_cast<device const vec<Residual, 4> *>(residual + i)) : float4(0.0f);
      *reinterpret_cast<device vec<Out, 4> *>(output + i) = vec<Out, 4>(before + y);
      if (p.tree)
        *reinterpret_cast<device bfloat4 *>(tape + ulong(packed) * p.state_stride + column) = own;
      back3 = back2;
      back2 = back1;
      back1 = own;
    }
  }
  // The state after the sequence's first `count` rows, oldest first.
  const auto write = [&](device bfloat *to, uint count) __attribute__((always_inline)) {
#pragma unroll
    for (int j = 0; j < kStateRows; ++j)
      *reinterpret_cast<device bfloat4 *>(to + ulong(j) * p.state_stride + column) = at(int(count) - kStateRows + j);
  };
  if (p.write_state && !p.captures_only && end == rows.rows)
    write(splash_lane_buffer<bfloat>(lanes, s, sets, 1), end);
#pragma unroll
  for (uint q = 0; q < kCaptures; ++q)
    if (q < p.captures && p.capture_sequences[q] == s && p.capture_rows[q] > begin && p.capture_rows[q] <= end)
      write(captured.state[q], p.capture_rows[q]);
}

#define SHORT_CONVOLUTION(Name, Out, Residual)                                                                 \
  kernel void Name(device const bfloat *input [[buffer(0)]], device const float *taps [[buffer(1)]],           \
                   device const bfloat *dynamic_taps [[buffer(2)]],                                            \
                   device const Residual *residual [[buffer(3)]], device Out *output [[buffer(4)]],            \
                   device const SplashLaneRows *layout [[buffer(5)]],                                          \
                   device const SplashTreeRow *tree [[buffer(6)]], device bfloat *tape [[buffer(7)]],          \
                   device bfloat *capture0 [[buffer(8)]], device bfloat *capture1 [[buffer(9)]],               \
                   device bfloat *capture2 [[buffer(10)]], device bfloat *capture3 [[buffer(11)]],             \
                   constant ShortConvolutionParams &p [[buffer(12)]], constant ulong *lanes [[buffer(13)]],    \
                   uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                   uint3 threads [[threads_per_threadgroup]]) {                                                \
    const ShortConvolutionCaptured captured{{capture0, capture1, capture2, capture3}};                        \
    short_convolution_tile(input + p.input_column, p.state_column, lanes, taps, dynamic_taps, residual, output, \
                           layout, tree, tape, captured, p, group.x, group.z, group.y * threads.x + tid);      \
  }
static_assert(SHORT_CONVOLUTION_CAPTURES == 4, "the kernels bind four captures");
SHORT_CONVOLUTION(short_convolution, bfloat, float)
SHORT_CONVOLUTION(short_convolution_sum, float, bfloat)
#undef SHORT_CONVOLUTION

// Two convolutions of one shape in one dispatch, plain, a prompt chunk's or a
// verify step's keys and values (ops::ShortConvolution::addConvolutionPair):
// grid (tile, channel group, sequence), the first convolution's channel
// groups, then the second's, each a threadgroup of short_convolution's over
// its own input (from column input_column of input0's rows, pair_input_column
// of input1's), taps, dynamic taps and output and its own state and tape
// columns (state_column, pair_state_column), so each writes the bits of its
// own dispatch.
kernel void short_convolution_pair(
    device const bfloat *input0 [[buffer(0)]], device const bfloat *input1 [[buffer(1)]],
    device const float *taps0 [[buffer(2)]], device const float *taps1 [[buffer(3)]],
    device const bfloat *dynamic_taps0 [[buffer(4)]], device const bfloat *dynamic_taps1 [[buffer(5)]],
    device bfloat *output0 [[buffer(6)]], device bfloat *output1 [[buffer(7)]],
    device const SplashLaneRows *layout [[buffer(8)]], device const SplashTreeRow *tree [[buffer(9)]],
    device bfloat *tape [[buffer(10)]], device bfloat *capture0 [[buffer(11)]], device bfloat *capture1 [[buffer(12)]],
    device bfloat *capture2 [[buffer(13)]], device bfloat *capture3 [[buffer(14)]],
    constant ShortConvolutionParams &p [[buffer(15)]], constant ulong *lanes [[buffer(16)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint3 threads [[threads_per_threadgroup]]) {
  const uint groups = grid.y / 2;
  const bool second = group.y >= groups;
  device const float *taps = second ? taps1 : taps0;
  // Plain: no residual, whose slot is the taps, which it never reads.
  const ShortConvolutionCaptured captured{{capture0, capture1, capture2, capture3}};
  short_convolution_tile(second ? input1 + p.pair_input_column : input0 + p.input_column,
                         second ? p.pair_state_column : p.state_column, lanes, taps,
                         second ? dynamic_taps1 : dynamic_taps0, taps, second ? output1 : output0, layout, tree, tape,
                         captured, p, group.x, group.z, (second ? group.y - groups : group.y) * threads.x + tid);
}

// The state after each lane's accepted path of its verify block, a row mask
// the GPU wrote (acceptance's retained rows, paths[l]), of every column of
// the lanes' state matrices (p.channels of them, whole runs of
// SHORT_CONVOLUTION_COMMIT_COLUMNS, rows of p.state_stride): its rows on the
// path, which the step's convolutions copied into the tape, then the state
// before; threadgroup (j, y, lane) writes state row j's columns, a run a
// thread. A fold (p.captures) takes the path's first p.capture_rows[0] rows
// alone, the state the commit writes where the lane retained exactly those,
// and a path of fewer leaves its state after as it was. A lane whose rows run
// past the step's writes nothing. `lanes` holds each lane's state before the
// step, then its state after it.
kernel void short_convolution_commit(device const bfloat *tape [[buffer(0)]],
                                     device const uint *paths [[buffer(1)]],
                                     device const SplashLaneRows *layout [[buffer(2)]],
                                     constant ShortConvolutionParams &p [[buffer(3)]],
                                     constant ulong *lanes [[buffer(4)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint3 threads [[threads_per_threadgroup]]) {
  static_assert(SHORT_CONVOLUTION_COMMIT_COLUMNS * sizeof(bfloat) == sizeof(uint4), "a run is a word of the copy");
  const uint lane = group.z, j = group.x;
  const ulong c = (ulong(group.y) * threads.x + tid) * SHORT_CONVOLUTION_COMMIT_COLUMNS;
  if (lane >= p.sequences || c >= p.channels || j >= uint(kStateRows)) return;
  const SplashLaneRows rows = layout[lane];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const uint path = paths[lane], retained = popcount(path);
  const uint taken = p.captures ? p.capture_rows[0] : retained;
  if (taken > retained) return;
  const int source = int(taken) - kStateRows + int(j);
  device const bfloat *from = source < 0 ? splash_lane_buffer<const bfloat>(lanes, lane, 2, 0) +
                                               ulong(kStateRows + source) * p.state_stride
                                         : tape + ulong(rows.first + splash_path_row(path, uint(source))) * p.state_stride;
  device bfloat *to = splash_lane_buffer<bfloat>(lanes, lane, 2, 1) + ulong(j) * p.state_stride;
  *reinterpret_cast<device uint4 *>(to + c) = *reinterpret_cast<device const uint4 *>(from + c);
}
