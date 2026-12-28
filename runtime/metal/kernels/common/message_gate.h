#pragma once

#include "metal/abi/MessageGate.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>

// Shared by both forms of the message gates (metal/abi/MessageGate.h).

template <typename T> inline T message_gate_pick(uint g, T first, T second, T third) {
  return g == 0 ? first : g == 1 ? second : third;
}

// The input parts [x, y) that split `split` of a down projection takes.
inline uint2 message_gate_parts(constant MessageGateParams &p, uint split) {
  const uint parts = 2 * p.hidden / MESSAGE_GATE_PART_INPUTS;
  return uint2(split * parts, (split + 1) * parts) / p.splits;
}

// x's inverse RMS, and the message's coefficients times its own.
struct MessageGateScales {
  float input;
  float2 message;
};
inline MessageGateScales message_gate_scales(device const MessageGateRow *rows, uint row,
                                             constant MessageGateParams &p, uint g) {
  device const MessageGateRow &of = rows[row];
  const uint m = p.messages[g];
  return {of.input_inverse[p.inputs[g]], float2(of.coefficients[m][0], of.coefficients[m][1]) * of.message_inverse[m]};
}
template <typename Values> inline Values message_gate_mix(float2 by, Values earlier, Values later) {
  return fma(by.x, earlier, by.y * later);
}
inline float2 message_gate_coefficients(device const MessageGateRow *rows, uint row, constant MessageGateParams &p,
                                        uint g) {
  return float2(rows[row].coefficients[p.messages[g]][0], rows[row].coefficients[p.messages[g]][1]);
}

// (1 - tanh(forget)) x + tanh(gain) m as 2 / a and 1 - 2 / b, a = 1 + exp(2 forget),
// b = 1 + exp(2 gain), without cancellation; both are at their fp32 limits past +-20.
template <typename Values> inline Values message_gated(Values forget, Values gain, Values x, Values m) {
  const Values a = 1.0f + exp(clamp(2.0f * forget, -40.0f, 40.0f)), b = 1.0f + exp(clamp(2.0f * gain, -40.0f, 40.0f));
  const Values twice = 2.0f / (a * b);
  return fma(twice * b, x, fma(-twice, a, 1.0f) * m);
}

// A row's first slot of squares then takes its inverse RMS.
template <uint Rows> struct MessageGateShared {
  alignas(16) bfloat ranks[Rows][MESSAGE_GATE_RANK];
  alignas(16) float squares[Rows][MESSAGE_GATE_MAXIMUM_PIECES];
  uint arrival;
};

// Sums the splits in split order; the caller's barrier must follow. Loads are issued in batches.
template <uint Rows>
__attribute__((always_inline)) inline void message_gate_stage_ranks(device const float *sums,
                                                                    constant MessageGateParams &p, uint g, uint first,
                                                                    uint live, uint tid, uint threads,
                                                                    threadgroup MessageGateShared<Rows> &shared) {
  constexpr uint Quads = MESSAGE_GATE_RANK / 4, Batch = 6;
  for (uint i = tid; i < live * Quads; i += threads) {
    const uint row = i / Quads, quad = i % Quads;
    const auto of = [&](uint split) __attribute__((always_inline)) {
      return split < p.splits
                 ? reinterpret_cast<device const float4 *>(
                       sums + (ulong(split * p.gates + g) * p.rows + first + row) * MESSAGE_GATE_RANK)[quad]
                 : float4(0.0f);
    };
    float4 sum = 0.0f;
    for (uint from = 0; from < p.splits; from += Batch) {
      const float4 a = of(from), b = of(from + 1), c = of(from + 2), d = of(from + 3), e = of(from + 4),
                   f = of(from + 5);
      sum = ((((((sum + a) + b) + c) + d) + e) + f);
    }
    reinterpret_cast<threadgroup bfloat4 *>(shared.ranks[row])[quad] = bfloat4(sum);
  }
}

// Adds every fourth piece in column order, then the four sums.
template <class Quads> inline float message_gate_inverse(Quads squares, uint hidden) {
  static_assert(MESSAGE_GATE_ROW_COLUMNS % (4 * MESSAGE_GATE_PIECE_COLUMNS) == 0, "a row's pieces are whole float4s");
  float4 total = 0.0f;
  for (uint i = 0; i < hidden / (4 * MESSAGE_GATE_PIECE_COLUMNS); ++i) total += float4(squares[i]);
  return rsqrt(fma(((total.x + total.y) + total.z) + total.w, 1.0f / hidden, kRmsEpsilon));
}

// Offsets of a tile's values, squares and counter.
struct MessageGateTile {
  ulong values;
  uint squares;
  uint index;
};
inline MessageGateTile message_gate_tile(constant MessageGateParams &p, uint g, uint tile, uint tile_rows) {
  const uint batch = min(p.rows - p.row_offset, MESSAGE_GATE_SLICED_ROWS);
  const uint index = g * ((batch + tile_rows - 1) / tile_rows) + tile;
  return {ulong(index) * tile_rows * p.hidden, index * tile_rows * MESSAGE_GATE_MAXIMUM_PIECES, index};
}

// The slice that arrives last writes the tile's rows through the weighted RMS norm.
template <uint Rows>
__attribute__((always_inline)) inline void message_gate_finish(
    device coherent(device) float *values, device coherent(device) float *squares, device atomic_uint *counter,
    device const float *norm, device bfloat *output, constant MessageGateParams &p, uint live, uint tid, uint threads,
    threadgroup MessageGateShared<Rows> &shared) {
  if (!split_arrive_last(counter, p.slices, tid, &shared.arrival)) return;
  for (uint r = tid; r < live; r += threads)
    shared.squares[r][0] = message_gate_inverse(
        reinterpret_cast<device coherent(device) float4 *>(squares + r * MESSAGE_GATE_MAXIMUM_PIECES), p.hidden);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint quads = p.hidden / 4;
  for (uint i = tid; i < live * quads; i += threads) {
    const float4 value = *reinterpret_cast<device coherent(device) float4 *>(values + 4 * i);
    reinterpret_cast<device bfloat4 *>(output)[i] =
        bfloat4((value * shared.squares[i / quads][0]) * *reinterpret_cast<device const float4 *>(norm + 4 * (i % quads)));
  }
  split_release(counter, tid);
}
