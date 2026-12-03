#include "metal/abi/KernelABI.h"

// The code bridge of a DSpine draft (ops::DraftBridge, metal/abi/DraftBridge.h)
// over `lanes` lanes of SPLASH_DRAFT_QUERY_ROWS block rows, the anchor's row
// first in each lane. Each kernel rounds where the release's reference rounds:
// its rows' values to bf16, its sums in fp32.

constant constexpr uint kBridgeThreads = 256;

// The sum of every thread's `value` in a group of kBridgeThreads threads.
inline float bridge_group_sum(float value, threadgroup float *partials, uint lane, uint simd_group) {
  value = simd_sum(value);
  if (lane == 0)
    partials[simd_group] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < kBridgeThreads / 32; ++i)
    total += partials[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

// One group a row: the row's RMS r of its raw values f (no less than the
// smallest normal float), and its values f / (r + epsilon) in bf16, which the
// bridge's read projects into the row's code.
kernel void draft_bridge_read(device const bfloat *raw [[buffer(0)]],
                              device bfloat *normalized [[buffer(1)]],
                              device float *rms [[buffer(2)]],
                              constant DraftBridgeParams &params [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[kBridgeThreads / 32];
  const uint hidden = params.hidden;
  device const bfloat *values = raw + ulong(row) * hidden;
  float squares = 0.0f;
  for (uint i = thread_index; i < hidden; i += kBridgeThreads) {
    const float value = float(values[i]);
    squares += value * value;
  }
  const float sum = bridge_group_sum(squares, partials, lane, simd_group);
  const float r = sqrt(max(sum / float(hidden), FLT_MIN));
  const float scale = 1.0f / (r + float(SPLASH_DRAFT_BRIDGE_EPSILON));
  for (uint i = thread_index; i < hidden; i += kBridgeThreads)
    normalized[ulong(row) * hidden + i] = bfloat(float(values[i]) * scale);
  if (thread_index == 0)
    rms[row] = r;
}

// One group a row: its code, sqrt(code size) times its projection over the
// projection's L2 norm (plus epsilon); an anchor row's code is instead
// sqrt(code size) times its anchor token's codebook row. In place.
kernel void draft_bridge_codes(device bfloat *codes [[buffer(0)]],
                               device const bfloat *codebook [[buffer(1)]],
                               constant DraftBridgeParams &params [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint thread_index [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Code = SPLASH_DRAFT_BRIDGE_CODE;
  threadgroup float partials[kBridgeThreads / 32];
  const float root = sqrt(float(Code));
  device bfloat *code = codes + ulong(row) * Code;
  if (row % SPLASH_DRAFT_QUERY_ROWS == 0) {
    device const bfloat *anchor = codebook + ulong(params.anchor[row / SPLASH_DRAFT_QUERY_ROWS]) * Code;
    for (uint i = thread_index; i < Code; i += kBridgeThreads)
      code[i] = bfloat(root * float(anchor[i]));
    return;
  }
  float squares = 0.0f;
  for (uint i = thread_index; i < Code; i += kBridgeThreads) {
    const float value = float(code[i]);
    squares += value * value;
  }
  const float norm = sqrt(bridge_group_sum(squares, partials, lane, simd_group));
  const float scale = root / (norm + float(SPLASH_DRAFT_BRIDGE_EPSILON));
  for (uint i = thread_index; i < Code; i += kBridgeThreads)
    code[i] = bfloat(float(code[i]) * scale);
}

// One group a row: its message from its predecessor, whose packed code holds
// [q; p; v] (each SPLASH_DRAFT_BRIDGE_RANK wide): sigmoid(q of the row + p of
// its predecessor + the gate's bias) times v of its predecessor. An anchor
// row has no predecessor and takes none.
kernel void draft_bridge_message(device const bfloat *packed [[buffer(0)]],
                                 device const bfloat *gate_bias [[buffer(1)]],
                                 device bfloat *message [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint Rank = SPLASH_DRAFT_BRIDGE_RANK;
  device bfloat *out = message + ulong(row) * Rank;
  if (row % SPLASH_DRAFT_QUERY_ROWS == 0) {
    for (uint i = thread_index; i < Rank; i += kBridgeThreads)
      out[i] = bfloat(0.0f);
    return;
  }
  device const bfloat *own = packed + ulong(row) * 3 * Rank;
  device const bfloat *before = packed + ulong(row - 1) * 3 * Rank;
  for (uint i = thread_index; i < Rank; i += kBridgeThreads) {
    const float gate = 1.0f / (1.0f + exp(-(float(own[i]) + float(before[Rank + i]) + float(gate_bias[i]))));
    out[i] = bfloat(gate * float(before[2 * Rank + i]));
  }
}

// One thread a value: a row's output, its raw value plus its RMS times its
// written value; an anchor row's is its raw value.
kernel void draft_bridge_write(device const bfloat *raw [[buffer(0)]],
                               device const bfloat *written [[buffer(1)]],
                               device const float *rms [[buffer(2)]],
                               device bfloat *output [[buffer(3)]],
                               constant DraftBridgeParams &params [[buffer(4)]],
                               uint element [[thread_position_in_grid]]) {
  const uint hidden = params.hidden;
  if (element >= params.lanes * SPLASH_DRAFT_QUERY_ROWS * hidden)
    return;
  const uint row = element / hidden;
  output[element] = row % SPLASH_DRAFT_QUERY_ROWS == 0
                        ? raw[element]
                        : bfloat(float(raw[element]) + rms[row] * float(written[element]));
}

// One thread a value: the last write's columns, one a row, times the final
// norm's weight (DraftSenderTableParams), in place, for the head to project.
kernel void draft_sender_table_rows(device bfloat *rows [[buffer(0)]],
                                    device const bfloat *weight [[buffer(1)]],
                                    constant DraftSenderTableParams &params [[buffer(2)]],
                                    uint element [[thread_position_in_grid]]) {
  if (element >= params.rows * params.hidden)
    return;
  rows[element] = bfloat(float(rows[element]) * float(weight[element % params.hidden]));
}

// One thread a value: the head's outputs of `rows` table rows from `first`,
// [rows][vocabulary], into the sender table, [vocabulary][rank].
kernel void draft_sender_table_store(device const bfloat *outputs [[buffer(0)]],
                                     device bfloat *table [[buffer(1)]],
                                     constant DraftSenderTableParams &params [[buffer(2)]],
                                     uint element [[thread_position_in_grid]]) {
  if (element >= params.rows * params.vocabulary)
    return;
  const uint token = element / params.rows, row = element % params.rows;
  table[ulong(token) * SPLASH_DRAFT_BRIDGE_RANK + params.first + row] =
      outputs[ulong(row) * params.vocabulary + token];
}
