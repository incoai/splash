// Hy4-flash's DFly2 block drafter (model/Hy4Target.cpp addDfly): the block's
// tokens and positions, its input with the MTP fusion, its key lists over a
// target layer's kept indexer picks and its own latents, the picks a verify
// keeps, the hidden correction's residual, and DFly2.1's logit correction.
#include "metal/abi/Hy4Forward.h"

#include <metal_stdlib>
using namespace metal;

// Row r of the block: slot r / lanes of lane r % lanes, the anchor at slot 0,
// a mask token after it, at the lane's position + slot.
kernel void hy4_dfly_block(device const uint *anchors [[buffer(0)]], device uint *tokens [[buffer(1)]],
                           device uint *positions [[buffer(2)]], constant Hy4DflyParams &p [[buffer(3)]],
                           uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  const uint slot = row / p.lanes, lane = row % p.lanes;
  tokens[row] = slot ? p.mask_token : anchors[lane];
  positions[row] = p.positions[lane] + slot;
}

// x = embed(slot), and each of the first p.fusion_slots slots adds its gate
// (row slot of `gate`) times its lane's fused anchor.
kernel void hy4_dfly_fuse(device const bfloat *embedding [[buffer(0)]], device const bfloat *fused [[buffer(1)]],
                          device const float *gate [[buffer(2)]], device float *x [[buffer(3)]],
                          constant Hy4DflyParams &p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint column = at.x, row = at.y;
  if (column >= p.width || row >= p.rows) return;
  const ulong i = ulong(row) * p.width + column;
  const uint slot = row / p.lanes, lane = row % p.lanes;
  float value = float(embedding[i]);
  if (slot < p.fusion_slots)
    value += gate[ulong(slot) * p.width + column] * float(fused[ulong(lane) * p.width + column]);
  x[i] = value;
}

// A step's key lists of one layer kept at a fixed stride (top_k), each key's
// position alone: the step's lane bits name its lanes, not the draft's.
kernel void hy4_dfly_step_keys(device const uint *keys [[buffer(0)]], device const uint *counts [[buffer(1)]],
                               device uint *kept [[buffer(2)]], device uint *keptCounts [[buffer(3)]],
                               constant Hy4DflyParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint count = min(counts[row], p.top_k);
  device const uint *from = keys + ulong(row) * p.source_stride;
  device uint *to = kept + ulong(row) * p.top_k;
  for (uint i = tid; i < count; i += HY4_REDUCE_THREADS) to[i] = from[i] & HY4_KEY_POSITION_MASK;
  if (tid == 0) keptCounts[row] = count;
}

// Each lane's list of each layer at its last retained row, into its state
// lane's: grid (layers, lanes).
kernel void hy4_dfly_keep(device const uint *kept [[buffer(0)]], device const uint *keptCounts [[buffer(1)]],
                          device const SplashLaneRows *lanes [[buffer(2)]], device const uint *retained [[buffer(3)]],
                          device uint *laneKeys [[buffer(4)]], device uint *laneCounts [[buffer(5)]],
                          constant Hy4DflyParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, lane = group.y;
  const SplashLaneRows rows = lanes[lane];
  const uint count = min(uint(popcount(retained[lane])), rows.rows);
  const uint state = p.state_lanes[lane];
  device uint *to = laneKeys + (ulong(state) * HY4_DFLY_LAYERS + layer) * p.top_k;
  device uint *toCount = laneCounts + state * HY4_DFLY_LAYERS + layer;
  if (!count) {
    if (tid == 0) *toCount = 0;
    return;
  }
  const ulong row = ulong(layer) * p.step_rows + rows.first + count - 1;
  const uint keys = min(keptCounts[row], p.top_k);
  device const uint *from = kept + row * p.top_k;
  for (uint i = tid; i < keys; i += HY4_REDUCE_THREADS) to[i] = from[i];
  if (tid == 0) *toCount = keys;
}

// Row r's keys of the block's layer: its lane's kept picks, as paged keys of
// the lane's place in the draft's page tables, then the lane's slots up to
// the row's own (the block is causal, as AngelSpec trains it:
// dflash_causal_attn).
kernel void hy4_dfly_keys(device const uint *laneKeys [[buffer(0)]], device const uint *laneCounts [[buffer(1)]],
                          device uint *keys [[buffer(2)]], device uint *counts [[buffer(3)]],
                          constant Hy4DflyParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint lane = row % p.lanes, state = p.state_lanes[lane];
  const uint n = min(laneCounts[state * HY4_DFLY_LAYERS + p.layer], p.top_k);
  device const uint *from = laneKeys + (ulong(state) * HY4_DFLY_LAYERS + p.layer) * p.top_k;
  device uint *to = keys + ulong(row) * p.key_stride;
  const uint laneBits = lane << HY4_KEY_LANE_SHIFT;
  for (uint i = tid; i < n; i += HY4_REDUCE_THREADS) to[i] = laneBits | from[i];
  const uint own = row / p.lanes + 1;
  if (tid < own) to[n + tid] = HY4_KEY_STEP | (tid * p.lanes + lane);
  if (tid == 0) counts[row] = n + own;
}

// h'_k = h_k + delta for slot p.slot of every lane, rounded to bf16 for the head.
kernel void hy4_dfly_correct(device const bfloat *block [[buffer(0)]], device const bfloat *delta [[buffer(1)]],
                             device bfloat *out [[buffer(2)]], constant Hy4DflyParams &p [[buffer(3)]],
                             uint2 at [[thread_position_in_grid]]) {
  const uint column = at.x, lane = at.y;
  if (column >= p.width || lane >= p.lanes) return;
  const ulong i = ulong(lane) * p.width + column;
  out[i] = bfloat(float(block[(ulong(p.slot) * p.lanes + lane) * p.width + column]) + float(delta[i]));
}

// x (fp32 [rows][width]) += branch (bf16): the block's FFN residual.
kernel void hy4_dfly_add(device float *x [[buffer(0)]], device const bfloat *branch [[buffer(1)]],
                         constant Hy4DflyParams &p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const ulong i = ulong(at.y) * p.width + at.x;
  x[i] += float(branch[i]);
}

// DFly2.1's logit correction: logits (fp32 [lanes][vocabulary]) +=
// p.scale * out (bf16 [vocabulary][rank]) . low (bf16 [lanes][rank]), each
// row's dot product over the rank in fp32. A simdgroup takes
// HY4_DFLY_LOGIT_ROWS vocabulary rows, each lane of it 4 of the rank, the
// lanes' low rows staged in threadgroup memory HY4_DFLY_LOGIT_LANES at a time.
kernel void hy4_dfly_logits(device const bfloat *out [[buffer(0)]], device const bfloat *low [[buffer(1)]],
                            device float *logits [[buffer(2)]], constant Hy4DflyParams &p [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sgs [[simdgroups_per_threadgroup]], uint threads [[threads_per_threadgroup]]) {
  threadgroup float staged[HY4_DFLY_LOGIT_LANES * HY4_DFLY_MOST_RANK];
  const uint first_row = (group * sgs + sg) * HY4_DFLY_LOGIT_ROWS;
  for (uint first = 0; first < p.lanes; first += HY4_DFLY_LOGIT_LANES) {
    const uint count = min(p.lanes - first, HY4_DFLY_LOGIT_LANES);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count * p.rank; i += threads) staged[i] = float(low[ulong(first) * p.rank + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < HY4_DFLY_LOGIT_ROWS; ++j) {
      const uint v = first_row + j;
      if (v >= p.vocabulary) break;
      device const bfloat *row = out + ulong(v) * p.rank;
      for (uint l = 0; l < count; ++l) {
        float sum = 0.0f;
        for (uint r = lane * 4; r < p.rank; r += 32 * 4)
          sum += dot(float4(*reinterpret_cast<device const bfloat4 *>(row + r)),
                     *reinterpret_cast<threadgroup const float4 *>(staged + l * p.rank + r));
        sum = simd_sum(sum);
        if (lane == 0) logits[ulong(first + l) * p.vocabulary + v] += p.scale * sum;
      }
    }
  }
}
