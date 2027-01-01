#include "metal/abi/StepEnd.h"

#include <metal_stdlib>

using namespace metal;

// The end of a DeepSeek-V4.1 decode step (metal/abi/StepEnd.h).

// A lane's state after a verify, every layer's ring and every paired source's open group in one dispatch
// (StateCommitParams): a threadgroup STATE_COMMIT_SLOTS slots of a ring, and after them one an open group. Every value
// is a copy.
kernel void latent_state_commit(device const uint4 *state_in [[buffer(0)]], device const uint4 *latents [[buffer(1)]],
                                device const uint4 *kv [[buffer(2)]], device const uint4 *gate [[buffer(3)]],
                                device uint4 *state_out [[buffer(4)]], device const uint *retained [[buffer(5)]],
                                constant StateCommitParams &p [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  // A bf16 row and an fp32 row in vectors of 16 bytes.
  constexpr uint Narrow = LATENT_ATTENTION_DIM / 8, Wide = LATENT_ATTENTION_DIM / 4;
  static_assert(STATE_COMMIT_THREADS == STATE_COMMIT_SLOTS * Narrow && STATE_COMMIT_THREADS == Wide,
                "a thread a vector of the slots and of an open group's kv");
  const uint kept = p.retained ? min(uint(popcount(retained[p.lane])), p.rows) : p.rows, end = p.committed + kept;
  const uint pieces = (p.slots + STATE_COMMIT_SLOTS - 1) / STATE_COMMIT_SLOTS, rings = p.layers * pieces;
  if (group >= rings) {
    // The group stays open after an odd count, with its first token's projections; else its bytes stay as they were.
    const uint source = group - rings;
    if (source >= p.sources || !(end & 1)) return;
    const ulong from = (ulong(source) * p.source_rows + kept) * Wide + tid;
    device uint4 *open = state_out + ulong(p.layers) * p.ring * Narrow + ulong(source) * (2 * Wide) + tid;
    open[0] = kv[from];
    open[Wide] = gate[from];
    return;
  }
  const uint layer = group / pieces, at = (group % pieces) * STATE_COMMIT_SLOTS + tid / Narrow, word = tid % Narrow;
  if (at >= p.slots) return;
  const uint slot = (p.first + at) % p.ring;
  const ulong place = (ulong(layer) * p.ring + slot) * Narrow + word;
  device const uint4 *from = state_in + place;
  if (end) {
    const uint last = end - 1, back = (last + p.ring - slot) % p.ring;
    if (last >= back && last - back >= p.committed)
      from = latents + (ulong(layer) * p.layer_rows + (last - back - p.committed)) * Narrow + word;
  }
  state_out[place] = *from;
}
