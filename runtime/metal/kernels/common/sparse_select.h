#pragma once

// Indexer heads can have negative weights. Order finite scores as unsigned
// integers, with both signs of zero tied.
inline uint sparse_score_key(float score) {
  const uint bits = as_type<uint>(score);
  if (!(bits & 0x7fffffffu)) return 0x80000000u;
  return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

struct SparseSelectScratch {
  atomic_uint bins[256];
  uint groups[8];
  uint digit;
  uint remaining;
  uint count;
};

// The exclusive prefix over a 256-thread group.
inline uint sparse_prefix(uint value, threadgroup SparseSelectScratch &scratch, uint lane, uint group) {
  const uint inclusive = simd_prefix_inclusive_sum(value);
  if (lane == 31) scratch.groups[group] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = inclusive - value;
  for (uint g = 0; g < group; ++g) before += scratch.groups[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return before;
}

// Select k of length >= k causal keys. Each simdgroup owns a contiguous
// range, so equal scores prefer older keys and the result is in cache order.
inline void sparse_select(device const float *scores, device uint *out, uint length, uint k,
                          threadgroup SparseSelectScratch &scratch, uint tid, uint lane, uint group) {
  uint threshold = 0, mask = 0, wanted = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&scratch.bins[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < length; i += 256) {
      const uint key = sparse_score_key(scores[i]);
      if ((key & mask) == threshold)
        atomic_fetch_add_explicit(&scratch.bins[(key >> shift) & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&scratch.bins[255 - tid], memory_order_relaxed);
    const uint above = sparse_prefix(count, scratch, lane, group);
    if (above < wanted && above + count >= wanted) {
      scratch.digit = 255 - tid;
      scratch.remaining = wanted - above;
      scratch.count = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold |= scratch.digit << shift;
    mask |= 255u << shift;
    wanted = scratch.remaining;
    if (wanted == scratch.count) break;
  }

  const uint span = ((length + 255) / 256) * 32;
  const uint start = span * group, end = min(start + span, length);
  uint greater = 0, equal = 0;
  for (uint i = start + lane; i < end; i += 32) {
    const uint key = sparse_score_key(scores[i]) & mask;
    greater += key > threshold;
    equal += key == threshold;
  }
  const uint before = simd_broadcast_first(sparse_prefix(equal, scratch, lane, group));
  const uint higher = simd_broadcast_first(sparse_prefix(greater, scratch, lane, group));
  uint offset = higher + min(before, wanted);
  uint ties = before;
  for (uint i = start; i < end; i += 32) {
    const uint key = i + lane < end ? sparse_score_key(scores[i + lane]) & mask : 0;
    const bool match = i + lane < end && key == threshold;
    const uint tieIndex = ties + simd_prefix_exclusive_sum(uint(match));
    const bool take = (i + lane < end && key > threshold) || (match && tieIndex < wanted);
    const uint index = offset + simd_prefix_exclusive_sum(uint(take));
    if (take) out[index] = i + lane;
    offset += simd_sum(uint(take));
    ties += simd_sum(uint(match));
  }
}
