#include "metal/abi/KernelABI.h"

// Exact log_softmax(logits) at temperature = 1.0 and top-K extraction for
// selected rows of FP32 DecodeTensor::Logits.
//
// Each threadgroup processes one requested row (128 threads = 4 simdgroups):
//   1. Pass 1: online max + exp-sum over all finite logits in [0, vocabulary),
//      excluding -inf padding and flagging NaN or +inf as invalid.
//   2. Pass 2 (when top_k > 0): per-thread register top-K merged through
//      simdgroup-level staging into threadgroup memory so thread 0 emits the
//      exact global top-K sorted by (logit descending, token_id ascending).
//   3. Thread 0 computes selected_logprob = logits[selected_token] - lse and
//      writes the 176-byte LogprobsRowOutput struct.

namespace {

constant constexpr uint kLogprobsThreads = 128u;
constant constexpr uint kLogprobsSimdGroups = 4u;

struct LogprobCandidate {
  float value;
  uint token;
};

inline bool candidate_better(float a_val, uint a_tok, float b_val, uint b_tok) {
  return (a_val > b_val) || (a_val == b_val && a_tok < b_tok);
}

inline void insert_top_k(thread LogprobCandidate *top, thread uint &count,
                         uint limit, float value, uint token) {
  if (limit == 0u)
    return;
  if (count == limit &&
      !candidate_better(value, token, top[count - 1u].value, top[count - 1u].token))
    return;
  uint pos = count < limit ? count++ : (limit - 1u);
  while (pos > 0u &&
         candidate_better(value, token, top[pos - 1u].value, top[pos - 1u].token)) {
    top[pos] = top[pos - 1u];
    --pos;
  }
  top[pos] = {value, token};
}

} // namespace

kernel void decode_logprobs_rows(
    device const float *logits [[buffer(0)]],
    device const uint *row_indices [[buffer(1)]],
    device const uint *selected_tokens [[buffer(2)]],
    device LogprobsRowOutput *outputs [[buffer(3)]],
    constant LogprobsRowParams &params [[buffer(4)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (group_id >= params.row_count)
    return;

  const uint vocab = params.vocabulary;
  const uint stride = params.row_stride != 0u ? params.row_stride : vocab;
  const uint top_k = min(params.top_k, SPLASH_LOGPROBS_MAX_TOP);
  const ulong row_offset = ulong(row_indices[group_id]) * ulong(stride);
  device const float *row = logits + row_offset;

  // Pass 1: online max + sum of exp(v - max) over finite logits.
  float local_max = -INFINITY;
  float local_sum = 0.0f;
  uint local_invalid = 0u;
  uint local_valid = 0u;

  for (uint tok = tid; tok < vocab; tok += kLogprobsThreads) {
    const float v = row[tok];
    if (v == -INFINITY)
      continue;
    if (isnan(v) || isinf(v)) {
      local_invalid = 1u;
      continue;
    }
    ++local_valid;
    if (v > local_max) {
      local_sum = local_sum > 0.0f ? (local_sum * exp(local_max - v) + 1.0f) : 1.0f;
      local_max = v;
    } else {
      local_sum += exp(v - local_max);
    }
  }

  const float sg_max = simd_max(local_max);
  const float sg_scaled =
      (local_sum > 0.0f && isfinite(sg_max)) ? local_sum * exp(local_max - sg_max) : 0.0f;
  const float sg_sum = simd_sum(sg_scaled);
  const uint sg_invalid = simd_sum(local_invalid);
  const uint sg_valid = simd_sum(local_valid);

  threadgroup float shared_max[kLogprobsSimdGroups];
  threadgroup float shared_sum[kLogprobsSimdGroups];
  threadgroup uint shared_invalid[kLogprobsSimdGroups];
  threadgroup uint shared_valid[kLogprobsSimdGroups];
  // Single-element arrays silence -Wsometimes-uninitialized across barriers.
  threadgroup float shared_lse[1];
  threadgroup uint shared_row_invalid[1];

  if (simd_lane == 0u) {
    shared_max[simd_group] = sg_max;
    shared_sum[simd_group] = sg_sum;
    shared_invalid[simd_group] = sg_invalid;
    shared_valid[simd_group] = sg_valid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float global_max = -INFINITY;
    uint total_invalid = 0u;
    uint total_valid = 0u;
    for (uint g = 0u; g < kLogprobsSimdGroups; ++g) {
      global_max = max(global_max, shared_max[g]);
      total_invalid += shared_invalid[g];
      total_valid += shared_valid[g];
    }
    float total_sum = 0.0f;
    if (total_invalid == 0u && total_valid > 0u && isfinite(global_max)) {
      for (uint g = 0u; g < kLogprobsSimdGroups; ++g) {
        if (shared_sum[g] > 0.0f && isfinite(shared_max[g]))
          total_sum += shared_sum[g] * exp(shared_max[g] - global_max);
      }
    }
    const float lse =
        (total_invalid == 0u && total_valid > 0u && total_sum > 0.0f && isfinite(total_sum))
            ? (global_max + log(total_sum))
            : NAN;
    shared_lse[0] = lse;
    shared_row_invalid[0] = (total_invalid != 0u || total_valid == 0u || !isfinite(lse)) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_invalid = shared_row_invalid[0];
  const float lse = shared_lse[0];

  if (row_invalid != 0u) {
    if (tid == 0u) {
      outputs[group_id].selected_logprob = NAN;
      outputs[group_id].top_count = 0u;
      outputs[group_id].invalid = 1u;
      outputs[group_id].reserved = 0u;
    }
    return;
  }

  // Pass 2: exact top-K extraction when requested.
  threadgroup LogprobCandidate stage[kLogprobsThreads * SPLASH_LOGPROBS_MAX_TOP];
  threadgroup uint stage_counts[kLogprobsThreads];

  if (top_k > 0u) {
    LogprobCandidate local_top[SPLASH_LOGPROBS_MAX_TOP];
    uint local_count = 0u;
    for (uint tok = tid; tok < vocab; tok += kLogprobsThreads) {
      const float v = row[tok];
      if (!isfinite(v))
        continue;
      insert_top_k(local_top, local_count, top_k, v, tok);
    }
    const uint base = tid * SPLASH_LOGPROBS_MAX_TOP;
    for (uint i = 0u; i < local_count; ++i)
      stage[base + i] = local_top[i];
    stage_counts[tid] = local_count;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce 128 -> 4 simdgroup leaders into separate staging buffers so
  // simdgroups 1..3 cannot overwrite stage[1..3] while simdgroup 0 reads them.
  threadgroup LogprobCandidate sg_stage[kLogprobsSimdGroups * SPLASH_LOGPROBS_MAX_TOP];
  threadgroup uint sg_stage_counts[kLogprobsSimdGroups];
  if (top_k > 0u && simd_lane == 0u) {
    LogprobCandidate sg_top[SPLASH_LOGPROBS_MAX_TOP];
    uint sg_count = 0u;
    const uint first_tid = simd_group * 32u;
    for (uint t = 0u; t < 32u; ++t) {
      const uint src = first_tid + t;
      const uint cnt = stage_counts[src];
      const uint src_base = src * SPLASH_LOGPROBS_MAX_TOP;
      for (uint i = 0u; i < cnt; ++i)
        insert_top_k(sg_top, sg_count, top_k, stage[src_base + i].value, stage[src_base + i].token);
    }
    const uint dst_base = simd_group * SPLASH_LOGPROBS_MAX_TOP;
    for (uint i = 0u; i < sg_count; ++i)
      sg_stage[dst_base + i] = sg_top[i];
    sg_stage_counts[simd_group] = sg_count;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint selected = selected_tokens[group_id];
    if (selected >= vocab) {
      outputs[group_id].selected_logprob = NAN;
      outputs[group_id].top_count = 0u;
      outputs[group_id].invalid = 1u;
      outputs[group_id].reserved = 0u;
      return;
    }
    const float sel_logit = row[selected];
    if (!isfinite(sel_logit)) {
      outputs[group_id].selected_logprob = NAN;
      outputs[group_id].top_count = 0u;
      outputs[group_id].invalid = 1u;
      outputs[group_id].reserved = 0u;
      return;
    }
    float sel_lp = sel_logit - lse;
    if (sel_lp > 0.0f)
      sel_lp = 0.0f;

    outputs[group_id].selected_logprob = sel_lp;
    outputs[group_id].invalid = 0u;
    outputs[group_id].reserved = 0u;

    if (top_k > 0u) {
      LogprobCandidate final_top[SPLASH_LOGPROBS_MAX_TOP];
      uint final_count = 0u;
      for (uint g = 0u; g < kLogprobsSimdGroups; ++g) {
        const uint cnt = sg_stage_counts[g];
        const uint g_base = g * SPLASH_LOGPROBS_MAX_TOP;
        for (uint i = 0u; i < cnt; ++i)
          insert_top_k(final_top, final_count, top_k, sg_stage[g_base + i].value,
                       sg_stage[g_base + i].token);
      }
      outputs[group_id].top_count = final_count;
      for (uint i = 0u; i < final_count; ++i) {
        float lp = final_top[i].value - lse;
        if (lp > 0.0f)
          lp = 0.0f;
        outputs[group_id].top_tokens[i] = final_top[i].token;
        outputs[group_id].top_logprobs[i] = lp;
      }
    } else {
      outputs[group_id].top_count = 0u;
    }
  }
}
