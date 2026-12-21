#include "metal/abi/KernelABI.h"
#include "metal/abi/LoopRes.h"

// One LoopRes route step (ops::LoopRes::addRoute): one threadgroup per row.
// The row's hidden values become a low-rank query (a_q, silu, b_q, plus
// w_pseudo for the site and pass), which attends over the bank rows of the
// listed source slots with the normed keys plus k_loop and a relative bias per
// head, and the softmax weights mix the source bank rows into the output row.
// All arithmetic is fp32, as llama.cpp's graph runs it.
constant constexpr uint kThreads = 256;
constant constexpr uint kMaxHidden = 5120;
constant constexpr uint kMaxRank = 128;
constant constexpr uint kMaxLogits = 512; // heads * sources, at most 8 * 32
constant constexpr uint kSharedFloats =
    kMaxHidden + kMaxRank + kMaxLogits + kThreads + LOOPRES_MAX_SOURCES;

inline float reduce_sum(threadgroup float *red, uint tid, float value) {
  red[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      red[tid] += red[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return red[0];
}

kernel void loopres_route(device const bfloat *hidden [[buffer(0)]],
                          device const bfloat *bank [[buffer(1)]],
                          device const float *norm_key [[buffer(2)]],
                          device const float *norm_query [[buffer(3)]],
                          device const float *k_loop [[buffer(4)]],
                          device const float *rel_bias [[buffer(5)]],
                          device const float *w_pseudo [[buffer(6)]],
                          device const float *a_q [[buffer(7)]],
                          device const float *b_q [[buffer(8)]],
                          device bfloat *out [[buffer(9)]],
                          constant LoopResRouteParams &p [[buffer(10)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float shared[kSharedFloats];
  threadgroup float *qbuf = shared;              // normalized h, then q
  threadgroup float *qtok = shared + kMaxHidden; // low-rank query
  threadgroup float *logits = qtok + kMaxRank;   // per head x source
  threadgroup float *red = logits + kMaxLogits;  // reduction scratch
  threadgroup float *invs = red + kThreads;      // per source inverse RMS

  if (row >= p.rows)
    return;
  const uint width = p.hidden;
  const uint rank = p.query_rank;
  const uint heads = p.num_heads;
  const uint head_dim = p.head_dim;
  const uint K = p.num_sources;
  device const bfloat *hrow = hidden + ulong(row) * width;

  // 1. RMS norm of the current hidden row with norm_query.
  float sum = 0.0f;
  for (uint e = tid; e < width; e += kThreads) {
    const float x = float(hrow[e]);
    qbuf[e] = x;
    sum += x * x;
  }
  sum = reduce_sum(red, tid, sum);
  const float inv = rsqrt(sum / float(width) + 1e-6f);
  for (uint e = tid; e < width; e += kThreads)
    qbuf[e] = qbuf[e] * inv * norm_query[e];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Low-rank query: q_tok = silu(a_q[site] * hc_norm).
  const ulong aq_base = ulong(p.site) * rank * width;
  for (uint rk = tid; rk < rank; rk += kThreads) {
    float acc = 0.0f;
    const ulong w = aq_base + ulong(rk) * width;
    for (uint e = 0; e < width; ++e)
      acc += a_q[w + e] * qbuf[e];
    qtok[rk] = acc / (1.0f + exp(-acc));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. q = b_q[site] * q_tok + w_pseudo[pass_slot, site].
  const ulong bq_base = ulong(p.site) * width * rank;
  const ulong wp_base = (ulong(p.pass_slot) * p.sites + p.site) * width;
  for (uint e = tid; e < width; e += kThreads) {
    float acc = w_pseudo[wp_base + e];
    const ulong brow = bq_base + ulong(e) * rank;
    for (uint rk = 0; rk < rank; ++rk)
      acc += b_q[brow + rk] * qtok[rk];
    qbuf[e] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Inverse RMS of each source bank row.
  for (uint j = 0; j < K; ++j) {
    device const bfloat *vrow = bank + (ulong(p.source_slots[j]) * p.max_rows + row) * width;
    float s = 0.0f;
    for (uint e = tid; e < width; e += kThreads) {
      const float x = float(vrow[e]);
      s += x * x;
    }
    s = reduce_sum(red, tid, s);
    if (tid == 0)
      invs[j] = rsqrt(s / float(width) + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. Logits per head and source.
  const ulong rel_base = ulong(p.site) * heads * p.rel_slots;
  for (uint idx = tid; idx < heads * K; idx += kThreads) {
    const uint h = idx / K, j = idx % K;
    device const bfloat *vrow = bank + (ulong(p.source_slots[j]) * p.max_rows + row) * width;
    device const float *kl = k_loop + ulong(p.key_ids[j]) * width;
    const uint base = h * head_dim;
    const float invj = invs[j];
    float dot = 0.0f;
    for (uint e = 0; e < head_dim; ++e) {
      const uint col = base + e;
      const float kn = float(vrow[col]) * invj * norm_key[col] + kl[col];
      dot += qbuf[col] * kn;
    }
    logits[idx] =
        dot * p.inv_sqrt_head_dim + rel_bias[rel_base + ulong(h) * p.rel_slots + p.rel_ids[j]];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 6. Softmax over the sources, per head.
  for (uint h = tid; h < heads; h += kThreads) {
    float m = -1e30f;
    for (uint j = 0; j < K; ++j)
      m = max(m, logits[h * K + j]);
    float s = 0.0f;
    for (uint j = 0; j < K; ++j) {
      const float a = exp(logits[h * K + j] - m);
      logits[h * K + j] = a;
      s += a;
    }
    const float inv_sum = 1.0f / s;
    for (uint j = 0; j < K; ++j)
      logits[h * K + j] *= inv_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 7. Convex combination of the source rows, per head.
  device bfloat *orow = out + ulong(row) * width;
  for (uint e = tid; e < width; e += kThreads) {
    const uint h = e / head_dim;
    float acc = 0.0f;
    for (uint j = 0; j < K; ++j) {
      device const bfloat *vrow = bank + (ulong(p.source_slots[j]) * p.max_rows + row) * width;
      acc += logits[h * K + j] * float(vrow[e]);
    }
    orow[e] = bfloat(acc);
  }
}
