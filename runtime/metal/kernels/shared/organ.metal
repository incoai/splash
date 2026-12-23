#include "metal/abi/KernelABI.h"

// Adds one to counter `c`, a (low, high) pair of 32-bit words.
static void organ_count(device atomic_uint *counters, uint c) {
  if (atomic_fetch_add_explicit(&counters[2 * c], 1u, memory_order_relaxed) == 0xffffffffu)
    atomic_fetch_add_explicit(&counters[2 * c + 1], 1u, memory_order_relaxed);
}

// The threadgroup's sum of each thread's `value`, which every thread gets.
static float organ_sum(float value, threadgroup float *partial, uint tid) {
  value = simd_sum(value);
  if ((tid & 31) == 0) partial[tid >> 5] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < SPLASH_ORGAN_THREADS / 32; ++i) total += partial[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

// One threadgroup a row of the final-normed hidden h (ops::OrganSet): every organ reads
// r = (h - mu) / sd, or h rsqrt(mean(h^2) + 1e-6) without mu, and z = r A + b, plus E_vocab's row of the row's input
// token (tokens[row]) where the organ has a token gate; where some z > 0 it
// writes relu(z) B, unless it only observes. The writes of every organ, each from the same h, add, and the row
// becomes bf16(h + writes); a row no writing organ fires in is not written, so it stays h bit for bit.
kernel void organ_apply_bf16(device bfloat *hidden [[buffer(0)]],
                             device const float *weights [[buffer(1)]],
                             device atomic_uint *counters [[buffer(2)]],
                             device const uint *tokens [[buffer(3)]],
                             constant OrganParams &p [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
  constexpr uint kColumns = SPLASH_ORGAN_MAXIMUM_WIDTH / SPLASH_ORGAN_THREADS;
  threadgroup float partial[SPLASH_ORGAN_THREADS / 32];
  threadgroup float activation[SPLASH_ORGAN_MAXIMUM_RANK];
  if (row >= p.rows) return;
  const uint width = p.width;
  device bfloat *h = hidden + ulong(row) * width;
  float x[kColumns], write[kColumns];
  float squares = 0.0f;
  for (uint i = 0; i < kColumns; ++i) {
    const uint c = tid + i * SPLASH_ORGAN_THREADS;
    x[i] = c < width ? float(h[c]) : 0.0f;
    write[i] = 0.0f;
    squares += x[i] * x[i];
  }
  const float inverseRms = rsqrt(organ_sum(squares, partial, tid) / float(width) + 1e-6f);
  bool anyFired = false, anyWrites = false;
  for (uint o = 0; o < p.organs; ++o) {
    const OrganLayout organ = p.organ[o];
    device const float *a = weights + organ.a, *mu = weights + organ.mu, *sd = weights + organ.sd;
    for (uint k = 0; k < organ.rank; ++k) {
      float sum = 0.0f;
      for (uint i = 0; i < kColumns; ++i) {
        const uint c = tid + i * SPLASH_ORGAN_THREADS;
        if (c >= width) break;
        const float r = organ.standardized ? (x[i] - mu[c]) / sd[c] : x[i] * inverseRms;
        sum += r * a[ulong(c) * organ.rank + k];
      }
      float z = organ_sum(sum, partial, tid) + weights[organ.b + k];
      // A token outside E_vocab's rows takes no gate bias.
      if (organ.e_rows && tokens[row] < organ.e_rows) z += weights[organ.e + ulong(tokens[row]) * organ.rank + k];
      if (tid == 0) activation[k] = max(z, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool fired = false;
    for (uint k = 0; k < organ.rank; ++k) fired = fired || activation[k] > 0.0f;
    if (fired) {
      anyFired = true;
      if (tid == 0) organ_count(counters, 2 + o);
    }
    if (fired && !organ.observe) {
      anyWrites = true;
      device const float *bOut = weights + organ.b_out;
      for (uint k = 0; k < organ.rank; ++k) {
        const float act = activation[k];
        if (act <= 0.0f) continue;
        for (uint i = 0; i < kColumns; ++i) {
          const uint c = tid + i * SPLASH_ORGAN_THREADS;
          if (c < width) write[i] += act * bOut[ulong(k) * width + c];
        }
      }
    }
    // The next organ's activations overwrite these.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    organ_count(counters, 0);
    if (anyFired) organ_count(counters, 1);
  }
  if (!anyWrites) return;
  for (uint i = 0; i < kColumns; ++i) {
    const uint c = tid + i * SPLASH_ORGAN_THREADS;
    if (c < width) h[c] = bfloat(x[i] + write[i]);
  }
}
