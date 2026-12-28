#include "metal/abi/Engram.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/activation.h"

#include <metal_stdlib>

using namespace metal;

// Hy4's Engram (metal/abi/Engram.h): the hash of a verify step's rows, the
// norms of their gathered table rows, and the gate of their value into each
// stream of the hyper-connected residual.

constant constexpr uint kStreams = MHC_STREAMS;
constant constexpr uint kThreads = ENGRAM_THREADS;
constant constexpr uint kSimdgroups = kThreads / 32;

// A verify step's rows' Engram rows (EngramHashParams): a thread per row and
// Engram layer. The products and the XOR wrap as int64 does, and a row is
// the running XOR's modulo of the head's prime as Python's, never negative.
// A token past the vocabulary hashes as the pad token, and the n-grams
// hash unsigned.
inline void hash_engram(device const uint *tokens, device const uint *prior, device const int *token_map, device const long *multipliers, device const long *primes, device const long *offsets, device uint *out, constant EngramHashParams &p,
                        uint row, uint layer, uint lane, uint inLane) {
  const uint per = (p.ngram - 1) * p.heads;
  device uint *rows = out + (ulong(layer) * p.rows + row) * per;
  ulong rolling = 0;
  for (uint n = 0; n < p.ngram; ++n) {
    const uint token = n <= inLane ? tokens[row - n] : prior[lane * (p.ngram - 1) + (n - inLane - 1)];
    const ulong product = ulong(long(token_map[token >= p.vocabulary ? p.pad : token])) * ulong(multipliers[layer * p.ngram + n]);
    rolling = n == 0 ? product : rolling ^ product;
    if (n == 0) continue;
    for (uint h = 0; h < p.heads; ++h) {
      const uint index = layer * per + (n - 1) * p.heads + h;
      const long prime = primes[index];
      long value = long(rolling % ulong(prime));
      if (value < 0) value += prime;
      rows[(n - 1) * p.heads + h] = uint(value + offsets[index]) + p.first_rows[layer];
    }
  }
}

kernel void hy4_engram_hash(device const uint *tokens [[buffer(0)]], device const uint *prior [[buffer(1)]],
                        device const int *token_map [[buffer(2)]], device const long *multipliers [[buffer(3)]],
                        device const long *primes [[buffer(4)]], device const long *offsets [[buffer(5)]],
                        device uint *out [[buffer(6)]], constant EngramHashParams &p [[buffer(7)]],
                        uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.rows || at.y >= p.layers) return;
  hash_engram(tokens, prior, token_map, multipliers, primes, offsets, out, p,
                     at.x, at.y, at.x / p.lane_rows, at.x % p.lane_rows);
}

kernel void hy4_engram_hash_packed(device const uint *tokens [[buffer(0)]], device const uint *prior [[buffer(1)]],
                                  device const int *token_map [[buffer(2)]], device const long *multipliers [[buffer(3)]],
                                  device const long *primes [[buffer(4)]], device const long *offsets [[buffer(5)]],
                                  device uint *out [[buffer(6)]], device const SplashLaneRows *lanes [[buffer(7)]],
                                  constant EngramHashParams &p [[buffer(8)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.rows || at.y >= p.layers) return;
  for (uint lane = 0; lane < p.lane_rows; ++lane) {
    const auto span = lanes[lane];
    if (at.x >= span.first && at.x - span.first < span.rows) {
      hash_engram(tokens, prior, token_map, multipliers, primes, offsets, out, p,
                       at.x, at.y, lane, at.x - span.first);
      return;
    }
  }
  // Padding takes a valid lookup even though no target path reads its logits.
  hash_engram(tokens, prior, token_map, multipliers, primes, offsets, out, p, at.x, at.y, 0, 0);
}

kernel void hy4_engram_lookup_norm(device const bfloat *input [[buffer(0)]],
                                    device const float *weights [[buffer(1)]],
                                    device bfloat *output [[buffer(2)]],
                                    constant EngramParams &p [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint2 grid [[threadgroups_per_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const ulong base = (ulong(group.x) * grid.y + group.y) * p.hidden;
  const ulong w = ulong(group.y) * p.hidden;
  float squares = 0;
  for (uint d = lane; d < p.hidden; d += 32) {
    const float value = float(input[base + d]);
    squares = fma(value, value, squares);
  }
  const float inv = rsqrt(simd_sum(squares) / float(p.hidden) + p.norm_epsilon);
  for (uint d = lane; d < p.hidden; d += 32)
    output[base + d] = bfloat(float(input[base + d]) * inv * weights[w + d]);
}

kernel void hy4_engram_gate(device float *streams [[buffer(0)]], device const bfloat *kv [[buffer(1)]],
                            device const float *bias [[buffer(2)]], device const float *weights [[buffer(3)]],
                            device const float *gamma [[buffer(4)]], device const float *scale [[buffer(5)]],
                            constant EngramParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint keyStart = group.y * p.hidden, valueStart = kStreams * p.hidden;
  device float *h = streams + ulong(group.x) * kStreams * p.hidden + keyStart;
  device const bfloat *row = kv + ulong(group.x) * (kStreams + 1) * p.hidden;
  float4 sums = 0;
  for (uint d = tid; d < p.hidden; d += kThreads) {
    const float x = h[d], key = float(row[keyStart+d]) + bias[keyStart+d],
                value = float(row[valueStart+d]) + bias[valueStart+d];
    sums = fma(float4(x, key, x * weights[keyStart+d], value), float4(x, key, key, value), sums);
  }
  threadgroup float4 partial[kSimdgroups];
  sums = simd_sum(sums);
  if (lane == 0) partial[sg] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sums = 0;
  for (uint i = 0; i < kSimdgroups; ++i) sums += partial[i];
  const float width = float(p.hidden);
  const float dot = sums.z * rsqrt(sums.x / width + p.norm_epsilon) *
                    rsqrt(sums.y / width + p.norm_epsilon) * rsqrt(width);
  const float gate = splash_sigmoid(copysign(sqrt(max(fabs(dot), p.magnitude_floor)), dot));
  const float invValue = rsqrt(sums.w / width + p.norm_epsilon);
  for (uint d = tid; d < p.hidden; d += kThreads) {
    const float signal = (float(row[valueStart+d]) + bias[valueStart+d]) * invValue * gamma[d];
    h[d] += signal * (gate + scale[keyStart+d]);
  }
}
