#pragma once

#include "metal/abi/KernelABI.h"

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kGdnBlockRows = SPLASH_GDN_BLOCK_ROWS;

// Solves one block of the delta rule for a value head: lane j of the first
// sixteen finds column j of C and of Y (GDNBlockSolution), the coefficients of
// a unit residual at token j in each token's update, decayed to the block's
// end, and in its output. That is the recurrence itself over 16 coefficients
// in place of 128 state columns, the updates decaying token by token.
// products[0][t][s] is k_t . k_s, products[1][t][s] q_t . k_s. Tokens past
// `live` neither decay nor write: their rows of C are zeros. The decays go to
// `solution`.
// Includers set `#pragma clang fp reassociate(off)`, which the decays' product
// needs to keep what it rounds off.
template <class Solution>
inline void gdn_solve_columns(threadgroup const float4 (&products)[2][kGdnBlockRows][kGdnBlockRows / 4],
                              device const float *decay, device const bfloat *beta, uint stride, uint live,
                              device Solution &solution, ushort lane, thread float (&updates)[kGdnBlockRows],
                              thread float (&outputs)[kGdnBlockRows]) {
  float reached = 1.0f, rest = 0.0f;
#pragma clang loop unroll(full)
  for (uint t = 0; t < kGdnBlockRows; ++t) {
    const float d = t < live ? decay[t * stride] : 1.0f, b = t < live ? float(beta[t * stride]) : 0.0f;
    const float product = reached * d, error = fma(rest, d, fma(reached, d, -product));
    reached = product + error;
    rest = error - (reached - product);
    if (lane == t) solution.decay[t] = reached;
    float memory = 0.0f, read = 0.0f;
#pragma clang loop unroll(full)
    for (uint s = 0; s < t; ++s) {
      updates[s] *= d;
      memory = fma(products[0][t][s / 4][s % 4], updates[s], memory);
      read = fma(products[1][t][s / 4][s % 4], updates[s], read);
    }
    updates[t] = b * ((lane == t ? 1.0f : 0.0f) - memory);
    outputs[t] = fma(products[1][t][t / 4][t % 4], updates[t], read);
  }
  if (lane == 0) solution.decay_rest = rest;
}

// A of a scan in blocks over `solution`'s block, S = A S + U K (decay): the
// decay to the block's end with what it rounds off (GDNBlockSolution) and
// with `carry`, what the decays of the blocks before rounded off as a part of
// theirs; and what A rounds off as a part of it, the next block's (carry).
// Both scans take it, so that they carry their decays alike.
struct GdnBlockDecay {
  float decay, carry;
};
template <class Solution> inline GdnBlockDecay gdn_block_decay(device const Solution &solution, float carry) {
  const float end = solution.decay[kGdnBlockRows - 1], rest = solution.decay_rest + carry * end, decayed = end + rest;
  return {decayed, decayed > 0.0f ? (rest - (decayed - end)) / decayed : 0.0f};
}
