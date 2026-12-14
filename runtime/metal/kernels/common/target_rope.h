#pragma once

#include <metal_stdlib>

using namespace metal;

// Pair `pair` of the target's RoPE row at the (t, h, w) position `position`:
// its cosine and sine, Qwen3.5's interleaved M-RoPE taking frequency `pair` on
// axis pair % 3, both scaled by `scale`, YaRN's attention factor (1 without
// YaRN). The table builders and block indexer use the same rotation.
template <bool Precise>
inline float2 target_rope_pair(uint3 position, device const float *inverse_frequencies, uint pair,
                               float scale) {
  const float angle = float(position[pair % 3]) * inverse_frequencies[pair];
  if constexpr (Precise) {
    // Apple7/8 need precise trigonometry at long-context angles.
    float c;
    const float s = precise::sincos(angle, c);
    return float2(c, s) * scale;
  } else {
    return float2(cos(angle), sin(angle)) * scale;
  }
}

// target_rope_pair's precise or fast table from a flag a kernel's parameters
// carry (the block indexer's pools: Apple8 sets it, KernelCalibration::preciseRope).
inline float2 target_rope_pair_for(bool precise, uint3 position, device const float *inverse_frequencies, uint pair,
                                   float scale) {
  return precise ? target_rope_pair<true>(position, inverse_frequencies, pair, scale)
                 : target_rope_pair<false>(position, inverse_frequencies, pair, scale);
}
