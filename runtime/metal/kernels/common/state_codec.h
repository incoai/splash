#pragma once

#include "metal/abi/KernelABI.h"

// The cached form's arithmetic (ops::StateCodec), the same bits as on the CPU: a block's bf16 scale is its largest
// magnitude over 127. A block with a NaN or an infinity gets a NaN scale, so it restores as NaN.

// Magnitudes compared as bits order NaN above infinity; float comparisons need not under fast math.
inline uint state_codec_magnitude(float value) {
  return as_type<uint>(value) & 0x7fffffffu;
}

inline bfloat state_codec_scale(uint amax) {
  return amax < 0x7f800000u ? bfloat(as_type<float>(amax) * (1.0f / 127.0f)) : as_type<bfloat>(ushort(0x7fc0));
}

inline char state_code(float value, float scale) {
  return scale > 0.0f ? char(clamp(precise::rint(precise::divide(value, scale)), -127.0f, 127.0f)) : char(0);
}

// Two codes at once: stored one by one, an Apple11 GPU wrote the first of each pair as zero.
inline char2 state_code(float2 value, float scale) {
  return scale > 0.0f ? char2(clamp(precise::rint(precise::divide(value, float2(scale))), -127.0f, 127.0f)) : char2(0);
}

// A block over sixteen lanes, two values each; every lane of the simdgroup must take part.
template <class State>
inline void state_code_pair(float2 value, device char *codes, device bfloat *scale, bool first) {
  static_assert(SPLASH_STATE_CODEC_BLOCK == 16 * 2, "sixteen lanes of two values make a block");
  const float2 stored = float2(vec<State, 2>(value));
  uint amax = max(state_codec_magnitude(stored.x), state_codec_magnitude(stored.y));
  for (ushort distance = 1; distance < 16; distance *= 2)
    amax = max(amax, simd_shuffle_xor(amax, distance));
  const bfloat block = state_codec_scale(amax);
  *reinterpret_cast<device char2 *>(codes) = state_code(stored, float(block));
  if (first)
    *scale = block;
}
