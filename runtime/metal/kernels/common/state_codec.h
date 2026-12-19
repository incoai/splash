#pragma once

#include "metal/abi/KernelABI.h"

// The cached form's arithmetic (ops::StateCodec), which the codec's kernels
// and the decode fold that stores a state's codes share, so that both make
// the same codes of a state. A block's scale is its largest magnitude over
// 127, rounded to bf16 as stored; a value's code is the value over the scale
// rounded to nearest even, the division exact, so the codes are what IEEE
// arithmetic makes of them on any device and on the CPU. A block of zeros has
// a zero scale and zero codes. A block that holds NaN or an infinity has a
// NaN scale, so every value of it restores as NaN (its code times the scale)
// rather than as a finite value the state never held, which the largest
// finite magnitude made of it: max() dropped the NaN.

// A value's magnitude as its bits, which order magnitudes as their values
// do and put infinity, then NaN, above every finite one, so that the largest
// of a block's says whether it is finite; the kernels build with fast math,
// under which a float comparison need not.
inline uint state_codec_magnitude(float value) {
  return as_type<uint>(value) & 0x7fffffffu;
}

inline bfloat state_codec_scale(uint amax) {
  return amax < 0x7f800000u ? bfloat(as_type<float>(amax) * (1.0f / 127.0f)) : as_type<bfloat>(ushort(0x7fc0));
}

inline char state_code(float value, float scale) {
  return scale > 0.0f ? char(clamp(precise::rint(precise::divide(value, scale)), -127.0f, 127.0f)) : char(0);
}

// Two values' codes at once: coded one by one and stored as one char2, the
// first of each lane's values came out zero in a decode fold on an M6 (macOS
// 27), and right on an M4, an M5 Pro and an M5 Max.
inline char2 state_code(float2 value, float scale) {
  return scale > 0.0f ? char2(clamp(precise::rint(precise::divide(value, float2(scale))), -127.0f, 127.0f)) : char2(0);
}

// The codes of a block that sixteen lanes hold, two values each, as the decode
// fold's lanes hold a state row: `value` is the block's values from the lane's
// own on, coded as a `State` cell stores them, the block's scale from the
// lanes' largest magnitude, which the lane of its `first` value stores. `codes`
// is the lane's first value's. Every lane of the simdgroup takes part.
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
