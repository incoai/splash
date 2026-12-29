#pragma once

#include "metal/abi/DeltaProduct.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/rms_inverse.h"

// What a prompt and a decode step share of the delta product (ops/DeltaProduct.hpp): where a row's values lie and how
// each is computed.

constant uint kHeads [[function_constant(DELTA_PRODUCT_CONSTANT_HEADS)]];
constant uint kPackedWidth [[function_constant(DELTA_PRODUCT_CONSTANT_PACKED_WIDTH)]];
constant uint kChannels = delta_product_channels(kHeads);
constant constexpr uint kUpdates = DELTA_PRODUCT_UPDATES, kKey = DELTA_PRODUCT_KEY, kValue = DELTA_PRODUCT_VALUE;

// A head's first convolved channel of its query, and of an update's key and value.
inline uint delta_query_channel(uint head) { return head * kKey; }
inline uint delta_key_channel(uint head, uint update) { return (kHeads + head * kUpdates + update) * kKey; }
inline uint delta_value_channel(uint head, uint update) {
  return kHeads * (1 + kUpdates) * kKey + (head * kUpdates + update) * kValue;
}

// fn(channel) for each of a head's convolved channels, shared out among `threads` threads.
template <class Fn> inline void delta_each_channel(uint head, uint thread_index, uint threads, Fn fn) {
  constexpr uint Values = (1 + kUpdates) * kKey;
  for (uint i = thread_index; i < Values + kUpdates * kValue; i += threads)
    fn(i < kKey     ? delta_query_channel(head) + i
       : i < Values ? delta_key_channel(head, 0) + i - kKey
                    : delta_value_channel(head, 0) + i - Values);
}

// The causal convolution of C adjacent channels over a token's taps and its SiLU, rounded only then.
template <uint C> struct DeltaFilters {
  vec<float, C> taps[SPLASH_GDN_CONVOLUTION_TAPS];

  // A vector whole before the next: filled across the vectors, a channel at a time, macOS 26 loses all but its last
  // component under shader validation.
  DeltaFilters(device const bfloat *weights, uint channel) {
#pragma clang loop unroll(full)
    for (uint tap = 0; tap < SPLASH_GDN_CONVOLUTION_TAPS; ++tap)
#pragma clang loop unroll(full)
      for (uint c = 0; c < C; ++c) taps[tap][c] = float(weights[(channel + c) * SPLASH_GDN_CONVOLUTION_TAPS + tap]);
  }
  vec<bfloat, C> operator()(thread const vec<float, C> *inputs) const {
    vec<float, C> sum = inputs[0] * taps[0];
#pragma clang loop unroll(full)
    for (uint tap = 1; tap < SPLASH_GDN_CONVOLUTION_TAPS; ++tap) sum = fma(inputs[tap], taps[tap], sum);
    return vec<bfloat, C>(splash_silu(sum));
  }
};
// C adjacent values of a row.
template <uint C> inline vec<float, C> delta_channels(device const bfloat *row, uint channel) {
  return vec<float, C>(*reinterpret_cast<device const vec<bfloat, C> *>(row + channel));
}

// A query or a key over its length, four of its 128 values a lane.
inline bfloat4 delta_normalize(float4 x, bool query) {
  return bfloat4(x * gdn_qk_scale(simd_sum(dot(x, x)), query));
}

inline float delta_beta(device const bfloat *packed_row, uint head, uint update) {
  return 1.0f / (1.0f + precise::exp(-float(packed_row[kChannels + kHeads * kValue + head * kUpdates + update])));
}
inline float delta_decay(device const bfloat *packed_row, device const float *time_bias, device const float *rates,
                         uint head) {
  return gdn_decay(float(packed_row[kChannels + kHeads * (kValue + kUpdates) + head]) + time_bias[head], rates[head]);
}

// y silu(z), then its RMS norm over a head's 64 values, four a lane, sixteen lanes a head.
inline bfloat4 delta_gated_norm(float4 y, float4 z, float4 weight) {
  const float4 x = y * splash_silu(z);
  float squares = dot(x, x);
#pragma clang loop unroll(full)
  for (ushort distance = 1; distance < 16; distance *= 2) squares += simd_shuffle_xor(squares, distance);
  return bfloat4(x * rsqrt(squares / kValue + RmsEpsilonE5::value) * weight);
}
