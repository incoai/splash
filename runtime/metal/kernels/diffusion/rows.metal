// The rows a diffusion projection multiplies (metal/abi/Diffusion.h), rotated
// where its weights are, and stored as bf16 or quantized to int8 with one scale
// a row.
//   int8 [row][input], scale [row]: value = int8 * scale
// For the Neural Engine the scales are fp16, times DIFFUSION_ANE_UNIT.
// A threadgroup computes one row; each simdgroup holds DIFFUSION_ROW_GROUPS
// rotation groups of it, a lane 8 consecutive values of each, so a row is
// read once. Grid {rows}.
//
// Rows of weights come the same way, from what a GGUF or an fp8 file holds
// (diffusion_written_rows), and diffusion_attention_keep copies those of heads.
#include "metal/abi/Diffusion.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/diffusion/load_four.h"
#include <metal_stdlib>

using namespace metal;

constant uint kSource [[function_constant(DIFFUSION_ROWS_CONSTANT_SOURCE)]];
constant uint kCentered [[function_constant(DIFFUSION_ROWS_CONSTANT_CENTERED)]];
constant uint kAne [[function_constant(DIFFUSION_ROWS_CONSTANT_ANE)]];
constant uint kRotated [[function_constant(DIFFUSION_ROWS_CONSTANT_ROTATED)]];
constant uint kScaled [[function_constant(DIFFUSION_ROWS_CONSTANT_SCALED)]];
constant bool kResidual = kSource == DIFFUSION_ROWS_RESIDUAL, kValues = kSource == DIFFUSION_ROWS_VALUES;
// What the transform leaves out.
constant float kRotationScale = kRotated ? 1.0f / 16.0f : 1.0f;
constant constexpr ushort kGroups = DIFFUSION_ROW_GROUPS;
constant constexpr uint kMaximumSimdgroups = 32;

// The regular Hadamard transform of 256 values held by one simdgroup: lane l
// holds values 8 l .. 8 l + 3 in `low` and 8 l + 4 .. 8 l + 7 in `high`. The
// matrix is the fourth Kronecker power of H4 = 1 - 2 antidiag(1), so each of
// a value's four base-4 digits d gives y[d] = sum(x) - 2 x[3 - d]; the factor
// of 1/16 that makes it orthogonal is left to the caller.
inline void regular_hadamard_256(thread float4 &low, thread float4 &high) {
  // Digit 0: the four values of a vector.
  low = dot(low, float4(1.0f)) - 2.0f * low.wzyx;
  high = dot(high, float4(1.0f)) - 2.0f * high.wzyx;
  // Digit 1: which vector, then the lane's lowest bit.
  const float4 other_low = simd_shuffle_xor(low, ushort(1)), other_high = simd_shuffle_xor(high, ushort(1));
  const float4 sum = low + high + other_low + other_high;
  low = sum - 2.0f * other_high;
  high = sum - 2.0f * other_low;
  // Digits 2 and 3: two bits of the lane each.
#pragma unroll
  for (ushort bit = 2; bit < 32; bit *= 4) {
    const ushort opposite = bit * 3;
    const float4 low_pair = low + simd_shuffle_xor(low, bit), high_pair = high + simd_shuffle_xor(high, bit);
    low = low_pair + simd_shuffle_xor(low_pair, ushort(bit * 2)) - 2.0f * simd_shuffle_xor(low, opposite);
    high = high_pair + simd_shuffle_xor(high_pair, ushort(bit * 2)) - 2.0f * simd_shuffle_xor(high, opposite);
  }
}

// Where the lane's values of a simdgroup's group begin in a row.
inline uint row_column(ushort simdgroup, ushort g, ushort lane) {
  return (uint(simdgroup) * kGroups + g) * DIFFUSION_ROTATION + lane * 8u;
}
// Stores a row of `inputs` values times `scale`.
inline void store_row(thread const float4 (&low)[kGroups], thread const float4 (&high)[kGroups], float scale,
                      device bfloat *output, uint inputs, ushort simdgroup, ushort lane) {
#pragma unroll
  for (ushort g = 0; g < kGroups; ++g) {
    const uint c = row_column(simdgroup, g, lane);
    if (c >= inputs) continue;
    store4(output + c, low[g] * scale);
    store4(output + c + 4, high[g] * scale);
  }
}
// Stores a row in int8 and gives what makes up for that, times `scale`. `shared`: a
// value a simdgroup.
inline float store_row(thread const float4 (&low)[kGroups], thread const float4 (&high)[kGroups], float scale,
                       device char *output, uint inputs, threadgroup float *shared, ushort simdgroup,
                       ushort simdgroups, ushort lane) {
  float maximum = 0.0f;
#pragma unroll
  for (ushort g = 0; g < kGroups; ++g) {
    const float4 m = max(abs(low[g]), abs(high[g]));
    maximum = max(maximum, max(max(m.x, m.y), max(m.z, m.w)));
  }
  maximum = simd_max(maximum);
  if (lane == 0) shared[simdgroup] = maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (ushort s = 0; s < simdgroups; ++s) maximum = max(maximum, shared[s]);
  const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
#pragma unroll
  for (ushort g = 0; g < kGroups; ++g) {
    const uint c = row_column(simdgroup, g, lane);
    if (c >= inputs) continue;
    *reinterpret_cast<device char4 *>(output + c) = char4(rint(low[g] * inverse));
    *reinterpret_cast<device char4 *>(output + c + 4) = char4(rint(high[g] * inverse));
  }
  return maximum / 127.0f * scale;
}

template <class Output>
kernel void diffusion_rows(device const float *sums [[buffer(0)]],
                           device const bfloat *values [[buffer(1)]],
                           device const bfloat *weight [[buffer(2)]],
                           device const bfloat *modulation [[buffer(3)]],
                           device const ushort *classes [[buffer(4)]],
                           device Output *output [[buffer(5)]],
                           device float *scales [[buffer(6)]],
                           constant DiffusionRowsParams &p [[buffer(7)]],
                           uint row [[threadgroup_position_in_grid]],
                           ushort simdgroup [[simdgroup_index_in_threadgroup]],
                           ushort simdgroups [[simdgroups_per_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float shared[kMaximumSimdgroups];
  const ulong start = ulong(row) * p.inputs;
  float4 low[kGroups], high[kGroups];
  // The simdgroup's groups, of which those at or past the row's end hold zeros.
  const auto column = [&](ushort g) { return row_column(simdgroup, g, lane); };
#pragma unroll
  for (ushort g = 0; g < kGroups; ++g) {
    const uint c = column(g);
    low[g] = high[g] = 0.0f;
    if (c >= p.inputs) continue;
    low[g] = kValues ? load4(values + start + c) : load4(sums + start + c);
    high[g] = kValues ? load4(values + start + c + 4) : load4(sums + start + c + 4);
  }
  if (kResidual) {
    // The mean over the row of what the lanes hold sums of.
    const auto mean = [&](float sum) {
      sum = simd_sum(sum);
      if (lane == 0) shared[simdgroup] = sum;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum = 0.0f;
      for (ushort s = 0; s < simdgroups; ++s) sum += shared[s];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      return sum / float(p.inputs);
    };
    float sum = 0.0f;
    if (kCentered) {
#pragma unroll
      for (ushort g = 0; g < kGroups; ++g) sum += dot(low[g] + high[g], float4(1.0f));
      const float center = mean(sum);
#pragma unroll
      for (ushort g = 0; g < kGroups; ++g) {
        if (column(g) >= p.inputs) continue;
        low[g] -= center;
        high[g] -= center;
      }
      sum = 0.0f;
    }
#pragma unroll
    for (ushort g = 0; g < kGroups; ++g) sum += dot(low[g], low[g]) + dot(high[g], high[g]);
    const float inverse = rsqrt(mean(sum) + p.epsilon);
    device const bfloat *shift = modulation +
        (ulong(classes[row]) * DIFFUSION_MODULATION_ROWS + p.shift_row) * p.inputs;
    device const bfloat *scale = shift + p.inputs;
#pragma unroll
    for (ushort g = 0; g < kGroups; ++g) {
      const uint c = column(g);
      if (c >= p.inputs) continue;
      low[g] = low[g] * inverse * load4(weight + c) * (1.0f + load4(scale + c)) + load4(shift + c);
      high[g] = high[g] * inverse * load4(weight + c + 4) * (1.0f + load4(scale + c + 4)) + load4(shift + c + 4);
    }
  }
  if (kRotated) {
#pragma unroll
    for (ushort g = 0; g < kGroups; ++g) regular_hadamard_256(low[g], high[g]);
  }
  if constexpr (is_same_v<Output, bfloat>) {
    store_row(low, high, kRotationScale, output + start, p.inputs, simdgroup, lane);
  } else {
    const float scale =
        store_row(low, high, kRotationScale, output + start, p.inputs, shared, simdgroup, simdgroups, lane);
    if (simdgroup || lane) return;
    if (kAne) reinterpret_cast<device half *>(scales)[row] = half(scale * DIFFUSION_ANE_UNIT);
    else scales[row] = scale;
  }
}

// Writes rows of weights in the format of `Stored` (common/gguf_embedding_formats.h)
// as bf16 ones, or as int8 ones that are rotated, with a scale each, in fp32 and as
// the Neural Engine takes it. `input_scales`: what a file has each input multiplied by
// before the weights, which do it themselves here.
template <class Output, class Stored>
kernel void diffusion_written_rows(device const uchar *packed [[buffer(0)]], device Output *output [[buffer(1)]],
                                   device float *scales [[buffer(2)]], device half *ane_scales [[buffer(3)]],
                                   device const bfloat *input_scales [[buffer(4)]],
                                   constant DiffusionRowsParams &p [[buffer(5)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                   ushort simdgroups [[simdgroups_per_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float shared[kMaximumSimdgroups];
  device const uchar *blocks = packed + ulong(row) * (p.inputs / Stored::Weights) * Stored::Bytes;
  device Output *to = output + ulong(row) * p.inputs;
  float4 low[kGroups], high[kGroups];
#pragma unroll
  for (ushort g = 0; g < kGroups; ++g) {
    const uint c = row_column(simdgroup, g, lane);
    low[g] = high[g] = 0.0f;
    if (c >= p.inputs) continue;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      const uint first = c | i, second = first | 4;
      low[g][i] = Stored::decode(blocks + first / Stored::Weights * Stored::Bytes, first);
      high[g][i] = Stored::decode(blocks + second / Stored::Weights * Stored::Bytes, second);
    }
    if (kScaled) {
      low[g] *= load4(input_scales + c);
      high[g] *= load4(input_scales + c + 4);
    }
  }
  if constexpr (is_same_v<Output, bfloat>) {
    store_row(low, high, 1.0f, to, p.inputs, simdgroup, lane);
  } else {
#pragma unroll
    for (ushort g = 0; g < kGroups; ++g) regular_hadamard_256(low[g], high[g]);
    const float scale =
        store_row(low, high, 1.0f / 16.0f, to, p.inputs, shared, simdgroup, simdgroups, lane);
    if (simdgroup || lane) return;
    scales[row] = scale;
    ane_scales[row] = half(scale * DIFFUSION_ANE_UNIT);
  }
}

#define DIFFUSION_ROWS(name, type)                                            \
template [[host_name("diffusion_rows_" #name)]] kernel void                   \
diffusion_rows<type>(device const float *, device const bfloat *,             \
                     device const bfloat *, device const bfloat *,            \
                     device const ushort *, device type *, device float *,    \
                     constant DiffusionRowsParams &, uint, ushort, ushort, ushort);
DIFFUSION_ROWS(int8, char)
DIFFUSION_ROWS(bf16, bfloat)

// The formats of image and video models' files: GGUF's types (diffusion_packed_test
// asks for each that packedType() takes), fp8, NVFP4, and 16-bit numbers among them.
#define DIFFUSION_WRITTEN_ROWS(name, type, format, stored)                    \
template [[host_name("diffusion_written_rows_" #name "_" #format)]] kernel void diffusion_written_rows<type, stored>( \
    device const uchar *, device type *, device float *, device half *, device const bfloat *, \
    constant DiffusionRowsParams &, uint, ushort, ushort, ushort);
#define DIFFUSION_WRITTEN(format, stored)                                     \
DIFFUSION_WRITTEN_ROWS(int8, char, format, stored)                            \
DIFFUSION_WRITTEN_ROWS(bf16, bfloat, format, stored)
DIFFUSION_WRITTEN(q80, GgufEmbedQ80) DIFFUSION_WRITTEN(q6k, GgufEmbedQ6K) DIFFUSION_WRITTEN(q5k, GgufEmbedQ5K)
DIFFUSION_WRITTEN(q4k, GgufEmbedQ4K) DIFFUSION_WRITTEN(q3k, GgufEmbedQ3K) DIFFUSION_WRITTEN(q2k, GgufEmbedQ2K)
DIFFUSION_WRITTEN(q51, GgufEmbedQ51) DIFFUSION_WRITTEN(q50, GgufEmbedQ50) DIFFUSION_WRITTEN(q41, GgufEmbedQ41)
DIFFUSION_WRITTEN(q40, GgufEmbedQ40) DIFFUSION_WRITTEN(iq4xs, GgufEmbedIQ4XS) DIFFUSION_WRITTEN(iq4nl, GgufEmbedIQ4NL)
DIFFUSION_WRITTEN(iq3s, GgufEmbedIQ3S) DIFFUSION_WRITTEN(iq3xxs, GgufEmbedIQ3XXS)
DIFFUSION_WRITTEN(iq2s, GgufEmbedIQ2S) DIFFUSION_WRITTEN(iq2xs, GgufEmbedIQ2XS)
DIFFUSION_WRITTEN(iq2xxs, GgufEmbedIQ2XXS) DIFFUSION_WRITTEN(iq1m, GgufEmbedIQ1M) DIFFUSION_WRITTEN(iq1s, GgufEmbedIQ1S)
DIFFUSION_WRITTEN(q20, GgufEmbedQ20) DIFFUSION_WRITTEN(mxfp4, GgufEmbedMXFP4)
DIFFUSION_WRITTEN(fp8, GgufEmbedFP8) DIFFUSION_WRITTEN(nvfp4, GgufEmbedNVFP4) DIFFUSION_WRITTEN(bf16, GgufEmbedBF16)

// Copies the bf16 keys and values of heads to where they stay for rows after theirs
// (KeyCodes), eight a thread.
kernel void diffusion_attention_keep(device const uint4 *keys [[buffer(0)]], device const uint4 *values [[buffer(1)]],
                                     device uint4 *kept_keys [[buffer(2)]], device uint4 *kept_values [[buffer(3)]],
                                     uint at [[thread_position_in_grid]]) {
  kept_keys[at] = keys[at];
  kept_values[at] = values[at];
}
