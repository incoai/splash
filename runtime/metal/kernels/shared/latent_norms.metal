#include "metal/abi/LatentNorms.h"

#include <metal_stdlib>

using namespace metal;

// DeepSeek-V4.1's small norms, rotations and key lists for a decode step's few rows: the bits of latent_rotation.metal
// and latent_attention_keys, with every load of a row in flight before its arithmetic. The widths are constants, so a
// lane's values stay in registers, and a rotation's 32 angles are worked out one a lane.
//
// latent_rotation.metal says v * (1 / root) * norm, root the square root of the mean square. Its compiled form is (v *
// norm) / root, one fast division: the optimizer folds the inverse into it. Here that fold need not happen and other
// bits would come out, so the compiled form is written, a division for each value and outside any loop: an optimizer
// takes a loop's divisions by one value out of it as multiplications by its inverse.

constant constexpr float kFp8Max = 448.0f;
constant constexpr float kFp4Max = 6.0f;

// The value of LATENT_INDEX_NONE (metal/abi/LatentIndex.h), which ends a row's selection.
constant constexpr uint kNoGroup = 0xFFFFFFFFu;

// x. `zero` is a parameter that is 0, which the compiler cannot know, so it regroups no sum or product across this, as
// it cannot across the array in which latent_rotation.metal keeps its values.
inline float pinned(float x, uint zero) { return as_type<float>(as_type<uint>(x) ^ zero); }
inline float4 pinned(float4 x, uint zero) { return as_type<float4>(as_type<uint4>(x) ^ uint4(zero)); }

// latent_rotation.metal's grids, word for word.
inline float ahead_ceil_pow2(float x) {
  int exponent;
  const float mantissa = frexp(x, exponent);
  return ldexp(1.0f, mantissa == 0.5f ? exponent - 1 : exponent);
}
inline float ahead_round_e4m3(float x) {
  int exponent;
  frexp(max(fabs(x), 0.015625f), exponent);
  const float step = ldexp(1.0f, exponent - 4);
  return copysign(rint(fabs(x) / step) * step, x);
}
inline float ahead_round_e2m1(float x) {
  const float magnitude = fabs(x);
  const float step = magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
  return copysign(rint(magnitude / step) * step, x);
}

// Four values by the norm's weights and the root mean square.
inline float4 ahead_weigh(float4 v, float4 weight, float root, uint zero) {
#pragma clang fp contract(off)
  const float4 weighted = v * weight;
  return pinned(float4(weighted.x / root, weighted.y / root, weighted.z / root, weighted.w / root), zero);
}
// Four values on the FP8 grid of `scale`.
inline float ahead_fp8(float x, float scale) {
#pragma clang fp contract(off)
  return ahead_round_e4m3(clamp(x / scale, -kFp8Max, kFp8Max)) * scale;
}
inline float4 ahead_fp8(float4 v, float scale) {
  return float4(ahead_fp8(v.x, scale), ahead_fp8(v.y, scale), ahead_fp8(v.z, scale), ahead_fp8(v.w, scale));
}

// latent_rotate for the vector of Width values at `base`, one simdgroup. As there, a lane holds Width / 32 consecutive
// values and adds their squares in order. `width` is Width as the parameters give it.
template <typename In, uint Width, uint Pairs, uint Rounding, bool Normalize, bool Save>
inline void latent_rotate_ahead(device const In *input, device const float *norm, device const float *frequencies,
                                device const uint *positions, device bfloat *output, device bfloat *normalized,
                                uint width, float norm_epsilon, uint inverse, uint zero, uint row, ulong base,
                                uint lane) {
#pragma clang fp contract(off)
  static_assert(Width % 128 == 0, "a lane holds whole vectors of four values");
  static_assert(Pairs == 0 || Pairs == 32, "a lane works out one pair's angle, or none");
  constexpr uint n = Width / 32, kVectors = n / 4;
  const uint first = lane * n;
  vec<In, 4> raw[kVectors];
  float4 weights[kVectors];
#pragma unroll
  for (uint i = 0; i < kVectors; ++i)
    raw[i] = *reinterpret_cast<device const vec<In, 4> *>(input + base + first + 4 * i);
  if constexpr (Normalize) {
#pragma unroll
    for (uint i = 0; i < kVectors; ++i) weights[i] = *reinterpret_cast<device const float4 *>(norm + first + 4 * i);
  }
  float frequency = 0.0f;
  uint at = 0;
  if constexpr (Pairs != 0) {
    frequency = frequencies[lane];
    at = positions[row];
  }

  float4 v[kVectors];
#pragma unroll
  for (uint i = 0; i < kVectors; ++i) v[i] = float4(raw[i]);
  if constexpr (Normalize) {
    float squares = 0.0f;
#pragma unroll
    for (uint i = 0; i < n; ++i) squares = pinned(squares + v[i / 4][i % 4] * v[i / 4][i % 4], zero);
    const float root = precise::sqrt(simd_sum(squares) / float(width) + norm_epsilon);
    static_assert(kVectors == 1 || kVectors == 4 || kVectors == 10, "every vector has its line");
    v[0] = ahead_weigh(v[0], weights[0], root, zero);
    if constexpr (kVectors > 1) {
      v[1] = ahead_weigh(v[1], weights[1], root, zero);
      v[2] = ahead_weigh(v[2], weights[2], root, zero);
      v[3] = ahead_weigh(v[3], weights[3], root, zero);
    }
    if constexpr (kVectors > 4) {
      v[4] = ahead_weigh(v[4], weights[4], root, zero);
      v[5] = ahead_weigh(v[5], weights[5], root, zero);
      v[6] = ahead_weigh(v[6], weights[6], root, zero);
      v[7] = ahead_weigh(v[7], weights[7], root, zero);
      v[8] = ahead_weigh(v[8], weights[8], root, zero);
      v[9] = ahead_weigh(v[9], weights[9], root, zero);
    }
    if constexpr (Save) {
#pragma unroll
      for (uint i = 0; i < kVectors; ++i)
        *reinterpret_cast<device bfloat4 *>(normalized + base + first + 4 * i) = bfloat4(v[i]);
    }
  }
  if constexpr (Pairs != 0) {
    const float position = float(at);
    const float angle = position * frequency;
    const float cosine = precise::cos(angle), sine = inverse ? -precise::sin(angle) : precise::sin(angle);
    const float2 own = float2(cosine, sine);
    // The vector's last 2 * Pairs values are pair by pair on its last lanes, pair j at the lanes' values 2j and 2j + 1;
    // lane j worked out its angle.
    const bool turns = lane >= 32 - 2 * Pairs / n;
#pragma unroll
    for (uint k = 0; k < n / 2; ++k) {
      const float2 turn = simd_shuffle(own, ushort((lane * (n / 2) + k) % 32));
      const uint i = k / 2, c = 2 * (k % 2);
      const float even = v[i][c], odd = v[i][c + 1];
      const float turned_even = even * turn.x - odd * turn.y;
      const float turned_odd = even * turn.y + odd * turn.x;
      v[i][c] = turns ? turned_even : even;
      v[i][c + 1] = turns ? turned_odd : odd;
    }
#pragma unroll
    for (uint i = 0; i < kVectors; ++i) v[i] = pinned(v[i], zero);
  }
  if constexpr (Rounding != LATENT_ROUND_NONE) {
    constexpr uint block = Rounding == LATENT_ROUND_FP4_E4M3_SCALE ? 16 : 32;
    static_assert(n <= block, "a rounding block holds whole lanes");
    float4 largest = float4(0.0f);
#pragma unroll
    for (uint i = 0; i < kVectors; ++i) largest = max(largest, fabs(v[i]));
    float amax = max(max(largest.x, largest.y), max(largest.z, largest.w));
#pragma unroll
    for (uint lanes = 1; lanes < block / n; lanes <<= 1) amax = max(amax, simd_shuffle_xor(amax, ushort(lanes)));
    if constexpr (Rounding == LATENT_ROUND_FP8) {
      const float scale = ahead_ceil_pow2(precise::divide(max(amax, 1e-4f), kFp8Max));
      static_assert(kVectors == 4, "every vector has its line");
      v[0] = ahead_fp8(v[0], scale);
      v[1] = ahead_fp8(v[1], scale);
      v[2] = ahead_fp8(v[2], scale);
      v[3] = ahead_fp8(v[3], scale);
    } else {
      constexpr bool e4m3 = Rounding == LATENT_ROUND_FP4_E4M3_SCALE;
      const float floor = e4m3 ? kFp4Max * 0x1p-9f : kFp4Max * 0x1p-126f;
      const float ratio = precise::divide(max(amax, floor), kFp4Max);
      const float scale = e4m3 ? ahead_round_e4m3(ratio) : ahead_ceil_pow2(ratio);
#pragma unroll
      for (uint i = 0; i < n; ++i)
        v[i / 4][i % 4] =
            ahead_round_e2m1(clamp(precise::divide(v[i / 4][i % 4], scale), -kFp4Max, kFp4Max)) * scale;
    }
  }
#pragma unroll
  for (uint i = 0; i < kVectors; ++i)
    *reinterpret_cast<device bfloat4 *>(output + base + first + 4 * i) = bfloat4(v[i]);
}

// latent_attention_keys for one row by one simdgroup: its position, its lane's limit and its line of
// LATENT_NORMS_SELECTED groups at once, then the same entries. The loads stand under no condition, which would make
// each wait for those before it: with p.selected 0 the line is read and not used, and without a limit the first word of
// `limits`.
inline void latent_keys_ahead(device const uint *positions, device const uint *selected, device uint *indices,
                              device uint *counts, device const uint *limits, constant LatentAttentionKeysParams &p,
                              uint row, uint lane) {
  constexpr uint kVectors = LATENT_NORMS_SELECTED / 128;
  if (row >= p.rows) return;
  const uint position = positions[row], limit = limits[p.limited ? p.lane : 0];
  device const uint *line = selected + ulong(row) * LATENT_NORMS_SELECTED;
  uint4 groups[kVectors];
#pragma unroll
  for (uint i = 0; i < kVectors; ++i)
    groups[i] = *reinterpret_cast<device const uint4 *>(line + 4 * (32 * i + lane));
  if (p.limited && row >= limit) {
    if (lane == 0) counts[row] = 0;
    return;
  }
  uint count = 0;
#pragma unroll
  for (uint i = 0; i < 4 * kVectors; ++i) count += groups[i / 4][i % 4] != kNoGroup;
  const uint total = simd_sum(p.selected ? count : 0u), window = min(p.window, position + 1);
  device uint *out = indices + ulong(row) * p.key_stride;
  for (uint i = lane; i < window; i += 32) {
    const uint key = position + 1 - window + i;
    const uint slot = !p.split ? key % p.ring : key < p.committed ? key % p.ring : p.ring + key - p.committed;
    out[i] = slot | LATENT_ATTENTION_WINDOW_KEY;
  }
#pragma unroll
  for (uint i = 0; i < 4 * kVectors; ++i) {
    const uint entry = 4 * (32 * (i / 4) + lane) + i % 4, group = groups[i / 4][i % 4];
    if (entry < total) out[window + entry] = p.ratio ? (group + 1) * p.ratio - 1 : group;
  }
  if (lane == 0) counts[row] = window + total;
}

// A row's window latent, query latent and key list, a threadgroup of one simdgroup each. None reads what another
// writes.
kernel void latent_decode_norms(device const bfloat *kv [[buffer(0)]], device const float *kv_norm [[buffer(1)]],
                                device const float *frequencies [[buffer(2)]],
                                device const uint *positions [[buffer(3)]], device bfloat *latents [[buffer(4)]],
                                device const bfloat *query [[buffer(5)]],
                                device const float *query_norm [[buffer(6)]],
                                device bfloat *normalized_query [[buffer(7)]],
                                device const uint *key_positions [[buffer(8)]],
                                device const uint *selected [[buffer(9)]], device uint *indices [[buffer(10)]],
                                device uint *counts [[buffer(11)]], device const uint *limits [[buffer(12)]],
                                constant LatentNormsParams &p [[buffer(13)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint job = p.first_job + group.x, row = group.y;
  if (job == LATENT_NORMS_KEYS) {
    latent_keys_ahead(key_positions, selected, indices, counts, limits, p.keys, row, lane);
    return;
  }
  if (row >= p.rows) return;
  if (job == LATENT_NORMS_WINDOW)
    latent_rotate_ahead<bfloat, LATENT_ATTENTION_DIM, LATENT_NORMS_PAIRS, LATENT_ROUND_FP8, true, false>(
        kv, kv_norm, frequencies, positions, latents, latents, p.window_width, p.norm_epsilon, 0, p.zero, row,
        ulong(row) * LATENT_ATTENTION_DIM, lane);
  else
    latent_rotate_ahead<bfloat, LATENT_NORMS_QUERY_WIDTH, 0, LATENT_ROUND_NONE, true, false>(
        query, query_norm, frequencies, positions, normalized_query, normalized_query, p.query_width, p.norm_epsilon,
        0, p.zero, row, ulong(row) * LATENT_NORMS_QUERY_WIDTH, lane);
}

// latent_rotation_f32 at the shapes of a decode step, a simdgroup per vector: the attention's output rotated back
// (FP8), and the indexer's queries and its keys, which are normalized (FP4 by a power of two).
template <uint Width, uint Rounding, bool Normalize>
kernel void latent_rotation_ahead(device const float *input [[buffer(0)]], device const float *norm [[buffer(1)]],
                                  device const float *frequencies [[buffer(2)]],
                                  device const uint *positions [[buffer(3)]], device bfloat *output [[buffer(4)]],
                                  constant LatentRotationAheadParams &p [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, vector = group.y;
  if (row >= p.rotation.rows || vector >= p.rotation.vectors) return;
  latent_rotate_ahead<float, Width, LATENT_NORMS_PAIRS, Rounding, Normalize, false>(
      input, norm, frequencies, positions, output, output, p.rotation.width, p.rotation.norm_epsilon,
      p.rotation.inverse, p.zero, row, (ulong(row) * p.rotation.vectors + vector) * Width, lane);
}
using LatentRotationAhead = void(device const float *, device const float *, device const float *,
                                 device const uint *, device bfloat *, constant LatentRotationAheadParams &, uint2,
                                 uint);
template [[host_name("latent_rotation_ahead_back")]]
kernel LatentRotationAhead latent_rotation_ahead<LATENT_ATTENTION_DIM, LATENT_ROUND_FP8, false>;
template [[host_name("latent_rotation_ahead_index_query")]]
kernel LatentRotationAhead latent_rotation_ahead<LATENT_NORMS_INDEX_WIDTH, LATENT_ROUND_FP4_POW2_SCALE, false>;
template [[host_name("latent_rotation_ahead_index_key")]]
kernel LatentRotationAhead latent_rotation_ahead<LATENT_NORMS_INDEX_WIDTH, LATENT_ROUND_FP4_POW2_SCALE, true>;

// latent_rotation_normalized_f32 for a KV source's compressed latents: FP4 by an E4M3 scale, and the normalized values
// the index key is projected from.
kernel void latent_rotation_ahead_group(device const float *input [[buffer(0)]],
                                        device const float *norm [[buffer(1)]],
                                        device const float *frequencies [[buffer(2)]],
                                        device const uint *positions [[buffer(3)]],
                                        device bfloat *output [[buffer(4)]],
                                        device bfloat *normalized [[buffer(5)]],
                                        constant LatentRotationAheadParams &p [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, vector = group.y;
  if (row >= p.rotation.rows || vector >= p.rotation.vectors) return;
  latent_rotate_ahead<float, LATENT_ATTENTION_DIM, LATENT_NORMS_PAIRS, LATENT_ROUND_FP4_E4M3_SCALE, true, true>(
      input, norm, frequencies, positions, output, normalized, p.rotation.width, p.rotation.norm_epsilon,
      p.rotation.inverse, p.zero, row, (ulong(row) * p.rotation.vectors + vector) * LATENT_ATTENTION_DIM, lane);
}
