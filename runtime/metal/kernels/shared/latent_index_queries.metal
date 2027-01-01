#include "metal/abi/LatentIndex.h"
#include "metal/abi/LatentIndexTiles.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>

using namespace metal;

// The indexer's queries and its heads' weights of a decode step's few rows in one dispatch (LatentIndexQueryParams),
// with the bits of three: the queries' projection and the weights' (gguf_float.metal gguf_float_bf16_f32) and the
// queries' rotation and rounding (latent_rotation.metal latent_rotation_f32 of LATENT_ROUND_FP4_POW2_SCALE without a
// norm). A threadgroup's 32 columns are one rounding block, so that the threads that sum a block's columns rotate and
// round it, and the weights project beside the queries.

namespace latent_queries {

constant constexpr uint kDim = LATENT_INDEX_DIM;
constant constexpr uint kColumns = LATENT_INDEX_QUERY_COLUMNS;
constant constexpr uint kRows = LATENT_INDEX_QUERY_ROWS;
constant constexpr uint kStep = 64;               // inputs a step's eight MMAs multiply
constant constexpr uint kSplits = 8;              // K parts, gguf_float.metal's
constant constexpr uint kTiles = kColumns / 8;    // column tiles, a simdgroup's of each part
constant constexpr uint kChunk = 3;               // steps whose operands a lane loads at once
constant constexpr float kFp4Max = 6.0f;
static_assert(kSplits * kTiles * 32 == LATENT_INDEX_QUERY_THREADS, "a simdgroup a part of a column tile");
static_assert(kRows == 8 && kColumns == 32, "a simdgroup's MMAs hold eight rows, and a threadgroup a rounding block");

// Value i of a run of eight bf16 values.
inline float run_value(uint4 run, uint i) { return float(as_type<bfloat2>(run[i / 2])[i % 2]); }

// Part `part` of the K of columns [column, column + 8) of rows [row0, row0 + 8) as gguf_float.metal project() sums it:
// MMA j of the step from input k multiplies inputs k + 8 i + j over its index i, and even and odd MMAs accumulate
// apart. A lane's operands are runs of eight consecutive values, of kChunk steps loaded together; a query's part has no
// more.
inline float2 part_sums(device const bfloat *inputs, device const bfloat *weights, uint K, uint rows, uint row0,
                        uint column, uint part, uint lane) {
#pragma clang fp reassociate(off)
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint steps = K / kStep, first = part * steps / kSplits, last = (part + 1) * steps / kSplits;
  device const bfloat *w = weights + ulong(column + l.fn) * K + l.fm * 8;
  device const bfloat *x = inputs + ulong(row0 + l.fm) * K + l.fn * 8;
  const bool live = row0 + l.fm < rows;
  float2 acc[2];
  acc[0] = acc[1] = float2(0);
  for (uint at = first; at < last; at += kChunk) {
    uint4 a[kChunk][2], b[kChunk][2];
#pragma unroll
    for (uint i = 0; i < kChunk; ++i) {
      const bool inside = at + i < last;
      const ulong k = ulong(at + i) * kStep;
      device const uint4 *runs = reinterpret_cast<device const uint4 *>(x + k);
      a[i][0] = live && inside ? runs[0] : uint4(0);
      a[i][1] = live && inside ? runs[1] : uint4(0);
      b[i][0] = inside ? *reinterpret_cast<device const uint4 *>(w + k) : uint4(0);
      b[i][1] = inside ? *reinterpret_cast<device const uint4 *>(w + K + k) : uint4(0);
    }
#pragma unroll
    for (uint i = 0; i < kChunk; ++i) {
      if (at + i >= last) continue;
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<float>(acc[j % 2], float2(run_value(a[i][0], j), run_value(a[i][1], j)),
                                 float2(run_value(b[i][0], j), run_value(b[i][1], j)));
    }
  }
  return acc[0] + acc[1];
}

// The lane that holds row `row` and columns `column` and the next of an MMA's destination (sgmatrix::lane_map).
inline uint lane_of(uint row, uint column) {
  return ((row & 4) << 2) | ((column & 4) << 1) | ((row & 3) << 1) | ((column >> 1) & 1);
}
// The parts' sum in their order.
inline float2 total_of(threadgroup const float2 *parts, uint tile, uint lane) {
#pragma clang fp reassociate(off)
  float2 total = float2(0);
  for (uint s = 0; s < kSplits; ++s) total += parts[(s * kTiles + tile) * 32 + lane];
  return total;
}

// latent_rotation.metal's, of the same names.
inline float latent_ceil_pow2(float x) {
  int exponent;
  const float mantissa = frexp(x, exponent);
  return ldexp(1.0f, mantissa == 0.5f ? exponent - 1 : exponent);
}
inline float latent_round_e2m1(float x) {
  const float magnitude = fabs(x);
  const float step = magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
  return copysign(rint(magnitude / step) * step, x);
}
// A pair of a rounding block's, sixteen lanes a block: rotated by `angle`, if it `turns`, and rounded as
// latent_rotation.metal latent_rotate() does.
inline bfloat2 rounded_pair(float2 pair, bool turns, float position, float frequency) {
#pragma clang fp contract(off)
  float v[2] = {pair.x, pair.y};
  if (turns) {
    const float angle = position * frequency;
    const float cosine = precise::cos(angle), sine = precise::sin(angle);
    const float even = v[0], odd = v[1];
    v[0] = even * cosine - odd * sine;
    v[1] = even * sine + odd * cosine;
  }
  float amax = 0.0f;
#pragma unroll
  for (uint i = 0; i < 2; ++i) amax = max(amax, fabs(v[i]));
#pragma unroll
  for (uint lanes = 1; lanes < kColumns / 2; lanes <<= 1) amax = max(amax, simd_shuffle_xor(amax, ushort(lanes)));
  const float ratio = precise::divide(max(amax, kFp4Max * 0x1p-126f), kFp4Max);
  const float scale = latent_ceil_pow2(ratio);
#pragma unroll
  for (uint i = 0; i < 2; ++i) v[i] = latent_round_e2m1(clamp(precise::divide(v[i], scale), -kFp4Max, kFp4Max)) * scale;
  return bfloat2(bfloat(v[0]), bfloat(v[1]));
}

} // namespace latent_queries

// latents [rows][query_inputs] through `projection` into the queries [rows][heads][LATENT_INDEX_DIM], and normalized
// [rows][weight_inputs] through `head_rows` into the weights [rows][heads]. Grid ((heads + heads * LATENT_INDEX_DIM) /
// LATENT_INDEX_QUERY_COLUMNS, ceil(rows / 8)), the weights' threadgroups first: their K is the longest.
[[max_total_threads_per_threadgroup(LATENT_INDEX_QUERY_THREADS)]] kernel void latent_index_queries(
    device const bfloat *latents [[buffer(0)]], device const bfloat *projection [[buffer(1)]],
    device const float *frequencies [[buffer(2)]], device const uint *positions [[buffer(3)]],
    device bfloat *queries [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
    device const bfloat *head_rows [[buffer(6)]], device float *weights [[buffer(7)]],
    constant LatentIndexQueryParams &p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace latent_queries;
  threadgroup float2 parts[LATENT_INDEX_QUERY_THREADS];
  const uint heads_groups = p.heads / kColumns, row0 = group.y * kRows;
  const bool scales = group.x < heads_groups;
  const uint column = (scales ? group.x : group.x - heads_groups) * kColumns;
  parts[sg * 32 + lane] =
      part_sums(scales ? normalized : latents, scales ? head_rows : projection,
                scales ? p.weight_inputs : p.query_inputs, p.rows, row0, column + sg % kTiles * 8, sg / kTiles, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A row's pairs of columns in sixteen lanes, two rows a simdgroup.
  if (sg >= kRows / 2) return;
  const uint line = 2 * sg + (lane >> 4), row = row0 + line, pair = 2 * (lane & 15);
  const float2 total = total_of(parts, pair / 8, lane_of(line, pair % 8));
  const bool live = row < p.rows;
  if (scales) {
    if (live) {
      device float *out = weights + ulong(row) * p.heads + column + pair;
      out[0] = total.x;
      out[1] = total.y;
    }
    return;
  }
  const uint head = column / kDim, at = column % kDim + pair, tail = kDim - 2 * p.rope_pairs;
  const bool turns = at >= tail;
  const float position = float(positions[live ? row : 0]), frequency = frequencies[turns ? (at - tail) / 2 : 0];
  const bfloat2 rounded = rounded_pair(total, turns, position, frequency);
  if (live) {
    device bfloat *out = queries + (ulong(row) * p.heads + head) * kDim + at;
    out[0] = rounded.x;
    out[1] = rounded.y;
  }
}
