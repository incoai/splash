// A DeepSeek-V4.1 decode step's kv and first query projection, their rows' norms and its key lists in one dispatch
// (ops::MatrixNorms): the bits of gguf_matrix_inputs_whole_m16 (linear_gguf_matrix.metal) and of latent_decode_norms
// (kernels/shared/latent_norms.metal) after it.
//
// Nothing here waits for another threadgroup. A tile that has stored its columns of a row arrives at the row's counter,
// and the one that finds all the others there norms the row, in the simdgroup that arrived
// (kernels/common/split_reduce.h). The rows of the two projections have counters of their own, so neither waits for the
// other. Every tile loads the norm's weights before it arrives: they are on their way while the last one's stores and
// arrival are, and the first tiles have brought them into the caches. The key lists need nothing of the matrices and
// are
// one more threadgroup, a simdgroup a row.
//
// The arithmetic is that of the two files, word for word, each under its own file's floating point pragmas; what
// differs is where it runs, and that a row's stores and loads are coherent across threadgroups.
#pragma clang fp reassociate(off)
#include "metal/abi/MatrixNorms.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

namespace matrix_norms {

struct Planes {
  device uchar *w0, *w1, *meta;
};

// gguf_matrix::project_whole, which says why its chains and folds are as they are.
constant constexpr uint kWholeChains = GGUF_COLUMN_SPLITS * GGUF_COLUMN_SPLITS;
constant constexpr uint kWholeSimdgroups = GGUF_INPUTS_THREADS / 32, kWholePasses = kWholeChains / kWholeSimdgroups;
constant constexpr uint kWholeSums = GGUF_INPUTS_ROWS * GGUF_COLUMN_COLUMNS / 32;
constant constexpr uint kWholeHeld = 2 * kWholeChains;
struct WholeShared {
  half2 table[kQuantPairTableEntries];
  float parts[kWholeHeld * GGUF_COLUMN_COLUMNS];
};
static_assert(kWholeSums == 8 && GGUF_FRAGMENT_ROWS == 2 * GGUF_INPUTS_ROWS, "a lane sums eight columns of one row");
static_assert(kWholeSimdgroups * kWholePasses == kWholeChains, "every chain has its simdgroup and pass");
static_assert(GGUF_INPUTS_ROWS <= kWholeSimdgroups, "every row has a simdgroup to norm it");
inline uint whole_chain(uint pass, uint sg) {
  return pass * kWholeSimdgroups + ((pass & 1) != 0 ? kWholeSimdgroups - 1 - sg : sg);
}
inline void project_whole(device const bfloat *input, Planes planes, device coherent(device) bfloat *output,
                          const GgufColumnParams p, uint tile, uint sg, uint lane, threadgroup WholeShared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32, chains = p.splits * GGUF_COLUMN_SPLITS;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS;
  float own[kWholePasses][kWholeSums];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_INPUTS_THREADS);
#pragma unroll
    for (uint pass = 0; pass < kWholePasses; ++pass) {
      const uint chain = whole_chain(pass, sg), split = chain / GGUF_COLUMN_SPLITS;
      if (chain >= chains) continue;
      const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
      matrix_sums<F, GGUF_FRAGMENT_ROWS>(
          input, K, planes.w0, planes.w1, planes.meta, column0, begin + chain % GGUF_COLUMN_SPLITS, end,
          GGUF_COLUMN_SPLITS, shared.table, ushort(lane), [&](ushort, auto elements) __attribute__((always_inline)) {
            elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
              if (row < GGUF_INPUTS_ROWS) own[pass][column / 16 * 4 + column % 4] = v;
            });
          });
    }
  });
  const ushort2 coord = MatmulLaneQuads::at(ushort(lane));
  const uint held = kWholeHeld / chains, x = coord.x, y = coord.y;
  for (uint first = 0; first < p.rows; first += held) {
    const uint end = min(first + held, p.rows);
    if (y >= first && y < end) {
#pragma unroll
      for (uint pass = 0; pass < kWholePasses; ++pass) {
        const uint chain = whole_chain(pass, sg);
        if (chain >= chains) continue;
#pragma unroll
        for (uint i = 0; i < kWholeSums; ++i)
          shared.parts[(chain * held + y - first) * GGUF_COLUMN_COLUMNS + x + 16 * (i / 4) + i % 4] = own[pass][i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = first + tid / GGUF_COLUMN_COLUMNS, column = tid % GGUF_COLUMN_COLUMNS;
    if (row < end) {
      float total = 0.0f;
      for (uint block = 0; block < p.splits; block += 4) {
        float4 sums = float4(0.0f);
#pragma unroll
        for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) {
          float4 parts;
#pragma unroll
          for (uint i = 0; i < 4; ++i)
            parts[i] = block + i < p.splits
                           ? shared.parts[(((block + i) * GGUF_COLUMN_SPLITS + s) * held + row - first) *
                                              GGUF_COLUMN_COLUMNS + column]
                           : 0.0f;
          sums += parts;
        }
#pragma unroll
        for (uint i = 0; i < 4; ++i)
          if (block + i < p.splits) total = p.splits == 1 ? sums[i] : total + sums[i];
      }
      const ulong at = ulong(row) * p.out_stride + p.out_offset + column0 + column;
      output[at] = gguf_epilogue<EpNone, bfloat>(total, input, at);
    }
    if (end < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

} // namespace matrix_norms

// The norms, as latent_norms.metal's file has them: no pragma of its own but its functions'.
#pragma clang fp reassociate(on)

namespace matrix_norms {

constant constexpr float kFp8Max = 448.0f;
// The value of LATENT_INDEX_NONE (metal/abi/LatentIndex.h), which ends a row's selection.
constant constexpr uint kNoGroup = 0xFFFFFFFFu;

// x. `zero` is a parameter that is 0, which the compiler cannot know, so it regroups no sum or product across this.
inline float pinned(float x, uint zero) { return as_type<float>(as_type<uint>(x) ^ zero); }
inline float4 pinned(float4 x, uint zero) { return as_type<float4>(as_type<uint4>(x) ^ uint4(zero)); }

inline float ceil_pow2(float x) {
  int exponent;
  const float mantissa = frexp(x, exponent);
  return ldexp(1.0f, mantissa == 0.5f ? exponent - 1 : exponent);
}
inline float round_e4m3(float x) {
  int exponent;
  frexp(max(fabs(x), 0.015625f), exponent);
  const float step = ldexp(1.0f, exponent - 4);
  return copysign(rint(fabs(x) / step) * step, x);
}

// Four values by the norm's weights and the root mean square, a division for each and outside any loop.
inline float4 weigh(float4 v, float4 weight, float root, uint zero) {
#pragma clang fp contract(off)
  const float4 weighted = v * weight;
  return pinned(float4(weighted.x / root, weighted.y / root, weighted.z / root, weighted.w / root), zero);
}
// Four values on the FP8 grid of `scale`.
inline float fp8(float x, float scale) {
#pragma clang fp contract(off)
  return round_e4m3(clamp(x / scale, -kFp8Max, kFp8Max)) * scale;
}
inline float4 fp8(float4 v, float scale) {
  return float4(fp8(v.x, scale), fp8(v.y, scale), fp8(v.z, scale), fp8(v.w, scale));
}

// Arrives at the counter of row `row` for one of its `tiles` tiles, whose columns are stored, and as the last one runs
// latent_rotate_ahead for the row's bf16 vector of Width values at `base`: normalized, its last Pairs pairs rotated by
// the row's position times their frequencies, and rounded to FP8 where Fp8, by one simdgroup. A lane holds Width / 32
// consecutive values and adds their squares in order. `width` is Width as the parameters give it.
template <uint Width, uint Pairs, bool Fp8>
inline void norm_row(device atomic_uint *arrival, uint tiles, device coherent(device) const bfloat *input,
                     device const float *norm, device const float *frequencies, device const uint *positions,
                     device bfloat *output, uint width, float norm_epsilon, uint zero, uint row, ulong base,
                     uint lane) {
#pragma clang fp contract(off)
  static_assert(Width % 128 == 0, "a lane holds whole vectors of four values");
  static_assert(Pairs == 0 || Pairs == 32, "a lane works out one pair's angle, or none");
  constexpr uint n = Width / 32, kVectors = n / 4;
  static_assert(kVectors == 4 || (kVectors == 10 && !Fp8), "every vector has its line");
  const uint first = lane * n;
  // What no tile writes is loaded before the arrival, the row after it.
  float4 weights[kVectors];
#pragma unroll
  for (uint i = 0; i < kVectors; ++i) weights[i] = *reinterpret_cast<device const float4 *>(norm + first + 4 * i);
  float frequency = 0.0f;
  uint at = 0;
  if constexpr (Pairs != 0) {
    frequency = frequencies[lane];
    at = positions[row];
  }
  if (!split_arrive_last_simdgroup(arrival, tiles, lane)) return;
  bfloat4 raw[kVectors];
#pragma unroll
  for (uint i = 0; i < kVectors; ++i)
    raw[i] = *reinterpret_cast<device coherent(device) const bfloat4 *>(input + base + first + 4 * i);

  float4 v[kVectors];
#pragma unroll
  for (uint i = 0; i < kVectors; ++i) v[i] = float4(raw[i]);
  float squares = 0.0f;
#pragma unroll
  for (uint i = 0; i < n; ++i) squares = pinned(squares + v[i / 4][i % 4] * v[i / 4][i % 4], zero);
  const float root = precise::sqrt(simd_sum(squares) / float(width) + norm_epsilon);
  v[0] = weigh(v[0], weights[0], root, zero);
  v[1] = weigh(v[1], weights[1], root, zero);
  v[2] = weigh(v[2], weights[2], root, zero);
  v[3] = weigh(v[3], weights[3], root, zero);
  if constexpr (kVectors > 4) {
    v[4] = weigh(v[4], weights[4], root, zero);
    v[5] = weigh(v[5], weights[5], root, zero);
    v[6] = weigh(v[6], weights[6], root, zero);
    v[7] = weigh(v[7], weights[7], root, zero);
    v[8] = weigh(v[8], weights[8], root, zero);
    v[9] = weigh(v[9], weights[9], root, zero);
  }
  if constexpr (Pairs != 0) {
    const float position = float(at);
    const float angle = position * frequency;
    const float2 own = float2(precise::cos(angle), precise::sin(angle));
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
  if constexpr (Fp8) {
    constexpr uint block = 32;
    static_assert(n <= block, "a rounding block holds whole lanes");
    float4 largest = float4(0.0f);
#pragma unroll
    for (uint i = 0; i < kVectors; ++i) largest = max(largest, fabs(v[i]));
    float amax = max(max(largest.x, largest.y), max(largest.z, largest.w));
#pragma unroll
    for (uint lanes = 1; lanes < block / n; lanes <<= 1) amax = max(amax, simd_shuffle_xor(amax, ushort(lanes)));
    const float scale = ceil_pow2(precise::divide(max(amax, 1e-4f), kFp8Max));
    v[0] = fp8(v[0], scale);
    v[1] = fp8(v[1], scale);
    v[2] = fp8(v[2], scale);
    v[3] = fp8(v[3], scale);
  }
#pragma unroll
  for (uint i = 0; i < kVectors; ++i)
    *reinterpret_cast<device bfloat4 *>(output + base + first + 4 * i) = bfloat4(v[i]);
  split_release(arrival, lane);
}

// latent_keys_ahead: a row's key list by one simdgroup, its loads under no condition.
inline void list_keys(device const uint *positions, device const uint *selected, device uint *indices,
                      device uint *counts, device const uint *limits, constant LatentAttentionKeysParams &p, uint row,
                      uint lane) {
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

} // namespace matrix_norms

// The grid is gguf_matrix_inputs_whole_m16's, the projections' tiles in turn, then, where the step's key lists go with
// them, one threadgroup of at most kWholeSimdgroups rows. Bindings: those of that kernel; what latent_decode_norms
// reads and writes beside the projections' outputs; the arrival counters [projection][MATRIX_NORMS_ARRIVALS], zero
// before the dispatch and after it; then MatrixNormsParams.
[[max_total_threads_per_threadgroup(GGUF_INPUTS_THREADS)]] kernel void gguf_matrix_inputs_norms_m16(
    device const bfloat *input [[buffer(0)]], device uchar *a0 [[buffer(1)]], device uchar *b0 [[buffer(2)]],
    device uchar *m0 [[buffer(3)]], device coherent(device) bfloat *output0 [[buffer(4)]],
    device uchar *a1 [[buffer(5)]], device uchar *b1 [[buffer(6)]], device uchar *m1 [[buffer(7)]],
    device coherent(device) bfloat *output1 [[buffer(8)]], device const float *kv_norm [[buffer(9)]],
    device const float *frequencies [[buffer(10)]], device const uint *positions [[buffer(11)]],
    device bfloat *latents [[buffer(12)]], device const float *query_norm [[buffer(13)]],
    device bfloat *normalized_query [[buffer(14)]], device const uint *key_positions [[buffer(15)]],
    device const uint *selected [[buffer(16)]], device uint *indices [[buffer(17)]],
    device uint *counts [[buffer(18)]], device const uint *limits [[buffer(19)]],
    device atomic_uint *arrivals [[buffer(20)]], constant MatrixNormsParams &p [[buffer(21)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup matrix_norms::WholeShared shared;
  const uint tiles0 = p.inputs.cols[0] / GGUF_COLUMN_COLUMNS, tiles1 = p.inputs.cols[1] / GGUF_COLUMN_COLUMNS;
  if (group.x >= tiles0 + tiles1) {
    matrix_norms::list_keys(key_positions, selected, indices, counts, limits, p.norms.keys, sg, lane);
    return;
  }
  const uint s = group.x < tiles0 ? 0 : 1, rows = p.inputs.rows;
  const matrix_norms::Planes planes{s ? a1 : a0, s ? b1 : b0, s ? m1 : m0};
  const GgufColumnParams segment{rows, p.inputs.input_size, p.inputs.cols[s], 0, p.inputs.fmt[s], p.inputs.splits[s]};
  device coherent(device) bfloat *output = s ? output1 : output0;
  matrix_norms::project_whole(input, planes, output, segment, group.x - (s ? tiles0 : 0), sg, lane, shared);
  // Simdgroup r arrives for row r. It stored the row's columns itself where project_whole folds all the rows in one
  // round; those of a later round are another simdgroup's stores, which every thread fences before any arrives.
  if (rows > matrix_norms::kWholeHeld / (p.inputs.splits[s] * GGUF_COLUMN_SPLITS)) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_none);
  }
  if (sg >= rows) return;
  device atomic_uint *arrival = arrivals + s * MATRIX_NORMS_ARRIVALS + sg;
  const uint tiles = s ? tiles1 : tiles0;
  if (s == p.window)
    matrix_norms::norm_row<LATENT_ATTENTION_DIM, LATENT_NORMS_PAIRS, true>(
        arrival, tiles, output, kv_norm, frequencies, positions, latents, p.norms.window_width, p.norms.norm_epsilon,
        p.norms.zero, sg, ulong(sg) * LATENT_ATTENTION_DIM, lane);
  else
    matrix_norms::norm_row<LATENT_NORMS_QUERY_WIDTH, 0, false>(
        arrival, tiles, output, query_norm, frequencies, positions, normalized_query, p.norms.query_width,
        p.norms.norm_epsilon, p.norms.zero, sg, ulong(sg) * LATENT_NORMS_QUERY_WIDTH, lane);
}
