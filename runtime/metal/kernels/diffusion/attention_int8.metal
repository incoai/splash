// Attention of a sequence over itself, and over a run of keys before its own,
// in int8 on GPUs with matrix units (metal/abi/Diffusion.h): softmax(q k^T
// scale) v of heads of 128 dimensions, bf16 [head][row][dimension] in, bf16
// [row][head][dimension] out. A head of 256 lies as two planes of 128, each in
// the place of a head: diffusion_attention_int8 alone, which adds up their
// scores, takes them for one.
//   diffusion_attention_ranges, diffusion_attention_means  each head's mean
//                                 key and value, and the scales of its values
//   diffusion_attention_quantize  queries, one scale a row; keys less their
//                                 mean, one scale a tile of keys, both rotated
//                                 by a Hadamard matrix of 128; values less
//                                 their mean, one scale a dimension
//   diffusion_attention_int8      scores and sums over a run of keys, both
//                                 in int32
// Values and probabilities are unsigned codes, for a probability to have all
// eight bits; a value's is DIFFUSION_ATTENTION_ZERO above it.
// A query's score against the mean key is the same for every key, and
// probabilities sum to one, so nothing is lost with the means, and the
// rotation changes no score: they only spend the int8 range on what tells the
// rows apart.
#include "metal/kernels/diffusion/int8.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/diffusion/load_four.h"

constant uint kBefore [[function_constant(DIFFUSION_ATTENTION_CONSTANT_BEFORE)]];
constant uint kAfter [[function_constant(DIFFUSION_ATTENTION_CONSTANT_AFTER)]];
constant uint kEnded [[function_constant(DIFFUSION_ATTENTION_CONSTANT_ENDED)]];
constant uint kPlanes [[function_constant(DIFFUSION_ATTENTION_CONSTANT_PLANES)]];
constant bool kTwoPlanes = kPlanes == 2;
constant uint kOrderedConstant [[function_constant(DIFFUSION_ATTENTION_CONSTANT_ORDERED)]];
constant bool kOrdered = kOrderedConstant != 0;

constant constexpr int kDimensions = DIFFUSION_ATTENTION_HEAD, kKeys = DIFFUSION_ATTENTION_KEYS;

constant constexpr DiffusionRange kNoRange{0.0f, INFINITY, -INFINITY};

// Grid {chunks, heads, 2}, a thread a dimension: z = 0 the keys, z = 1 the
// values, each over a chunk of rows.
kernel void diffusion_attention_ranges(device const bfloat *keys [[buffer(0)]],
                                       device const bfloat *values [[buffer(1)]],
                                       device DiffusionRange *ranges [[buffer(2)]],
                                       constant DiffusionAttentionParams &p [[buffer(3)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       ushort dimension [[thread_index_in_threadgroup]]) {
  const uint chunk = (p.rows + DIFFUSION_ATTENTION_CHUNKS - 1) / DIFFUSION_ATTENTION_CHUNKS;
  const uint end = min(p.rows, (group.x + 1) * chunk);
  device const bfloat *from = (group.z ? values : keys) + ulong(group.y) * p.head_rows * kDimensions + dimension;
  DiffusionRange range = kNoRange;
  for (uint row = group.x * chunk; row < end; ++row) {
    const float value = float(from[ulong(row) * kDimensions]);
    range.sum += value;
    range.least = min(range.least, value);
    range.greatest = max(range.greatest, value);
  }
  ranges[((group.z * p.heads + group.y) * DIFFUSION_ATTENTION_CHUNKS + group.x) * kDimensions + dimension] = range;
}

// Grid {heads, 2}, a thread a dimension. A value's scale is that of a code.
kernel void diffusion_attention_means(device const DiffusionRange *ranges [[buffer(0)]],
                                      device float *means [[buffer(1)]],
                                      device float *value_scales [[buffer(2)]],
                                      constant DiffusionAttentionParams &p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      ushort dimension [[thread_index_in_threadgroup]]) {
  const uint head = group.y * p.heads + group.x;
  DiffusionRange range = kNoRange;
  for (uint chunk = 0; chunk < DIFFUSION_ATTENTION_CHUNKS; ++chunk) {
    const DiffusionRange of = ranges[(head * DIFFUSION_ATTENTION_CHUNKS + chunk) * kDimensions + dimension];
    range.sum += of.sum;
    range.least = min(range.least, of.least);
    range.greatest = max(range.greatest, of.greatest);
  }
  const float mean = range.sum / float(p.rows);
  means[head * kDimensions + dimension] = mean;
  if (group.y)
    value_scales[group.x * kDimensions + dimension] = max(range.greatest - mean, mean - range.least) / 127.0f;
}

inline float largest(float4 x) {
  x = abs(x);
  return simd_max(max(max(x.x, x.y), max(x.z, x.w)));
}

// Grid {tiles of keys, heads, 3}, eight simdgroups of four rows: z = 0 the
// queries, z = 1 the keys, z = 2 the values. Rows past the sequence are zeros.
// The query scale takes both rotations' factors and the scores' own. An order
// says which row a place takes.
kernel void diffusion_attention_quantize(
    device const bfloat *queries [[buffer(0)]], device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]], device const float *means [[buffer(3)]],
    device const float *value_scales [[buffer(4)]], device char *query_codes [[buffer(5)]],
    device char *key_codes [[buffer(6)]], device uchar *value_codes [[buffer(7)]],
    device float *query_scales [[buffer(8)]], device float *key_scales [[buffer(9)]],
    device const float *before_means [[buffer(10)]], device float *before_weights [[buffer(11)]],
    constant DiffusionAttentionParams &p [[buffer(12)]],
    device const uint *order [[buffer(13), function_constant(kOrdered)]],
    device const uint *orders [[buffer(14), function_constant(kOrdered)]], uint3 group [[threadgroup_position_in_grid]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Simdgroups = 8, Rows = kKeys / Simdgroups;
  threadgroup float shared[Simdgroups];
  const bool key = group.z == 1, value = group.z == 2;
  const ulong head = ulong(group.y) * p.head_rows, first = head * kDimensions + 4 * lane;
  const uint dimension = 4 * lane;
  device const float *mean_of = means + (value ? p.heads + group.y : group.y) * kDimensions + dimension;
  const float4 mean = group.z ? load4(mean_of) : 0.0f;
  device const bfloat *source = (value ? values : key ? keys : queries) + first;
  device char *codes = (key ? key_codes : query_codes) + first;
  float4 rows[Rows], inverses[Rows];
  float range = 0.0f;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    const uint place = group.x * kKeys + simdgroup * Rows + r,
               row = kOrdered ? order[orders[group.y] * p.head_rows + place] : place;
    rows[r] = row < p.rows ? load4(source + row * kDimensions) - mean : 0.0f;
    if (value) {
      const float4 scale = load4(value_scales + group.y * kDimensions + dimension);
      inverses[r] = select(1.0f / scale, 0.0f, scale == 0.0f);
      continue;
    }
    // The scores of the run before leave out another mean key than the own
    // ones: its weight starts at what that takes from them.
    if (kBefore && !key) {
      const float4 more = load4(before_means + group.y * kDimensions + dimension) - load4(mean_of);
      const float score = simd_sum(dot(rows[r], more)) * p.scale;
      if (lane == 0) before_weights[head + place] = score;
    }
    // Without its factor of 1 / sqrt(128).
    rows[r] = hadamard32(hadamard4(rows[r]), lane);
    const float most = largest(rows[r]);
    range = max(range, most);
    inverses[r] = most > 0.0f ? 127.0f / most : 0.0f;
    if (!key && lane == 0) query_scales[head + place] = most / 127.0f * p.scale / float(kDimensions);
  }
  if (key) {
    if (lane == 0) shared[simdgroup] = range;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort s = 0; s < Simdgroups; ++s) range = max(range, shared[s]);
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) inverses[r] = range > 0.0f ? 127.0f / range : 0.0f;
    if (simdgroup == 0 && lane == 0) key_scales[ulong(group.y) * (p.head_rows / kKeys) + group.x] = range / 127.0f;
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    const uint at = (group.x * kKeys + simdgroup * Rows + r) * kDimensions;
    const float4 code = rint(rows[r] * inverses[r]);
    if (value)
      *reinterpret_cast<device uchar4 *>(value_codes + first + at) = uchar4(code + float(DIFFUSION_ATTENTION_ZERO));
    else
      *reinterpret_cast<device char4 *>(codes + at) = char4(code);
  }
}

// Grid {tiles of query rows x heads}, a head after another. In a grid of two
// dimensions the threadgroups side by side take different heads, each reading
// its own keys and values from memory: 8056 rows of 56 heads then took a
// 12-core M6 100 ms, against 62.
//
// What holds the matmuls up is reading their keys and values. So while it
// computes a tile of keys, a threadgroup copies the next one into its memory,
// for both simdgroups. The barrier this takes keeps them together, so that one
// finds the other's values in the cache. 37,763 rows of 14 heads then took the
// M6 351 ms, against 384 with each simdgroup reading its own keys.
//
// Keys before the rows' own are a run of their own, a dispatch before that of
// the own ones, with a mean, scales and a greatest score of their own: a key
// among them that takes nearly all of a row, as one of a prompt's can, then
// leaves the others their codes. The run leaves its output and, for each row,
// its weight, the log2 of the sum of its exponentials, by which the own run
// joins the two.
//
// Of a head of two planes a tile runs over the keys of the one and of the other,
// then over their values. Each plane's scores have scales of their own, and one
// share comes of both.
kernel void diffusion_attention_int8(device int8_t *query_codes [[buffer(0)]],
                                     device const uint4 *key_codes [[buffer(1)]],
                                     device uint8_t *value_codes [[buffer(2)]],
                                     device const float *query_scales [[buffer(3)]],
                                     device const float *key_scales [[buffer(4)]],
                                     device const float *value_scales [[buffer(5)]],
                                     device const float *means [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                     device float *before_weights [[buffer(8)]],
                                     device const uint *ends [[buffer(9)]],
                                     constant DiffusionAttentionParams &p [[buffer(10)]],
                                     uint index [[threadgroup_position_in_grid]],
                                     ushort member [[thread_index_in_threadgroup]],
                                     ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Threads = 2 * DIFFUSION_ATTENTION_ROWS, TileWords = kKeys * kDimensions / sizeof(uint4);
  const uint row_tiles = (p.rows + DIFFUSION_ATTENTION_ROWS - 1) / DIFFUSION_ATTENTION_ROWS,
             head = index / row_tiles * kPlanes;
  const int row0 = int(index % row_tiles * DIFFUSION_ATTENTION_ROWS) + simdgroup * DIFFUSION_ATTENTION_QUERIES;
  const ulong head_row = ulong(head) * p.head_rows, head_key = ulong(head) * p.head_keys;
  const auto rows_from = [&](auto codes, uint rows) {
    return DiffusionMatrix<remove_reference_t<decltype(*codes)>>(codes, dextents<int, 2>(kDimensions, int(rows)),
                                                                 array<int, 2>{1, kDimensions});
  };
  // The keys of a step: of a tile, or of one of its planes.
  threadgroup uint4 staged_keys[2][TileWords];
  const auto stage = [&](int step) {
    const uint tile = step % kPlanes * (p.head_keys / kKeys) + step / kPlanes;
    device const uint4 *from = key_codes + (head_key / kKeys + tile) * TileWords;
    // Counted, to unroll: a loop from `member` by Threads took the kernel 10%
    // longer.
#pragma unroll
    for (ushort i = 0; i < TileWords / Threads; ++i) {
      const ushort at = member + i * Threads;
      staged_keys[step % 2][at] = from[at];
    }
  };
  const auto staged = [&](int step) {
    return tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
               reinterpret_cast<threadgroup int8_t *>(staged_keys[step % 2]), dextents<int, 2>(kDimensions, kKeys),
               array<int, 2>{1, kDimensions})
        .template slice<kDimensions, kKeys>(0, 0);
  };
  stage(0);
  auto values = rows_from(value_codes + head_key * kDimensions, p.head_keys);
  auto second_values = rows_from(value_codes + (head_key + p.head_keys) * kDimensions, p.head_keys);
  DiffusionScore score;
  DiffusionAttend attend_values;
  const auto load = [&](thread auto &query, ulong row) {
    auto tile = rows_from(query_codes + row * kDimensions, p.head_rows)
                    .template slice<kDimensions, DIFFUSION_ATTENTION_QUERIES>(0, row0);
    query.load(tile);
  };
  auto query = score.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto second_query = score.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  load(query, head_row);
  if (kTwoPlanes) load(second_query, head_row + p.head_rows);
  DiffusionShares shares;
  DiffusionSums sums, second_sums;
#pragma unroll
  for (ushort i = 0; i < kDiffusionSums; ++i) {
    sums[i] = 0;
    if (kTwoPlanes) second_sums[i] = 0;
  }
  // Of the lane's two rows, the scale of a score.
  const ulong lane_row = head_row + row0 + diffusion_first_row(lane);
  const auto scale_of = [&](ulong row) { return float2(query_scales[row], query_scales[row + 8]); };
  const float2 scale = scale_of(lane_row), second_scale = kTwoPlanes ? scale_of(lane_row + p.head_rows) : 0.0f;
  DiffusionInt8Rows lane_rows{-INFINITY};
  device const float *scales = key_scales + head_key / kKeys;
  // Where the keys end that a row attends: for the threadgroup's last row and
  // for the lane's two.
  const auto end_of = [&](uint row) { return kEnded ? int(ends[min(row, p.rows - 1)]) : int(p.keys); };
  const uint first_row = row0 + diffusion_first_row(lane);
  const int tiles = (end_of((index % row_tiles + 1) * DIFFUSION_ATTENTION_ROWS - 1) + kKeys - 1) / kKeys;
  const int2 row_ends = int2(end_of(first_row), end_of(first_row + 8));
  const auto next = [&](int step) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < tiles * int(kPlanes)) stage(step + 1);
    return staged(step);
  };
  for (int tile = 0; tile < tiles; ++tile) {
    const int step = tile * kPlanes;
    DiffusionScores<int8_t> scores, second_scores;
    auto key_tile = next(step);
    score.run(query, key_tile, scores);
    if (kTwoPlanes) {
      auto second_tile = next(step + 1);
      score.run(second_query, second_tile, second_scores);
    }
    // How many of the tile's keys each of the lane's rows attends.
    const ushort2 held = ushort2(clamp(row_ends - tile * kKeys, 0, kKeys));
    const auto attended = [&](ushort i) {
      return diffusion_lane_column(lane, i, kDiffusionScores, false) < held[diffusion_int8_row(i, kDiffusionScores)];
    };
    const float2 tile_scale = scale * scales[tile],
                 second_tile_scale = kTwoPlanes ? second_scale * scales[p.head_keys / kKeys + tile] : 0.0f;
    // What a second plane adds to a score, in log2.
    const auto second = [&](ushort i, ushort r) {
      return kTwoPlanes ? float(second_scores[i]) * second_tile_scale[r] : 0.0f;
    };
    // Of one plane's scores the greatest is found in int.
    int2 most = INT_MIN;
    float2 most_of_both = -INFINITY;
#pragma unroll
    for (ushort i = 0; i < kDiffusionScores; ++i) {
      if (kEnded && !attended(i)) continue;
      const ushort r = diffusion_int8_row(i, kDiffusionScores);
      if (kTwoPlanes) most_of_both[r] = max(most_of_both[r], fma(float(scores[i]), tile_scale[r], second(i, r)));
      else most[r] = max(most[r], int(scores[i]));
    }
    const float2 exponent = kTwoPlanes ? row_max(most_of_both) : float2(row_max(most)) * tile_scale;
    lane_rows.raise(max(lane_rows.greatest, exponent), [&](auto scale_down) {
      scale_down(sums);
      if (kTwoPlanes) scale_down(second_sums);
    });
    ushort2 cut = lane_rows.cut(shares, [&](ushort i, ushort r) {
      if (kEnded && !attended(i)) return 0.0f;
      return exp2(fma(float(scores[i]), tile_scale[r], p.greatest_share - lane_rows.greatest[r] + second(i, r)));
    });
    // The last tile's keys past the run are zeros and score 0, as the
    // mean key does, which is never more than a row's greatest score: only
    // their shares have to go.
    if (!kEnded && tile == tiles - 1) {
#pragma unroll
      for (ushort i = 0; i < kDiffusionScores; ++i) {
        if (attended(i)) continue;
        cut[diffusion_int8_row(i, kDiffusionScores)] -= shares[i];
        shares[i] = 0;
      }
    }
    lane_rows.total += int2(cut);
    auto value_tile = values.template slice<kDimensions, kKeys>(0, tile * kKeys);
    attend_values.run(shares, value_tile, sums);
    if (kTwoPlanes) {
      auto second_tile = second_values.template slice<kDimensions, kKeys>(0, tile * kKeys);
      attend_values.run(shares, second_tile, second_sums);
    }
  }

  int2 zeros;
  const float2 shares_total = lane_rows.totals(zeros), inverse = 1.0f / shares_total;
  // What the run counts for beside the one before it.
  float2 part = 1.0f;
  if (kBefore || kAfter) {
    float2 weight = lane_rows.greatest + log2(shares_total);
    device float *before = before_weights + lane_row;
    // Each plane has a part of what the other mean key takes from the scores.
    if (kTwoPlanes && kAfter) weight += float2(before[p.head_rows], before[p.head_rows + 8]);
    if (kBefore) part = 1.0f / (1.0f + exp2(float2(before[0], before[8]) - weight));
    else if (!(lane & 9)) before[0] += weight[0], before[8] += weight[1];
  }
  const auto store = [&](thread DiffusionSums &plane, uint head) {
#pragma unroll
    for (ushort i = 0; i < kDiffusionSums; i += 4) {
      const ushort r = diffusion_int8_row(i, kDiffusionSums);
      const ushort2 at = diffusion_run_place(plane, i, lane);
      const int row = row0 + at.y, dimension = at.x;
      if (row >= int(p.rows)) continue;
      float4 value = float4(diffusion_run<int>(plane, i, lane) - zeros[r]) * inverse[r] *
                         load4(value_scales + head * kDimensions + dimension) +
                     load4(means + (p.heads + head) * kDimensions + dimension);
      device bfloat *to = output + (ulong(row) * p.heads + head) * kDimensions + dimension;
      if (kBefore) value = mix(load4(to), value, part[r]);
      store4(to, value);
    }
  };
  store(sums, head);
  if (kTwoPlanes) store(second_sums, head + 1);
}
