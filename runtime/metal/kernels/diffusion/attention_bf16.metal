// The attention of a long sequence over itself, and over a run of keys before
// its own, in bf16 on GPUs with matrix units (metal/abi/Diffusion.h):
// softmax(q k^T scale) v of heads of 128 dimensions, bf16
// [head][row][dimension] in, bf16 [row][head][dimension] out. A head of 256 lies
// as two planes of 128, each in the place of a head. Without matrix units
// attention_alu.metal does the same.
#include "metal/kernels/diffusion/bf16.h"
#include "metal/kernels/diffusion/load_four.h"

constant uint kEnded [[function_constant(DIFFUSION_ATTENTION_CONSTANT_ENDED)]];
constant uint kPlanes [[function_constant(DIFFUSION_ATTENTION_CONSTANT_PLANES)]];
constant bool kTwoPlanes = kPlanes == 2;

constant constexpr int kDimensions = DIFFUSION_ATTENTION_HEAD, kKeys = DIFFUSION_ATTENTION_BF16_KEYS,
                       kQueries = DIFFUSION_ATTENTION_QUERIES, kRows = DIFFUSION_ATTENTION_BF16_ROWS,
                       kSimdgroups = kRows / kQueries;

// Grid {tiles of query rows x heads}, a head after another, a simdgroup for each
// 16 rows of a tile.
//
// Of a head of two planes a tile runs over the keys of the one and of the other,
// whose scores add up, and then over the values of each.
kernel void diffusion_attention_bf16(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]],
                                     device bfloat *values [[buffer(2)]], device bfloat *before_keys [[buffer(3)]],
                                     device bfloat *before_values [[buffer(4)]],
                                     device const uint *ends [[buffer(5)]], device bfloat *output [[buffer(6)]],
                                     constant DiffusionAttentionBf16Params &p [[buffer(7)]],
                                     uint index [[threadgroup_position_in_grid]],
                                     ushort member [[thread_index_in_threadgroup]],
                                     ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint row_tiles = (p.rows + kRows - 1) / kRows, head = index / row_tiles * kPlanes;
  const int first_row = int(index % row_tiles) * kRows, row0 = first_row + simdgroup * kQueries;
  threadgroup bfloat staged_values[kKeys * kDimensions];
  DiffusionBf16Score score;
  DiffusionBf16Attend attend;
  const ulong own_head = ulong(head) * p.head_rows * kDimensions;
  const auto load = [&](thread auto &query, ulong head_at) {
    // Simdgroups past the last row compute what nobody reads.
    auto query_tile = diffusion_bf16_rows(queries + head_at + (row0 < int(p.rows) ? row0 : 0) * kDimensions);
    query.load(query_tile);
  };
  auto query = score.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto second_query = score.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  load(query, own_head);
  if (kTwoPlanes) load(second_query, own_head + ulong(p.head_rows) * kDimensions);
  DiffusionBf16Shares shares;
  DiffusionBf16Sums sums, second_sums;
#pragma unroll
  for (ushort i = 0; i < kDiffusionSums; ++i) {
    sums[i] = 0.0f;
    if (kTwoPlanes) second_sums[i] = 0.0f;
  }
  // Adds up a tile's values of a plane by the shares.
  const auto add_values = [&](device bfloat *tile_values, thread DiffusionBf16Sums &to, auto whole, int run_held) {
    if constexpr (decltype(whole)::value) {
      auto value_tile = diffusion_bf16_rows(tile_values);
      attend.run(shares, value_tile, to);
    } else {
      // Past a run's keys there may be anything, even what is not a number.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort i = member; i < kKeys * kDimensions; i += 32 * kSimdgroups)
        staged_values[i] = i / kDimensions < run_held ? tile_values[i] : 0.0bf;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto value_tile = diffusion_bf16_rows(staged_values);
      attend.run(shares, value_tile, to);
    }
  };
  // Which of the lane's two rows holds an element, in runs of four.
  const auto row_of = [](ushort i, ushort held) { return diffusion_lane_row(i, held, false); };

  float2 exponent = kDiffusionNoPower, total = 0.0f;
  // Adds a tile of keys, which the rows attend all of if it is `whole`. If not, each
  // of the lane's two attends as many as `held` says, of the run's `run_held`. A second
  // plane lies `plane` values further.
  const auto add_tile = [&](device bfloat *tile_keys, device bfloat *tile_values, ulong plane, auto whole, int2 held,
                            int run_held) {
    constexpr bool Whole = decltype(whole)::value;
    auto key_tile = diffusion_bf16_rows(tile_keys);
    DiffusionBf16Scores scores;
    score.run(query, key_tile, scores);
    if (kTwoPlanes) {
      auto second_tile = diffusion_bf16_rows(tile_keys + plane);
      DiffusionBf16Scores second_scores;
      score.run(second_query, second_tile, second_scores);
#pragma unroll
      for (ushort i = 0; i < kDiffusionBf16Scores; ++i) scores[i] += second_scores[i];
    }
    if constexpr (!Whole) {
#pragma unroll
      for (ushort i = 0; i < kDiffusionBf16Scores; ++i)
        if (diffusion_lane_column(lane, i, kDiffusionBf16Scores, false) >= held[row_of(i, kDiffusionBf16Scores)])
          scores[i] = kDiffusionNoScore;
    }
    diffusion_bf16_shares(scores, p.scale, false, exponent, total, shares, [&](float2 down) {
#pragma unroll
      for (ushort i = 0; i < kDiffusionSums; ++i) {
        sums[i] *= down[row_of(i, kDiffusionSums)];
        if (kTwoPlanes) second_sums[i] *= down[row_of(i, kDiffusionSums)];
      }
    });
    add_values(tile_values, sums, whole, run_held);
    if (kTwoPlanes) add_values(tile_values + plane, second_sums, whole, run_held);
  };

  // Where a row's own keys end.
  const auto end_of = [&](uint row) { return kEnded ? int(ends[min(row, p.rows - 1)]) : int(p.keys); };
  const uint lane_row = row0 + diffusion_first_row(lane);
  const int2 row_ends = int2(end_of(lane_row), end_of(lane_row + 8));
  // The keys before the rows' own come first, in tiles of their own.
  for (ushort own = p.before_keys ? 0 : 1; own < 2; ++own) {
    const ulong plane = ulong(own ? p.head_rows : p.before_head_rows) * kDimensions, from = head * plane;
    device bfloat *run_keys = (own ? keys : before_keys) + from, *run_values = (own ? values : before_values) + from;
    const int run = own ? p.keys : p.before_keys, all_attend = own ? end_of(first_row) : run,
              any_attends = own ? end_of(first_row + kRows - 1) : run;
    const int2 lane_ends = own ? row_ends : int2(run);
    int key = 0;
    for (; key + kKeys <= all_attend; key += kKeys) {
      if (key % (kDiffusionStretch * kKeys) == 0) threadgroup_barrier(mem_flags::mem_none);
      add_tile(run_keys + ulong(key) * kDimensions, run_values + ulong(key) * kDimensions, plane, true_type(), 0, 0);
    }
    for (; key < any_attends; key += kKeys)
      add_tile(run_keys + ulong(key) * kDimensions, run_values + ulong(key) * kDimensions, plane,
               false_type(), lane_ends - key, run - key);
  }

  const float2 inverse = 1.0f / row_sum(total);
  const auto store = [&](thread DiffusionBf16Sums &plane, uint head) {
#pragma unroll
    for (ushort i = 0; i < kDiffusionSums; i += 4) {
      const ushort2 at = diffusion_run_place(plane, i, lane);
      const int row = row0 + at.y;
      if (row >= int(p.rows)) continue;
      store4(output + (ulong(row) * p.heads + head) * kDimensions + at.x,
             diffusion_run<float>(plane, i, lane) * inverse[row_of(i, kDiffusionSums)]);
    }
  };
  store(sums, head);
  if (kTwoPlanes) store(second_sums, head + 1);
}
