// Attention in bf16 of the rows that a table names over those that another
// one does (metal/abi/Diffusion.h), for heads of 64 dimensions whose queries
// and keys have a mean square of 1: softmax(q k^T / 8) v, bf16
// [head][row][dimension] in, bf16 [row][head][dimension] out.
//
// The scores of such rows lie between -8 and 8, and so their exponentials in
// fp16's range: a row need not know its greatest score, and its shares go
// from the registers one matrix product leaves its scores in straight to
// those the next one reads. This takes the time of the two products alone,
// half of dense_attention_64's (16-core M5 Pro, 32 heads of 1797 rows: 1.1 ms
// against 2.2).
#include "metal/kernels/diffusion/tiles.h"
#include "metal/kernels/diffusion/load_four.h"

constant constexpr int kDimensions = DIFFUSION_UNIT_ATTENTION_HEAD, kRows = DIFFUSION_ATTENTION_QUERIES,
                       kKeys = DIFFUSION_ATTENTION_KEYS;

// Grid {runs of queries x heads}, a simdgroup each, a head after another. It
// reads whole tiles, whose values past a run's rows have to be finite.
kernel void diffusion_unit_attention(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]],
                                     device bfloat *values [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                     device const DiffusionQueryRun *query_runs [[buffer(4)]],
                                     device const DiffusionKeyRun *key_runs [[buffer(5)]],
                                     constant DiffusionUnitAttentionParams &p [[buffer(6)]],
                                     uint index [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = index / p.query_runs;
  const DiffusionQueryRun run = query_runs[index % p.query_runs];
  const auto rows_of = [&](device bfloat *rows) {
    return DiffusionMatrix<bfloat>(rows + ulong(head) * p.head_rows * kDimensions,
                                   dextents<int, 2>(kDimensions, int(p.head_rows)), array<int, 2>{1, kDimensions});
  };
  auto head_keys = rows_of(keys), head_values = rows_of(values);
  DiffusionUnitScore score;
  DiffusionUnitAttend attend;
  auto query = score.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto query_tile = rows_of(queries).template slice<kDimensions, kRows>(0, int(run.row));
  query.load(query_tile);
  DiffusionUnitShares shares;
  DiffusionUnitSums sums;
#pragma unroll
  for (ushort i = 0; i < kDiffusionUnitSums; ++i) sums[i] = 0.0f;
  const bool pairs = diffusion_pairs(sums);
  // Of the shares a lane holds of its two rows.
  float2 total = 0.0f;
  for (uint k = run.first_key_run; k < run.first_key_run + run.key_runs; ++k) {
    const DiffusionKeyRun key = key_runs[k];
    auto key_tile = head_keys.template slice<kDimensions, kKeys>(0, int(key.row));
    auto value_tile = head_values.template slice<kDimensions, kKeys>(0, int(key.row));
    DiffusionUnitScores scores;
    score.run(query, key_tile, scores);
#pragma unroll
    for (ushort i = 0; i < kDiffusionScores; i += 4) {
      const float4 s = float4(scores[i], scores[i + 1], scores[i + 2], scores[i + 3]);
      const int4 at = diffusion_lane_column(lane, i, kDiffusionScores, pairs) +
                      (pairs ? int4(0, 1, 8, 9) : int4(0, 1, 2, 3));
      const float4 share = select(0.0f, exp2(s * p.scale), at < int(key.rows));
      total[diffusion_lane_row(i, kDiffusionScores, pairs)] += dot(share, 1.0f);
#pragma unroll
      for (ushort j = 0; j < 4; ++j) shares[i + j] = half(share[j]);
    }
    attend.run(shares, value_tile, sums);
  }
  const float2 inverse = 1.0f / row_sum(total);
#pragma unroll
  for (ushort i = 0; i < kDiffusionUnitSums; i += 4) {
    const ushort2 at = diffusion_run_place(sums, i, lane);
    if (at.y >= run.rows) continue;
    store4(output + (ulong(run.row + at.y) * p.heads + head) * kDimensions + at.x,
           diffusion_run<float>(sums, i, lane) * inverse[diffusion_lane_row(i, kDiffusionUnitSums, pairs)]);
  }
}
