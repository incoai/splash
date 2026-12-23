// The attention of a long sequence over itself, and over a run of keys before
// its own, on GPUs without matrix units (metal/abi/Diffusion.h):
// softmax(q k^T scale) v of heads of 128 dimensions, bf16
// [head][row][dimension] in, bf16 [row][head][dimension] out. A head of 256 lies
// as two planes of 128, each in the place of a head.
//
// Such a GPU gains nothing from int8 (attention_int8.metal): it multiplies matrices
// of any type on the pipe that computes in fp32. Beside that it has one for
// fp16, which takes the instructions of other simdgroups. So of a threadgroup's
// two one computes the scores of 16 rows with a tile of keys and their
// exponentials, and the other adds up the tile's values by these in fp16, a tile
// behind; a head of two planes has a third, for the values of the second. 4096
// rows of 32 heads over 4156 keys take a 10-core M4 71 ms so, and in int8 94.
//
// A row's exponentials are relative to a power of two by which their total is 16
// at most, so that no sum outgrows fp16 where no value is greater than 4094, a
// 16th of the greatest that fp16 holds, and scaling the sums down to a greater
// one rounds nothing. A tile's values add up to what the sum so far left off and
// join it as a whole: one by one they would vanish beside a sum of thousands.
#pragma clang fp reassociate(off)
#include "metal/kernels/diffusion/tiles.h"
#include "metal/kernels/diffusion/load_four.h"

constant uint kEnded [[function_constant(DIFFUSION_ATTENTION_CONSTANT_ENDED)]];
constant uint kPlanes [[function_constant(DIFFUSION_ATTENTION_CONSTANT_PLANES)]];
constant bool kTwoPlanes = kPlanes == 2;

constant constexpr int kDimensions = DIFFUSION_ATTENTION_HEAD, kKeys = DIFFUSION_ATTENTION_KEYS,
                       kRows = DIFFUSION_ATTENTION_QUERIES;
// A lane holds the scores in runs of two (kernels/diffusion/tiles.h).
constant constexpr bool kPairs = true;

// What one simdgroup leaves the other of a tile of keys: the exponentials of
// each row's scores, and what to scale the row's sums before it by.
struct Shares {
  half4 keys[kKeys][kRows / 4];
  half scales[kRows];
  bool scaled;  // whether any is not 1
};

// Grid {tiles of query rows x heads}, a head after another, a simdgroup and one for
// each plane.
kernel void diffusion_attention_alu(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]],
                                    device const bfloat *values [[buffer(2)]],
                                    device bfloat *before_keys [[buffer(3)]],
                                    device const bfloat *before_values [[buffer(4)]],
                                    device const uint *ends [[buffer(5)]], device bfloat *output [[buffer(6)]],
                                    constant DiffusionAttentionBf16Params &p [[buffer(7)]],
                                    uint index [[threadgroup_position_in_grid]],
                                    ushort simdgroup [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup Shares staged[2];
  threadgroup float totals[kRows];
  const uint row_tiles = (p.rows + kRows - 1) / kRows, first_plane = index / row_tiles * kPlanes,
             head = first_plane + (kTwoPlanes && simdgroup == 2);
  const int row0 = int(index % row_tiles) * kRows;
  const ulong own_head = ulong(head) * p.head_rows * kDimensions,
              before_head = ulong(head) * p.before_head_rows * kDimensions;
  // The keys before the rows' own come first, in tiles of their own.
  const int before_tiles = (p.before_keys + kKeys - 1) / kKeys;
  const auto first_key = [&](int tile) { return (tile < before_tiles ? tile : tile - before_tiles) * kKeys; };
  // Where a row's own keys end.
  const auto end_of = [&](uint row) { return kEnded ? int(ends[min(row, p.rows - 1)]) : int(p.keys); };
  const int tiles = before_tiles + (end_of(row0 + kRows - 1) + kKeys - 1) / kKeys;

  if (simdgroup == 0) {
    const auto rows_from = [](device bfloat *rows) {
      return DiffusionMatrix<bfloat>(rows, dextents<int, 2>(kDimensions, kKeys), array<int, 2>{1, kDimensions});
    };
    DiffusionScore score;
    const auto load = [&](thread auto &query, ulong head_at) {
      auto tile = rows_from(queries + head_at + row0 * kDimensions).template slice<kDimensions, kRows>(0, 0);
      query.load(tile);
    };
    auto query = score.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto second_query = score.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    load(query, own_head);
    if (kTwoPlanes) load(second_query, own_head + ulong(p.head_rows) * kDimensions);
    // Of the lane's two rows: the power of two, and the total relative to it.
    float2 exponent = -INFINITY, total = 0.0f;
    const ushort first_row = diffusion_first_row(lane);
    const int2 row_ends = int2(end_of(row0 + first_row), end_of(row0 + first_row + 8));
    for (int tile = 0; tile < tiles; ++tile) {
      device bfloat *from = tile < before_tiles ? before_keys + before_head : keys + own_head;
      auto key_tile = rows_from(from + ulong(first_key(tile)) * kDimensions).template slice<kDimensions, kKeys>(0, 0);
      DiffusionScores<bfloat> scores;
      score.run(query, key_tile, scores);
      if (kTwoPlanes) {
        const ulong plane = ulong(tile < before_tiles ? p.before_head_rows : p.head_rows) * kDimensions;
        auto second_tile =
            rows_from(from + plane + ulong(first_key(tile)) * kDimensions).template slice<kDimensions, kKeys>(0, 0);
        DiffusionScores<bfloat> second_scores;
        score.run(second_query, second_tile, second_scores);
#pragma unroll
        for (ushort i = 0; i < kDiffusionScores; ++i) scores[i] += second_scores[i];
      }
      // How many of the tile's keys each row attends.
      const int2 run_ends = tile < before_tiles ? int(p.before_keys) : row_ends;
      const ushort2 held = ushort2(clamp(run_ends - first_key(tile), 0, kKeys));
      float2 most = -INFINITY;
#pragma unroll
      for (ushort i = 0; i < kDiffusionScores; ++i) {
        const ushort r = diffusion_lane_row(i, kDiffusionScores, kPairs);
        if (diffusion_lane_column(lane, i, kDiffusionScores, kPairs) < held[r]) most[r] = max(most[r], scores[i]);
      }
      // One that leaves the total so far 8 at most, and the tile's 32 as much.
      const float2 raised =
          max(max(exponent, exponent + ceil(log2(total)) - 3.0f), ceil(row_max(most) * p.scale) + 2.0f);
      const float2 scale = exp2(exponent - raised);
      exponent = raised;
      threadgroup Shares &shares = staged[tile % 2];
      half2 added = 0.0h;
#pragma unroll
      for (ushort i = 0; i < kDiffusionScores; ++i) {
        const ushort r = diffusion_lane_row(i, kDiffusionScores, kPairs),
                     column = diffusion_lane_column(lane, i, kDiffusionScores, kPairs);
        const half share = column < held[r] ? exp2(half(fma(scores[i], p.scale, -exponent[r]))) : 0.0h;
        reinterpret_cast<threadgroup half *>(shares.keys[column])[first_row + 8 * r] = share;
        added[r] += share;
      }
      total = fma(total, scale, row_sum(float2(added)));
      if (!(lane & 9)) {
        shares.scales[first_row] = half(scale[0]), shares.scales[first_row + 8] = half(scale[1]);
        if (tile == tiles - 1) totals[first_row] = total[0], totals[first_row + 8] = total[1];
      }
      const bool scaled = simd_any(any(scale < 1.0f));
      if (lane == 0) shares.scaled = scaled;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  // Of each row a lane has four dimensions: their sums, and what these leave off.
  half4 sums[kRows], rests[kRows];
#pragma unroll
  for (ushort r = 0; r < kRows; ++r) sums[r] = rests[r] = 0.0h;
  for (int tile = 0; tile < tiles; ++tile) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const Shares &shares = staged[tile % 2];
    if (shares.scaled) {
#pragma unroll
      for (ushort r = 0; r < kRows; ++r) sums[r] *= shares.scales[r], rests[r] *= shares.scales[r];
    }
    device const bfloat *from = (tile < before_tiles ? before_values + before_head : values + own_head) +
                                ulong(first_key(tile)) * kDimensions + 4 * lane;
    const auto add = [&](ushort key) {
      const half4 value = half4(load4(from + key * kDimensions));
#pragma unroll
      for (ushort four = 0; four < kRows / 4; ++four) {
        const half4 share = shares.keys[key][four];
#pragma unroll
        for (ushort r = 0; r < 4; ++r) rests[4 * four + r] = fma(value, half4(share[r]), rests[4 * four + r]);
      }
    };
    // Past a run's keys there may be anything, even what fp16 does not hold.
    if (const int held = int(tile < before_tiles ? p.before_keys : p.keys) - first_key(tile); held >= kKeys) {
#pragma unroll
      for (ushort key = 0; key < kKeys; ++key) add(key);
    } else {
      for (ushort key = 0; key < held; ++key) add(key);
    }
#pragma unroll
    for (ushort r = 0; r < kRows; ++r) {
      const half4 sum = sums[r] + rests[r];
      rests[r] -= sum - sums[r];
      sums[r] = sum;
    }
  }
#pragma unroll
  for (ushort r = 0; r < kRows; ++r)
    if (row0 + r < int(p.rows))
      store4(output + (ulong(row0 + r) * p.heads + head) * kDimensions + 4 * lane,
             (float4(sums[r]) + float4(rests[r])) / totals[r]);
}
