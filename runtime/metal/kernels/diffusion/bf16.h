#pragma once
// The attention in bf16, a tile of keys at a time: over all keys
// (kernels/diffusion/attention_bf16.metal) or some (sparse_attention.metal).
//
// The matrix units take scores and sums from products in fp32, and a row's
// probabilities, as fp16, straight from the registers that one leaves its scores
// in to those the other reads. The probabilities are relative to a power of two
// that keeps a row's greatest within 2^14, so that those down to 2^-38 of it
// count: where a tile of keys raises it, the sums so far are scaled down, which
// rounds nothing. A sum of 38,000 keys is one of 2,400 tiles in fp32, and what
// that rounds is far less than the bf16 of the output.
#include "metal/kernels/diffusion/tiles.h"

// 16 rows of queries, keys or values, from the pointer to the first.
static_assert(DIFFUSION_ATTENTION_QUERIES == DIFFUSION_ATTENTION_BF16_KEYS, "tiles of queries and keys are alike");
template <class Pointer> inline auto diffusion_bf16_rows(Pointer rows) {
  using Rows = tensor<remove_pointer_t<Pointer>, dextents<int, 2>, tensor_inline>;
  return Rows(rows, dextents<int, 2>(DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_BF16_KEYS),
              array<int, 2>{1, DIFFUSION_ATTENTION_HEAD})
      .template slice<DIFFUSION_ATTENTION_HEAD, DIFFUSION_ATTENTION_BF16_KEYS>(0, 0);
}

// The score of a key that does not count, and the power of two of a row before its
// first keys: less than that of any score, and more than that of such a key.
constant constexpr float kDiffusionNoScore = -MAXFLOAT, kDiffusionNoPower = -1e30f;

// The shares of a tile's keys, of their scores, which `scale` makes powers of two. Of
// the lane's two rows: `exponent`, the power that their probabilities are relative
// to, and `total`, the sum of those the lane holds. Where the tile raises the power,
// `rescale` multiplies the lane's sums by what it says of each row.
template <class Rescale>
inline void diffusion_bf16_shares(thread const DiffusionBf16Scores &scores, float scale, bool pairs,
                                  thread float2 &exponent, thread float2 &total, thread DiffusionBf16Shares &shares,
                                  Rescale rescale) {
  constexpr float Greatest = 14.0f;
  const auto row_of = [&](ushort i) { return diffusion_lane_row(i, kDiffusionBf16Scores, pairs); };
  float2 most = kDiffusionNoScore;
#pragma unroll
  for (ushort i = 0; i < kDiffusionBf16Scores; ++i) most[row_of(i)] = max(most[row_of(i)], scores[i]);
  const float2 raised = max(exponent, ceil(row_max(most) * scale) - Greatest);
  if (any(raised > exponent)) {
    const float2 down = exp2(exponent - raised);
    exponent = raised;
    total *= down;
    rescale(down);
  }
#pragma unroll
  for (ushort i = 0; i < kDiffusionBf16Scores; ++i) {
    const half share = half(exp2(fma(scores[i], scale, -exponent[row_of(i)])));
    shares[i] = share;
    total[row_of(i)] += float(share);
  }
}

// The tiles from one barrier to the next. All that holds the matrix units up is
// waiting for keys and values: with the same tile again and again they reach their
// peak, exponentials and all. So the simdgroups of a threadgroup go through the
// keys side by side, one finding in the core's cache what another has read. A
// barrier lines them up, and they hardly drift apart. Over 14,865 keys, on a
// 32-core M5 Max, four make 95% of the bare products' 26.3 T a second and one alone
// 72%; six make 91%, and four over tiles of 32 keys, for which the compiler spills
// more registers, 93%.
constant constexpr int kDiffusionStretch = 16;
