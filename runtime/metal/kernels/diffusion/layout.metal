// Counts the elements of the diffusion kernels' tiles that this GPU holds
// elsewhere than they expect (kernels/diffusion/tiles.h): none, or the
// kernels would compute nonsense on it. Grid {1} of a projection's threads.
#include "metal/kernels/diffusion/tiles.h"

template <class Tile>
inline uint misplaced_attention(ushort elements, ushort lane) {
  Tile tile;
  if (tile.get_capacity() != elements) return 1;
  const bool pairs = diffusion_pairs(tile);
  uint misplaced = 0;
  for (ushort i = 0; i < elements; ++i) {
    const auto at = tile.get_multidimensional_index(i);
    misplaced += !tile.is_valid_element(i) || at[0] != diffusion_lane_column(lane, i, elements, pairs) ||
                 at[1] != diffusion_first_row(lane) + 8 * diffusion_lane_row(i, elements, pairs);
  }
  return misplaced;
}

// Of the tile of a projection or a convolution, whose elements lie in runs of
// four in whole fours, or in halves of them that lanes 2n and 2n + 1 hold. A GPU
// may fill a tile up with elements that are not valid. The kernel of the `Wide`
// one passes over them; the others take every element for a sum.
template <class Tile, bool Wide = false>
inline uint misplaced_outputs(ushort lane) {
  Tile tile;
  const bool pairs = diffusion_pairs(tile);
  uint misplaced = 0;
  for (ushort i = 0; i < tile.get_capacity(); ++i) {
    const ushort run = i & (pairs ? ~1 : ~3);
    const auto at = tile.get_multidimensional_index(i), first = tile.get_multidimensional_index(run);
    const bool valid = tile.is_valid_element(i);
    misplaced += valid != tile.is_valid_element(run) || !(valid || Wide);
    if (pairs) {
      const auto next = tile.get_multidimensional_index(ushort(i ^ 2));
      const ushort2 held(at[0], at[1]);
      misplaced += !valid || at[1] != next[1] || first[0] % 4 != 2 * (lane & 1) ||
                   any(simd_shuffle_xor(held, ushort(1)) != (held ^ ushort2(2, 0)));
    } else if (valid) {
      misplaced += at[1] != first[1] || first[0] % 4;
    }
    if (valid) misplaced += at[0] != first[0] + (i - run);
  }
  return misplaced;
}

// Of the tiles of int8 weights and of their adapter for bf16 rows, whose sums a
// kernel adds up one by one.
inline uint misplaced_updates() {
  DiffusionProjectionTile<bfloat, int8_t, DIFFUSION_MIXED_TILE_ROWS> sums;
  DiffusionProjectionTile<bfloat, bfloat, DIFFUSION_MIXED_TILE_ROWS> updates;
  if (sums.get_capacity() != updates.get_capacity()) return 1;
  uint misplaced = 0;
  for (ushort i = 0; i < sums.get_capacity(); ++i) {
    const auto at = sums.get_multidimensional_index(i), update = updates.get_multidimensional_index(i);
    misplaced += at[0] != update[0] || at[1] != update[1];
  }
  return misplaced;
}

kernel void diffusion_layout(device atomic_uint &misplaced [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
  atomic_fetch_add_explicit(
      &misplaced,
      misplaced_outputs<DiffusionProjectionTile<int8_t, int8_t, DIFFUSION_TILE_ROWS>>(lane) +
          misplaced_outputs<DiffusionProjectionTile<bfloat, bfloat, DIFFUSION_TILE_ROWS>>(lane) +
          misplaced_outputs<DiffusionProjectionTile<bfloat, int8_t, DIFFUSION_MIXED_TILE_ROWS>>(lane) +
          misplaced_updates() +
          misplaced_outputs<DiffusionConvolutionTile<DIFFUSION_TILE_OUTPUTS, DIFFUSION_TILE_SIMDGROUPS>>(lane) +
          misplaced_attention<DiffusionScores<int8_t>>(kDiffusionScores, lane) +
          misplaced_attention<DiffusionScores<bfloat>>(kDiffusionScores, lane) +
          misplaced_attention<DiffusionShares>(kDiffusionScores, lane) +
          misplaced_attention<DiffusionSums>(kDiffusionSums, lane) +
          misplaced_attention<DiffusionBf16Scores>(kDiffusionBf16Scores, lane) +
          misplaced_attention<DiffusionBf16Shares>(kDiffusionBf16Scores, lane) +
          misplaced_attention<DiffusionBf16Sums>(kDiffusionSums, lane) +
          misplaced_attention<DiffusionUnitScores>(kDiffusionScores, lane) +
          misplaced_attention<DiffusionUnitShares>(kDiffusionScores, lane) +
          misplaced_attention<DiffusionUnitSums>(kDiffusionUnitSums, lane),
      memory_order_relaxed);
}

// Of a convolution's wide tile. Grid {1} of its threads.
kernel void diffusion_layout_wide(device atomic_uint &misplaced [[buffer(0)]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  using Tile = DiffusionConvolutionTile<DIFFUSION_WIDE_OUTPUTS, DIFFUSION_WIDE_SIMDGROUPS>;
  atomic_fetch_add_explicit(&misplaced, misplaced_outputs<Tile, true>(lane), memory_order_relaxed);
}
