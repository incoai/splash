#pragma once

// The image VAE decoder's tiles (diffusers 875373ac AutoencoderKLMiniMaxH3Image, _split_tiles and _stitch_tiles,
// autoencoder_kl_minimax_h3_image.py:637-702 and 729-755). Per axis of `length` pixels: one tile of the whole axis when
// it is at most 256 px; else the smallest count n of 256 px tiles with 256 n - 64 (n - 1) >= length, the slack
// spread round-robin over the n - 1 overlaps in whole 16 px steps (so some overlaps are 80 px), tile i starting at
// the sum of the tiles and overlaps before it. Tile (i, j) decodes latents [ys[i] / 16, (ys[i] + heights[i]) / 16) x
// [xs[j] / 16, (xs[j] + widths[j]) / 16).
//
// Stitch, in row-major tile order: tile (i, j) is blended over its first ovy[i - 1] rows with the original (not yet
// blended) tile (i - 1, j)'s last ovy[i - 1] rows, then over its first ovx[j - 1] columns with the original tile
// (i, j - 1)'s last ovx[j - 1] columns, each as a (1 - p / e) + b (p / e) at position p of the e blended lines; it
// then keeps its first keptHeight(i) rows and keptWidth(j) columns, which land at (ys[i], xs[j]) of the image.
#include <cstdint>
#include <vector>

namespace splash::video::image {

inline constexpr int32_t kImageVaeTile = 256;        // px
inline constexpr int32_t kImageVaeMinOverlap = 64;   // px
inline constexpr int32_t kImageVaeOverlapStep = 16;  // px, the VAE's spatial compression

struct ImageTilePlan {
  std::vector<int32_t> ys, ovy, xs, ovx;  // tile starts and the overlaps between neighbours (pixels)
  std::vector<int32_t> heights, widths;   // tile lengths (pixels): 256, or the whole axis when it is at most 256

  [[nodiscard]] int32_t tilesY() const { return int32_t(ys.size()); }
  [[nodiscard]] int32_t tilesX() const { return int32_t(xs.size()); }
  // The rows and columns tile (i, j) keeps after blending: all of the last tile's, the rest up to their overlap.
  [[nodiscard]] int32_t keptHeight(int32_t i) const {
    return i + 1 < tilesY() ? heights[size_t(i)] - ovy[size_t(i)] : heights[size_t(i)];
  }
  [[nodiscard]] int32_t keptWidth(int32_t j) const {
    return j + 1 < tilesX() ? widths[size_t(j)] - ovx[size_t(j)] : widths[size_t(j)];
  }

  // The plan of a canvas, both sides positive multiples of 16 and at most kMaxImageCanvasSide (ImageGeometry.hpp,
  // whose canvas refusal comes first).
  static ImageTilePlan of(int32_t heightPx, int32_t widthPx);
};

} // namespace splash::video::image
