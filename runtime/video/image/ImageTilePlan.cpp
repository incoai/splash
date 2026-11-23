#include "video/image/ImageTilePlan.hpp"

namespace splash::video::image {
namespace {

// _split_tiles(length, 256, 64): starts, lengths and overlaps of one axis.
void splitTiles(int32_t length, std::vector<int32_t> &starts, std::vector<int32_t> &lengths,
                std::vector<int32_t> &overlaps) {
  if (kImageVaeTile >= length) {
    starts.assign(1, 0);
    lengths.assign(1, length);
    overlaps.clear();
    return;
  }
  int32_t n = (length + kImageVaeTile - 1) / kImageVaeTile;
  while (kImageVaeTile * n - kImageVaeMinOverlap * (n - 1) - length < 0) ++n;
  overlaps.assign(size_t(n - 1), kImageVaeMinOverlap);
  const int32_t remaining = kImageVaeTile * n - kImageVaeMinOverlap * (n - 1) - length;
  for (int32_t i = 0; i < remaining / kImageVaeOverlapStep; ++i)
    overlaps[size_t(i % (n - 1))] += kImageVaeOverlapStep;
  starts.assign(1, 0);
  for (int32_t i = 0; i < n - 1; ++i) starts.push_back(starts.back() + kImageVaeTile - overlaps[size_t(i)]);
  lengths.assign(size_t(n), kImageVaeTile);
}

} // namespace

ImageTilePlan ImageTilePlan::of(int32_t heightPx, int32_t widthPx) {
  ImageTilePlan p;
  splitTiles(heightPx, p.ys, p.heights, p.ovy);
  splitTiles(widthPx, p.xs, p.widths, p.ovx);
  return p;
}

} // namespace splash::video::image
