#include "video/image/ImageLayout.hpp"

#include "metal/abi/video/Layout.h"

#include <cmath>

namespace splash::video::image {
namespace {

constexpr double kRopeSpatialScale = 32.0;  // before_denoise.py ROPE_SPATIAL_SCALE
constexpr int32_t kPatch = 2;               // latents per row side

// One rotary spatial axis of `dim` latents of an image of sqrtArea = sqrt(H x W) (before_denoise.py:69-79):
// np.linspace(start, start + ratio, dim // 2, endpoint=False) * 32, as numpy computes it, one rounding per operation.
std::vector<double> spatialGrid(int32_t dim, double sqrtArea) {
#pragma clang fp contract(off)
  const double ratio = double(dim) / sqrtArea;
  const double start = (1.0 - ratio) / 2.0;
  const double stop = start + ratio;
  const int32_t num = dim / kPatch;
  const double step = (stop - start) / double(num);
  std::vector<double> out(static_cast<size_t>(num));
  for (int32_t i = 0; i < num; ++i) {
    const double scaled = double(i) * step;
    const double shifted = scaled + start;
    out[size_t(i)] = shifted * kRopeSpatialScale;
  }
  return out;
}

// The (h, w) grid of one image at rotary time t, row-major over its gridH x gridW rows, into pos from row `row`.
void placeImage(std::vector<double> &pos, int32_t row, double t, int32_t latentHeight, int32_t latentWidth) {
  const double sqrtArea = std::sqrt(double(int64_t(latentHeight) * latentWidth));
  const std::vector<double> hg = spatialGrid(latentHeight, sqrtArea), wg = spatialGrid(latentWidth, sqrtArea);
  for (size_t a = 0; a < hg.size(); ++a)
    for (size_t b = 0; b < wg.size(); ++b) {
      const size_t r = size_t(row) + a * wg.size() + b;
      pos[r * 3 + 0] = t;
      pos[r * 3 + 1] = hg[a];
      pos[r * 3 + 2] = wg[b];
    }
}

} // namespace

std::vector<float> ImageLayout::positions() const {
  std::vector<float> out(pos.size());
  for (size_t i = 0; i < pos.size(); ++i) out[i] = static_cast<float>(pos[i]);
  return out;
}

ImageLayout ImageLayout::build(const ImageGeometry &geometry, int32_t textRows) {
  ImageLayout lay;
  lay.textRows = textRows;
  lay.gridH = geometry.latentHeight / kPatch;
  lay.gridW = geometry.latentWidth / kPatch;
  lay.targetRows = lay.gridH * lay.gridW;
  const size_t rows = size_t(lay.rows());
  lay.pos.assign(rows * 3, 0.0);
  lay.tags.assign(rows, 0);
  lay.slots.assign(rows, H3_TAG_VIDEO);
  for (int32_t i = 0; i < textRows; ++i) {
    lay.pos[size_t(i) * 3] = double(i);
    lay.tags[size_t(i)] = 1;
    lay.slots[size_t(i)] = H3_TAG_TEXT;
  }
  placeImage(lay.pos, textRows, double(textRows), geometry.latentHeight, geometry.latentWidth);
  return lay;
}

} // namespace splash::video::image
