#include "video/image/ImageGeometry.hpp"

namespace splash::video::image {

ImageGeometry ImageGeometry::of(int32_t width, int32_t height) {
  ImageGeometry g;
  g.width = width;
  g.height = height;
  g.latentHeight = height / kImageLatentStep;
  g.latentWidth = width / kImageLatentStep;
  g.gridH = height / kImageCanvasStep;
  g.gridW = width / kImageCanvasStep;
  g.targetRows = g.gridH * g.gridW;
  return g;
}

ops::VideoGeometry ImageGeometry::asVideoGeometry() const {
  ops::VideoGeometry g;
  g.frames = 1;
  g.width = width;
  g.height = height;
  g.latentFrames = 1;
  g.latentHeight = latentHeight;
  g.latentWidth = latentWidth;
  g.gridH = gridH;
  g.gridW = gridW;
  g.tokensPerFrame = targetRows;
  g.audioRows = 0;
  return g;
}

} // namespace splash::video::image
