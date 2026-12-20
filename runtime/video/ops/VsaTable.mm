#include "video/ops/VsaTable.hpp"

#include "metal/abi/video/Layout.h"
#include "metal/abi/video/VsaABI.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::video::ops {
namespace {

double parseStrictDouble(std::string_view s, std::string_view field) {
  std::string buf(s);
  size_t pos = 0;
  const double v = std::stod(buf, &pos);
  if (pos != buf.size())
    throw std::invalid_argument("SPLASH_PIKA_SPARSE: invalid number for " + std::string(field) + ": " + buf);
  return v;
}

int32_t parseStrictInt(std::string_view s, std::string_view field) {
  std::string buf(s);
  size_t pos = 0;
  const int v = std::stoi(buf, &pos);
  if (pos != buf.size())
    throw std::invalid_argument("SPLASH_PIKA_SPARSE: invalid integer for " + std::string(field) + ": " + buf);
  return static_cast<int32_t>(v);
}

} // namespace

void applyPikaSparseConfig(VsaSpec &spec, std::string_view raw) {
  if (!spec.dense || raw.empty()) return;
  bool sparsityExplicit = false;
  std::string_view s = raw;
  while (!s.empty()) {
    const size_t comma = s.find(',');
    const std::string_view tok = comma == std::string_view::npos ? s : s.substr(0, comma);
    s = comma == std::string_view::npos ? std::string_view{} : s.substr(comma + 1);
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    if (eq == std::string_view::npos) {
      spec.trainingFreeSparsity = parseStrictDouble(tok, "sparsity");
      sparsityExplicit = true;
    } else {
      const std::string_view k = tok.substr(0, eq), v = tok.substr(eq + 1);
      if (k == "sparsity" || k == "min_sparsity") {
        spec.trainingFreeSparsity = parseStrictDouble(v, k);
        sparsityExplicit = true;
      } else if (k == "max_sparsity") spec.maxSparsity = parseStrictDouble(v, k);
      else if (k == "tau") {
        spec.dynamicThreshold = true;
        spec.dynamicBeta = parseStrictDouble(v, k);
      } else if (k == "dense_steps") spec.denseSteps = parseStrictInt(v, k);
      else if (k == "dense_head") spec.densePrefixBlocks = parseStrictInt(v, k);
      else if (k == "dense_tail") spec.denseSuffixBlocks = parseStrictInt(v, k);
      else if (k == "dense_qkfix") spec.denseQkFix = parseStrictInt(v, k) != 0;
      else if (k == "local") spec.localRadiusT = spec.localRadiusHW = parseStrictInt(v, k);
      else if (k == "local_t") spec.localRadiusT = parseStrictInt(v, k);
      else if (k == "local_hw") spec.localRadiusHW = parseStrictInt(v, k);
      else if (k == "residual") spec.solResidual = parseStrictInt(v, k) != 0;
      else throw std::invalid_argument("SPLASH_PIKA_SPARSE: unknown option " + std::string(k));
    }
  }
  if (spec.dynamicThreshold && !sparsityExplicit) spec.trainingFreeSparsity = 0.50;
}

VsaTable::VsaTable(const SequenceLayout &lay, const VsaSpec &spec) : spec_(spec) {
  if (spec.tileT * spec.tileH * spec.tileW != H3_VSA_TILE)
    throw std::invalid_argument(
        std::format("VSA: tile {}x{}x{}, the kernels take 64-token tiles", spec.tileT, spec.tileH, spec.tileW));
  if (!(spec.sparsity >= 0.0 && spec.sparsity < 1.0)) throw std::invalid_argument("VSA: sparsity must be in [0, 1)");
  if (spec.dense && spec.sparsity != 0.0) throw std::invalid_argument("VSA: dense attention at sparsity 0 only");
  if (!(spec.trainingFreeSparsity >= 0.0 && spec.trainingFreeSparsity < 1.0))
    throw std::invalid_argument("VSA: trainingFreeSparsity must be in [0, 1)");
  if (spec.denseSteps < 0 || spec.densePrefixBlocks < 0 || spec.densePrefixBlocks > H3_DIT_BLOCKS ||
      spec.denseSuffixBlocks < 0 || spec.denseSuffixBlocks > H3_DIT_BLOCKS)
    throw std::invalid_argument("VSA: dense step/block protection counts out of range");
  if (spec.localRadiusT < -1 || spec.localRadiusT > 255 || spec.localRadiusHW < -1 || spec.localRadiusHW > 255)
    throw std::invalid_argument("VSA: local neighborhood radius must be in [-1, 255]");
  if (spec.solResidual && (!spec.dense || !(spec.trainingFreeSparsity > 0.0)))
    throw std::invalid_argument("VSA: solResidual requires dense=true and trainingFreeSparsity > 0");
  if (spec.dynamicThreshold) {
    if (!spec.dense || !(spec.trainingFreeSparsity > 0.0))
      throw std::invalid_argument("VSA: dynamicThreshold requires dense=true and trainingFreeSparsity > 0");
    if (!std::isfinite(spec.dynamicBeta) || spec.dynamicBeta < -4.0 || spec.dynamicBeta > 8.0)
      throw std::invalid_argument("VSA: dynamicBeta must be finite and in [-4, 8]");
    if (!(spec.maxSparsity >= spec.trainingFreeSparsity && spec.maxSparsity < 1.0))
      throw std::invalid_argument("VSA: maxSparsity must be in [trainingFreeSparsity, 1)");
  }
  const int32_t F = lay.frames, GH = lay.gridH, GW = lay.gridW, M = lay.rows();
  tilesT_ = (F + spec.tileT - 1) / spec.tileT;
  tilesH_ = (GH + spec.tileH - 1) / spec.tileH;
  tilesW_ = (GW + spec.tileW - 1) / spec.tileW;
  const int32_t v0 = lay.videoStart();
  order_.reserve(M);
  auto tile = [&](int32_t start, int32_t n) {
    tiles_.push_back(start);
    tiles_.push_back(n);
  };
  // video cubes in (t, h, w) tile order, rows inside a cube in (t, h, w) order (FastVideo tile_partition_indices)
  for (int32_t f0 = 0; f0 < F; f0 += spec.tileT)
    for (int32_t y0 = 0; y0 < GH; y0 += spec.tileH)
      for (int32_t x0 = 0; x0 < GW; x0 += spec.tileW) {
        const int32_t start = static_cast<int32_t>(order_.size());
        for (int32_t f = f0; f < std::min(F, f0 + spec.tileT); ++f)
          for (int32_t y = y0; y < std::min(GH, y0 + spec.tileH); ++y)
            for (int32_t x = x0; x < std::min(GW, x0 + spec.tileW); ++x)
              order_.push_back(v0 + (f * GH + y) * GW + x);
        tile(start, static_cast<int32_t>(order_.size()) - start);
      }
  videoTiles_ = static_cast<int32_t>(tiles_.size() / 2);
  videoRows_ = static_cast<int32_t>(order_.size());
  // dense prefix: each segment (text, keyframe conditioning, audio) in 64-row chunks of its own
  for (auto [s0, n] : lay.prefixSegments())
    for (int32_t r = 0; r < n; r += H3_VSA_TILE) {
      const int32_t start = static_cast<int32_t>(order_.size());
      for (int32_t i = r; i < std::min(n, r + H3_VSA_TILE); ++i) order_.push_back(s0 + i);
      tile(start, static_cast<int32_t>(order_.size()) - start);
    }
  if (static_cast<int32_t>(order_.size()) != M) throw std::invalid_argument("VSA: the tile map misses rows");
  const int32_t T = tiles();
  if (T > H3_VSA_MAX_TILES) throw std::invalid_argument(std::format("VSA: {} tiles, at most {}", T, H3_VSA_MAX_TILES));
  inverse_.assign(M, -1);
  for (int32_t i = 0; i < M; ++i) inverse_[order_[i]] = i;
  rowTile_.assign(M, 0);
  for (int32_t j = 0; j < T; ++j)
    for (int32_t r = 0; r < tiles_[2 * j + 1]; ++r) rowTile_[tiles_[2 * j] + r] = j;
  // FastVideo compute_topk: max(1, min(ceil((1 - sparsity) * V), V)), in double as Python
  const int32_t V = videoTiles_;
  const double activeSparsity = spec.dense ? spec.trainingFreeSparsity : spec.sparsity;
  topk_ = std::max(1, std::min(static_cast<int32_t>(std::ceil((1.0 - activeSparsity) * V)), V));
  int32_t localFloor = 1;
  if (spec.dense && spec.trainingFreeSparsity > 0.0 && spec.localRadiusT >= 0 && spec.localRadiusHW >= 0) {
    const int32_t maxLocalT = std::min(tilesT_, 2 * spec.localRadiusT + 1);
    const int32_t maxLocalH = std::min(tilesH_, 2 * spec.localRadiusHW + 1);
    const int32_t maxLocalW = std::min(tilesW_, 2 * spec.localRadiusHW + 1);
    localFloor = std::min(V, maxLocalT * maxLocalH * maxLocalW);
    topk_ = std::max(topk_, localFloor);
  }
  if (spec.dynamicThreshold) {
    const int32_t minFromMaxSparsity =
        std::max(1, std::min(static_cast<int32_t>(std::ceil((1.0 - spec.maxSparsity) * V)), V));
    minTopk_ = std::min(topk_, std::max(localFloor, minFromMaxSparsity));
  } else {
    minTopk_ = topk_;
  }
  // items: prefix tiles (dense, longest) first, then the video tiles
  for (int32_t j = V; j < T; ++j) items_.push_back(j);
  for (int32_t j = 0; j < V; ++j) items_.push_back(j);
  // density: prefix rows x M + video rows x (prefix rows + kept video rows on average)
  const double prefix = M - videoRows_, keptVideo = double(videoRows_) * topk_ / V;
  density_ = (prefix * M + double(videoRows_) * (prefix + keptVideo)) / (double(M) * M);
  if (spec.dense) {
    for (int32_t r = 0; r < M; r += H3_VSA_TILE) {
      denseItems_.push_back(static_cast<int32_t>(denseTiles_.size() / 2));
      denseTiles_.push_back(r);
      denseTiles_.push_back(std::min(H3_VSA_TILE, M - r));
    }
    if (spec.trainingFreeSparsity == 0.0) density_ = 1.0;
  }
}

bool VsaTable::shouldRunDense(int step, int block, bool qkfix) const {
  if (!spec_.dense) return false;
  if (spec_.trainingFreeSparsity <= 0.0) return true;
  if (step < spec_.denseSteps) return true;
  if (block < spec_.densePrefixBlocks) return true;
  if (block >= H3_DIT_BLOCKS - spec_.denseSuffixBlocks) return true;
  if (qkfix && spec_.denseQkFix) return true;
  return false;
}

void VsaTable::upload(metal::MetalBackend &backend) {
  orderBuffer_ = video::upload(backend, order_.data(), order_.size() * 4, "vsa order");
  inverseBuffer_ = video::upload(backend, inverse_.data(), inverse_.size() * 4, "vsa inverse order");
  tileBuffer_ = video::upload(backend, tiles_.data(), tiles_.size() * 4, "vsa tiles");
  rowTileBuffer_ = video::upload(backend, rowTile_.data(), rowTile_.size() * 4, "vsa row tiles");
  itemBuffer_ = video::upload(backend, items_.data(), items_.size() * 4, "vsa items");
  if (spec_.dense) {
    denseTileBuffer_ = video::upload(backend, denseTiles_.data(), denseTiles_.size() * 4, "dense attention chunks");
    denseItemBuffer_ = video::upload(backend, denseItems_.data(), denseItems_.size() * 4, "dense attention items");
  }
}

} // namespace splash::video::ops
