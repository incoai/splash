// GPU time of a vision tower's encode (ops::ImageEncoder) on random weights, for a Mac that holds no model:
//   vision-tower-benchmark METALLIB [encodes [qwen|pixtral [HxW...]]]
// Each image, 6x8, 8x8, 16x24, 32x32 and 64x64 patches unless given, is encoded once to warm up, then `encodes` (9)
// times. Printed are the median GPU time, the products its matrices and attention need, and twice those a second, to
// hold against the GPU's bf16 peak; then each kernel's time with every dispatch in a command of its own.
#include "DispatchReplay.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::DenseWeights;
using splash::ops::ImageEncoder;
using splash::ops::ImageGrid;
using splash::ops::LayerNormWeights;
using splash::ops::VisionBlock;
using splash::ops::VisionLayout;
using splash::ops::VisionTower;
using splash::ops::VisionWeights;

// Weights with their products a patch, or a merged token for the projector's.
class Weights final {
public:
  explicit Weights(MetalBackend &backend) : backend_(backend) {}

  // Small bf16 values of both signs, so that nothing overflows and no row is zero.
  [[nodiscard]] MetalBuffer values(uint64_t elements) {
    MetalBuffer buffer = backend_.allocateBuffer(elements * 2, BufferStorage::Shared, "vision benchmark weights");
    auto *words = static_cast<uint16_t *>(buffer.contents());
    for (uint64_t index = 0; index < elements; ++index)
      words[index] = static_cast<uint16_t>(random_() & 0x803F) | 0x3C80;
    return buffer;
  }
  [[nodiscard]] DenseWeights affine(uint64_t outputs, uint64_t inputs, uint64_t &products) {
    products += outputs * inputs;
    return {values(outputs * inputs), values(outputs)};
  }
  [[nodiscard]] LayerNormWeights norm(uint64_t width) { return {values(width), values(width)}; }

private:
  MetalBackend &backend_;
  std::minstd_rand random_{17};
};

struct Tower final {
  VisionWeights weights;
  uint64_t patchProducts = 0, mergedProducts = 0;
  [[nodiscard]] double products(ImageGrid grid) const {
    const VisionLayout &l = weights.layout;
    const auto patches = static_cast<double>(grid.patches());
    return patches * (double(patchProducts) + 2.0 * patches * l.hiddenSize * l.depth) +
           double(grid.mergedTokens()) * double(mergedProducts);
  }
};

Tower makeTower(MetalBackend &backend, VisionTower kind) {
  const VisionLayout layout = splash::ops::visionLayout(kind, kind == VisionTower::Pixtral ? 3072 : 2048);
  const uint64_t hidden = layout.hiddenSize, wide = layout.paddedIntermediateSize, merged = layout.mergedHiddenSize;
  Weights make(backend);
  Tower tower;
  VisionWeights &w = tower.weights;
  uint64_t &patch = tower.patchProducts, &token = tower.mergedProducts;
  w.layout = layout;
  w.patchEmbedding = make.affine(hidden, layout.paddedPatchDimension, patch);
  if (layout.positionGridSide)
    w.positionTable = make.values(uint64_t{layout.positionGridSide} * layout.positionGridSide * hidden);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    VisionBlock block{make.norm(hidden), make.affine(3 * hidden, hidden, patch), make.affine(hidden, hidden, patch),
                      make.norm(hidden), make.affine(wide, hidden, patch), make.affine(hidden, wide, patch)};
    if (kind == VisionTower::Pixtral) block.gateProjection = make.affine(wide, hidden, patch);
    w.blocks.push_back(std::move(block));
  }
  w.mergerNorm = make.norm(hidden);
  if (kind == VisionTower::Pixtral) {
    w.inputNorm = make.norm(hidden);
    w.mergerUpProjection = make.affine(layout.projectorHiddenSize, merged, token);
    w.mergerHiddenProjection = make.affine(layout.outputHiddenSize, layout.projectorHiddenSize, token);
    w.mergerDownProjection = make.affine(layout.outputHiddenSize, layout.outputHiddenSize, token);
  } else {
    w.mergerUpProjection = make.affine(merged, merged, token);
    w.mergerDownProjection = make.affine(layout.outputHiddenSize, merged, token);
  }
  return tower;
}

VisionTower towerNamed(const std::string &name) {
  if (name == "qwen") return VisionTower::Qwen;
  if (name == "pixtral") return VisionTower::Pixtral;
  throw std::invalid_argument("no benchmark of the tower " + name);
}

ImageGrid gridOf(const std::string &text) {
  const size_t by = text.find('x');
  const ImageGrid grid{static_cast<uint32_t>(std::stoul(text)), static_cast<uint32_t>(std::stoul(text.substr(by + 1)))};
  if (!grid.valid()) throw std::invalid_argument("no grid of patches: " + text);
  return grid;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      const uint32_t encodes = argc > 2 ? static_cast<uint32_t>(std::stoul(argv[2])) : 9;
      if (argc < 2 || !encodes) {
        std::cerr << "usage: vision-tower-benchmark METALLIB [encodes [qwen|pixtral [HxW...]]]\n";
        return 2;
      }
      MetalBackend backend(argv[1]);
      const Tower tower = makeTower(backend, towerNamed(argc > 3 ? argv[3] : "qwen"));
      const VisionLayout &layout = tower.weights.layout;
      std::vector<ImageGrid> grids{{6, 8}, {8, 8}, {16, 24}, {32, 32}, {64, 64}};
      if (argc > 4) grids.clear();
      for (int index = 4; index < argc; ++index) grids.push_back(gridOf(argv[index]));
      const auto largest = std::ranges::max(grids, {}, &ImageGrid::patches);
      const auto encoder = ImageEncoder::make(backend, tower.weights, static_cast<uint32_t>(largest.patches()));
      for (const ImageGrid &grid : grids) {
        const MetalBuffer pixels = backend.allocateBuffer(grid.pixelBytes(layout.patchSize), BufferStorage::Shared, "pixels");
        const MetalBuffer embeddings = backend.allocateBuffer(
            uint64_t{grid.mergedTokens()} * layout.outputHiddenSize * 2, BufferStorage::Private, "embeddings");
        CommandGraph graph;
        encoder->encode(graph, grid, pixels, embeddings, {0, layout.depth});
        const auto encode = [&] { return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e3; };
        static_cast<void>(encode());
        std::vector<double> times;
        for (uint32_t run = 0; run < encodes; ++run) times.push_back(encode());
        std::sort(times.begin(), times.end());
        const double median = times[times.size() / 2], products = tower.products(grid);
        std::printf("tower %ux%u: median %.3f ms, least %.3f; %.1f G products, %.1f T operations a second\n", grid.height,
                    grid.width, median, times.front(), products * 1e-9, 2 * products / median * 1e-9);
        for (const auto &[kernel, seconds] : splash::benchmark::replayDispatches(backend, graph.dispatches()))
          std::printf("  %8.3f ms %s\n", seconds * 1e3, kernel.c_str());
      }
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "vision-tower-benchmark: " << error.what() << '\n';
      return 1;
    }
  }
}
