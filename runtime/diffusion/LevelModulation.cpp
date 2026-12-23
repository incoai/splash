#include "diffusion/LevelModulation.hpp"

#include "Bfloat16.hpp"
#include "diffusion/Operators.hpp"

#include <algorithm>
#include <cmath>

namespace splash::diffusion {

std::vector<float> timeWaves(double time, uint32_t count) {
  std::vector<float> waves(count);
  for (uint32_t i = 0; i < count / 2; ++i) {
    const double angle = time * std::pow(1e4, -2.0 * i / count);
    waves[i] = static_cast<float>(std::cos(angle));
    waves[count / 2 + i] = static_cast<float>(std::sin(angle));
  }
  return waves;
}

void writeLevelModulation(const AffineMap &map, std::span<const float> level, std::span<uint16_t> table) {
  const std::vector<float> values = map.apply(level);
  const size_t hidden = values.size() / 4;
  std::ranges::fill(table, uint16_t{0});
  for (size_t half = 0; half < 2; ++half) {
    const auto scale = values.begin() + 2 * half * hidden, gate = scale + hidden;
    const auto to = table.begin() + half * kHalfRows * hidden;
    std::transform(scale, gate, to + kScaleRow * hidden, roundBfloat16);
    std::transform(gate, gate + hidden, to + kGateRow * hidden,
                   [](float value) { return roundBfloat16(std::tanh(value)); });
  }
}

std::vector<BlockTables> blockTables(metal::MetalBackend &backend, uint64_t hidden, size_t blocks,
                                     const std::function<AffineMap(size_t block)> &map,
                                     std::span<const std::vector<float>> levels) {
  std::vector<BlockTables> tables(levels.size());
  for (size_t block = 0; block < blocks; ++block) {
    const AffineMap modulation = map(block);
    for (size_t level = 0; level < levels.size(); ++level) {
      const metal::MetalBuffer &table = tables[level].emplace_back(
          backend.allocateBuffer(blockTableBytes(hidden, 1), metal::BufferStorage::Shared, "block modulation"));
      writeLevelModulation(modulation, levels[level],
                           {static_cast<uint16_t *>(table.contents()), DIFFUSION_MODULATION_ROWS * hidden});
    }
  }
  return tables;
}

uint64_t blockTableBytes(uint64_t hidden, size_t blocks) noexcept {
  return blocks * DIFFUSION_MODULATION_ROWS * hidden * sizeof(uint16_t);
}

AffineMap levelOutputMap(AffineMap layer, const AffineMap &scale, std::span<const float> level) {
  const std::vector<float> scales = scale.apply(level);
  for (size_t i = 0; i < layer.weights.size(); ++i) layer.weights[i] *= 1.0f + scales[i % scales.size()];
  return layer;
}

} // namespace splash::diffusion
