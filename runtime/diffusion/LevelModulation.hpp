#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Request.hpp"
#include "metal/MetalBackend.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// What a noise level makes of a denoiser that scales and gates its rows by it
// and does not shift them, as all but MiniMax-H3 do.
namespace splash::diffusion {

// `count` waves of a time: the cosines of its products with frequencies from 1
// down towards 1/10000, and then the sines.
[[nodiscard]] std::vector<float> timeWaves(double time, uint32_t count);

// Writes a block's modulation table at a level, bf16
// [DIFFUSION_MODULATION_ROWS][hidden], from its map of what the denoiser knows
// of the level to [half][scale, gate][hidden]. There are no shifts, and a tanh
// bounds the gates.
void writeLevelModulation(const AffineMap &map, std::span<const float> level, std::span<uint16_t> table);

// The tables of a denoiser whose blocks have a map each, by block. `map` loads a
// block's: all of them would take 0.5 to 1.3 GB, so each is gone before the next, and
// makes what it does at every one of `levels` first.
using BlockTables = std::vector<metal::MetalBuffer>;
[[nodiscard]] std::vector<BlockTables> blockTables(metal::MetalBackend &backend, uint64_t hidden, size_t blocks,
                                                   const std::function<AffineMap(size_t block)> &map,
                                                   std::span<const std::vector<float>> levels);
// What the tables of so many blocks take at a level.
[[nodiscard]] uint64_t blockTableBytes(uint64_t hidden, size_t blocks) noexcept;

// The output layer at a level, whose map `scale` makes a scale for each value
// of its rows, as one map of their LayerNorms.
[[nodiscard]] AffineMap levelOutputMap(AffineMap layer, const AffineMap &scale, std::span<const float> level);

// What a denoiser computes with at each noise level, made of layers that load for
// that and go again, so for all levels that are known at once.
template <class Level> class Levels final {
public:
  using Make = std::function<std::vector<Level>(std::span<const float> sigmas)>;
  explicit Levels(Make make) : make_(std::move(make)) {}

  // Has those of `sigmas`, and no others.
  void expect(std::span<const float> sigmas) {
    std::erase_if(levels_, [&](const auto &level) { return std::ranges::find(sigmas, level.first) == sigmas.end(); });
    std::vector<float> missing(sigmas.begin(), sigmas.end());
    std::ranges::sort(missing);
    const auto repeated = std::ranges::unique(missing);
    missing.erase(repeated.begin(), repeated.end());
    std::erase_if(missing, [&](float sigma) { return levels_.contains(sigma); });
    add(missing);
  }
  // Those that it has.
  [[nodiscard]] std::vector<float> sigmas() const {
    std::vector<float> all;
    for (const auto &[sigma, level] : levels_) all.push_back(sigma);
    return all;
  }
  [[nodiscard]] const Level &at(float sigma) {
    if (!levels_.contains(sigma)) add({&sigma, 1});
    return levels_.at(sigma);
  }
  // Refuses a step that has a level for each row.
  [[nodiscard]] const Level &at(const Step &step) {
    if (!step.levels.empty())
      throw std::invalid_argument("this denoiser has one noise level for all of an output's rows");
    return at(step.sigma);
  }

private:
  void add(std::span<const float> sigmas) {
    if (sigmas.empty()) return;
    std::vector<Level> made = make_(sigmas);
    for (size_t i = 0; i < sigmas.size(); ++i) levels_.emplace(sigmas[i], std::move(made[i]));
  }

  Make make_;
  std::map<float, Level> levels_;
};

} // namespace splash::diffusion
