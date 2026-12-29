#pragma once

// A decoder whose layers `first` to `end` - 1 run `passes` times a token. Each layer application
// has its own KV and state over its weight layer's weights.

#include <cstdint>

namespace splash::model {

struct LayerLoop {
  uint32_t weightLayers = 0;
  uint32_t first = 0;
  uint32_t end = 0;
  uint32_t passes = 1;
  bool operator==(const LayerLoop &) const = default;

  [[nodiscard]] constexpr uint32_t loopLayers() const noexcept { return end - first; }
  [[nodiscard]] constexpr bool isLoopLayer(uint32_t layer) const noexcept { return layer >= first && layer < end; }
  [[nodiscard]] constexpr uint32_t applications() const noexcept {
    return weightLayers + (passes - 1) * loopLayers();
  }
  [[nodiscard]] constexpr uint32_t weightLayer(uint32_t application) const noexcept {
    if (application < first) return application;
    const uint32_t looped = application - first;
    if (looped < passes * loopLayers()) return first + looped % loopLayers();
    return application - (passes - 1) * loopLayers();
  }
  // 0 outside the loop.
  [[nodiscard]] constexpr uint32_t pass(uint32_t application) const noexcept {
    if (application < first || application - first >= passes * loopLayers()) return 0;
    return (application - first) / loopLayers();
  }
  // The last pass's for a loop layer.
  [[nodiscard]] constexpr uint32_t lastApplication(uint32_t layer) const noexcept {
    return layer < first ? layer : layer + (passes - 1) * loopLayers();
  }
};

} // namespace splash::model
