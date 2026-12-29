#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace splash {

// The cap on what a cost sample counts for, as a multiple of its expected cost.
inline constexpr double kMostOverPrice = 2.0;

// Exponentially decayed least-squares sums of a cost's samples; each fit shrinks its line toward a prior
// worth kPriorSamples samples.
template <size_t Terms> class DecayedSums final {
public:
  static constexpr double kDecay = 0.97;
  static constexpr double kPriorSamples = 5.0;

  // The mean keeps the cap up where a stall tilted the line to next to nothing.
  [[nodiscard]] static double counted(double cost, double price, double mean) noexcept {
    return std::min(cost, kMostOverPrice * std::max(price, mean));
  }
  void add(const std::array<double, Terms> &terms) noexcept {
    for (size_t term = 0; term < Terms; ++term)
      sums_[term] = kDecay * sums_[term] + terms[term];
  }
  [[nodiscard]] const std::array<double, Terms> &sums() const noexcept { return sums_; }

private:
  std::array<double, Terms> sums_{};
};

} // namespace splash
