#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace splash {

// The most times a cost sample counts what its line prices it at, or the
// samples' mean where larger (DecayedSums::counted), and a decode cycle's
// stall what its step tables predict (model::StepCosts::observeContext).
inline constexpr double kMostOverPrice = 2.0;

// The sums of a cost's latest samples that its line fits by least squares,
// each sample weighing kDecay times the next (about the last 33), as what a
// sample costs follows the work served: a decode cycle's by its rows
// (model::CostLine), a prefill command's by its rows and attention pairs
// (engine::PrefillCost). Each fit shrinks its line toward a prior of its own,
// worth kPriorSamples samples. A sample counts at most kMostOverPrice times
// the larger of its line's price and the mean (counted): the mean keeps the
// bound up where a stall tilted the line to next to nothing, since a bound at
// the line alone would hold it there, and a sample the bound cuts still
// counts, so that costs that step up and stay up move the line.
template <size_t Terms> class DecayedSums final {
public:
  static constexpr double kDecay = 0.97;
  static constexpr double kPriorSamples = 5.0;

  // What a sample of `cost` counts as where its line prices it at `price`
  // and the samples' mean cost is `mean`.
  [[nodiscard]] static double counted(double cost, double price, double mean) noexcept {
    return std::min(cost, kMostOverPrice * std::max(price, mean));
  }
  // Each sum kDecay times what it was, plus the sample's term.
  void add(const std::array<double, Terms> &terms) noexcept {
    for (size_t term = 0; term < Terms; ++term)
      sums_[term] = kDecay * sums_[term] + terms[term];
  }
  [[nodiscard]] const std::array<double, Terms> &sums() const noexcept { return sums_; }

private:
  std::array<double, Terms> sums_{};
};

} // namespace splash
