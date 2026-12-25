#pragma once

// Each lane's chances that the target accepts its tree's rows. A row's own chance, given its parent is accepted, is
// logit(p) = slope * logit(q) + intercepts[position] for its draft probability q, at most its cap.
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

class VerifyBudget final {
public:
  static constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  static constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint32_t kRefitCycles = 64;
  static constexpr uint32_t kLabels = 4096;
  // The prior's precision on the slope and on each intercept.
  static constexpr double kSlopePrecision = 50.0;
  static constexpr double kInterceptPrecision = 4.0;
  [[nodiscard]] static constexpr double priorPrecision(uint32_t parameter) noexcept {
    return parameter ? kInterceptPrecision : kSlopePrecision;
  }

  struct Acceptance final {
    float slope = 0.0F;
    std::array<float, kPositions> intercepts{};
    bool operator==(const Acceptance &) const = default;
  };
  static constexpr Acceptance kPrior{0.7F, {0.0F, -0.35F, -0.8F, -0.75F, -0.75F, -0.85F, -0.45F}};
  // Hy4's MTP chain: its three drafts matched at 0.60, 0.55 and 0.50, each given the last.
  static constexpr Acceptance kMtpPrior{0.0F, {0.405465F, 0.200671F, 0.0F}};
  // Hy4's DFly2 block: greedy text kept its rows at 0.69, 0.49, 0.36, 0.22, 0.13, 0.10 and 0.07, here each given the last.
  static constexpr Acceptance kDflyPrior{0.0F, {0.78F, 0.95F, 0.98F, 0.51F, 0.41F, 0.69F, 0.69F}};
  // By the confidence DFly2 gives each draft: fits have a slope of 1.2 to 1.35 and intercepts within 0.45 of none.
  static constexpr Acceptance kDflyConfidencePrior{1.25F, {}};

  explicit VerifyBudget(const Acceptance &prior = kPrior) : prior_(prior), acceptance_{prior, prior} {}

  // A draft row whose parent the lane's walk accepted: `position` is its depth less one, at most the last, `feature`
  // the logit of its draft probability, and `cap` the bound on its chance.
  struct Label final {
    uint32_t position = 0;
    float feature = 0.0F;
    bool accepted = false;
    float cap = 1.0F;
    bool operator==(const Label &) const = default;
  };

  struct Lane final {
    bool samples = false;
    std::vector<Label> labels;
  };

  // Labels each row whose parent lies on the target's path by whether the parent's selection is its token. `scores` are
  // pairs of draft probability and estimate; a row without a valid probability or cap is left out.
  [[nodiscard]] static std::vector<Label> treeLabels(std::span<const uint32_t> tokens,
                                                     std::span<const ops::TreeRow> rows,
                                                     std::span<const float> scores, std::span<const float> caps,
                                                     std::span<const uint32_t> selections);

  [[nodiscard]] const Acceptance &acceptance(bool samples) const noexcept { return acceptance_[samples]; }
  void observe(std::span<const Lane> lanes);

  // Oldest first.
  [[nodiscard]] std::vector<Label> labels(bool samples) const;
  // The maximum a posteriori model of `labels` under `prior`, by damped Newton steps from `start`.
  [[nodiscard]] static Acceptance fit(std::span<const Label> labels, const Acceptance &start,
                                      const Acceptance &prior = kPrior);
  // The chances of the rows past a lane's anchor, best first, at most `depth`: its latest `tree`'s merged with this
  // cycle's host `chain`'s.
  [[nodiscard]] static std::vector<float> laneChances(std::span<const float> tree, std::span<const float> chain,
                                                      uint32_t depth);

private:
  Acceptance prior_;
  // The greedy lanes', then the sampled ones'.
  std::array<Acceptance, 2> acceptance_;
  std::array<std::vector<Label>, 2> labels_;
  std::array<size_t, 2> next_{};
  uint64_t cycles_ = 0;
};

} // namespace splash::model
