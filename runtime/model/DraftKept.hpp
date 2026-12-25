#pragma once

// A Hy4 DFly lane's own share of its block's drafts the target kept, by
// their position: the chances its cycles' step weighs (Hy4Draft's keeps), in
// place of the acceptance model every lane of a sampling policy shares
// (VerifyBudget), which fits the last 4096 labels of them all, some 1400
// cycles, and so follows no change of text: a thinking request after code and
// math ones kept 1.02 of 4.9 drafts a cycle with the shared model alone. Each
// DFly cycle counts its drafts the target verified under kept ones, a
// position's counts fading by a kCycles-th every cycle of the lane, verified
// or not. The chance is the counts' share held to a prior by kPrior rows of
// it, so a position the lane's steps stopped reaching returns to the prior,
// which reaches for it again.
#include <array>
#include <cstdint>

namespace splash::model {

class DraftKept final {
public:
  // DFly2's block's drafts after its anchor.
  static constexpr uint32_t kPositions = 7;
  static constexpr float kCycles = 24.0F;
  static constexpr float kPrior = 4.0F;
  // A cycle whose step verified the lane's first `verified` drafts, of which
  // the target kept the first `kept`.
  void observe(uint32_t verified, uint32_t kept) noexcept {
    for (uint32_t position = 0; position < kPositions; ++position) {
      seen_[position] *= 1.0F - 1.0F / kCycles;
      kept_[position] *= 1.0F - 1.0F / kCycles;
      if (position < verified && position <= kept) {
        seen_[position] += 1.0F;
        if (position < kept) kept_[position] += 1.0F;
      }
    }
  }
  // The chance that the target keeps the draft at `position`, from 0, where
  // it kept those before it, under the prior's `prior`.
  [[nodiscard]] float chance(uint32_t position, float prior) const noexcept {
    return position < kPositions ? (kept_[position] + kPrior * prior) / (seen_[position] + kPrior) : prior;
  }

private:
  std::array<float, kPositions> seen_{}, kept_{};
};

} // namespace splash::model
