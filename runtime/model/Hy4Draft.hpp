#pragma once

// Hy4-flash's drafts of a decode cycle (Runtime's cycles of a Hy4 target):
// the chain of its MTP block, the block of DFly2's drafter beside it or
// alone, and what each lane learns of them. A greedy lane's drafts are its
// heads' most likely tokens, which its verify rows accept by token match; a
// sampled lane's are draws from the heads' distributions under its policy
// (ops::DraftSelector::addChainDraw), which its verify rows test by
// rejection sampling, so the lane keeps draws from the target either way.
// Each draft is a chain of the lane's tree (ops::TreeRow), written as the
// DFlash2 draft's selector writes its trees.

#include "model/DraftKept.hpp"
#include "model/Hy4Target.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/VerifyBudget.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Sampling.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class Hy4Draft final {
public:
  // DFly2's block's drafts after its anchor.
  static constexpr uint32_t kMostDrafts = Hy4DflyLayout::blockSize - 1;
  static_assert(kMostDrafts == DraftKept::kPositions, "a lane counts each of DFly2's drafts");
  // The MTP block's chain's drafts.
  static constexpr uint32_t kMtpDrafts = 3;

  // A lane's draft state, which its request keeps.
  struct Lane final {
    // Its state lane holds the indexer picks of its last accepted token that
    // DFly's block reads (Hy4Target::addDflyKeep): set by a decode commit,
    // cleared whenever its lane or cache is rebuilt.
    bool ready = false;
    // DFly's block drafted its cycle in flight.
    bool dfly = false;
    // The share of its DFly cycles that kept five drafts or more, a running
    // mean over kFullCycles cycles from an even start (drafts).
    float full = 0.5F;
    DraftKept kept;
    // Its cycle's block's confidences of its drafts, logits by position,
    // where the cycle read them before its step (readConfidence).
    std::optional<std::array<float, kMostDrafts>> confidence;
    // The lookup chain its cycle set aside for its draft's chain (chain):
    // the target's retained tokens still label it, so that its rates learn
    // what the chain would have accepted.
    std::vector<uint32_t> setAside;
  };

  // A lane that drafts in a cycle, as the runtime binds it: its row of the
  // cycle's lanes, its anchor, the tokens its cache holds, its tree's depth,
  // its state lane's tables and auxiliary state, and its sampling.
  struct Drafting final {
    Lane *state = nullptr;
    uint32_t lane = 0;
    uint32_t anchor = 0;
    uint32_t context = 0;
    uint32_t depth = 0;
    uint32_t stateLane = 0;
    std::span<const metal::MetalBuffer> pages;
    metal::MetalBuffer index;
    metal::MetalBuffer auxiliary;
    ops::SamplingPolicy policy{};
    bool samples = false;
    uint64_t noise = 0;
  };

  // A lane of a verify's commit: its row of the step, its state lane's
  // tables, and the logical position of its anchor.
  struct Committing final {
    Lane *state = nullptr;
    uint32_t stateLane = 0;
    std::span<const metal::MetalBuffer> pages;
    metal::MetalBuffer index;
    uint64_t position = 0;
  };

  // `budget`: the cycles' acceptance model under --verify-rows auto, none
  // under --verify-rows all, whose cycles learn nothing.
  Hy4Draft(Hy4Target &target, DecodeArena &arena, const ops::Sampling &sampling, const kv::PageStorage &kv,
           const QwenTargetGeometry &geometry, uint32_t blockSize, float fullShare, const VerifyBudget *budget);

  [[nodiscard]] bool mtp() const noexcept { return target_.mtp(); }
  [[nodiscard]] bool dfly() const noexcept { return target_.dfly(); }

  // The acceptance prior the cycles' verify budget of `target` starts from.
  [[nodiscard]] static const VerifyBudget::Acceptance &prior(const Hy4Target &target) noexcept;
  // The drafts a lane's cycle holds at most: DFly's block's (drafts), the MTP
  // block's chain's, or none where DFly drafts alone and the lane holds no
  // picks yet (its first cycle after a prompt).
  [[nodiscard]] uint32_t holds(const Lane &lane) const noexcept;
  // The chances of a lane's drafts the step weighs: a DFly lane's, its
  // block's positions' (keeps), to the last it drafts; an MTP lane's, those
  // of its last tree (`kept`, where it has one), else the chain's prior.
  [[nodiscard]] std::vector<float> chances(const Lane &lane, bool samples, const std::vector<float> *kept) const;
  // Whether a lane's lookup chain (`chances`) takes its tree in place of its
  // draft: where it expects more accepted tokens, the sum of its chances, as
  // deep as `depth`, than the draft's (`draft`). Otherwise the lane sets the
  // chain aside (Lane::setAside).
  [[nodiscard]] static bool chainBeats(std::span<const float> chances, std::span<const float> draft,
                                       uint32_t depth) noexcept;

  // A cycle's start: its drafts are encoded whole in its one command.
  void beginCycle() noexcept;
  // Where the cycle's step follows its block's confidences: DFly's block of
  // `lanes` in a command of its own, `graph`, before the step is chosen.
  // False where it encodes none (a lane without its picks beside the MTP
  // block, which then drafts the cycle).
  [[nodiscard]] bool addBlock(metal::CommandGraph &graph, std::span<const Drafting> lanes);
  // Once the block's command has run: each of its lanes' confidences of its
  // drafts, which the lane's chances then follow.
  void readConfidence();
  // The cycle's drafts of `lanes` into their trees, through the cycle's
  // step: DFly's where it loaded and every lane holds its picks, else the MTP
  // block's chain. `widest` is the step's most rows a lane by the chances its
  // choice weighed (StepCosts::Choice::widest), 0 for none.
  void addDrafts(metal::CommandGraph &graph, std::span<const Drafting> lanes, const ops::StepRows &step,
                 const ops::DraftSelectorBuffers &selection, uint32_t widest);
  // The verify's commit of the drafters' states: the MTP block's rows of each
  // lane's retained path, and DFly's picks of its last retained row.
  void addCommit(metal::CommandGraph &graph, const QwenTargetCommitBuffers &buffers, const ops::StepRows &step,
                 std::span<const Committing> lanes);
  // A lane's learning at its cycle's commit: whether DFly's block keeps five
  // drafts, and, where `learns` (--verify-rows auto, a step the costs chose),
  // what the target kept of the drafts its step verified (`rows` past its
  // anchor). A cycle that verified none of its block's drafts (`forced` or
  // `ended` drafts) fades what it learned all the same, so that a lane whose
  // chances fell to a step of its anchor alone drafts again.
  void learn(Lane &lane, bool forced, bool ended, uint32_t rows, uint32_t accepted, bool learns) const noexcept;

private:
  enum class Part : uint8_t { Whole, Block, Drafts };
  void addMtp(metal::CommandGraph &graph, std::span<const Drafting> lanes, const ops::StepRows &step,
              const ops::DraftSelectorBuffers &selection);
  bool addDfly(metal::CommandGraph &graph, std::span<const Drafting> lanes, const ops::StepRows &step,
               const ops::DraftSelectorBuffers &selection, uint32_t widest);
  [[nodiscard]] uint32_t drafts(const Lane &lane) const noexcept;
  [[nodiscard]] std::array<float, kMostDrafts> keeps(const Lane &lane, bool samples) const;

  Hy4Target &target_;
  DecodeArena &arena_;
  const ops::Sampling &sampling_;
  const kv::PageStorage &kv_;
  const QwenTargetGeometry &geometry_;
  uint32_t blockSize_;
  float fullShare_;
  const VerifyBudget *budget_;
  // What of a DFly draft addDfly encodes: all of it in the cycle's one
  // command, its block alone, or the drafts after a block of their own; and
  // the block's lanes.
  Part part_ = Part::Whole;
  std::array<Lane *, kLaneCount> blockLanes_{};
  std::array<uint32_t, kLaneCount> blockRows_{};
  uint32_t blockLaneCount_ = 0;
  // The drafts a block's command drafted where the drafter's confidence
  // follows them (addDfly), else none.
  uint32_t blockDepth_ = 0;
};

} // namespace splash::model
