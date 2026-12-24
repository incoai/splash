#include "model/Hy4Draft.hpp"

#include "ops/Hy4Forward.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace splash::model {

namespace {

// The share of a lane's DFly cycles that kept five drafts weighs each new
// cycle by 1 / kFullCycles (Lane::full).
constexpr float kFullCycles = 16.0F;
// The drafts DFly's block keeps before its last two can land (drafts).
constexpr uint32_t kFullDrafts = 5;

float rate(float logit) noexcept { return 1.0F / (1.0F + std::exp(-logit)); }

template <class T> T *contents(const metal::MetalBuffer &buffer, std::string_view label) {
  if (!buffer || buffer.storage() != metal::BufferStorage::Shared || !buffer.contents())
    throw std::logic_error(std::string(label) + " is not CPU-visible");
  return static_cast<T *>(buffer.contents());
}

// A draft step's uniform for a lane's chain draw at proposal position
// `position`, from the cycle's draft noise, which no verify row's uniform
// shares.
float chainUniform(uint64_t noise, uint32_t position) noexcept {
  uint64_t value = noise + (uint64_t{position} + 1) * 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return float((value ^ (value >> 31)) >> 40) * 0x1p-24F;
}

// The MTP chain's chances of its drafts before the lane measured its own:
// the products of its prior's match rates (VerifyBudget::kMtpPrior).
std::array<float, Hy4Draft::kMtpDrafts> mtpChainPrior() noexcept {
  std::array<float, Hy4Draft::kMtpDrafts> chances{};
  float chance = 1.0F;
  for (uint32_t r = 0; r < chances.size(); ++r)
    chances[r] = chance *= rate(VerifyBudget::kMtpPrior.intercepts[r]);
  return chances;
}

std::vector<uint32_t> laneRows(uint32_t lanes) {
  std::vector<uint32_t> rows(lanes);
  std::iota(rows.begin(), rows.end(), 0U);
  return rows;
}

// Writes a lane's tree as a chain of `depth` drafts past its anchor, each
// row of draft probability `probability(r)` and of chance its chain's.
template <class Probability, class Chance>
void writeChain(const DecodeArena &arena, uint32_t lane, uint32_t depth, Probability probability, Chance chance) {
  const auto get = [&](DecodeTensor tensor) { return arena.get(lane, tensor); };
  auto *tree = contents<ops::TreeRow>(get(DecodeTensor::DraftTrees), "draft tree");
  auto *scores = contents<float>(get(DecodeTensor::DraftTreeScores), "draft scores");
  auto *draws = contents<uint8_t>(get(DecodeTensor::DraftTreeDraws), "draft draws");
  auto *caps = contents<float>(get(DecodeTensor::DraftTreeCaps), "draft caps");
  float chained = 1.0F;
  for (uint32_t r = 1; r <= depth; ++r) {
    tree[r] = {(2U << r) - 1U, static_cast<uint16_t>(r - 1), static_cast<uint16_t>(r)};
    chained *= chance(r - 1);
    scores[2 * r] = probability(r - 1);
    scores[2 * r + 1] = chained;
    caps[r] = 1.0F;
    std::fill_n(draws + uint64_t{r} * SPLASH_TREE_CHILDREN, SPLASH_TREE_CHILDREN, uint8_t{0xff});
  }
  *contents<uint32_t>(get(DecodeTensor::DraftTreeSizes), "draft tree size") = depth + 1;
}

} // namespace

Hy4Draft::Hy4Draft(Hy4Target &target, DecodeArena &arena, const ops::Sampling &sampling, const kv::PageStorage &kv,
                   const QwenTargetGeometry &geometry, uint32_t blockSize, float fullShare,
                   const VerifyBudget *budget)
    : target_(target), arena_(arena), sampling_(sampling), kv_(kv), geometry_(geometry), blockSize_(blockSize),
      fullShare_(fullShare), budget_(budget) {}

const VerifyBudget::Acceptance &Hy4Draft::prior(const Hy4Target &target) noexcept {
  return target.dfly() ? VerifyBudget::kDflyConfidencePrior : VerifyBudget::kMtpPrior;
}

// How many of its block's drafts a DFly lane drafts. The block's last two
// land only on a cycle that keeps its first five, and cost about a tenth of
// a cycle (their corrections, heads and verify rows), so a lane drafts them
// while at least fullShare_ of its DFly cycles keep five drafts: code and
// math do, thinking and chat text do not.
uint32_t Hy4Draft::drafts(const Lane &lane) const noexcept {
  return lane.full >= fullShare_ ? kMostDrafts : kFullDrafts;
}

uint32_t Hy4Draft::holds(const Lane &lane) const noexcept {
  if (!dfly()) return std::min(blockSize_ - 1, kMtpDrafts);
  return mtp() || lane.ready ? drafts(lane) : 0;
}

// The chances that the target keeps each of a DFly lane's block's drafts
// where it kept those before it, by position: the block's confidence where
// the cycle read it, under the acceptance model; else what the target kept
// of the lane's own drafts there (Kept), held to a prior; under --verify-rows
// all, whose cycles learn nothing, DFly's prior alone. The prior is the
// acceptance model's, which every lane of the lane's sampling policy shares,
// but no less than DFly's reference rate where the lane keeps the draft
// before at that rate or better, and no less than the lane's chance of the
// draft before otherwise, so a lane that keeps its drafts reaches for the
// next one whatever the lanes before it kept.
std::array<float, Hy4Draft::kMostDrafts> Hy4Draft::keeps(const Lane &lane, bool samples) const {
  std::array<float, kMostDrafts> keeps{};
  for (uint32_t r = 0; r < keeps.size(); ++r) {
    const float reference = rate(VerifyBudget::kDflyPrior.intercepts[r]);
    if (!budget_) {
      keeps[r] = reference;
      continue;
    }
    const VerifyBudget::Acceptance &model = budget_->acceptance(samples);
    const float shared = rate(model.intercepts[r]);
    const float least = std::max(shared, r ? std::min(reference, keeps[r - 1]) : reference);
    keeps[r] = lane.confidence ? rate(model.slope * (*lane.confidence)[r] + model.intercepts[r])
                               : lane.kept.chance(r, least);
  }
  return keeps;
}

std::vector<float> Hy4Draft::chances(const Lane &lane, bool samples, const std::vector<float> *kept) const {
  if (!dfly()) {
    if (kept) return *kept;
    static const std::array<float, kMtpDrafts> prior = mtpChainPrior();
    return {prior.begin(), prior.end()};
  }
  // A DFly lane is priced no deeper than it drafts: chances of drafts it
  // does not draft would have a step take rows of no lane for them.
  const std::array<float, kMostDrafts> keep = keeps(lane, samples);
  std::vector<float> chances(drafts(lane));
  float chance = 1.0F;
  for (uint32_t r = 0; r < chances.size(); ++r)
    chances[r] = chance *= keep[r];
  return chances;
}

bool Hy4Draft::chainBeats(std::span<const float> chances, std::span<const float> draft, uint32_t depth) noexcept {
  const auto expected = [&](std::span<const float> of) {
    float sum = 0.0F;
    for (size_t at = 0; at < std::min<size_t>(of.size(), depth); ++at) sum += of[at];
    return sum;
  };
  return expected(chances) > expected(draft);
}

void Hy4Draft::beginCycle() noexcept { part_ = Part::Whole; }

bool Hy4Draft::addBlock(metal::CommandGraph &graph, std::span<const Drafting> lanes) {
  part_ = Part::Block;
  if (!lanes.empty()) static_cast<void>(addDfly(graph, lanes, {}, {}, 0));
  if (part_ == Part::Drafts) return true;
  part_ = Part::Whole;
  return false;
}

void Hy4Draft::readConfidence() {
  // A confidence that follows the drafts holds those the block's command
  // drafted; past them, the lane's chances end (no draft there to keep).
  const uint32_t read = target_.dflyConfidenceFollowsDrafts() ? blockDepth_ : kMostDrafts;
  for (uint32_t i = 0; i < blockLaneCount_; ++i) {
    auto &logits = blockLanes_[i]->confidence.emplace();
    // Within what a probability of single precision keeps apart from 0 and 1.
    for (uint32_t draft = 0; draft < kMostDrafts; ++draft)
      logits[draft] = draft < read ? std::clamp(target_.dflyConfidence(i, draft), -12.0F, 12.0F) : -12.0F;
  }
}

void Hy4Draft::addDrafts(metal::CommandGraph &graph, std::span<const Drafting> lanes, const ops::StepRows &step,
                         const ops::DraftSelectorBuffers &selection, uint32_t widest) {
  if (!(dfly() && addDfly(graph, lanes, step, selection, widest))) addMtp(graph, lanes, step, selection);
  part_ = Part::Whole;
}

// The MTP block's chain of each drafting lane, each step's head run on the
// step before's token. Not capped at the step's widest lane as DFly's block
// is: an MTP row's chance is its own draft's, so the device's rows can give
// a lane more than the host's forecast did.
void Hy4Draft::addMtp(metal::CommandGraph &graph, std::span<const Drafting> lanes, const ops::StepRows &step,
                      const ops::DraftSelectorBuffers &selection) {
  uint32_t depth = std::min({step.laneCap - 1, step.rows - step.lanes, blockSize_ - 1, kMtpDrafts});
  for (const Drafting &lane : lanes) depth = std::min(depth, lane.depth);
  const auto count = static_cast<uint32_t>(lanes.size());
  if (!count || !depth) return;

  const uint32_t width = geometry_.hiddenSize;
  const auto seed = arena_.batchSlice(DecodeTensor::InputTokens, count);
  const auto hidden = arena_.all(DecodeTensor::FinalHidden);
  const ops::SamplingBuffers samplingInput = arena_.samplingBuffers(count);
  const auto next = samplingInput.outputTokens;
  const std::vector<uint32_t> ranks = laneRows(count);
  const std::array<ops::SamplingPolicy, kLaneCount> greedy{};
  for (uint32_t i = 0; i < count; ++i) {
    const Drafting &lane = lanes[i];
    lane.state->dfly = false;
    const auto &model = budget_ ? budget_->acceptance(lane.samples) : VerifyBudget::kMtpPrior;
    writeChain(arena_, lane.lane, depth, [](uint32_t) { return 0.5F; },
               [&](uint32_t r) { return rate(model.intercepts[r]); });
    contents<uint32_t>(seed, "MTP anchor tokens")[i] = lane.anchor;
    ops::RowCopy::add(graph, target_.mtpHidden(lane.auxiliary), {0, width}, hidden, {i, width}, 1, width);
  }
  const auto linear = arena_.linearScratch();
  const auto moe = arena_.target().moeScratch(0);
  for (uint32_t k = 0; k < depth; ++k) {
    std::array<Hy4Target::LayerStep, kLaneCount> sequences;
    std::array<ops::ChainDrawRow, kLaneCount> draws;
    for (uint32_t i = 0; i < count; ++i) {
      const Drafting &lane = lanes[i];
      sequences[i] = target_.mtpStep(lane.pages, lane.index, kv_, lane.context + k, 1, i, lane.auxiliary, {}, k);
      draws[i] = {lane.lane, lane.samples, lane.policy.temperature, lane.policy.topK, lane.policy.topP,
                  lane.policy.minP, chainUniform(lane.noise, k)};
    }
    target_.addMtp(graph, std::span(sequences).first(count), count, k ? next : seed, hidden, hidden, linear, moe);
    target_.addHeadBatch(graph, hidden, hidden, selection.logits, count, linear);
    // Every lane's most likely token, a greedy lane's proposal, then the
    // sampled lanes' draws in its place.
    sampling_.addInitial(graph, std::span(greedy).first(count), samplingInput, ranks, geometry_.stopTokens, {});
    ops::DraftSelector::addChainDraw(graph, geometry_.vocabularySize, selection.logits, next, selection, k,
                                     std::span(draws).first(count));
    for (uint32_t i = 0; i < count; ++i)
      ops::Hy4MtpOps::addTreeToken(graph, next, arena_.get(lanes[i].lane, DecodeTensor::DraftTreeTokens), i, k + 1);
  }
}

// DFly2's block drafter (Hy4Target::addDfly): one block of each lane's
// anchor and mask tokens through its layers, then its correction and the
// target's head draft by draft (Hy4Target::addDflyLogits), each draft's token
// the next one's previous token. Every drafting lane must hold the indexer
// picks its last commit kept (Lane::ready); otherwise the cycle drafts with
// the MTP block (false), or, without the block, the lane drafts nothing.
// DFly's block drafts its lanes in step, a head pass a draft for all of them,
// so it drafts no deeper than the step's widest lane: past it a pass drafts
// rows no lane verifies. Where the drafter's confidence follows its drafts
// (DFly2.1's reads each draft's logit correction), a block of greedy lanes
// before the step drafts them all in its own command, as deep as the lanes
// may verify, and the cycle's drafts copy their tokens; a cycle with a
// sampled lane drafts in its one command and reads no confidence.
bool Hy4Draft::addDfly(metal::CommandGraph &graph, std::span<const Drafting> lanes, const ops::StepRows &step,
                       const ops::DraftSelectorBuffers &selection, uint32_t widest) {
  const bool block = part_ == Part::Block, drafted = part_ == Part::Drafts;
  uint32_t depth = block ? kMostDrafts
                         : std::min({step.laneCap - 1, step.rows - step.lanes, kMostDrafts,
                                     widest ? widest - 1 : kMostDrafts});
  const bool chained = target_.dflyConfidenceFollowsDrafts();
  std::array<const Drafting *, kLaneCount> active{};
  uint32_t count = 0;
  for (const Drafting &lane : lanes) {
    if (!lane.state->ready) {
      if (mtp()) return false;
      continue;
    }
    // A sampled lane's draws follow the step's selector, so its block drafts
    // in the step's command.
    if (block && chained && lane.samples) return true;
    active[count++] = &lane;
    depth = std::min({depth, lane.depth, drafts(*lane.state)});
  }
  if (!count || !depth) return true;
  if (drafted && chained) depth = std::min(depth, blockDepth_);
  if (drafted) {
    bool same = count == blockLaneCount_;
    for (uint32_t i = 0; same && i < count; ++i) same = active[i]->lane == blockRows_[i];
    if (!same) throw std::logic_error("a DFly cycle's drafts are not its block's lanes'");
  }

  const uint32_t width = geometry_.hiddenSize;
  const auto seed = arena_.batchSlice(DecodeTensor::InputTokens, count);
  const auto hidden = arena_.all(DecodeTensor::FinalHidden);
  std::array<Hy4Target::DflyLane, kLaneCount> blocks;
  for (uint32_t i = 0; i < count; ++i) {
    const Drafting &lane = *active[i];
    if (!block) {
      lane.state->dfly = true;
      const std::array<float, kMostDrafts> keep = keeps(*lane.state, lane.samples);
      const auto &read = lane.state->confidence;
      // The draft's probability the acceptance model weighs: the block's
      // confidence where the cycle read it, else none.
      writeChain(arena_, lane.lane, depth, [&](uint32_t r) { return read ? rate((*read)[r]) : 0.5F; },
                 [&](uint32_t r) { return keep[r]; });
    }
    contents<uint32_t>(seed, "DFly anchor tokens")[i] = lane.anchor;
    if (!drafted) ops::RowCopy::add(graph, target_.mtpHidden(lane.auxiliary), {0, width}, hidden, {i, width}, 1, width);
    blocks[i] = {lane.context, lane.stateLane, lane.pages.front()};
  }
  const auto linear = arena_.linearScratch();
  if (!drafted) target_.addDfly(graph, std::span(blocks).first(count), kv_, seed, hidden, linear);
  const ops::SamplingBuffers samplingInput = arena_.samplingBuffers(count);
  const auto next = samplingInput.outputTokens;
  const std::vector<uint32_t> ranks = laneRows(count);
  const std::array<ops::SamplingPolicy, kLaneCount> greedy{};
  const metal::MetalBuffer kept = target_.dflyDrafts();
  if (block) {
    for (uint32_t i = 0; i < count; ++i) {
      blockLanes_[i] = active[i]->state;
      blockRows_[i] = active[i]->lane;
    }
    blockLaneCount_ = count;
    blockDepth_ = chained ? depth : 0;
    // Greedy drafts, each lane's most likely token, kept for the cycle's;
    // DFly2.1's heads of as many drafts as the logits hold in one pass.
    const metal::MetalBuffer logits = arena_.all(DecodeTensor::Logits);
    for (uint32_t k = 0; k < blockDepth_;) {
      const uint32_t heads = target_.dflyHeadDrafts(count, k, blockDepth_ - k, logits);
      if (heads) target_.addDflyHeads(graph, count, k, heads, logits, linear);
      for (const uint32_t first = k; k < first + std::max(heads, 1U); ++k) {
        ops::SamplingBuffers input = samplingInput;
        if (heads) input.logits = target_.dflyDraftLogits(logits, count, k - first);
        target_.addDflyLogits(graph, count, k, k ? next : seed, hidden, input.logits, linear, heads != 0);
        sampling_.addInitial(graph, std::span(greedy).first(count), input, ranks, geometry_.stopTokens, {});
        for (uint32_t i = 0; i < count; ++i) ops::Hy4MtpOps::addTreeToken(graph, next, kept, i, k * count + i);
      }
    }
    part_ = Part::Drafts;
    return true;
  }
  if (drafted && chained) {
    for (uint32_t k = 0; k < depth; ++k)
      for (uint32_t i = 0; i < count; ++i)
        ops::Hy4MtpOps::addTreeToken(graph, kept, arena_.get(active[i]->lane, DecodeTensor::DraftTreeTokens),
                                     k * count + i, k + 1);
    return true;
  }
  for (uint32_t k = 0; k < depth;) {
    const uint32_t heads = target_.dflyHeadDrafts(count, k, depth - k, selection.logits);
    if (heads) target_.addDflyHeads(graph, count, k, heads, selection.logits, linear);
    for (const uint32_t first = k; k < first + std::max(heads, 1U); ++k) {
      std::array<ops::ChainDrawRow, kLaneCount> draws;
      for (uint32_t i = 0; i < count; ++i) {
        const Drafting &lane = *active[i];
        draws[i] = {lane.lane, lane.samples, lane.policy.temperature, lane.policy.topK, lane.policy.topP,
                    lane.policy.minP, chainUniform(lane.noise, k)};
      }
      ops::SamplingBuffers input = samplingInput;
      const metal::MetalBuffer logits =
          heads ? target_.dflyDraftLogits(selection.logits, count, k - first) : selection.logits;
      if (heads) input.logits = logits;
      target_.addDflyLogits(graph, count, k, k ? next : seed, hidden, logits, linear, heads != 0);
      sampling_.addInitial(graph, std::span(greedy).first(count), input, ranks, geometry_.stopTokens, {});
      ops::DraftSelector::addChainDraw(graph, geometry_.vocabularySize, logits, next, selection, k,
                                       std::span(draws).first(count));
      for (uint32_t i = 0; i < count; ++i)
        ops::Hy4MtpOps::addTreeToken(graph, next, arena_.get(active[i]->lane, DecodeTensor::DraftTreeTokens), i,
                                     k + 1);
    }
  }
  return true;
}

void Hy4Draft::addCommit(metal::CommandGraph &graph, const QwenTargetCommitBuffers &buffers,
                         const ops::StepRows &step, std::span<const Committing> lanes) {
  const auto width = static_cast<uint32_t>(lanes.size());
  std::array<Hy4Target::LayerStep, kLaneCount> steps;
  for (uint32_t lane = 0; lane < width && mtp(); ++lane) {
    const uint32_t rows = std::min(step.laneCap, step.rows - width + 1);
    steps[lane] = target_.mtpStep(lanes[lane].pages, lanes[lane].index, kv_,
                                  static_cast<uint32_t>(lanes[lane].position), rows, lane, buffers.auxiliaryIn[lane],
                                  buffers.auxiliaryOut[lane]);
  }
  target_.addMtpCommit(graph, step, buffers, std::span(steps).first(width),
                       arena_.batchSlice(DecodeTensor::InputTokens, width), arena_.all(DecodeTensor::FinalHidden),
                       arena_.linearScratch());
  if (!dfly()) return;
  // The verify's layers kept their key lists: each lane keeps those of its
  // last retained row, which its next block reads.
  std::array<uint32_t, kLaneCount> stateLanes{};
  for (uint32_t lane = 0; lane < width; ++lane) stateLanes[lane] = lanes[lane].stateLane;
  target_.addDflyKeep(graph, buffers, width, std::span(stateLanes).first(width));
  for (const Committing &lane : lanes) lane.state->ready = true;
}

void Hy4Draft::learn(Lane &lane, bool forced, bool ended, uint32_t rows, uint32_t accepted,
                     bool learns) const noexcept {
  const bool drafted = lane.dfly && !forced;
  // Whether its block keeps five drafts shows only where the step verified
  // five, or the target refused one of the fewer it verified: a step of three
  // rows whose drafts the target all kept says nothing of the fifth.
  const uint32_t tested = std::max(rows, 1U) - 1;
  if (drafted && (tested >= kFullDrafts || accepted < tested))
    lane.full += ((accepted >= kFullDrafts ? 1.0F : 0.0F) - lane.full) / kFullCycles;
  if (!learns) return;
  const bool verified = drafted && !ended;
  lane.kept.observe(verified ? tested : 0, verified ? accepted : 0);
}

} // namespace splash::model
