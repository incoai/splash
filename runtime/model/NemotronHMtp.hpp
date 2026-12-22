#pragma once

// A Nemotron-H target's MTP head (NemotronHMtpWeights): its chain of greedy
// drafts, and its state, the K/V rows of its own attention and the target's
// final-normed hidden rows, in a lane's auxiliary state (kNemotronMtpRing).
//
// The head's row at position t is the token at t + 1 fused with the target's
// hidden row at t. A context row's K/V is a projection of its fused row
// alone, so a prompt's rows and a verify's take the head's fusion and K/V
// projections, no attention and no MoE. The head attends without positions,
// so a K/V row's slot in the ring says nothing its attention reads.

#include "model/NemotronH.hpp"
#include "model/QwenTarget.hpp"

#include <algorithm>
#include <cstdint>
#include <span>

namespace splash::model {

class NemotronHMtpHead final {
public:
  NemotronHMtpHead(metal::MetalBackend &backend, const NemotronHWeights &weights, const QwenTargetGeometry &geometry,
                   const ops::ExecutionPlans &operators);

  // The bytes of the head's own scratch, for a target of `layout` whose decode
  // steps hold at most `stepRows` rows.
  [[nodiscard]] static uint64_t scratchBytes(const NemotronHLayout &layout, uint32_t stepRows) noexcept;
  // That scratch whole, zero at construction, and zeroed again once its
  // memory came back (QwenTarget::scratchBuffers).
  [[nodiscard]] metal::MetalBuffer scratch() const { return scratch_; }
  void clearScratch() const;

  // Each of a prompt chunk's sequences' state after its rows, and at each
  // state it captures inside them, from its state before them and `hidden`,
  // the chunk's rows of the last layer, not yet normed.
  void addPrefill(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                  const metal::MetalBuffer &hidden) const;
  // Each lane's state after a verify, from its state before it: the rows of
  // every row the step laid (kNemotronMtpRing), which the host placed.
  void addCommit(metal::CommandGraph &graph, const QwenTargetCommitBuffers &buffers, const ops::StepRows &step) const;
  // A lane's state as it is, into another cell.
  void addStateCopy(metal::CommandGraph &graph, const metal::MetalBuffer &from, const metal::MetalBuffer &to) const;
  // A lane's chain: each step's token fused with the hidden row before it
  // (the lane's last, then the step before's output), attending the lane's
  // ring and the chain's rows so far.
  void addDraft(metal::CommandGraph &graph, const QwenHeadDraftLane &lane) const;

  // The last chain's last step's logits, once its command completed.
  [[nodiscard]] std::span<const float> logits() const {
    return {static_cast<const float *>(logits_.contents()), weights_.layout.vocabularySize};
  }

private:
  // The rows a pass of the fusion takes at most: a prompt's rows run in
  // passes of these, a decode step's in one, whose rows past sixteen lanes
  // are more, which the buffers of a pass's rows then hold (contextRows).
  static constexpr uint32_t kRows = 256;
  [[nodiscard]] static constexpr uint32_t contextRows(uint32_t stepRows) noexcept {
    return std::max(kRows, stepStorageRows(stepRows));
  }
  // The rows a buffer of one row holds: the most a tile stores one in, and a
  // narrow MoE step's in-place matmul reads.
  static constexpr uint32_t kStepRows = 16;

  // The head's rows of `rows` tokens and their hidden rows (hidden_): the
  // fused rows (fused_), their norm (normalized_) and K/V rows (keyValue_).
  void addFusion(metal::CommandGraph &graph, const ops::Linear &linear, const metal::MetalBuffer &tokens,
                 uint32_t rows, const ops::LinearScratch &scratch) const;
  // Rows [begin, end) of a prompt chunk's sequence into its state `state`.
  void addPromptRows(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                     const QwenTargetPrefillSequence &sequence, const metal::MetalBuffer &hidden, uint32_t begin,
                     uint32_t end, const metal::MetalBuffer &state) const;
  // K/V rows of keyValue_ from row `row`, of positions from `position` on,
  // into the ring; and hidden rows of `source` alike.
  void addRing(metal::CommandGraph &graph, uint32_t row, uint64_t position, uint32_t rows,
               const metal::MetalBuffer &state) const;
  void addHidden(metal::CommandGraph &graph, const metal::MetalBuffer &source, uint32_t row, uint64_t position,
                 uint32_t rows, const metal::MetalBuffer &state) const;
  // The state's hidden rows, and position `position`'s into row `row` of
  // hidden_.
  [[nodiscard]] metal::MetalBuffer hiddenRows(const metal::MetalBuffer &state) const;
  void takeHidden(metal::CommandGraph &graph, const metal::MetalBuffer &state, uint64_t position, uint32_t row) const;
  void addNorm(metal::CommandGraph &graph, const metal::MetalBuffer &input, const ops::NormWeights &norm,
               const metal::MetalBuffer &output, uint32_t rows) const;
  [[nodiscard]] metal::MetalBuffer rowsOf(const metal::MetalBuffer &buffer, uint32_t row, uint32_t rows) const;

  metal::MetalBackend &backend_;
  const NemotronHWeights &weights_;
  const NemotronHMtpWeights &head_;
  const ops::ExecutionPlans &operators_;
  ops::MoePlan moe_;
  uint32_t width_ = 0;
  metal::MetalBuffer scratch_;
  metal::MetalBuffer input_, embedding_, hidden_, normalized_, fused_, keyValue_;
  metal::MetalBuffer chain_, queries_, attention_, attended_, shared_, dense_, output_, logits_, groupValues_,
      groupIndices_;
};

} // namespace splash::model
