#pragma once

// Nemotron-H target (model/NemotronH.hpp): executes the 52-layer hybrid
// Mamba-2 / ungated ReLU^2 MoE / NoPE GQA architecture over Splash's shared
// QwenTarget interface.

#include "model/NemotronH.hpp"
#include "model/NemotronHMtp.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class NemotronHTarget final : public QwenTarget {
public:
  NemotronHTarget(const NemotronHWeights &weights, const QwenTargetGeometry &geometry,
                  metal::MetalBackend &backend, const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;

  // The MTP head's state is a function of the rows whatever the lane retained
  // (kNemotronMtpRing), so a fold's is its commit's.
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;

  // None where the experts stream: a cycle then verifies a row a lane, and
  // the head's own MoE block has no load beside the layers'.
  [[nodiscard]] uint32_t headDraftDepth() const noexcept override {
    return mtp_ && !weights_.experts ? weights_.layout.mtpDepth : 0;
  }
  void addHeadDraft(metal::CommandGraph &graph, const QwenHeadDraftLane &lane) const override;
  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;
  // The MTP head, for tests; null without one.
  [[nodiscard]] const NemotronHMtpHead *mtpHead() const noexcept { return mtp_ ? &*mtp_ : nullptr; }

private:
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t index) const {
    return weights_.layout.layerKind(index) == NemotronHLayerKind::Attention;
  }
  [[nodiscard]] bool isRecurrent(uint32_t index) const {
    return weights_.layout.layerKind(index) == NemotronHLayerKind::Mamba2;
  }
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  void addMamba2Layer(PrefillStep &step, const NemotronHMamba2Weights &mixer, const ops::NormWeights &norm,
                      const metal::MetalBuffer &input, const metal::MetalBuffer &output) const;
  void addMoeLayerRouting(PrefillStep &step, const NemotronHMoeWeights &moe, const ops::NormWeights &norm,
                          const metal::MetalBuffer &input, const metal::MetalBuffer &output) const;
  void addAttentionLayer(PrefillStep &step, const QwenAttentionWeights &attn, const ops::NormWeights &norm,
                         const metal::MetalBuffer &input, const metal::MetalBuffer &output) const;

  const NemotronHWeights &weights_;
  std::optional<NemotronHMtpHead> mtp_;
};

} // namespace splash::model
