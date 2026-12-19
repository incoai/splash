#pragma once

// Nemotron-H target (model/NemotronH.hpp): executes the 52-layer hybrid
// Mamba-2 / ungated ReLU^2 MoE / NoPE GQA architecture over Splash's shared
// QwenTarget interface.

#include "model/NemotronH.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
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

  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;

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
};

} // namespace splash::model
