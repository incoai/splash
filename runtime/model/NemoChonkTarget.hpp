#pragma once

// A block's writes wait for the next block's mix, which adds them to the streams and reads its mixer's input. In a
// mixture that mix also reads the router's, before the mixer, so that streamed experts load beside the mixer.

#include "model/NemoChonk.hpp"
#include "model/NemoChonkSteps.hpp"
#include "model/QwenTarget.hpp"
#include "ops/StreamMix.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

class NemoChonkTarget final : public QwenTarget {
public:
  NemoChonkTarget(const NemoChonkWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                  const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneSplit *aneSplit) override;
  // Moves each lane's accepted index keys together, as addKvPathCommit does its K/V.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;
  void addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                       const ops::LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                       const metal::MetalBuffer &paths) const override;

private:
  // QwenTarget::addPrefillLayers drives the members below.
  friend class QwenTarget;

  struct PrefillStep : QwenTarget::PrefillStep {
    NemoChonkScratch scratch{};
    ops::LaneTable indexTables{};
    uint32_t indexLayerBytes = 0;
    // The mixer's input rows, from the block's mix to its projection.
    ops::PreparedInput normalized{};
  };
  // A block's constants. One without an FFN keeps all that its mixer left.
  struct Factors final {
    ops::StreamFactors mixerRead{}, mixerKeep{}, mixerGain{};
    ops::StreamFactors ffnRead{}, ffnKeep{1.0F, 1.0F, 1.0F, 1.0F}, ffnGain{};
    ops::StreamFactors mixtureRead{};
  };
  [[nodiscard]] static Factors factors(const NemoChonkLayerWeights &layer);

  [[nodiscard]] ops::StreamShape streamShape(const PrefillStep &step) const;
  // Stages a streamed table's rows, in a host step but where the tokens are there already.
  [[nodiscard]] ops::EmbeddingWeights tokenTable(metal::CommandGraph &graph, metal::MetalBuffer &tokens,
                                                 uint32_t rows, ops::StepKind step, bool written) const override;

  // Every stream starts as the embedding.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t block) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t block) const;
  // Whether a writing step's mixture runs beside its mixer: the projection scratch is then the mixer's alone.
  [[nodiscard]] bool pairsExperts(const PrefillStep &step, uint32_t block) const;
  // To the experts' input. Beside the mixer it need not fill the GPU, so it is not split over its inputs.
  [[nodiscard]] ops::LinearPlan latentDownPlan(const PrefillStep &step, uint32_t block) const;
  void addPrefillBeside(PrefillStep &step, uint32_t block) const;
  void addPrefillExperts(PrefillStep &step, uint32_t block) const;
  void addPrefillLayerEnd(PrefillStep &step, uint32_t block) const;
  // The readout, which drafts read past the last block.
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  // A mix with the writes of the block before `block`, without reads.
  [[nodiscard]] ops::StreamPass mixBefore(const PrefillStep &step, uint32_t block) const;
  void addMixer(PrefillStep &step, const NemoChonkDeltaWeights &mixer) const;
  void addMixer(PrefillStep &step, const NemoChonkAttentionWeights &mixer) const;
  void addMixerInput(PrefillStep &step, const ops::Projection &projection, const metal::MetalBuffer &packed) const;

  const NemoChonkWeights &weights_;
  NemoChonkSteps steps_;
  std::vector<Factors> factors_;
  ops::StreamFactors readout_{};
  bool pairsExperts_ = false;
};

} // namespace splash::model
