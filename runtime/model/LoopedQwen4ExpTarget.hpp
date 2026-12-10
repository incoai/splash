#pragma once

#include "model/LoopedQwen4Exp.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4Steps.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

// Builds a QwenTargetGeometry expanded for Looped-Qwen3.8-Flash-Next (64 apps
// for T=2, 80 for T=3), including shared-expert projections for LoRA-adapted layers.
[[nodiscard]] QwenTargetGeometry loopedQwen4ExpGeometry(const Qwen4ExpWeights &weights,
                                                        const LoopedQwen4ExpConfig &config,
                                                        std::span<const uint32_t> physicalCaptureLayers);

// Total scratch bytes for LoopedQwen4ExpTarget (Qwen4Steps + recurrent/LoRA scratch).
[[nodiscard]] QwenTargetScratchBytes loopedQwen4ExpScratchBytes(const QwenTargetGeometry &geometry,
                                                                uint64_t tableRowBytes, uint32_t prefillChunks) noexcept;

struct LoopedQwen4ExpStepScratch final {
  metal::MetalBuffer anchor;     // FP32 [rows, streamWidth]
  metal::MetalBuffer mPrev;      // FP32 [rows, streamWidth]
  metal::MetalBuffer mRef;       // FP32 [rows, streamWidth]
  metal::MetalBuffer wsSHat;     // FP32 [rows, streamWidth]
  metal::MetalBuffer wsConcat;   // BF16 [rows, 2 * streamWidth]
  metal::MetalBuffer normBuf;    // BF16 [rows, streamWidth]
  metal::MetalBuffer lowRank;    // BF16 [rows, maxRank]
  metal::MetalBuffer deltaF32;   // FP32 [rows, streamWidth]
  metal::MetalBuffer mixed;      // FP32 [rows, streamWidth]
  metal::MetalBuffer sharedGate; // FP32 [rows]
  metal::MetalBuffer shGate;     // BF16 [rows, expertIntermediateSize]
  metal::MetalBuffer shUp;       // BF16 [rows, expertIntermediateSize]
  metal::MetalBuffer shOut;      // BF16 [rows, hiddenSize]
};

class LoopedQwen4ExpTarget final : public QwenTarget {
public:
  LoopedQwen4ExpTarget(const Qwen4ExpWeights &weights, const LoopedQwen4ExpAdapterWeights &adapter,
                       const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                       const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                        metal::MetalBuffer captured) const override;
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path) override;
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const override;
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  [[nodiscard]] std::vector<uint32_t> verifyTableRows(const ops::LaneRows &rows) const override;

private:
  friend class QwenTarget;

  struct SharedExpertProjections final {
    ops::Projection gate;
    ops::Projection up;
    ops::Projection down;
  };

  struct LoopedPrefillStep : QwenTarget::PrefillStep {
    Qwen4Scratch scratch{};
    std::vector<Qwen4Blocks> blocks{};
    Qwen4LaneBlocks laneBlocks{};
    std::span<const uint32_t> indexOffsets{};
    const LoopedQwen4ExpStepScratch *loopScratch = nullptr;
  };

  void addPrefillBegin(LoopedPrefillStep &step) const;
  [[nodiscard]] bool attends(uint32_t appIndex) const;
  void addPrefillLayer(LoopedPrefillStep &step, uint32_t appIndex) const;
  void addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                         metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t appIndex) const;
  void addPrefillExperts(LoopedPrefillStep &step, uint32_t appIndex) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(LoopedPrefillStep &step) const;

  ops::PreparedInput addMix(LoopedPrefillStep &step, const Qwen4HyperWeights &hyper, metal::MetalBuffer output,
                            const ops::Projection *next = nullptr) const;
  [[nodiscard]] std::vector<ops::AttentionBlocks> addPrefillQsa(LoopedPrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const;
  [[nodiscard]] std::vector<ops::AttentionBlocks> addDecodeQsa(LoopedPrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const;
  void addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const;

  [[nodiscard]] const LoopedQwen4ExpLayerLora *loraForApplication(uint32_t appIndex) const noexcept;
  void addAdaptedGdnMixer(LoopedPrefillStep &step, const QwenGdnWeights &mixer, const LoopedQwen4ExpLayerLora &lora,
                          ops::PreparedInput normalized, BlockOutput output) const;
  void addAdaptedQsaMixer(LoopedPrefillStep &step, const QwenAttentionWeights &mixer,
                          const LoopedQwen4ExpLayerLora &lora, ops::PreparedInput normalized, BlockOutput output,
                          std::span<const ops::AttentionBlocks> blocks) const;
  void addAdaptedSharedExpert(LoopedPrefillStep &step, uint32_t physLayer, const LoopedQwen4ExpLayerLora &lora) const;

  LoopedQwen4ExpStepScratch allocateLoopScratch(uint32_t rows, const char *prefix);

  const Qwen4ExpWeights &weights_;
  const LoopedQwen4ExpAdapterWeights &adapter_;
  LoopedQwen4ExpSchedule schedule_;
  Qwen4Steps steps_;
  std::vector<SharedExpertProjections> sharedProjs_;
  std::vector<LoopedQwen4ExpStepScratch> prefillLoopScratch_;
  LoopedQwen4ExpStepScratch decodeLoopScratch_{};
  QwenTargetScratchBytes loopScratchBytes_{};
};

} // namespace splash::model
