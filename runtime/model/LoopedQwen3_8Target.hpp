#pragma once

#include "model/LoopedQwen3_8.hpp"
#include "model/Qwen3_8.hpp"
#include "model/QwenTarget.hpp"

#include <memory>
#include <vector>

namespace splash::model {

// Per-chunk scratch buffers owned by LoopedQwen3_8Target for recurrent passes,
// cross-pass mixing, LoRA projections, and unfused SwiGLU.
struct LoopedQwen3_8StepScratch final {
  metal::MetalBuffer anchor;     // BF16 [rows, hidden]
  metal::MetalBuffer mPrev;      // BF16 [rows, hidden]
  metal::MetalBuffer mRef;       // BF16 [rows, hidden] (for LoopCD-Hidden)
  metal::MetalBuffer wsSHat;     // BF16 [rows, hidden]
  metal::MetalBuffer wsConcat;   // BF16 [rows, 2 * hidden]
  metal::MetalBuffer normBuf;    // BF16 [rows, hidden]
  metal::MetalBuffer lowRank;    // BF16 [rows, max(maxMixerRank, maxLoraRank)]
  metal::MetalBuffer delta;      // BF16 [rows, max(hidden, intermediateSize, 12288)]
  metal::MetalBuffer mixed;      // BF16 [rows, hidden]
  metal::MetalBuffer upScratch;  // BF16 [rows, intermediateSize]
};

// QwenTarget implementation for Looped-Qwen3.8-27B:
//   - Shares the 64 physical Qwen3_8Weights layers without duplicating weights.
//   - Exposes `schedule_.applications()` logical layers (80 for T=2, 96 for T=3)
//     to Splash's shared KV pool, GDN state storage, and DFlash2 controller.
//   - Runs unmodified fast paths on frozen layers (prelude, core pass 0,
//     unadapted coda) and injects WorkspaceEntry / CrossPassMixer / Pass-Gated
//     LoRA / LoopCD-Hidden on looped passes and adapted coda layers.
class LoopedQwen3_8Target final : public QwenTarget {
public:
  LoopedQwen3_8Target(const Qwen3_8Weights &weights, const LoopedQwen3_8AdapterWeights &adapter,
                      const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                      const ops::ExecutionPlans &operators, uint32_t prefillChunks = 1);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                             std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;

  [[nodiscard]] const LoopedQwen3_8Schedule &schedule() const noexcept { return schedule_; }

private:
  friend class QwenTarget;

  struct LoopedPrefillStep final : PrefillStep {
    const LoopedQwen3_8StepScratch *loopScratch = nullptr;
  };

  void addPrefillBegin(LoopedPrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t application) const { return schedule_.isFullAttention(application); }
  void addPrefillLayer(LoopedPrefillStep &step, uint32_t application) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }
  void addPrefillExperts(LoopedPrefillStep &step, uint32_t application) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(LoopedPrefillStep &step) const;

  void addAdaptedGdnMixer(LoopedPrefillStep &step, const QwenGdnWeights &mixer, const LoopedQwen3_8LayerLora &lora,
                          ops::PreparedInput normalized, BlockOutput output) const;
  void addAdaptedAttentionMixer(LoopedPrefillStep &step, const QwenAttentionWeights &mixer,
                                const LoopedQwen3_8LayerLora &lora, ops::PreparedInput normalized,
                                BlockOutput output) const;
  void addAdaptedDenseFfn(LoopedPrefillStep &step, uint32_t physicalLayer, const Qwen3_8LayerWeights &layer,
                          const LoopedQwen3_8LayerLora &lora, metal::MetalBuffer residual,
                          metal::MetalBuffer output) const;

  LoopedQwen3_8StepScratch allocateScratch(uint32_t rows, const char *prefix);

  const Qwen3_8Weights &weights_;
  const LoopedQwen3_8AdapterWeights &adapter_;
  LoopedQwen3_8Schedule schedule_;
  std::vector<LoopedQwen3_8StepScratch> prefillScratch_;
  LoopedQwen3_8StepScratch decodeScratch_;
  QwenTargetScratchBytes scratchBytes_{};
};

// Computes the expanded QwenTargetGeometry for Looped-Qwen3.8-27B, mapping
// physical DFlash2 capture layer IDs to their final logical application IDs.
[[nodiscard]] QwenTargetGeometry loopedQwen3_8Geometry(const Qwen3_8Weights &weights,
                                                       const LoopedQwen3_8Config &config,
                                                       std::span<const uint32_t> physicalCaptureLayers);

[[nodiscard]] QwenTargetScratchBytes loopedQwen3_8ScratchBytes(const QwenTargetGeometry &geometry,
                                                               uint32_t prefillChunks) noexcept;

} // namespace splash::model
