#pragma once

#include "metal/abi/Hy4Forward.h"
#include "model/EngramHash.hpp"
#include "model/QwenTarget.hpp"
#include "model/QwenTargetFiles.hpp"
#include "model/SparseRowStore.hpp"

#include <array>
#include <string_view>

namespace splash::model {

class GgufFile;
struct GgufTargetPlan;

inline constexpr uint32_t kHy4PrefillTileRows = 256;

struct Hy4Layout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "hy_v4_flash_text";
  static constexpr std::string_view ggufArchitecture = "hy_v4_flash";
  static constexpr bool loadsSafetensors = false;
  // Its vision tower (ops::kHy4VisionLayout), from its GGUF's hy_v4_flash
  // mmproj (model/Hy4Vision.hpp).
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Hy4;

  // Per-layer head counts, sliding windows, indexers and Engram locations
  // are populated from the GGUF-derived text config.
  constexpr Hy4Layout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = 42,
                          .hiddenSize = 3072,
                          .vocabularySize = 120832,
                          .attentionWidth = 64 * 256,
                          .attentionQueryHeads = 64,
                          .attentionKvHeads = 1,
                          .attentionHeadDimension = 576,
                          .attentionGate = true,
                          // It loads no safetensors checkpoint (loadsSafetensors),
                          // whose norm storage this tells; its q and k norms are 1-centred.
                          .attentionNormMean = 1.0F,
                          .rotaryPairs = 32,
                          .rotaryTheta = 10'000'000.0F,
                          .slidingWindow = 512,
                          .fullAttentionPeriod = 1,
                          .stopTokens = {120025},
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = 13824,
                          .experts = 512,
                          .expertsPerToken = 16,
                          .expertIntermediateSize = 1536,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 1,
                          .sharedExpertGate = false,
                          .expertSelectionBias = true,
                          .expertRoutedScale = 3.998F,
                          .leadingDenseLayers = 1,
                          .hy4 = {.queryRank = 1024,
                                  .kvRank = 512,
                                  .qkHeadDimension = 256,
                                  .valueHeadDimension = 256,
                                  .expertLatentSize = 1536,
                                  .nextnLayers = 1,
                                  .hcStreams = 4,
                                  .hcEpsilon = 1e-6F,
                                  .hcMagnitude = 2.0F,
                                  .normEpsilon = 1e-5F,
                                  .slidingRopeTheta = 10'000.0F,
                                  .swigluLimit = 10.0F,
                                  .indexerHeads = 16,
                                  .indexerHeadDimension = 128,
                                  .indexerTopK = 2048,
                                  .indexerPool = 4,
                                  .engramNgram = 3,
                                  .engramHeads = 8,
                                  .engramHeadDimension = 96,
                                  .engramPadToken = 120002},
                          // Its latent rows are each token's key and value at once
                          // (kv::Layout::latentRows): INT8 and BF16, and the rotated
                          // formats of one width for both, rot8 and rot4; not
                          // rot-k8v4, nor NVFP4.
                          .kvFormats = kv::kElementFormats | kv::formatBit(kv::Format::Rotated8) |
                                       kv::formatBit(kv::Format::Rotated4),
                          // Its latent attention holds none of the Qwen
                          // layers' projections a LoRA adapter updates.
                          .loraAdapters = false},
                         "Hy4-flash"} {}
  bool operator==(const Hy4Layout &) const = default;
};

struct Hy4MixWeights final {
  metal::MetalBuffer fn;
  metal::MetalBuffer scale;
  metal::MetalBuffer base;
};

struct Hy4EngramWeights final {
  ops::Projection kv;
  metal::MetalBuffer kvBias;
  metal::MetalBuffer gate;
  metal::MetalBuffer lookupNorm;
  metal::MetalBuffer preGamma;
  metal::MetalBuffer hcScale;
};

struct Hy4IndexerWeights final {
  ops::QuantizedSegment query;
  ops::QuantizedSegment key;
  ops::NormWeights keyNorm;
  ops::QuantizedSegment headWeights;
  ops::QuantizedSegment compressorValue;
  ops::QuantizedSegment compressorGate;
  metal::MetalBuffer compressorApe;
  ops::NormWeights compressorNorm;
};

struct Hy4MoeWeights final {
  ops::Projection routedDown;
  ops::Projection routedUp;
  ops::BlockMoeWeights block;
  QwenDenseFfnWeights shared;
};

struct Hy4LayerWeights final {
  std::optional<Hy4EngramWeights> engram;
  Hy4MixWeights attentionMix;
  ops::NormWeights attentionNorm;
  ops::Projection queryA;
  ops::NormWeights queryNorm;
  ops::Projection queryB;
  ops::Projection kvA;
  ops::NormWeights kvNorm;
  // Native GGUF rows, grouped by query head.
  ops::QuantizedSegment keyB;
  ops::QuantizedSegment valueB;
  ops::Projection attentionGate;
  ops::Projection attentionOutput;
  metal::MetalBuffer attentionSinks;
  ops::NormWeights postAttentionNorm;
  std::optional<Hy4IndexerWeights> indexer;
  Hy4MixWeights ffnMix;
  ops::NormWeights ffnNorm;
  std::variant<std::monostate, QwenDenseFfnWeights, Hy4MoeWeights> ffn;
  ops::NormWeights postFfnNorm;
};

// Its routed experts beside its shared one, which the family templates find in no other place.
[[nodiscard]] inline const ops::BlockMoeWeights *qwenMoeBlock(const Hy4LayerWeights &layer) noexcept {
  const auto *moe = std::get_if<Hy4MoeWeights>(&layer.ffn);
  return moe ? &moe->block : nullptr;
}

struct Hy4MtpWeights final {
  ops::NormWeights embeddingNorm, hiddenNorm;
  ops::Projection inputProjection;
  ops::NormWeights headNorm;
  Hy4LayerWeights layer;
  uint32_t heads = 0;
  uint64_t actualAllocatedBytes = 0;
};

// The MTP block of a target whose GGUF holds none: another Hy4-flash GGUF's,
// its files (one, or the parts of a split) in the model's mtp/, of which the
// loader reads the block's tensors alone. The block is a layer of the same
// trunk, so any quantization of the model holds one the target can draft
// with; its quantization is its file's, whatever the target's.
struct Hy4MtpSource final {
  static constexpr std::string_view directory = "mtp";
  // The layout of the file that holds the block: the target's, with the one
  // nextn block its own GGUF lacks.
  template <class Layout> [[nodiscard]] static constexpr Layout layout(Layout target) noexcept {
    if (target.hy4.mtpExternal) target.hy4.nextnLayers = 1;
    return target;
  }
  // Whether the block loads: only where every routed expert stays resident.
  // Its 512 experts, 3.59 GB of Q8_0, have no store, so a target whose
  // experts stream decodes without it (model sizing counts it among them,
  // StreamableWeights::expertBytes).
  [[nodiscard]] static constexpr bool loads(const Hy4Layout &target, bool expertsStream) noexcept {
    return target.hy4.mtpEnabled && !expertsStream;
  }
};

// Tencent's DFly2 block drafter for Hy4-flash (AngelSpec DSpark without its
// Markov head, on DFlash's backbone): five dense layers of the trunk's gated
// absorbed MLA with sinks, each reading a target layer's latents at that
// layer's indexer picks for the last accepted token, as the GGUF
// dev/tools/hy4_dfly_gguf.py writes from the checkpoint's last shard. Its
// GGUF's metadata tells DFly2 from Hy4.1-flash's DFly2.1 (Hy4DflyWeights).
struct Hy4DflyLayout final {
  static constexpr std::string_view ggufArchitecture = "hy4-dfly";
  // Its GGUF in the model's draft/, as --draft-model installs it.
  static constexpr std::string_view directory = "draft", fileName = "hy4-dfly.gguf";
  static constexpr uint32_t layers = 5, heads = 32, blockSize = HY4_DFLY_BLOCK, maskToken = 120009;
  // The blocks a GGUF may record (hy4-dfly.block_size): 6, the five drafts
  // the checkpoint serves, or the trained 8; both hold the same weights,
  // which run in the trained block.
  [[nodiscard]] static constexpr bool recordedBlock(uint64_t slots) noexcept { return slots == 6 || slots == 8; }
  static constexpr std::array<uint32_t, layers> targetLayers{25, 29, 33, 37, 41};
};

struct Hy4DflyWeights final {
  // Each layer's attention fields and its dense FFN (ffnNorm before it).
  std::vector<Hy4LayerWeights> layers;
  ops::NormWeights fusionEmbeddingNorm, fusionHiddenNorm;
  ops::Projection fusionProjection;
  // A gate (fp32 [width]) a slot the fused anchor joins, slot-major.
  metal::MetalBuffer fusionGate;
  // [hidden_norm(h) :: embed_norm(embedding of the token before)] through a
  // SwiGLU: DFly2's hidden correction adds its down projection to h, DFly2.1's
  // logit correction projects it to `correctionRank` (correctionDown) and
  // that to the vocabulary (correctionOut, bf16 [vocabulary][rank]), scaled
  // per draft (correctionScale, fp32 [drafts]), onto h's logits.
  ops::NormWeights correctionHiddenNorm, correctionEmbeddingNorm;
  ops::Projection correctionGate, correctionUp, correctionDown;
  ops::QuantizedSegment correctionOut;
  metal::MetalBuffer correctionScale;
  ops::NormWeights finalNorm;
  // The confidence head over a draft's hidden row, beside its scaled
  // correction rank where confidenceWithCorrection.
  metal::MetalBuffer confidence, confidenceBias;
  uint32_t intermediateSize = 0;
  // The block's slots a lane (its anchor's and its masks'); the first slots
  // the fused anchor joins; whether a block's draft k reads its slot k (DFly2.1
  // samples its first draft from its anchor's slot) or k + 1; the logit
  // correction's rank, 0 for DFly2's hidden correction.
  uint32_t blockSlots = HY4_DFLY_BLOCK, fusionSlots = 1;
  bool sampleFromAnchor = false;
  uint32_t correctionRank = 0;
  bool confidenceWithCorrection = false;
  // The block's slot of draft k (0 for the first).
  [[nodiscard]] uint32_t draftSlot(uint32_t draft) const noexcept { return sampleFromAnchor ? draft : draft + 1; }
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

struct Hy4Weights final : QwenTargetWeightsBase {
  Hy4Layout layout;
  std::vector<Hy4LayerWeights> layers;
  std::optional<Hy4MtpWeights> mtp;
  std::optional<Hy4DflyWeights> dfly;
  Hy4MixWeights headMix;
  ops::NormWeights finalNorm;
  uint32_t engramFormat = GGUF_ROW_F8_E4M3;
  metal::MetalBuffer engramTokenMap, engramMultipliers, engramPrimes, engramOffsets;
  [[nodiscard]] EngramHashTables engramHash() const noexcept;

};

[[nodiscard]] uint64_t hy4EngramHashBytes(const Hy4Layout &layout);
void requireHy4Layout(const Hy4Layout &layout);
[[nodiscard]] uint32_t hy4MtpHeads(const GgufFile &file, const QwenTargetDimensions &layout);
struct Hy4EngramTable final {
  SparseRowTable table;
  uint32_t format = GGUF_FMT_COUNT;
};

[[nodiscard]] Hy4EngramTable hy4EngramTable(const GgufFile &target, const Hy4Dimensions &dims);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Hy4Layout &layout);
[[nodiscard]] Hy4Weights loadTargetWeights(metal::MetalBackend &backend, Hy4Layout layout,
                                           const QwenTargetFiles &files);
// Its GGUFs' plan (model/Hy4Gguf.cpp); its drafts' are in model/Hy4Gguf.hpp.
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Hy4Layout &layout);

[[nodiscard]] QwenTargetGeometry qwenTargetGeometry(const Hy4Weights &weights,
                                                     std::span<const uint32_t> captureLayers);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Hy4Layout &layout, const QwenTargetGeometry &geometry,
                                                              uint32_t prefillChunks, uint64_t tableRowBytes);
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Hy4Weights &weights, const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);

} // namespace splash::model
