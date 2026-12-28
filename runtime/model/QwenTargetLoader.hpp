#pragma once

#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/QwenTarget.hpp"
#include "model/QwenTargetFiles.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightStore.hpp"
#include "ops/GDN.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace splash::model {

inline constexpr uint64_t kFloat32Bytes = 4;

// A GGUF's GDN output keeps llama.cpp's tiled value-head order, a safetensors target's the grouped one.
struct BlockTargetFormat final {
  bool float32Norms = true;
  ops::GdnHeadOrder gdnOutputOrder = ops::GdnHeadOrder::Tiled;
  double rmsEpsilon;

  [[nodiscard]] ops::NormWeights norm(WeightFile &file, uint32_t width, std::string_view label,
                                      std::optional<double> epsilon = std::nullopt) const {
    return readNorm(file, width, float32Norms, label, epsilon.value_or(rmsEpsilon));
  }
  [[nodiscard]] ops::Projection projection(WeightFile &file, uint32_t outputSize,
                                           uint32_t inputSize, std::string_view label) const {
    return readBlockProjection(file, outputSize, inputSize, label);
  }
  // The image's next segment or, with `columns`, its next segments up to that many output columns.
  struct FusedTensor final {
    constexpr FusedTensor(const char *label, uint32_t columns = 0) : label(label), columns(columns) {}
    std::string_view label;
    uint32_t columns;
  };
  // May leave padding columns past the last tensor.
  [[nodiscard]] ops::Projection fused(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                      std::initializer_list<FusedTensor> tensors) const;
  [[nodiscard]] ops::EmbeddingWeights embedding(WeightFile &file, uint32_t outputSize,
                                                uint32_t inputSize) const {
    return readBlockEmbedding(file, outputSize, inputSize, "embedding");
  }
};

// Reads the mixer sections that follow a layer's input norm, in file order.
[[nodiscard]] QwenMixerWeights readQwenMixer(WeightFile &file, const BlockTargetFormat &format,
                                             const QwenTargetDimensions &target,
                                             bool fullAttention);
// The q tensor holds each head's gates after its queries; with attentionGatesAfterQueries they are rows of their own.
[[nodiscard]] QwenAttentionWeights readQwenAttention(WeightFile &file, const BlockTargetFormat &format,
                                                     const QwenTargetDimensions &target);

[[nodiscard]] QwenDenseFfnWeights readDenseFfn(WeightFile &file, const BlockTargetFormat &format,
                                               const QwenTargetDimensions &target);

// Routed experts come from `store` when they stream, else through `resident`, the identity slot table.
struct MoeExperts final {
  std::shared_ptr<ExpertStore> store;
  metal::MetalBuffer resident;
};
[[nodiscard]] MoeExperts openMoeExperts(metal::MetalBackend &backend, const QwenTargetFiles &files,
                                        const QwenTargetDimensions &target, std::vector<uint32_t> passes = {});

// Reads a MoE block's sections in image order; `block` is the store's when its experts stream.
[[nodiscard]] ops::BlockMoeWeights readMoeBlock(WeightFile &file, const QwenTargetDimensions &target,
                                                const MoeExperts &experts, uint32_t block);

// Reads the head and the token table, or opens the store of one that streams; `before` reads what a family's head image
// holds before the final norm.
template <class Weights, class Layout, class Files, class Before = void (*)(WeightFile &)>
void readQwenTargetHead(Weights &result, const Layout &layout, Files &&files, const BlockTargetFormat &format,
                        Before before = [](WeightFile &) {}) {
  {
    WeightFile file = files.head();
    before(file);
    result.finalNorm = format.norm(file, layout.hiddenSize, "final-norm");
    result.logitsProjection = readHead(file, layout.vocabularySize, layout.hiddenSize);
    result.files.push_back(file.finish());
  }
  if (std::optional<TargetImages::StreamedTable> table = files.streamTable()) {
    result.tokenEmbedding = {layout.vocabularySize, layout.hiddenSize, ops::StoredRows({}, table->format)};
    result.streamedTable = std::move(table->store);
    result.files.push_back(std::move(table->record));
    return;
  }
  WeightFile file = files.embedding();
  result.tokenEmbedding = format.embedding(file, layout.vocabularySize, layout.hiddenSize);
  result.files.push_back(file.finish());
}

// Reads the images in file order; readFfn(file, layer weights, layer index) reads the family's FFN.
template <class Weights, class Layout, class Files, class ReadFfn>
[[nodiscard]] Weights
readQwenTargetWeights(const Layout &layout, Files &&files, const BlockTargetFormat &format, ReadFfn readFfn) {
  Weights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);

  for (uint32_t layerIndex = 0; layerIndex < layout.layers; ++layerIndex) {
    const bool fullAttention = layout.isFullAttentionLayer(layerIndex);
    WeightFile file = files.layer(layerIndex);
    auto &layer = result.layers.emplace_back();
    layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
    layer.mixer = readQwenMixer(file, format, layout, fullAttention);
    layer.postAttentionNorm = format.norm(file, layout.hiddenSize, "post-attention-norm");
    readFfn(file, layer, layerIndex);
    result.files.push_back(file.finish());
  }
  readQwenTargetHead(result, layout, files, format);
  return result;
}

// Throws unless a layout's dimensions are set and agree with each other.
template <class Layout> void requireQwenLayout(const Layout &layout) {
  const auto zero = [](auto... dimensions) { return ((dimensions == 0) || ...); };
  const auto nonzero = [](auto... dimensions) { return ((dimensions != 0) || ...); };
  const bool dense = layout.ffnKind == QwenFfnKind::Dense;
  const uint32_t ffnWidth = dense ? layout.intermediateSize : layout.expertIntermediateSize;
  const bool ffnZero = dense ? zero(ffnWidth)
                             : zero(layout.experts, layout.expertsPerToken, ffnWidth, layout.sharedExpertSlices) ||
                                   (layout.leadingDenseLayers && zero(layout.intermediateSize));
  const bool routingInconsistent =
      !dense && (layout.expertsPerToken > layout.experts || layout.leadingDenseLayers >= layout.layers);
  const bool gdn = layout.gdnLayerCount() != 0;
  const bool gdnZero = zero(layout.packedGdnWidth, layout.convolutionDimension, layout.gdnKeyHeads,
                            layout.gdnValueHeads, layout.gdnHeadDimension);
  if (ffnZero || !(layout.rotaryTheta > 0.0F) || (gdn && gdnZero) ||
      zero(layout.nativeContextTokens, layout.layers, layout.hiddenSize, layout.vocabularySize,
           layout.packedFullWidth, layout.attentionWidth, layout.attentionQueryHeads, layout.attentionKvHeads,
           layout.attentionHeadDimension, layout.rotaryPairs, layout.fullAttentionPeriod))
    throw WeightStoreError("Qwen target layout contains a zero dimension");
  const uint32_t kvWidth = 2 * layout.attentionKvHeads * layout.attentionHeadDimension;
  const auto attentionMask = [&](uint64_t mask) {
    return layout.attentionLayerCount() >= 64 || !(mask >> layout.attentionLayerCount());
  };
  const auto invalidSubset = [&](const ops::DraftVocabulary &subset) {
    return subset != ops::DraftVocabulary{} &&
           (subset.leading > subset.trailing || subset.trailing > layout.vocabularySize ||
            std::ranges::any_of(subset.rows(layout.vocabularySize), [](ops::Projection::RowRange range) {
              return range.first % QUANT_TILE_ROWS || range.count % QUANT_TILE_ROWS;
            }));
  };
  const bool draftRowsOutside = invalidSubset(layout.draftVocabulary) || invalidSubset(layout.narrowDraftVocabulary);
  if (routingInconsistent ||
      (gdn ? layout.gdnValueHeads % layout.gdnKeyHeads ||
                 layout.convolutionDimension !=
                     (2 * layout.gdnKeyHeads + layout.gdnValueHeads) * layout.gdnHeadDimension ||
                 // The GDN value rows are sized with attentionWidth throughout.
                 layout.gdnValueHeads * layout.gdnHeadDimension != layout.attentionWidth
           : nonzero(layout.packedGdnWidth, layout.convolutionDimension, layout.gdnKeyHeads, layout.gdnValueHeads,
                     layout.gdnHeadDimension)) ||
      layout.attentionWidth != layout.attentionQueryHeads * layout.attentionHeadDimension ||
      layout.packedFullWidth != (layout.attentionGate ? 2 : 1) * layout.attentionWidth + kvWidth ||
      !attentionMask(layout.unrotatedLayers) || !layout.kvLayout().valid() || !layout.gdnStateLayout().valid() ||
      draftRowsOutside)
    throw WeightStoreError("Qwen target layout is inconsistent");
}

// Loads through `read`(files' loader, format, experts); allocations and fingerprint cover the expert store's.
template <class Weights, class Layout, class Read>
[[nodiscard]] Weights
loadQwenTarget(metal::MetalBackend &backend, const Layout &layout, const QwenTargetFiles &files, Read read) {
  if constexpr (requires { layout.weightLayout(); })
    requireQwenLayout(layout.weightLayout());
  else
    requireQwenLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::vector<uint32_t> passes;
  if (layout.ffnKind == QwenFfnKind::SparseMoe) {
    if constexpr (requires { layout.loop(); }) {
      const uint32_t layers = layout.weightLayers();
      const auto loop = layout.loop();
      for (uint32_t layer = 0; layer < layers; ++layer)
        if (layout.isMoeLayer(layer)) passes.push_back(loop.isLoopLayer(layer) ? layout.loopPasses : 1u);
    } else if constexpr (requires { layout.schedule(); }) {
      const auto schedule = layout.schedule();
      for (uint32_t layer = 0; layer < layout.weightLayers; ++layer)
        if (layout.isMoeLayer(layer)) passes.push_back(schedule.isLoopLayer(layer) ? layout.loopPasses : 1u);
    }
  }
  const MoeExperts experts =
      layout.ffnKind == QwenFfnKind::SparseMoe ? openMoeExperts(backend, files, layout, std::move(passes))
                                               : MoeExperts{};
  Weights weights = [&] {
    if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
      return read(gguf->get(), BlockTargetFormat{.rmsEpsilon = layout.rmsEpsilon}, experts);
    SafetensorsTargetLoader &safetensors = std::get<std::reference_wrapper<SafetensorsTargetLoader>>(files).get();
    return read(safetensors,
                BlockTargetFormat{safetensors.float32Norms(), ops::GdnHeadOrder::Grouped, layout.rmsEpsilon}, experts);
  }();
  weights.experts = experts.store;
  weights.manifestFingerprintSha256 = weightManifestFingerprint(weights.files);
  weights.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return weights;
}

} // namespace splash::model
