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

namespace splash::model {

// The bytes of an F32 value in a target's images.
inline constexpr uint64_t kFloat32Bytes = 4;

// How a target's block images store its tensors; loadQwenTarget pairs each
// source's images with their format. Block images hold each tensor as one
// block-quantized segment, a fused projection as its tensors in output column
// order. A GGUF's keep its F32 norms and the GDN output projection's input
// columns in llama.cpp's tiled value-head order, so the GDN writes its output
// in it (a rotated Prism ML GGUF keeps them grouped, and rotateInputs,
// Qwen3_8.cpp, switches its GDN to that order); a safetensors target's
// (model/SafetensorsImage.hpp) keep its grouped value heads, and its norms
// bf16 as stored or F32 as safetensors::float32Norms says: the 1 + w of norms
// stored 1 below their multipliers, or widened for a geometry whose kernels
// read F32 norms alone. The norms of either are of the layout's epsilon
// (QwenTargetDimensions::rmsEpsilon), which whoever makes a format states: it
// has no default, and a norm of no epsilon names no kernel (ops::normKernel).
struct BlockTargetFormat final {
  bool float32Norms = true;
  ops::GdnHeadOrder gdnOutputOrder = ops::GdnHeadOrder::Tiled;
  double rmsEpsilon;

  // A norm of the layout's epsilon, or of `epsilon` where the layout states
  // another for it (a post norm's).
  [[nodiscard]] ops::NormWeights norm(WeightFile &file, uint32_t width, std::string_view label,
                                      std::optional<double> epsilon = std::nullopt) const {
    return readNorm(file, width, float32Norms, label, epsilon.value_or(rmsEpsilon));
  }
  [[nodiscard]] ops::Projection projection(WeightFile &file, uint32_t outputSize,
                                           uint32_t inputSize, std::string_view label) const {
    return readBlockProjection(file, outputSize, inputSize, label);
  }
  // A tensor of a fused projection, by its label: the image's next segment,
  // or with `columns` its next segments up to that many output columns, as an
  // image holds rows it gathered from sources of several formats, a segment
  // a format (gguf::Section::gathered).
  struct FusedTensor final {
    constexpr FusedTensor(const char *label, uint32_t columns = 0) : label(label), columns(columns) {}
    std::string_view label;
    uint32_t columns;
  };
  // The tensors, which may leave padding columns past the last one
  // (LinearGguf.cpp requireSegments).
  [[nodiscard]] ops::Projection fused(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                      std::initializer_list<FusedTensor> tensors) const;
  [[nodiscard]] ops::EmbeddingWeights embedding(WeightFile &file, uint32_t outputSize,
                                                uint32_t inputSize) const {
    return readBlockEmbedding(file, outputSize, inputSize, "embedding");
  }
};

// Reads the mixer sections that follow a layer's input norm, in file order:
// an attention layer's (readQwenAttention) or a GDN layer's.
[[nodiscard]] QwenMixerWeights readQwenMixer(WeightFile &file, const BlockTargetFormat &format,
                                             const QwenTargetDimensions &target,
                                             bool fullAttention);
// An attention layer's: its fused q, k and v projection, the q and k norms
// and its output projection. A gated attention's q tensor holds each head's
// gates after its queries; where they follow every head's queries instead
// (attentionGatesAfterQueries), they are rows of their own, a segment of
// their own in an image whose source gave them another format than the
// queries'.
[[nodiscard]] QwenAttentionWeights readQwenAttention(WeightFile &file, const BlockTargetFormat &format,
                                                     const QwenTargetDimensions &target);

// How a MoE target's blocks reach their routed experts: through a store when
// they stream (its files' loader streamsExperts()), the target's layers its
// blocks; else from their images through `resident`, the identity table of
// `experts` slots.
struct MoeExperts final {
  std::shared_ptr<ExpertStore> store;
  metal::MetalBuffer resident;
  uint32_t experts = 0;
};
[[nodiscard]] MoeExperts openMoeExperts(metal::MetalBackend &backend, const QwenTargetFiles &files,
                                        const QwenTargetDimensions &target);

// A MoE block of `target`'s sections in image order: its router, its routed
// experts' gate, up and down (none when they stream) and their scales
// (ops::BlockMoeWeights::expertScales), its shared expert's gate, up and down
// (none at zero slices) and, where the target's has one, its scalar gate,
// then a biased selection's bias. Block `block` of the store when its experts
// stream.
[[nodiscard]] ops::BlockMoeWeights readMoeBlock(WeightFile &file, const QwenTargetDimensions &target,
                                                const MoeExperts &experts, uint32_t block);

// Reads, into `result`, the head of a target whose last layer's rows read a
// final norm, then its token embedding: the images after its layers'.
// `before` reads the sections a family's head image holds before the final
// norm (Muse Glimmer's token rows' norm).
template <class Weights, class Layout, class Files, class Before = void (*)(WeightFile &)>
void readQwenTargetHead(Weights &result, const Layout &layout, Files &&files, const BlockTargetFormat &format,
                        Before before = [](WeightFile &) {}) {
  {
    WeightFile file = files.head();
    before(file);
    result.finalNorm = format.norm(file, layout.hiddenSize, "final-norm");
    result.logitsProjection =
        format.projection(file, layout.vocabularySize, layout.hiddenSize, "logits");
    // bf16 logits would round near-ties together: their spacing is 0.125 at
    // logits of 16 to 32.
    result.logitsProjection.destination = ops::FloatOutput::Float32;
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = files.embedding();
    result.tokenEmbedding = format.embedding(file, layout.vocabularySize, layout.hiddenSize);
    file.finish();
    result.files.push_back(file.record());
  }
}

// Reads a target through the files of its images, written from an upstream
// source, in their format: per layer the input norm, mixer,
// post-attention norm and the architecture's FFN through readFfn (called
// with the file, the layer's weights, the format and the layer's index),
// then the head and the token embedding. Weights is the architecture's
// weight struct.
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
    readFfn(file, layer, format, layerIndex);
    file.finish();
    result.files.push_back(file.record());
  }
  readQwenTargetHead(result, layout, files, format);
  return result;
}

// Throws unless every dimension of a family's layout is set and the
// dimensions agree with each other: the GDN's where it has GDN layers (and
// none without), the packed attention rows of every query head's queries and,
// gated, gates (attentionGate), a MoE target's leading dense layers
// (intermediateSize wide) before at least one MoE layer, the sliding and
// unrotated layers among the attention layers, and its drafts' subset of the
// vocabulary (draftVocabulary) in it, whole QUANT_TILE_ROWS tiles of its
// head's rows (DFlashDraft's view of them): a subset past the vocabulary
// would wrap its logits width. The image planners hold each tensor to whole
// plane tiles.
template <class Layout> void requireQwenLayout(const Layout &layout) {
  const auto zero = [](auto... dimensions) { return ((dimensions == 0) || ...); };
  const auto nonzero = [](auto... dimensions) { return ((dimensions != 0) || ...); };
  const bool dense = layout.ffnKind == QwenFfnKind::Dense;
  const uint32_t ffnWidth = dense ? layout.intermediateSize : layout.expertIntermediateSize;
  // A MoE whose dense FFN runs beside its blocks
  // (parallelDenseFfn, Gemma's) has no shared expert.
  const bool ffnZero = dense ? zero(ffnWidth)
                             : zero(layout.experts, layout.expertsPerToken, ffnWidth) ||
                                   (!layout.parallelDenseFfn && zero(layout.sharedExpertSlices)) ||
                                   ((layout.leadingDenseLayers || layout.parallelDenseFfn) &&
                                    zero(layout.intermediateSize));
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
  // A second (full-layer) geometry: every value set, its RoPE
  // within its heads, whole query groups, sliding layers beside it, and its
  // K/V a view inside a sliding layer's KV slot.
  if (layout.twoAttentionGeometries()) {
    const auto full = layout.fullAttentionGeometry();
    if (zero(full.queryHeads, full.kvHeads, full.headDimension, full.rotaryPairs, full.rotatedPairs) ||
        !(full.rotaryTheta > 0.0F) || full.rotatedPairs > full.rotaryPairs ||
        2 * full.rotaryPairs > full.headDimension || full.queryHeads % full.kvHeads || !layout.slidingLayers ||
        full.kvWidth() > layout.attentionKvHeads * layout.attentionHeadDimension)
      throw WeightStoreError("Qwen target layout's second attention geometry is inconsistent");
  }
}

// Checks the layout and loads a target from its files: a MoE target's routed
// experts open first (openMoeExperts), then `read` reads the weights, called
// with the files' loader, their format, of the layout's epsilon, and the
// experts (readQwenTargetWeights, or a family's own order). The target's
// allocations are all that loading it allocates, its expert store's among
// them, and its fingerprint is its files'.
template <class Weights, class Layout, class Read>
[[nodiscard]] Weights
loadQwenTarget(metal::MetalBackend &backend, const Layout &layout, const QwenTargetFiles &files, Read read) {
  requireQwenLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const MoeExperts experts =
      layout.ffnKind == QwenFfnKind::SparseMoe ? openMoeExperts(backend, files, layout) : MoeExperts{};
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
