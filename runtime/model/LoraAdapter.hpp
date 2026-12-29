#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/CommandGraph.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTarget.hpp"
#include "model/RoutedLoraAdapter.hpp"
#include "model/SavedLoraModules.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace splash::model {

struct LoraPackingDevice final {
  std::function<metal::MetalBuffer(uint64_t, const char *)> allocate;
  std::function<void(metal::CommandGraph)> finishDora;
  const ops::EmbeddingWeights *baseEmbedding = nullptr;
  // Geometry passes keep adapter shapes but cannot read released base weights.
  bool geometryOnly = false;
  ops::FloatOutput embeddingElement = ops::FloatOutput::BFloat16;
};

// A LoRA adapter beside a target: the PEFT checkpoint in lora/ of the model's
// root (adapter_config.json, which inspectModelRoot checks into a
// LoraAdapterLayout, and its safetensors weights), applied as loaded instead
// of merged into the quantized weights. Each module, "...layers.<n>.<module>
// .lora_A.weight" of [rank][in] and ".lora_B.weight" of [out][rank], updates
// the projection of that name: y = W x + scale B (A x)
// (ops::ProjectionLora). The modules are those of the Qwen layers' attention
// (self_attn.q_proj, k_proj, v_proj, o_proj, and gate_proj where its gates
// are a module of their own, Muse Glimmer's), GDN mixer (linear_attn
// .in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj), dense FFN
// (mlp.gate_proj, up_proj, down_proj) and shared expert, and lm_head. An
// adapter applies whole or not at all: a tensor of any other name, of
// another rank than its module's, or of another shape than its projection's,
// and a module of a layer that has no such projection, refuse the adapter
// before the target's weights load (loraAdapterBytes, which ModelSizing
// reads from the target's layout), and attach checks the same against the
// projections it updates.

// A layer's projections a module may update; null where the layer has none.
struct LoraLayerTargets final {
  ops::Projection *attentionInput = nullptr, *attentionOutput = nullptr;
  ops::Projection *indexerQuery = nullptr, *indexerKey = nullptr;
  ops::Projection *gate = nullptr, *up = nullptr, *down = nullptr;
  ops::Projection *router = nullptr, *sharedScalarGate = nullptr;
  ops::Projection *pleKey = nullptr, *pleValue = nullptr;
  ops::Projection *finalHyperDown = nullptr, *finalHyperUp = nullptr;
  ops::Projection *mixerHyperDown = nullptr, *mixerHyperUp = nullptr, *ffnHyperDown = nullptr, *ffnHyperUp = nullptr;
  // A GDN mixer's packed input (its qkv segment 0, z segment 1) and output,
  // and the value-head order of the output's input columns: a GGUF's tiled
  // order, in which an adapter's A of out_proj, trained on the grouped
  // order, takes its columns (attachLoraAdapter).
  ops::Projection *gdnInput = nullptr, *gdnOutput = nullptr;
  ops::GdnHeadOrder gdnOutputOrder = ops::GdnHeadOrder::Grouped;
  // A MoE block's shared expert.
  ops::BlockMoeWeights *moe = nullptr;
  // The rows of a gate module of their own, after the queries' and before the keys'; 0 where the queries' module holds
  // the gates.
  uint32_t attentionGateRows = 0;
};

struct LoraGdnHeads final {
  uint32_t keyHeads = 0, valueHeads = 0, headDimension = 0;
};

// A single shared slice is a dense FFN. Looped targets cannot attach shared updates.
template <class Layout> [[nodiscard]] constexpr bool loraSharedExpert(const Layout &layout) noexcept {
  if constexpr (requires { layout.looped(); })
    if (layout.looped()) return false;
  return layout.ffnKind == QwenFfnKind::SparseMoe && layout.sharedExpertSlices == 1;
}

struct LoraSegment final {
  uint32_t rows = 0, inputs = 0;
  bool operator==(const LoraSegment &) const = default;
};
// The rows by inputs of the segment each module updates. A GDN's b and a share its input's third segment, b's rows
// first.
struct LoraTargetShapes final {
  struct Layer final {
    LoraSegment query, attentionGate, key, value, indexerQuery, indexerKey, attentionOutput, gate, up, down,
        gdnQkv, gdnZ, gdnBeta, gdnAlpha, gdnOutput, sharedGate, sharedUp, sharedDown, router, sharedScalarGate,
        pleKey, pleValue, finalHyperDown, finalHyperUp, mixerHyperDown, mixerHyperUp, ffnHyperDown, ffnHyperUp;
    bool operator==(const Layer &) const = default;
  };
  std::vector<Layer> layers;
  std::vector<RoutedLoraShape> routed;
  LoraSegment head;
  bool operator==(const LoraTargetShapes &) const = default;
};
// From the layout, before the weights load.
[[nodiscard]] LoraTargetShapes loraTargetShapes(const QwenTargetDimensions &dimensions, bool sharedExpert);
// Of the layers its weights load as, not a looped Qwen4's layer applications.
template <class Layout> [[nodiscard]] LoraTargetShapes loraTargetShapes(const Layout &layout) {
  if constexpr (requires { layout.weightLayout(); })
    return loraTargetShapes(layout.weightLayout(), loraSharedExpert(layout));
  else
    return loraTargetShapes(layout, loraSharedExpert(layout));
}
// From the projections of the loaded layers and head.
[[nodiscard]] LoraTargetShapes loraTargetShapes(std::span<const LoraLayerTargets> layers, const ops::Projection &head,
                                                bool sharedExpert, LoraGdnHeads gdnHeads);

// The bytes attachLoraAdapter allocates; throws where a tensor does not map to a module of `shapes` whole.
[[nodiscard]] uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                                        const LoraTargetShapes &shapes);
[[nodiscard]] uint64_t loraAdapterBytes(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout,
                                        const LoraTargetShapes &shapes);
[[nodiscard]] std::string loraAdapterSourceFingerprint(const SafetensorsCheckpoint &checkpoint,
                                                       const LoraAdapterLayout &layout,
                                                       const std::function<void()> &checkCancelled = {});

// Physical weight projections, including packed segments and looped layers'
// weight index rather than their application index.
enum class LoraProjection : uint8_t {
  AttentionInput, IndexerQuery, IndexerKey, AttentionOutput, Gate, Up, Down, GdnInput, GdnOutput, SharedGate, SharedUp, SharedDown,
  Router, SharedScalarGate, PleKey, PleValue, FinalHyperDown, FinalHyperUp, MixerHyperDown, MixerHyperUp, FfnHyperDown, FfnHyperUp, Head
};

// Owns packed adapter buffers without owning or mutating the base projections.
class PreparedLoraAdapter final {
public:
  PreparedLoraAdapter(PreparedLoraAdapter &&) noexcept = default;
  [[nodiscard]] const ops::ProjectionLora *find(uint32_t layer, LoraProjection target) const noexcept;
  [[nodiscard]] const ops::ProjectionReplacement *findReplacement(uint32_t layer, LoraProjection target) const noexcept;
  [[nodiscard]] const metal::MetalBuffer *timeBias(uint32_t layer) const noexcept {
    return layer < timeBias_.size() && timeBias_[layer] ? &timeBias_[layer] : nullptr;
  }
  [[nodiscard]] const PreparedEmbeddingTokens *embeddingTokens() const noexcept {
    return saved_.embeddingTokens ? &*saved_.embeddingTokens : nullptr;
  }
  [[nodiscard]] std::string_view fingerprint() const noexcept { return fingerprint_; }
  [[nodiscard]] std::string_view sourceFingerprint() const noexcept { return sourceFingerprint_; }
  [[nodiscard]] const std::array<uint64_t, 2> &cacheKey() const noexcept { return cacheKey_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  uint32_t inputWidth() const noexcept { return inputWidth_; }
  uint32_t sumWidth() const noexcept { return sumWidth_; }
  uint32_t rankWidth() const noexcept { return rankWidth_; }
  uint32_t routedRank() const noexcept { return routedRank_; }
  uint64_t rotationBytes() const noexcept { return rotationBytes_; }
  [[nodiscard]] uint32_t firstAddedToken() const noexcept { return firstAddedToken_; }
  [[nodiscard]] std::span<const std::string> addedTokens() const noexcept { return addedTokens_; }
  [[nodiscard]] uint32_t tokenizerSize() const noexcept {
    return firstAddedToken_ + static_cast<uint32_t>(addedTokens_.size());
  }
  [[nodiscard]] std::span<const uint32_t> invocationTokens() const noexcept { return invocationTokens_; }
  [[nodiscard]] const ops::Projection *savedHead() const noexcept {
    return saved_.head ? &*saved_.head : nullptr;
  }
  [[nodiscard]] const ops::QuantizedSegment *savedEmbedding() const noexcept {
    return saved_.embedding ? &*saved_.embedding : nullptr;
  }
  [[nodiscard]] const PreparedEmbeddingLora *embeddingLora() const noexcept {
    return saved_.embeddingLora ? &*saved_.embeddingLora : nullptr;
  }
  [[nodiscard]] const ops::RoutedLoraLayer *routed(uint32_t layer) const noexcept {
    return layer < routed_.size() && routed_[layer].projectionMask ? &routed_[layer] : nullptr;
  }
  bool affectsSharedExpert() const noexcept {
    const auto matches = [](const auto &update) {
      const auto target = update.key.second;
      return target == LoraProjection::SharedGate || target == LoraProjection::SharedUp ||
             target == LoraProjection::SharedDown;
    };
    return std::ranges::any_of(updates_, matches) || std::ranges::any_of(replacements_, matches);
  }
  bool affectsDenseFfn() const noexcept {
    const auto matches = [](const auto &update) {
      const auto target = update.key.second;
      return target == LoraProjection::Gate || target == LoraProjection::Up || target == LoraProjection::Down;
    };
    return std::ranges::any_of(updates_, matches) || std::ranges::any_of(replacements_, matches);
  }

private:
  PreparedLoraAdapter() = default;
  struct Update final {
    std::pair<uint32_t, LoraProjection> key;
    ops::ProjectionLora factors;
  };
  std::vector<Update> updates_;
  struct Replacement final {
    std::pair<uint32_t, LoraProjection> key;
    ops::ProjectionReplacement weights;
  };
  std::vector<Replacement> replacements_;
  std::vector<metal::MetalBuffer> timeBias_;
  std::vector<ops::RoutedLoraLayer> routed_;
  std::vector<uint32_t> invocationTokens_;
  uint32_t firstAddedToken_ = 0;
  std::vector<std::string> addedTokens_;
  PreparedSavedLoraModules saved_;
  std::string fingerprint_, sourceFingerprint_;
  std::array<uint64_t, 2> cacheKey_{};
  uint64_t bytes_ = 0;
  uint64_t rotationBytes_ = 0;
  uint32_t inputWidth_ = 0, sumWidth_ = 0, rankWidth_ = 0, routedRank_ = 0;

  friend PreparedLoraAdapter prepareLoraAdapter(const LoraPackingDevice &, std::span<const LoraLayerTargets>,
                                                const ops::Projection &, const SafetensorsCheckpoint &,
                                                const LoraAdapterLayout &, bool, LoraGdnHeads, std::string, float);
  friend void attachLoraAdapter(metal::MetalBackend &, std::span<const LoraLayerTargets>, const std::filesystem::path &,
                                const LoraAdapterLayout &, QwenTargetWeightsBase &, bool, LoraGdnHeads, bool, float,
                                ops::FloatOutput);
};

[[nodiscard]] PreparedLoraAdapter prepareLoraAdapter(metal::MetalBackend &backend,
                                                     std::span<const LoraLayerTargets> layers,
                                                     const ops::Projection &head,
                                                     const std::filesystem::path &directory,
                                                     const LoraAdapterLayout &layout, bool sharedExpert,
                                                     LoraGdnHeads gdnHeads,
                                                     const ops::EmbeddingWeights *embedding = nullptr,
                                                     bool geometryOnly = false, float headBiasScale = 1.0f,
                                                     ops::FloatOutput embeddingElement = ops::FloatOutput::BFloat16);
[[nodiscard]] PreparedLoraAdapter prepareLoraAdapter(const LoraPackingDevice &device,
                                                     std::span<const LoraLayerTargets> layers,
                                                     const ops::Projection &head,
                                                     const SafetensorsCheckpoint &checkpoint,
                                                     const LoraAdapterLayout &layout, bool sharedExpert,
                                                     LoraGdnHeads gdnHeads, std::string sourceFingerprint,
                                                     float headBiasScale = 1.0f);

// Attaches the updates and counts them in `weights`, its fingerprint included.
void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights, bool sharedExpert, LoraGdnHeads gdnHeads,
                       bool geometryOnly = false, float headBiasScale = 1.0f,
                       ops::FloatOutput embeddingElement = ops::FloatOutput::BFloat16);

template <class Layer> [[nodiscard]] LoraLayerTargets loraLayerTargets(Layer &layer) {
  LoraLayerTargets targets;
  const auto attention = [&](QwenAttentionWeights &mixer) {
    targets.attentionInput = &mixer.inputProjection;
    targets.attentionOutput = &mixer.outputProjection;
  };
  if constexpr (requires { attention(layer.mixer); })
    attention(layer.mixer);
  else if constexpr (requires { std::get_if<QwenAttentionWeights>(&layer.mixer); })
    if (auto *mixer = std::get_if<QwenAttentionWeights>(&layer.mixer)) attention(*mixer);
  const auto gdn = [&](auto &mixer) {
    if constexpr (requires { mixer.convolutionWeights; }) {
      targets.gdnInput = &mixer.inputProjection;
      targets.gdnOutput = &mixer.outputProjection;
      targets.gdnOutputOrder = mixer.outputHeadOrder;
    }
  };
  if constexpr (requires { std::visit(gdn, layer.mixer); }) std::visit(gdn, layer.mixer);
  const auto dense = [&](auto &ffn) {
    if constexpr (requires { ffn.gate.outputSize; ffn.up.outputSize; ffn.down.outputSize; }) {
      targets.gate = &ffn.gate;
      targets.up = &ffn.up;
      targets.down = &ffn.down;
    }
    if constexpr (requires { ffn.sharedScalarGate; })
      if (ffn.gate.routed.inputSize) targets.moe = &ffn;
  };
  if constexpr (requires { layer.gateProjection; }) {
    targets.gate = &layer.gateProjection;
    targets.up = &layer.upProjection;
    targets.down = &layer.downProjection;
  } else if constexpr (requires { std::visit(dense, layer.ffn); }) {
    std::visit(dense, layer.ffn);
  } else if constexpr (requires { layer.ffn; }) {
    dense(layer.ffn);
  }
  if constexpr (requires { layer.ffn.sharedScalarGate; })
    if (layer.ffn.gate.routed.inputSize) targets.moe = &layer.ffn;
  if constexpr (requires { layer.mixerHyper.down; layer.ffnHyper.down; }) {
    targets.mixerHyperDown = &layer.mixerHyper.down;
    targets.mixerHyperUp = &layer.mixerHyper.up;
    targets.ffnHyperDown = &layer.ffnHyper.down;
    targets.ffnHyperUp = &layer.ffnHyper.up;
  }
  if constexpr (requires { layer.indexer; })
    if (layer.indexer) {
      targets.indexerQuery = &layer.indexer->query;
      targets.indexerKey = &layer.indexer->key;
    }
  if constexpr (requires { layer.ple; })
    if (layer.ple) {
      targets.pleKey = &layer.ple->key;
      targets.pleValue = &layer.ple->value;
    }
  if (targets.moe) {
    targets.router = &targets.moe->routerProjection;
    if (targets.moe->sharedScalarGate.outputSize)
      targets.sharedScalarGate = &targets.moe->sharedScalarGateProjection;
  }
  return targets;
}

// inspectModelRoot refuses an adapter for a family that takes none, whose layers may hold no such projection.
template <class Weights>
  requires(!decltype(Weights::layout){}.loraAdapters)
void attachLoraAdapter(metal::MetalBackend &, Weights &, const std::filesystem::path &, const LoraAdapterLayout &,
                       bool = false) {
  throw std::logic_error("an adapter for a family that takes none");
}
template <class Weights>
void assignFinalHyper(std::span<LoraLayerTargets> layers, Weights &weights) {
  if constexpr (requires { weights.finalHyper.down; weights.finalHyper.up; }) {
    if (!layers.empty()) {
      layers[0].finalHyperDown = &weights.finalHyper.down;
      layers[0].finalHyperUp = &weights.finalHyper.up;
    }
  }
}

// Some families fold their logit multiplier into the head input. A LoRA B
// bias bypasses that input and must receive the same multiplier separately.
template <class Layout> [[nodiscard]] constexpr float loraHeadBiasScale(const Layout &layout) noexcept {
  if constexpr (requires { layout.logitMultiplier; }) return static_cast<float>(layout.logitMultiplier);
  return 1.0f;
}

template <class Weights> [[nodiscard]] std::vector<LoraLayerTargets> loraLayerTargetsFor(Weights &weights) {
  std::vector<LoraLayerTargets> layers;
  layers.reserve(weights.layers.size());
  for (auto &layer : weights.layers) layers.push_back(loraLayerTargets(layer));
  if constexpr (requires { weights.layout.attentionGatesAfterQueries; })
    if (weights.layout.attentionGate && weights.layout.attentionGatesAfterQueries)
      for (LoraLayerTargets &layer : layers)
        if (layer.attentionInput) layer.attentionGateRows = weights.layout.attentionWidth;
  assignFinalHyper(layers, weights);
  return layers;
}

template <class Weights>
void attachLoraAdapter(metal::MetalBackend &backend, Weights &weights, const std::filesystem::path &directory,
                       const LoraAdapterLayout &layout, bool geometryOnly = false) {
  auto layers = loraLayerTargetsFor(weights);
  // Reject unsupported shared experts before allocating adapter buffers.
  const bool sharedExpert = loraSharedExpert(weights.layout);
  LoraGdnHeads gdnHeads;
  if constexpr (requires { weights.layout.gdnKeyHeads; })
    gdnHeads = {weights.layout.gdnKeyHeads, weights.layout.gdnValueHeads, weights.layout.gdnHeadDimension};
  attachLoraAdapter(backend, layers, directory, layout, weights, sharedExpert, gdnHeads, geometryOnly,
                    loraHeadBiasScale(weights.layout), weights.layout.residualElement());
}

} // namespace splash::model
