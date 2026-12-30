#pragma once

#include "metal/MetalBackend.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

namespace splash::model {

// A PEFT LoRA adapter in lora/ of the model's root, applied beside the quantized weights: y = W x + scale B (A x). It
// applies whole or is refused before the weights load.

// A layer's projections a module may update; null where the layer has none.
struct LoraLayerTargets final {
  ops::Projection *attentionInput = nullptr, *attentionOutput = nullptr;
  ops::Projection *gate = nullptr, *up = nullptr, *down = nullptr;
  // The adapter's A of out_proj is trained on grouped value heads, so its columns are taken in gdnOutputOrder.
  ops::Projection *gdnInput = nullptr, *gdnOutput = nullptr;
  ops::GdnHeadOrder gdnOutputOrder = ops::GdnHeadOrder::Grouped;
  // A MoE block's shared expert.
  ops::BlockMoeWeights *moe = nullptr;
  // NemoChonk's latent-up: the one dense projection that brings a block's routed experts back to the residual width.
  ops::Projection *latentUp = nullptr;
  // The rows of a gate module of their own, after the queries' and before the keys'; 0 where the queries' module holds
  // the gates.
  uint32_t attentionGateRows = 0;
};

struct LoraGdnHeads final {
  uint32_t keyHeads = 0, valueHeads = 0, headDimension = 0;
};

// Qwen4's non-looped, single-slice shared expert can be run as a dense FFN.
template <class Layout> [[nodiscard]] constexpr bool loraSharedExpert(const Layout &layout) noexcept {
  if constexpr (requires { layout.looped(); layout.sharedExpertSlices; })
    return !layout.looped() && layout.sharedExpertSlices == 1;
  else
    return false;
}

struct LoraSegment final {
  uint32_t rows = 0, inputs = 0;
  bool operator==(const LoraSegment &) const = default;
};
// The rows by inputs of the segment each module updates. A GDN's b and a share its input's third segment, b's rows
// first.
struct LoraTargetShapes final {
  struct Layer final {
    LoraSegment query, attentionGate, key, value, attentionOutput, gate, up, down, gdnQkv, gdnZ, gdnBeta, gdnAlpha,
        gdnOutput, sharedGate, sharedUp, sharedDown, routedUp;
    bool operator==(const Layer &) const = default;
  };
  std::vector<Layer> layers;
  LoraSegment head;
  bool operator==(const LoraTargetShapes &) const = default;
};
// From the layout, before the weights load.
[[nodiscard]] LoraTargetShapes loraTargetShapes(const QwenTargetDimensions &dimensions, bool sharedExpert);
// Of the layers its weights load as, not a looped Qwen4's layer applications.
template <class Layout> [[nodiscard]] LoraTargetShapes loraTargetShapes(const Layout &layout) {
  // NemoChonk: each block's mixer output (attention or delta product), its FFN's down (the dense FFN's, or a mixture's
  // shared expert's) and a mixture's latent-up; the routed experts take no update.
  if constexpr (requires {
                  layout.sizes.latentSize;
                  layout.mixes(0u);
                  layout.dense(0u);
                  layout.deltaProduct.outputWidth();
                }) {
    LoraTargetShapes shapes;
    shapes.layers.resize(layout.layers);
    const uint32_t hidden = layout.hiddenSize;
    for (uint32_t block = 0; block < layout.layers; ++block) {
      LoraTargetShapes::Layer &layer = shapes.layers[block];
      layer.attentionOutput = {hidden, layout.isFullAttentionLayer(block)
                                           ? layout.attentionWidth
                                           : static_cast<uint32_t>(layout.deltaProduct.outputWidth())};
      if (layout.mixes(block)) {
        layer.down = {hidden, layout.expertIntermediateSize};
        layer.routedUp = {hidden, layout.sizes.latentSize};
      } else if (layout.dense(block)) {
        layer.down = {hidden, layout.intermediateSize};
      }
    }
    shapes.head = {layout.vocabularySize, hidden};
    return shapes;
  } else if constexpr (requires { layout.weightLayout(); })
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

// Attaches the updates and counts them in `weights`, its fingerprint included.
void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights, bool sharedExpert, LoraGdnHeads gdnHeads);

template <class Layer> [[nodiscard]] LoraLayerTargets qwenLoraLayerTargets(Layer &layer);
template <class Layer> [[nodiscard]] LoraLayerTargets loraLayerTargets(Layer &layer) {
  // NemoChonk (see loraTargetShapes): the mixer's output, the FFN's down and a mixture's latent-up.
  if constexpr (requires { layer.mixture->latentUp; layer.ffn->down; }) {
    LoraLayerTargets targets;
    std::visit([&](auto &mixer) { targets.attentionOutput = &mixer.outputProjection; }, layer.mixer);
    if (layer.ffn) targets.down = &layer.ffn->down;
    if (layer.mixture) targets.latentUp = &layer.mixture->latentUp;
    return targets;
  } else {
    return qwenLoraLayerTargets(layer);
  }
}
template <class Layer> [[nodiscard]] LoraLayerTargets qwenLoraLayerTargets(Layer &layer) {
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
      if (ffn.gate.shared.outputSize) targets.moe = &ffn;
  };
  if constexpr (requires { std::visit(dense, layer.ffn); }) std::visit(dense, layer.ffn);
  else dense(layer.ffn);
  return targets;
}

// inspectModelRoot refuses an adapter for a family that takes none, whose layers may hold no such projection.
template <class Weights>
  requires(!decltype(Weights::layout){}.loraAdapters)
void attachLoraAdapter(metal::MetalBackend &, Weights &, const std::filesystem::path &, const LoraAdapterLayout &) {
  throw std::logic_error("an adapter for a family that takes none");
}
template <class Weights>
void attachLoraAdapter(metal::MetalBackend &backend, Weights &weights, const std::filesystem::path &directory,
                       const LoraAdapterLayout &layout) {
  std::vector<LoraLayerTargets> layers;
  for (auto &layer : weights.layers) layers.push_back(loraLayerTargets(layer));
  if constexpr (requires { weights.layout.attentionGatesAfterQueries; })
    if (weights.layout.attentionGate && weights.layout.attentionGatesAfterQueries)
      for (LoraLayerTargets &layer : layers)
        if (layer.attentionInput) layer.attentionGateRows = weights.layout.attentionWidth;
  // Reject unsupported shared experts before allocating adapter buffers.
  const bool sharedExpert = loraSharedExpert(weights.layout);
  LoraGdnHeads gdnHeads;
  if constexpr (requires { weights.layout.gdnKeyHeads; })
    gdnHeads = {weights.layout.gdnKeyHeads, weights.layout.gdnValueHeads, weights.layout.gdnHeadDimension};
  attachLoraAdapter(backend, layers, directory, layout, weights, sharedExpert, gdnHeads);
}

} // namespace splash::model
