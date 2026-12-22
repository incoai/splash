#pragma once

#include "metal/MetalBackend.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <variant>
#include <vector>

namespace splash::model {

class GgufFile;

[[nodiscard]] LoraAdapterLayout ggufLoraAdapterLayout(const GgufFile &file);

// A LoRA adapter beside a target: the PEFT checkpoint in lora/ of the model's
// root (adapter_config.json, which inspectModelRoot checks into a
// LoraAdapterLayout, and its safetensors weights), applied as loaded instead
// of merged into the quantized weights, or a GGUF adapter in lora/adapter.gguf.
// Each PEFT module, "...layers.<n>.<module>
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
  // The attention's packed q, k and v, and its output.
  ops::Projection *attentionInput = nullptr, *attentionOutput = nullptr;
  ops::Projection *gate = nullptr, *up = nullptr, *down = nullptr;
  // A GDN mixer's packed input (its qkv segment 0, z segment 1) and output,
  // and the value-head order of the output's input columns: a GGUF's tiled
  // order, in which an adapter's A of out_proj, trained on the grouped
  // order, takes its columns (attachLoraAdapter).
  ops::Projection *gdnInput = nullptr, *gdnOutput = nullptr;
  ops::GdnHeadOrder gdnOutputOrder = ops::GdnHeadOrder::Grouped;
  // A MoE block's shared expert, whose segments the adapter wraps as
  // projections that carry its updates (see BlockMoeWeights::sharedLora);
  // null without one.
  ops::BlockMoeWeights *moe = nullptr;
  ops::Projection *pleValue = nullptr;
  // The rows of the attention's packed input its gates take as a module of
  // their own (self_attn.gate_proj), a row a query row, after its queries'
  // and before its keys', in the queries' segment or in one of their own
  // (QwenTargetDimensions::attentionGatesAfterQueries); 0 where the queries'
  // module holds its gates, or it has none.
  uint32_t attentionGateRows = 0;
};

// A target's GDN value heads: of each key head valueHeads / keyHeads, of
// headDimension values each; none without GDN mixers.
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

// The rows and inputs of the projection segment a module updates: none where
// rows is 0.
struct LoraSegment final {
  uint32_t rows = 0, inputs = 0, planes = 1;
  bool operator==(const LoraSegment &) const = default;
};
// What a target gives each module, as rows by inputs of the segment it
// updates: of each decoder layer, and of the vocabulary head. An attention's
// queries hold each head's gates with them, or the gates are a module of
// their own, attentionGate, whose rows follow the queries' in the slot they
// share. A GDN's b and a take its input's third segment, a row of each value
// head, b's first (HF's beta | alpha), and the B of the slot they share holds
// the rows the loaders may pad that segment to, whole quantized tiles
// (gguf::tiledRows). The shared expert's are none where the target takes no
// update of it (loraSharedExpert).
struct LoraTargetShapes final {
  struct Layer final {
    LoraSegment query, attentionGate, key, value, attentionOutput, gate, up, down, gdnQkv, gdnZ, gdnBeta, gdnAlpha,
        gdnOutput, sharedGate, sharedUp, sharedDown, routedDown, pleValue;
    bool operator==(const Layer &) const = default;
  };
  std::vector<Layer> layers;
  LoraSegment head, embedding;
  bool operator==(const LoraTargetShapes &) const = default;
};
// A target's, from its layout before its weights load: the projections the
// loaders build of `dimensions` (GgufImage's and SafetensorsImage's), the
// shared expert's where `sharedExpert` (loraSharedExpert).
[[nodiscard]] LoraTargetShapes loraTargetShapes(const QwenTargetDimensions &dimensions, bool sharedExpert);
// A target's of `layout` so: of the layers its weights load as, which attach
// updates (a looped Qwen4's weightLayout(), not its layer applications), the
// shared expert's where loraSharedExpert(layout).
template <class Layout> [[nodiscard]] LoraTargetShapes loraTargetShapes(const Layout &layout) {
  if constexpr (requires { layout.weightLayout(); })
    return loraTargetShapes(layout.weightLayout(), loraSharedExpert(layout));
  else
    return loraTargetShapes(layout, loraSharedExpert(layout));
}
// A target's, from the projections of its loaded layers and its head, the
// shared expert's where `sharedExpert`, a GDN's b and a of `gdnHeads`.
[[nodiscard]] LoraTargetShapes loraTargetShapes(std::span<const LoraLayerTargets> layers, const ops::Projection &head,
                                                bool sharedExpert, LoraGdnHeads gdnHeads,
                                                const ops::EmbeddingWeights *embedding = nullptr);

// The bytes attachLoraAdapter allocates for the adapter in `directory`. Read
// before the target's weights load (ModelSizing), it refuses there the
// adapter whose tensors and shapes do not each map to a module of `shapes`
// whole.
[[nodiscard]] uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                                        const LoraTargetShapes &shapes);

// Attaches the adapter's updates to `layers`' projections and counts them in
// `weights`: its allocation, and its fingerprint, which then covers the
// updates' values and the modules they update.
void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights, bool sharedExpert, LoraGdnHeads gdnHeads);

// The projections of a family's layer: its attention mixer's and its dense
// FFN's, by the members the families name them with.
template <class Layer> [[nodiscard]] LoraLayerTargets loraLayerTargets(Layer &layer) {
  LoraLayerTargets targets;
  const auto attention = [&](QwenAttentionWeights &mixer) {
    targets.attentionInput = &mixer.inputProjection;
    targets.attentionOutput = &mixer.outputProjection;
  };
  // A layer's mixer is the attention, or one of the mixers its family's
  // layers hold. A family whose layers are not Qwen's has none
  // (inspectModelRoot refuses its adapter).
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
  if constexpr (requires { layer.ple; })
    if (layer.ple) targets.pleValue = &layer.ple->value;
  const auto dense = [&](auto &ffn) {
    if constexpr (requires { ffn.gate.outputSize; ffn.up.outputSize; ffn.down.outputSize; }) {
      targets.gate = &ffn.gate;
      targets.up = &ffn.up;
      targets.down = &ffn.down;
    }
    if constexpr (requires { ffn.sharedScalarGate; })
      targets.moe = &ffn;
  };
  if constexpr (requires { layer.gateProjection; }) {
    targets.gate = &layer.gateProjection;
    targets.up = &layer.upProjection;
    targets.down = &layer.downProjection;
  } else if constexpr (requires { std::visit(dense, layer.ffn); }) {
    std::visit(dense, layer.ffn);
  }
  if constexpr (requires { layer.ffn.sharedScalarGate; })
    targets.moe = &layer.ffn;
  return targets;
}

template <class Weights>
void attachLoraAdapter(metal::MetalBackend &backend, Weights &weights, const std::filesystem::path &directory,
                       const LoraAdapterLayout &layout) {
  std::vector<LoraLayerTargets> layers;
  for (auto &layer : weights.layers) layers.push_back(loraLayerTargets(layer));
  // A family whose gates follow every head's queries holds them as a module
  // of their own, a row a query row.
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
