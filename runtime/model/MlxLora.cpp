#include "model/MlxLora.hpp"

#include "model/GgufFile.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/Qwen3_8.hpp"
#include "model/Qwen4Exp.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <set>
#include <string_view>
#include <type_traits>
#include <utility>

namespace splash::model {
namespace {

std::string normalizedModule(std::string name) {
  if (name.starts_with("language_model.")) name.erase(0, std::string_view("language_model.").size());
  else if (name.starts_with("model.language_model.layers."))
    name.erase(std::string_view("model.").size(), std::string_view("language_model.").size());
  if (!name.starts_with("model.layers."))
    throw WeightStoreError("LoRA module must name a supported target layer: " + name);
  return name;
}

std::pair<uint32_t, std::string_view> parseLayerProjection(std::string_view module, uint32_t layerCount) {
  const std::string_view suffix = module.substr(std::string_view("model.layers.").size());
  const size_t dot = suffix.find('.');
  uint32_t layer = 0;
  if (dot == std::string_view::npos || dot == 0 ||
      std::from_chars(suffix.data(), suffix.data() + dot, layer).ec != std::errc{} ||
      std::to_string(layer) != suffix.substr(0, dot) || layer >= layerCount)
    throw WeightStoreError("invalid LoRA target layer: " + std::string(module));
  return {layer, suffix.substr(dot + 1)};
}

LoraProjectionInfo projectionInfo(std::string name, const QwenHybridLayout &layout) {
  const std::string module = normalizedModule(std::move(name));
  const auto [layer, projection] = parseLayerProjection(module, layout.layers);
  const uint32_t hidden = layout.hiddenSize, width = layout.attentionWidth;
  LoraProjectionInfo result{module, layer, hidden, 0, 0, LoraTargetKind::MixerInput};
  if (layout.isFullAttentionLayer(layer)) {
    const uint32_t query = (layout.attentionGate ? 2 : 1) * width;
    const uint32_t kv = layout.attentionKvHeads * layout.attentionHeadDimension;
    if (projection == "self_attn.q_proj") result.outputs = query;
    else if (projection == "self_attn.k_proj") { result.outputs = kv; result.outputOffset = query; }
    else if (projection == "self_attn.v_proj") { result.outputs = kv; result.outputOffset = query + kv; }
    else if (projection == "self_attn.o_proj") {
      result.inputs = width; result.outputs = hidden; result.targetKind = LoraTargetKind::MixerOutput;
    }
  } else {
    if (projection == "linear_attn.in_proj_qkv") result.outputs = layout.convolutionDimension;
    else if (projection == "linear_attn.in_proj_z") {
      result.outputs = width; result.outputOffset = layout.convolutionDimension;
    } else if (projection == "linear_attn.in_proj_b") {
      result.outputs = layout.gdnValueHeads; result.outputOffset = layout.convolutionDimension + width;
    } else if (projection == "linear_attn.in_proj_a") {
      result.outputs = layout.gdnValueHeads;
      result.outputOffset = layout.convolutionDimension + width + layout.gdnValueHeads;
    } else if (projection == "linear_attn.out_proj") {
      result.inputs = width; result.outputs = hidden; result.targetKind = LoraTargetKind::MixerOutput;
    }
  }
  if (!result.outputs) throw WeightStoreError("unsupported LoRA projection: " + module);
  const uint32_t output = result.targetKind == LoraTargetKind::MixerOutput ? hidden
      : layout.isFullAttentionLayer(layer) ? layout.packedFullWidth : layout.packedGdnWidth;
  if (result.outputOffset > output || result.outputs > output - result.outputOffset)
    throw WeightStoreError("LoRA projection exceeds the target's fused columns: " + module);
  return result;
}

LoraProjectionInfo projectionInfo(std::string name, const Inkling2LoopLayout &layout) {
  const std::string module = normalizedModule(std::move(name));
  const auto [layer, projection] = parseLayerProjection(module, layout.weightLayers);
  const uint32_t hidden = layout.hiddenSize, width = layout.attentionWidth, kv = layout.kvWidth();
  LoraProjectionInfo result{module, layer, hidden, 0, 0, LoraTargetKind::MixerInput};
  uint32_t targetOutput = layout.queryProjectionWidth();
  if (projection == "self_attn.q_proj") {
    result.outputs = width;
  } else if (projection == "self_attn.gate_proj") {
    result.outputs = width;
    result.outputOffset = width;
  } else if (projection == "self_attn.k_proj") {
    result.outputs = kv;
    result.targetKind = LoraTargetKind::Key;
    targetOutput = kv;
  } else if (projection == "self_attn.v_proj") {
    result.outputs = kv;
    result.targetKind = LoraTargetKind::Value;
    targetOutput = kv;
  } else if (projection == "self_attn.o_proj") {
    result.inputs = width;
    result.outputs = hidden;
    result.targetKind = LoraTargetKind::MixerOutput;
    targetOutput = hidden;
  }
  if (!result.outputs) throw WeightStoreError("unsupported LoRA projection: " + module);
  if (result.outputOffset > targetOutput || result.outputs > targetOutput - result.outputOffset)
    throw WeightStoreError("LoRA projection exceeds the target's columns: " + module);
  return result;
}

struct FactorNames final { std::string a, b; };

std::map<std::string, FactorNames> factors(const SafetensorsCheckpoint &checkpoint) {
  std::map<std::string, FactorNames> result;
  for (const std::string &name : checkpoint.names("")) {
    const bool a = name.ends_with(".lora_a"), b = name.ends_with(".lora_b");
    if (!a && !b) throw WeightStoreError("unsupported LoRA tensor: " + name);
    const std::string module = normalizedModule(name.substr(0, name.size() - 7));
    std::string &slot = a ? result[module].a : result[module].b;
    if (!slot.empty()) throw WeightStoreError("aliased LoRA tensor names: " + module);
    slot = name;
  }
  if (result.empty()) throw WeightStoreError("LoRA adapter contains no projections");
  for (const auto &[module, pair] : result)
    if (pair.a.empty() || pair.b.empty()) throw WeightStoreError("incomplete LoRA projection: " + module);
  return result;
}

const SourceTensor &requireFactor(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                                  std::vector<uint64_t> shape) {
  const SourceTensor &tensor = checkpoint.require(name);
  if (tensor.dtype != "F32" || tensor.shape != shape)
    throw WeightStoreError("LoRA factor must be F32 of its target's shape: " + name);
  return tensor;
}

template <class Layout>
std::vector<LoraProjectionInfo> planProjections(const SafetensorsCheckpoint &checkpoint,
                                                const Layout &layout, uint32_t rank) {
  if (!rank || rank > 256)
    throw WeightStoreError("LoRA needs a rank from 1 to 256");
  std::vector<LoraProjectionInfo> result;
  for (const auto &[name, pair] : factors(checkpoint)) {
    auto module = projectionInfo(name, layout);
    static_cast<void>(requireFactor(checkpoint, pair.a, {module.inputs, rank}));
    static_cast<void>(requireFactor(checkpoint, pair.b, {rank, module.outputs}));
    result.push_back(std::move(module));
  }
  return result;
}

template <class Layout>
gguf::Image planImage(const SafetensorsCheckpoint &checkpoint, const Layout &layout, uint32_t rank) {
  const auto modules = planProjections(checkpoint, layout, rank);
  const auto names = factors(checkpoint);
  gguf::ImageBuilder image("adapter.bin", 0, 0);
  const auto transpose = [&](const std::string &name, uint32_t outputs, uint32_t inputs) {
    const SourceTensor &tensor = requireFactor(checkpoint, name, {inputs, outputs});
    image.descriptor(ggml::kF32, outputs, inputs, {}, {uint64_t{outputs} * inputs * sizeof(float), 0, 0}, name);
    image.copy({name, ggml::kF32, tensor.offset, inputs, uint64_t{outputs} * sizeof(float), {}, tensor.file},
               gguf::Conversion::TransposeToFloat32);
  };
  for (const auto &module : modules) {
    const FactorNames &pair = names.at(module.module);
    transpose(pair.a, rank, module.inputs);
    transpose(pair.b, module.outputs, rank);
  }
  return image.finish();
}

} // namespace

std::vector<LoraProjectionInfo> loraProjectionInfo(const SafetensorsCheckpoint &checkpoint,
                                                   const QwenHybridLayout &layout, uint32_t rank) {
  return planProjections(checkpoint, layout, rank);
}

std::vector<LoraProjectionInfo> loraProjectionInfo(const SafetensorsCheckpoint &checkpoint,
                                                   const Inkling2LoopLayout &layout, uint32_t rank) {
  return planProjections(checkpoint, layout, rank);
}

uint64_t loraImageBytes(const SafetensorsCheckpoint &checkpoint, const QwenHybridLayout &layout, uint32_t rank) {
  return planImage(checkpoint, layout, rank).bytes;
}

uint64_t loraImageBytes(const SafetensorsCheckpoint &checkpoint, const Inkling2LoopLayout &layout, uint32_t rank) {
  return planImage(checkpoint, layout, rank).bytes;
}

struct MlxLoraFiles::Planned final {
  template <class Layout>
  Planned(const std::filesystem::path &directory, const Layout &layout, uint32_t rank)
      : configuration(directory / kLoraConfiguration), checkpoint(directory),
        modules(planProjections(checkpoint, layout, rank)), image(planImage(checkpoint, layout, rank)) {}
  WeightSource configuration;
  SafetensorsCheckpoint checkpoint;
  std::vector<LoraProjectionInfo> modules;
  gguf::Image image;
  void checkUnchanged() const { configuration.checkUnchanged(); checkpoint.checkUnchanged(); }
};

namespace {

void verifyPlannedAdapter(const LoraAdapterInfo &adapter, const WeightSource &configuration,
                          const SafetensorsCheckpoint &checkpoint, const std::vector<LoraProjectionInfo> &modules,
                          const gguf::Image &image) {
  if (configuration.identity() != adapter.configIdentity || image.bytes != adapter.imageBytes ||
      modules.size() != adapter.moduleCount || !std::isfinite(adapter.scale))
    throw WeightStoreError("LoRA configuration changed after model inspection");
  for (const std::string &name : checkpoint.names(""))
    if (checkpoint.require(name).file->identity() != adapter.weightsIdentity)
      throw WeightStoreError("LoRA weights changed after model inspection");
  configuration.checkUnchanged();
  checkpoint.checkUnchanged();
}

} // namespace

MlxLoraFiles::MlxLoraFiles(metal::MetalBackend &backend, WeightImages &images,
                           const LoraAdapterInfo &adapter, const QwenHybridLayout &layout)
    : backend_(backend), images_(images), info_(adapter),
      planned_(std::make_shared<Planned>(adapter.directory, layout, adapter.rank)) {
  verifyPlannedAdapter(adapter, planned_->configuration, planned_->checkpoint, planned_->modules, planned_->image);
}

MlxLoraFiles::MlxLoraFiles(metal::MetalBackend &backend, WeightImages &images,
                           const LoraAdapterInfo &adapter, const Inkling2LoopLayout &layout)
    : backend_(backend), images_(images), info_(adapter),
      planned_(std::make_shared<Planned>(adapter.directory, layout, adapter.rank)) {
  verifyPlannedAdapter(adapter, planned_->configuration, planned_->checkpoint, planned_->modules, planned_->image);
}

template <class Weights>
void MlxLoraFiles::apply(Weights &weights) {
  WeightFile file = loadImage(backend_, images_, "lora/", {planned_, &planned_->image},
                              [planned = planned_] { planned->checkUnchanged(); });
  for (const auto &module : planned_->modules) {
    if (module.layer >= weights.layers.size()) throw WeightStoreError("LoRA layer is absent from the loaded target");
    auto &mixer = weights.layers[module.layer].mixer;
    ops::Projection &projection = [&]() -> ops::Projection & {
      if constexpr (std::is_same_v<Weights, Inkling2LoopWeights>) {
        switch (module.targetKind) {
          case LoraTargetKind::MixerInput: return mixer.inputProjection;
          case LoraTargetKind::MixerOutput: return mixer.outputProjection;
          case LoraTargetKind::Key: return mixer.key;
          case LoraTargetKind::Value: return mixer.value;
        }
        throw WeightStoreError("unsupported Inkling-2 LoRA target kind: " + module.module);
      } else {
        return std::visit([&](auto &value) -> ops::Projection & {
          using Mixer = std::decay_t<decltype(value)>;
          if constexpr (std::is_same_v<Mixer, QwenGdnWeights>)
            if (value.outputHeadOrder != ops::GdnHeadOrder::Grouped)
              throw WeightStoreError("MLX LoRA requires the original grouped GDN value heads");
          return module.targetKind == LoraTargetKind::MixerOutput ? value.outputProjection : value.inputProjection;
        }, mixer);
      }
    }();
    if (projection.inputSize != module.inputs || module.outputOffset + module.outputs > projection.outputSize)
      throw WeightStoreError("LoRA projection does not fit the loaded target: " + module.module);
    const auto down = readFloatSegment(file, "lora-down");
    const auto up = readFloatSegment(file, "lora-up");
    if (down.inputSize != module.inputs || down.outputSize != info_.rank ||
        up.inputSize != info_.rank || up.outputSize != module.outputs)
      throw WeightStoreError("LoRA image factor does not match its target: " + module.module);
    auto update = projection.lowRank ? std::make_shared<ops::LowRankUpdate>(*projection.lowRank)
                                     : std::make_shared<ops::LowRankUpdate>();
    update->parts.push_back({down.plane0, up.plane0, info_.rank, module.outputs, module.outputOffset, 1, info_.scale});
    projection.lowRank = std::move(update);
  }
  file.finish();
  weights.files.push_back(file.record());
}

template void MlxLoraFiles::apply(Inkling2LoopWeights &);
template void MlxLoraFiles::apply(Qwen3_8Weights &);
template void MlxLoraFiles::apply(Qwen4ExpWeights &);

} // namespace splash::model
