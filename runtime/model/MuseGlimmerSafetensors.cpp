// Muse Glimmer's safetensors plan, from transformers' or mlx-vlm's names. Unlike its GGUFs, a checkpoint holds query
// and key rows half-split, layer norm weights w that multiply by 1 + w, and no q or k norm weights.

#include "model/MuseGlimmer.hpp"
#include "model/MuseGlimmerSections.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightStore.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using safetensors::SectionSource;

// `centered`: the source holds a norm's w, the image 1 + w.
struct Alias final {
  std::string_view section, source;
  bool centered = false;
};
constexpr Alias kLayerAliases[] = {
    {"attn_norm.weight", "input_layernorm.weight", true},
    {"attn_q.weight", "self_attn.q_proj"},
    {"attn_gate.weight", "self_attn.gate_proj"},
    {"attn_k.weight", "self_attn.k_proj"},
    {"attn_v.weight", "self_attn.v_proj"},
    {"attn_output.weight", "self_attn.o_proj"},
    {"post_attention_norm.weight", "post_attention_layernorm.weight", true},
    {"ffn_norm.weight", "pre_feedforward_layernorm.weight", true},
    {"ffn_gate.weight", "mlp.gate_proj"},
    {"ffn_up.weight", "mlp.up_proj"},
    {"ffn_down.weight", "mlp.down_proj"},
    {"post_ffw_norm.weight", "post_feedforward_layernorm.weight", true},
};

// Some MLX conversions put the whole head at the root: pick one module, never planes from both.
struct Names final {
  std::string model, head;
};

Names checkpointNames(const SafetensorsCheckpoint &checkpoint) {
  const auto names = safetensors::moduleNames(checkpoint);
  std::string head = safetensors::headName(names);
  const auto root = checkpoint.names("lm_head.");
  if (!root.empty()) {
    if (!checkpoint.names("language_model.lm_head.").empty())
      throw WeightStoreError("Muse Glimmer checkpoint holds both lm_head and language_model.lm_head");
    if (names == safetensors::ModuleNames::Mlx) {
      const auto *scales = checkpoint.find("lm_head.scales");
      if (root.size() != 3 || !scales || (scales->dtype != "BF16" && scales->dtype != "F16") ||
          !checkpoint.find("lm_head.biases") || checkpoint.require("lm_head.weight").dtype != "U32")
        throw WeightStoreError("Muse Glimmer MLX lm_head needs affine weight, scales and biases");
      head = "lm_head";
    }
  }
  return {safetensors::modelPrefix(names), std::move(head)};
}

SectionSource source(const Names &names, const std::string &name) {
  const std::string &model = names.model;
  if (name == "output_norm.weight") return {model + "norm.weight"};
  if (name == "output.weight") return {names.head};
  if (name == "token_embd.weight") return {model + "embed_tokens"};
  if (const size_t dot = name.find('.', 4); name.starts_with("blk.") && dot != std::string::npos) {
    const std::string_view rest = std::string_view(name).substr(dot + 1);
    for (const Alias &alias : kLayerAliases)
      if (alias.section == rest)
        return {.name = model + "layers." + name.substr(4, dot - 4) + "." + std::string(alias.source),
                .centered = alias.centered};
  }
  throw WeightStoreError("no Muse Glimmer checkpoint tensor is known for " + name);
}

// Empty for Kind::Ones, which no source holds; one source a part for a gathered section.
std::vector<SectionSource> sources(const Names &names, const gguf::Section &section) {
  if (section.kind == gguf::Section::Kind::Ones) return {};
  if (section.name.ends_with(".attn_q_norm.weight")) return {{.value = MuseGlimmerLayout::queryScale}};
  if (section.name.ends_with(".attn_k_norm.weight")) return {{.value = 1.0F}};
  if (section.gathered.empty()) return {source(names, section.name)};
  std::vector<SectionSource> parts;
  for (const gguf::Section::Rows &part : section.gathered) {
    SectionSource rows = source(names, part.tensor);
    rows.first = part.first;
    rows.rows = part.count;
    parts.push_back(std::move(rows));
  }
  return parts;
}

} // namespace

SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            const Names names = checkpointNames(checkpoint);
            const auto plan = [&](const gguf::PlanOptions &planned) {
              return safetensors::planTargetImages(
                  checkpoint, layout, layout.layers, planned,
                  [&](uint32_t index) { return muse_glimmer::layerSections(layout, index, {}); },
                  muse_glimmer::headSections(layout),
                  [&](const gguf::Section &section) { return sources(names, section); });
            };
            return SafetensorsTargetPlan::Images{gguf::planUniformQ4K(options, plan), true};
          }};
}

} // namespace splash::model
