// Muse Glimmer's safetensors plan (MuseGlimmerLayout's safetensorsTargetPlan):
// the sections its GGUF plan lays out (model/MuseGlimmerSections.hpp), each
// read from a checkpoint by its names, which the shared planner plans
// (safetensors::planTargetImages): its release's (meta-models/
// Muse-Glimmer-1.5-30B, BF16), which loads by the 16-bit rule, its Model
// Optimizer one's (-NVFP4, every projection, the head and the token table
// NVFP4 in groups of 16) and its packed INT4 one's (-INT4, fractional_q4, as
// Q4_K), by transformers' names (model.language_model.*, lm_head); and its
// MLX conversions (affine, of any bits and groups MLX loads), by mlx-vlm's
// (language_model.model.*, language_model.lm_head or lm_head), which hold the
// model as mlx-vlm's code of it reads it, as the checkpoints do (their norms the
// checkpoints' w bit for bit, their queries and keys half-split). A
// checkpoint holds the model as its code reads it, where its GGUFs'
// converter writes it otherwise:
// - each head's query and key rows half-split, as the image holds them, so
//   its plan reads them in no other order;
// - its four layer norms' weights w, which multiply by 1 + w (centered
//   sources: the images hold their F32 1 + w, as the model's code computes
//   it, where its publisher's GGUF holds 1 + w rounded to bf16);
// - no q or k norm weights: those norms have none, and the queries take
//   queryScale after theirs, which a GGUF holds as the q norm's weights
//   beside a k norm of 1s (sources of those values);
// - its final norm's weights as its GGUFs' are, which the head's image holds
//   times the logits' multiplier (MuseGlimmerGguf.cpp's headImage).
// Its vision tower's tensors (model.vision_tower.*, model.vision_adapter.*,
// model.vision_projection.weight, or MLX's vision_tower.*, vision_adapter.*
// and vision_projection.weight) are no section's.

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

// A layer section and its source after the layer's prefix
// (model.language_model.layers.N.): a projection's module or a norm's
// tensor, `centered` where it holds a norm's w.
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

// Some MLX conversions put the entire affine head at the root alongside
// language_model.model.*. Pick one module, never planes from both.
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

// The source of the GGUF tensor `name` in a checkpoint of `names`: a layer's
// (blk.N.<rest>), the final norm's, the head's or the token table's.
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

// The sources of a section in a checkpoint of `names`: none for the weights
// of 1 no source holds (Kind::Ones); the q and k norms' values; the rows of
// each part it gathers (the queries' projection: q_proj's rows, then
// gate_proj's); else its tensor's.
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
            return SafetensorsTargetPlan::Images{
                safetensors::planTargetImages(
                    checkpoint, layout, layout.layers, options,
                    [&](uint32_t index) { return muse_glimmer::layerSections(layout, index, {}); },
                    muse_glimmer::headSections(layout),
                    [&](const gguf::Section &section) { return sources(names, section); }),
                true};
          }};
}

} // namespace splash::model
