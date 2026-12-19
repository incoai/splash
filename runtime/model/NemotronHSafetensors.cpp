#include "model/NemotronH.hpp"
#include "model/NemotronHSections.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightStore.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace splash::model {
namespace {

using safetensors::SectionSource;

std::vector<SectionSource> nemotronSources(const SafetensorsCheckpoint &checkpoint, const gguf::Section &section) {
  if (section.name == "token_embd.weight") return {{"backbone.embeddings"}};
  if (section.name == "output_norm.weight") return {{"backbone.norm_f.weight"}};
  if (section.name == "output.weight") return {{"lm_head"}};

  if (!section.name.starts_with("blk."))
    throw WeightStoreError("unsupported Nemotron-H section: " + section.name);
  const size_t dot = section.name.find('.', 4);
  if (dot == std::string::npos)
    throw WeightStoreError("malformed Nemotron-H layer section: " + section.name);
  const std::string layerIdx = section.name.substr(4, dot - 4);
  const std::string_view rest = std::string_view(section.name).substr(dot + 1);
  const std::string p = "backbone.layers." + layerIdx + ".";

  if (rest == "attn_norm.weight") return {{p + "norm.weight"}};
  // Mamba-2
  if (rest == "ssm_in.weight") return {{p + "mixer.in_proj"}};
  if (rest == "ssm_conv1d.weight") return {{p + "mixer.conv1d.weight"}};
  if (rest == "ssm_conv1d.bias") return {{p + "mixer.conv1d.bias"}};
  if (rest == "ssm_a") return {{.name = p + "mixer.A_log", .decay = true}};
  if (rest == "ssm_dt.bias") return {{p + "mixer.dt_bias"}};
  if (rest == "ssm_d") return {{p + "mixer.D"}};
  if (rest == "ssm_norm.weight") return {{p + "mixer.norm.weight"}};
  if (rest == "ssm_out.weight") return {{p + "mixer.out_proj"}};
  // MoE
  if (rest == "ffn_gate_inp.weight") return {{p + "mixer.gate"}};
  if (rest == "exp_probs_b.bias") return {{p + "mixer.gate.e_score_correction_bias"}};
  if (rest == "ffn_up_shexp.weight") return {{p + "mixer.shared_experts.up_proj"}};
  if (rest == "ffn_down_shexp.weight") return {{p + "mixer.shared_experts.down_proj"}};
  if (rest.empty()) {
    // Stacked MLX experts (`switch_mlp.fc1` / `fc2`) or official HF per-expert modules
    // (`experts.{e}.up_proj` / `down_proj`). Gate slot is empty (ungated ReLU^2).
    if (checkpoint.find(p + "mixer.switch_mlp.fc1.weight")) {
      return {{""}, {p + "mixer.switch_mlp.fc1"}, {p + "mixer.switch_mlp.fc2"}};
    }
    return {{""},
            {.name = p + "mixer.experts.", .expertSuffix = ".up_proj"},
            {.name = p + "mixer.experts.", .expertSuffix = ".down_proj"}};
  }
  // Attention
  if (rest == "attn_q.weight") return {{p + "mixer.q_proj"}};
  if (rest == "attn_k.weight") return {{p + "mixer.k_proj"}};
  if (rest == "attn_v.weight") return {{p + "mixer.v_proj"}};
  if (rest == "attn_output.weight") return {{p + "mixer.o_proj"}};

  throw WeightStoreError("unsupported Nemotron-H layer section: " + section.name);
}

} // namespace

SafetensorsTargetPlan safetensorsTargetPlan(const NemotronHLayout &layout) {
  return {layout.layers, 0,
          [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            if (!checkpoint.find("backbone.embeddings.weight"))
              throw WeightStoreError("the checkpoint holds no Nemotron-H token table: backbone.embeddings.weight");
            auto images = safetensors::planTargetImages(
                checkpoint, layout, layout.layers, std::move(options),
                [&](uint32_t index) { return nemotron::layerSections(layout, index); },
                nemotron::headSections(layout),
                [&](const gguf::Section &section) { return nemotronSources(checkpoint, section); });
            return SafetensorsTargetPlan::Images{std::move(images), true};
          }};
}

} // namespace splash::model
