#include "model/NemotronH.hpp"
#include "model/NemotronHSections.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using safetensors::SectionSource;

constexpr std::string_view kMtpPrefix = "mtp.";

std::vector<SectionSource> nemotronSources(const SafetensorsCheckpoint &checkpoint, const gguf::Section &section) {
  if (section.name == "token_embd.weight") return {{"backbone.embeddings"}};
  if (section.name == "output_norm.weight") return {{"backbone.norm_f.weight"}};
  if (section.name == "output.weight") return {{"lm_head"}};

  // A layer's, or a block's of the MTP head, whose sections name it as the
  // checkpoint does.
  const bool mtp = section.name.starts_with(kMtpPrefix);
  if (!mtp && !section.name.starts_with("blk."))
    throw WeightStoreError("unsupported Nemotron-H section: " + section.name);
  const size_t begin = mtp ? std::string_view("mtp.layers.").size() : 4;
  const size_t dot = section.name.find('.', begin);
  if (dot == std::string::npos)
    throw WeightStoreError("malformed Nemotron-H layer section: " + section.name);
  const std::string layerIdx = section.name.substr(begin, dot - begin);
  const std::string_view rest = std::string_view(section.name).substr(dot + 1);
  const std::string p = (mtp ? "mtp.layers." : "backbone.layers.") + layerIdx + ".";

  if (rest == "attn_norm.weight") return {{p + "norm.weight"}};
  if (rest == "eh_proj") return {{section.name}};
  if (rest == "enorm" || rest == "hnorm" || rest == "final_layernorm") return {{section.name + ".weight"}};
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

// Throws unless every tensor of the checkpoint's MTP head is one the head's
// sections read: a head of another shape than Splash runs (a second block, a
// norm more) would draft other tokens than it was trained to.
void requireKnownMtpTensors(const SafetensorsCheckpoint &checkpoint, const NemotronHLayout &layout) {
  std::vector<SectionSource> sources;
  for (uint32_t block = 0; block < kNemotronMtpBlocks; ++block)
    for (const gguf::Section &section : nemotron::mtpSections(layout, block))
      for (SectionSource &source : nemotronSources(checkpoint, section))
        if (!source.name.empty()) sources.push_back(std::move(source));
  // A module's tensors, or an expert's of a stack named one by one.
  const auto module = [](std::string_view rest) {
    return rest == ".weight" || rest == ".scales" || rest == ".biases";
  };
  const auto reads = [&](const SectionSource &source, std::string_view name) {
    if (!name.starts_with(source.name)) return false;
    const std::string_view rest = name.substr(source.name.size());
    if (source.expertSuffix.empty()) return rest.empty() || module(rest);
    const size_t digits = rest.find_first_not_of("0123456789");
    return digits && digits != std::string_view::npos && rest.substr(digits).starts_with(source.expertSuffix) &&
           module(rest.substr(digits + source.expertSuffix.size()));
  };
  for (const std::string &name : checkpoint.names(kMtpPrefix))
    if (std::ranges::none_of(sources, [&](const SectionSource &source) { return reads(source, name); }))
      throw WeightStoreError("the checkpoint's MTP head has a tensor Splash does not run: " + name);
}

} // namespace

bool holdsMtpHead(const SafetensorsCheckpoint &checkpoint) { return !checkpoint.names(kMtpPrefix).empty(); }

SafetensorsTargetPlan safetensorsTargetPlan(const NemotronHLayout &layout) {
  // The MTP head's blocks are layer images after the layers'.
  const uint32_t layerImages = layout.layers + (layout.mtpDepth ? kNemotronMtpBlocks : 0);
  return {layerImages, 0,
          [layout, layerImages](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            if (!checkpoint.find("backbone.embeddings.weight"))
              throw WeightStoreError("the checkpoint holds no Nemotron-H token table: backbone.embeddings.weight");
            if (layout.mtpDepth) requireKnownMtpTensors(checkpoint, layout);
            auto images = safetensors::planTargetImages(
                checkpoint, layout, layerImages, std::move(options),
                [&](uint32_t index) {
                  return index < layout.layers ? nemotron::layerSections(layout, index)
                                               : nemotron::mtpSections(layout, index - layout.layers);
                },
                nemotron::headSections(layout),
                [&](const gguf::Section &section) { return nemotronSources(checkpoint, section); });
            return SafetensorsTargetPlan::Images{std::move(images), true};
          }};
}

} // namespace splash::model
