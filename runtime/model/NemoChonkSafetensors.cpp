// NemoChonk's safetensors plan: its GGUF plan's sections by the names of oQ's MLX conversion, which keeps a head's
// updates side by side, fuses the mixers' projections and stores the streams' factors as logits.

#include "model/NemoChonk.hpp"
#include "model/NemoChonkSections.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightStore.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {
namespace {

using safetensors::SectionSource;

// The factors that the logits stand for: a read's weight, what a write keeps of a stream (all but a tenth at most),
// and its gain.
constexpr SectionSource::Logistic kRead{0.0, 1.0}, kKeep{0.9, 0.1}, kGain{0.0, 2.0};

// A section's or a part's tensor or module, which may hold a whole gathered section.
struct Alias final {
  std::string_view section, tensor;
  std::optional<SectionSource::Logistic> logit{};
};
constexpr Alias kDeltaAliases[] = {
    {"attn_q.weight", "self_attn.wqkv_gate"},
    {"ssm_beta.weight", "self_attn.w_decay_beta"},
    {"ssm_alpha.weight", "self_attn.w_decay_beta"},
    {"ssm_conv1d.weight", "self_attn.conv1d.weight"},
    {"ssm_a.weight", "self_attn.A_log"},
    {"ssm_dt.bias", "self_attn.dt_bias"},
    {"ssm_norm.weight", "self_attn.o_norm.weight"},
    {"attn_output.weight", "self_attn.o_proj"},
};
constexpr Alias kAttentionAliases[] = {
    {"attn_q.weight", "self_attn.qkv_proj"},
    {"indexer.q_norm.weight", "self_attn.indexer.q_input_norm.weight"},
    {"indexer.q_norm.bias", "self_attn.indexer.q_input_norm.bias"},
    {"indexer.attn_q_b.weight", "self_attn.indexer.wq_b"},
    {"indexer.attn_k.weight", "self_attn.indexer.wk"},
    {"indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"},
    {"indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"},
    {"indexer.proj.weight", "self_attn.indexer.weights_proj"},
    {"attn_output.weight", "self_attn.o_proj"},
};
constexpr Alias kBlockAliases[] = {
    {"hc_attn_read.weight", "attention_wide_residual.read_logit", kRead},
    {"attn_norm.weight", "input_layernorm.weight"},
    {"hc_attn_mix.weight", "attention_wide_residual.retention_logit", kKeep},
    {"hc_attn_write.weight", "attention_wide_residual.write_logit", kGain},
    {"hc_ffn_read.weight", "ffn_wide_residual.read_logit", kRead},
    {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"hc_ffn_mix.weight", "ffn_wide_residual.retention_logit", kKeep},
    {"hc_ffn_write.weight", "ffn_wide_residual.write_logit", kGain},
    {"ffn_up.weight", "mlp.w1"},
    {"ffn_down.weight", "mlp.w2"},
    {"ffn_up_shexp.weight", "mlp.shared_experts.w1"},
    {"ffn_down_shexp.weight", "mlp.shared_experts.w2"},
    {"hc_moe_read.weight", "mlp.shortcut_wide_residual.read_logit", kRead},
    {"ffn_pre_exp_norm.weight", "mlp.shortcut_norm.weight"},
    {"ffn_latent_down.weight", "mlp.routed_expert_down_proj"},
    {"ffn_latent_up.weight", "mlp.routed_expert_up_proj"},
    {"ffn_routed_norm.weight", "mlp.routed_expert_norm.weight"},
    {"ffn_gate_inp.weight", "mlp.gate"},
    {"", "mlp.switch_mlp."},
    {"exp_probs_b.bias", "mlp.router_biases"},
};
constexpr Alias kHeadAliases[] = {
    {"hc_head_read.weight", "wide_residual_readout.read_logit", kRead},
    {"output_norm.weight", "norm.weight"},
    {"token_embd.weight", "embed_tokens"},
};

// Hugging Face Transformers / EXL3 naming (modeling_nemochonk.py): unfused mixer projections and per-expert ffn.experts.<e>.
constexpr Alias kHfDeltaAliases[] = {
    {"attn_q.weight", "mixer.q_proj"},
    {"attn_k.weight", "mixer.k_proj"},
    {"attn_v.weight", "mixer.v_proj"},
    {"attn_gate.weight", "mixer.o_gate_proj"},
    {"ssm_beta.weight", "mixer.beta_proj"},
    {"ssm_alpha.weight", "mixer.decay_proj"},
    {"ssm_conv1d.weight", "mixer.conv1d.weight"},
    {"ssm_a.weight", "mixer.A_log"},
    {"ssm_dt.bias", "mixer.dt_bias"},
    {"ssm_norm.weight", "mixer.o_norm.weight"},
    {"attn_output.weight", "mixer.o_proj"},
};
constexpr Alias kHfAttentionAliases[] = {
    {"attn_q.weight", "mixer.q_proj"},
    {"attn_k.weight", "mixer.k_proj"},
    {"attn_v.weight", "mixer.v_proj"},
    {"indexer.q_norm.weight", "mixer.indexer_q_input_norm.weight"},
    {"indexer.q_norm.bias", "mixer.indexer_q_input_norm.bias"},
    {"indexer.attn_q_b.weight", "mixer.indexer_wq_b"},
    {"indexer.attn_k.weight", "mixer.indexer_wk"},
    {"indexer.k_norm.weight", "mixer.indexer_k_norm.weight"},
    {"indexer.k_norm.bias", "mixer.indexer_k_norm.bias"},
    {"indexer.proj.weight", "mixer.indexer_weights_proj"},
    {"attn_output.weight", "mixer.o_proj"},
};
constexpr Alias kHfBlockAliases[] = {
    {"hc_attn_read.weight", "attention_connection.reader.read_logit", kRead},
    {"attn_norm.weight", "attention_norm.weight"},
    {"hc_attn_mix.weight", "attention_connection.writer.retention_logit", kKeep},
    {"hc_attn_write.weight", "attention_connection.writer.write_logit", kGain},
    {"hc_ffn_read.weight", "ffn_connection.reader.read_logit", kRead},
    {"ffn_norm.weight", "ffn_norm.weight"},
    {"hc_ffn_mix.weight", "ffn_connection.writer.retention_logit", kKeep},
    {"hc_ffn_write.weight", "ffn_connection.writer.write_logit", kGain},
    {"ffn_up.weight", "ffn.w1"},
    {"ffn_down.weight", "ffn.w2"},
    {"ffn_up_shexp.weight", "ffn.shared_w1"},
    {"ffn_down_shexp.weight", "ffn.shared_w2"},
    {"hc_moe_read.weight", "ffn.shortcut_moe_reader.read_logit", kRead},
    {"ffn_pre_exp_norm.weight", "ffn.shortcut_moe_pre_norm.weight"},
    {"ffn_latent_down.weight", "ffn.routed_expert_down_proj"},
    {"ffn_latent_up.weight", "ffn.routed_expert_up_proj"},
    {"ffn_routed_norm.weight", "ffn.routed_expert_norm.weight"},
    {"ffn_gate_inp.weight", "ffn.gate"},
    {"", "ffn.experts."},
    {"exp_probs_b.bias", "ffn.router_biases"},
};

struct Names final {
  std::string model, head;
  bool hfNaming = false;
};

SectionSource source(const Names &names, const NemoChonkLayout &layout, const std::string &tensor) {
  std::string prefix = names.model;
  std::string_view name = tensor;
  std::array<std::span<const Alias>, 2> tables{kHeadAliases};
  if (name.starts_with("blk.")) {
    const uint32_t block = uint32_t(std::stoul(tensor.substr(4)));
    prefix += "layers." + std::to_string(block) + ".";
    name.remove_prefix(name.find('.', 4) + 1);
    if (names.hfNaming) {
      tables = {kHfBlockAliases, layout.isFullAttentionLayer(block) ? std::span<const Alias>(kHfAttentionAliases)
                                                                    : std::span<const Alias>(kHfDeltaAliases)};
    } else {
      tables = {kBlockAliases, layout.isFullAttentionLayer(block) ? std::span<const Alias>(kAttentionAliases)
                                                                  : std::span<const Alias>(kDeltaAliases)};
    }
  }
  for (const std::span<const Alias> aliases : tables)
    for (const Alias &alias : aliases)
      if (alias.section == name)
        return {.name = prefix + std::string(alias.tensor), .decay = name == "ssm_a.weight", .logistic = alias.logit};
  throw WeightStoreError("no NemoChonk checkpoint tensor is known for " + tensor);
}

std::vector<SectionSource> sources(const Names &names, const NemoChonkLayout &layout, const gguf::Section &section) {
  using Kind = gguf::Section::Kind;
  if (section.name == "output.weight") return {{names.head}};
  const auto of = [&](const std::string &tensor) { return source(names, layout, tensor); };
  if (section.kind == Kind::RoutedExperts) {
    const std::string experts = of(section.name).name;
    return {{experts + "w1"}, {experts + "w2"}};
  }
  const std::vector<gguf::Section::Rows> &parts = section.gathered;
  if (parts.empty()) return {of(section.name)};
  // What a write keeps is a row here, not a diagonal.
  if (section.kind == Kind::Values) return {of(parts.front().tensor), of(parts.back().tensor)};
  if (names.hfNaming && section.kind == Kind::Quantized) {
    std::vector<SectionSource> result;
    result.reserve(parts.size());
    for (const gguf::Section::Rows &part : parts) {
      SectionSource s = of(part.tensor);
      s.rows = part.count;
      result.push_back(std::move(s));
    }
    return result;
  }
  if (section.kind != Kind::FloatTensor) return {of(parts.front().tensor)};
  // Beta's rows, which MLX holds after alpha's, whereas HF stores them as separate modules.
  SectionSource beta = of(parts.front().tensor), alpha = of(parts.back().tensor);
  alpha.rows = parts.back().count;
  beta.rows = parts.front().count;
  if (!names.hfNaming) beta.first = alpha.rows;
  return {beta, alpha};
}

} // namespace

SafetensorsTargetPlan safetensorsTargetPlan(const NemoChonkLayout &layout) {
  return {.layerImages = layout.layers,
          .images = [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            const safetensors::ModuleNames modules = safetensors::moduleNames(checkpoint);
            const std::string model = safetensors::modelPrefix(modules);
            const bool hfNaming = checkpoint.find(model + "layers.0.attention_norm.weight") != nullptr;
            const Names names{model, safetensors::headName(modules), hfNaming};
            return SafetensorsTargetPlan::Images{
                safetensors::planTargetImages(
                    checkpoint, layout, layout.layers, options,
                    [&](uint32_t block) {
                      return nemochonk::layerSections(layout, block, nemochonk::Updates::ByHead);
                    },
                    nemochonk::headSections(layout),
                    [&](const gguf::Section &section) { return sources(names, layout, section); }),
                true};
          }};
}

} // namespace splash::model
