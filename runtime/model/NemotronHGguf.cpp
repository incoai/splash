#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/NemotronH.hpp"
#include "model/NemotronHSections.hpp"

#include <span>
#include <string>
#include <vector>

namespace splash::model {
namespace {

void requireMetadata(const GgufFile &file, const NemotronHLayout &layout) {
  gguf::MetadataCheck check(file, NemotronHLayout::ggufArchitecture);
  const ops::Mamba2Shape mamba = layout.mamba2Shape();
  check.expect("block_count", layout.layers);
  check.expect("context_length", layout.nativeContextTokens);
  check.expect("embedding_length", layout.hiddenSize);
  check.expect("attention.head_count", layout.attentionQueryHeads);
  check.expectArray("attention.head_count_kv", [&](std::span<const double> values) {
    if (values.size() != layout.layers) return false;
    for (uint32_t i = 0; i < layout.layers; ++i) {
      const double expected = layout.layerKind(i) == NemotronHLayerKind::Attention ? double(layout.attentionKvHeads) : 0.0;
      if (values[i] != expected) return false;
    }
    return true;
  });
  check.expectArray("feed_forward_length", [&](std::span<const double> values) {
    if (values.size() != layout.layers) return false;
    for (uint32_t i = 0; i < layout.layers; ++i) {
      const bool isMoe = layout.layerKind(i) == NemotronHLayerKind::Moe;
      if (isMoe ? values[i] <= 0.0 : values[i] != 0.0) return false;
    }
    return true;
  });
  check.expect("attention.key_length", layout.attentionHeadDimension);
  check.expect("attention.value_length", layout.attentionHeadDimension);
  check.expectFloat("attention.layer_norm_rms_epsilon", layout.normEpsilon);
  check.expect("ssm.conv_kernel", kGdnConvolutionTaps);
  check.expect("ssm.inner_size", mamba.innerSize());
  check.expect("ssm.state_size", mamba.stateDimension);
  check.expect("ssm.time_step_rank", mamba.heads);
  check.expect("ssm.group_count", mamba.groups);
  check.expect("expert_count", layout.experts);
  check.expect("expert_used_count", layout.expertsPerToken);
  check.expect("expert_feed_forward_length", layout.expertIntermediateSize);
  check.expect("expert_shared_count", 1);
  check.expect("expert_shared_feed_forward_length", layout.intermediateSize);
  check.expect("expert_weights_norm", 1);
  check.expectFloat("expert_weights_scale", layout.expertRoutedScale);
  check.expect("expert_group_count", 1);
  check.expect("expert_group_used_count", 1);
  check.finish();
}

// The sections of a layer of `kind`, their names after `p`.
std::vector<gguf::Section> blockSections(const NemotronHLayout &layout, NemotronHLayerKind kind, const std::string &p) {
  using Kind = gguf::Section::Kind;
  const uint64_t hidden = layout.hiddenSize;
  std::vector<gguf::Section> sections;
  const auto add = [&](Kind kind, const std::string &name, uint64_t rows, uint64_t columns = 0) {
    sections.push_back({kind, p + name, rows, columns});
  };
  add(Kind::Norm, "attn_norm.weight", hidden);
  switch (kind) {
  case NemotronHLayerKind::Mamba2: {
    const ops::Mamba2Shape shape = layout.mamba2Shape();
    add(Kind::Quantized, "ssm_in.weight", shape.packedWidth(), hidden);
    add(Kind::Values, "ssm_conv1d.weight", uint64_t{shape.convolutionDimension()} * kGdnConvolutionTaps);
    add(Kind::Values, "ssm_conv1d.bias", shape.convolutionDimension());
    add(Kind::Values, "ssm_a", shape.heads);
    add(Kind::Values, "ssm_dt.bias", shape.heads);
    add(Kind::Values, "ssm_d", shape.heads);
    add(Kind::Values, "ssm_norm.weight", shape.innerSize());
    add(Kind::Quantized, "ssm_out.weight", hidden, shape.innerSize());
    break;
  }
  case NemotronHLayerKind::Moe: {
    add(Kind::Router, "ffn_gate_inp.weight", layout.experts, hidden);
    sections.push_back({Kind::RoutedExperts, p, layout.experts, layout.expertIntermediateSize});
    add(Kind::Values, "exp_probs_b.bias", layout.experts);
    add(Kind::Quantized, "ffn_up_shexp.weight", layout.intermediateSize, hidden);
    add(Kind::Quantized, "ffn_down_shexp.weight", hidden, layout.intermediateSize);
    break;
  }
  case NemotronHLayerKind::Attention: {
    const uint64_t kvRows = uint64_t{layout.attentionKvHeads} * layout.attentionHeadDimension;
    add(Kind::Quantized, "attn_q.weight", layout.attentionWidth, hidden);
    add(Kind::Quantized, "attn_k.weight", kvRows, hidden);
    add(Kind::Quantized, "attn_v.weight", kvRows, hidden);
    add(Kind::Quantized, "attn_output.weight", hidden, layout.attentionWidth);
    break;
  }
  }
  return sections;
}

} // namespace

std::vector<gguf::Section> nemotron::layerSections(const NemotronHLayout &layout, uint32_t index) {
  return blockSections(layout, layout.layerKind(index), "blk." + std::to_string(index) + ".");
}

std::vector<gguf::Section> nemotron::mtpSections(const NemotronHLayout &layout, uint32_t block) {
  using Kind = gguf::Section::Kind;
  const std::string p = "mtp.layers." + std::to_string(block) + ".";
  const uint64_t hidden = layout.hiddenSize;
  std::vector<gguf::Section> sections =
      blockSections(layout, block ? NemotronHLayerKind::Moe : NemotronHLayerKind::Attention, p);
  if (block) {
    sections.push_back({Kind::Norm, p + "final_layernorm", hidden, 0});
  } else {
    sections.push_back({Kind::Quantized, p + "eh_proj", hidden, 2 * hidden});
    sections.push_back({Kind::Norm, p + "enorm", hidden, 0});
    sections.push_back({Kind::Norm, p + "hnorm", hidden, 0});
  }
  return sections;
}

std::vector<gguf::Section> nemotron::headSections(const NemotronHLayout &layout) {
  return {{gguf::Section::Kind::Norm, "output_norm.weight", layout.hiddenSize}};
}

GgufTargetPlan ggufTargetPlan(const NemotronHLayout &layout) {
  return {layout.layers, 0, [layout](const GgufFile &file, gguf::PlanOptions options) {
            requireMetadata(file, layout);
            return gguf::planTargetImages(
                file, layout, layout.layers, std::move(options),
                [&](uint32_t index) { return nemotron::layerSections(layout, index); },
                nemotron::headSections(layout));
          }};
}

} // namespace splash::model
