// Muse Glimmer's GGUF plan: its metadata checked key by key, and its images.

#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/MuseGlimmerSections.hpp"

#include <span>
#include <string>
#include <vector>

namespace splash::model {
namespace {

void requireMetadata(const GgufFile &file, const MuseGlimmerLayout &layout) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch(MuseGlimmerLayout::ggufArchitecture);
  gguf::MetadataCheck check(file, arch);
  check.expect("block_count", layout.layers);
  check.expect("embedding_length", layout.hiddenSize);
  check.expect("feed_forward_length", layout.intermediateSize);
  check.expect("attention.head_count", layout.attentionQueryHeads);
  check.expect("attention.head_count_kv", layout.attentionKvHeads);
  check.expect("attention.key_length", layout.attentionHeadDimension);
  check.expect("attention.value_length", layout.attentionHeadDimension);
  check.expectFloat("attention.layer_norm_rms_epsilon", layout.rmsEpsilon);
  check.expect("attention.sliding_window", layout.slidingWindow);
  check.expectArray("attention.sliding_window_pattern", [&](std::span<const double> values) {
    bool matches = values.size() == layout.layers;
    for (uint32_t layer = 0; matches && layer < layout.layers; ++layer)
      matches = values[layer] == double(layout.slidingLayers >> layer & 1);
    return matches;
  });
  if (metadata.unsignedValue(arch + ".rope.dimension_count"))
    check.expect("rope.dimension_count", 2ull * layout.rotaryPairs);
  check.expectFloat("rope.freq_base", layout.rotaryTheta);
  // The kernels rotate by one base.
  if (metadata.floatValue(arch + ".rope.freq_base_swa")) check.expectFloat("rope.freq_base_swa", layout.rotaryTheta);
  if (const auto scaling = metadata.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    check.mismatch("rope.scaling.type " + *scaling + " (expected none)");
  check.expectFloat("logit_scale", layout.logitMultiplier);
  check.expectFloat("final_logit_softcapping", layout.logitSoftcap);
  check.finish();
}

} // namespace

// A layer's image, in the order its loader reads it (MuseGlimmer.cpp). queryKeyOrder: a GGUF stores each head's q and k
// rows, and their norms' weights, with RoPE pairs adjacent.
std::vector<gguf::Section> muse_glimmer::layerSections(const MuseGlimmerLayout &layout, uint32_t index,
                                                       gguf::RowOrder queryKeyOrder) {
  using Kind = gguf::Section::Kind;
  const std::string p = "blk." + std::to_string(index) + ".";
  const uint64_t hidden = layout.hiddenSize, head = layout.attentionHeadDimension, width = layout.attentionWidth;
  const uint64_t kvRows = layout.attentionKvHeads * head;
  std::vector<gguf::Section> sections;
  const auto add = [&](Kind kind, const std::string &name, uint64_t rows, uint64_t columns = 0) -> gguf::Section & {
    return sections.emplace_back(gguf::Section{kind, p + name, rows, columns});
  };
  add(Kind::Norm, "attn_norm.weight", hidden);
  add(Kind::Quantized, "attn_q.weight", 2 * width, hidden).gathered = {{p + "attn_q.weight", 0, width, queryKeyOrder},
                                                                       {p + "attn_gate.weight", 0, width}};
  add(Kind::Quantized, "attn_k.weight", kvRows, hidden).order = queryKeyOrder;
  add(Kind::Quantized, "attn_v.weight", kvRows, hidden);
  add(Kind::Norm, "attn_q_norm.weight", head).order = queryKeyOrder;
  add(Kind::Norm, "attn_k_norm.weight", head).order = queryKeyOrder;
  add(Kind::Quantized, "attn_output.weight", hidden, layout.attentionWidth);
  add(Kind::Norm, "post_attention_norm.weight", hidden);
  add(Kind::Norm, "ffn_norm.weight", hidden);
  add(Kind::Quantized, "ffn_gate.weight", layout.intermediateSize, hidden);
  add(Kind::Quantized, "ffn_up.weight", layout.intermediateSize, hidden);
  add(Kind::Quantized, "ffn_down.weight", hidden, layout.intermediateSize);
  add(Kind::Norm, "post_ffw_norm.weight", hidden);
  return sections;
}

// The final norm takes the logits' multiplier, which the linear head carries through.
std::vector<gguf::Section> muse_glimmer::headSections(const MuseGlimmerLayout &layout) {
  using Kind = gguf::Section::Kind;
  gguf::Section finalNorm{Kind::Norm, "output_norm.weight", layout.hiddenSize};
  finalNorm.factor = layout.logitMultiplier;
  return {{Kind::Ones, "", layout.hiddenSize}, std::move(finalNorm)};
}

GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [layout](const GgufFile &file, gguf::PlanOptions options) {
            requireMetadata(file, layout);
            const gguf::RowOrder paired{.pairedHeadRows = layout.attentionHeadDimension};
            return gguf::planUniformQ4K(options, [&](const gguf::PlanOptions &planned) {
              std::vector<gguf::Image> images = gguf::planTargetImages(
                  file, layout, layout.layers, planned,
                  [&](uint32_t index) { return muse_glimmer::layerSections(layout, index, paired); },
                  muse_glimmer::headSections(layout));
              // The token table is the last image; each step gathers one row per token (QwenTarget::gatherTokens).
              if (planned.streamTable)
                images.back().streamedRows = gguf::tableRows(file, "token_embd.weight", layout.hiddenSize);
              return images;
            });
          }};
}

} // namespace splash::model
