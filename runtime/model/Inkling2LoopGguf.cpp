// Inkling-2-Mini's GGUF plan: its metadata check and its images, for either layout of its GGUFs (GgufLayout).

#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/Inkling2LoopSections.hpp"

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {
namespace {

// llama.cpp's converter's layout (inkling2_loop), and Unsloth's own (inkling2), which states its arrays per layer
// application and keeps every loop layer's message queries as rows of two tensors.
struct GgufLayout final {
  std::string_view architecture;
  bool perApplication;
  std::string_view loopStart, loopEnd, loopPasses;
  std::array<std::string_view, 4> gates;
};
constexpr GgufLayout kConverterLayout{Inkling2LoopLayout::ggufArchitecture,
                                      false,
                                      "loop.start",
                                      "loop.end",
                                      "loop.count",
                                      {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"}};
constexpr GgufLayout kUnslothLayout{"inkling2",
                                    true,
                                    "loop.core_start",
                                    "loop.core_end",
                                    "num_loops",
                                    {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"}};

const GgufLayout &ggufLayout(const GgufFile &file) {
  return file.metadata().architecture() == kUnslothLayout.architecture ? kUnslothLayout : kConverterLayout;
}

// The q, k, v and FFN queries: one tensor, or Unsloth's loop_res_query (q, FFN) and loop_kv_res_query (k, v).
gguf::Section messageQueries(const Inkling2LoopLayout &layout, const GgufLayout &gguf, uint32_t index) {
  const uint64_t rows = 4 * uint64_t{layout.hiddenSize};
  const std::string name = "blk." + std::to_string(index) + ".loop_msg_query.weight";
  if (!gguf.perApplication) return {gguf::Section::Kind::Values, name, rows};
  const uint64_t q = 2 * uint64_t{index - layout.loopFirstLayer};
  return {gguf::Section::Kind::Values,
          name,
          rows,
          0,
          {{"loop_res_query.weight", q, 1},
           {"loop_kv_res_query.weight", q, 1},
           {"loop_kv_res_query.weight", q + 1, 1},
           {"loop_res_query.weight", q + 1, 1}}};
}

void requireMetadata(const GgufFile &file, const Inkling2LoopLayout &layout, const GgufLayout &gguf) {
  gguf::MetadataCheck check(file, gguf.architecture);
  const uint32_t layers = gguf.perApplication ? layout.layers : layout.weightLayers;
  const auto perLayer = [layers](auto value) {
    return [layers, value](std::span<const double> values) {
      bool matches = values.size() == layers;
      for (uint32_t layer = 0; matches && layer < layers; ++layer) matches = values[layer] == double(value(layer));
      return matches;
    };
  };
  const auto slides = [&](uint32_t layer) {
    return gguf.perApplication ? !layout.schedule().full(layer) : layout.slides(layer);
  };
  check.expect("block_count", layers);
  check.expect("context_length", layout.modelContextTokens);
  check.expect("embedding_length", layout.hiddenSize);
  check.expect("vocab_size", layout.vocabularySize);
  check.expect("vocab_size_unpadded", layout.vocabularyTokens);
  check.expectArray("attention.head_count", perLayer([&](uint32_t) { return layout.attentionQueryHeads; }));
  check.expectArray("attention.head_count_kv", perLayer([&](uint32_t) { return layout.attentionKvHeads; }));
  for (const char *key : {"attention.key_length", "attention.value_length", "attention.key_length_swa",
                          "attention.value_length_swa"})
    check.expect(key, layout.attentionHeadDimension);
  check.expect("rope.dimension_count", 0);
  check.expectFloat("attention.layer_norm_rms_epsilon", layout.rmsEpsilon);
  check.expect("attention.sliding_window", layout.slidingWindow);
  check.expectArray("attention.sliding_window_pattern", perLayer(slides));
  check.expect("attention.relative_length", layout.relativeRank);
  check.expect("attention.relative_extent", layout.relativeExtent);
  check.expectFloat("attention.relative_clip", layout.relativeClip);
  check.expectFloat("attention.qk_clip", layout.queryClip);
  check.expect("attention.log_scale_floor", layout.logScalingFloor);
  check.expectFloat("attention.log_scale_alpha", layout.logScalingAlpha);
  check.expect("shortconv.l_cache", layout.convolutionTaps);
  check.expect("attn_res.block_size", layout.blockResidualPeriod);
  check.expect(gguf.loopStart, layout.loopFirstLayer);
  check.expect(gguf.loopEnd, layout.loopEndLayer);
  check.expect(gguf.loopPasses, layout.loopPasses);
  check.expect("loop.gate_rank", layout.loopGateRank);
  if (!gguf.perApplication) check.expect("loop.varying", 0);
  check.expectFloat("activation.situ_beta", layout.expertGateSoftcap);
  check.expectFloat("activation.situ_linear_beta", layout.expertUpSoftcap);
  check.expectFloat("final_logit_softcapping", layout.logitSoftcap);
  check.expect("expert_count", layout.experts);
  check.expect("expert_used_count", layout.expertsPerToken);
  check.expect("expert_feed_forward_length", layout.expertIntermediateSize);
  check.expect("feed_forward_length", layout.expertIntermediateSize);
  check.expectFloat("expert_weights_scale", layout.expertRoutedScale);
  check.finish();
}

// The kernels take a call's gates in one format, so gates that mix BF16 with other formats all load as F32.
bool mixedCall(const GgufFile &file, const std::string &layer, const GgufLayout &gguf, Inkling2LoopGateCall call,
               const gguf::PlanOptions &options) {
  bool bfloat16 = false, other = false;
  for (size_t gate = call.first; gate < call.end; ++gate)
    for (const char *projection : {"down", "forget", "gain"})
      if (const GgufTensor *tensor = file.find(layer + std::string(gguf.gates[gate]) + projection + ".weight"))
        (gguf::floatKernelType(tensor->type, options, file.source(tensor->file), tensor->offset,
                               tensor->elements()) == ggml::kBF16
             ? bfloat16
             : other) = true;
  return bfloat16 && other;
}

std::vector<gguf::Section> layerImage(const Inkling2LoopLayout &layout, const GgufLayout &gguf, uint32_t index,
                                      const GgufFile *file = nullptr, const gguf::PlanOptions &options = {}) {
  using Kind = gguf::Section::Kind;
  const std::string p = "blk." + std::to_string(index) + ".";
  const uint64_t hidden = layout.hiddenSize, taps = layout.convolutionTaps, kvRows = layout.kvWidth();
  std::vector<gguf::Section> sections;
  const auto add = [&](Kind kind, const std::string &name, uint64_t rows, uint64_t columns = 0) {
    sections.push_back({kind, p + name, rows, columns});
  };
  if (const uint32_t queries = layout.mixerQueries(index)) add(Kind::Values, "attn_res_query.weight", queries * hidden);
  if (layout.slides(index)) {
    add(Kind::Norm, "attn_norm.weight", hidden);
  } else {
    for (const char *input : {"q", "k", "v"})
      add(Kind::Norm, "attn_" + std::string(input) + "_inp_norm.weight", hidden);
    add(Kind::SmallProjection, "attn_k_conv_proj.weight", layout.convolutionTapsWidth(), hidden);
    add(Kind::SmallProjection, "attn_v_conv_proj.weight", layout.convolutionTapsWidth(), hidden);
  }
  add(Kind::Quantized, "attn_q.weight", layout.attentionWidth, hidden);
  add(Kind::Quantized, "attn_gate.weight", layout.attentionWidth, hidden);
  add(Kind::Quantized, "attn_rel.weight", layout.relativeWidth(), hidden);
  add(Kind::FloatTensor, "attn_sink_proj.weight", layout.attentionQueryHeads, hidden);
  add(Kind::Quantized, "attn_k.weight", kvRows, hidden);
  add(Kind::Quantized, "attn_v.weight", kvRows, hidden);
  add(Kind::Values, "attn_q_clip.weight", layout.attentionWidth);
  add(Kind::Values, "attn_rel_clip.weight", layout.relativeWidth());
  add(Kind::Values, "attn_rel_bias.weight", uint64_t{layout.relativeExtent} * layout.relativeRank);
  add(Kind::Values, "attn_k_conv.weight", kvRows * taps);
  add(Kind::Values, "attn_v_conv.weight", kvRows * taps);
  add(Kind::Quantized, "attn_output.weight", hidden, layout.attentionWidth);
  add(Kind::Values, "attn_post_conv.weight", hidden * taps);
  add(Kind::Values, "ffn_res_query.weight", hidden);
  add(Kind::Norm, "ffn_norm.weight", hidden);
  add(Kind::Router, "ffn_gate_inp.weight", layout.experts, hidden);
  sections.push_back({Kind::RoutedExperts, p, layout.experts, layout.expertIntermediateSize});
  add(Kind::Values, "exp_probs_b.bias", layout.experts);
  add(Kind::Values, "ffn_post_conv.weight", hidden * taps);
  if (!layout.schedule().isLoopLayer(index)) return sections;
  sections.push_back(messageQueries(layout, gguf, index));
  for (size_t gate = 0; gate < gguf.gates.size(); ++gate) {
    const std::string stem(gguf.gates[gate]);
    const bool widened = file && mixedCall(*file, p, gguf, inkling2LoopGateCall(gate), options);
    const size_t first = sections.size();
    add(Kind::FloatTensor, stem + "down.weight", layout.loopGateRank, 2 * hidden);
    add(Kind::FloatTensor, stem + "forget.weight", hidden, layout.loopGateRank);
    add(Kind::FloatTensor, stem + "gain.weight", hidden, layout.loopGateRank);
    for (size_t at = first; at < sections.size(); ++at) sections[at].widened = widened;
  }
  return sections;
}

std::vector<gguf::Section> headImage(const Inkling2LoopLayout &layout) {
  using Kind = gguf::Section::Kind;
  return {{Kind::Norm, "token_embd_norm.weight", layout.hiddenSize},
          {Kind::Values, "output_res_query.weight", layout.hiddenSize},
          {Kind::Norm, "output_norm.weight", layout.hiddenSize}};
}

} // namespace

// By the converter's names, which the safetensors plan shares.
std::vector<gguf::Section> inkling2::layerSections(const Inkling2LoopLayout &layout, uint32_t index) {
  return layerImage(layout, kConverterLayout, index);
}
std::vector<gguf::Section> inkling2::headSections(const Inkling2LoopLayout &layout) { return headImage(layout); }

GgufTargetPlan ggufTargetPlan(const Inkling2LoopLayout &layout) {
  return {.layerImages = layout.weightLayers,
          .firstMoeLayer = 0,
          .images = [layout](const GgufFile &file, gguf::PlanOptions options) {
            const GgufLayout &gguf = ggufLayout(file);
            requireMetadata(file, layout, gguf);
            return gguf::planTargetImages(
                file, layout, layout.weightLayers, options,
                [&](uint32_t index) { return layerImage(layout, gguf, index, &file, options); }, headImage(layout));
          }};
}

} // namespace splash::model
