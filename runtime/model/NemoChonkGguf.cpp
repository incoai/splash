// NemoChonk's GGUF plan: its metadata checked key by key, and its images.

#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/NemoChonk.hpp"
#include "model/NemoChonkSections.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {
namespace {

void requireMetadata(const GgufFile &file, const NemoChonkLayout &layout) {
  const GgufMetadata &metadata = file.metadata();
  const NemoChonkSizes &sizes = layout.sizes;
  const std::string arch(NemoChonkLayout::ggufArchitecture);
  // A file may hold the multi-token prediction's block after the target's, which its arrays then state too.
  const uint64_t blocks = layout.layers + metadata.unsignedValue(arch + ".nextn_predict_layers").value_or(0);
  gguf::MetadataCheck check(file, arch);
  const auto expectBlocks = [&](std::string_view key, uint64_t mask, uint32_t value) {
    check.expectArray(key, [&](std::span<const double> values) {
      bool matches = values.size() == blocks;
      for (uint32_t block = 0; matches && block < layout.layers; ++block)
        matches = values[block] == double(mask >> block & 1 ? value : 0);
      return matches;
    });
  };
  check.expect("block_count", blocks);
  check.expect("context_length", layout.nativeContextTokens);
  check.expect("vocab_size", layout.vocabularySize);
  check.expect("embedding_length", layout.hiddenSize);
  expectBlocks("feed_forward_length", sizes.dense, layout.intermediateSize);
  check.expect("attention.head_count", layout.attentionQueryHeads);
  expectBlocks("attention.head_count_kv", sizes.attention, layout.attentionKvHeads);
  check.expect("attention.key_length", layout.attentionHeadDimension);
  check.expect("attention.value_length", layout.attentionHeadDimension);
  check.expectFloat("attention.layer_norm_rms_epsilon", layout.rmsEpsilon);
  check.expect("attention.indexer.head_count", layout.indexerHeads);
  check.expect("attention.indexer.key_length", layout.indexerHeadDimension);
  check.expect("attention.indexer.top_k", sizes.selectedTokens);
  check.expectFloat("attention.layer_norm_epsilon", TOKEN_INDEXER_EPSILON);
  check.expect("ssm.conv_kernel", kGdnConvolutionTaps);
  check.expect("ssm.group_count", sizes.deltaHeads);
  check.expect("ssm.time_step_rank", sizes.deltaHeads);
  check.expect("ssm.state_size", DELTA_PRODUCT_KEY);
  check.expect("ssm.inner_size", layout.deltaProduct.outputWidth());
  if (metadata.floatValue(arch + ".ssm.decay_min")) check.mismatch("ssm.decay_min (expected none)");
  check.expect("hyper_connection.count", NemoChonkLayout::kStreams);
  check.expect("expert_count", layout.experts);
  check.expect("expert_used_count", layout.expertsPerToken);
  check.expect("expert_shared_count", 1);
  expectBlocks("expert_feed_forward_length", sizes.mixture, layout.expertIntermediateSize);
  check.expect("moe_latent_size", sizes.latentSize);
  constexpr uint64_t kSigmoidGating = 2; // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
  check.expect("expert_gating_func", kSigmoidGating);
  check.expect("expert_weights_norm", 1);
  check.expectFloat("expert_weights_scale", layout.expertRoutedScale);
  if (const auto space = metadata.stringValue(arch + ".router_bias_space"); space != "score")
    check.mismatch("router_bias_space " + space.value_or("missing") + " (expected score)");
  check.finish();
}

} // namespace

// A block's image, in the order its loader reads it (NemoChonk.cpp).
std::vector<gguf::Section> nemochonk::layerSections(const NemoChonkLayout &layout, uint32_t block, Updates stored) {
  using Kind = gguf::Section::Kind;
  using Rows = gguf::Section::Rows;
  const std::string p = "blk." + std::to_string(block) + ".";
  const uint64_t hidden = layout.hiddenSize;
  constexpr uint32_t streams = NemoChonkLayout::kStreams;
  std::vector<gguf::Section> sections;
  const auto add = [&](Kind kind, const std::string &name, uint64_t rows, uint64_t columns = 0) -> gguf::Section & {
    return sections.emplace_back(gguf::Section{kind, p + name, rows, columns});
  };
  // What the streams keep, the diagonal of a GGUF's mix, then their gain.
  const auto addWrite = [&](const std::string &stem) {
    std::vector<Rows> &parts = add(Kind::Values, stem + "_mix.weight", 2 * streams).gathered;
    for (uint32_t stream = 0; stream < streams; ++stream)
      parts.push_back({p + stem + "_mix.weight", stream, 1, {}, streams, stream});
    parts.push_back({p + stem + "_write.weight", 0, 1});
  };
  add(Kind::Values, "hc_attn_read.weight", streams);
  add(Kind::Norm, "attn_norm.weight", hidden);
  if (layout.isFullAttentionLayer(block)) {
    const uint64_t queries = layout.attentionWidth, head = layout.attentionHeadDimension;
    add(Kind::Quantized, "attn_q.weight", layout.attention().packedWidth(), hidden).gathered = {
        {p + "attn_q.weight", 0, queries}, {p + "attn_k.weight", 0, head}, {p + "attn_v.weight", 0, head}};
    const uint64_t key = layout.indexerHeadDimension;
    add(Kind::ExactBfloat16, "indexer.q_norm.weight", hidden);
    add(Kind::ExactBfloat16, "indexer.q_norm.bias", hidden);
    add(Kind::FloatTensor, "indexer.attn_q_b.weight", layout.indexerHeads * key, hidden);
    add(Kind::FloatTensor, "indexer.attn_k.weight", key, hidden);
    add(Kind::ExactBfloat16, "indexer.k_norm.weight", key);
    add(Kind::ExactBfloat16, "indexer.k_norm.bias", key);
    add(Kind::FloatTensor, "indexer.proj.weight", layout.indexerHeads, hidden).widened = true;
    add(Kind::Quantized, "attn_output.weight", hidden, queries);
  } else {
    const ops::DeltaProductShape &delta = layout.deltaProduct;
    const uint64_t heads = delta.heads, output = delta.outputWidth(), queries = heads * DELTA_PRODUCT_KEY;
    // The rows from `first` on of every head's updates, `rows` each.
    const auto updates = [&](const std::string &name, uint32_t rows, uint64_t first = 0) -> Rows {
      return {p + name, first, heads * DELTA_PRODUCT_UPDATES * rows,
              stored == Updates::ByUpdate ? gguf::RowOrder{0, rows, delta.heads, DELTA_PRODUCT_UPDATES}
                                          : gguf::RowOrder{}};
    };
    add(Kind::Quantized, "attn_q.weight", delta.channels() + output, hidden).gathered = {
        {p + "attn_q.weight", 0, queries},
        updates("attn_k.weight", DELTA_PRODUCT_KEY),
        updates("attn_v.weight", DELTA_PRODUCT_VALUE),
        {p + "attn_gate.weight", 0, output}};
    // Floats in every file, as a float segment's inputs never round.
    add(Kind::FloatTensor, "ssm_beta.weight", heads * (DELTA_PRODUCT_UPDATES + 1), hidden).gathered = {
        updates("ssm_beta.weight", 1), {p + "ssm_alpha.weight", 0, heads}};
    add(Kind::ExactBfloat16, "ssm_conv1d.weight", delta.channels() * kGdnConvolutionTaps).gathered = {
        {p + "ssm_conv1d.weight", 0, queries},
        updates("ssm_conv1d.weight", DELTA_PRODUCT_KEY, queries),
        updates("ssm_conv1d.weight", DELTA_PRODUCT_VALUE, queries * (1 + DELTA_PRODUCT_UPDATES))};
    add(Kind::Values, "ssm_a.weight", heads);
    add(Kind::Values, "ssm_dt.bias", heads);
    add(Kind::Norm, "ssm_norm.weight", output);
    add(Kind::Quantized, "attn_output.weight", hidden, output);
  }
  addWrite("hc_attn");
  const bool mixes = layout.mixes(block);
  if (!mixes && !layout.dense(block)) return sections;
  add(Kind::Values, "hc_ffn_read.weight", streams);
  add(Kind::Norm, "ffn_norm.weight", hidden);
  addWrite("hc_ffn");
  const uint64_t width = mixes ? layout.expertIntermediateSize : layout.intermediateSize;
  const std::string ffn = mixes ? "_shexp.weight" : ".weight";
  add(Kind::Quantized, "ffn_up" + ffn, width, hidden);
  add(Kind::Quantized, "ffn_down" + ffn, hidden, width);
  if (!mixes) return sections;
  const uint64_t latent = layout.sizes.latentSize;
  add(Kind::Values, "hc_moe_read.weight", streams);
  add(Kind::Norm, "ffn_pre_exp_norm.weight", hidden);
  add(Kind::Quantized, "ffn_latent_down.weight", latent, hidden);
  add(Kind::Quantized, "ffn_latent_up.weight", hidden, latent);
  add(Kind::Norm, "ffn_routed_norm.weight", latent);
  add(Kind::Router, "ffn_gate_inp.weight", layout.experts, hidden);
  add(Kind::RoutedExperts, "", layout.experts, layout.expertIntermediateSize);
  add(Kind::Values, "exp_probs_b.bias", layout.experts);
  return sections;
}

std::vector<gguf::Section> nemochonk::headSections(const NemoChonkLayout &layout) {
  using Kind = gguf::Section::Kind;
  return {{Kind::Values, "hc_head_read.weight", NemoChonkLayout::kStreams},
          {Kind::Norm, "output_norm.weight", layout.hiddenSize}};
}

GgufTargetPlan ggufTargetPlan(const NemoChonkLayout &layout) {
  return {.layerImages = layout.layers, .images = [layout](const GgufFile &file, gguf::PlanOptions options) {
            requireMetadata(file, layout);
            return gguf::planTargetImages(
                file, layout, layout.layers, options,
                [&](uint32_t block) {
                  return nemochonk::layerSections(layout, block, nemochonk::Updates::ByUpdate);
                },
                nemochonk::headSections(layout));
          }};
}

} // namespace splash::model
