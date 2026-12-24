// Hy4-flash's GGUF plans: its target's (Hy4Layout's ggufTargetPlan), its
// metadata checked key by key (gguf::MetadataCheck) and its images, a layer
// image per trunk layer, then the head's and the embedding's, which the
// shared planner lays out from the tensors each holds
// (gguf::planTargetImages); its MTP block's (planHy4MtpImages) and its DFly2
// draft's (planHy4DflyImages), each image of the sections it lists
// (gguf::planSectionImages); and what they and the Engram tables take before
// the model loads (addGgufParts).

#include "model/Hy4Gguf.hpp"

#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/ModelSizing.hpp"

#include <bit>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::model {
namespace {

using Kind = gguf::Section::Kind;

// Its experts' routing, as its GGUF's expert_gating_func states it: a
// sigmoid of each expert's score, 2.
constexpr uint64_t kSigmoidGating = 2;

// Its GGUF's header: the shared sizes, a value per block (the trunk's layers
// and the MTP block, which block_count counts whether or not
// nextn_predict_layers names it) of its head counts, sliding layers and
// SwiGLU clamp, the indexer's layers, the Engram layers (ple.layers), the
// absorbed MLA's ranks and widths, the indexer's, the experts' and their
// latent's, the hyper-connections' and the Engram's sizes, and its own
// epsilons and RoPE bases. No RoPE scaling. Every mismatch is named at once.
void requireMetadata(const GgufFile &file, const QwenTargetDimensions &g) {
  const Hy4Dimensions &d = g.hy4;
  const std::string arch(Hy4Layout::ggufArchitecture);
  const GgufMetadata &metadata = file.metadata();
  gguf::MetadataCheck check(file, arch);
  const uint32_t blocks = g.layers + d.nextnLayers;
  const auto perLayer = [&](uint32_t count, const auto &expected) {
    return [&g, count, expected](std::span<const double> values) {
      if (values.size() != count) return false;
      for (uint32_t layer = 0; layer < g.layers; ++layer)
        if (values[layer] != expected(layer)) return false;
      return true;
    };
  };
  check.expect("block_count", blocks);
  check.expect("embedding_length", g.hiddenSize);
  check.expect("attention.head_count_kv", g.attentionKvHeads);
  // A GGUF that states the rotated dimensions states the target's.
  if (2 * g.rotaryPairs != g.attentionHeadDimension || metadata.unsignedValue(arch + ".rope.dimension_count"))
    check.expect("rope.dimension_count", 2ull * g.rotaryPairs);
  check.expectFloat("rope.freq_base", g.rotaryTheta);
  if (const auto scaling = metadata.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    check.mismatch("rope.scaling.type " + *scaling + " (expected none)");
  check.expectArray("attention.head_count", perLayer(blocks, [&](uint32_t layer) { return d.attentionHeads[layer]; }));
  check.expectArray("attention.sliding_window_pattern",
                    perLayer(blocks, [&](uint32_t layer) { return g.slidingLayers >> layer & 1; }));
  check.expectArray("attention.indexer.types",
                    perLayer(g.layers, [&](uint32_t layer) { return d.indexerLayers >> layer & 1; }));
  check.expectArray("swiglu_clamp_exp", perLayer(blocks, [&](uint32_t) { return d.swigluLimit; }));
  check.expectArray("ple.layers", [&](std::span<const double> ids) {
    if (ids.size() != static_cast<size_t>(std::popcount(d.engramLayers))) return false;
    size_t i = 0;
    for (uint32_t layer = 0; layer < g.layers; ++layer)
      if ((d.engramLayers >> layer & 1) && ids[i++] != layer) return false;
    return true;
  });
  if (d.nextnLayers) check.expect("nextn_predict_layers", d.nextnLayers);
  check.expect("attention.key_length", g.attentionHeadDimension);
  check.expect("attention.value_length", d.kvRank);
  check.expect("attention.key_length_mla", d.qkHeadDimension);
  check.expect("attention.value_length_mla", d.valueHeadDimension);
  check.expect("attention.q_lora_rank", d.queryRank);
  check.expect("attention.kv_lora_rank", d.kvRank);
  check.expect("attention.sliding_window", g.slidingWindow);
  check.expect("attention.indexer.head_count", d.indexerHeads);
  check.expect("attention.indexer.key_length", d.indexerHeadDimension);
  check.expect("attention.indexer.top_k", d.indexerTopK);
  check.expect("attention.indexer.kpool", d.indexerPool);
  check.expect("attention.indexer.kpool_select_tail", 1);
  check.expect("feed_forward_length", g.intermediateSize);
  check.expect("leading_dense_block_count", g.leadingDenseLayers);
  check.expect("expert_count", g.experts);
  check.expect("expert_used_count", g.expertsPerToken);
  check.expect("expert_feed_forward_length", g.expertIntermediateSize);
  check.expect("expert_latent_length", d.expertLatentSize);
  check.expect("expert_shared_count", g.sharedExpertSlices);
  check.expect("expert_gating_func", kSigmoidGating);
  check.expect("expert_weights_norm", 1);
  check.expect("hyper_connection.count", d.hcStreams);
  check.expect("ple.ngram_size", d.engramNgram);
  check.expect("ple.heads_per_ngram", d.engramHeads);
  check.expect("embedding_length_per_layer_input", d.engramHeadDimension);
  check.expect("engram.pad_token_id", d.engramPadToken);
  check.expectFloat("attention.layer_norm_rms_epsilon", d.normEpsilon);
  check.expectFloat("rope.freq_base_swa", d.slidingRopeTheta);
  check.expectFloat("expert_weights_scale", g.expertRoutedScale);
  check.expectFloat("hyper_connection.epsilon", d.hcEpsilon);
  check.expectFloat("hyper_connection.magnitude", d.hcMagnitude);
  check.finish();
}

// A hyper-connection mix's sections: its mixes as F32 rows of any type (the
// mixes AngelSlim's SPARK-4Bit-Fast stores as NVFP4), its scales and base.
void addMix(std::vector<gguf::Section> &sections, const std::string &stem, uint64_t width, uint64_t mixes,
            uint64_t scales) {
  sections.push_back({Kind::FloatRows, stem + "_fn.weight", mixes, width});
  sections.push_back({Kind::Norm, stem + "_scale.weight", scales});
  sections.push_back({Kind::Norm, stem + "_base.weight", mixes});
}

// The gated absorbed MLA with sinks of a block of `heads` query heads
// (prefix p), as the trunk's layers, the MTP block and DFly2's layers hold
// it: its per-head k and v matrices as BF16 rows.
void addAttention(std::vector<gguf::Section> &sections, const QwenTargetDimensions &g, const std::string &p,
                  uint64_t heads) {
  const Hy4Dimensions &d = g.hy4;
  const uint64_t hidden = g.hiddenSize, headOutput = heads * d.valueHeadDimension;
  sections.push_back({Kind::Norm, p + "attn_norm.weight", hidden});
  sections.push_back({Kind::Quantized, p + "attn_q_a.weight", d.queryRank, hidden});
  sections.push_back({Kind::Norm, p + "attn_q_a_norm.weight", d.queryRank});
  sections.push_back({Kind::Quantized, p + "attn_q_b.weight", heads * d.qkHeadDimension, d.queryRank});
  sections.push_back({Kind::Quantized, p + "attn_kv_a_mqa.weight", g.attentionHeadDimension, hidden});
  sections.push_back({Kind::Norm, p + "attn_kv_a_norm.weight", d.kvRank});
  sections.push_back(
      {Kind::Bfloat16Rows, p + "attn_k_b.weight", heads * d.kvRank, d.qkHeadDimension - 2 * g.rotaryPairs});
  sections.push_back({Kind::Bfloat16Rows, p + "attn_v_b.weight", heads * d.valueHeadDimension, d.kvRank});
  sections.push_back({Kind::Quantized, p + "attn_gate.weight", headOutput, hidden});
  sections.push_back({Kind::Quantized, p + "attn_output.weight", hidden, headOutput});
  sections.push_back({Kind::Norm, p + "attn_sinks.weight", heads});
  sections.push_back({Kind::Norm, p + "post_attention_norm.weight", hidden});
}

// A block's sections, in the order its loader reads them
// (model/Hy4Target.cpp readLayer): an Engram layer's Engram, the MTP
// block's input fusion or a trunk layer's attention mix, the attention, an
// indexer layer's or the MTP block's indexer (its projections run in fp32 as
// stored, as a router does), a trunk layer's FFN mix, and the FFN: a MoE's
// latent projections, router, bias, routed experts and shared expert, or
// the leading dense layer's. The MTP block's routed experts, BF16 in
// AngelSlim's IQ2_AH (6.75 GB), load as Q8_0 rows (3.59 GB; Kind::DraftExperts):
// they only draft, so they move acceptance, never the target's outputs, and
// at the prose probe its draft accepts as many tokens a cycle (2.44) as BF16.
std::vector<gguf::Section> layerSections(const QwenTargetDimensions &g, uint32_t index) {
  const Hy4Dimensions &d = g.hy4;
  const std::string p = "blk." + std::to_string(index) + ".";
  const uint64_t hidden = g.hiddenSize, streams = d.hcStreams;
  const bool mtp = index == g.layers;
  std::vector<gguf::Section> sections;
  const auto add = [&](Kind kind, const std::string &name, uint64_t rows, uint64_t columns = 0) {
    sections.push_back({kind, p + name, rows, columns});
  };
  if (d.engramLayers >> index & 1) {
    add(Kind::Quantized, "engram_kv.weight", (streams + 1) * hidden, d.engramColumns() * d.engramHeadDimension);
    add(Kind::FloatRows, "engram_kv_b.weight", streams + 1, hidden);
    add(Kind::FloatRows, "engram_gate.weight", streams, hidden);
    add(Kind::FloatRows, "engram_lookup_norm.weight", d.engramColumns(), d.engramHeadDimension);
    add(Kind::Norm, "engram_pre_gamma.weight", hidden);
    add(Kind::FloatRows, "engram_hc_scale.weight", streams, hidden);
  }
  if (mtp) {
    add(Kind::Norm, "nextn.enorm.weight", hidden);
    add(Kind::Norm, "nextn.hnorm.weight", hidden);
    add(Kind::Quantized, "nextn.eh_proj.weight", hidden, 2 * hidden);
    add(Kind::Norm, "nextn.shared_head_norm.weight", hidden);
  } else {
    addMix(sections, p + "hc_attn", streams * hidden, 2 * streams, 2);
  }
  addAttention(sections, g, p, d.attentionHeads[index]);
  if (mtp || (d.indexerLayers >> index & 1)) {
    const uint64_t width = d.indexerHeadDimension;
    add(Kind::Router, "indexer.attn_q_b.weight", d.indexerHeads * width, d.queryRank);
    add(Kind::Router, "indexer.attn_k.weight", width, hidden);
    add(Kind::Norm, "indexer.k_norm.weight", width);
    add(Kind::Router, "indexer.proj.weight", d.indexerHeads, hidden);
    add(Kind::Router, "indexer_compressor_value.weight", width, width);
    add(Kind::Router, "indexer_compressor_gate.weight", width, width);
    add(Kind::FloatRows, "indexer_compressor_ape.weight", d.indexerPool, width);
    add(Kind::Norm, "indexer_compressor_norm.weight", width);
  }
  if (!mtp) addMix(sections, p + "hc_ffn", streams * hidden, 2 * streams, 2);
  add(Kind::Norm, "ffn_norm.weight", hidden);
  if (g.isMoeLayer(index)) {
    add(Kind::Quantized, "ffn_routed_down.weight", d.expertLatentSize, hidden);
    add(Kind::Quantized, "ffn_routed_up.weight", hidden, d.expertLatentSize);
    add(Kind::Router, "ffn_gate_inp.weight", g.experts, hidden);
    add(Kind::Norm, "exp_probs_b.bias", g.experts);
    sections.push_back({.kind = mtp ? Kind::DraftExperts : Kind::RoutedExperts,
                        .name = p,
                        .rows = g.experts,
                        .columns = g.expertIntermediateSize,
                        .inputs = d.expertLatentSize});
    add(Kind::Quantized, "ffn_gate_shexp.weight", g.expertIntermediateSize, hidden);
    add(Kind::Quantized, "ffn_up_shexp.weight", g.expertIntermediateSize, hidden);
    add(Kind::Quantized, "ffn_down_shexp.weight", hidden, g.expertIntermediateSize);
  } else {
    add(Kind::Quantized, "ffn_gate.weight", g.intermediateSize, hidden);
    add(Kind::Quantized, "ffn_up.weight", g.intermediateSize, hidden);
    add(Kind::Quantized, "ffn_down.weight", hidden, g.intermediateSize);
  }
  add(Kind::Norm, "post_ffw_norm.weight", hidden);
  return sections;
}

// The head's sections before output.weight: its streams' mix and the final
// norm.
std::vector<gguf::Section> headSections(const QwenTargetDimensions &g) {
  std::vector<gguf::Section> sections;
  addMix(sections, "output_hc", uint64_t{g.hy4.hcStreams} * g.hiddenSize, g.hy4.hcStreams, 1);
  sections.push_back({Kind::Norm, "output_norm.weight", g.hiddenSize});
  return sections;
}

} // namespace

GgufTargetPlan ggufTargetPlan(const Hy4Layout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = layout.leadingDenseLayers,
          .images = [layout](const GgufFile &file, gguf::PlanOptions options) {
            requireMetadata(file, layout);
            if (file.rotation()) throw GgufError("rotated weights are supported for dense targets only");
            // The Engram tables, which only stream through their store
            // (hy4EngramTable), are no image's.
            static_cast<void>(hy4EngramTable(file, layout.hy4));
            return gguf::planTargetImages(
                file, layout, layout.layers, options, [&](uint32_t index) { return layerSections(layout, index); },
                headSections(layout), {"per_layer_token_embd.weight"});
          }};
}

std::vector<gguf::Image> planHy4MtpImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                          gguf::PlanOptions options) {
  requireMetadata(file, geometry);
  if (file.rotation()) throw GgufError("rotated weights are supported for dense targets only");
  QwenTargetDimensions g = geometry;
  g.hy4.attentionHeads[g.layers] = hy4MtpHeads(file, g);
  return gguf::planSectionImages(file, g, options, "Hy4 MTP",
                                 {{"mtp.bin", g.layers, 1, layerSections(g, g.layers)},
                                  {"head.bin", g.layers, 2, {{Kind::Quantized, "output.weight", g.vocabularySize,
                                                              g.hiddenSize}}},
                                  {"embedding.bin", g.vocabularySize, g.hiddenSize,
                                   {{Kind::Embedding, "token_embd.weight"}}}});
}

Hy4DflyVariant hy4DflyVariant(const GgufFile &file) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch(Hy4DflyLayout::ggufArchitecture);
  Hy4DflyVariant v;
  v.sampleFromAnchor = metadata.unsignedValue(arch + ".sample_from_anchor").value_or(0) != 0;
  v.fusionSlots = static_cast<uint32_t>(metadata.unsignedValue(arch + ".fusion_slots").value_or(1));
  v.correctionRank = static_cast<uint32_t>(metadata.unsignedValue(arch + ".logit_correction_rank").value_or(0));
  v.confidenceWithCorrection = metadata.unsignedValue(arch + ".confidence_with_correction").value_or(0) != 0;
  const uint64_t block = metadata.unsignedValue(arch + ".block_size").value_or(0);
  // A drafter that samples its first draft from its anchor's slot verifies a
  // block of its anchor and HY4_DFLY_BLOCK - 1 drafts from as many slots; the
  // others run the trained block whichever they record (recordedBlock).
  if (v.sampleFromAnchor ? block != HY4_DFLY_BLOCK : !Hy4DflyLayout::recordedBlock(block))
    throw GgufError("Hy4 DFly GGUF block_size does not match the drafter this build serves");
  v.blockSlots = v.sampleFromAnchor ? HY4_DFLY_BLOCK - 1 : HY4_DFLY_BLOCK;
  if (!v.fusionSlots || v.fusionSlots > HY4_DFLY_FUSION_SLOTS)
    throw GgufError("Hy4 DFly GGUF fusion_slots is not 1 to " + std::to_string(HY4_DFLY_FUSION_SLOTS));
  if (v.correctionRank > HY4_DFLY_MOST_RANK || v.correctionRank % 4)
    throw GgufError("Hy4 DFly GGUF logit_correction_rank is not a multiple of 4 up to " +
                    std::to_string(HY4_DFLY_MOST_RANK));
  if (v.confidenceWithCorrection && !v.correctionRank)
    throw GgufError("a Hy4 DFly confidence head with the correction needs a logit correction");
  return v;
}

std::vector<gguf::Image> planHy4DflyImages(const GgufFile &file, const QwenTargetDimensions &g,
                                           gguf::PlanOptions options) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch(Hy4DflyLayout::ggufArchitecture);
  if (metadata.architecture() != arch)
    throw GgufError("GGUF architecture is " + metadata.architecture() + ", but a Hy4 DFly draft's is " + arch);
  if (metadata.unsignedValue(arch + ".block_count") != Hy4DflyLayout::layers ||
      metadata.unsignedValue(arch + ".attention.head_count") != Hy4DflyLayout::heads ||
      metadata.unsignedValue(arch + ".mask_token_id") != Hy4DflyLayout::maskToken ||
      metadata.unsignedValue(arch + ".target_index_topk") != g.hy4.indexerTopK)
    throw GgufError("Hy4 DFly GGUF metadata does not match the drafter this build serves");
  const Hy4DflyVariant v = hy4DflyVariant(file);
  const auto targets = file.numericArray(arch + ".target_kv_layers");
  bool same = targets && targets->size() == Hy4DflyLayout::layers;
  for (uint32_t i = 0; same && i < Hy4DflyLayout::layers; ++i)
    same = (*targets)[i] == Hy4DflyLayout::targetLayers[i] &&
           (g.hy4.indexerLayers >> Hy4DflyLayout::targetLayers[i] & 1);
  if (!same)
    throw GgufError("the Hy4 DFly draft's target layers are not the target's sparse layers it was built for");
  const GgufTensor *gate = file.find("blk.0.ffn_gate.weight");
  if (!gate) throw GgufError("GGUF tensors required for Hy4 DFly: blk.0.ffn_gate.weight");
  const GgufTensor *correction = file.find("dfly.correction_gate.weight");
  if (!correction) throw GgufError("GGUF tensors required for Hy4 DFly: dfly.correction_gate.weight");
  const uint64_t hidden = g.hiddenSize, intermediate = gate->rows(), correctionWidth = correction->rows();
  std::vector<gguf::SectionImage> images;
  for (uint32_t index = 0; index < Hy4DflyLayout::layers; ++index) {
    const std::string p = "blk." + std::to_string(index) + ".";
    std::vector<gguf::Section> sections;
    addAttention(sections, g, p, Hy4DflyLayout::heads);
    sections.push_back({Kind::Norm, p + "ffn_norm.weight", hidden});
    sections.push_back({Kind::Quantized, p + "ffn_gate.weight", intermediate, hidden});
    sections.push_back({Kind::Quantized, p + "ffn_up.weight", intermediate, hidden});
    sections.push_back({Kind::Quantized, p + "ffn_down.weight", hidden, intermediate});
    images.push_back({"dfly-layer-" + std::to_string(index) + ".bin", index, 1, std::move(sections)});
  }
  // The hidden correction maps back to the hidden width, the logit
  // correction to its rank and on to the vocabulary, scaled per draft.
  const uint64_t correctionOut = v.correctionRank ? v.correctionRank : hidden;
  std::vector<gguf::Section> head{{Kind::Norm, "dfly.fusion_enorm.weight", hidden},
                                  {Kind::Norm, "dfly.fusion_hnorm.weight", hidden},
                                  {Kind::Quantized, "dfly.fusion_eh_proj.weight", hidden, 2 * hidden},
                                  {Kind::Norm, "dfly.fusion_gate.weight", v.fusionSlots * hidden},
                                  {Kind::Norm, "dfly.correction_hidden_norm.weight", hidden},
                                  {Kind::Norm, "dfly.correction_embed_norm.weight", hidden},
                                  {Kind::Quantized, "dfly.correction_gate.weight", correctionWidth, 2 * hidden},
                                  {Kind::Quantized, "dfly.correction_up.weight", correctionWidth, 2 * hidden},
                                  {Kind::Quantized, "dfly.correction_down.weight", correctionOut, correctionWidth}};
  if (v.correctionRank) {
    head.push_back({Kind::Bfloat16Rows, "dfly.correction_out.weight", g.vocabularySize, v.correctionRank});
    head.push_back({Kind::Norm, "dfly.correction_scale.weight", HY4_DFLY_BLOCK - 1});
  }
  head.push_back({Kind::Norm, "dfly.final_norm.weight", hidden});
  images.push_back({"dfly-head.bin", Hy4DflyLayout::layers, 2, std::move(head)});
  // The confidence head, in the embedding's place (the drafter borrows the
  // target's embedding).
  images.push_back({"dfly-confidence.bin",
                    Hy4DflyLayout::layers + 1,
                    2,
                    {{Kind::Norm, "dfly.confidence.weight", hidden + (v.confidenceWithCorrection ? v.correctionRank : 0)},
                     {Kind::Norm, "dfly.confidence_bias.weight", 1}}});
  return gguf::planSectionImages(file, g, options, "Hy4 DFly", images);
}

void addGgufParts(StreamableWeights &weights, const std::filesystem::path &root, const GgufFile &target,
                  const Hy4Layout &layout, gguf::PlanOptions streams) {
  if (streams.streamTable) weights.loadedBytes += hy4EngramHashBytes(layout);
  weights.tableStreamsOnly = true;
  const SparseRowTable table = hy4EngramTable(target, layout.hy4).table;
  if (streams.streamTable) {
    weights.tableBytes = table.rows * table.rowBytes;
    weights.tableRowBytes = table.rowBytes;
    sizeTableStores(weights, table.rowBytes, streamedTableRows(layout));
  } else {
    weights.loadedBytes += table.rows * table.rowBytes;
  }
  const gguf::PlanOptions options = readingValues({.weights = streams.weights});
  if (layout.hy4.mtpEnabled) {
    std::optional<OpenGguf> source;
    if (layout.hy4.mtpExternal) source.emplace(findTargetGgufs(root / Hy4MtpSource::directory));
    const auto images = planHy4MtpImages(source ? source->file() : target, Hy4MtpSource::layout(layout), options);
    // Loaded only where the routed experts load with their layers
    // (Hy4MtpSource::loads): among those.
    (streams.streamExperts ? weights.expertBytes : weights.loadedBytes) +=
        gguf::loadedBytes(images.front()) + residentExpertSlotsBytes(layout.experts);
  }
  if (layout.hy4.dflyEnabled) {
    const OpenGguf dfly(std::vector<std::filesystem::path>{root / Hy4DflyLayout::directory / Hy4DflyLayout::fileName});
    for (const gguf::Image &image : planHy4DflyImages(dfly.file(), layout, options))
      weights.loadedBytes += gguf::loadedBytes(image);
  }
}

} // namespace splash::model
