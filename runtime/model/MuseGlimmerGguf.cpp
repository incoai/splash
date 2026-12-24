// Muse Glimmer's GGUF plan (MuseGlimmerLayout's ggufTargetPlan): its
// metadata checked key by key (gguf::MetadataCheck), and its images, a layer
// image a layer, then the head's and the embedding's, which the shared
// planner lays out from the tensors each holds (gguf::planTargetImages).

#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/MuseGlimmerSections.hpp"

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::model {
namespace {

// Its converter writes its header (muse-glimmer.*): the sizes, the
// attention's heads, the RMS epsilon of its norms (its post norms' no key
// states), the window and the layers that slide (a bool per layer: the
// others attend every key, without RoPE, which no key states either), the
// RoPE base, and again for its sliding layers and with the rotated
// dimensions where a GGUF states them, and the multiplier and softcap of its
// logits. Every mismatch is named at once.
void requireMetadata(const GgufFile &file, const MuseGlimmerLayout &layout) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch(MuseGlimmerLayout::ggufArchitecture);
  gguf::MetadataCheck check(file, arch);
  check.expect("context_length", layout.nativeContextTokens);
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

// A layer's image, in the order its loader reads it (MuseGlimmer.cpp): the
// norm before its attention (attn_norm); the attention as the shared
// attention's kernels read one (readQwenAttention), its queries' projection every
// query head's rows and then every head's gate rows, as the kernels of its
// geometry read them (attentionGatesAfterQueries), from two tensors (attn_q
// and attn_gate): one tensor of the image where they are of one type and two
// where its quantization gave them two, the queries' and then the gates'
// (gguf::Section::gathered), which the projection runs as segments of their
// own; its keys, its values, its q and k norms and its output projection; the
// attention's post norm (post_attention_norm); the norm before its FFN
// (ffn_norm), the FFN's gate, up and down, and the FFN's post norm
// (post_ffw_norm). `queryKeyOrder` is the order a source stores each head's
// query and key rows in: its converter stores them with their RoPE pairs
// adjacent (gguf::RowOrder::pairedHeadRows), where a checkpoint, and the
// kernels, hold them half-split. The q and k norms' weights, one an element
// of a head, are read in that order too, each with the row it scales, as a
// GGUF holds them beside the head's rows (its converter writes one value into
// every weight of a norm, the queries' scale or 1, which any order reads the
// same).
std::vector<gguf::Section> layerImage(const MuseGlimmerLayout &layout, uint32_t index,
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

// The head's image before the head itself (output.weight): the weights of 1
// of the norm its token rows pass, which no tensor holds, and the final norm
// (output_norm), its weights times the multiplier its logits take: the head
// is linear, so its logits are then the multiplied ones.
std::vector<gguf::Section> headImage(const MuseGlimmerLayout &layout) {
  using Kind = gguf::Section::Kind;
  gguf::Section finalNorm{Kind::Norm, "output_norm.weight", layout.hiddenSize};
  finalNorm.factor = layout.logitMultiplier;
  return {{Kind::Ones, "", layout.hiddenSize}, std::move(finalNorm)};
}

} // namespace

std::vector<gguf::Section> muse_glimmer::layerSections(const MuseGlimmerLayout &layout, uint32_t index,
                                                       gguf::RowOrder queryKeyOrder) {
  return layerImage(layout, index, queryKeyOrder);
}
std::vector<gguf::Section> muse_glimmer::headSections(const MuseGlimmerLayout &layout) { return headImage(layout); }

GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [layout](const GgufFile &file, gguf::PlanOptions options) {
            requireMetadata(file, layout);
            const gguf::RowOrder paired{.pairedHeadRows = layout.attentionHeadDimension};
            return gguf::planTargetImages(
                file, layout, layout.layers, options, [&](uint32_t index) { return layerImage(layout, index, paired); },
                headImage(layout));
          }};
}

} // namespace splash::model
