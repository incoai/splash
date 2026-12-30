#pragma once

// GGUFs of small Muse Glimmer targets, as the model's converter writes them.

#include "GgufFixtures.hpp"
#include "model/MuseGlimmer.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace gguf_fixtures {

// Four layers, the last of full attention without RoPE; heads and window are the family's, as its kernels are compiled
// for them.
inline model::MuseGlimmerLayout museGlimmerLayout(uint32_t hidden, uint32_t vocabulary, uint32_t intermediate) {
  model::MuseGlimmerLayout layout;
  layout.layers = 4;
  layout.hiddenSize = hidden;
  layout.vocabularySize = vocabulary;
  // The family's draft subset lies past a small vocabulary.
  layout.draftVocabulary = {};
  layout.draftVocabularyMisses = 0;
  layout.slidingLayers = 0b0111;
  layout.unrotatedLayers = 0b1000;
  layout.maskToken = vocabulary - 3;
  layout.stopTokens = {vocabulary - 2, vocabulary - 1};
  layout.intermediateSize = intermediate;
  return layout;
}

// The header's tensor table, in the converter's order.
inline std::vector<Tensor> museGlimmerTable(const model::MuseGlimmerLayout &layout, const TensorTypes &types) {
  std::vector<Tensor> tensors;
  const auto add = [&](std::string name, std::vector<uint64_t> dims) {
    tensors.push_back({name, std::move(dims), typeOf(types, name), {}});
  };
  const uint64_t hidden = layout.hiddenSize, head = layout.attentionHeadDimension;
  const uint64_t kvRows = layout.attentionKvHeads * head;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    add(p + "attn_norm.weight", {hidden});
    add(p + "attn_q.weight", {hidden, layout.attentionWidth});
    add(p + "attn_k.weight", {hidden, kvRows});
    add(p + "attn_v.weight", {hidden, kvRows});
    add(p + "attn_gate.weight", {hidden, layout.attentionWidth});
    add(p + "attn_q_norm.weight", {head});
    add(p + "attn_k_norm.weight", {head});
    add(p + "attn_output.weight", {layout.attentionWidth, hidden});
    add(p + "post_attention_norm.weight", {hidden});
    add(p + "ffn_norm.weight", {hidden});
    add(p + "ffn_gate.weight", {hidden, layout.intermediateSize});
    add(p + "ffn_up.weight", {hidden, layout.intermediateSize});
    add(p + "ffn_down.weight", {layout.intermediateSize, hidden});
    add(p + "post_ffw_norm.weight", {hidden});
  }
  add("output_norm.weight", {hidden});
  add("output.weight", {hidden, layout.vocabularySize});
  add("token_embd.weight", {hidden, layout.vocabularySize});
  return tensors;
}

inline std::vector<Tensor> museGlimmerTensors(const model::MuseGlimmerLayout &layout, const TensorTypes &types) {
  std::vector<Tensor> tensors = museGlimmerTable(layout, types);
  for (Tensor &tensor : tensors) {
    const model::GgmlTypeTraits &traits = *model::ggmlTypeTraits(tensor.type);
    uint64_t elements = 1;
    for (uint64_t dim : tensor.dims) elements *= dim;
    tensor.data.resize(elements / traits.blockElements * traits.blockBytes);
  }
  return tensors;
}

// Random values whose block scales are held to [2^-7, 2^-6), so that a forward stays finite.
inline std::vector<Tensor> museGlimmerRandomTensors(const model::MuseGlimmerLayout &layout, const TensorTypes &types,
                                                    uint32_t seed) {
  std::vector<Tensor> tensors = museGlimmerTable(layout, types);
  randomize(tensors, seed);
  for (Tensor &tensor : tensors) {
    const uint32_t scales = tensor.type == kQ8_0 ? 1 : tensor.type == kQ4_K ? 2 : 0;
    if (!scales) continue;
    const uint32_t blockBytes = model::ggmlTypeTraits(tensor.type)->blockBytes;
    for (size_t at = 0; at < tensor.data.size(); at += blockBytes)
      for (uint32_t field = 0; field < scales; ++field) {
        uint16_t half = 0;
        std::memcpy(&half, tensor.data.data() + at + 2 * field, sizeof half);
        half = uint16_t((half & 0x83FF) | 0x2000);
        std::memcpy(tensor.data.data() + at + 2 * field, &half, sizeof half);
      }
  }
  return tensors;
}

// Q8_0, and Q4_K for the tensors the plan reorders.
inline TensorTypes museGlimmerTypes() {
  TensorTypes types;
  for (const char *name : {"attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight",
                           "ffn_down.weight", "output.weight", "token_embd.weight"})
    types[name] = kQ8_0;
  for (const char *name : {"attn_q.weight", "attn_gate.weight", "attn_k.weight"}) types[name] = kQ4_K;
  return types;
}

inline std::vector<test_gguf::Key> museGlimmerMetadata(const model::MuseGlimmerLayout &layout) {
  const std::string arch(model::MuseGlimmerLayout::ggufArchitecture);
  std::vector<test_gguf::Key> keys{test_gguf::stringKey("general.architecture", arch)};
  const auto key = [&](const char *name, uint32_t value) {
    keys.push_back(test_gguf::uint32Key(arch + "." + name, value));
  };
  const auto real = [&](const char *name, float value) {
    keys.push_back(test_gguf::float32Key(arch + "." + name, value));
  };
  key("block_count", layout.layers);
  key("context_length", layout.nativeContextTokens);
  key("embedding_length", layout.hiddenSize);
  key("feed_forward_length", layout.intermediateSize);
  key("vocab_size", layout.vocabularySize);
  key("attention.head_count", layout.attentionQueryHeads);
  key("attention.head_count_kv", layout.attentionKvHeads);
  key("attention.key_length", layout.attentionHeadDimension);
  key("attention.value_length", layout.attentionHeadDimension);
  real("attention.layer_norm_rms_epsilon", float(layout.rmsEpsilon));
  key("attention.sliding_window", layout.slidingWindow);
  std::vector<bool> sliding;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) sliding.push_back(layout.slidingLayers >> layer & 1);
  keys.push_back(test_gguf::boolArrayKey(arch + ".attention.sliding_window_pattern", sliding));
  key("rope.dimension_count", 2 * layout.rotaryPairs);
  real("rope.freq_base", layout.rotaryTheta);
  real("rope.freq_base_swa", layout.rotaryTheta);
  real("logit_scale", float(layout.logitMultiplier));
  real("final_logit_softcapping", layout.logitSoftcap);
  return keys;
}

inline void writeMuseGlimmerGguf(const std::filesystem::path &path, const std::vector<Tensor> &tensors,
                                 const model::MuseGlimmerLayout &layout) {
  splash::test::writeFile(path, test_gguf::file(museGlimmerMetadata(layout), tensors));
}

} // namespace gguf_fixtures
