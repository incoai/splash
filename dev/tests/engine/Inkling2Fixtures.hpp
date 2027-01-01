#pragma once

// GGUFs of small Inkling-2-Mini targets, of seeded values in a checkpoint's sizes.

#include "GgufFixtures.hpp"
#include "model/Inkling2Loop.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gguf_fixtures {

// A checkpoint's magnitudes keep the forward in the range the engine's half tiles hold.
inline float projectionScale(uint64_t inputs) { return 1.0f / std::sqrt(float(inputs)); }
// A layer moves its rows a little, as a trained model's does, so that rounding differences do not grow.
inline float outputFactor(const std::string &name) {
  return name.find("attn_output.") != std::string::npos || name.find("ffn_down_exps.") != std::string::npos ? 0.25f
                                                                                                          : 1.0f;
}
inline float loadFloat(const std::vector<uint8_t> &bytes, uint64_t i) {
  float value;
  std::memcpy(&value, bytes.data() + i * 4, 4);
  return value;
}
inline void storeFloat(std::vector<uint8_t> &bytes, uint64_t i, float value) {
  std::memcpy(bytes.data() + i * 4, &value, 4);
}
inline void storeBf16(std::vector<uint8_t> &bytes, uint64_t i, float value) {
  const uint16_t bits = splash::test::floatToBf16(value);
  std::memcpy(bytes.data() + i * 2, &bits, 2);
}
inline void scaleBlocks(Tensor &tensor, uint64_t inputs, std::mt19937 &rng) {
  std::uniform_real_distribution<float> spread(0.75f, 1.25f);
  const bool q8 = tensor.type == kQ8_0;
  // Q8_0: codes up to 127 (typical 73); Q5_K: 6-bit scales and mins by 5-bit codes (typical 32 x 16).
  const uint64_t blockBytes = q8 ? 34 : 176;
  const float code = q8 ? 73.0f : 512.0f;
  if (!q8 && tensor.type != kQ5_K) throw std::logic_error("the Inkling fixture scales Q8_0 and Q5_K blocks");
  for (uint64_t at = 0; at < tensor.data.size(); at += blockBytes)
    for (uint64_t field = 0; field < (q8 ? 1u : 2u); ++field) {
      const uint16_t d = gguf_reference::f2h(spread(rng) * projectionScale(inputs) * outputFactor(tensor.name) / code);
      std::memcpy(tensor.data.data() + at + 2 * field, &d, 2);
    }
}
// A gate's scores stay near 0.5, where its bias ranks them, and a tap's sum about its row's.
inline float inkling2FloatScale(const Tensor &tensor) {
  const std::string &name = tensor.name;
  if (name.ends_with("ffn_gate_inp.weight")) return 0.1f * projectionScale(tensor.dims[0]);
  if (name.find("_ctrl_") != std::string::npos) return projectionScale(tensor.dims[0]);
  if (name.ends_with("_conv.weight")) return 0.25f;
  // A row's attention spreads over its keys, not to one that rounding picks.
  if (name.ends_with("attn_q_clip.weight") || name.ends_with("attn_rel_bias.weight")) return 0.1f;
  return 1.0f;
}
inline uint32_t layerOf(const std::string &name) { return uint32_t(std::stoul(name.substr(4))); }

// The tensors in the converter's order and types, each of its own seed from seed + 1.
inline std::vector<Tensor> inkling2Tensors(const model::Inkling2LoopLayout &g, uint32_t seed) {
  std::vector<Tensor> tensors;
  const auto add = [&](const std::string &name, std::vector<uint64_t> dims, uint32_t type = model::ggml::kF32) {
    tensors.push_back({name, std::move(dims), type, {}});
  };
  const uint64_t hidden = g.hiddenSize, heads = g.attentionQueryHeads, kv = g.kvWidth(), taps = g.convolutionTaps;
  const uint64_t experts = g.experts, width = g.expertIntermediateSize;
  for (uint32_t layer = 0; layer < g.weightLayers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    if (const uint32_t queries = g.mixerQueries(layer))
      add(p + "attn_res_query.weight", queries == 1 ? std::vector<uint64_t>{hidden} : std::vector<uint64_t>{hidden, 3});
    if (g.slides(layer)) {
      add(p + "attn_norm.weight", {hidden});
    } else {
      for (const char *input : {"q", "k", "v"}) add(p + "attn_" + input + "_inp_norm.weight", {hidden});
      add(p + "attn_k_conv_proj.weight", {hidden, g.convolutionTapsWidth()}, model::ggml::kBF16);
      add(p + "attn_v_conv_proj.weight", {hidden, g.convolutionTapsWidth()}, model::ggml::kBF16);
    }
    add(p + "attn_q.weight", {hidden, g.attentionWidth}, kQ8_0);
    add(p + "attn_gate.weight", {hidden, g.attentionWidth}, kQ8_0);
    add(p + "attn_rel.weight", {hidden, g.relativeWidth()}, kQ8_0);
    add(p + "attn_k.weight", {hidden, kv}, kQ8_0);
    add(p + "attn_v.weight", {hidden, kv}, kQ8_0);
    add(p + "attn_output.weight", {g.attentionWidth, hidden}, kQ8_0);
    add(p + "attn_sink_proj.weight", {hidden, heads}, model::ggml::kBF16);
    add(p + "attn_q_clip.weight", {g.attentionHeadDimension, heads});
    add(p + "attn_rel_clip.weight", {g.relativeRank, heads});
    add(p + "attn_rel_bias.weight", {g.relativeRank, g.relativeExtent});
    add(p + "attn_k_conv.weight", {taps, kv});
    add(p + "attn_v_conv.weight", {taps, kv});
    add(p + "attn_post_conv.weight", {taps, hidden});
    add(p + "ffn_post_conv.weight", {taps, hidden});
    add(p + "ffn_norm.weight", {hidden});
    add(p + "ffn_res_query.weight", {hidden});
    add(p + "ffn_gate_inp.weight", {hidden, experts});
    add(p + "exp_probs_b.bias", {experts});
    if (layer + g.blockResidualPeriod >= g.weightLayers) {
      add(p + "ffn_gate_up_exps.weight", {hidden, 2 * width, experts}, kQ5_K);
      add(p + "ffn_down_exps.weight", {width, hidden, experts}, kQ8_0);
    } else {
      add(p + "ffn_gate_up_exps.weight", {hidden, 2 * width, experts}, model::ggml::kNVFP4);
      add(p + "ffn_gate_up_exps.scale", {experts});
      add(p + "ffn_down_exps.weight", {width, hidden, experts}, model::ggml::kNVFP4);
      add(p + "ffn_down_exps.scale", {experts});
    }
    if (layer < g.loopFirstLayer || layer >= g.loopEndLayer) continue;
    for (const char *input : {"q", "k", "v", "ffn"}) {
      const std::string stem = p + "loop_" + input + "_ctrl_";
      add(stem + "down.weight", {2 * hidden, g.loopGateRank});
      add(stem + "forget.weight", {g.loopGateRank, hidden});
      add(stem + "gain.weight", {g.loopGateRank, hidden});
    }
    add(p + "loop_msg_query.weight", {hidden, 4});
  }
  add("output.weight", {hidden, g.vocabularySize}, kQ8_0);
  add("output_norm.weight", {hidden});
  add("output_res_query.weight", {hidden});
  add("token_embd.weight", {hidden, g.vocabularySize}, kQ8_0);
  add("token_embd_norm.weight", {hidden});
  // A projection's size over the root mean square of its random blocks' values.
  std::map<std::string, std::vector<float>> expertScales;
  for (Tensor &tensor : tensors) {
    uint64_t rows = 1;
    for (size_t i = 1; i < tensor.dims.size(); ++i) rows *= tensor.dims[i];
    const uint64_t inputs = tensor.dims[0];
    std::mt19937 rng(++seed);
    if (tensor.type == model::ggml::kNVFP4) {
      tensor.data = blockNvfp4Fixture(uint32_t(rows), uint32_t(inputs), seed);
      const std::vector<float> values = gguf_reference::blockNvfp4Values(tensor.data);
      const uint64_t expertValues = values.size() / tensor.dims.back();
      std::vector<float> &scales = expertScales[tensor.name.substr(0, tensor.name.size() - 7)];
      for (uint64_t expert = 0; expert < tensor.dims.back(); ++expert) {
        double squares = 0.0;
        for (uint64_t i = 0; i < expertValues; ++i) {
          const double value = values[expert * expertValues + i];
          squares += value * value;
        }
        scales.push_back(projectionScale(inputs) * outputFactor(tensor.name) /
                         float(std::sqrt(squares / double(expertValues))));
      }
    } else if (tensor.type == model::ggml::kBF16) {
      tensor.data.resize(inputs * rows * 2);
      const std::vector<uint8_t> values = floatValues(inputs * rows, seed);
      for (uint64_t i = 0; i < inputs * rows; ++i)
        storeBf16(tensor.data, i, loadFloat(values, i) * projectionScale(inputs));
    } else if (tensor.type != model::ggml::kF32) {
      tensor.data = fixture(Fmt(gguf_format_of(tensor.type)), uint32_t(rows), uint32_t(inputs), seed);
      scaleBlocks(tensor, inputs, rng);
    } else {
      tensor.data = floatValues(inputs * rows, seed);
      if (tensor.name.ends_with(".scale")) {
        // The expert tensor comes before its scale.
        const std::vector<float> &scales = expertScales.at(tensor.name.substr(0, tensor.name.size() - 6));
        for (uint64_t i = 0; i < inputs * rows; ++i) storeFloat(tensor.data, i, scales[i]);
      } else if (tensor.name.ends_with("exp_probs_b.bias")) {
        // The bias sets experts apart past what their small scores move, so that rounding cannot change a top 8.
        for (uint64_t e = 0; e < inputs; ++e)
          storeFloat(tensor.data, e, 0.1f * float((e * 7 + layerOf(tensor.name)) % inputs) - 0.05f * float(inputs));
      } else {
        const float scale = inkling2FloatScale(tensor);
        for (uint64_t i = 0; i < inputs * rows; ++i) storeFloat(tensor.data, i, loadFloat(tensor.data, i) * scale);
      }
    }
  }
  return tensors;
}

// The converter's keys; `unsloth` states counts and sliding layers per layer application and the loop by its bounds.
inline std::vector<test_gguf::Key> inkling2Metadata(const model::Inkling2LoopLayout &g, bool unsloth = false) {
  const std::string arch = unsloth ? "inkling2" : std::string(model::Inkling2LoopLayout::ggufArchitecture);
  const uint32_t layers = unsloth ? g.layers : g.weightLayers;
  std::vector<test_gguf::Key> keys{test_gguf::stringKey("general.architecture", arch)};
  const auto key = [&](const char *name, uint32_t value) {
    keys.push_back(test_gguf::uint32Key(arch + "." + name, value));
  };
  const auto real = [&](const char *name, float value) {
    keys.push_back(test_gguf::float32Key(arch + "." + name, value));
  };
  key("block_count", layers);
  key("context_length", g.modelContextTokens);
  key("embedding_length", g.hiddenSize);
  key("vocab_size", g.vocabularySize);
  key("vocab_size_unpadded", g.vocabularyTokens);
  keys.push_back(test_gguf::int32ArrayKey(arch + ".attention.head_count",
                                          std::vector<int32_t>(layers, int32_t(g.attentionQueryHeads))));
  keys.push_back(test_gguf::int32ArrayKey(arch + ".attention.head_count_kv",
                                          std::vector<int32_t>(layers, int32_t(g.attentionKvHeads))));
  for (const char *name : {"attention.key_length", "attention.value_length", "attention.key_length_swa",
                           "attention.value_length_swa"})
    key(name, g.attentionHeadDimension);
  key("rope.dimension_count", 0);
  real("attention.layer_norm_rms_epsilon", 1e-6F);
  key("attention.sliding_window", g.slidingWindow);
  std::vector<bool> sliding;
  for (uint32_t layer = 0; layer < layers; ++layer)
    sliding.push_back(unsloth ? !g.schedule().full(layer) : g.slides(layer));
  keys.push_back(test_gguf::boolArrayKey(arch + ".attention.sliding_window_pattern", sliding));
  key("attention.relative_length", g.relativeRank);
  key("attention.relative_extent", g.relativeExtent);
  real("attention.relative_clip", g.relativeClip);
  real("attention.qk_clip", g.queryClip);
  key("attention.log_scale_floor", g.logScalingFloor);
  real("attention.log_scale_alpha", g.logScalingAlpha);
  key("shortconv.l_cache", g.convolutionTaps);
  key("attn_res.block_size", g.blockResidualPeriod);
  key(unsloth ? "loop.core_start" : "loop.start", g.loopFirstLayer);
  key(unsloth ? "loop.core_end" : "loop.end", g.loopEndLayer);
  key(unsloth ? "num_loops" : "loop.count", g.loopPasses);
  key("loop.gate_rank", g.loopGateRank);
  if (!unsloth) keys.push_back(test_gguf::boolKey(arch + ".loop.varying", false));
  real("activation.situ_beta", g.expertGateSoftcap);
  real("activation.situ_linear_beta", g.expertUpSoftcap);
  real("final_logit_softcapping", g.logitSoftcap);
  key("expert_count", g.experts);
  key("expert_used_count", g.expertsPerToken);
  key("expert_feed_forward_length", g.expertIntermediateSize);
  key("feed_forward_length", g.expertIntermediateSize);
  real("expert_weights_scale", g.expertRoutedScale);
  return keys;
}

// Every kind of layer the model runs, in the engine's compiled shapes; 768 and 320 inputs take the model's two NVFP4
// forms, and the draft's mask token is the last row.
inline model::Inkling2LoopLayout inkling2EngineLayout() {
  model::Inkling2LoopLayout g;
  g.weightLayers = 12;
  g.loopFirstLayer = 3;
  g.loopEndLayer = 9;
  g.loopPasses = 3;
  g.blockResidualPeriod = 3;
  g.slidingWeightLayers = 0x6DB;
  g.layers = g.schedule().applications();
  g.hiddenSize = 768;
  g.vocabularySize = 320;
  g.vocabularyTokens = 314;
  g.maskToken = 313;
  g.slidingLayers = g.schedule().slidingApplications();
  g.unrotatedLayers = (uint64_t{1} << g.layers) - 1;
  g.experts = 16;
  g.expertsPerToken = 8;
  g.expertIntermediateSize = 320;
  return g;
}

// Unsloth's own layout: gates named by the input they gate, and the loop's message queries in two tensors.
inline std::vector<Tensor> unslothInkling2Tensors(const model::Inkling2LoopLayout &g, std::vector<Tensor> tensors) {
  const uint64_t hidden = g.hiddenSize, rowBytes = hidden * sizeof(float);
  const uint64_t loopLayers = g.loopEndLayer - g.loopFirstLayer;
  Tensor queries{"loop_res_query.weight", {hidden, 2 * loopLayers}, model::ggml::kF32, {}};
  Tensor kvQueries{"loop_kv_res_query.weight", {hidden, 2 * loopLayers}, model::ggml::kF32, {}};
  std::vector<Tensor> unsloth;
  for (Tensor &tensor : tensors) {
    if (tensor.name.ends_with(".loop_msg_query.weight")) {
      // Rows q, k, v, FFN.
      const auto row = [&](uint64_t r) { return tensor.data.begin() + int64_t(r * rowBytes); };
      queries.data.insert(queries.data.end(), row(0), row(1));
      queries.data.insert(queries.data.end(), row(3), row(4));
      kvQueries.data.insert(kvQueries.data.end(), row(1), row(3));
      continue;
    }
    for (const auto &[converter, own] :
         {std::pair{"loop_q_ctrl_", "loop_attn_"}, std::pair{"loop_k_ctrl_", "loop_k_"},
          std::pair{"loop_v_ctrl_", "loop_v_"}, std::pair{"loop_ffn_ctrl_", "loop_mlp_"}})
      if (const size_t at = tensor.name.find(converter); at != std::string::npos)
        tensor.name.replace(at, std::string_view(converter).size(), own);
    unsloth.push_back(std::move(tensor));
  }
  unsloth.push_back(std::move(queries));
  unsloth.push_back(std::move(kvQueries));
  return unsloth;
}

inline void writeInkling2Gguf(const std::filesystem::path &path, const model::Inkling2LoopLayout &g, uint32_t seed) {
  splash::test::writeFile(path, test_gguf::file(inkling2Metadata(g), inkling2Tensors(g, seed)));
}

} // namespace gguf_fixtures
