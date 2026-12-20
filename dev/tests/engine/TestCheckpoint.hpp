#pragma once

// Synthetic installed models: the target/, draft/ and vision/ directories of
// an MLX model of given layouts, each a safetensors shard holding every tensor
// its loader reads, all zero or hashed (SyntheticFill) but the few given data,
// which loadModel loads as it loads an installed model.

#include "TestChecks.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/QuantFormat.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/Flint.hpp"
#include "model/Gemma4.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/VisionLoader.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

struct SyntheticTensor final {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data{}; // its bytes, or none for zeros
};

// What a synthetic tensor given no data holds: zeros, a hole in the file, so
// that a large model costs no disk; or bytes hashed from its name, a float's
// sign and mantissa with a magnitude from 1/128 to 1/8 and any other dtype's
// bits as they come, so that a model's states and tokens follow its inputs.
enum class SyntheticFill { Zeros, Hashed };

// Writes `bytes` hashed bytes of `name` (SyntheticFill::Hashed) to `file`.
inline void writeHashed(std::fstream &file, const std::string &name, const std::string &dtype, uint64_t bytes) {
  // A 16- or 32-bit float takes its sign and mantissa as they come and an
  // exponent from 2^-7 to 2^-4.
  const auto [keep, set] = dtype == "BF16"  ? std::pair{0x81FF81FF81FF81FFULL, 0x3C003C003C003C00ULL}
                           : dtype == "F32" ? std::pair{0x81FFFFFF81FFFFFFULL, 0x3C0000003C000000ULL}
                                            : std::pair{~0ULL, 0ULL};
  uint64_t seed = 0xCBF29CE484222325ULL; // FNV-1a
  for (const char c : name) seed = (seed ^ uint8_t(c)) * 0x100000001B3ULL;
  std::vector<uint64_t> words(uint64_t{1} << 17);
  for (uint64_t at = 0, index = 0; at < bytes; at += words.size() * 8) {
    for (uint64_t &word : words) { // splitmix64
      uint64_t x = seed + ++index * 0x9E3779B97F4A7C15ULL;
      x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ULL;
      x = (x ^ x >> 27) * 0x94D049BB133111EBULL;
      word = ((x ^ x >> 31) & keep) | set;
    }
    file.write(reinterpret_cast<const char *>(words.data()),
               std::streamsize(std::min<uint64_t>(bytes - at, words.size() * 8)));
  }
}

// A safetensors shard of tensors whose values are `fill` but those given
// data.
inline void writeSyntheticShard(const std::filesystem::path &path, const std::vector<SyntheticTensor> &tensors,
                                SyntheticFill fill = SyntheticFill::Zeros) {
  std::string header = "{";
  uint64_t offset = 0;
  std::vector<uint64_t> offsets;
  for (const SyntheticTensor &tensor : tensors) {
    uint64_t bytes = tensor.dtype == "I64"                                                ? 8
                     : tensor.dtype == "U32" || tensor.dtype == "I32" || tensor.dtype == "F32" ? 4
                     : tensor.dtype == "U8" || tensor.dtype == "F8_E4M3" ? 1
                                                                         : 2;
    std::string shape;
    for (uint64_t dimension : tensor.shape) {
      bytes *= dimension;
      shape += (shape.empty() ? "" : ",") + std::to_string(dimension);
    }
    require(tensor.data.empty() || tensor.data.size() == bytes, "synthetic tensor data does not fill its shape");
    header += (header.size() > 1 ? ",\"" : "\"") + tensor.name + R"(":{"dtype":")" + tensor.dtype +
              R"(","shape":[)" + shape + R"(],"data_offsets":[)" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offsets.push_back(offset);
    offset += bytes;
  }
  header += "}";
  std::filesystem::create_directories(path.parent_path());
  {
    std::ofstream file(path, std::ios::binary);
    const uint64_t length = header.size();
    file.write(reinterpret_cast<const char *>(&length), sizeof length);
    file << header;
    require(bool(file), "unable to write a synthetic safetensors shard");
  }
  std::filesystem::resize_file(path, sizeof(uint64_t) + header.size() + offset);
  std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
  for (size_t index = 0; index < tensors.size(); ++index) {
    const SyntheticTensor &tensor = tensors[index];
    if (tensor.data.empty() && fill == SyntheticFill::Zeros) continue;
    file.seekp(std::streamoff(sizeof(uint64_t) + header.size() + offsets[index]));
    if (tensor.data.empty())
      writeHashed(file, tensor.name, tensor.dtype,
                  (index + 1 < tensors.size() ? offsets[index + 1] : offset) - offsets[index]);
    else
      file.write(reinterpret_cast<const char *>(tensor.data.data()), std::streamsize(tensor.data.size()));
  }
  require(bool(file), "unable to write a synthetic safetensors shard's data");
}

// The shard of tensors (writeSyntheticShard) cut at the end of its header, as
// the installer copies a checkpoint's shards before any download
// (model::SourceContents::Headers).
inline void writeSyntheticHeader(const std::filesystem::path &path, const std::vector<SyntheticTensor> &tensors) {
  writeSyntheticShard(path, tensors);
  uint64_t length = 0;
  std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(&length), sizeof length);
  std::filesystem::resize_file(path, sizeof length + length);
}

// The tensors of a DFlash2 draft of layout as its repository releases them,
// every one BF16, which model/DraftCheckpoint.cpp reads.
inline std::vector<SyntheticTensor> draftTensors(const model::DFlashDraftLayout &layout) {
  std::vector<SyntheticTensor> result;
  const auto add = [&](const std::string &name, std::vector<uint64_t> shape) {
    result.push_back({name, "BF16", std::move(shape)});
  };
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    const std::string attention = prefix + "self_attn.";
    add(prefix + "input_layernorm.weight", {hidden});
    for (const std::string convolution : {"attention_conv.", "mlp_conv."}) {
      add(prefix + convolution + "base_kernel",
          {SPLASH_DRAFT_CONVOLUTION_STAGES, SPLASH_DRAFT_CONVOLUTION_TAPS, hidden});
      add(prefix + convolution + "kernel_projection.weight", {layout.dynamicSize, hidden});
    }
    add(attention + "q_proj.weight", {layout.attentionSize, hidden});
    add(attention + "k_proj.weight", {kv, hidden});
    add(attention + "v_proj.weight", {kv, hidden});
    add(attention + "q_norm.weight", {layout.attentionHeadDimension});
    add(attention + "k_norm.weight", {layout.attentionHeadDimension});
    add(attention + "o_proj.weight", {hidden, layout.attentionSize});
    add(prefix + "post_attention_layernorm.weight", {hidden});
    add(prefix + "mlp.gate_proj.weight", {layout.intermediateSize, hidden});
    add(prefix + "mlp.up_proj.weight", {layout.intermediateSize, hidden});
    add(prefix + "mlp.down_proj.weight", {hidden, layout.intermediateSize});
  }
  add("fc.weight", {hidden, layout.targetHiddenSize()});
  add("hidden_norm.weight", {hidden});
  add("norm.weight", {hidden});
  add("candidate_selector.hidden_projection.weight", {layout.selectorRank, hidden});
  add("candidate_selector.predecessor_codebook", {layout.vocabularySize, layout.selectorRank});
  add("candidate_selector.successor_codebook", {layout.vocabularySize, layout.selectorRank});
  return result;
}

// The bits and group size of a module of an MLX target as mlx-community's
// 4-bit releases keep them: 4 bits in groups of 64, a MoE's router and
// shared-expert gate 8 bits.
inline std::pair<uint32_t, uint32_t> releaseBits(const std::string &module) {
  return module.ends_with(".gate") || module.ends_with("shared_expert_gate") ? std::pair{8u, 64u} : std::pair{4u, 64u};
}

// The tensors of an MLX target of layout as mlx-lm saves it, which
// model/SafetensorsImage.cpp reads: bf16 norms, convolution, A_log and
// dt_bias, and each quantized module's codes, scales and biases in the bits
// and group size quantization(module) gives, as MLX packs them. A Qwen
// hybrid's names are mlx-vlm's (language_model.*); Flint's mlx-lm's (model.*,
// lm_head), with its bf16 sinks and router, its leading dense layers and a
// shared expert of its slices without a gate, as mlx-community's Flint holds
// them. Its norms are stored as their multipliers, as mlx-community's
// checkpoints of both store them: the attention q and k norms, by which the
// loader tells (safetensors::normStorage), hold 1.5, nearer every family's
// mean (1.414 to 1.707) than that mean less 1.
template <class Layout, class Quantization>
std::vector<SyntheticTensor> mlxTargetTensors(const Layout &layout, Quantization quantization) {
  std::vector<SyntheticTensor> result;
  const auto bfloat16 = [&](const std::string &name, std::vector<uint64_t> shape) {
    result.push_back({name, "BF16", std::move(shape)});
  };
  const auto multipliers = [&](const std::string &name, uint64_t elements) {
    std::vector<uint8_t> data(elements * 2);
    for (uint64_t at = 0; at < elements; ++at) data[2 * at + 1] = 0x3F, data[2 * at] = 0xC0; // bf16 1.5
    result.push_back({name, "BF16", {elements}, std::move(data)});
  };
  const auto quantized = [&](const std::string &module, uint64_t rows, uint64_t columns, uint64_t experts = 1) {
    const auto [bits, group] = quantization(module);
    const auto shape = [&](uint64_t last) {
      return experts > 1 ? std::vector<uint64_t>{experts, rows, last} : std::vector<uint64_t>{rows, last};
    };
    result.push_back({module + ".weight", "U32", shape(columns * bits / 32)});
    bfloat16(module + ".scales", shape(columns / group));
    bfloat16(module + ".biases", shape(columns / group));
  };
  constexpr bool flint = std::is_same_v<Layout, model::FlintLayout>;
  const std::string language = flint ? "model." : "language_model.model.";
  const uint64_t hidden = layout.hiddenSize;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::string prefix = language + "layers." + std::to_string(layer) + ".";
    bfloat16(prefix + "input_layernorm.weight", {hidden});
    if (layout.isFullAttentionLayer(layer)) {
      const std::string attention = prefix + "self_attn.";
      const uint64_t kv = uint64_t{layout.attentionKvHeads} * layout.attentionHeadDimension;
      quantized(attention + "q_proj", (layout.attentionGate ? 2ull : 1ull) * layout.attentionWidth, hidden);
      quantized(attention + "k_proj", kv, hidden);
      quantized(attention + "v_proj", kv, hidden);
      multipliers(attention + "q_norm.weight", layout.attentionHeadDimension);
      multipliers(attention + "k_norm.weight", layout.attentionHeadDimension);
      quantized(attention + "o_proj", hidden, layout.attentionWidth);
      if (flint) bfloat16(attention + "softmax_offset", {layout.attentionQueryHeads});
    } else {
      const std::string gdn = prefix + "linear_attn.";
      quantized(gdn + "in_proj_qkv", layout.convolutionDimension, hidden);
      quantized(gdn + "in_proj_z", layout.attentionWidth, hidden);
      quantized(gdn + "in_proj_b", layout.gdnValueHeads, hidden);
      quantized(gdn + "in_proj_a", layout.gdnValueHeads, hidden);
      bfloat16(gdn + "conv1d.weight", {layout.convolutionDimension, model::kGdnConvolutionTaps, 1});
      bfloat16(gdn + "A_log", {layout.gdnValueHeads});
      bfloat16(gdn + "dt_bias", {layout.gdnValueHeads});
      bfloat16(gdn + "norm.weight", {layout.gdnHeadDimension});
      quantized(gdn + "out_proj", hidden, layout.attentionWidth);
    }
    bfloat16(prefix + "post_attention_layernorm.weight", {hidden});
    const std::string mlp = prefix + "mlp.";
    const auto ffn = [&](const std::string &projections, uint64_t width, uint64_t experts) {
      quantized(projections + "gate_proj", width, hidden, experts);
      quantized(projections + "up_proj", width, hidden, experts);
      quantized(projections + "down_proj", hidden, width, experts);
    };
    if (layout.isMoeLayer(layer)) {
      if (flint) bfloat16(mlp + "gate.weight", {layout.experts, hidden});
      else quantized(mlp + "gate", layout.experts, hidden);
      ffn(mlp + "switch_mlp.", layout.expertIntermediateSize, layout.experts);
      ffn(mlp + "shared_expert.", uint64_t{layout.sharedExpertSlices} * layout.expertIntermediateSize, 1);
      if (layout.sharedExpertGate) quantized(mlp + "shared_expert_gate", 1, hidden);
    } else {
      ffn(mlp, layout.intermediateSize, 1);
    }
  }
  bfloat16(language + "norm.weight", {hidden});
  quantized(flint ? "lm_head" : "language_model.lm_head", layout.vocabularySize, hidden);
  quantized(language + "embed_tokens", layout.vocabularySize, hidden);
  return result;
}

// A gemma4 target small enough to write: 3 layers, layer 2 full; sliding 2 q
// heads over 1 KV head of 64, full 2 over 1 of 128 (K = V), 16 of its 64
// RoPE pairs rotated; 4 experts of 64, 2 a token; a dense FFN of 128.
inline model::Gemma4Layout smallGemma4() {
  model::Gemma4Layout g;
  g.nativeContextTokens = 4096;
  g.layers = 3;
  g.hiddenSize = 256;
  g.vocabularySize = 256;
  g.attentionQueryHeads = 2;
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = 64;
  g.attentionWidth = 128;
  g.packedFullWidth = 256;
  g.rotaryPairs = 32;
  g.slidingWindow = 128;
  g.slidingLayers = 0b011;
  g.fullAttentionQueryHeads = 2;
  g.fullAttentionKvHeads = 1;
  g.fullAttentionHeadDimension = 128;
  g.fullAttentionRotaryPairs = 64;
  g.fullAttentionRotatedPairs = 16;
  g.intermediateSize = 128;
  g.experts = 4;
  g.expertsPerToken = 2;
  g.expertIntermediateSize = 64;
  return g;
}

// Expert e's value of a synthetic Gemma 4 checkpoint's router.per_expert_scale
// (exact in bf16 for every expert of 128), and each layer's layer_scalar.
inline constexpr float gemma4ExpertScale(uint32_t expert) { return 0.5F + 0.25F * float(expert); }
inline constexpr float kGemma4LayerScalar = 0.5F;

// The tensors of an MLX Gemma 4 of geometry g as mlx-vlm saves it
// (language_model.model.*), which Gemma4Target.cpp's safetensors plan reads:
// bf16 norms, router scale, per-expert scale (gemma4ExpertScale) and layer
// scalar, a bf16 router, and each quantized module's codes, scales and biases
// in the bits and group size quantization(module) gives; a full layer without
// v_proj (K = V) and no lm_head (the head is the token table). Beside them,
// tensors the plan must leave unread: a vision tower's, embed_vision's and an
// MTP drafter's (language_model.mtp.*).
template <class Quantization>
std::vector<SyntheticTensor> gemma4MlxTensors(const model::QwenTargetDimensions &g, Quantization quantization) {
  std::vector<SyntheticTensor> result;
  const auto bfloat16 = [&](const std::string &name, std::vector<uint64_t> shape, std::vector<float> values = {}) {
    std::vector<uint8_t> data;
    for (const float value : values) {
      const uint16_t bits = uint16_t(std::bit_cast<uint32_t>(value) >> 16);
      data.insert(data.end(), {uint8_t(bits), uint8_t(bits >> 8)});
    }
    result.push_back({name, "BF16", std::move(shape), std::move(data)});
  };
  const auto quantized = [&](const std::string &module, uint64_t rows, uint64_t columns, uint64_t experts = 1) {
    const auto [bits, group] = quantization(module);
    const auto shape = [&](uint64_t last) {
      return experts > 1 ? std::vector<uint64_t>{experts, rows, last} : std::vector<uint64_t>{rows, last};
    };
    result.push_back({module + ".weight", "U32", shape(columns * bits / 32)});
    bfloat16(module + ".scales", shape(columns / group));
    bfloat16(module + ".biases", shape(columns / group));
  };
  const std::string language = "language_model.model.";
  const uint64_t hidden = g.hiddenSize;
  std::vector<float> expertScales;
  for (uint32_t expert = 0; expert < g.experts; ++expert) expertScales.push_back(gemma4ExpertScale(expert));
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const std::string p = language + "layers." + std::to_string(layer) + ".";
    const auto a = g.attentionGeometry(layer);
    bfloat16(p + "input_layernorm.weight", {hidden});
    quantized(p + "self_attn.q_proj", a.queryWidth(), hidden);
    quantized(p + "self_attn.k_proj", a.kvWidth(), hidden);
    if (!a.sharedKv) quantized(p + "self_attn.v_proj", a.kvWidth(), hidden);
    bfloat16(p + "self_attn.q_norm.weight", {a.headDimension});
    bfloat16(p + "self_attn.k_norm.weight", {a.headDimension});
    quantized(p + "self_attn.o_proj", hidden, a.queryWidth());
    for (const char *norm : {"post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm_1",
                             "pre_feedforward_layernorm_2", "post_feedforward_layernorm_2",
                             "post_feedforward_layernorm"})
      bfloat16(p + norm + ".weight", {hidden});
    quantized(p + "mlp.gate_proj", g.intermediateSize, hidden);
    quantized(p + "mlp.up_proj", g.intermediateSize, hidden);
    quantized(p + "mlp.down_proj", hidden, g.intermediateSize);
    bfloat16(p + "router.scale", {hidden});
    bfloat16(p + "router.proj.weight", {g.experts, hidden});
    bfloat16(p + "router.per_expert_scale", {g.experts}, expertScales);
    quantized(p + "experts.switch_glu.gate_proj", g.expertIntermediateSize, hidden, g.experts);
    quantized(p + "experts.switch_glu.up_proj", g.expertIntermediateSize, hidden, g.experts);
    quantized(p + "experts.switch_glu.down_proj", hidden, g.expertIntermediateSize, g.experts);
    bfloat16(p + "layer_scalar", {1}, {kGemma4LayerScalar});
  }
  bfloat16(language + "norm.weight", {hidden});
  quantized(language + "embed_tokens", g.vocabularySize, hidden);
  bfloat16("vision_tower.vision_model.embeddings.position_embedding.weight", {4, 64});
  bfloat16("embed_vision.embedding_projection.weight", {hidden, 64});
  bfloat16("language_model.mtp.model.norm.weight", {64});
  bfloat16("language_model.mtp.model.layers.0.layer_scalar", {1});
  return result;
}

// How a checkpoint stores NVFP4 and FP8 modules (model/SafetensorsImage.cpp,
// floatQuantized): as Model Optimizer does, NVFP4's .weight beside the F32
// tensor scale weight_scale_2 and FP8 with one F32 weight_scale, or as
// compressed-tensors does, NVFP4's .weight_packed beside the F32
// weight_global_scale [1] (1 / g) and FP8 with a BF16 weight_scale per row;
// or as transformers' fine-grained FP8 does (Qwen's FP8 releases), every
// quantized module FP8 with a BF16 weight_scale_inv per 128 x 128 block.
enum class FloatCheckpoint { ModelOptimizer, CompressedTensors, FineGrainedFp8 };

// The tensors of a target of layout in NVFP4 and FP8, as `checkpoint` saves
// them, which model/SafetensorsImage.cpp reads by transformers names: bf16
// norms (each stored 1 below the weight the norm multiplies by: 0, but the
// attention q and k norms 0.5, by which the loader tells the storage,
// nearer the hybrids' 0.49 than their 1.49), convolution
// [channels, 1, taps], GDN alpha and beta, router, shared-expert gate and
// token table, each routed expert a module of its own, and each quantized
// module in the format format(module) gives, its codes and E4M3 scales beside
// its tensor scales; a compressed-tensors global scale is 1, as its
// reciprocal is g.
template <class Layout, class Format>
std::vector<SyntheticTensor> floatTargetTensors(const Layout &layout, Format format, FloatCheckpoint checkpoint) {
  std::vector<SyntheticTensor> result;
  const auto bfloat16 = [&](const std::string &name, std::vector<uint64_t> shape) {
    result.push_back({name, "BF16", std::move(shape)});
  };
  const bool compressed = checkpoint == FloatCheckpoint::CompressedTensors;
  const auto quantized = [&](const std::string &module, uint64_t rows, uint64_t columns) {
    if (checkpoint == FloatCheckpoint::FineGrainedFp8) {
      result.push_back({module + ".weight", "F8_E4M3", {rows, columns}});
      result.push_back({module + ".weight_scale_inv", "BF16", {(rows + 127) / 128, columns / 128}});
    } else if (format(module) == GGUF_FMT_NVFP4) {
      result.push_back({module + (compressed ? ".weight_packed" : ".weight"), "U8", {rows, columns / 2}});
      result.push_back({module + ".weight_scale", "F8_E4M3", {rows, columns / 16}});
      if (compressed)
        result.push_back({module + ".weight_global_scale", "F32", {1}, {0x00, 0x00, 0x80, 0x3F}});
      else
        result.push_back({module + ".weight_scale_2", "F32", {}});
    } else {
      result.push_back({module + ".weight", "F8_E4M3", {rows, columns}});
      if (compressed)
        result.push_back({module + ".weight_scale", "BF16", {rows, 1}});
      else
        result.push_back({module + ".weight_scale", "F32", {}});
    }
  };
  const uint64_t hidden = layout.hiddenSize;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".";
    bfloat16(prefix + "input_layernorm.weight", {hidden});
    if (layout.isFullAttentionLayer(layer)) {
      const std::string attention = prefix + "self_attn.";
      const uint64_t kv = uint64_t{layout.attentionKvHeads} * layout.attentionHeadDimension;
      quantized(attention + "q_proj", 2ull * layout.attentionWidth, hidden);
      quantized(attention + "k_proj", kv, hidden);
      quantized(attention + "v_proj", kv, hidden);
      for (const char *norm : {"q_norm.weight", "k_norm.weight"}) {
        std::vector<uint8_t> half;
        for (uint32_t at = 0; at < layout.attentionHeadDimension; ++at) half.insert(half.end(), {0x00, 0x3F});
        result.push_back({attention + norm, "BF16", {layout.attentionHeadDimension}, std::move(half)});
      }
      quantized(attention + "o_proj", hidden, layout.attentionWidth);
    } else {
      const std::string gdn = prefix + "linear_attn.";
      quantized(gdn + "in_proj_qkv", layout.convolutionDimension, hidden);
      quantized(gdn + "in_proj_z", layout.attentionWidth, hidden);
      bfloat16(gdn + "in_proj_b.weight", {layout.gdnValueHeads, hidden});
      bfloat16(gdn + "in_proj_a.weight", {layout.gdnValueHeads, hidden});
      bfloat16(gdn + "conv1d.weight", {layout.convolutionDimension, 1, model::kGdnConvolutionTaps});
      bfloat16(gdn + "A_log", {layout.gdnValueHeads});
      bfloat16(gdn + "dt_bias", {layout.gdnValueHeads});
      bfloat16(gdn + "norm.weight", {layout.gdnHeadDimension});
      quantized(gdn + "out_proj", hidden, layout.attentionWidth);
    }
    bfloat16(prefix + "post_attention_layernorm.weight", {hidden});
    const std::string mlp = prefix + "mlp.";
    const auto ffn = [&](const std::string &projections, uint64_t width) {
      quantized(projections + "gate_proj", width, hidden);
      quantized(projections + "up_proj", width, hidden);
      quantized(projections + "down_proj", hidden, width);
    };
    if (layout.ffnKind == model::QwenFfnKind::SparseMoe) {
      bfloat16(mlp + "gate.weight", {layout.experts, hidden});
      for (uint32_t expert = 0; expert < layout.experts; ++expert)
        ffn(mlp + "experts." + std::to_string(expert) + ".", layout.expertIntermediateSize);
      ffn(mlp + "shared_expert.", layout.expertIntermediateSize);
      bfloat16(mlp + "shared_expert_gate.weight", {1, hidden});
    } else {
      ffn(mlp, layout.intermediateSize);
    }
  }
  bfloat16("model.language_model.norm.weight", {hidden});
  quantized("lm_head", layout.vocabularySize, hidden);
  bfloat16("model.language_model.embed_tokens.weight", {layout.vocabularySize, hidden});
  return result;
}

// The MLX vision tower's tensors of layout, as model/VisionLoader.cpp reads
// them: the patch embedding over two frames of RGB patches, the position
// table, then each block's and the merger's norms and projections.
inline std::vector<SyntheticTensor> visionTensors(const ops::VisionLayout &layout) {
  std::vector<SyntheticTensor> result;
  const auto add = [&](const std::string &name, std::vector<uint64_t> shape) {
    result.push_back({"vision_tower." + name, "BF16", std::move(shape)});
  };
  const auto affine = [&](const std::string &name, uint64_t rows, uint64_t columns) {
    add(name + ".weight", {rows, columns});
    add(name + ".bias", {rows});
  };
  const auto norm = [&](const std::string &name) {
    add(name + ".weight", {layout.hiddenSize});
    add(name + ".bias", {layout.hiddenSize});
  };
  add("patch_embed.proj.weight", {layout.hiddenSize, 2, layout.patchSize, layout.patchSize, 3});
  add("patch_embed.proj.bias", {layout.hiddenSize});
  add("pos_embed.weight", {uint64_t{layout.positionGridSide} * layout.positionGridSide, layout.hiddenSize});
  for (uint32_t block = 0; block < layout.depth; ++block) {
    const std::string at = "blocks." + std::to_string(block) + ".";
    norm(at + "norm1");
    affine(at + "attn.qkv", 3ull * layout.hiddenSize, layout.hiddenSize);
    affine(at + "attn.proj", layout.hiddenSize, layout.hiddenSize);
    norm(at + "norm2");
    affine(at + "mlp.linear_fc1", layout.intermediateSize, layout.hiddenSize);
    affine(at + "mlp.linear_fc2", layout.hiddenSize, layout.intermediateSize);
  }
  norm("merger.norm");
  affine("merger.linear_fc1", layout.mergedHiddenSize, layout.mergedHiddenSize);
  affine("merger.linear_fc2", layout.outputHiddenSize, layout.mergedHiddenSize);
  return result;
}

// The bytes of each role's images.
struct SyntheticAccounting final {
  uint64_t targetBytes = 0;
  uint64_t draftBytes = 0;
  uint64_t visionBytes = 0;
};

// Writes the target/ and draft/ checkpoints of an installed MLX model of these
// layouts under root, which weight planning reads before any image loads
// (model::streamableWeights): the target in the bits of mlx-community's 4-bit
// releases (releaseBits), and the DFlash2 draft, their values `fill`.
template <class Layout>
void writeSyntheticCheckpoints(const std::filesystem::path &root, const Layout &target,
                               const model::DFlashDraftLayout &draft, SyntheticFill fill = SyntheticFill::Zeros) {
  writeSyntheticShard(root / "target" / "model.safetensors", mlxTargetTensors(target, releaseBits), fill);
  writeSyntheticShard(root / "draft" / "model.safetensors", draftTensors(draft), fill);
}

// Writes an installed MLX model of these layouts under root: its checkpoints
// (writeSyntheticCheckpoints) and vision tower, their values `fill`. Returns
// the bytes of the images it loads into.
template <class Layout>
SyntheticAccounting writeSyntheticModel(const std::filesystem::path &root, const Layout &target,
                                        const model::DFlashDraftLayout &draft, const ops::VisionLayout &vision,
                                        SyntheticFill fill = SyntheticFill::Zeros) {
  writeSyntheticCheckpoints(root, target, draft, fill);
  writeSyntheticShard(root / "vision" / "model.safetensors", visionTensors(vision), fill);
  uint64_t targetBytes = 0;
  for (const model::gguf::Image &image :
       [&] {
         const model::SafetensorsCheckpoint checkpoint(root / "target");
         return model::safetensors::planImages(checkpoint, target, model::safetensors::normStorage(checkpoint, target));
       }())
    targetBytes += image.bytes;
  return {targetBytes, model::draftImageBytes(root / "draft", draft), model::VisionLoader(root / "vision", model::VisionSource::Safetensors, vision).image().bytes};
}

} // namespace splash::test
