#pragma once

// Safetensors checkpoints of small Muse Glimmer targets, and GGUFs of the same values in the converter's layout.

#include "MuseGlimmerFixtures.hpp"
#include "TestCheckpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gguf_fixtures {

using splash::test::SyntheticTensor;

// BF16, Model Optimizer's NVFP4, packed INT4 (fractional_q4), or MLX 4-bit in groups of 64 by mlx-vlm's names.
enum class MuseGlimmerForm { Bf16, Nvfp4, Int4, Mlx };
inline const char *weightsName(MuseGlimmerForm weights) {
  constexpr const char *names[] = {"BF16", "NVFP4", "INT4", "MLX"};
  return names[int(weights)];
}
// The forms museGlimmerConverted takes.
constexpr MuseGlimmerForm kMuseGlimmerForms[] = {MuseGlimmerForm::Bf16, MuseGlimmerForm::Nvfp4,
                                                      MuseGlimmerForm::Int4};

// The tensors without values, by the release's names, MLX's by mlx-vlm's; layer norms hold w of 1 + w, and one vision
// tensor stands for the tower.
inline std::vector<SyntheticTensor> museGlimmerCheckpoint(const model::MuseGlimmerLayout &layout,
                                                          MuseGlimmerForm weights) {
  std::vector<SyntheticTensor> tensors;
  const auto add = [&](std::string name, std::string dtype, std::vector<uint64_t> shape) {
    tensors.push_back({std::move(name), std::move(dtype), std::move(shape)});
  };
  const auto module = [&](const std::string &name, uint64_t rows, uint64_t columns, bool activations = false) {
    switch (weights) {
    case MuseGlimmerForm::Bf16: return add(name + ".weight", "BF16", {rows, columns});
    case MuseGlimmerForm::Nvfp4:
      add(name + ".weight", "U8", {rows, columns / 2});
      add(name + ".weight_scale", "F8_E4M3", {rows, columns / 16});
      add(name + ".weight_scale_2", "F32", {});
      if (activations) add(name + ".input_scale", "F32", {});
      return;
    case MuseGlimmerForm::Int4:
      add(name + ".weight_packed", "U8", {rows, columns / 2});
      add(name + ".weight_scale", "F16", {rows, columns / 256});
      add(name + ".weight_offset", "F16", {rows, columns / 256});
      return;
    case MuseGlimmerForm::Mlx:
      add(name + ".weight", "U32", {rows, columns / 8});
      add(name + ".scales", "BF16", {rows, columns / 64});
      add(name + ".biases", "BF16", {rows, columns / 64});
      return;
    }
  };
  const bool mlx = weights == MuseGlimmerForm::Mlx;
  const uint64_t hidden = layout.hiddenSize, kvRows = uint64_t{layout.attentionKvHeads} * layout.attentionHeadDimension;
  const std::string prefix = mlx ? "language_model.model." : "model.language_model.";
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::string p = prefix + "layers." + std::to_string(layer) + ".";
    add(p + "input_layernorm.weight", "BF16", {hidden});
    module(p + "self_attn.q_proj", layout.attentionWidth, hidden);
    module(p + "self_attn.k_proj", kvRows, hidden);
    module(p + "self_attn.v_proj", kvRows, hidden);
    module(p + "self_attn.gate_proj", layout.attentionWidth, hidden);
    module(p + "self_attn.o_proj", hidden, layout.attentionWidth);
    add(p + "post_attention_layernorm.weight", "BF16", {hidden});
    add(p + "pre_feedforward_layernorm.weight", "BF16", {hidden});
    module(p + "mlp.gate_proj", layout.intermediateSize, hidden, true);
    module(p + "mlp.up_proj", layout.intermediateSize, hidden, true);
    module(p + "mlp.down_proj", hidden, layout.intermediateSize, true);
    add(p + "post_feedforward_layernorm.weight", "BF16", {hidden});
  }
  add(prefix + "norm.weight", "BF16", {hidden});
  module(mlx ? "language_model.lm_head" : "lm_head", layout.vocabularySize, hidden);
  module(prefix + "embed_tokens", layout.vocabularySize, hidden);
  add(mlx ? "vision_projection.weight" : "model.vision_projection.weight", "BF16", {hidden, 64});
  return tensors;
}

// An affine head at the root with the language trunk still under language_model.model.
inline std::vector<SyntheticTensor> rootHead(std::vector<SyntheticTensor> tensors) {
  for (SyntheticTensor &tensor : tensors)
    if (tensor.name.starts_with("language_model.lm_head.")) tensor.name = tensor.name.substr(15);
  return tensors;
}

// The tensors under transformers' names in place of mlx-vlm's.
inline std::vector<SyntheticTensor> transformersNamed(std::vector<SyntheticTensor> tensors) {
  for (SyntheticTensor &tensor : tensors)
    if (tensor.name.starts_with("language_model.model."))
      tensor.name = "model.language_model." + tensor.name.substr(21);
  return rootHead(std::move(tensors));
}

// MLX affine groups of 128, with scales, biases and norms as F16.
inline std::vector<SyntheticTensor> museGlimmerMlx128(const model::MuseGlimmerLayout &layout) {
  auto tensors = transformersNamed(museGlimmerCheckpoint(layout, MuseGlimmerForm::Mlx));
  std::erase_if(tensors, [](const auto &tensor) { return tensor.name.starts_with("vision_"); });
  for (SyntheticTensor &tensor : tensors) {
    if (tensor.dtype == "BF16") tensor.dtype = "F16";
    if (tensor.name.ends_with(".scales") || tensor.name.ends_with(".biases")) tensor.shape.back() /= 2;
  }
  return tensors;
}

inline const std::vector<uint8_t> &checkpointBytes(const std::vector<SyntheticTensor> &tensors,
                                                   const std::string &name) {
  for (const SyntheticTensor &tensor : tensors)
    if (tensor.name == name) return tensor.data;
  throw std::invalid_argument("the checkpoint has no " + name);
}

// Values of a real checkpoint's magnitudes, so that a forward stays finite.
inline void seedCheckpoint(std::vector<SyntheticTensor> &tensors, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> scales(0x38, 0x67);
  std::uniform_real_distribution<float> amax(1.0f, 8.0f);
  for (SyntheticTensor &tensor : tensors) {
    uint64_t elements = 1;
    for (const uint64_t dimension : tensor.shape) elements *= dimension;
    if (tensor.dtype == "BF16") {
      const bool norm = tensor.shape.size() == 1, finalNorm = tensor.name.ends_with("language_model.norm.weight");
      std::normal_distribution<float> value(finalNorm ? 1.0f : 0.0f,
                                            norm ? 0.25f : 1.0f / std::sqrt(float(tensor.shape.back())));
      tensor.data.resize(2 * elements);
      for (uint64_t i = 0; i < elements; ++i) {
        const uint16_t bits = gguf_reference::f2bf(value(rng));
        std::memcpy(tensor.data.data() + 2 * i, &bits, 2);
      }
    } else if (tensor.dtype == "F32") {
      const float g = amax(rng) / 2688.0f;
      tensor.data.resize(4);
      std::memcpy(tensor.data.data(), &g, 4);
    } else if (tensor.dtype == "F16") {
      const bool offset = tensor.name.ends_with(".weight_offset");
      std::uniform_real_distribution<float> value(offset ? -12.0f : 0.001f, offset ? -3.0f : 0.004f);
      tensor.data.resize(2 * elements);
      for (uint64_t i = 0; i < elements; ++i) {
        const uint16_t bits = gguf_reference::f2h(value(rng));
        std::memcpy(tensor.data.data() + 2 * i, &bits, 2);
      }
    } else {
      // Codes (U8, or MLX's U32 words) and E4M3 scales.
      tensor.data.resize(elements * (tensor.dtype == "U32" ? 4 : 1));
      for (uint8_t &byte : tensor.data) byte = uint8_t(tensor.dtype == "F8_E4M3" ? scales(rng) : rng());
    }
  }
}

// The block_q4_K the converter writes of a fractional_q4 group: d = s, every scale 1 and min m, and dmin the F16
// nearest -s o / m, of the least m from 1 to 63 whose dmin m is nearest -s o.
inline std::vector<uint8_t> fractionalQ4K(const uint8_t *codes, uint16_t scale, uint16_t offset) {
  const double minimum = -double(gguf_reference::h2f(scale)) * gguf_reference::h2f(offset);
  uint8_t m = 1;
  uint16_t dmin = 0;
  double nearest = INFINITY;
  for (uint8_t candidate = 1; candidate < 64; ++candidate) {
    const __fp16 rounded = static_cast<__fp16>(minimum / candidate);
    uint16_t value = 0;
    std::memcpy(&value, &rounded, 2);
    const double error = std::fabs(double(gguf_reference::h2f(value)) * candidate - minimum);
    if (error < nearest) nearest = error, dmin = value, m = candidate;
  }
  std::vector<uint8_t> block(144, 0);
  std::memcpy(block.data(), &scale, 2);
  std::memcpy(block.data() + 2, &dmin, 2);
  uint8_t *scales = block.data() + 4;
  for (int j = 0; j < 8; ++j) {
    const uint8_t ls = 1, lm = m;
    if (j < 4) {
      scales[j] = ls;
      scales[j + 4] = lm;
    } else {
      scales[j + 4] = uint8_t((ls & 0xF) | (lm & 0xF) << 4);
      scales[j - 4] |= uint8_t((ls >> 4) << 6);
      scales[j] |= uint8_t((lm >> 4) << 6);
    }
  }
  const auto code = [&](int e) { return uint8_t(codes[e / 2] >> 4 * (e % 2) & 15); };
  for (int e = 0; e < 256; ++e) block[16 + 32 * (e / 64) + e % 32] |= uint8_t(code(e) << 4 * (e % 64 / 32));
  return block;
}

// The converter's layout: norms as F32 1 + w (the final norm's w), each head's RoPE pairs adjacent in queries and keys,
// and the queries' gate a tensor of its own.
inline std::vector<Tensor> museGlimmerConverted(const model::MuseGlimmerLayout &layout,
                                                const std::vector<SyntheticTensor> &checkpoint,
                                                MuseGlimmerForm weights) {
  const bool nvfp4 = weights == MuseGlimmerForm::Nvfp4, int4 = weights == MuseGlimmerForm::Int4;
  const std::string prefix = "model.language_model.";
  // Each GGUF role's checkpoint module.
  const std::map<std::string, std::string> names{
      {"attn_norm.weight", "input_layernorm.weight"},
      {"attn_q.weight", "self_attn.q_proj"},
      {"attn_k.weight", "self_attn.k_proj"},
      {"attn_v.weight", "self_attn.v_proj"},
      {"attn_gate.weight", "self_attn.gate_proj"},
      {"attn_output.weight", "self_attn.o_proj"},
      {"post_attention_norm.weight", "post_attention_layernorm.weight"},
      {"ffn_norm.weight", "pre_feedforward_layernorm.weight"},
      {"ffn_gate.weight", "mlp.gate_proj"},
      {"ffn_up.weight", "mlp.up_proj"},
      {"ffn_down.weight", "mlp.down_proj"},
      {"post_ffw_norm.weight", "post_feedforward_layernorm.weight"},
      {"output_norm.weight", "norm.weight"},
      {"token_embd.weight", "embed_tokens"}};
  TensorTypes types;
  for (const char *name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "output.weight", "token_embd.weight"})
    types[name] = nvfp4 ? model::ggml::kNVFP4 : int4 ? kQuantFormats[GGUF_FMT_Q4K].ggml_type : model::ggml::kBF16;
  const uint64_t head = layout.attentionHeadDimension;
  std::vector<Tensor> converted;
  for (Tensor tensor : museGlimmerTable(layout, types)) {
    const bool layer = tensor.name.starts_with("blk.");
    const size_t dot = layer ? tensor.name.find('.', 4) : std::string::npos;
    const std::string role = layer ? tensor.name.substr(dot + 1) : tensor.name;
    // No checkpoint holds the q and k norms.
    if (role == "attn_q_norm.weight" || role == "attn_k_norm.weight") {
      const float value = role == "attn_q_norm.weight" ? model::MuseGlimmerLayout::queryScale : 1.0F;
      const std::vector<float> values(head, value);
      tensor.data.resize(values.size() * sizeof(float));
      std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
      converted.push_back(std::move(tensor));
      continue;
    }
    const std::string source = role == "output.weight"
                                   ? "lm_head"
                                   : prefix + (layer ? "layers." + tensor.name.substr(4, dot - 4) + "." : "") +
                                         names.at(role);
    if (tensor.type == model::ggml::kF32) {
      const std::vector<uint8_t> &w = checkpointBytes(checkpoint, source);
      tensor.data.resize(2 * w.size());
      for (size_t i = 0; i < w.size() / 2; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, w.data() + 2 * i, 2);
        const float value = gguf_reference::bf2f(bits) + (role == "output_norm.weight" ? 0.0F : 1.0F);
        std::memcpy(tensor.data.data() + 4 * i, &value, 4);
      }
      converted.push_back(std::move(tensor));
      continue;
    }
    const uint64_t rows = tensor.dims[1], columns = tensor.dims[0];
    const QuantFormat &format = kQuantFormats[gguf_reference::NVFP4];
    const uint64_t rowBytes = nvfp4  ? columns / format.block_elements * format.block_bytes
                              : int4 ? columns / 256 * 144
                                     : 2 * columns;
    std::vector<uint8_t> stored = checkpointBytes(checkpoint, source + (int4 ? ".weight_packed" : ".weight"));
    if (int4) {
      const std::vector<uint8_t> codes = std::move(stored),
                                 &scales = checkpointBytes(checkpoint, source + ".weight_scale"),
                                 &offsets = checkpointBytes(checkpoint, source + ".weight_offset");
      stored.clear();
      for (uint64_t group = 0; group < rows * columns / 256; ++group) {
        uint16_t scale = 0, offset = 0;
        std::memcpy(&scale, scales.data() + 2 * group, 2);
        std::memcpy(&offset, offsets.data() + 2 * group, 2);
        const std::vector<uint8_t> block = fractionalQ4K(codes.data() + 128 * group, scale, offset);
        stored.insert(stored.end(), block.begin(), block.end());
      }
    }
    if (nvfp4) {
      const std::vector<uint8_t> codes = std::move(stored),
                                 &scales = checkpointBytes(checkpoint, source + ".weight_scale");
      const uint64_t scaleBytes = format.block_elements / 16, codeBytes = format.block_elements / 2;
      stored.assign(rows * rowBytes, 0);
      for (uint64_t block = 0; block < rows * columns / format.block_elements; ++block) {
        uint8_t *native = stored.data() + block * format.block_bytes;
        std::memcpy(native, scales.data() + block * scaleBytes, scaleBytes);
        std::memcpy(native + gguf_reference::kNvfp4Codes, codes.data() + block * codeBytes, codeBytes);
      }
    }
    // Each head's pairs are adjacent in the queries and the keys.
    const bool paired = role == "attn_q.weight" || role == "attn_k.weight";
    std::vector<uint8_t> ordered(stored.size());
    for (uint64_t row = 0; row < rows; ++row) {
      const uint64_t at = row % head;
      const uint64_t from = !paired ? row : row - at + (at % 2 ? head / 2 + at / 2 : at / 2);
      std::memcpy(ordered.data() + row * rowBytes, stored.data() + from * rowBytes, rowBytes);
    }
    tensor.data = nvfp4 ? gguf_reference::blockNvfp4Rows(ordered) : ordered;
    const std::string scale = tensor.name.substr(0, tensor.name.size() - 7) + ".scale"; // past ".weight"
    converted.push_back(std::move(tensor));
    if (nvfp4)
      converted.push_back({scale, {1}, model::ggml::kF32, checkpointBytes(checkpoint, source + ".weight_scale_2")});
  }
  return converted;
}

} // namespace gguf_fixtures
