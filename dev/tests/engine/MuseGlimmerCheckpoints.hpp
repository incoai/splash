#pragma once

// The safetensors checkpoints of small Muse Glimmer targets
// (model/MuseGlimmerSafetensors.cpp), which the planner, preparation and
// configuration tests write: their tensors as its release
// (meta-models/Muse-Glimmer-1.5-30B, BF16), its Model Optimizer checkpoint
// (-NVFP4), its packed INT4 one (-INT4, fractional_q4) and its MLX
// conversions name and store them, and a GGUF of the same values in its
// converter's layout (MuseGlimmerFixtures.hpp's tensor table).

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

// How a checkpoint stores its projections, head and token table: its
// release's BF16, its Model Optimizer checkpoint's NVFP4, its packed INT4
// one's fractional_q4, or an MLX conversion's 4-bit affine in groups of 64
// (by mlx-vlm's names: language_model.model.*, language_model.lm_head, as the
// Hub's MLX conversions of it name them).
enum class MuseGlimmerForm { Bf16, Nvfp4, Int4, Mlx };
inline const char *weightsName(MuseGlimmerForm weights) {
  constexpr const char *names[] = {"BF16", "NVFP4", "INT4", "MLX"};
  return names[int(weights)];
}
// The forms its GGUFs hold too (museGlimmerConverted).
constexpr MuseGlimmerForm kMuseGlimmerForms[] = {MuseGlimmerForm::Bf16, MuseGlimmerForm::Nvfp4,
                                                      MuseGlimmerForm::Int4};

// The tensors of a checkpoint of the layout by its release's names
// (model.language_model.*, lm_head), without values (a shard's headers, zeros
// once written): its projections, head and token table as `weights` says,
// BF16; or as its Model Optimizer checkpoint quantizes them, NVFP4 in groups
// of 16 (U8 codes two a byte, F8_E4M3 scales and an F32 weight_scale_2; the
// FFN's, of NVFP4's W4A4, an F32 input_scale too); or as its packed INT4
// stores them, fractional_q4 (U8 codes two a byte, an F16 scale and an F16
// fractional zero point per 256); or, by mlx-vlm's names, as MLX quantizes
// them (U32 codes, BF16 scales and biases per 64); its norms BF16, the four
// of each layer w of the multipliers 1 + w; no q or k norm; and a tensor of
// its vision tower's, which no image reads.
inline std::vector<SyntheticTensor> museGlimmerCheckpoint(const model::MuseGlimmerLayout &layout,
                                                          MuseGlimmerForm weights) {
  std::vector<SyntheticTensor> tensors;
  const auto add = [&](std::string name, std::string dtype, std::vector<uint64_t> shape) {
    tensors.push_back({std::move(name), std::move(dtype), std::move(shape)});
  };
  // A projection's module [rows, columns].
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

// A checkpoint's tensors by transformers' names (model.language_model.*,
// lm_head) where it names them as mlx-vlm does (language_model.model.*,
// language_model.lm_head), values and all.
inline std::vector<SyntheticTensor> transformersNamed(std::vector<SyntheticTensor> tensors) {
  for (SyntheticTensor &tensor : tensors)
    if (tensor.name.starts_with("language_model.model."))
      tensor.name = "model.language_model." + tensor.name.substr(21);
  return rootHead(std::move(tensors));
}

// Locals converts the text checkpoint to MLX affine groups of 128 and
// stores its scales, biases and norm vectors as F16.
inline std::vector<SyntheticTensor> museGlimmerMlx128(const model::MuseGlimmerLayout &layout) {
  auto tensors = transformersNamed(museGlimmerCheckpoint(layout, MuseGlimmerForm::Mlx));
  std::erase_if(tensors, [](const auto &tensor) { return tensor.name.starts_with("vision_"); });
  for (SyntheticTensor &tensor : tensors) {
    if (tensor.dtype == "BF16") tensor.dtype = "F16";
    if (tensor.name.ends_with(".scales") || tensor.name.ends_with(".biases")) tensor.shape.back() /= 2;
  }
  return tensors;
}

// The bytes of a checkpoint's tensor `name`.
inline const std::vector<uint8_t> &checkpointBytes(const std::vector<SyntheticTensor> &tensors,
                                                   const std::string &name) {
  for (const SyntheticTensor &tensor : tensors)
    if (tensor.name == name) return tensor.data;
  throw std::invalid_argument("the checkpoint has no " + name);
}

// Gives each tensor seeded values: BF16 weights of a model's magnitudes (a
// norm's w about 0, the final norm's about 1), NVFP4 codes, E4M3 scales of 1
// to 60 and tensor scales of 1/2688 to 8/2688 (an amax over 6 * 448), and
// activation scales; INT4 codes, F16 scales of 0.001 to 0.004 and fractional
// zero points of -12 to -3, as its INT4 checkpoint's are; MLX codes, and
// BF16 scales and biases as weights of a model's magnitudes.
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

// The block_q4_K its INT4 GGUF's converter writes of a fractional_q4 group
// (meta-models/Muse-Glimmer-1.5-30B-GGUF of -INT4), its 256 codes two a byte
// (element 2 i in the low nibble of byte i) and its F16 scale s and
// fractional zero point o, each value (code + o) s: d = s; each sub-block's
// 6-bit scale 1 and min m, packed as a block_q4_K packs its 8
// scales and mins; dmin the F16 nearest -s o / m, of the m of 1 to 63 whose
// dmin m is nearest -s o, the least such; its codes element j of each 64 in
// the low nibble of byte j < 32, else in the high nibble of byte j - 32.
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

// A GGUF of a checkpoint of the layout (museGlimmerCheckpoint, seeded) in its
// converter's layout, museGlimmerTable's tensors: its layer norms the F32
// 1 + w of their w, the sum the model computes (Meta's GGUF holds it rounded
// to bf16, so a real checkpoint's norm sections differ from its GGUF's by
// that rounding, and are the model's); the queries' and the keys' rows of each head
// with its RoPE pairs adjacent (row 2j the checkpoint's row j, row 2j + 1 its
// row 64 + j), the queries' gate a tensor of its own; the q norm's weights the
// queries' scale and the k norm's 1, as F32; the final norm its w as F32; its
// projections, head and token table as the checkpoint holds them, BF16, NVFP4
// as llama.cpp's NVFP4 rows beside the F32 .scale of their tensor scale, or
// fractional_q4 as the Q4_K of each group (fractionalQ4K).
inline std::vector<Tensor> museGlimmerConverted(const model::MuseGlimmerLayout &layout,
                                                const std::vector<SyntheticTensor> &checkpoint,
                                                MuseGlimmerForm weights) {
  const bool nvfp4 = weights == MuseGlimmerForm::Nvfp4, int4 = weights == MuseGlimmerForm::Int4;
  const std::string prefix = "model.language_model.";
  // Each GGUF tensor's checkpoint tensor (a module's, past its .weight),
  // after its layer's prefix: blk.N. for model.language_model.layers.N.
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
    // The q and k norms, which no checkpoint holds.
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
    // A norm: the F32 1 + w of a layer norm's w, the final norm's w.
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
    // A projection's rows as the checkpoint holds them: BF16's, NVFP4's
    // native rows of its codes and scales (their tensor scale left 0), or the
    // Q4_K of its fractional_q4 groups.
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
    // In the converter's order: each head's pairs adjacent in the queries and
    // the keys.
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
