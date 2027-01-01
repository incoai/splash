#pragma once

// Golden hashes, random native blocks and F32 values, and small GGUF targets in the shapes converters write.

#import <Foundation/Foundation.h>

#include "GgufFormatReference.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "metal/abi/ManifoldHyperConnection.h"
#include "model/DeepSeek41.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"
#include "model/StateLayout.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gguf_fixtures {

namespace model = splash::model;
namespace test_gguf = splash::test::gguf;
using gguf_reference::Fmt;
using test_gguf::Tensor;

// The id of the ggml type named `name` in model::kGgmlTypes; an unknown name does not compile.
consteval uint32_t ggmlType(std::string_view name) {
  for (const auto &[id, traits] : model::kGgmlTypes)
    if (traits.name == name) return id;
  throw std::invalid_argument("unknown ggml type");
}
inline constexpr uint32_t kQ8_0 = ggmlType("Q8_0"), kQ3_K = ggmlType("Q3_K"), kQ4_K = ggmlType("Q4_K"),
                          kQ5_K = ggmlType("Q5_K"), kQ6_K = ggmlType("Q6_K"), kIQ4_NL = ggmlType("IQ4_NL"),
                          kIQ3_S = ggmlType("IQ3_S"), kIQ4_XS = ggmlType("IQ4_XS");

inline int failures = 0;

// One tensor of the MLX quantization fixture (dev/tools/mlx_quantization_fixture.py): MLX's packed codes, scales and
// biases, and its reading of them.
struct MlxTensor {
  std::string mode;
  uint32_t bits = 0, group = 0, rows = 0, columns = 0;
  std::vector<uint8_t> weight, scales, biases, codes, values;
  [[nodiscard]] bool affine() const { return mode == "affine"; }
  // Its format (metal/abi/QuantFormat.h).
  [[nodiscard]] Fmt format() const {
    return affine()          ? Fmt(quant_affine_format_of(bits, group))
           : mode == "nvfp4" ? gguf_reference::NVFP4
           : mode == "mxfp8" ? gguf_reference::MXFP8
                             : gguf_reference::MXFP4;
  }
  [[nodiscard]] std::vector<uint8_t> native() const {
    return gguf_reference::mlxNative(format(), rows, columns, weight, scales, biases);
  }
};
inline std::vector<MlxTensor> mlxFixture(const char *path) {
  NSData *data = [NSData dataWithContentsOfFile:@(path)];
  NSDictionary *fixture = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
  if (![fixture isKindOfClass:NSDictionary.class]) throw std::runtime_error(std::string("unreadable ") + path);
  const auto bytes = [](NSString *hex) {
    std::vector<uint8_t> result(hex.length / 2);
    const char *text = hex.UTF8String;
    for (size_t i = 0; i < result.size(); ++i)
      result[i] = uint8_t(std::stoul(std::string(text + 2 * i, 2), nullptr, 16));
    return result;
  };
  std::vector<MlxTensor> tensors;
  for (NSDictionary *entry in fixture[@"formats"]) {
    MlxTensor &t = tensors.emplace_back();
    t.mode = [entry[@"mode"] UTF8String];
    t.bits = [entry[@"bits"] unsignedIntValue];
    t.group = [entry[@"group"] unsignedIntValue];
    t.rows = [entry[@"rows"] unsignedIntValue];
    t.columns = [entry[@"columns"] unsignedIntValue];
    t.weight = bytes(entry[@"weight"]);
    t.scales = bytes(entry[@"scales"]);
    t.values = bytes(entry[@"values"]);
    if (t.affine()) {
      t.biases = bytes(entry[@"biases"]);
      t.codes = bytes(entry[@"codes"]);
    }
  }
  return tensors;
}

inline void check(bool ok, const std::string &what) {
  std::printf("%-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  failures += !ok;
}

// Runs one group of checks; an exception fails the group, not the rest.
template <class F> void guarded(const std::string &what, F run) {
  try {
    run();
  } catch (const std::exception &error) {
    check(false, what + ": " + error.what());
  }
}

// The hashes of one section of the goldens file, nested keys joined by '/'.
using Goldens = std::map<std::string, std::string>;
inline Goldens goldens(const char *path, NSString *section) {
  NSData *data = [NSData dataWithContentsOfFile:@(path)];
  NSDictionary *all = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
  if (![all isKindOfClass:NSDictionary.class] || ![all[section] isKindOfClass:NSDictionary.class])
    throw std::runtime_error(std::string("no ") + section.UTF8String + " in " + path);
  Goldens hashes;
  const auto flatten = [&](auto &self, NSDictionary *object, const std::string &prefix) -> void {
    for (NSString *key in object) {
      const std::string name = prefix + key.UTF8String;
      if ([object[key] isKindOfClass:NSDictionary.class]) self(self, object[key], name + "/");
      else hashes[name] = [object[key] UTF8String];
    }
  };
  flatten(flatten, all[section], "");
  return hashes;
}

// Checks bytes against the golden `name` and prints their hash when it differs.
inline void checkGolden(const Goldens &hashes, const std::string &name, std::span<const uint8_t> bytes,
                        const std::string &what) {
  const std::string actual = model::weightDigest(bytes);
  const auto golden = hashes.find(name);
  const bool matches = golden != hashes.end() && golden->second == actual;
  check(matches, what);
  if (!matches) std::printf("  %s is now %s\n", name.c_str(), actual.c_str());
}

// Random bytes, and random finite scales of either sign, zero and subnormal included.
inline std::vector<uint8_t> fixture(Fmt f, uint32_t rows, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  if (gguf_reference::nvfp4(f) || f == gguf_reference::FP8 || gguf_reference::zeroPoint(f))
    return gguf_reference::makeNative(f, rows, K, rng);
  if (gguf_reference::affine(f)) {
    std::vector<uint8_t> native((size_t)rows * gguf_reference::rowBytes(f, K));
    for (auto &b : native) b = (uint8_t)rng();
    for (size_t at = 0; at < native.size(); at += kQuantFormats[f].block_bytes)
      for (size_t field = 0; field < 4; field += 2)
        if ((native[at + field + 1] & 0x7F) == 0x7F && (native[at + field] & 0x80)) native[at + field + 1] ^= 1;
    return native;
  }
  return gguf_reference::makeNative(f, rows, K, rng, [&] {
    uint16_t h;
    do h = static_cast<uint16_t>(rng());
    while ((h & 0x7C00) == 0x7C00);
    return h;
  });
}

// The GGUF tensor type of a format's tensors, for NVFP4 llama.cpp's; none for the formats that only the loader has.
inline std::optional<uint32_t> ggufType(uint32_t format) {
  if (format == GGUF_FMT_NVFP4) return model::ggml::kNVFP4;
  if (quant_loader_format(format)) return std::nullopt;
  return kQuantFormats[format].ggml_type;
}

// Random block_nvfp4 rows, whose scales take every byte: 0x7F, which reads as 0, and those of bit 7, which is ignored.
inline std::vector<uint8_t> blockNvfp4Fixture(uint32_t rows, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> blocks(size_t(rows) * K / 64 * gguf_reference::kBlockNvfp4Bytes);
  for (auto &b : blocks) b = uint8_t(rng());
  return blocks;
}

// In [-1, -0.5] and [0.5, 1], optionally exact bf16 values, as a bf16 checkpoint converted to F32 has.
inline std::vector<uint8_t> floatValues(uint64_t count, uint32_t seed, bool bfloat16 = false) {
  std::vector<uint8_t> bytes(count * 4);
  for (uint64_t i = 0; i < count; ++i) {
    uint32_t bits = 0x3F000000u | uint32_t((i * 2654435761u + seed * 40503u) & 0x7FFFFFu);
    if ((i + seed) % 3 == 0) bits |= 0x80000000u;
    if (bfloat16) bits &= 0xFFFF0000u;
    std::memcpy(bytes.data() + i * 4, &bits, 4);
  }
  return bytes;
}

// Values for Q8_0, per 32: zeros; ties at d 1; a negative largest magnitude; then draws whose d runs through fp16's
// normal and subnormal range to 0.
inline std::vector<float> q8_0Values(uint64_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> values(count);
  for (uint64_t i = 0; i < count; ++i) {
    const uint64_t block = i / 32, j = i % 32;
    const float draw = float(int32_t(rng())) * 0x1p-31F;
    if (block == 0) values[i] = 0.0F;
    else if (block == 1) values[i] = j == 0 ? 127.0F : (j % 2 ? 1.0F : -1.0F) * (float(j * 4 % 127) + 0.5F);
    else if (block == 2) values[i] = j == 5 ? -3.0F : 2.9F * draw;
    else values[i] = std::ldexp(draw, int(block * 7 % 33) - 28);
  }
  return values;
}

// By name or by its name without the "blk.N." prefix; every other tensor is F32.
using TensorTypes = std::map<std::string, uint32_t>;

inline uint32_t typeOf(const TensorTypes &types, const std::string &name) {
  if (const auto found = types.find(name); found != types.end()) return found->second;
  const size_t role = name.starts_with("blk.") ? name.find('.', 4) + 1 : 0;
  const auto found = types.find(name.substr(role));
  return found == types.end() ? model::ggml::kF32 : found->second;
}

// The architecture of a GGUF of a fixture geometry, each layout's ggufArchitecture: deepseek41 for DeepSeek-V4.1's
// dimensions.
inline std::string architecture(const model::QwenTargetDimensions &g) {
  if (g.deepseek.present()) return "deepseek41";
  if (g.layers && !g.gdnLayerCount()) return "flint";
  return g.hyperConnected() ? "qwen4exp" : g.ffnKind == model::QwenFfnKind::SparseMoe ? "qwen35moe" : "qwen35";
}

// The rows of a fixture's PLE table.
inline constexpr uint64_t kPleTableRows = 96;

// Every tensor of the geometry, without data, in the order converters write them.
inline std::vector<Tensor> tensorTable(const model::QwenTargetDimensions &g, const TensorTypes &types,
                                       uint64_t pleRows = kPleTableRows) {
  std::vector<Tensor> tensors;
  const auto add = [&](std::string name, std::vector<uint64_t> dims) {
    tensors.push_back({name, std::move(dims), typeOf(types, name), {}});
  };
  const uint64_t hidden = g.hiddenSize, valueRows = uint64_t{g.gdnValueHeads} * g.gdnHeadDimension;
  const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
  const uint64_t streams = g.streamWidth();
  const bool flint = architecture(g) == "flint";
  // A hyper-connection mix in place of the norm `norm`.
  const auto mix = [&](const std::string &stem, bool inject, const std::string &norm) {
    if (!g.hyperConnected()) {
      add(norm, {hidden});
      return;
    }
    add(stem + "_norm.weight", {streams});
    add(stem + "_down.weight", {streams, g.hyperRank});
    add(stem + "_up.weight", {g.hyperRank, streams});
    if (inject) add(stem + "_inject.weight", {streams, g.hyperConnections});
  };
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    mix(p + "hc_attn", true, p + "attn_norm.weight");
    if (g.isFullAttentionLayer(layer)) {
      // The queries and, with attentionGate, their gate.
      add(p + "attn_q.weight", {hidden, (g.attentionGate ? 2ull : 1ull) * g.attentionWidth});
      add(p + "attn_k.weight", {hidden, kvRows});
      add(p + "attn_v.weight", {hidden, kvRows});
      add(p + "attn_q_norm.weight", {g.attentionHeadDimension});
      add(p + "attn_k_norm.weight", {g.attentionHeadDimension});
      add(p + "attn_output.weight", {g.attentionWidth, hidden});
      if (flint) add(p + "attn_sinks.weight", {g.attentionQueryHeads});
      if (g.hasIndexer()) {
        add(p + "indexer.q_proj.weight", {hidden, uint64_t{g.indexerHeads} * g.indexerHeadDimension});
        add(p + "indexer.k_proj.weight", {hidden, g.indexerHeadDimension});
        add(p + "indexer.q_norm.weight", {g.indexerHeadDimension});
        add(p + "indexer.k_norm.weight", {g.indexerHeadDimension});
      }
    } else {
      add(p + "attn_qkv.weight", {hidden, g.convolutionDimension});
      add(p + "attn_gate.weight", {hidden, valueRows});
      add(p + "ssm_beta.weight", {hidden, g.gdnValueHeads});
      add(p + "ssm_alpha.weight", {hidden, g.gdnValueHeads});
      add(p + "ssm_conv1d.weight", {model::kGdnConvolutionTaps, g.convolutionDimension});
      add(p + "ssm_a", {g.gdnValueHeads});
      add(p + "ssm_dt.bias", {g.gdnValueHeads});
      add(p + "ssm_norm.weight", {g.gdnHeadDimension});
      add(p + "ssm_out.weight", {valueRows, hidden});
    }
    mix(p + "hc_ffn", true, p + (flint ? "ffn_norm.weight" : "post_attention_norm.weight"));
    if (g.isMoeLayer(layer)) {
      const uint64_t experts = g.experts, width = g.expertIntermediateSize;
      const uint64_t shared = uint64_t{g.sharedExpertSlices} * width;
      add(p + "ffn_gate_inp.weight", {hidden, experts});
      add(p + "ffn_gate_exps.weight", {hidden, width, experts});
      add(p + "ffn_up_exps.weight", {hidden, width, experts});
      add(p + "ffn_down_exps.weight", {width, hidden, experts});
      add(p + "ffn_gate_shexp.weight", {hidden, shared});
      add(p + "ffn_up_shexp.weight", {hidden, shared});
      add(p + "ffn_down_shexp.weight", {shared, hidden});
      if (g.sharedExpertGate) add(p + "ffn_gate_inp_shexp.weight", {hidden});
    } else {
      add(p + "ffn_gate.weight", {hidden, g.intermediateSize});
      add(p + "ffn_up.weight", {hidden, g.intermediateSize});
      add(p + "ffn_down.weight", {g.intermediateSize, hidden});
    }
    if (g.pleNgram && layer == g.pleLayer) {
      add(p + "ple_key.weight", {g.pleWidth(), streams});
      add(p + "ple_value.weight", {g.pleWidth(), hidden});
      add(p + "ple_norm_key.weight", {streams});
      add(p + "ple_norm_query.weight", {streams});
      add(p + "ple_norm_conv.weight", {streams});
      add(p + "ple_conv1d.weight", {streams, g.pleConvolutionTaps});
    }
  }
  mix("output_hc", false, "output_norm.weight");
  add("output.weight", {hidden, g.vocabularySize});
  add("token_embd.weight", {hidden, g.vocabularySize});
  if (g.pleNgram) add("per_layer_token_embd.weight", {g.pleHeadDimension, pleRows});
  return tensors;
}

// tensorTable's tensors, each of zero data.
inline std::vector<Tensor> targetTensors(const model::QwenTargetDimensions &g, const TensorTypes &types,
                                         uint64_t pleRows = kPleTableRows) {
  std::vector<Tensor> tensors = tensorTable(g, types, pleRows);
  for (Tensor &tensor : tensors) {
    const model::GgmlTypeTraits &traits = *model::ggmlTypeTraits(tensor.type);
    uint64_t elements = 1;
    for (uint64_t dim : tensor.dims) elements *= dim;
    tensor.data.resize(elements / traits.blockElements * traits.blockBytes);
  }
  return tensors;
}

inline bool isNorm(std::string_view name) { return name.ends_with("norm.weight"); }

// The F32 tensors the kernels read as bf16, which must hold bf16 values.
inline bool readAsBfloat16(const Tensor &tensor) {
  return tensor.name.ends_with("ssm_conv1d.weight") || tensor.name.ends_with("ssm_dt.bias");
}

inline Tensor &tensorNamed(std::vector<Tensor> &tensors, const std::string &name) {
  const auto found = std::find_if(tensors.begin(), tensors.end(), [&](const Tensor &t) { return t.name == name; });
  if (found == tensors.end()) throw std::runtime_error("no fixture tensor " + name);
  return *found;
}

// A small target: its geometry and its tensors.
struct SmallTarget {
  model::QwenTargetDimensions geometry;
  std::vector<Tensor> tensors;
  [[nodiscard]] test_gguf::Bytes &data(const std::string &name) { return tensorNamed(tensors, name).data; }
};

// One seed each in file order: in the format's blocks, or F32 that bf16 holds exactly where the kernels read it so.
inline void randomize(std::vector<Tensor> &tensors, uint32_t seed) {
  for (Tensor &tensor : tensors) {
    uint64_t rows = 1;
    for (size_t i = 1; i < tensor.dims.size(); ++i) rows *= tensor.dims[i];
    const uint32_t format = gguf_format_of(tensor.type);
    tensor.data = format == GGUF_FMT_COUNT ? floatValues(tensor.dims[0] * rows, ++seed, readAsBfloat16(tensor))
                                           : fixture(Fmt(format), uint32_t(rows), uint32_t(tensor.dims[0]), ++seed);
  }
}

// The targets the golden images were recorded from, seeds included: dense, a GDN and an attention layer in eight
// formats; moe, one layer whose output_norm comes first in its file.
inline SmallTarget smallTarget(bool moe) {
  SmallTarget target;
  model::QwenTargetDimensions &g = target.geometry;
  g.hiddenSize = 512;
  g.vocabularySize = 256;
  g.gdnKeyHeads = 4;
  g.gdnHeadDimension = 64;
  g.attentionWidth = 512; // two query heads of 256
  g.attentionKvHeads = 2;
  g.attentionHeadDimension = 256;
  g.rotaryPairs = 32; // 64 of the 256 dimensions, at the real targets' base
  g.rotaryTheta = 1e7F;
  g.fullAttentionPeriod = 2; // layer 1
  if (moe) {
    g.layers = 1;
    g.gdnValueHeads = 8;
    g.convolutionDimension = 1024; // q and k of 4 heads, v of 8
    g.ffnKind = model::QwenFfnKind::SparseMoe;
    g.experts = 4;
    g.expertsPerToken = 2;
    g.expertIntermediateSize = 256;
    target.tensors = targetTensors(g, {{"attn_qkv.weight", kQ8_0},
                                       {"attn_gate.weight", kQ6_K},
                                       {"ssm_out.weight", kQ4_K},
                                       {"ffn_gate_exps.weight", kQ4_K},
                                       {"ffn_up_exps.weight", kQ4_K},
                                       {"ffn_down_exps.weight", kQ5_K},
                                       {"ffn_gate_shexp.weight", kQ8_0},
                                       {"ffn_up_shexp.weight", kQ8_0},
                                       {"ffn_down_shexp.weight", kQ8_0},
                                       {"output.weight", kQ6_K},
                                       {"token_embd.weight", kQ8_0}});
    std::rotate(target.tensors.begin(), target.tensors.end() - 3, target.tensors.end() - 2);
    randomize(target.tensors, 928);
  } else {
    g.layers = 2;
    g.gdnValueHeads = 12;
    g.convolutionDimension = 1280; // q and k of 4 heads, v of 12
    g.intermediateSize = 256;
    target.tensors = targetTensors(g, {{"blk.0.attn_qkv.weight", kQ4_K},
                                       {"blk.0.attn_gate.weight", kQ5_K},
                                       {"blk.0.ssm_beta.weight", kQ8_0},
                                       {"blk.0.ssm_alpha.weight", kQ8_0},
                                       {"blk.0.ssm_out.weight", kIQ4_XS},
                                       {"blk.0.ffn_gate.weight", kQ3_K},
                                       {"blk.0.ffn_up.weight", kIQ3_S},
                                       {"blk.0.ffn_down.weight", kIQ4_NL},
                                       {"blk.1.attn_q.weight", kQ6_K},
                                       {"blk.1.attn_k.weight", kQ8_0},
                                       {"blk.1.attn_v.weight", kQ4_K},
                                       {"blk.1.attn_output.weight", kQ5_K},
                                       {"blk.1.ffn_gate.weight", kQ4_K},
                                       {"blk.1.ffn_up.weight", kQ6_K},
                                       {"blk.1.ffn_down.weight", kQ8_0},
                                       {"output.weight", kQ6_K},
                                       {"token_embd.weight", kQ6_K}});
    randomize(target.tensors, 900);
  }
  return target;
}

// A GDN and an attention layer, four hyper-connected streams, a QSA indexer and a PLE embedding.
inline model::QwenTargetDimensions qwen4ExpGeometry() {
  model::QwenTargetDimensions g;
  g.layers = 2;
  g.hiddenSize = 256;
  g.vocabularySize = 256;
  g.gdnKeyHeads = 2;
  g.gdnValueHeads = 2;
  g.gdnHeadDimension = 128;
  g.convolutionDimension = 768; // q and k of 2 heads, v of 2
  g.attentionWidth = 256;       // two query heads of 128
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = 128;
  g.rotaryPairs = 32;
  g.rotaryTheta = 1e7F;
  g.fullAttentionPeriod = 2; // layer 1
  g.intermediateSize = 256;
  g.hyperConnections = 4;
  g.hyperRank = 64;
  g.indexerHeads = 2;
  g.indexerHeadDimension = 64;
  g.indexerTopBlocks = 2;
  g.indexerBlockTokens = 4;
  g.pleLayer = 0;
  g.pleNgram = 3;
  g.pleHeadsPerNgram = 2;
  g.pleHeadDimension = 64;
  g.pleConvolutionTaps = 4;
  return g;
}

// Its quantized tensors, Q8_0 but for the hyper-connection projections, which each test sets.
inline TensorTypes qwen4ExpTypes() {
  return {{"attn_qkv.weight", kQ8_0},    {"attn_gate.weight", kQ8_0}, {"ssm_out.weight", kQ8_0},
          {"attn_q.weight", kQ8_0},      {"attn_k.weight", kQ8_0},    {"attn_v.weight", kQ8_0},
          {"attn_output.weight", kQ8_0}, {"ffn_gate.weight", kQ8_0},  {"ffn_up.weight", kQ8_0},
          {"ffn_down.weight", kQ8_0},    {"ple_key.weight", kQ8_0},   {"ple_value.weight", kQ8_0},
          {"output.weight", kQ8_0},      {"token_embd.weight", kQ8_0}, {"per_layer_token_embd.weight", kQ8_0}};
}

// A MoE layer's gate and up held as llama.cpp's fused ffn_gate_up_exps: each expert's gate rows, then its up rows.
inline std::vector<Tensor> withFusedGateUp(std::vector<Tensor> tensors, uint32_t layer, uint64_t experts) {
  const std::string prefix = "blk." + std::to_string(layer) + ".";
  Tensor up = tensorNamed(tensors, prefix + "ffn_up_exps.weight");
  Tensor &gate = tensorNamed(tensors, prefix + "ffn_gate_exps.weight");
  const size_t expertBytes = gate.data.size() / experts;
  test_gguf::Bytes rows;
  for (uint64_t expert = 0; expert < experts; ++expert)
    for (const Tensor *tensor : {&gate, &up})
      rows.insert(rows.end(), tensor->data.begin() + expert * expertBytes,
                  tensor->data.begin() + (expert + 1) * expertBytes);
  gate = {prefix + "ffn_gate_up_exps.weight", {gate.dims[0], 2 * gate.dims[1], gate.dims[2]}, gate.type,
          std::move(rows)};
  std::erase_if(tensors, [&](const Tensor &tensor) { return tensor.name == up.name; });
  return tensors;
}

// The tensors with `first` and `second`, of one type and width, held as llama.cpp's fused tensor `fused` in first's
// place: first's rows, then second's (attn_qkv_gate, ssm_beta_alpha, hc_attn_down_inject, hc_ffn_down_inject).
inline std::vector<Tensor> withFused(std::vector<Tensor> tensors, const std::string &first, const std::string &second,
                                     const std::string &fused) {
  const Tensor next = tensorNamed(tensors, second);
  Tensor &head = tensorNamed(tensors, first);
  if (head.type != next.type || head.dims.size() != 2 || next.dims.size() != 2 || head.dims[0] != next.dims[0])
    throw std::invalid_argument("a fused tensor's parts are of one type and width: " + first + ", " + second);
  test_gguf::Bytes rows = head.data;
  rows.insert(rows.end(), next.data.begin(), next.data.end());
  head = {fused, {head.dims[0], head.dims[1] + next.dims[1]}, head.type, std::move(rows)};
  std::erase_if(tensors, [&](const Tensor &tensor) { return tensor.name == second; });
  return tensors;
}

// The tensors with every GDN layer's input projections and alpha/beta, and every hyper-connection mix's down
// projection and injection weights, held as llama.cpp's fused tensors (withFused).
inline std::vector<Tensor> withFusedLayers(std::vector<Tensor> tensors, const model::QwenTargetDimensions &g) {
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    if (!g.isFullAttentionLayer(layer)) {
      tensors = withFused(std::move(tensors), p + "attn_qkv.weight", p + "attn_gate.weight", p + "attn_qkv_gate.weight");
      tensors = withFused(std::move(tensors), p + "ssm_beta.weight", p + "ssm_alpha.weight", p + "ssm_beta_alpha.weight");
    }
    if (g.hyperConnected())
      for (const char *mix : {"hc_attn", "hc_ffn"})
        tensors = withFused(std::move(tensors), p + mix + "_down.weight", p + mix + "_inject.weight",
                            p + mix + "_down_inject.weight");
  }
  return tensors;
}

// The metadata a GGUF of the geometry declares, with the keys of each part it has.
inline std::vector<test_gguf::Key> metadata(const model::QwenTargetDimensions &g) {
  const std::string arch = architecture(g);
  const bool hybrid = g.gdnLayerCount() != 0;
  std::vector<test_gguf::Key> keys{test_gguf::stringKey("general.architecture", arch)};
  const auto key = [&](const char *name, uint32_t value) {
    keys.push_back(test_gguf::uint32Key(arch + "." + name, value));
  };
  key("block_count", g.layers);
  if (g.hyperConnected()) {
    key("hyper_connection.count", g.hyperConnections);
    key("hyper_connection.low_rank", g.hyperRank);
  }
  if (g.hasIndexer()) {
    key("attention.indexer.head_count", g.indexerHeads);
    key("attention.indexer.key_length", g.indexerHeadDimension);
    key("attention.indexer.top_k", g.indexerTokens());
    std::vector<int32_t> ratios;
    for (uint32_t layer = 0; layer < g.layers; ++layer)
      ratios.push_back(g.isFullAttentionLayer(layer) ? int32_t(g.indexerBlockTokens) : 0);
    keys.push_back(test_gguf::int32ArrayKey(arch + ".attention.compress_ratios", ratios));
  }
  if (g.pleNgram) {
    key("ple.ngram_size", g.pleNgram);
    key("ple.heads_per_ngram", g.pleHeadsPerNgram);
    key("ple.conv_kernel", g.pleConvolutionTaps);
    key("embedding_length_per_layer_input", g.pleHeadDimension);
    keys.push_back(test_gguf::int32ArrayKey(arch + ".ple.layers", {int32_t(g.pleLayer)}));
  }
  key("embedding_length", g.hiddenSize);
  key("attention.head_count", g.attentionWidth / g.attentionHeadDimension);
  key("attention.head_count_kv", g.attentionKvHeads);
  key("attention.key_length", g.attentionHeadDimension);
  key("attention.value_length", g.attentionHeadDimension);
  if (hybrid) key("rope.dimension_count", 2 * g.rotaryPairs);
  keys.push_back(test_gguf::float32Key(arch + ".rope.freq_base", g.rotaryTheta));
  keys.push_back(test_gguf::float32Key(arch + ".attention.layer_norm_rms_epsilon", float(g.rmsEpsilon)));
  if (hybrid) {
    key("full_attention_interval", g.fullAttentionPeriod);
    key("ssm.conv_kernel", model::kGdnConvolutionTaps);
    key("ssm.group_count", g.gdnKeyHeads);
    key("ssm.time_step_rank", g.gdnValueHeads);
    key("ssm.state_size", g.gdnHeadDimension);
    key("ssm.inner_size", g.gdnValueHeads * g.gdnHeadDimension);
  }
  if (g.ffnKind == model::QwenFfnKind::SparseMoe) {
    key("expert_count", g.experts);
    key("expert_used_count", g.expertsPerToken);
    key("expert_feed_forward_length", g.expertIntermediateSize);
    key("expert_shared_feed_forward_length", g.sharedExpertSlices * g.expertIntermediateSize);
  } else {
    key("feed_forward_length", g.intermediateSize);
  }
  if (arch == "flint") {
    key("attention.sliding_window", g.slidingWindow);
    key("leading_dense_block_count", g.leadingDenseLayers);
    key("feed_forward_length", g.intermediateSize);
    key("expert_shared_count", g.sharedExpertSlices);
    key("expert_gating_func", 2); // sigmoid
    keys.push_back(test_gguf::boolKey(arch + ".expert_weights_norm", true));
    keys.push_back(test_gguf::float32Key(arch + ".expert_weights_scale", 1.0F));
    std::vector<bool> sliding, rotated;
    for (uint32_t layer = 0; layer < g.layers; ++layer) {
      sliding.push_back(g.slidingLayers >> layer & 1);
      rotated.push_back(!(g.unrotatedLayers >> layer & 1));
    }
    keys.push_back(test_gguf::boolArrayKey(arch + ".attention.sliding_window_pattern", sliding));
    keys.push_back(test_gguf::boolArrayKey(arch + ".attention.rope_pattern", rotated));
  }
  return keys;
}

// A small DeepSeek-V4.1 target, its GGUF laid out as the family's GGUFs are: four layers of latent attention over their windows, of
// which layers 1 to 3 also attend compressed groups, of 2 tokens on layer 1
// and of 1 on the others, from the compressors of layers 1 and 2 and the
// indexers of layers 1 to 3; an Engram on layers 0 and 2; on every layer a
// MoE of eight experts beside a shared expert of their width.
inline model::QwenTargetDimensions deepseekGeometry() {
  model::QwenTargetDimensions g;
  g.layers = 4;
  g.hiddenSize = 256;
  g.vocabularySize = 256;
  // Two query heads over latents of the width the kernels are compiled for.
  g.attentionWidth = 2 * LATENT_ATTENTION_DIM;
  g.attentionQueryHeads = 2;
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = LATENT_ATTENTION_DIM;
  g.attentionGate = false;
  g.rotaryPairs = 32;
  g.rotaryTheta = 1e4F;
  g.slidingWindow = 128;
  g.slidingLayers = 0b1111;
  g.fullAttentionPeriod = 1;
  g.ffnKind = model::QwenFfnKind::SparseMoe;
  g.experts = 8;
  g.expertsPerToken = 2;
  g.expertIntermediateSize = 256;
  g.moeRouter = splash::ops::MoeRouter::SqrtSoftplusNormalized;
  g.sharedExpertSlices = 1;
  g.sharedExpertGate = false;
  g.expertSelectionBias = true;
  g.expertRoutedScale = model::DeepSeek41Layout{}.expertRoutedScale;
  // The family's epsilons, scales and YaRN, at a smaller shape.
  model::DeepSeek41Dimensions &d = g.deepseek = model::DeepSeek41Layout{}.deepseek;
  d.queryRank = 128;
  d.outputRank = 128;
  d.outputGroups = 2;
  d.compressedLayers = 0b1110;
  d.pairedLayers = 0b0010;
  d.compressorLayers = 0b0110;
  d.indexerLayers = 0b1110;
  d.indexerHeads = 2;
  d.indexerHeadDimension = LATENT_INDEX_DIM;
  d.indexerTopGroups = 16;
  d.candidateLayer = 2;
  d.candidateBlockGroups = 4;
  d.candidateTopBlocks = 8;
  d.engramLayers = 0b0101;
  d.engramHeads = 2;
  d.engramHeadDimension = 64;
  d.engramNgram = 3;
  return g;
}

// The Engram hash of the DeepSeek-V4.1 geometry, as a GGUF's metadata states
// it: per Engram layer its multipliers, and its heads' vocabularies
// (primes, 1009 + 3 i) back to back in the one table from its first row on.
inline std::vector<uint64_t> deepseekEngramPrimes(const model::QwenTargetDimensions &g) {
  const model::DeepSeek41Dimensions &d = g.deepseek;
  std::vector<uint64_t> primes(std::popcount(d.engramLayers) * uint64_t{d.engramNgram - 1} * d.engramHeads);
  for (size_t head = 0; head < primes.size(); ++head) primes[head] = 1009 + 3 * head;
  return primes;
}

// Every tensor of the DeepSeek-V4.1 geometry, zero, as the family's GGUFs type
// them: F32 norms, mixes, biases and Engram gates; Q8_0 projections;
// compressors and indexers of type `qsa` (BF16, or Q8_0 as llama.cpp's
// quantizations of the family store them), the compressors' gates of type
// `gate` (theirs, or Q5_K as orcarouter's Mix-256G stores them); BF16
// routers; Q4_K routed experts; the image router's bias, which text does not
// read; and the Engram's IQ4_NL tables.
inline std::vector<Tensor> deepseekTensors(const model::QwenTargetDimensions &g, uint32_t qsa = model::ggml::kBF16,
                                           std::optional<uint32_t> gate = {}) {
  const model::DeepSeek41Dimensions &d = g.deepseek;
  std::vector<Tensor> tensors;
  const auto add = [&](std::string name, std::vector<uint64_t> dims, uint32_t type) {
    const model::GgmlTypeTraits &traits = *model::ggmlTypeTraits(type);
    uint64_t elements = 1;
    for (uint64_t dim : dims) elements *= dim;
    tensors.push_back(
        {std::move(name), std::move(dims), type, test_gguf::Bytes(elements / traits.blockElements * traits.blockBytes)});
  };
  using model::ggml::kBF16, model::ggml::kF32;
  const uint64_t hidden = g.hiddenSize, latent = g.attentionHeadDimension, streams = uint64_t{MHC_STREAMS} * hidden;
  const auto has = [](uint64_t bits, uint32_t layer) { return model::DeepSeek41Dimensions::has(bits, layer); };
  const auto mix = [&](const std::string &stem) {
    add(stem + "_fn.weight", {streams, MHC_MIXES}, kF32);
    add(stem + "_scale.weight", {3}, kF32);
    add(stem + "_base.weight", {MHC_MIXES}, kF32);
  };
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    if (has(d.engramLayers, layer)) {
      add(p + "engram_kv.weight", {d.engramWidth(), (MHC_STREAMS + 1) * hidden}, kQ8_0);
      add(p + "engram_gate.weight", {hidden, MHC_STREAMS}, kF32);
    }
    mix(p + "hc_attn");
    add(p + "attn_norm.weight", {hidden}, kF32);
    add(p + "attn_q_a.weight", {hidden, d.queryRank}, kQ8_0);
    add(p + "attn_q_a_norm.weight", {d.queryRank}, kF32);
    add(p + "attn_q_b.weight", {d.queryRank, g.attentionWidth}, kQ8_0);
    add(p + "attn_kv.weight", {hidden, latent}, kQ8_0);
    add(p + "attn_kv_a_norm.weight", {latent}, kF32);
    add(p + "attn_sinks.weight", {g.attentionQueryHeads}, kF32);
    if (has(d.compressorLayers, layer)) {
      add(p + "attn_compressor_kv.weight", {hidden, latent}, qsa);
      if (has(d.pairedLayers, layer)) add(p + "attn_compressor_gate.weight", {hidden, latent}, gate.value_or(qsa));
      add(p + "attn_compressor_norm.weight", {latent}, kF32);
      add(p + "indexer.attn_k.weight", {latent, d.indexerHeadDimension}, qsa);
      add(p + "indexer.k_norm.weight", {d.indexerHeadDimension}, kF32);
    }
    if (has(d.indexerLayers, layer)) {
      add(p + "indexer.attn_q_b.weight", {d.queryRank, uint64_t{d.indexerHeads} * d.indexerHeadDimension}, qsa);
      add(p + "indexer.proj.weight", {hidden, d.indexerHeads}, qsa);
    }
    add(p + "attn_output_a.weight", {d.groupWidth(g.attentionWidth), uint64_t{d.outputGroups} * d.outputRank}, kQ8_0);
    add(p + "attn_output_b.weight", {uint64_t{d.outputGroups} * d.outputRank, hidden}, kQ8_0);
    mix(p + "hc_ffn");
    add(p + "ffn_norm.weight", {hidden}, kF32);
    const uint64_t experts = g.experts, width = g.expertIntermediateSize;
    add(p + "ffn_gate_inp.weight", {hidden, experts}, kBF16);
    add(p + "ffn_gate_exps.weight", {hidden, width, experts}, kQ4_K);
    add(p + "ffn_up_exps.weight", {hidden, width, experts}, kQ4_K);
    add(p + "ffn_down_exps.weight", {width, hidden, experts}, kQ4_K);
    add(p + "ffn_gate_shexp.weight", {hidden, width}, kQ8_0);
    add(p + "ffn_up_shexp.weight", {hidden, width}, kQ8_0);
    add(p + "ffn_down_shexp.weight", {width, hidden}, kQ8_0);
    add(p + "exp_probs_b.bias", {experts}, kF32);
    add(p + "exp_probs_b_vl.bias", {experts}, kF32);
  }
  add("output_norm.weight", {hidden}, kF32);
  add("output.weight", {hidden, g.vocabularySize}, kQ8_0);
  add("token_embd.weight", {hidden, g.vocabularySize}, kQ8_0);
  uint64_t rows = 0;
  for (const uint64_t prime : deepseekEngramPrimes(g)) rows += prime;
  add("per_layer_token_embd.weight", {d.engramHeadDimension, rows}, model::ggml::kIQ4_NL);
  return tensors;
}

// deepseekTensors with random values, the quantized ones of a model's magnitudes, so that a forward stays finite.
inline std::vector<Tensor> deepseekRandomTensors(const model::QwenTargetDimensions &g, uint32_t seed) {
  std::vector<Tensor> tensors = deepseekTensors(g);
  std::mt19937 rng(seed);
  for (Tensor &tensor : tensors) {
    const uint64_t columns = tensor.dims.front();
    uint64_t rows = 1;
    for (size_t i = 1; i < tensor.dims.size(); ++i) rows *= tensor.dims[i];
    const uint32_t format = gguf_format_of(tensor.type);
    tensor.data = format == GGUF_FMT_COUNT
                      ? floatValues(columns * rows, ++seed)
                      : gguf_reference::makeNative(Fmt(format), uint32_t(rows), uint32_t(columns), rng);
  }
  return tensors;
}

// The metadata of a GGUF of the DeepSeek-V4.1 geometry: the sizes every architecture's states, the family's
// own, the layers of each role as ids, each layer's compress ratio (and,
// after them, its draft layers'), each layer's SwiGLU clamps, its RoPE's YaRN
// and the Engram hash: a token map (3 t + 11), multipliers (2^40 + 3 i) and
// each head's vocabulary and offset (deepseekEngramPrimes).
inline std::vector<test_gguf::Key> deepseekMetadata(const model::QwenTargetDimensions &g) {
  const model::DeepSeek41Dimensions &d = g.deepseek;
  const std::string arch = "deepseek41";
  std::vector<test_gguf::Key> keys{test_gguf::stringKey("general.architecture", arch)};
  const auto key = [&](const char *name, uint32_t value) {
    keys.push_back(test_gguf::uint32Key(arch + "." + name, value));
  };
  const auto real = [&](const char *name, float value) {
    keys.push_back(test_gguf::float32Key(arch + "." + name, value));
  };
  const auto ids = [&](const char *name, uint64_t bits) {
    std::vector<int32_t> layers;
    for (uint32_t layer = 0; layer < 64; ++layer)
      if (bits >> layer & 1) layers.push_back(int32_t(layer));
    keys.push_back(test_gguf::int32ArrayKey(arch + "." + name, layers));
  };
  key("block_count", g.layers);
  key("embedding_length", g.hiddenSize);
  key("attention.head_count", g.attentionQueryHeads);
  key("attention.head_count_kv", g.attentionKvHeads);
  key("attention.key_length", g.attentionHeadDimension);
  key("attention.value_length", g.attentionHeadDimension);
  key("rope.dimension_count", 2 * g.rotaryPairs);
  real("rope.freq_base", g.rotaryTheta);
  key("expert_count", g.experts);
  key("expert_used_count", g.expertsPerToken);
  key("expert_feed_forward_length", g.expertIntermediateSize);
  key("expert_shared_count", g.sharedExpertSlices);
  key("expert_gating_func", 4);
  keys.push_back(test_gguf::boolKey(arch + ".expert_weights_norm", true));
  real("expert_weights_scale", d.routeScale);
  key("hash_layer_count", 0);
  key("attention.q_lora_rank", d.queryRank);
  key("attention.output_lora_rank", d.outputRank);
  key("attention.output_group_count", d.outputGroups);
  key("attention.sliding_window", g.slidingWindow);
  key("attention.indexer.head_count", d.indexerHeads);
  key("attention.indexer.key_length", d.indexerHeadDimension);
  key("attention.indexer.top_k", d.indexerTopGroups);
  key("attention.indexer.candidate_source_layer", d.candidateLayer);
  key("attention.indexer.candidate_block_size", d.candidateBlockGroups);
  key("attention.indexer.candidate_top_k_blocks", d.candidateTopBlocks);
  real("attention.layer_norm_rms_epsilon", d.normEpsilon);
  real("attention.compress_rope_freq_base", d.compressRopeTheta);
  key("hyper_connection.count", MHC_STREAMS);
  key("hyper_connection.sinkhorn_iterations", d.sinkhornIterations);
  real("hyper_connection.epsilon", d.hcEpsilon);
  key("ple.heads_per_ngram", d.engramHeads);
  key("embedding_length_per_layer_input", d.engramHeadDimension);
  key("ple.ngram_size", d.engramNgram);
  key("engram.pad_token_id", d.engramPadToken);
  keys.push_back(test_gguf::stringKey(arch + ".rope.scaling.type", "yarn"));
  real("rope.scaling.factor", d.yarnFactor);
  real("rope.scaling.yarn_beta_fast", d.yarnBetaFast);
  real("rope.scaling.yarn_beta_slow", d.yarnBetaSlow);
  key("rope.scaling.original_context_length", d.yarnOriginalContextTokens);
  std::vector<int32_t> tokens(g.vocabularySize);
  for (uint32_t token = 0; token < g.vocabularySize; ++token) tokens[token] = int32_t(3 * token + 11);
  keys.push_back(test_gguf::int32ArrayKey(arch + ".engram.token_map", tokens));
  std::vector<uint64_t> multipliers(std::popcount(d.engramLayers) * uint64_t{d.engramNgram});
  for (size_t i = 0; i < multipliers.size(); ++i) multipliers[i] = (uint64_t{1} << 40) + 3 * i;
  keys.push_back(test_gguf::uint64ArrayKey(arch + ".ple.layer_multipliers", multipliers));
  const std::vector<uint64_t> primes = deepseekEngramPrimes(g);
  std::vector<uint64_t> offsets;
  for (uint64_t next = 0; const uint64_t prime : primes) {
    offsets.push_back(next);
    next += prime;
  }
  keys.push_back(test_gguf::uint64ArrayKey(arch + ".ple.head_vocab_sizes", primes));
  keys.push_back(test_gguf::uint64ArrayKey(arch + ".ple.head_offsets", offsets));
  std::vector<int32_t> ratios;
  for (uint32_t layer = 0; layer < g.layers; ++layer)
    ratios.push_back(!(d.compressedLayers >> layer & 1) ? 0 : (d.pairedLayers >> layer & 1) ? 2 : 1);
  ratios.insert(ratios.end(), {0, 0, 0});
  keys.push_back(test_gguf::int32ArrayKey(arch + ".attention.compress_ratios", ratios));
  ids("attention.kv_source_layers", d.compressorLayers);
  ids("attention.indexer.source_layers", d.indexerLayers);
  ids("ple.layers", d.engramLayers);
  const std::vector<float> clamps(g.layers, d.swigluLimit);
  keys.push_back(test_gguf::float32ArrayKey(arch + ".swiglu_clamp_exp", clamps));
  keys.push_back(test_gguf::float32ArrayKey(arch + ".swiglu_clamp_shexp", clamps));
  return keys;
}

// Writes a GGUF of the tensors declaring the geometry.
inline void writeGguf(const std::filesystem::path &path, const std::vector<Tensor> &tensors,
                      const model::QwenTargetDimensions &geometry) {
  splash::test::writeFile(path, test_gguf::file(metadata(geometry), tensors));
}

// The plan's copy of the named tensor, or nullptr.
inline const model::gguf::Copy *copyOf(const model::gguf::Image &image, const std::string &name) {
  const auto found = std::find_if(image.copies.begin(), image.copies.end(),
                                  [&](const model::gguf::Copy &copy) { return copy.source.name == name; });
  return found == image.copies.end() ? nullptr : &*found;
}

// The plan's repack whose first source is the named tensor, or nullptr.
inline const model::gguf::Repack *repackOf(const model::gguf::Image &image, const std::string &name) {
  const auto found = std::find_if(image.repacks.begin(), image.repacks.end(), [&](const model::gguf::Repack &repack) {
    return !repack.sources.empty() && repack.sources.front().name == name;
  });
  return found == image.repacks.end() ? nullptr : &*found;
}

} // namespace gguf_fixtures
