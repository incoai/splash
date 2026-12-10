#pragma once

// Test helpers for llama.cpp-format LoRA adapter GGUFs built atop TestGguf.hpp.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/Bfloat16.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace splash::test::lora {

using Bytes = gguf::Bytes;
using ExtraTensor = gguf::Tensor;

inline Bytes encodeFloats(const std::vector<float> &values, uint32_t type) {
  Bytes out;
  if (type == model::ggml::kF32) {
    out.resize(values.size() * 4);
    std::memcpy(out.data(), values.data(), out.size());
  } else {
    out.reserve(values.size() * 2);
    for (const float v : values)
      gguf::append<uint16_t>(out, type == model::ggml::kBF16 ? model::roundBfloat16(v)
                                                             : std::bit_cast<uint16_t>(static_cast<__fp16>(v)));
  }
  return out;
}

struct Pair final {
  std::string tensor;
  uint64_t outputs = 0, inputs = 0, rank = 0;
  std::vector<float> a, b; // A [rank][inputs], B [outputs][rank]
  uint32_t type = model::ggml::kF16;
};

struct WriteOptions final {
  std::string kind = "lora";
  std::optional<float> alpha = 32.0F;
  std::optional<uint32_t> alphaUint;
  std::optional<int32_t> alphaInt;
  std::optional<double> alphaFloat64;
  bool halfPair = false;
  std::vector<ExtraTensor> extra;
};

inline Pair makePair(std::string tensor, uint64_t outputs, uint64_t inputs, uint64_t rank, uint32_t seed = 0,
                     uint32_t type = model::ggml::kF16) {
  Pair p{.tensor = std::move(tensor), .outputs = outputs, .inputs = inputs, .rank = rank, .type = type};
  constexpr std::array<float, 8> vals{0.5F, -0.25F, 1.0F, 0.25F, -0.5F, 0.125F, -0.125F, 0.75F};
  for (uint64_t i = 0; i < inputs * rank; ++i) p.a.push_back(vals[(i + seed) % vals.size()]);
  for (uint64_t i = 0; i < outputs * rank; ++i) p.b.push_back(vals[(i * 3 + seed) % vals.size()]);
  return p;
}

inline uint64_t sourceRow(uint64_t row, uint64_t totalRows, const model::gguf::RowOrder &o) {
  if (o.reversed) return totalRows - 1 - row;
  if (row < o.from) return row;
  const uint64_t head = (row - o.from) / o.headRows;
  return o.from + ((head % o.valueHeadsPerKey) * o.keyHeads + head / o.valueHeadsPerKey) * o.headRows +
         (row - o.from) % o.headRows;
}

inline void write(const std::filesystem::path &path, const std::vector<Pair> &pairs,
                  const WriteOptions &opts = {}) {
  std::vector<gguf::Key> keys{gguf::stringKey("adapter.type", opts.kind)};
  const auto putAlpha = [&](uint32_t type, auto v) {
    gguf::Key k{"adapter.lora.alpha", type, {}};
    gguf::append(k.value, v);
    keys.push_back(std::move(k));
  };
  if (opts.alphaUint) keys.push_back(gguf::uint32Key("adapter.lora.alpha", *opts.alphaUint));
  else if (opts.alphaInt) putAlpha(gguf::kInt32, *opts.alphaInt);
  else if (opts.alphaFloat64) putAlpha(12u /* GGUF_TYPE_FLOAT64 */, *opts.alphaFloat64);
  else if (opts.alpha) keys.push_back(gguf::float32Key("adapter.lora.alpha", *opts.alpha));

  std::vector<gguf::Tensor> tensors;
  for (const Pair &p : pairs) {
    tensors.push_back({p.tensor + ".lora_a", {p.inputs, p.rank}, p.type, encodeFloats(p.a, p.type)});
    if (!opts.halfPair)
      tensors.push_back({p.tensor + ".lora_b", {p.rank, p.outputs}, p.type, encodeFloats(p.b, p.type)});
  }
  tensors.insert(tensors.end(), opts.extra.begin(), opts.extra.end());
  writeFile(path, gguf::file(keys, tensors));
}

// Writes two shape-identical adapters (A and tweaked B) for the synthetic
// qwen4exp target at `root / target / model.gguf` plus skipped/unclaimed items.
inline std::pair<size_t, size_t> writeTinyAdapters(const std::filesystem::path &root,
                                                   const std::filesystem::path &adapterA,
                                                   const std::filesystem::path &adapterB) {
  static constexpr std::array<std::string_view, 18> kRoles{
      "attn_qkv.weight",       "attn_gate.weight",    "ssm_out.weight",          "ssm_alpha.weight",
      "ssm_beta.weight",       "attn_q.weight",       "attn_k.weight",           "attn_v.weight",
      "attn_output.weight",    "indexer.q_proj.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
      "ffn_down_shexp.weight", "ffn_gate_inp.weight", "hc_attn_down.weight",     "hc_attn_up.weight",
      "hc_attn_inject.weight", "output.weight"};
  std::vector<Pair> pairs;
  model::WeightSource source(root / "target" / "model.gguf");
  const model::GgufFile file(source);
  uint32_t seed = 0;
  for (const model::GgufTensor &t : file.tensors()) {
    const size_t dot = t.name.find('.', t.name.starts_with("blk.") ? 4 : 0);
    const std::string_view role = std::string_view(t.name).substr(dot == std::string::npos ? 0 : dot + 1);
    if (std::find(kRoles.begin(), kRoles.end(), role) != kRoles.end())
      pairs.push_back(makePair(t.name, t.rows(), t.columns(), role == "attn_qkv.weight" ? 4u : 2u, seed++));
  }
  const size_t matched = pairs.size();
  Pair stray = pairs.front();
  stray.tensor = "blk.99.attn_q.weight";
  pairs.push_back(std::move(stray));
  WriteOptions opts;
  opts.extra = {
      {"blk.0.hc_attn_norm.weight", {2048}, model::ggml::kF32, Bytes(2048 * 4, 0)},
      {"blk.0.ffn_gate_exps.weight.lora_a", {2048, 2, 8}, model::ggml::kF16, Bytes(2048 * 2 * 8 * 2, 0)},
      {"blk.0.ffn_gate_exps.weight.lora_b", {2, 256, 8}, model::ggml::kF16, Bytes(2 * 256 * 8 * 2, 0)},
  };
  write(adapterA, pairs, opts);
  pairs[0].a[0] += 0.25F;
  write(adapterB, pairs, opts);
  return {matched, pairs.size()};
}

inline void requireTinyReport(std::string_view out, size_t matched, size_t total) {
  require(out.find("LoRA: merged " + std::to_string(matched) + " of " + std::to_string(total) + " pairs") !=
                  std::string_view::npos &&
              out.find("hc_attn_norm.weight (1-D tensor)") != std::string_view::npos &&
              out.find("ffn_gate_exps.weight (3-D routed-expert tensor)") != std::string_view::npos &&
              out.find("attn_q.weight (no matching projection)") != std::string_view::npos,
          "start did not report merged and skipped LoRA pairs:\n" + std::string(out));
}

} // namespace splash::test::lora
