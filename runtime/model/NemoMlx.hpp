#pragma once

#include "Bfloat16.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

// MLX merges the sublayers of each mixer block, stacking its routed experts
// without unpacking them. Expose the split dense projections to the existing
// Nano loader. Views read the original shards and need no files of their own.
class NemoMlx final {
public:
  explicit NemoMlx(SafetensorsCheckpoint &source) : source_(source) {}

  void map(std::string_view pattern) {
    for (const auto &[src, dst] :
         std::initializer_list<Pair>{{"model.embed_tokens.weight", "tok_embeddings.weight"},
                                     {"lm_head.weight", "output.weight"},
                                     {"model.norm.weight", "norm.weight"},
                                     {"model.wide_residual_readout.read_logit", "wide_residual_readout.read_logit"},
                                     {"mtp.norm.weight", "mtp_norm.weight"},
                                     {"mtp.norm_e.weight", "mtp_norm_e.weight"},
                                     {"mtp.norm_h.weight", "mtp_norm_h.weight"},
                                     {"mtp.eagle_linear.weight", "mtp_linear.weight"}})
      alias("language_model." + src, dst);

    unsigned block = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
      const char op = pattern[i];
      if (op == 'E') continue;
      if (op != '-') ++block;
      const bool experts = i + 1 < pattern.size() && pattern[i + 1] == 'E';
      layer("language_model.model.layers." + std::to_string(block - 1) + ".", "layers." + std::to_string(i) + ".", op,
            experts, false);
    }
    layer("language_model.mtp.layers.0.", "mtp_layers.0.", '*', true, true);
  }

  // Match the BF16 multiply and add of the source format. This is used only
  // when a dense projection is read, never for a routed expert.
  static void unpack8(const SourceTensor &codes, const SourceTensor &scales, const SourceTensor &biases, uint64_t first,
                      std::span<uint8_t> dst) {
    constexpr size_t group = 64, maxChunk = 4 * 1024 * 1024;
    if (dst.size() % 2) throw WeightStoreError("unaligned MLX BF16 projection read");
    if (dst.empty()) return;
    // Bound the temporary storage and coalesce reads of the two short
    // parameter streams. A 4M-weight chunk reads 128 KiB from each stream.
    const size_t chunk = std::min<size_t>(maxChunk, (first % group + dst.size() / 2 + group - 1) / group * group);
    std::vector<uint8_t> weights(chunk);
    std::vector<uint16_t> s(chunk / group), b(chunk / group), values(chunk);
    while (!dst.empty()) {
      const size_t skip = first % group;
      const size_t n = std::min(dst.size() / 2, chunk - skip);
      const size_t groups = (n + skip + group - 1) / group;
      codes.read(first - skip, {weights.data(), groups * group});
      scales.read(first / group * 2, {reinterpret_cast<uint8_t *>(s.data()), groups * 2});
      biases.read(first / group * 2, {reinterpret_cast<uint8_t *>(b.data()), groups * 2});
      for (size_t g = 0; g < groups; ++g) {
        const float scale = widenBfloat16(s[g]), bias = widenBfloat16(b[g]);
        for (size_t j = 0; j < group; ++j) {
          const size_t k = group * g + j;
          const float product = widenBfloat16(roundBfloat16(float(weights[k]) * scale));
          values[k] = roundBfloat16(product + bias);
        }
      }
      std::memcpy(dst.data(), values.data() + skip, n * 2);
      first += n;
      dst = dst.subspan(n * 2);
    }
  }

private:
  using Pair = std::pair<std::string, std::string>;
  SafetensorsCheckpoint &source_;

  void alias(const std::string &src, const std::string &dst, uint64_t first = 0, uint64_t rows = 0) {
    const auto &input = source_.require(src);
    SourceTensor view = input;
    if (input.dtype == "U32") {
      if (!src.ends_with(".weight") || input.shape.size() != 2 || !input.shape[1] || input.shape[1] % 16)
        throw WeightStoreError("expected packed 8-bit MLX matrix: " + src);
      const auto stem = src.substr(0, src.size() - 7);
      const auto &sc = source_.require(stem + ".scales");
      const auto &bs = source_.require(stem + ".biases");
      const auto cols = input.shape[1] * 4;
      if (sc.dtype != "BF16" || bs.dtype != "BF16" || sc.shape != bs.shape ||
          sc.shape != std::vector<uint64_t>{input.shape[0], cols / 64})
        throw WeightStoreError("invalid MLX affine scale or bias: " + src);
      view.shape[1] = cols;
      view.dtype = "BF16";
      view.bytes = input.bytes * 2;
      view.unpack = [&input, &sc, &bs, offset = first * cols](uint64_t at, std::span<uint8_t> bytes) {
        if (at % 2) throw WeightStoreError("unaligned MLX weight read");
        unpack8(input, sc, bs, offset + at / 2, bytes);
      };
    } else if (input.dtype == "F32" && !src.ends_with(".router_biases")) {
      view.bytes = input.bytes / 2;
      view.dtype = "BF16";
      view.unpack = [&input](uint64_t at, std::span<uint8_t> bytes) {
        if (at % 2 || bytes.size() % 2) throw WeightStoreError("unaligned MLX vector read");
        std::vector<float> values(bytes.size() / 2);
        input.read(at * 2, {reinterpret_cast<uint8_t *>(values.data()), bytes.size() * 2});
        for (size_t i = 0; i < values.size(); ++i) {
          const auto bits = roundBfloat16(values[i]);
          std::memcpy(bytes.data() + i * 2, &bits, 2);
        }
      };
    }
    if (rows) {
      if (view.shape.size() == 3 && view.shape.back() == 1 && src.ends_with("conv1d.weight")) view.shape.pop_back();
      if (view.shape.size() != 2 || first > view.shape[0] || rows > view.shape[0] - first || view.dtype != "BF16" ||
          input.dtype == "F32")
        throw WeightStoreError("invalid MLX projection slice: " + src);
      if (!view.unpack) view.offset += first * view.shape[1] * 2;
      view.shape[0] = rows;
      view.bytes = rows * view.shape[1] * 2;
    }
    source_.addView(dst, std::move(view));
  }

  void layer(const std::string &src, const std::string &dst, char op, bool routed, bool predictor) {
    auto names = [&](std::initializer_list<Pair> keys) {
      for (const auto &[a, b] : keys) alias(src + a, dst + b);
    };
    auto residual = [&](const std::string &kind) {
      if (predictor) return;
      const auto a = src + kind + "_wide_residual.", b = dst + kind + "_connection.";
      alias(a + "read_logit", b + "reader.read_logit");
      alias(a + "write_logit", b + "writer.write_logit");
      alias(a + "retention_logit", b + "writer.discount.retention_logit");
    };
    auto split = [&](const std::string &key, std::initializer_list<std::pair<std::string, uint64_t>> parts) {
      const auto record = src + "self_attn." + key + ".weight";
      uint64_t offset = 0;
      for (const auto &[name, rows] : parts) {
        alias(record, dst + "attention." + name + ".weight", offset, rows);
        offset += rows;
      }
      if (source_.require(record).shape[0] != offset) throw WeightStoreError("unexpected number of rows in " + record);
    };
    if (op != '-') {
      residual("attention");
      names({{"input_layernorm.weight", "attention_norm.weight"}, {"self_attn.o_proj.weight", "attention.wo.weight"}});
      if (op == 'M') {
        split("wqkv_gate", {{"wq", 3072}, {"wk", 9216}, {"wv", 4608}, {"wo_gate", 1536}});
        split("conv1d", {{"q_conv1d", 3072}, {"k_conv1d", 9216}, {"v_conv1d", 4608}});
        split("w_decay_beta", {{"w_decay", 24}, {"w_beta", 72}});
        names({{"self_attn.A_log", "attention.decay.A_log"},
               {"self_attn.dt_bias", "attention.decay.dt_bias"},
               {"self_attn.o_norm.weight", "attention.o_norm.weight"}});
      } else {
        split("qkv_proj", {{"wq", 4096}, {"wk", 256}, {"wv", 256}});
        for (auto key : {"k_norm.bias", "k_norm.weight", "q_input_norm.bias", "q_input_norm.weight",
                         "weights_proj.weight", "wk.weight", "wq_b.weight"})
          alias(src + "self_attn.indexer." + key, dst + "attention.indexer." + key);
      }
    }
    if (!routed && op != '-') return;
    names({{"post_attention_layernorm.weight", "ffn_norm.weight"}});
    residual("ffn");
    if (!routed) {
      names({{"mlp.w1.weight", "ffn.ffn.w1.weight"}, {"mlp.w2.weight", "ffn.ffn.w2.weight"}});
      return;
    }
    if (!predictor) alias(src + "mlp.shortcut_wide_residual.read_logit", dst + "shortcut_moe_reader.read_logit");
    alias(src + "mlp.shortcut_norm.weight", dst + "shortcut_moe_pre_norm.weight");
    for (auto key :
         {"gate.weight", "routed_expert_down_proj.weight", "routed_expert_norm.weight", "routed_expert_up_proj.weight",
          "router_biases", "shared_experts.w1.weight", "shared_experts.w2.weight"})
      alias(src + "mlp." + key, dst + key);
    for (auto bank : {"w1.", "w2."}) {
      auto link = [&](const char *suffix) {
        source_.addView(dst + "experts." + bank + suffix, source_.require(src + "mlp.switch_mlp." + bank + suffix));
      };
      link("weight");
      link("scales");
      if (!predictor) link("biases");
    }
  }
};

} // namespace splash::model
