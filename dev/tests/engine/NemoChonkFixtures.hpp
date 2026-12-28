#pragma once

// A small NemoChonk target of seeded values, as llama.cpp's converter, oQ's MLX conversion and Mistral's release write
// it.

#include "GgufFixtures.hpp"
#include "TestCheckpoint.hpp"
#include "model/NemoChonk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::test {

// Six blocks, M- M *E ME *E M-.
[[nodiscard]] constexpr model::NemoChonkSizes nemoChonkFixtureSizes() noexcept {
  return {.family = "NemoChonk fixture",
          .blocks = 6,
          .attention = 0b010100,
          .mixture = 0b011100,
          .dense = 0b100001,
          .contextTokens = 8192,
          .hiddenSize = 768,
          .vocabularySize = 2048,
          .intermediateSize = 1024,
          .deltaHeads = 8,
          .queryHeads = 16,
          .indexerHeads = 4,
          .selectedTokens = 64,
          .experts = 512,
          .expertsPerToken = 4,
          .latentSize = 256,
          .expertIntermediateSize = 256,
          .routedScale = 3.16F};
}
static_assert(nemoChonkFixtureSizes().valid());

// A GGUF's; oQ's, with fused projections, a head's updates side by side and logits; or the release's, which has oQ's
// values in modules of their own, an expert's too, all but the routers' biases in BF16, and numbers its layers by
// sublayer.
enum class NemoChonkFixtureNames : uint8_t { Gguf, OQ, Release };

// The formats of the experts' up and down matrices in a GGUF: two mixtures share theirs, so that they stream. The
// checkpoints hold MXFP4.
[[nodiscard]] constexpr std::pair<uint32_t, uint32_t> nemoChonkExpertFormats(uint32_t block) noexcept {
  return block == 4 ? std::pair{GGUF_FMT_IQ2S, GGUF_FMT_IQ2S} : std::pair{GGUF_FMT_IQ3S, GGUF_FMT_IQ3XXS};
}

// The trunk of a GGUF as releases mix it: of a delta product's inputs the int8 prefill tile takes some, which ones the GPU
// family decides, and it takes the other projections whole.
struct NemoChonkTrunkFormat final {
  std::string_view tensor;
  uint32_t format;
};
inline constexpr NemoChonkTrunkFormat kNemoChonkTrunkFormats[] = {
    {"blk.0.attn_q", GGUF_FMT_IQ3S},     {"blk.0.attn_k", GGUF_FMT_IQ4XS},      {"blk.0.attn_v", GGUF_FMT_IQ3S},
    {"blk.0.attn_gate", GGUF_FMT_Q6K},   {"blk.0.ssm_beta", GGUF_FMT_Q80},      {"blk.0.ssm_alpha", GGUF_FMT_Q80},
    {"blk.0.attn_output", GGUF_FMT_Q80}, {"blk.0.ffn_up", GGUF_FMT_Q80},        {"blk.0.ffn_down", GGUF_FMT_Q80},
    {"blk.2.attn_q", GGUF_FMT_Q80},      {"blk.2.attn_output", GGUF_FMT_Q80},   {"blk.3.attn_q", GGUF_FMT_Q4K},
    {"blk.3.attn_k", GGUF_FMT_IQ2S},     {"blk.3.attn_v", GGUF_FMT_IQ3XXS},     {"blk.3.attn_gate", GGUF_FMT_IQ3XXS},
    {"blk.3.attn_output", GGUF_FMT_Q80}, {"blk.5.attn_output", GGUF_FMT_Q80}};

// The target's tensors, by any names of the same values but for the experts'.
class NemoChonkFixture final {
public:
  explicit NemoChonkFixture(NemoChonkFixtureNames names) : names_(names) {
    const uint64_t hidden = g_.hiddenSize;
    for (uint32_t block = 0; block < g_.layers; ++block) {
      const std::string layer = "layers." + std::to_string(block) + ".";
      const auto sublayer = [](uint32_t number) { return "layers." + std::to_string(number) + "."; };
      prefix_ = {"blk." + std::to_string(block) + ".", "language_model.model." + layer, sublayer(g_.sublayer(block))};
      factors({"hc_attn_read", "attention_wide_residual.read_logit", "attention_connection.reader.read_logit"}, 0.0,
              1.0);
      norm({"attn_norm.weight", "input_layernorm.weight", "attention_norm.weight"}, hidden);
      if (g_.isFullAttentionLayer(block)) attention();
      else deltaProduct();
      write("hc_attn", "attention_wide_residual", "attention_connection");
      if (g_.dense(block)) prefix_.back() = sublayer(g_.sublayer(block) + 1);
      if (g_.mixes(block) || g_.dense(block)) ffn(block);
    }
    prefix_ = {"", "language_model.model.", ""};
    factors({"hc_head_read", "wide_residual_readout.read_logit", "wide_residual_readout.read_logit"}, 0.0, 1.0);
    norm({"output_norm.weight", "norm.weight", "norm.weight"}, hidden);
    matrix({"token_embd", "embed_tokens", "tok_embeddings"}, g_.vocabularySize, hidden, 1.0F);
    prefix_ = {"", "language_model.", ""};
    matrix({"output", "lm_head", "output"}, g_.vocabularySize, hidden);
  }
  // A GGUF's trunk in kNemoChonkTrunkFormats, of random values.
  void mixFormats() {
    for (gguf::Tensor &tensor : gguf)
      for (const auto &[name, format] : kNemoChonkTrunkFormats) {
        if (tensor.name != std::string(name) + ".weight") continue;
        tensor.type = kQuantFormats[format].ggml_type;
        tensor.data = randomRows(format, tensor.dims[1], tensor.dims[0], rng_);
      }
  }
  // `extraBlocks` are the multi-token prediction's, after the target's.
  [[nodiscard]] static std::vector<gguf::Key> keys(uint32_t extraBlocks = 0) {
    const model::NemoChonkLayout g{nemoChonkFixtureSizes()};
    const std::string arch(model::NemoChonkLayout::ggufArchitecture);
    std::vector<gguf::Key> keys{gguf::stringKey("general.architecture", arch)};
    const auto key = [&](const std::string &name, uint32_t value) {
      keys.push_back(gguf::uint32Key(arch + "." + name, value));
    };
    const auto real = [&](const std::string &name, float value) {
      keys.push_back(gguf::float32Key(arch + "." + name, value));
    };
    const auto blocks = [&](const char *name, uint64_t mask, uint32_t value) {
      std::vector<int32_t> values;
      for (uint32_t block = 0; block < g.layers; ++block) values.push_back(int32_t(mask >> block & 1 ? value : 0));
      values.resize(g.layers + extraBlocks, 1);
      keys.push_back(gguf::int32ArrayKey(arch + "." + name, values));
    };
    key("block_count", g.layers + extraBlocks);
    if (extraBlocks) key("nextn_predict_layers", extraBlocks);
    key("context_length", g.nativeContextTokens);
    key("vocab_size", g.vocabularySize);
    key("embedding_length", g.hiddenSize);
    blocks("feed_forward_length", g.sizes.dense, g.intermediateSize);
    key("attention.head_count", g.attentionQueryHeads);
    blocks("attention.head_count_kv", g.sizes.attention, 1);
    key("attention.key_length", 256);
    key("attention.value_length", 256);
    real("attention.layer_norm_rms_epsilon", 1e-5F);
    real("attention.layer_norm_epsilon", 1e-6F);
    key("attention.indexer.head_count", g.indexerHeads);
    key("attention.indexer.key_length", 128);
    key("attention.indexer.top_k", g.sizes.selectedTokens);
    key("ssm.conv_kernel", 4);
    key("ssm.group_count", g.sizes.deltaHeads);
    key("ssm.time_step_rank", g.sizes.deltaHeads);
    key("ssm.state_size", 128);
    key("ssm.inner_size", 64 * g.sizes.deltaHeads);
    key("hyper_connection.count", 3);
    key("expert_count", g.experts);
    key("expert_used_count", g.expertsPerToken);
    key("expert_shared_count", 1);
    blocks("expert_feed_forward_length", g.sizes.mixture, g.expertIntermediateSize);
    key("moe_latent_size", g.sizes.latentSize);
    key("expert_gating_func", 2);
    keys.push_back(gguf::boolKey(arch + ".expert_weights_norm", true));
    real("expert_weights_scale", g.expertRoutedScale);
    keys.push_back(gguf::stringKey(arch + ".router_bias_space", "score"));
    return keys;
  }

  std::vector<gguf::Tensor> gguf;
  std::vector<SyntheticTensor> checkpoint;

private:
  using Values = std::vector<float>;
  using Names = std::array<std::string, 3>; // by NemoChonkFixtureNames

  [[nodiscard]] bool by(NemoChonkFixtureNames names) const noexcept { return names_ == names; }

  // Exact in bf16, in mean +- size.
  Values draw(uint64_t count, float size, float mean = 0.0F) {
    Values values(count);
    for (float &value : values)
      value = gguf_reference::bf2f(gguf_reference::f2bf(mean + float(int32_t(rng_())) * 0x1p-31F * size));
    return values;
  }
  static Values joined(std::initializer_list<Values> parts) {
    Values all;
    for (const Values &part : parts) all.insert(all.end(), part.begin(), part.end());
    return all;
  }
  // From a head's updates side by side to all heads of one update after another.
  [[nodiscard]] Values byUpdate(const Values &values) const {
    if (!by(NemoChonkFixtureNames::Gguf)) return values;
    const uint64_t heads = g_.sizes.deltaHeads, count = values.size() / heads / DELTA_PRODUCT_UPDATES;
    Values result;
    for (uint64_t update = 0; update < DELTA_PRODUCT_UPDATES; ++update)
      for (uint64_t head = 0; head < heads; ++head) {
        const auto from = values.begin() + int64_t((head * DELTA_PRODUCT_UPDATES + update) * count);
        result.insert(result.end(), from, from + int64_t(count));
      }
    return result;
  }

  // `shape` as a checkpoint states it; `float32` in a GGUF and in a checkpoint.
  void add(const Names &names, std::vector<uint64_t> shape, const Values &values, std::array<bool, 2> float32) {
    const std::string name = prefix_[size_t(names_)] + names[size_t(names_)];
    const bool isGguf = by(NemoChonkFixtureNames::Gguf),
               wide = float32[isGguf ? 0 : 1] &&
                      (!by(NemoChonkFixtureNames::Release) || names.back() == "router_biases");
    std::vector<uint8_t> bytes(values.size() * (wide ? 4 : 2));
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t half = gguf_reference::f2bf(values[i]);
      if (wide) std::memcpy(bytes.data() + 4 * i, &values[i], 4);
      else std::memcpy(bytes.data() + 2 * i, &half, 2);
    }
    if (!isGguf) return checkpoint.push_back({name, wide ? "F32" : "BF16", std::move(shape), std::move(bytes)});
    std::vector<uint64_t> dims(shape.rbegin(), shape.rend());
    gguf.push_back({name, std::move(dims), wide ? model::ggml::kF32 : model::ggml::kBF16, std::move(bytes)});
  }
  void add(Names names, uint64_t columns, const Values &values, bool ggufFloat32 = false) {
    for (std::string &name : names) name += ".weight";
    add(names, {values.size() / columns, columns}, values, {ggufFloat32, false});
  }
  // Of outputs of about 1 for inputs of 1.
  Values rows(uint64_t outputs, uint64_t inputs) { return draw(outputs * inputs, std::sqrt(3.0F / float(inputs))); }
  void matrix(const Names &names, uint64_t outputs, uint64_t inputs, float size = 0.0F, bool ggufFloat32 = false) {
    add(names, inputs, size > 0.0F ? draw(outputs * inputs, size) : rows(outputs, inputs), ggufFloat32);
  }
  void norm(const Names &names, uint64_t width, float mean = 1.0F) {
    add(names, {width}, draw(width, 0.25F, mean), {true, false});
  }
  // offset + factor sigmoid(x), or x in a checkpoint.
  Values logistic(double offset, double factor) {
    Values values = draw(3, 2.0F, -1.0F);
    if (by(NemoChonkFixtureNames::Gguf))
      for (float &value : values) value = float(offset + factor / (1.0 + std::exp(-double{value})));
    return values;
  }
  void factors(Names names, double offset, double factor) {
    names[0] += ".weight";
    add(names, {3}, logistic(offset, factor), {true, true});
  }
  void write(const std::string &gguf, const std::string &checkpoint, const std::string &release) {
    const Values keep = logistic(0.9, 0.1);
    if (by(NemoChonkFixtureNames::Gguf))
      add({gguf + "_mix.weight"}, {3, 3}, {keep[0], 0, 0, 0, keep[1], 0, 0, 0, keep[2]}, {true, true});
    else
      add({"", checkpoint + ".retention_logit", release + ".writer.discount.retention_logit"}, {3}, keep, {true, true});
    factors({gguf + "_write", checkpoint + ".write_logit", release + ".writer.write_logit"}, 0.0, 2.0);
  }

  void deltaProduct() {
    const uint64_t hidden = g_.hiddenSize, heads = g_.sizes.deltaHeads, taps = 4, output = heads * DELTA_PRODUCT_VALUE;
    const uint64_t queries = heads * DELTA_PRODUCT_KEY, keys = 3 * queries, values = 3 * output;
    const Values q = rows(queries, hidden), k = byUpdate(rows(keys, hidden)), v = byUpdate(rows(values, hidden)),
                 z = rows(output, hidden), beta = byUpdate(rows(3 * heads, hidden)), alpha = rows(heads, hidden);
    if (by(NemoChonkFixtureNames::OQ)) {
      add({"", "self_attn.wqkv_gate"}, hidden, joined({q, k, v, z}));
      add({"", "self_attn.w_decay_beta"}, hidden, joined({alpha, beta}));
    } else {
      add({"attn_q", "", "attention.wq"}, hidden, q);
      add({"attn_k", "", "attention.wk"}, hidden, k);
      add({"attn_v", "", "attention.wv"}, hidden, v);
      add({"attn_gate", "", "attention.wo_gate"}, hidden, z);
      add({"ssm_beta", "", "attention.w_beta"}, hidden, beta);
      add({"ssm_alpha", "", "attention.w_decay"}, hidden, alpha);
    }
    // The queries', keys' and values' filters.
    const std::array<Values, 3> filters{draw(queries * taps, 0.5F), byUpdate(draw(keys * taps, 0.5F)),
                                        byUpdate(draw(values * taps, 0.5F))};
    if (by(NemoChonkFixtureNames::Release)) {
      for (size_t part = 0; part < filters.size(); ++part)
        add({"", "", std::string("attention.") + "qkv"[part] + "_conv1d"}, taps, filters[part]);
    } else {
      const Values taken = joined({filters[0], filters[1], filters[2]});
      std::vector<uint64_t> shape{taken.size() / taps, taps};
      if (by(NemoChonkFixtureNames::OQ)) shape.push_back(1);
      add({"ssm_conv1d.weight", "self_attn.conv1d.weight"}, shape, taken, {true, false});
    }
    // The last head keeps nothing: its decay is 0.
    Values decay = draw(heads, 2.0F, -3.0F);
    decay.back() = 8.0F;
    if (by(NemoChonkFixtureNames::Gguf))
      for (float &value : decay) value = float(-std::exp(double{value}));
    add({"ssm_a.weight", "self_attn.A_log", "attention.decay.A_log"}, {heads}, decay, {true, true});
    add({"ssm_dt.bias", "self_attn.dt_bias", "attention.decay.dt_bias"}, {heads}, draw(heads, 1.0F), {true, true});
    norm({"ssm_norm.weight", "self_attn.o_norm.weight", "attention.o_norm.weight"}, output);
    matrix({"attn_output", "self_attn.o_proj", "attention.wo"}, hidden, output);
  }

  void attention() {
    const uint64_t hidden = g_.hiddenSize, queries = g_.attentionWidth;
    const Values q = rows(queries, hidden), k = rows(256, hidden), v = rows(256, hidden);
    if (by(NemoChonkFixtureNames::OQ)) {
      add({"", "self_attn.qkv_proj"}, hidden, joined({q, k, v}));
    } else {
      add({"attn_q", "", "attention.wq"}, hidden, q);
      add({"attn_k", "", "attention.wk"}, hidden, k);
      add({"attn_v", "", "attention.wv"}, hidden, v);
    }
    const auto indexer = [](const std::string &gguf, const std::string &other) -> Names {
      return {"indexer." + gguf, "self_attn.indexer." + other, "attention.indexer." + other};
    };
    norm(indexer("q_norm.weight", "q_input_norm.weight"), hidden);
    norm(indexer("q_norm.bias", "q_input_norm.bias"), hidden, 0.0F);
    matrix(indexer("attn_q_b", "wq_b"), g_.indexerHeads * 128, hidden);
    matrix(indexer("attn_k", "wk"), 128, hidden);
    norm(indexer("k_norm.weight", "k_norm.weight"), 128);
    norm(indexer("k_norm.bias", "k_norm.bias"), 128, 0.0F);
    matrix(indexer("proj", "weights_proj"), g_.indexerHeads, hidden, 0.0F, true);
    matrix({"attn_output", "self_attn.o_proj", "attention.wo"}, hidden, queries);
  }

  void ffn(uint32_t block) {
    const uint64_t hidden = g_.hiddenSize, latent = g_.sizes.latentSize, experts = g_.experts;
    factors({"hc_ffn_read", "ffn_wide_residual.read_logit", "ffn_connection.reader.read_logit"}, 0.0, 1.0);
    norm({"ffn_norm.weight", "post_attention_layernorm.weight", "ffn_norm.weight"}, hidden);
    write("hc_ffn", "ffn_wide_residual", "ffn_connection");
    const bool mixes = g_.mixes(block);
    const std::string gguf = mixes ? "_shexp" : "", mlp = mixes ? "mlp.shared_experts." : "mlp.",
                      release = mixes ? "shared_experts." : "ffn.ffn.";
    const uint64_t width = mixes ? g_.expertIntermediateSize : g_.intermediateSize;
    matrix({"ffn_up" + gguf, mlp + "w1", release + "w1"}, width, hidden);
    matrix({"ffn_down" + gguf, mlp + "w2", release + "w2"}, hidden, width);
    if (!mixes) return;
    factors({"hc_moe_read", "mlp.shortcut_wide_residual.read_logit", "shortcut_moe_reader.read_logit"}, 0.0, 1.0);
    norm({"ffn_pre_exp_norm.weight", "mlp.shortcut_norm.weight", "shortcut_moe_pre_norm.weight"}, hidden);
    matrix({"ffn_latent_down", "mlp.routed_expert_down_proj", "routed_expert_down_proj"}, latent, hidden);
    matrix({"ffn_latent_up", "mlp.routed_expert_up_proj", "routed_expert_up_proj"}, hidden, latent);
    norm({"ffn_routed_norm.weight", "mlp.routed_expert_norm.weight", "routed_expert_norm.weight"}, latent);
    // The bias sets experts apart past what their small scores move, so that rounding cannot change a selection.
    matrix({"ffn_gate_inp", "mlp.gate", "gate"}, experts, hidden, 0.1F * std::sqrt(3.0F / float(hidden)), true);
    Values bias(experts);
    for (uint64_t expert = 0; expert < experts; ++expert)
      bias[expert] = 0.125F * float((expert * 37 + block) % experts);
    add({"exp_probs_b.bias", "mlp.router_biases", "router_biases"}, {experts}, bias, {true, true});
    const auto [up, down] = nemoChonkExpertFormats(block);
    expertMatrices("ffn_up_exps.weight", "w1", up, g_.expertIntermediateSize, latent, 2 * block);
    expertMatrices("ffn_down_exps.weight", "w2", down, latent, g_.expertIntermediateSize, 2 * block + 1);
  }

  // Random blocks whose scales give a matrix's magnitudes.
  static std::vector<uint8_t> randomRows(uint32_t format, uint64_t rows, uint64_t inputs, std::mt19937 &rng) {
    const auto native = gguf_reference::Fmt(format);
    const auto blocks = [&](uint64_t count, float scale) {
      return gguf_reference::makeNative(native, uint32_t(count), uint32_t(inputs), rng,
                                        [&] { return gguf_reference::f2h(scale); });
    };
    Values unit(inputs);
    gguf_reference::rowValues(native, blocks(1, 1.0F).data(), uint32_t(inputs), unit.data());
    double squares = 0.0;
    for (const float value : unit) squares += double{value} * value;
    return blocks(rows, float(1.0 / std::sqrt(squares)));
  }
  void expertMatrices(const std::string &gguf, const std::string &module, uint32_t format, uint64_t outputs,
                      uint64_t inputs, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint64_t matrices = g_.experts * outputs;
    if (!by(NemoChonkFixtureNames::Gguf)) {
      std::vector<uint8_t> codes(matrices * inputs / 2);
      for (uint8_t &byte : codes) byte = uint8_t(rng());
      // A code's magnitude is at most 6.
      const int exponent = 127 + std::ilogb(1.0F / std::sqrt(float(inputs)) / 3.0F);
      if (by(NemoChonkFixtureNames::Release)) {
        const uint64_t bytes = outputs * inputs / 2;
        for (uint64_t expert = 0; expert < g_.experts; ++expert) {
          const std::string name = prefix_.back() + "experts." + std::to_string(expert) + "." + module;
          const auto first = codes.begin() + int64_t(expert * bytes);
          checkpoint.push_back({name + ".weight", "U8", {outputs, inputs / 2}, {first, first + int64_t(bytes)}});
          checkpoint.push_back({name + ".weight_scale", "U8", {outputs, inputs / 32},
                                std::vector<uint8_t>(outputs * inputs / 32, uint8_t(exponent))});
        }
        return;
      }
      const std::string name = prefix_[size_t(names_)] + "mlp.switch_mlp." + module;
      checkpoint.push_back({name + ".weight", "U32", {g_.experts, outputs, inputs / 8}, std::move(codes)});
      checkpoint.push_back({name + ".scales", "U8", {g_.experts, outputs, inputs / 32},
                            std::vector<uint8_t>(matrices * inputs / 32, uint8_t(exponent))});
      return;
    }
    this->gguf.push_back({prefix_[0] + gguf, {inputs, outputs, g_.experts}, kQuantFormats[format].ggml_type,
                          randomRows(format, matrices, inputs, rng)});
  }

  NemoChonkFixtureNames names_;
  model::NemoChonkLayout g_{nemoChonkFixtureSizes()};
  Names prefix_;
  std::mt19937 rng_{1};
};

// The target directory of an installed model, with `mixed` a GGUF's trunk in the formats of releases.
inline void writeNemoChonkFixture(const std::filesystem::path &directory, NemoChonkFixtureNames names,
                                  bool mixed = false) {
  NemoChonkFixture fixture(names);
  if (mixed) fixture.mixFormats();
  if (names != NemoChonkFixtureNames::Gguf)
    return writeSyntheticShard(directory / "model.safetensors", fixture.checkpoint);
  std::filesystem::create_directories(directory);
  writeFile(directory / "nemochonk-fixture.gguf", gguf::file(NemoChonkFixture::keys(), fixture.gguf));
}

} // namespace splash::test
