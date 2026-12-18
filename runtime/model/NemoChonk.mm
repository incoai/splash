#include "model/NemoChonk.hpp"

#include "model/LatentExpertStore.hpp"
#include "model/Model.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/SparseSelect.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

constexpr std::string_view kLayers = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

struct Delta final {
  TextMatrix input, output;
  ops::DeltaProductWeights weights;
};

struct Mixer final {
  ops::WideReader reader;
  ops::WideWriter writer;
  std::variant<Delta, ops::SparseWeights> attention;
};

struct Shortcut final {
  ops::WideReader reader;
  ops::LatentWeights weights;
};

struct FeedForward final {
  ops::WideReader reader;
  ops::WideWriter writer;
  TextMatrix up, down;
  std::optional<Shortcut> shortcut;
};

struct Layer final {
  std::optional<Mixer> mixer;
  std::optional<FeedForward> ffn;
};

struct Weights final {
  MetalBuffer embedding;
  std::vector<Layer> layers;
  ops::WideReader readout;
  TextMatrix output;
  ops::DraftHeadMatrix draftOutput;
  ops::PredictionWeights predictor;
};

void checkParameters(const std::filesystem::path &directory, bool vision) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@((directory / "params.json").c_str())];
    id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![root isKindOfClass:NSDictionary.class]) throw WeightStoreError("invalid Nano params.json");
    auto section = [&](NSString *key) -> NSDictionary * {
      if (![root[key] isKindOfClass:NSDictionary.class]) throw WeightStoreError("missing Nano configuration");
      return root[key];
    };
    if (vision) {
      NSDictionary *v = section(@"vision_encoder");
      if (![v[@"image_token_id"] isEqual:@10] || ![v[@"image_break_token_id"] isEqual:@12] ||
          ![v[@"image_end_token_id"] isEqual:@13] || ![v[@"patch_size"] isEqual:@(ops::Pixtral::patch)] ||
          ![v[@"hidden_size"] isEqual:@(ops::Pixtral::hidden)] || ![v[@"num_hidden_layers"] isEqual:@30] ||
          ![v[@"num_attention_heads"] isEqual:@16] || ![v[@"intermediate_size"] isEqual:@(ops::Pixtral::intermediate)] ||
          ![v[@"max_image_size"] isEqual:@1540] || ![v[@"mm_projector_id"] isEqual:@"patch_merge"] ||
          ![v[@"spatial_merge_size"] isEqual:@2] || ![v[@"rope_theta"] isEqual:@10000] ||
          ![v[@"add_pre_mm_projector_layer_norm"] isEqual:@YES] || ![v[@"adapter_bias"] isEqual:@NO] ||
          ![v[@"projector_gelu_tanh_approximate"] isEqual:@YES])
        throw WeightStoreError("unsupported Pixtral configuration");
    }
    NSDictionary *index = section(@"dsa"), *delta = section(@"gdp"), *moe = section(@"moe");
    NSDictionary *mtp = section(@"mtp");
    id mtpIndex = mtp[@"dsa"];
    if (![mtpIndex isKindOfClass:NSDictionary.class] || ![mtp[@"n_layers"] isEqual:@1] ||
        ![mtp[@"depth"] isEqual:@(NemoChonk::predictionDepth)] || ![mtp[@"is_moe"] isEqual:@YES] ||
        ![mtp[@"norm_strategy"] isEqual:@"megatron"] || ![mtp[@"target_activation_layers"] isEqual:@"-1"] ||
        ![mtp[@"shortcut_moe"] isEqual:@YES] || ![mtp[@"nope"] isEqual:@"nope"] ||
        ![mtpIndex[@"fp8_kv_cache"] isEqual:@NO] || ![mtpIndex[@"fp8_indexer"] isEqual:@YES] ||
        ![mtpIndex[@"topk"] isEqual:@(SPARSE_KEYS)] || ![mtpIndex[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] ||
        ![mtpIndex[@"n_heads"] isEqual:@(SPARSE_INDEX_HEADS)] || ![mtpIndex[@"norm_eps"] isEqual:@1e-6])
      throw WeightStoreError("unsupported Nano predictor configuration");
    if (![root[@"dim"] isEqual:@(WIDE_WIDTH)] || ![root[@"vocab_size"] isEqual:@(NemoChonk::vocabulary)] ||
        ![root[@"n_layers"] isEqual:@(kLayers.size())] || ![root[@"hybrid_layer_pattern"] isEqual:@(kLayers.data())] ||
        ![root[@"max_position_embeddings"] isEqual:@(NemoChonk::maximumContext)] ||
        ![root[@"head_dim"] isEqual:@(SPARSE_MQA_WIDTH)] || ![root[@"n_heads"] isEqual:@(SPARSE_QUERY_HEADS)] ||
        ![root[@"n_kv_heads"] isEqual:@1] || ![root[@"nope"] isEqual:@"nope"] ||
        ![root[@"norm_eps"] isEqual:@1e-5] || ![root[@"squared_relu_tanh_clamp_scale"] isEqual:@16] ||
        ![index[@"topk"] isEqual:@(SPARSE_KEYS)] || ![index[@"n_heads"] isEqual:@(SPARSE_INDEX_HEADS)] ||
        ![index[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] || ![index[@"norm_eps"] isEqual:@1e-6] ||
        ![index[@"fp8_indexer"] isEqual:@YES] || ![index[@"fp8_kv_cache"] isEqual:@YES] ||
        ![delta[@"num_householder"] isEqual:@(GDP_STEPS)] || ![delta[@"conv_kernel_size"] isEqual:@(GDP_TAPS)] ||
        ![delta[@"n_qk_heads"] isEqual:@(GDP_HEADS)] || ![delta[@"n_v_heads"] isEqual:@(GDP_HEADS)] ||
        ![delta[@"qk_head_dim"] isEqual:@(GDP_KEY)] || ![delta[@"v_head_dim"] isEqual:@(GDP_VALUE)] ||
        ![moe[@"num_experts"] isEqual:@(LATENT_EXPERTS)] || ![moe[@"num_experts_per_tok"] isEqual:@(LATENT_ROUTES)] ||
        ![moe[@"expert_latent_dim"] isEqual:@(LATENT_WIDTH)] || ![moe[@"expert_hidden_dim"] isEqual:@(LATENT_HIDDEN)] ||
        ![moe[@"routed_scale"] isEqual:@3.16] || ![moe[@"shortcut_moe_pos1"] isEqual:@YES])
      throw WeightStoreError("unsupported Nano checkpoint geometry");
  }
}

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, std::string_view label) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
}

// Inspection and loading walk the same tensor manifest. Only the latter
// allocates Metal buffers and reads payloads.
class Loader final {
public:
  Loader(const SafetensorsCheckpoint &source, WeightImages *storage, MetalBackend *backend = nullptr,
         bool quantizeTrunk = false, std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr)
      : source_(source), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources) {}

  Layer loadLayer(size_t i) const {
    const std::string p = "layers." + std::to_string(i) + ".";
    Layer layer;
    if (kLayers[i] != '-') {
      auto &m = layer.mixer.emplace();
      m.reader = reader(p + "attention_connection.reader.", p + "attention_norm.");
      m.writer = writer(p + "attention_connection.writer.");
      if (kLayers[i] == 'M') m.attention = delta(p + "attention.");
      else m.attention = sparse(p + "attention.");
    }
    const bool routed = i + 1 < kLayers.size() && kLayers[i + 1] == 'E';
    if (kLayers[i] == '-' || routed) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(p + "ffn_connection.reader.", p + "ffn_norm.");
      ffn.writer = writer(p + "ffn_connection.writer.");
      const auto f = p + (routed ? "shared_experts." : "ffn.ffn.");
      const uint32_t hidden = routed ? LATENT_HIDDEN : 12288;
      ffn.up = trunkMatrix(f + "w1", hidden, WIDE_WIDTH);
      ffn.down = trunkMatrix(f + "w2", WIDE_WIDTH, hidden);
      if (routed)
        ffn.shortcut = Shortcut{reader(p + "shortcut_moe_reader.", p + "shortcut_moe_pre_norm."), latent(p)};
    }
    return layer;
  }

  ops::PixtralWeights vision() const {
    ops::PixtralWeights result;
    constexpr uint32_t width = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = tensor("vision_encoder.patch_conv.weight", {width, 3, 14, 14});
    result.inputNorm = tensor("vision_encoder.ln_pre.weight", {width});
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
      auto attention = [&](const char *name) { return tensor(p + "attention." + name + ".weight", {width, width}); };
      result.blocks[i] = {tensor(p + "attention_norm.weight", {width}),
                          attention("wq"), attention("wk"), attention("wv"), attention("wo"),
                          tensor(p + "ffn_norm.weight", {width}),
                          tensor(p + "feed_forward.w1.weight", {ff, width}),
                          tensor(p + "feed_forward.w3.weight", {ff, width}),
                          tensor(p + "feed_forward.w2.weight", {width, ff})};
    }
    result.mergerNorm = tensor("pre_mm_projector_norm.weight", {width});
    result.merge = tensor("patch_merger.merging_layer.weight", {width, width * 4});
    result.adaptIn = tensor("vision_language_adapter.w_in.weight", {WIDE_WIDTH, width});
    result.adaptOut = tensor("vision_language_adapter.w_out.weight", {WIDE_WIDTH, WIDE_WIDTH});
    source_.checkUnchanged();
    return result;
  }

  Weights load() const {
    Weights result;
    result.embedding = tensor("tok_embeddings.weight", {NemoChonk::vocabulary, WIDE_WIDTH});
    for (size_t i = 0; i < kLayers.size(); ++i) {
      if (kLayers[i] == 'E') continue;
      result.layers.push_back(loadLayer(i));
    }
    result.readout = reader("wide_residual_readout.", "norm.");
    result.output = matrix("output", NemoChonk::vocabulary, WIDE_WIDTH);
    result.draftOutput = draftHead("output", NemoChonk::vocabulary, WIDE_WIDTH);
    const std::string p = "mtp_layers.0.";
    auto norm = [&](const std::string &name) { return tensor(name + ".weight", {WIDE_WIDTH}); };
    result.predictor = {norm("mtp_norm_e"), norm("mtp_norm_h"), trunkMatrix("mtp_linear", WIDE_WIDTH, 2 * WIDE_WIDTH),
                        norm(p + "attention_norm"), norm(p + "shortcut_moe_pre_norm"), norm(p + "ffn_norm"),
                        norm("mtp_norm"), sparse(p + "attention."),
                        trunkMatrix(p + "shared_experts.w1", LATENT_HIDDEN, WIDE_WIDTH),
                        trunkMatrix(p + "shared_experts.w2", WIDE_WIDTH, LATENT_HIDDEN), latent(p)};
    source_.checkUnchanged();
    return result;
  }

private:
  const SafetensorsCheckpoint &source_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;

  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape, const char *type) const {
    const auto &t = source_.require(name);
    if (t.dtype != type || t.shape != shape) throw WeightStoreError("unexpected type or shape for " + name);
    return t;
  }

  MetalBuffer tensor(const std::string &name, const std::vector<uint64_t> &shape, const char *type = "BF16") const {
    const auto &t = require(name, shape, type);
    if (!storage_) return {};
    return storage_->loadBuffer(name, t.bytes, [&t](std::span<uint8_t> bytes, const MetalBuffer &) {
      t.read(0, bytes);
      t.file->checkUnchanged();
    });
  }

  TextMatrix matrix(const std::string &name, uint32_t out, uint32_t in) const {
    return {tensor(name + ".weight", {out, in}), out, in};
  }

  TextMatrix quantizeQ8Parts(const std::string &label, std::span<const SourceTensor *const> parts, uint32_t totalRows,
                             uint32_t in) const {
    if (!storage_) return {{}, totalRows, in};
    const uint64_t codeBytes = uint64_t{totalRows} * in;
    const uint64_t scaleBytes = uint64_t{totalRows} * (in / 32u) * 2u;
    std::vector<const SourceTensor *> list(parts.begin(), parts.end());
    auto combined = storage_->loadBuffer(
        label, codeBytes + scaleBytes,
        [list = std::move(list), totalRows, in, codeBytes, &source = source_](std::span<uint8_t> data,
                                                                               const MetalBuffer &) {
          std::vector<uint16_t> raw(uint64_t{totalRows} * in, 0u);
          uint64_t offBytes = 0;
          for (const auto *part : list) {
            part->read(0, {reinterpret_cast<uint8_t *>(raw.data()) + offBytes, part->bytes});
            offBytes += part->bytes;
          }
          source.checkUnchanged();
          auto *codes = reinterpret_cast<int8_t *>(data.data());
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto quantizeRows = [&](uint32_t rBegin, uint32_t rEnd) {
            for (uint32_t r = rBegin; r < rEnd; ++r) {
              const uint16_t *src = raw.data() + uint64_t{r} * in;
              int8_t *dstCode = codes + uint64_t{r} * in;
              uint16_t *dstScale = scales + uint64_t{r} * blocks;
              for (uint32_t b = 0; b < blocks; ++b) {
                float vals[32];
                float maxAbs = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) {
                  const uint32_t u = uint32_t{src[b * 32 + k]} << 16;
                  float f;
                  std::memcpy(&f, &u, sizeof(f));
                  vals[k] = f;
                  const float a = std::fabs(f);
                  if (a > maxAbs) maxAbs = a;
                }
                const float rawScale = maxAbs / 127.0f;
                uint32_t su;
                std::memcpy(&su, &rawScale, sizeof(su));
                su += 0x7fffu + ((su >> 16) & 1u);
                const uint16_t bfScale = static_cast<uint16_t>(su >> 16);
                dstScale[b] = bfScale;
                const uint32_t rsu = uint32_t{bfScale} << 16;
                float roundedScale;
                std::memcpy(&roundedScale, &rsu, sizeof(roundedScale));
                const float inv = roundedScale > 0.0f ? 1.0f / roundedScale : 0.0f;
                int8_t *outBlk = dstCode + b * 32;
                for (uint32_t k = 0; k < 32; ++k)
                  outBlk[k] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(vals[k] * inv)), -127, 127));
              }
            }
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (totalRows + workers - 1u) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t b = w * chunk, e = std::min(totalRows, b + chunk);
            if (b < e) threads.emplace_back(quantizeRows, b, e);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), totalRows, in, backend_->view(combined, codeBytes, scaleBytes)};
  }

  TextMatrix trunkMatrix(const std::string &name, uint32_t out, uint32_t in) const {
    if (!quantizeTrunk_) return matrix(name, out, in);
    const auto *t = &require(name + ".weight", {out, in}, "BF16");
    const std::array<const SourceTensor *, 1> parts{t};
    return quantizeQ8Parts(name + ".q8", parts, out, in);
  }

  ops::DraftHeadMatrix draftHead(const std::string &name, uint32_t out, uint32_t in) const {
    const auto &t = require(name + ".weight", {out, in}, "BF16");
    if (!storage_) return {{}, {}, out, in};
    const uint64_t codeBytes = uint64_t{out} * (in / 2);
    const uint64_t scaleBytes = uint64_t{out} * (in / 32) * 2;
    auto combined = storage_->loadBuffer(
        name + ".draft_q4", codeBytes + scaleBytes,
        [&t, out, in, codeBytes](std::span<uint8_t> data, const MetalBuffer &) {
          std::vector<uint16_t> raw(uint64_t{out} * in);
          t.read(0, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2});
          t.file->checkUnchanged();
          auto *codes = data.data();
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto quantizeRows = [&](uint32_t rBegin, uint32_t rEnd) {
            for (uint32_t r = rBegin; r < rEnd; ++r) {
              const uint16_t *src = raw.data() + uint64_t{r} * in;
              uint8_t *dstCode = codes + uint64_t{r} * (in / 2);
              uint16_t *dstScale = scales + uint64_t{r} * blocks;
              for (uint32_t b = 0; b < blocks; ++b) {
                float vals[32];
                float maxAbs = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) {
                  uint32_t u = uint32_t{src[b * 32 + k]} << 16;
                  float f;
                  std::memcpy(&f, &u, sizeof(f));
                  vals[k] = f;
                  const float a = std::fabs(f);
                  if (a > maxAbs) maxAbs = a;
                }
                const float scale = maxAbs / 7.0f;
                uint32_t su;
                std::memcpy(&su, &scale, sizeof(su));
                su += 0x7fffu + ((su >> 16) & 1u);
                dstScale[b] = static_cast<uint16_t>(su >> 16);
                const float inv = maxAbs > 0.0f ? 7.0f / maxAbs : 0.0f;
                uint8_t *outBlk = dstCode + b * 16;
                for (uint32_t k = 0; k < 16; ++k) {
                  const int q0 = std::clamp<int>(static_cast<int>(std::lround(vals[2 * k] * inv)), -7, 7) + 8;
                  const int q1 = std::clamp<int>(static_cast<int>(std::lround(vals[2 * k + 1] * inv)), -7, 7) + 8;
                  outBlk[k] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
              }
            }
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (out + workers - 1) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t b = w * chunk, e = std::min(out, b + chunk);
            if (b < e) threads.emplace_back(quantizeRows, b, e);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), backend_->view(combined, codeBytes, scaleBytes), out, in};
  }

  ops::WideReader reader(const std::string &p, const std::string &norm) const {
    return {tensor(p + "read_logit", {3}), tensor(norm + "weight", {WIDE_WIDTH})};
  }

  ops::WideWriter writer(const std::string &p) const {
    return {tensor(p + "write_logit", {3}), tensor(p + "discount.retention_logit", {3})};
  }

  Delta delta(const std::string &p) const {
    Delta result;
    std::array<const SourceTensor *, 6> parts{};
    for (uint32_t j = 0; j < 3; ++j) {
      const auto width = ops::DeltaProduct::widths[j];
      const char key = "qkv"[j];
      parts[j] = &require(p + "w" + key + ".weight", {width, WIDE_WIDTH}, "BF16");
      result.weights.convolution[j] = tensor(p + key + "_conv1d.weight", {width, GDP_TAPS});
    }
    parts[3] = &require(p + "wo_gate.weight", {GDP_OUTPUT, WIDE_WIDTH}, "BF16");
    parts[4] = &require(p + "w_beta.weight", {GDP_HEADS * GDP_STEPS, WIDE_WIDTH}, "BF16");
    parts[5] = &require(p + "w_decay.weight", {GDP_HEADS, WIDE_WIDTH}, "BF16");
    if (quantizeTrunk_) {
      result.input = quantizeQ8Parts(p + "in_proj.q8", parts, GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else if (storage_) {
      const uint64_t packedBytes = uint64_t{GDP_PACKED_WIDTH} * WIDE_WIDTH * 2;
      result.input = {
          storage_->loadBuffer(p + "in_proj.weight", packedBytes,
                               [parts, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
                                 uint64_t off = 0;
                                 for (const auto *part : parts) {
                                   part->read(0, data.subspan(off, part->bytes));
                                   off += part->bytes;
                                 }
                                 std::memset(data.data() + off, 0, data.size() - off);
                                 source.checkUnchanged();
                               }),
          GDP_PACKED_WIDTH, WIDE_WIDTH};
    } else {
      result.input = {{}, GDP_PACKED_WIDTH, WIDE_WIDTH};
    }
    result.weights.logA = tensor(p + "decay.A_log", {GDP_HEADS});
    result.weights.bias = tensor(p + "decay.dt_bias", {GDP_HEADS});
    result.weights.norm = tensor(p + "o_norm.weight", {GDP_OUTPUT});
    result.output = trunkMatrix(p + "wo", WIDE_WIDTH, GDP_OUTPUT);
    return result;
  }

  MetalBuffer concatBf16(const std::string &label, std::span<const SourceTensor *const> parts) const {
    if (!storage_) return {};
    uint64_t total = 0;
    for (const auto *part : parts) total += part->bytes;
    std::vector<const SourceTensor *> list(parts.begin(), parts.end());
    return storage_->loadBuffer(label, total, [list = std::move(list), &source = source_](std::span<uint8_t> data,
                                                                                           const MetalBuffer &) {
      uint64_t off = 0;
      for (const auto *part : list) {
        part->read(0, data.subspan(off, part->bytes));
        off += part->bytes;
      }
      source.checkUnchanged();
    });
  }

  ops::SparseWeights sparse(const std::string &p) const {
    const auto ix = p + "indexer.";
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    const auto *tq = &require(p + "wq.weight", {query, WIDE_WIDTH}, "BF16");
    const auto *tk = &require(p + "wk.weight", {SPARSE_MQA_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *tv = &require(p + "wv.weight", {SPARSE_MQA_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *tik = &require(ix + "wk.weight", {SPARSE_INDEX_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *th = &require(ix + "weights_proj.weight", {SPARSE_INDEX_HEADS, WIDE_WIDTH}, "BF16");
    const std::array<const SourceTensor *, 3> kvikParts{tk, tv, tik};
    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    if (quantizeTrunk_) {
      constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
      auto kvik = quantizeQ8Parts(p + "kv_ik.q8", kvikParts, kvikOut, WIDE_WIDTH);
      auto sliceQ8 = [&](uint32_t rowOff, uint32_t rows) -> TextMatrix {
        return {viewOrEmpty(kvik.values, uint64_t{rowOff} * WIDE_WIDTH, uint64_t{rows} * WIDE_WIDTH), rows, WIDE_WIDTH,
                viewOrEmpty(kvik.scales, uint64_t{rowOff} * (WIDE_WIDTH / 32u) * 2u,
                            uint64_t{rows} * (WIDE_WIDTH / 32u) * 2u)};
      };
      return {trunkMatrix(p + "wq", query, WIDE_WIDTH),
              sliceQ8(0u, SPARSE_MQA_WIDTH),
              sliceQ8(SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH),
              trunkMatrix(p + "wo", WIDE_WIDTH, query),
              trunkMatrix(ix + "wq_b", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
              sliceQ8(SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH),
              matrix(ix + "weights_proj", SPARSE_INDEX_HEADS, WIDE_WIDTH),
              tensor(ix + "q_input_norm.weight", {WIDE_WIDTH}),
              tensor(ix + "q_input_norm.bias", {WIDE_WIDTH}),
              tensor(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}),
              tensor(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH}),
              kvik,
              {}};
    }
    const std::array<const SourceTensor *, 2> qhParts{tq, th};
    auto kvikBuf = concatBf16(p + "kv_ik.weight", kvikParts);
    auto qhBuf = concatBf16(p + "q_heads.weight", qhParts);
    const uint64_t kBytes = tk->bytes, vBytes = tv->bytes, ikBytes = tik->bytes;
    const uint64_t qBytes = tq->bytes, hBytes = th->bytes;
    return {{viewOrEmpty(qhBuf, 0, qBytes), query, WIDE_WIDTH},
            {viewOrEmpty(kvikBuf, 0, kBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH},
            {viewOrEmpty(kvikBuf, kBytes, vBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH},
            matrix(p + "wo", WIDE_WIDTH, query),
            matrix(ix + "wq_b", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            {viewOrEmpty(kvikBuf, kBytes + vBytes, ikBytes), SPARSE_INDEX_WIDTH, WIDE_WIDTH},
            {viewOrEmpty(qhBuf, qBytes, hBytes), SPARSE_INDEX_HEADS, WIDE_WIDTH},
            tensor(ix + "q_input_norm.weight", {WIDE_WIDTH}),
            tensor(ix + "q_input_norm.bias", {WIDE_WIDTH}),
            tensor(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}),
            tensor(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH}),
            {kvikBuf, SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH, WIDE_WIDTH},
            {qhBuf, query + SPARSE_INDEX_HEADS, WIDE_WIDTH}};
  }

  ops::ExpertMatrix experts(const std::string &p, const std::string &name, uint32_t out, uint32_t in) const {
    auto bank = [&](const char *suffix, uint32_t columns) {
      std::vector<const SourceTensor *> tensors;
      for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
        const auto key = p + "experts." + std::to_string(i) + "." + name + suffix;
        tensors.push_back(&require(key, {out, columns}, "U8"));
      }
      if (!storage_) return MetalBuffer{};
      const uint64_t bytes = uint64_t{out} * columns;
      return storage_->loadBuffer(p + name + suffix, bytes * LATENT_EXPERTS,
          [tensors = std::move(tensors), bytes, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
            for (const auto *tensor : tensors) {
              tensor->read(0, data.first(bytes));
              data = data.subspan(bytes);
            }
            source.checkUnchanged();
          });
    };
    return {bank(".weight", in / 2), bank(".weight_scale", in / 32)};
  }

  uint32_t collectStreamedExperts(const std::string &p) const {
    std::vector<LatentExpertSource> layerSources;
    layerSources.reserve(LATENT_EXPERTS);
    for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
      const auto ep = p + "experts." + std::to_string(i) + ".";
      layerSources.push_back({&require(ep + "w1.weight", {LATENT_HIDDEN, LATENT_WIDTH / 2}, "U8"),
                              &require(ep + "w1.weight_scale", {LATENT_HIDDEN, LATENT_WIDTH / 32}, "U8"),
                              &require(ep + "w2.weight", {LATENT_WIDTH, LATENT_HIDDEN / 2}, "U8"),
                              &require(ep + "w2.weight_scale", {LATENT_WIDTH, LATENT_HIDDEN / 32}, "U8")});
    }
    const uint32_t index = static_cast<uint32_t>(streamSources_->size());
    streamSources_->push_back(std::move(layerSources));
    return index;
  }

  ops::LatentWeights latent(const std::string &p) const {
    ops::ExpertMatrix w1{};
    ops::ExpertMatrix w2{};
    uint32_t streamLayer = 0;
    if (streamSources_) {
      streamLayer = collectStreamedExperts(p);
    } else {
      w1 = experts(p, "w1", LATENT_HIDDEN, LATENT_WIDTH);
      w2 = experts(p, "w2", LATENT_WIDTH, LATENT_HIDDEN);
    }
    if (quantizeTrunk_) {
      // Keep router gate in exact BF16 while quantizing routed down/up to Q8_0.
      return {matrix(p + "gate", LATENT_EXPERTS, WIDE_WIDTH),
              trunkMatrix(p + "routed_expert_down_proj", LATENT_WIDTH, WIDE_WIDTH),
              trunkMatrix(p + "routed_expert_up_proj", WIDE_WIDTH, LATENT_WIDTH),
              tensor(p + "router_biases", {LATENT_EXPERTS}, "F32"),
              tensor(p + "routed_expert_norm.weight", {LATENT_WIDTH}),
              std::move(w1),
              std::move(w2),
              {},
              nullptr,
              streamLayer};
    }
    const auto *tg = &require(p + "gate.weight", {LATENT_EXPERTS, WIDE_WIDTH}, "BF16");
    const auto *td = &require(p + "routed_expert_down_proj.weight", {LATENT_WIDTH, WIDE_WIDTH}, "BF16");
    const std::array<const SourceTensor *, 2> gdParts{tg, td};
    auto gdBuf = concatBf16(p + "gate_down.weight", gdParts);
    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    return {{viewOrEmpty(gdBuf, 0, tg->bytes), LATENT_EXPERTS, WIDE_WIDTH},
            {viewOrEmpty(gdBuf, tg->bytes, td->bytes), LATENT_WIDTH, WIDE_WIDTH},
            matrix(p + "routed_expert_up_proj", WIDE_WIDTH, LATENT_WIDTH),
            tensor(p + "router_biases", {LATENT_EXPERTS}, "F32"),
            tensor(p + "routed_expert_norm.weight", {LATENT_WIDTH}),
            std::move(w1),
            std::move(w2),
            {gdBuf, LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH},
            nullptr,
            streamLayer};
  }
};

// Coordinates idle release/restore across trunk WeightImages and streamed experts.
class NemoWeightMemory final : public WeightMemory {
public:
  NemoWeightMemory(WeightImages &storage, std::shared_ptr<LatentExpertStore> store) noexcept
      : storage_(storage), store_(std::move(store)) {}

  [[nodiscard]] bool released() const noexcept override {
    return storage_.released() || (store_ && store_->released());
  }
  void release() override {
    if (store_) store_->release();
    storage_.release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    if (storage_.released() || storage_.writing()) {
      if (!storage_.restore(admit)) return false;
    }
    if (store_ && store_->released()) return store_->restore(admit);
    return true;
  }
  [[nodiscard]] bool writing() const noexcept override { return storage_.writing(); }
  void setCompletionNotifier(std::function<void()> notifier) override {
    storage_.setCompletionNotifier(std::move(notifier));
  }

private:
  WeightImages &storage_;
  std::shared_ptr<LatentExpertStore> store_;
};

} // namespace

void NemoChonk::inspect(const std::filesystem::path &directory, bool vision) {
  checkParameters(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  Loader(source, nullptr).load();
  if (vision) Loader(source, nullptr).vision();
}

uint64_t NemoChonk::minimumExpertMemoryBytes() noexcept { return LatentExpertStore::minimumBytes(expertLayers); }

uint64_t NemoChonk::totalExpertMemoryBytes() noexcept { return LatentExpertStore::totalBytes(expertLayers); }

uint64_t NemoChonk::nonExpertBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk) {
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid NemoChonk lane count");
  const uint64_t base = quantizeTrunk ? (13ULL << 30) : (16ULL << 30);
  const uint64_t extraLanes = uint64_t{lanes - 1} * (128ULL << 20);
  return base + extraLanes + uint64_t{poolPageCount(context, lanes)} * pageBytes();
}

uint64_t NemoChonk::requiredBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk, uint64_t expertMemoryBytes) {
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid NemoChonk lane count");
  if (expertMemoryBytes > 0)
    return nonExpertBytes(context, lanes, quantizeTrunk) + std::min(expertMemoryBytes, totalExpertMemoryBytes());
  const uint64_t base = quantizeTrunk ? (59ULL << 30) : (62ULL << 30);
  const uint64_t extraLanes = uint64_t{lanes - 1} * (128ULL << 20);
  return base + extraLanes + uint64_t{poolPageCount(context, lanes)} * pageBytes();
}

struct NemoChonk::Impl final {
  MetalBackend &backend;
  std::shared_ptr<SafetensorsCheckpoint> source;
  WeightImages storage;
  std::shared_ptr<LatentExpertStore> expertStore;
  std::unique_ptr<LatentExpertStorePool> expertPool;
  std::vector<ElasticPool *> elasticPools;
  std::unique_ptr<NemoWeightMemory> weightMem;
  uint32_t context, capacity, numLanes, poolPages;
  static constexpr uint32_t rowBytes = WIDE_WIDTH * 2;
  Weights weights;
  ops::HybridText text;
  static constexpr uint32_t verifyRows = 1 + predictionDepth;

  struct ImageRow {
    uint32_t offset, count;
    MetalBuffer embeddings;
  };
  struct Lane {
    uint32_t used = 0, pending = 0;
    bool predict = false;
    uint32_t batchRowOffset = 0, batchRows = 0;
    uint32_t verifyOffset = 0, verifyCount = 0;
    uint32_t predSlot = 0;
    bool usedGpuArgmax = false, hasLogits = false, hasFiltered = false, hasDraftFiltered = false;
    std::vector<ops::DeltaProductState> states;
    std::vector<ImageRow> images;
    MetalBuffer pages;
    MetalBuffer logits;
  };

  std::unique_ptr<ops::Pixtral> encoder;
  std::vector<Lane> lanes;
  std::vector<ops::SparseHistory> history;
  MetalBuffer prevReadouts, batchReadout, targetIds, anchorIds, draftIds, draftHidden;
  MetalBuffer draftRowParams, packVerifyMeta, packCacheMeta, gatherIndices;
  MetalBuffer mtpCacheTokens, mtpCacheHidden;
  MetalBuffer batchGreedyIds, verifyRowMasks, batchLogits, batchDraftLogits;
  MetalBuffer filterRowParams, filterSummaries, filterTgSums, filterCandidates;
  MetalBuffer draftFilterRowParams, draftFilterSummaries, draftFilterTgSums, draftFilterCandidates;

  Impl(MetalBackend &device, const std::filesystem::path &directory, uint32_t window, uint32_t rows,
       uint32_t imagePatches, uint32_t laneCount, bool quantizeTrunk, NemoExpertStreaming expertStreaming)
      : backend(device), source(std::make_shared<SafetensorsCheckpoint>(directory)), storage(device, {}),
        context(window), capacity(rows), numLanes(laneCount), poolPages(poolPageCount(window, laneCount)),
        text(backend, rows, window) {
    if (!numLanes || numLanes > ExecutionLimits::maximumBatchWidth)
      throw std::invalid_argument("invalid NemoChonk lane count");
    checkParameters(directory, imagePatches != 0);
    Loader(*source, nullptr).load();
    if (imagePatches) {
      Loader(*source, nullptr).vision();
      encoder = std::make_unique<ops::Pixtral>(backend, Loader(*source, &storage).vision(), imagePatches);
    }
    if (expertStreaming.memoryBytes > 0) {
      std::vector<std::vector<LatentExpertSource>> streamSources;
      streamSources.reserve(expertLayers);
      weights = Loader(*source, &storage, &backend, quantizeTrunk, &streamSources).load();
      uint32_t targetMoELayers = 0;
      for (const auto &l : weights.layers)
        if (l.ffn && l.ffn->shortcut) ++targetMoELayers;
      LatentExpertStoreOptions opts;
      opts.memoryBytes = expertStreaming.memoryBytes;
      opts.floorBytes = expertStreaming.floorBytes;
      opts.prefillLayers = targetMoELayers;
      opts.checkSources = [src = source] { src->checkUnchanged(); };
      expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), source, std::move(opts));
      for (auto &l : weights.layers)
        if (l.ffn && l.ffn->shortcut) l.ffn->shortcut->weights.stream = expertStore.get();
      weights.predictor.routed.stream = expertStore.get();
      expertPool = std::make_unique<LatentExpertStorePool>(*expertStore);
      elasticPools.push_back(expertPool.get());
    } else {
      weights = Loader(*source, &storage, &backend, quantizeTrunk).load();
    }
    weightMem = std::make_unique<NemoWeightMemory>(storage, expertStore);
    const uint32_t paddedRows = ops::DenseLinear::paddedRows(rows);
    prevReadouts = shared(backend, uint64_t{numLanes} * rowBytes, "previous target readouts");
    batchReadout = shared(backend, uint64_t{paddedRows} * rowBytes, "batch target readouts");
    targetIds = shared(backend, uint64_t{rows} * 4, "batch token IDs");
    anchorIds = shared(backend, uint64_t{numLanes} * 4, "anchor token IDs");
    draftIds = shared(backend, uint64_t{1 + predictionDepth} * numLanes * 4, "draft token IDs");
    // A mixed batch gathers every verification row, up to four per lane.
    const uint32_t maxVerifyTotal = numLanes * verifyRows;
    draftHidden = shared(backend, uint64_t{ops::DenseLinear::paddedRows(maxVerifyTotal)} * rowBytes,
                         "draft hidden rows");
    draftRowParams =
        shared(backend, uint64_t{predictionDepth} * numLanes * sizeof(TextDraftRowParams), "draft row params");
    packVerifyMeta = shared(backend, uint64_t{numLanes} * 16, "pack verify meta");
    packCacheMeta = shared(backend, uint64_t{numLanes} * 16, "pack cache meta");
    gatherIndices = shared(backend, uint64_t{maxVerifyTotal} * 4, "gather row indices");
    mtpCacheTokens = shared(backend, uint64_t{rows} * 4, "mtp cache tokens");
    mtpCacheHidden = shared(backend, uint64_t{paddedRows} * rowBytes, "mtp cache hidden");
    batchGreedyIds = shared(backend, uint64_t{maxVerifyTotal} * 4, "greedy verify IDs");
    verifyRowMasks = shared(backend, uint64_t{maxVerifyTotal} * 4, "verify row masks");
    batchLogits = shared(backend, uint64_t{maxVerifyTotal} * vocabulary * 4, "batch output logits");
    batchDraftLogits = shared(backend, uint64_t{predictionDepth} * numLanes * vocabulary * 4, "batch draft logits");
    const uint32_t maxDraftTotal = predictionDepth * numLanes;
    filterRowParams = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsFilterRow), "verify filter rows");
    filterSummaries = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsSummary), "verify filter summaries");
    filterTgSums = shared(backend, uint64_t{maxVerifyTotal} * TEXT_FILTER_GROUPS * 4, "verify filter sums");
    filterCandidates =
        shared(backend, uint64_t{maxVerifyTotal} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate), "verify filter cands");
    draftFilterRowParams = shared(backend, uint64_t{maxDraftTotal} * sizeof(TextLogitsFilterRow), "draft filter rows");
    draftFilterSummaries =
        shared(backend, uint64_t{maxDraftTotal} * sizeof(TextLogitsSummary), "draft filter summaries");
    draftFilterTgSums = shared(backend, uint64_t{maxDraftTotal} * TEXT_FILTER_GROUPS * 4, "draft filter sums");
    draftFilterCandidates = shared(backend, uint64_t{maxDraftTotal} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate),
                                   "draft filter cands");

    const uint32_t perLanePages = pageCount(context);
    lanes.resize(numLanes);
    for (uint32_t l = 0; l < numLanes; ++l) {
      auto &lane = lanes[l];
      lane.pages = shared(backend, uint64_t{perLanePages} * 4, "lane page table");
      for (uint32_t i = 0; i < perLanePages; ++i) static_cast<uint32_t *>(lane.pages.contents())[i] = i;
      lane.logits = shared(backend, uint64_t{vocabulary} * 4, "lane logits");
      for (const auto &layer : weights.layers) {
        if (!layer.mixer) continue;
        if (std::holds_alternative<Delta>(layer.mixer->attention)) {
          auto &s = lane.states.emplace_back();
          for (uint32_t j = 0; j < 3; ++j)
            s.history[j] = shared(backend, verifyRows * (GDP_TAPS - 1) * ops::DeltaProduct::widths[j] * 2, "delta carry");
          s.memory = shared(backend, verifyRows * ops::DeltaProduct::stateBytes, "delta memory");
        }
      }
      resetLane(l);
    }

    const uint64_t positions = uint64_t{poolPages} * kv::kPageTokens;
    // Idle release gives the KV back with the weights. Every visible row
    // is overwritten by the next request before it is read.
    auto cache = [&](const char *name, uint64_t size) {
      return storage.loadBuffer(name, size, [](std::span<uint8_t>, const MetalBuffer &) {});
    };
    const size_t targetSparse = static_cast<size_t>(std::ranges::count(kLayers, '*'));
    for (size_t i = 0; i < targetSparse; ++i)
      history.push_back({cache("sparse keys", positions * SPARSE_MQA_WIDTH),
                         cache("sparse key scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("sparse values", positions * SPARSE_MQA_WIDTH),
                         cache("sparse value scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("index keys", positions * SPARSE_INDEX_WIDTH),
                         cache("index scales", positions)});
    history.push_back({cache("predictor keys", positions * SPARSE_MQA_WIDTH * 2), {},
                       cache("predictor values", positions * SPARSE_MQA_WIDTH * 2), {},
                       cache("predictor index", positions * SPARSE_INDEX_WIDTH),
                       cache("predictor index scales", positions)});
  }

  Lane &laneAt(uint32_t index) {
    if (index >= numLanes) throw std::out_of_range("invalid NemoChonk lane");
    return lanes[index];
  }

  const Lane &laneAt(uint32_t index) const {
    if (index >= numLanes) throw std::out_of_range("invalid NemoChonk lane");
    return lanes[index];
  }

  void resetLane(uint32_t index) {
    auto &lane = laneAt(index);
    for (auto &s : lane.states) {
      for (const auto &h : s.history) std::memset(h.contents(), 0, h.sizeBytes());
      std::memset(s.memory.contents(), 0, s.memory.sizeBytes());
      s.slot = 0;
    }
    lane.used = lane.pending = 0;
    lane.batchRowOffset = lane.batchRows = lane.verifyOffset = lane.verifyCount = lane.predSlot = 0;
    lane.usedGpuArgmax = lane.hasLogits = lane.hasFiltered = lane.hasDraftFiltered = false;
  }

  ops::DeltaProductBuffers sliceDelta(uint32_t rowOffset, uint32_t rows) const {
    ops::DeltaProductBuffers b;
    b.packed = backend.view(text.delta.packed, uint64_t{rowOffset} * GDP_PACKED_WIDTH * 2,
                            uint64_t{rows} * GDP_PACKED_WIDTH * 2);
    for (uint32_t j = 0; j < 3; ++j)
      b.convolved[j] = backend.view(text.delta.convolved[j], uint64_t{rowOffset} * ops::DeltaProduct::widths[j] * 4,
                                    uint64_t{rows} * ops::DeltaProduct::widths[j] * 4);
    b.recurrent = backend.view(text.delta.recurrent, uint64_t{rowOffset} * GDP_OUTPUT * 4, uint64_t{rows} * GDP_OUTPUT * 4);
    b.output = backend.view(text.delta.output, uint64_t{rowOffset} * GDP_OUTPUT * 2, uint64_t{rows} * GDP_OUTPUT * 2);
    return b;
  }

  metal::CommandTicket forwardBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion) {
    if (batch.empty() || batch.size() > numLanes) throw std::invalid_argument("invalid NemoChonk batch size");
    uint32_t totalRows = 0;
    uint32_t seenMask = 0;
    for (const auto &item : batch) {
      if (item.lane >= numLanes || (seenMask & (1u << item.lane)))
        throw std::invalid_argument("invalid or duplicate NemoChonk lane");
      seenMask |= 1u << item.lane;
      const auto &L = lanes[item.lane];
      if (L.pending || item.proposals > predictionDepth ||
          (item.proposals && (!L.predict || !L.used || !item.last || item.tokens.size() != 1)))
        throw std::invalid_argument("invalid prediction command");
      if (item.tokens.size() > capacity - totalRows || item.proposals > capacity - totalRows - item.tokens.size())
        throw std::invalid_argument("NemoChonk batch exceeds workspace capacity");
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const size_t neededPages = (L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens;
      if (item.tokens.empty() || rows > context - L.used || item.pages.size() < neededPages ||
          std::ranges::any_of(item.tokens, [](uint32_t token) { return token >= vocabulary; }))
        throw std::invalid_argument("invalid NemoChonk command");
      auto usedPages = item.pages.first(neededPages);
      if (std::ranges::any_of(usedPages, [&](uint32_t p) { return p >= poolPages; }))
        throw std::invalid_argument("invalid NemoChonk cache page");
      totalRows += rows;
    }

    // Reject the whole batch before writing IDs or leaving any lane pending.
    auto *targetIdPtr = static_cast<uint32_t *>(targetIds.contents());
    totalRows = 0;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const auto usedPages = item.pages.first((L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens);
      std::memcpy(L.pages.contents(), usedPages.data(), usedPages.size_bytes());
      std::memcpy(targetIdPtr + totalRows, item.tokens.data(), item.tokens.size_bytes());
      L.batchRowOffset = totalRows;
      L.batchRows = rows;
      L.pending = item.proposals;
      L.verifyCount = item.last ? (item.proposals + 1) : 0;
      L.verifyOffset = 0;
      L.usedGpuArgmax = false;
      L.hasLogits = false;
      L.hasFiltered = false;
      L.hasDraftFiltered = false;
      L.predSlot = 0;
      totalRows += rows;
    }

    CommandGraph graph(1024);

    // 1. Batched MTP draft phase across all lanes requesting proposals.
    std::vector<size_t> predOrder;
    predOrder.reserve(batch.size());
    for (size_t b = 0; b < batch.size(); ++b)
      if (batch[b].proposals > 0) predOrder.push_back(b);
    uint32_t draftFilterMaxProp = 0;
    std::array<uint32_t, predictionDepth> draftStepActiveP{};
    std::array<bool, predictionDepth> draftStepSampled{};
    if (!predOrder.empty()) {
      std::ranges::stable_sort(predOrder, [&](size_t a, size_t c) { return batch[a].proposals > batch[c].proposals; });
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t maxProp = batch[predOrder.front()].proposals;
      draftFilterMaxProp = maxProp;
      auto *draftIdPtr = static_cast<uint32_t *>(draftIds.contents());
      auto *anchorPtr = static_cast<uint32_t *>(anchorIds.contents());
      auto *verifyMetaPtr = static_cast<uint32_t *>(packVerifyMeta.contents());
      auto *prevBase = static_cast<const uint8_t *>(prevReadouts.contents());
      auto *draftHidBase = static_cast<uint8_t *>(draftHidden.contents());
      for (uint32_t p = 0; p < P; ++p) {
        const auto &item = batch[predOrder[p]];
        auto &L = lanes[item.lane];
        L.predSlot = p;
        draftIdPtr[p] = item.tokens[0];
        anchorPtr[p] = item.tokens[0];
        verifyMetaPtr[p * 4 + 0] = L.batchRowOffset;
        verifyMetaPtr[p * 4 + 1] = item.proposals;
        verifyMetaPtr[p * 4 + 2] = p;
        verifyMetaPtr[p * 4 + 3] = P;
        std::memcpy(draftHidBase + uint64_t{p} * rowBytes, prevBase + uint64_t{item.lane} * rowBytes, rowBytes);
      }
      auto *rowParamBase = static_cast<TextDraftRowParams *>(draftRowParams.contents());
      std::vector<ops::AttentionLane> predLanes;
      predLanes.reserve(P);
      for (uint32_t j = 0; j < maxProp; ++j) {
        predLanes.clear();
        bool anySampled = false;
        for (uint32_t p = 0; p < P; ++p) {
          const auto &item = batch[predOrder[p]];
          if (j >= item.proposals) break;
          const auto &L = lanes[item.lane];
          predLanes.push_back({p, 1u, L.used - 1 + j, L.pages});
          const uint32_t draftMask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          const uint64_t seed = item.options.seed + uint64_t{j} * 0x9e3779b97f4a7c15ULL;
          const bool sampled = item.options.invTemperature > 0.0f;
          anySampled = anySampled || sampled;
          rowParamBase[j * numLanes + p] = TextDraftRowParams{draftMask,
                                                              item.options.invTemperature,
                                                              static_cast<uint32_t>(seed & 0xffffffffULL),
                                                              static_cast<uint32_t>(seed >> 32),
                                                              sampled ? 1u : 0u,
                                                              {0u, 0u, 0u}};
        }
        const uint32_t activeP = static_cast<uint32_t>(predLanes.size());
        draftStepActiveP[j] = activeP;
        draftStepSampled[j] = anySampled;
        auto inIds = backend.view(draftIds, uint64_t{j} * P * 4, uint64_t{activeP} * 4);
        auto outIds = backend.view(draftIds, uint64_t{j + 1} * P * 4, uint64_t{activeP} * 4);
        text.predict(graph, weights.predictor, history.back(), inIds, weights.embedding,
                     j ? text.prediction : draftHidden, predLanes, false);
        MetalBuffer dLogits = anySampled
                                  ? backend.view(batchDraftLogits, uint64_t{j} * numLanes * vocabulary * 4,
                                                 uint64_t{activeP} * vocabulary * 4)
                                  : MetalBuffer{};
        if (activeP == 1) {
          const auto &rp = rowParamBase[j * numLanes];
          const uint64_t seed = uint64_t{rp.seed_lo} | (uint64_t{rp.seed_hi} << 32);
          text.propose(graph, weights.draftOutput, outIds, rp.allow_mask, rp.inv_temperature, seed, dLogits);
        } else {
          auto rpView = backend.view(draftRowParams, uint64_t{j} * numLanes * sizeof(TextDraftRowParams),
                                     uint64_t{activeP} * sizeof(TextDraftRowParams));
          text.proposeBatch(graph, weights.draftOutput, outIds, rpView, activeP, dLogits);
        }
      }
      text.packVerifyIds(graph, anchorIds, draftIds, packVerifyMeta, targetIds, P);
    }
    // 2. Batched target forward pass across all lanes' rows.
    text.embed(graph, targetIds, weights.embedding, totalRows);
    std::vector<ops::AttentionLane> targetLanes;
    targetLanes.reserve(batch.size());
    for (const auto &item : batch) {
      const auto &L = lanes[item.lane];
      for (const auto &image : L.images) {
        const auto begin = std::max(L.used, image.offset);
        const auto end = std::min(L.used + L.batchRows, image.offset + image.count);
        if (begin >= end) continue;
        auto part = backend.view(image.embeddings, uint64_t{begin - image.offset} * rowBytes,
                                 uint64_t{end - begin} * rowBytes);
        ops::Pixtral::inject(graph, part, text.streams, L.batchRowOffset + (begin - L.used), end - begin);
      }
      targetLanes.push_back({L.batchRowOffset, L.batchRows, L.used, L.pages});
    }

    size_t stateIndex = 0, historyIndex = 0;
    const ops::WideWriter *pendingWriter = nullptr;
    auto emitRead = [&](const ops::WideReader &r, const MetalBuffer &out) {
      if (pendingWriter) {
        text.writeRead(graph, *pendingWriter, r, out, totalRows);
        pendingWriter = nullptr;
      } else {
        text.read(graph, r, out, totalRows);
      }
    };
    auto emitReadPair = [&](const ops::WideReader &ra, const MetalBuffer &outA, const ops::WideReader &rb,
                            const MetalBuffer &outB) {
      if (pendingWriter) {
        text.writeReadPair(graph, *pendingWriter, ra, outA, rb, outB, totalRows);
        pendingWriter = nullptr;
      } else {
        text.readPair(graph, ra, outA, rb, outB, totalRows);
      }
    };
    const bool isPrefillStep =
        totalRows >= 128u || std::ranges::any_of(batch, [](const LaneSubmit &it) { return !it.last; });
    auto runMixer = [&](const Mixer &m) {
      if (const auto *d = std::get_if<Delta>(&m.attention)) {
        text.project(graph, d->input, text.input, text.delta.packed, totalRows);
        const bool canBatchDelta =
            batch.size() > 1 &&
            std::ranges::all_of(batch, [&](const LaneSubmit &it) { return lanes[it.lane].batchRows <= 8; });
        if (canBatchDelta) {
          std::array<ops::DeltaBatchLane, 8> deltaLanes{};
          for (size_t i = 0; i < batch.size(); ++i) {
            auto &L = lanes[batch[i].lane];
            deltaLanes[i] = {&L.states.at(stateIndex), L.batchRowOffset, L.batchRows, L.pending != 0};
          }
          ops::DeltaProduct::addBatch(graph, d->weights, {deltaLanes.data(), batch.size()},
                                      sliceDelta(0, totalRows), totalRows);
        } else {
          for (const auto &item : batch) {
            auto &L = lanes[item.lane];
            const auto laneDelta = sliceDelta(L.batchRowOffset, L.batchRows);
            ops::DeltaProduct::add(graph, d->weights, L.states.at(stateIndex), laneDelta, L.batchRows, L.pending != 0);
          }
        }
        ++stateIndex;
        text.project(graph, d->output, text.delta.output, text.update, totalRows);
      } else {
        text.attention(graph, std::get<ops::SparseWeights>(m.attention), history.at(historyIndex++), targetLanes,
                       ops::SparsePass::Target);
      }
      pendingWriter = &m.writer;
    };
    for (const auto &layer : weights.layers) {
      bool inputReady = false;
      if (layer.ffn && layer.ffn->shortcut) {
        if (layer.mixer) {
          emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.mixer->reader, text.input);
          inputReady = true;
        } else {
          emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.ffn->reader, text.input);
          inputReady = true;
        }
      }
      if (layer.ffn && layer.ffn->shortcut && layer.ffn->shortcut->weights.stream) {
        const auto &ffn = *layer.ffn;
        const auto &rw = ffn.shortcut->weights;
        // Shortcut MoE reads the pre-mixer residual, so routing runs first and
        // SSD expert loads overlap with this layer's mixer and shared FFN.
        text.routedPrepare(graph, rw, totalRows);
        rw.stream->addLoad(graph, rw.streamLayer, totalRows, isPrefillStep, text.routesBuffer(), text.tileDescsBuffer(),
                           [&] {
                             if (layer.mixer) {
                               const auto &m = *layer.mixer;
                               if (!inputReady) emitRead(m.reader, text.input);
                               inputReady = false;
                               runMixer(m);
                             }
                             if (!inputReady) emitRead(ffn.reader, text.input);
                             text.dense(graph, ffn.up, ffn.down, totalRows);
                           });
        text.routedExecute(graph, rw, totalRows);
        pendingWriter = &ffn.writer;
        continue;
      }
      if (layer.mixer) {
        const auto &m = *layer.mixer;
        if (!inputReady) emitRead(m.reader, text.input);
        inputReady = false;
        runMixer(m);
      }
      if (layer.ffn) {
        const auto &ffn = *layer.ffn;
        if (!inputReady) emitRead(ffn.reader, text.input);
        text.dense(graph, ffn.up, ffn.down, totalRows);
        if (ffn.shortcut) text.routed(graph, ffn.shortcut->weights, totalRows, isPrefillStep);
        pendingWriter = &ffn.writer;
      }
    }

    // 3. Target readout + batched LM head projection / argmax / GPU filter.
    bool anyReadout = false;
    uint32_t totalVerifyRows = 0;
    uint32_t lastLanesCount = 0;
    bool allLastGpuArgmax = true;
    bool anyGpuArgmax = false;
    bool anyGpuFilter = false;
    bool sameAllowMask = true;
    uint32_t commonAllowMask = 0;
    bool contiguousFromZero = true;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      if (item.last || L.predict) anyReadout = true;
      if (!item.last) {
        contiguousFromZero = false;
        continue;
      }
      ++lastLanesCount;
      L.verifyOffset = totalVerifyRows;
      totalVerifyRows += L.verifyCount;
      if (L.verifyCount != L.batchRows) contiguousFromZero = false;
      const bool laneGpuArgmax = item.options.allowMask != 0 && item.options.invTemperature == 0.0f;
      if (laneGpuArgmax) {
        anyGpuArgmax = true;
        if (!commonAllowMask) commonAllowMask = item.options.allowMask;
        else if (commonAllowMask != item.options.allowMask) sameAllowMask = false;
      } else {
        allLastGpuArgmax = false;
        if (item.options.gpuFilterLogits && item.options.invTemperature > 0.0f) anyGpuFilter = true;
      }
    }
    if (anyReadout) {
      emitRead(weights.readout, batchReadout);
    } else if (pendingWriter) {
      text.write(graph, *pendingWriter, totalRows);
    }
    if (totalVerifyRows > 0) {
      MetalBuffer headIn;
      if (contiguousFromZero) {
        headIn = batchReadout;
      } else if (lastLanesCount == 1 && totalVerifyRows == 1) {
        for (const auto &item : batch) {
          if (!item.last) continue;
          const auto &L = lanes[item.lane];
          headIn = backend.view(batchReadout, uint64_t{L.batchRowOffset + L.batchRows - 1} * rowBytes, rowBytes);
          break;
        }
      } else {
        auto *idxPtr = static_cast<uint32_t *>(gatherIndices.contents());
        uint32_t outRow = 0;
        for (const auto &item : batch) {
          if (!item.last) continue;
          const auto &L = lanes[item.lane];
          const uint32_t firstRow = item.proposals ? L.batchRowOffset : (L.batchRowOffset + L.batchRows - 1);
          for (uint32_t r = 0; r < L.verifyCount; ++r) idxPtr[outRow++] = firstRow + r;
        }
        text.gatherRows(graph, batchReadout, gatherIndices, draftHidden, totalVerifyRows);
        headIn = draftHidden;
      }

      if (allLastGpuArgmax && totalVerifyRows <= 8) {
        if (sameAllowMask) {
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, commonAllowMask);
        } else {
          std::array<uint32_t, 8> masks{};
          for (const auto &item : batch) {
            if (!item.last) continue;
            const auto &L = lanes[item.lane];
            for (uint32_t r = 0; r < L.verifyCount; ++r) masks[L.verifyOffset + r] = item.options.allowMask;
          }
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, 0u, masks);
        }
        for (const auto &item : batch)
          if (item.last) lanes[item.lane].usedGpuArgmax = true;
      } else {
        text.project(graph, weights.output, headIn, batchLogits, totalVerifyRows, true);
        auto *maskPtr = static_cast<uint32_t *>(verifyRowMasks.contents());
        auto *fPtr = static_cast<TextLogitsFilterRow *>(filterRowParams.contents());
        for (const auto &item : batch) {
          if (!item.last) continue;
          auto &L = lanes[item.lane];
          L.hasLogits = true;
          const bool laneGpuArgmax = item.options.allowMask != 0 && item.options.invTemperature == 0.0f;
          const bool laneGpuFilter = !laneGpuArgmax && item.options.gpuFilterLogits && item.options.invTemperature > 0.0f;
          if (laneGpuArgmax) L.usedGpuArgmax = true;
          if (laneGpuFilter) L.hasFiltered = true;
          const uint32_t mask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          for (uint32_t r = 0; r < L.verifyCount; ++r) {
            maskPtr[L.verifyOffset + r] = mask;
            fPtr[L.verifyOffset + r] =
                laneGpuFilter ? TextLogitsFilterRow{mask, item.options.invTemperature, item.options.filterCutoffOffset, 1u}
                              : TextLogitsFilterRow{TEXT_ALLOW_ALL, 0.0f, 0.0f, 0u};
          }
        }
        if (anyGpuArgmax)
          text.logitsArgmax(graph, batchLogits, verifyRowMasks, batchGreedyIds, totalVerifyRows, vocabulary);
        if (anyGpuFilter)
          text.filterLogits(graph, batchLogits, filterRowParams, filterSummaries, filterTgSums, filterCandidates,
                            totalVerifyRows, vocabulary);
      }
    }
    if (draftFilterMaxProp > 0) {
      auto *dfPtr = static_cast<TextLogitsFilterRow *>(draftFilterRowParams.contents());
      const auto *rpBase = static_cast<const TextDraftRowParams *>(draftRowParams.contents());
      for (uint32_t j = 0; j < draftFilterMaxProp; ++j) {
        if (!draftStepSampled[j]) continue;
        const uint32_t activeP = draftStepActiveP[j];
        for (uint32_t p = 0; p < activeP; ++p) {
          const auto &rp = rpBase[j * numLanes + p];
          const bool sampled = rp.write_logits != 0u && rp.inv_temperature > 0.0f;
          dfPtr[j * numLanes + p] =
              sampled ? TextLogitsFilterRow{rp.allow_mask, rp.inv_temperature, -18.5f / rp.inv_temperature, 0u}
                      : TextLogitsFilterRow{TEXT_ALLOW_ALL, 0.0f, 0.0f, 0u};
          if (sampled) lanes[batch[predOrder[p]].lane].hasDraftFiltered = true;
        }
        const uint64_t rowOff = uint64_t{j} * numLanes;
        auto dLogits = backend.view(batchDraftLogits, rowOff * vocabulary * 4, uint64_t{activeP} * vocabulary * 4);
        auto dRows = backend.view(draftFilterRowParams, rowOff * sizeof(TextLogitsFilterRow),
                                  uint64_t{activeP} * sizeof(TextLogitsFilterRow));
        auto dSums = backend.view(draftFilterSummaries, rowOff * sizeof(TextLogitsSummary),
                                  uint64_t{activeP} * sizeof(TextLogitsSummary));
        auto dTg = backend.view(draftFilterTgSums, rowOff * TEXT_FILTER_GROUPS * 4,
                                uint64_t{activeP} * TEXT_FILTER_GROUPS * 4);
        auto dCands = backend.view(draftFilterCandidates, rowOff * TEXT_MAX_CANDIDATES * sizeof(TextCandidate),
                                   uint64_t{activeP} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate));
        text.filterLogits(graph, dLogits, dRows, dSums, dTg, dCands, activeP, vocabulary);
      }
    }

    // 4. Batched MTP predictor KV-cache rebuild with actual target readouts.
    std::vector<ops::AttentionLane> cacheLanes;
    cacheLanes.reserve(batch.size());
    auto *cacheMetaPtr = static_cast<uint32_t *>(packCacheMeta.contents());
    uint32_t cacheDstOff = 0;
    uint32_t maxCacheCount = 0;
    for (const auto &item : batch) {
      const auto &L = lanes[item.lane];
      const uint32_t skip = L.used ? 0u : 1u;
      if (!L.predict || L.batchRows <= skip) continue;
      const uint32_t count = L.batchRows - skip;
      const uint32_t idx = static_cast<uint32_t>(cacheLanes.size());
      cacheMetaPtr[idx * 4 + 0] = cacheDstOff;
      cacheMetaPtr[idx * 4 + 1] = L.batchRowOffset;
      cacheMetaPtr[idx * 4 + 2] = count;
      cacheMetaPtr[idx * 4 + 3] = (skip << 31) | item.lane;
      cacheLanes.push_back({cacheDstOff, count, L.used + skip - 1, L.pages});
      cacheDstOff += count;
      maxCacheCount = std::max(maxCacheCount, count);
    }
    if (!cacheLanes.empty()) {
      text.packMtpCacheRows(graph, targetIds, batchReadout, prevReadouts, packCacheMeta, mtpCacheTokens, mtpCacheHidden,
                            maxCacheCount, static_cast<uint32_t>(cacheLanes.size()));
      text.predict(graph, weights.predictor, history.back(), mtpCacheTokens, weights.embedding, mtpCacheHidden,
                   cacheLanes, true);
    }

    auto ticket = backend.submitCommandAsync(graph.command(), std::move(completion));
    for (const auto &item : batch) lanes[item.lane].used += lanes[item.lane].batchRows;
    return ticket;
  }
};

NemoChonk::NemoChonk(MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
                     uint32_t imagePatches, uint32_t lanes, bool quantizeTrunk, NemoExpertStreaming expertStreaming)
    : impl_(std::make_unique<Impl>(backend, directory, context, chunk, imagePatches, lanes, quantizeTrunk,
                                   expertStreaming)) {}

NemoChonk::~NemoChonk() = default;
WeightMemory &NemoChonk::weightMemory() noexcept { return *impl_->weightMem; }
std::span<ElasticPool *const> NemoChonk::pools() noexcept { return impl_->elasticPools; }
std::optional<ExpertStoreStats> NemoChonk::expertStoreStats() const {
  if (!impl_->expertStore) return std::nullopt;
  return impl_->expertStore->stats();
}
bool NemoChonk::streamsExperts() const noexcept { return impl_->expertStore != nullptr; }
metal::AllocationResult NemoChonk::growExpertChunk(const metal::AllocationAdmission &admit) {
  if (!impl_->expertStore) return {};
  return impl_->expertStore->growTowardCap(admit);
}
uint64_t NemoChonk::visionArenaBytes() const noexcept { return impl_->encoder ? impl_->encoder->arenaBytes() : 0; }
uint32_t NemoChonk::lanes() const noexcept { return impl_->numLanes; }
uint32_t NemoChonk::poolPages() const noexcept { return impl_->poolPages; }

void NemoChonk::reset(bool predict, uint32_t lane) {
  dropImages(lane);
  impl_->resetLane(lane);
  impl_->laneAt(lane).predict = predict;
}

void NemoChonk::dropImages(uint32_t lane) { impl_->laneAt(lane).images.clear(); }

void NemoChonk::prepareImages(const ModelRequest &request, uint32_t laneIndex) {
  auto &model = *impl_;
  auto &lane = model.laneAt(laneIndex);
  auto &backend = model.backend;
  auto pixels = request.imagePixels;
  for (const auto &image : request.images) {
    const auto bytes = image.pixelBytes(imagePatchPixels);
    const auto width = image.gridWidth / 2, height = image.gridHeight / 2;
    if (image.offset + image.tokens + height <= request.restoredTokens) {
      if (!image.pixelsOmitted) {
        if (pixels.size() < bytes) throw std::invalid_argument("invalid Pixtral image span");
        pixels = pixels.subspan(bytes);
      }
      continue;
    }
    if (!model.encoder || image.pixelsOmitted || pixels.size() < bytes ||
        uint64_t{image.offset} + image.tokens + height > request.prompt.size())
      throw std::invalid_argument("invalid Pixtral image span");
    const auto input = shared(backend, bytes, "Pixtral image");
    std::memcpy(input.contents(), pixels.data(), bytes);
    pixels = pixels.subspan(bytes);
    const auto output = shared(backend, image.tokens * Impl::rowBytes, "image embeddings");
    CommandGraph graph;
    model.encoder->encode(graph, image.grid(), input, output);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    // Each grid row has its own separator. Those positions keep the text
    // embedding even when the row straddles two prefill commands.
    for (uint32_t y = 0; y < height; ++y) {
      const auto start = image.offset + y * (width + 1);
      const auto row = request.prompt.subspan(start, width);
      if (!std::ranges::all_of(row, [](uint32_t id) { return id == 10; }) ||
          request.prompt[start + width] != (y + 1 == height ? 13u : 12u))
        throw std::invalid_argument("invalid Pixtral image markers");
      lane.images.push_back({start, width, backend.view(output, y * width * Impl::rowBytes, width * Impl::rowBytes)});
    }
  }
}

uint32_t NemoChonk::length(uint32_t lane) const noexcept { return impl_->lanes.at(lane).used; }

std::span<const float> NemoChonk::append(std::span<const uint32_t> tokens) {
  auto &lane = impl_->laneAt(0);
  if (tokens.empty() || tokens.size() > impl_->context - lane.used)
    throw std::invalid_argument("NemoChonk input outside the context window");
  if (std::any_of(tokens.begin(), tokens.end(), [](auto id) { return id >= vocabulary; }))
    throw std::invalid_argument("NemoChonk token outside the vocabulary");
  const uint32_t perLanePages = pageCount(impl_->context);
  std::vector<uint32_t> identityPages(perLanePages);
  for (uint32_t i = 0; i < perLanePages; ++i) identityPages[i] = i;
  while (!tokens.empty()) {
    const auto part = tokens.first(std::min<size_t>(impl_->capacity, tokens.size()));
    tokens = tokens.subspan(part.size());
    const LaneSubmit item{0u, part, tokens.empty(), identityPages, 0u, {}};
    static_cast<void>(impl_->forwardBatch({&item, 1}, {}).wait());
    finishStep(0);
  }
  return logits(0);
}

metal::CommandTicket NemoChonk::submit(std::span<const uint32_t> tokens, bool last, std::span<const uint32_t> pages,
                                       metal::CommandCompletion completion, uint32_t proposals, DraftOptions options) {
  const LaneSubmit item{0u, tokens, last, pages, proposals, options};
  return submitBatch({&item, 1}, std::move(completion));
}

metal::CommandTicket NemoChonk::submitBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion) {
  return impl_->forwardBatch(batch, std::move(completion));
}

std::span<const float> NemoChonk::logits(uint32_t lane) const {
  return {static_cast<const float *>(impl_->laneAt(lane).logits.contents()), vocabulary};
}

uint32_t NemoChonk::proposal(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("prediction index");
  return static_cast<const uint32_t *>(impl_->targetIds.contents())[L.batchRowOffset + index + 1];
}

uint32_t NemoChonk::verifiedArgmax(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.usedGpuArgmax) throw std::out_of_range("verification argmax index");
  return static_cast<const uint32_t *>(impl_->batchGreedyIds.contents())[L.verifyOffset + index];
}

std::span<const float> NemoChonk::verifiedLogits(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.hasLogits) throw std::out_of_range("verification index");
  return {static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + index} * vocabulary,
          vocabulary};
}

std::span<const float> NemoChonk::draftLogits(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("draft logits index");
  return {static_cast<const float *>(impl_->batchDraftLogits.contents()) +
              (uint64_t{index} * impl_->numLanes + L.predSlot) * vocabulary,
          vocabulary};
}

std::optional<NemoFilteredLogits> NemoChonk::verifiedFiltered(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.hasFiltered) return std::nullopt;
  const uint32_t row = L.verifyOffset + index;
  const auto &s = static_cast<const TextLogitsSummary *>(impl_->filterSummaries.contents())[row];
  const auto *tg = static_cast<const float *>(impl_->filterTgSums.contents()) + uint64_t{row} * TEXT_FILTER_GROUPS;
  double sum = 0.0;
  for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) sum += tg[g];
  const auto *cands =
      static_cast<const TextCandidate *>(impl_->filterCandidates.contents()) + uint64_t{row} * TEXT_MAX_CANDIDATES;
  return NemoFilteredLogits{s.max_val, s.nonfinite != 0, s.overflow != 0, sum,
                            {cands, std::min<uint32_t>(s.count, TEXT_MAX_CANDIDATES)}};
}

std::optional<NemoFilteredLogits> NemoChonk::draftFiltered(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending || !L.hasDraftFiltered) return std::nullopt;
  const uint32_t row = index * impl_->numLanes + L.predSlot;
  const auto &s = static_cast<const TextLogitsSummary *>(impl_->draftFilterSummaries.contents())[row];
  const auto *tg =
      static_cast<const float *>(impl_->draftFilterTgSums.contents()) + uint64_t{row} * TEXT_FILTER_GROUPS;
  double sum = 0.0;
  for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) sum += tg[g];
  return NemoFilteredLogits{s.max_val, s.nonfinite != 0, s.overflow != 0, sum, {}};
}

void NemoChonk::commit(uint32_t acceptedProposals, uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.pending || acceptedProposals > L.pending) throw std::invalid_argument("invalid verified prefix");
  for (auto &state : L.states) ops::DeltaProduct::commit(state, acceptedProposals + 1);
  L.used -= L.pending - acceptedProposals;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + acceptedProposals} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + acceptedProposals} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
  L.pending = 0;
}

void NemoChonk::finishStep(uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.batchRows) return;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + L.batchRows - 1} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
}

uint64_t NemoChonk::pageBytes() {
  const uint64_t targetLayers = static_cast<uint64_t>(std::ranges::count(kLayers, '*'));
  const uint64_t targetPerToken = 2 * (SPARSE_MQA_WIDTH + SPARSE_MQA_WIDTH / 128u) + SPARSE_INDEX_WIDTH + 1u;
  const uint64_t predictorPerToken = 2 * SPARSE_MQA_WIDTH * 2 + SPARSE_INDEX_WIDTH + 1u;
  return kv::kPageTokens * (targetLayers * targetPerToken + predictorPerToken);
}

uint64_t NemoChonk::stateSnapshotBytes() {
  const uint64_t deltaLayers = static_cast<uint64_t>(std::ranges::count(kLayers, 'M'));
  uint64_t perLayer = ops::DeltaProduct::stateBytes;
  for (uint32_t j = 0; j < 3; ++j) perLayer += uint64_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
  return deltaLayers * perLayer + Impl::rowBytes;
}

void NemoChonk::captureState(uint32_t laneIndex, std::span<uint8_t> dst) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (L.pending) throw std::logic_error("cannot capture uncommitted NemoChonk state");
  if (dst.size() != stateSnapshotBytes()) throw std::invalid_argument("invalid NemoChonk state snapshot size");
  size_t off = 0;
  for (const auto &s : L.states) {
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      const auto *src = static_cast<const uint8_t *>(s.history[j].contents()) + size_t{s.slot} * bytes;
      std::memcpy(dst.data() + off, src, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    const auto *src = static_cast<const uint8_t *>(s.memory.contents()) + size_t{s.slot} * memBytes;
    std::memcpy(dst.data() + off, src, memBytes);
    off += memBytes;
  }
  const auto *readout = static_cast<const uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dst.data() + off, readout, Impl::rowBytes);
}

void NemoChonk::restoreState(uint32_t laneIndex, uint32_t boundary, std::span<const uint8_t> src, bool predict) {
  auto &L = impl_->laneAt(laneIndex);
  if (boundary > impl_->context || src.size() != stateSnapshotBytes())
    throw std::invalid_argument("invalid NemoChonk state restore");
  size_t off = 0;
  for (auto &s : L.states) {
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      std::memcpy(s.history[j].contents(), src.data() + off, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    std::memcpy(s.memory.contents(), src.data() + off, memBytes);
    off += memBytes;
    s.slot = 0;
  }
  auto *readout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(readout, src.data() + off, Impl::rowBytes);
  L.used = boundary;
  L.pending = 0;
  L.predict = predict;
  L.batchRowOffset = L.batchRows = L.verifyOffset = L.verifyCount = L.predSlot = 0;
  L.usedGpuArgmax = L.hasLogits = L.hasFiltered = L.hasDraftFiltered = false;
}

void NemoChonk::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      auto *base = static_cast<uint8_t *>(buffer.contents());
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      std::memmove(base + to * bytes, base + from * bytes, bytes);
    }
}

void NemoChonk::clearPage(uint32_t page) {
  if (page >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      std::memset(static_cast<uint8_t *>(buffer.contents()) + page * bytes, 0, bytes);
    }
}

} // namespace splash::model
