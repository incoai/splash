#include "model/NemoChonk.hpp"

#include "StderrLine.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Sampling.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "metal/abi/QuantTables.h"
#include "model/LatentExpertStore.hpp"
#include "model/Model.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/StepScratch.hpp"
#include "model/WeightImages.hpp"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Embedding.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"
#include "ops/SparseSelect.hpp"
#include "ops/AneDelta.hpp"
#include "StderrLine.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

constexpr std::string_view kLayers = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
constexpr auto kEmbeddedPredictor = "blk.40.nextn.eh_proj.weight";
constexpr auto kPredictorFile = "predictor/mtp.gguf";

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
  TextMatrix embedding;
  std::vector<Layer> layers;
  ops::WideReader readout;
  TextMatrix output;
  ops::PredictionWeights predictor;
};

constexpr uint32_t kExpandChannels = LATENT_EXPERTS * LATENT_HIDDEN;
constexpr uint32_t kContractChannels = LATENT_EXPERTS * LATENT_WIDTH;
constexpr uint64_t kExpertInt8BaseBytes = kExpandChannels + kContractChannels;
// All target layers share the correction allowance reserved at admission.
constexpr uint64_t kMaxExpertInt8CorrectionBytes = 8ULL << 20;

struct ExpertInt8Image {
  std::vector<uint8_t> bases;
  std::vector<LatentInt8Correction> corrections;
  std::vector<uint8_t> blocks;

  size_t bytes() const {
    return bases.size() + corrections.size() * sizeof(LatentInt8Correction) + blocks.size();
  }
};

// Both checkpoint loaders leave the same contiguous UE8M0 banks. Never
// unpack or copy the MXFP4 weights: each base covers one output channel.
ExpertInt8Image expertInt8Image(const uint8_t *expand, const uint8_t *contract, std::atomic<int64_t> &remaining) {
  ExpertInt8Image image;
  image.bases.resize(kExpertInt8BaseBytes);
  auto scan = [&]<uint32_t Inputs>(const uint8_t *exponents, uint32_t channels, uint8_t *bases) {
    constexpr uint32_t blocks = Inputs / 32;
    for (uint32_t c = 0; c < channels; ++c, exponents += blocks) {
      uint8_t lo = 255, hi = 0;
      for (uint32_t b = 0; b < blocks; ++b) {
        lo = std::min(lo, exponents[b]);
        hi = std::max(hi, exponents[b]);
      }
      if (lo < 2 || hi > 252) return false;
      bases[c] = lo;
      if (hi - lo <= 3) continue;
      if constexpr (Inputs == LATENT_WIDTH) return false;
      // On wide W2 channels keep the highest four exponents together.
      // The sparse tail consists of the blocks below that window.
      bases[c] = hi - 3;
      const int64_t bytes = sizeof(LatentInt8Correction) +
                            std::count_if(exponents, exponents + blocks, [&](uint8_t e) { return e < bases[c]; });
      if (remaining.fetch_sub(bytes, std::memory_order_relaxed) < bytes) return false;
      const auto begin = static_cast<uint32_t>(image.blocks.size());
      for (uint32_t b = 0; b < blocks; ++b)
        if (exponents[b] < bases[c]) image.blocks.push_back(static_cast<uint8_t>(b));
      image.corrections.push_back({c, begin, static_cast<uint32_t>(image.blocks.size())});
    }
    return true;
  };
  if (!scan.operator()<LATENT_WIDTH>(expand, kExpandChannels, image.bases.data())) return {};
  if (!scan.operator()<LATENT_HIDDEN>(contract, kContractChannels, image.bases.data() + kExpandChannels))
    return {};
  return image;
}

void prepareExpertInt8(MetalBackend &backend, WeightImages &storage, Weights &weights) {
  std::vector<ops::LatentWeights *> layers;
  for (auto &layer : weights.layers)
    if (layer.ffn && layer.ffn->shortcut) layers.push_back(&layer.ffn->shortcut->weights);
  std::vector<ExpertInt8Image> images(layers.size());
  auto build = [](const MetalBuffer &expand, const MetalBuffer &contract, std::atomic<int64_t> &remaining) {
    return expertInt8Image(static_cast<const uint8_t *>(expand.contents()),
                           static_cast<const uint8_t *>(contract.contents()), remaining);
  };
  std::atomic<int64_t> remaining{kMaxExpertInt8CorrectionBytes};
  parallelFor(layers.size(), [&](size_t i, unsigned) {
    images[i] = build(layers[i]->expand.scales, layers[i]->contract.scales, remaining);
  });
  // Validate the whole target before publishing any layer. The predictor
  // never prefills through this path and needs no metadata.
  for (const auto &image : images) {
    if (!image.bases.empty()) continue;
    logWarning(remaining < 0 ? "Nano expert INT8 disabled: W2 corrections exceed the memory budget"
                             : "Nano expert INT8 disabled: unsupported MXFP4 exponent range or W1 span above 3");
    return;
  }
  for (size_t i = 0; i < layers.size(); ++i) {
    auto &w = *layers[i];
    const auto baseBytes = images[i].bases.size(), blockBytes = images[i].blocks.size();
    const auto jobBytes = images[i].corrections.size() * sizeof(LatentInt8Correction);
    // Keep the image in normal weight release/restore order. Consume the
    // initial scan once; a later restore rebuilds from the restored banks.
    auto buffer = storage.loadBuffer(
        "expert INT8 " + std::to_string(i), baseBytes + jobBytes + blockBytes,
        [initial = std::move(images[i]), expand = w.expand.scales, contract = w.contract.scales,
         build](std::span<uint8_t> dst, const MetalBuffer &) mutable {
          auto image = std::exchange(initial, {});
          if (image.bases.empty()) {
            std::atomic<int64_t> budget{static_cast<int64_t>(dst.size() - kExpertInt8BaseBytes)};
            image = build(expand, contract, budget);
          }
          if (image.bytes() != dst.size()) throw WeightStoreError("Nano expert INT8 metadata changed");
          std::memcpy(dst.data(), image.bases.data(), image.bases.size());
          if (image.blocks.empty()) return;
          std::memcpy(dst.data() + image.bases.size(), image.corrections.data(),
                      image.corrections.size() * sizeof(LatentInt8Correction));
          std::memcpy(dst.data() + dst.size() - image.blocks.size(), image.blocks.data(), image.blocks.size());
        });
    auto metadata = std::make_shared<ops::LatentInt8>();
    metadata->expandBase = backend.view(buffer, 0, kExpandChannels);
    metadata->contractBase = backend.view(buffer, kExpandChannels, kContractChannels);
    if (jobBytes) {
      metadata->corrections = backend.view(buffer, baseBytes, jobBytes);
      metadata->blocks = backend.view(buffer, baseBytes + jobBytes, blockBytes);
    }
    w.int8 = std::move(metadata);
  }
}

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

// --head-screen's rows, whole tiles, and their two-bit codes and scales.
constexpr uint32_t screenRows(uint32_t rows) {
  return (rows + TEXT_PROXY_TILE_ROWS - 1u) / TEXT_PROXY_TILE_ROWS * TEXT_PROXY_TILE_ROWS;
}
constexpr uint64_t screenBytes(uint32_t rows) { return uint64_t{screenRows(rows)} * (TEXT_PROXY_GPS * 20u + 4u); }

uint16_t floatToBf16(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float bf16ToFloat(uint16_t b) noexcept {
  const uint32_t u = uint32_t{b} << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void quantizeBf16RowToSplitQ8(const uint16_t *src, int8_t *dstCode, uint16_t *dstScale, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    float vals[32];
    float maxAbs = 0.0f;
    for (uint32_t k = 0; k < 32u; ++k) {
      const float f = bf16ToFloat(src[b * 32u + k]);
      vals[k] = f;
      const float a = std::fabs(f);
      if (a > maxAbs) maxAbs = a;
    }
    const uint16_t bfScale = floatToBf16(maxAbs / 127.0f);
    dstScale[b] = bfScale;
    const float roundedScale = bf16ToFloat(bfScale);
    const float inv = roundedScale > 0.0f ? 1.0f / roundedScale : 0.0f;
    int8_t *outBlk = dstCode + b * 32u;
    for (uint32_t k = 0; k < 32u; ++k)
      outBlk[k] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(vals[k] * inv)), -127, 127));
  }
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

  Weights load(bool skipPredictor = false) const {
    Weights result;
    result.embedding = trunkMatrix("tok_embeddings", NemoChonk::vocabulary, WIDE_WIDTH);
    for (size_t i = 0; i < kLayers.size(); ++i) {
      if (kLayers[i] == 'E') continue;
      result.layers.push_back(loadLayer(i));
    }
    result.readout = reader("wide_residual_readout.", "norm.");
    result.output = trunkMatrix("output", NemoChonk::vocabulary, WIDE_WIDTH);
    if (!skipPredictor) {
      const std::string p = "mtp_layers.0.";
      auto norm = [&](const std::string &name) { return tensor(name + ".weight", {WIDE_WIDTH}); };
      result.predictor = {norm("mtp_norm_e"), norm("mtp_norm_h"), trunkMatrix("mtp_linear", WIDE_WIDTH, 2 * WIDE_WIDTH),
                          norm(p + "attention_norm"), norm(p + "shortcut_moe_pre_norm"), norm(p + "ffn_norm"),
                          norm("mtp_norm"), sparse(p + "attention."),
                          trunkMatrix(p + "shared_experts.w1", LATENT_HIDDEN, WIDE_WIDTH),
                          trunkMatrix(p + "shared_experts.w2", WIDE_WIDTH, LATENT_HIDDEN), latent(p)};
    }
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
            for (uint32_t r = rBegin; r < rEnd; ++r)
              quantizeBf16RowToSplitQ8(raw.data() + uint64_t{r} * in, codes + uint64_t{r} * in,
                                       scales + uint64_t{r} * blocks, in);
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

struct GgufBlockSpec final {
  bool sparse;
  bool dense;
  bool moe;
};

constexpr std::array<GgufBlockSpec, 40> kGgufBlocks{{
    {false, true, false},  {false, true, false},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, false, true},  {false, false, true},
    {false, false, false}, {true, false, true},   {false, false, true},  {false, false, true},
    {false, false, true},  {false, false, false}, {true, false, true},   {false, false, true},
    {false, false, true},  {false, false, true},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, true, false},  {false, true, false},
}};

float fp16ToFloat(uint16_t h) noexcept {
  __fp16 v{};
  std::memcpy(&v, &h, sizeof(v));
  return static_cast<float>(v);
}

uint16_t probToLogitBf16(double p) noexcept {
  p = std::clamp(p, 1e-9, 1.0 - 1e-7);
  return floatToBf16(static_cast<float>(std::log(p / (1.0 - p))));
}

bool ggufShapeMatches(const std::vector<uint64_t> &dims, std::initializer_list<uint64_t> expected) {
  size_t gotLen = dims.size();
  while (gotLen > 1 && dims[gotLen - 1] == 1) --gotLen;
  size_t expLen = expected.size();
  const uint64_t *exp = expected.begin();
  while (expLen > 1 && exp[expLen - 1] == 1) --expLen;
  if (gotLen != expLen) return false;
  for (size_t i = 0; i < gotLen; ++i)
    if (dims[i] != exp[i]) return false;
  return true;
}

void permuteGdpRows(const uint8_t *src, uint8_t *dst, uint32_t dim, uint64_t rowBytes) noexcept {
  for (uint32_t s = 0; s < GDP_STEPS; ++s) {
    for (uint32_t h = 0; h < GDP_HEADS; ++h) {
      const uint64_t srcRow = (uint64_t{s} * GDP_HEADS + h) * dim;
      const uint64_t dstRow = (uint64_t{h} * GDP_STEPS + s) * dim;
      std::memcpy(dst + dstRow * rowBytes, src + srcRow * rowBytes, uint64_t{dim} * rowBytes);
    }
  }
}

void unpackGgmlQ8Row(const uint8_t *rowRaw, int8_t *dstCode, uint16_t *dstScale, uint32_t in,
                     bool keepFp16Scales = false) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = rowRaw + uint64_t{b} * 34u;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    dstScale[b] = keepFp16Scales ? d16 : floatToBf16(fp16ToFloat(d16));
    std::memcpy(dstCode + b * 32u, blk + 2, 32u);
  }
}

void dequantGgmlQ8RowToBf16(const uint8_t *rowRaw, uint16_t *dstBf16, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = rowRaw + uint64_t{b} * 34u;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    const float d = fp16ToFloat(d16);
    const auto *qs = reinterpret_cast<const int8_t *>(blk + 2);
    for (uint32_t k = 0; k < 32u; ++k) dstBf16[b * 32u + k] = floatToBf16(d * static_cast<float>(qs[k]));
  }
}

void readGgufRaw(const GgufFile &file, const GgufTensor &t, std::span<uint8_t> dst) {
  if (dst.size() != t.bytes) throw WeightStoreError("unexpected GGUF byte count for " + t.name);
  const WeightSource &src = file.source(t.file);
  src.readData(t.offset, dst);
  src.checkUnchanged();
}

constexpr uint32_t kGgmlQ4K = 12, kGgmlQ5K = 13, kGgmlQ6K = 14, kGgmlIQ2XXS = 16, kGgmlIQ4XS = 23;

// 256 floats as one Q4_K block, each 32 of them on its own 16 levels: what dequantGgmlBlock reads back.
void encodeQ4K(const float *x, uint8_t *b) {
  float step[8], least[8], maxStep = 0.f, maxLeast = 0.f;
  for (uint32_t j = 0; j < 8; ++j) {
    float low = 0.f, high = 0.f;
    for (uint32_t i = 0; i < 32; ++i) low = std::min(low, x[j * 32u + i]), high = std::max(high, x[j * 32u + i]);
    step[j] = (high - low) / 15.f;
    least[j] = -low;
    maxStep = std::max(maxStep, step[j]);
    maxLeast = std::max(maxLeast, least[j]);
  }
  const __fp16 d = __fp16(maxStep / 63.f), dmin = __fp16(maxLeast / 63.f);
  std::memcpy(b, &d, 2);
  std::memcpy(b + 2, &dmin, 2);
  uint32_t s[8], m[8];
  for (uint32_t j = 0; j < 8; ++j) {
    s[j] = float(d) > 0.f ? std::min(63u, uint32_t(std::lround(step[j] / float(d)))) : 0u;
    m[j] = float(dmin) > 0.f ? std::min(63u, uint32_t(std::lround(least[j] / float(dmin)))) : 0u;
  }
  uint8_t *sc = b + 4;
  for (uint32_t j = 0; j < 4; ++j) {
    sc[j] = uint8_t(s[j] | (s[j + 4] >> 4) << 6);
    sc[j + 4] = uint8_t(m[j] | (m[j + 4] >> 4) << 6);
    sc[j + 8] = uint8_t((s[j + 4] & 15u) | (m[j + 4] & 15u) << 4);
  }
  for (uint32_t j = 0; j < 8; ++j) {
    uint8_t *codes = b + 16 + (j >> 1) * 32u;
    const float unit = float(d) * float(s[j]), zero = float(dmin) * float(m[j]);
    for (uint32_t i = 0; i < 32; ++i) {
      const long code = unit > 0.f ? std::clamp(std::lround((x[j * 32u + i] + zero) / unit), 0l, 15l) : 0l;
      if (j & 1u) codes[i] = uint8_t(codes[i] | code << 4);
      else codes[i] = uint8_t(code);
    }
  }
}

// One block of 256 weights of ggml's Q4_K, Q5_K, Q6_K, IQ4_XS or IQ2_XXS.
void dequantGgmlBlock(uint32_t type, const uint8_t *b, float *out) {
  auto half = [](const uint8_t *p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return fp16ToFloat(v);
  };
  if (type == kGgmlQ4K || type == kGgmlQ5K) {
    const float d = half(b), dmin = half(b + 2);
    const uint8_t *sc = b + 4, *high = b + 16, *q = type == kGgmlQ5K ? b + 48 : b + 16;
    for (uint32_t j = 0; j < 8; ++j) {
      const uint32_t scale = j < 4 ? sc[j] & 63u : (sc[j + 4] & 15u) | (sc[j - 4] >> 6) << 4;
      const uint32_t least = j < 4 ? sc[j + 4] & 63u : (sc[j + 4] >> 4) | (sc[j] >> 6) << 4;
      const uint8_t *codes = q + (j >> 1) * 32u;
      for (uint32_t i = 0; i < 32; ++i) {
        uint32_t code = (codes[i] >> (4u * (j & 1u))) & 15u;
        if (type == kGgmlQ5K) code |= ((high[i] >> j) & 1u) << 4;
        out[j * 32u + i] = d * float(scale) * float(code) - dmin * float(least);
      }
    }
  } else if (type == kGgmlQ6K) {
    const float d = half(b + 208);
    const auto *sc = reinterpret_cast<const int8_t *>(b + 192);
    for (uint32_t i = 0; i < 256; ++i) {
      const uint32_t part = i / 128u, at = i % 128u;
      const uint32_t low = (b[part * 64u + at % 64u] >> (at < 64u ? 0u : 4u)) & 15u;
      const uint32_t top = (b[128u + part * 32u + at % 32u] >> (2u * (at / 32u))) & 3u;
      out[i] = d * float(sc[i / 16u]) * float(int(low | top << 4) - 32);
    }
  } else if (type == kGgmlIQ4XS) {
    static constexpr std::array<int8_t, 16> levels{-127, -104, -83, -65, -49, -35, -22, -10,
                                                   1,    13,   25,  38,  53,  69,  89,  113};
    const float d = half(b);
    const uint32_t high = b[2] | uint32_t{b[3]} << 8;
    for (uint32_t j = 0; j < 8; ++j) {
      const uint32_t low = (b[4 + j / 2u] >> (4u * (j & 1u))) & 15u;
      const float scale = d * float(int(low | ((high >> (2u * j)) & 3u) << 4) - 32);
      const uint8_t *codes = b + 8 + j * 16u;
      for (uint32_t i = 0; i < 16; ++i) {
        out[j * 32u + i] = scale * float(levels[codes[i] & 15u]);
        out[j * 32u + 16u + i] = scale * float(levels[codes[i] >> 4]);
      }
    }
  } else {
    const float d = half(b);
    for (uint32_t g = 0; g < 8; ++g) {
      uint32_t index, signs;
      std::memcpy(&index, b + 2 + g * 8u, 4);
      std::memcpy(&signs, b + 6 + g * 8u, 4);
      const float scale = d * float(1u + 2u * (signs >> 28)) * 0.125f;
      for (uint32_t l = 0; l < 4; ++l) {
        const uint64_t grid = kIQ2XXSGrid[(index >> (8u * l)) & 255u];
        uint32_t sign = (signs >> (7u * l)) & 127u;
        sign |= (uint32_t(__builtin_popcount(sign)) & 1u) << 7;
        for (uint32_t i = 0; i < 8; ++i) {
          const float v = scale * float((grid >> (8u * i)) & 255u);
          out[g * 32u + l * 8u + i] = (sign >> i) & 1u ? -v : v;
        }
      }
    }
  }
}

} // namespace

void convertRawToBf16(uint32_t type, const uint8_t *raw, uint16_t *dst, uint64_t rows, uint32_t cols) {
  if (type == kGgmlQ4K || type == kGgmlQ5K || type == kGgmlQ6K || type == kGgmlIQ4XS || type == kGgmlIQ2XXS) {
    const uint64_t blockBytes = type == kGgmlQ4K     ? 144u
                                : type == kGgmlQ5K   ? 176u
                                : type == kGgmlQ6K   ? 210u
                                : type == kGgmlIQ4XS ? 136u
                                                     : 66u;
    const uint64_t blocks = rows * (cols / 256u);
    const uint64_t workers = blocks >= 4096 ? 8u : 1u, chunk = (blocks + workers - 1u) / workers;
    auto run = [&](uint64_t begin, uint64_t end) {
      std::array<float, 256> values;
      for (uint64_t k = begin; k < end; ++k) {
        dequantGgmlBlock(type, raw + k * blockBytes, values.data());
        for (uint32_t i = 0; i < 256; ++i) dst[k * 256u + i] = floatToBf16(values[i]);
      }
    };
    std::vector<std::thread> threads;
    for (uint64_t w = 1; w < workers; ++w)
      if (w * chunk < blocks) threads.emplace_back(run, w * chunk, std::min(blocks, (w + 1u) * chunk));
    run(0, std::min(blocks, chunk));
    for (auto &th : threads) th.join();
    return;
  }
  const uint64_t elems = rows * cols;
  if (type == ggml::kBF16) {
    std::memcpy(dst, raw, elems * 2u);
  } else if (type == ggml::kF32) {
    const auto *src = reinterpret_cast<const float *>(raw);
    for (uint64_t i = 0; i < elems; ++i) dst[i] = floatToBf16(src[i]);
  } else if (type == ggml::kF16) {
    const auto *src = reinterpret_cast<const uint16_t *>(raw);
    for (uint64_t i = 0; i < elems; ++i) dst[i] = floatToBf16(fp16ToFloat(src[i]));
  } else if (type == ggml::kQ8_0) {
    const uint64_t rowBytes = uint64_t{cols / 32u} * 34u;
    const uint32_t workers =
        rows >= 1024 ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency())) : 1u;
    auto run = [&](uint64_t rBegin, uint64_t rEnd) {
      for (uint64_t r = rBegin; r < rEnd; ++r)
        dequantGgmlQ8RowToBf16(raw + r * rowBytes, dst + r * cols, cols);
    };
    if (workers == 1u) {
      run(0, rows);
    } else {
      std::vector<std::thread> threads;
      const uint64_t chunk = (rows + workers - 1u) / workers;
      for (uint32_t w = 0; w < workers; ++w) {
        const uint64_t b = w * chunk, e = std::min(rows, b + chunk);
        if (b < e) threads.emplace_back(run, b, e);
      }
      for (auto &th : threads) th.join();
    }
  } else {
    throw WeightStoreError("unsupported GGUF float/Q8 type " + ggmlTypeName(type));
  }
}

namespace {

void checkGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "nemochonk") throw WeightStoreError("expected nemochonk GGUF architecture");
  const uint64_t blocks = m.unsignedValue("nemochonk.block_count").value_or(0);
  const uint64_t mtp = m.unsignedValue("nemochonk.nextn_predict_layers").value_or(0);
  if (mtp > 1 || blocks != kGgufBlocks.size() + mtp)
    throw WeightStoreError("unsupported nemochonk GGUF block_count");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw WeightStoreError("unsupported GGUF metadata " + std::string(key));
  };
  auto reqF = [&](std::string_view key, double want, double tol) {
    const auto got = m.floatValue(key);
    if (!got || std::fabs(*got - want) > tol) throw WeightStoreError("unsupported GGUF metadata " + std::string(key));
  };
  reqU("nemochonk.embedding_length", WIDE_WIDTH);
  reqU("nemochonk.context_length", NemoChonk::maximumContext);
  reqU("nemochonk.attention.head_count", SPARSE_QUERY_HEADS);
  reqU("nemochonk.attention.key_length", SPARSE_MQA_WIDTH);
  reqU("nemochonk.attention.value_length", SPARSE_MQA_WIDTH);
  reqU("nemochonk.expert_count", LATENT_EXPERTS);
  reqU("nemochonk.expert_used_count", LATENT_ROUTES);
  reqU("nemochonk.expert_shared_count", 1);
  reqU("nemochonk.moe_latent_size", LATENT_WIDTH);
  reqU("nemochonk.hyper_connection.count", 3);
  reqU("nemochonk.expert_gating_func", 2);
  reqU("nemochonk.expert_weights_norm", 1);
  reqU("nemochonk.ssm.conv_kernel", GDP_TAPS);
  reqU("nemochonk.ssm.group_count", GDP_HEADS);
  reqU("nemochonk.ssm.state_size", GDP_KEY);
  reqU("nemochonk.ssm.time_step_rank", GDP_HEADS);
  reqU("nemochonk.ssm.inner_size", GDP_OUTPUT);
  reqU("nemochonk.attention.indexer.head_count", SPARSE_INDEX_HEADS);
  reqU("nemochonk.attention.indexer.key_length", SPARSE_INDEX_WIDTH);
  reqU("nemochonk.attention.indexer.top_k", SPARSE_KEYS);
  reqF("nemochonk.expert_weights_scale", 3.16, 1e-4);
  reqF("nemochonk.attention.layer_norm_rms_epsilon", 1e-5, 1e-7);

  const auto kv = file.numericArray("nemochonk.attention.head_count_kv");
  const auto ff = file.numericArray("nemochonk.feed_forward_length");
  const auto eff = file.numericArray("nemochonk.expert_feed_forward_length");
  if (!kv || !ff || !eff || kv->size() != kGgufBlocks.size() || ff->size() != kGgufBlocks.size() ||
      eff->size() != kGgufBlocks.size())
    throw WeightStoreError("unsupported nemochonk GGUF per-layer arrays");
  for (size_t i = 0; i < kGgufBlocks.size(); ++i) {
    const auto &spec = kGgufBlocks[i];
    if ((*kv)[i] != (spec.sparse ? 1.0 : 0.0) || (*ff)[i] != (spec.dense ? 12288.0 : 0.0) ||
        (*eff)[i] != (spec.moe ? double(LATENT_HIDDEN) : 0.0))
      throw WeightStoreError("unsupported nemochonk GGUF layer layout at block " + std::to_string(i));
  }
}

void checkPixtralGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "clip") throw WeightStoreError("expected clip GGUF vision projector");
  const std::string proj = m.stringValue("clip.projector_type")
                               .value_or(m.stringValue("clip.vision.projector_type").value_or(""));
  if (proj != "pixtral" || m.unsignedValue("clip.use_silu") != 1)
    throw WeightStoreError("unsupported Pixtral GGUF projector type");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw WeightStoreError("unsupported Pixtral GGUF metadata " + std::string(key));
  };
  reqU("clip.vision.block_count", 30);
  reqU("clip.vision.embedding_length", ops::Pixtral::hidden);
  reqU("clip.vision.attention.head_count", 16);
  reqU("clip.vision.feed_forward_length", ops::Pixtral::intermediate);
  reqU("clip.vision.projection_dim", WIDE_WIDTH);
  reqU("clip.vision.patch_size", ops::Pixtral::patch);
  reqU("clip.vision.spatial_merge_size", 2);
  reqU("clip.vision.image_size", 1540);
  const auto theta = m.floatValue("clip.rope.freq_base");
  if (!theta || std::fabs(*theta - 10000.0) > 1e-2) throw WeightStoreError("unsupported Pixtral GGUF rope.freq_base");
}

class GgufLoader final {
public:
  GgufLoader(const GgufFile &target, const GgufFile *mtp, WeightImages *storage, MetalBackend *backend = nullptr,
             bool quantizeTrunk = false, std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr,
             std::span<const uint32_t> headRows = {}, uint32_t rowBits = 0, bool headScreen = false)
      : target_(target), mtp_(mtp), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources), headRows_(headRows), rowBits_(rowBits), headScreen_(headScreen) {}

  [[nodiscard]] gguf::WeightModes weightModes() const noexcept {
    return {originalBytes_, autoBytes_, originalBytes_ != autoBytes_};
  }

  static std::array<uint32_t, 2> expertFormats(const GgufFile &file, const std::string &p) {
    return {expertFormat(file.require(p + "ffn_up_exps.weight")), expertFormat(file.require(p + "ffn_down_exps.weight"))};
  }

  static ops::PixtralWeights loadVision(const GgufFile &visionFile, WeightImages *storage) {
    checkPixtralGgufMetadata(visionFile);
    auto loadBf16 = [&](const std::string &name, std::initializer_list<uint64_t> dims, uint64_t elems) -> MetalBuffer {
      const GgufTensor &t = visionFile.require(name);
      if (!ggufShapeMatches(t.dims, dims) ||
          (t.type != ggml::kBF16 && t.type != ggml::kF32 && t.type != ggml::kF16))
        throw WeightStoreError("unexpected Pixtral GGUF type or shape for " + name);
      if (!storage) return {};
      return storage->loadBuffer(name, elems * 2u, [&visionFile, t, elems](std::span<uint8_t> dst, const MetalBuffer &) {
        if (t.type == ggml::kBF16) {
          readGgufRaw(visionFile, t, dst);
          return;
        }
        std::vector<uint8_t> raw(t.bytes);
        readGgufRaw(visionFile, t, raw);
        convertRawToBf16(t.type, raw.data(), reinterpret_cast<uint16_t *>(dst.data()), 1u,
                         static_cast<uint32_t>(elems));
      });
    };
    ops::PixtralWeights result;
    constexpr uint32_t w = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = loadBf16("v.patch_embd.weight", {14, 14, 3, w}, uint64_t{w} * 3u * 14u * 14u);
    result.inputNorm = loadBf16("v.pre_ln.weight", {w}, w);
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const std::string p = "v.blk." + std::to_string(i) + ".";
      auto attn = [&](const char *s) { return loadBf16(p + "attn_" + s + ".weight", {w, w}, uint64_t{w} * w); };
      result.blocks[i] = {loadBf16(p + "ln1.weight", {w}, w),
                          attn("q"), attn("k"), attn("v"), attn("out"),
                          loadBf16(p + "ln2.weight", {w}, w),
                          loadBf16(p + "ffn_gate.weight", {w, ff}, uint64_t{ff} * w),
                          loadBf16(p + "ffn_up.weight", {w, ff}, uint64_t{ff} * w),
                          loadBf16(p + "ffn_down.weight", {ff, w}, uint64_t{w} * ff)};
    }
    result.mergerNorm = loadBf16("mm.input_norm.weight", {w}, w);
    result.merge = loadBf16("mm.patch_merger.weight", {w * 4u, w}, uint64_t{w} * w * 4u);
    result.adaptIn = loadBf16("mm.1.weight", {w, WIDE_WIDTH}, uint64_t{WIDE_WIDTH} * w);
    result.adaptOut = loadBf16("mm.2.weight", {WIDE_WIDTH, WIDE_WIDTH}, uint64_t{WIDE_WIDTH} * WIDE_WIDTH);
    return result;
  }

  Weights load(bool *hasPredictorOut = nullptr, bool skipPredictor = false) {
    checkGgufMetadata(target_);
    const GgufFile *predFile = skipPredictor ? nullptr : (target_.find(kEmbeddedPredictor) ? &target_ : mtp_);
    const bool hasPred = predFile != nullptr;
    if (hasPredictorOut) *hasPredictorOut = hasPred;

    Weights result;
    result.embedding = embeddingMatrix(target_, "token_embd.weight", NemoChonk::vocabulary, WIDE_WIDTH);
    result.layers.reserve(kGgufBlocks.size());
    for (size_t b = 0; b < kGgufBlocks.size(); ++b) result.layers.push_back(loadBlock(b));
    result.readout = reader(target_, "hc_head_read.weight", "output_norm.weight");
    result.output = headRows_.empty()
                        ? trunkMatrix(target_, "output.weight", NemoChonk::vocabulary, WIDE_WIDTH)
                        : keptHead(target_);
    if (headScreen_) countFixed(screenBytes(result.output.outputs));
    if (hasPred) {
      constexpr uint64_t proxyBytes =
          uint64_t{TEXT_PROXY_TILES} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 20u + uint64_t{TEXT_PROXY_TOTAL_ROWS} * 4u;
      countFixed(proxyBytes);
      const std::string p = "blk.40.";
      auto norm = [&](const std::string &name) { return tensorBf16(*predFile, name, {WIDE_WIDTH}, 1u, WIDE_WIDTH); };
      result.predictor = {norm(p + "nextn.enorm.weight"),
                          norm(p + "nextn.hnorm.weight"),
                          trunkMatrix(*predFile, p + "nextn.eh_proj.weight", WIDE_WIDTH, 2u * WIDE_WIDTH),
                          norm(p + "attn_norm.weight"),
                          norm(p + "ffn_pre_exp_norm.weight"),
                          norm(p + "ffn_norm.weight"),
                          norm(p + "nextn.shared_head_norm.weight"),
                          sparse(*predFile, p),
                          trunkMatrix(*predFile, p + "ffn_up_shexp.weight", LATENT_HIDDEN, WIDE_WIDTH),
                          trunkMatrix(*predFile, p + "ffn_down_shexp.weight", WIDE_WIDTH, LATENT_HIDDEN),
                          latent(*predFile, p)};
    }
    return result;
  }

private:
  const GgufFile &target_;
  const GgufFile *mtp_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;
  std::span<const uint32_t> headRows_;
  // --row-bits: the bits a weight of the narrowed rows (narrows) is loaded with; 0 as stored.
  uint32_t rowBits_;
  bool headScreen_;
  uint64_t originalBytes_ = 0;
  uint64_t autoBytes_ = 0;

  void countFixed(uint64_t bytes) noexcept {
    originalBytes_ += bytes;
    autoBytes_ += bytes;
  }

  void countTrunk(uint32_t type, uint32_t out, uint32_t in) noexcept {
    const uint64_t q8 = uint64_t{out} * in + uint64_t{out} * (in / 32u) * 2u;
    const uint64_t bf = uint64_t{out} * in * 2u;
    originalBytes_ += (type == ggml::kQ8_0) ? q8 : bf;
    autoBytes_ += q8;
  }

  const GgufTensor &requireTensor(const GgufFile &file, const std::string &name,
                                  std::initializer_list<uint64_t> dims,
                                  std::initializer_list<uint32_t> types) const {
    const GgufTensor &t = file.require(name);
    if (!ggufShapeMatches(t.dims, dims)) throw WeightStoreError("unexpected GGUF shape for " + name);
    bool ok = false;
    for (uint32_t allowed : types)
      if (t.type == allowed) ok = true;
    if (!ok) throw WeightStoreError("unsupported GGUF type " + ggmlTypeName(t.type) + " for " + name);
    return t;
  }

  MetalBuffer tensorBf16(const GgufFile &file, const std::string &name, std::initializer_list<uint64_t> dims,
                         uint32_t rows, uint32_t cols, bool allowQ8 = false) {
    const GgufTensor &t = allowQ8 ? requireTensor(file, name, dims, {ggml::kBF16, ggml::kF32, ggml::kF16, ggml::kQ8_0})
                                  : requireTensor(file, name, dims, {ggml::kBF16, ggml::kF32, ggml::kF16});
    const uint64_t outBytes = uint64_t{rows} * cols * 2u;
    countFixed(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, outBytes, [&file, t, rows, cols](std::span<uint8_t> dst, const MetalBuffer &) {
      if (t.type == ggml::kBF16) {
        readGgufRaw(file, t, dst);
        return;
      }
      std::vector<uint8_t> raw(t.bytes);
      readGgufRaw(file, t, raw);
      convertRawToBf16(t.type, raw.data(), reinterpret_cast<uint16_t *>(dst.data()), rows, cols);
    });
  }

  MetalBuffer tensorF32(const GgufFile &file, const std::string &name, std::initializer_list<uint64_t> dims,
                        uint64_t elems) {
    const GgufTensor &t = requireTensor(file, name, dims, {ggml::kF32});
    const uint64_t outBytes = elems * 4u;
    countFixed(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, outBytes, [&file, t](std::span<uint8_t> dst, const MetalBuffer &) {
      readGgufRaw(file, t, dst);
    });
  }

  enum class HcTransform : uint8_t { Read, Write, MixDiag };

  MetalBuffer hcLogits(const GgufFile &file, const std::string &name, HcTransform kind) {
    const GgufTensor &t = (kind == HcTransform::MixDiag)
                              ? requireTensor(file, name, {3, 3}, {ggml::kF32, ggml::kBF16, ggml::kF16})
                              : requireTensor(file, name, {3}, {ggml::kF32, ggml::kBF16, ggml::kF16});
    countFixed(6u);
    if (!storage_) return {};
    return storage_->loadBuffer(name + ".logit", 6u, [&file, t, kind](std::span<uint8_t> dst, const MetalBuffer &) {
      std::vector<uint8_t> raw(t.bytes);
      readGgufRaw(file, t, raw);
      const size_t n = (kind == HcTransform::MixDiag) ? 9u : 3u;
      std::array<float, 9> vals{};
      if (t.type == ggml::kF32) {
        std::memcpy(vals.data(), raw.data(), n * sizeof(float));
      } else {
        const auto *bf = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < n; ++i) vals[i] = t.type == ggml::kF16 ? fp16ToFloat(bf[i]) : bf16ToFloat(bf[i]);
      }
      auto *out = reinterpret_cast<uint16_t *>(dst.data());
      for (size_t i = 0; i < 3u; ++i) {
        if (kind == HcTransform::Read) out[i] = probToLogitBf16(vals[i]);
        else if (kind == HcTransform::Write) out[i] = probToLogitBf16(vals[i] * 0.5);
        else out[i] = probToLogitBf16((vals[i * 3u + i] - 0.9) / 0.1);
      }
    });
  }

  ops::WideReader reader(const GgufFile &file, const std::string &hcRead, const std::string &normName) {
    return {hcLogits(file, hcRead, HcTransform::Read), tensorBf16(file, normName, {WIDE_WIDTH}, 1u, WIDE_WIDTH)};
  }

  ops::WideWriter writer(const GgufFile &file, const std::string &hcWrite, const std::string &hcMix) {
    return {hcLogits(file, hcWrite, HcTransform::Write), hcLogits(file, hcMix, HcTransform::MixDiag)};
  }

  struct MatrixPart final {
    GgufTensor tensor;
    uint32_t rows = 0;
    uint32_t gdpPermuteDim = 0;
  };

  MetalBuffer packBf16Parts(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts,
                             uint32_t totalRows, uint32_t in) {
    if (!storage_) return {};
    const uint64_t totalBytes = uint64_t{totalRows} * in * 2u;
    return storage_->loadBuffer(
        label, totalBytes,
        [&file, parts = std::move(parts), in](std::span<uint8_t> dst, const MetalBuffer &) {
          uint64_t rowOff = 0;
          auto *dstBf16 = reinterpret_cast<uint16_t *>(dst.data());
          for (const auto &part : parts) {
            const uint64_t partElems = uint64_t{part.rows} * in;
            if (part.tensor.type == ggml::kBF16 && part.gdpPermuteDim == 0) {
              readGgufRaw(file, part.tensor, dst.subspan(rowOff * in * 2u, partElems * 2u));
            } else {
              std::vector<uint8_t> raw(part.tensor.bytes);
              readGgufRaw(file, part.tensor, raw);
              std::vector<uint16_t> tmp(partElems);
              convertRawToBf16(part.tensor.type, raw.data(), tmp.data(), part.rows, in);
              if (part.gdpPermuteDim) {
                permuteGdpRows(reinterpret_cast<const uint8_t *>(tmp.data()),
                               reinterpret_cast<uint8_t *>(dstBf16 + rowOff * in), part.gdpPermuteDim,
                               uint64_t{in} * 2u);
              } else {
                std::memcpy(dstBf16 + rowOff * in, tmp.data(), partElems * 2u);
              }
            }
            rowOff += part.rows;
          }
          if (rowOff * in * 2u < dst.size())
            std::memset(dst.data() + rowOff * in * 2u, 0, dst.size() - rowOff * in * 2u);
        });
  }

  TextMatrix packQ8Parts(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts,
                         uint32_t totalRows, uint32_t in, bool keepFp16Scales = false) {
    if (!storage_) return {{}, totalRows, in, {}, keepFp16Scales};
    const uint64_t codeBytes = uint64_t{totalRows} * in;
    const uint64_t scaleBytes = uint64_t{totalRows} * (in / 32u) * 2u;
    auto combined = storage_->loadBuffer(
        label, codeBytes + scaleBytes,
        [&file, parts = std::move(parts), in, codeBytes, keepFp16Scales](std::span<uint8_t> dst, const MetalBuffer &) {
          std::memset(dst.data(), 0, dst.size());
          auto *codes = reinterpret_cast<int8_t *>(dst.data());
          auto *scales = reinterpret_cast<uint16_t *>(dst.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          uint64_t rowOff = 0;
          for (const auto &part : parts) {
            std::vector<uint8_t> raw(part.tensor.bytes);
            readGgufRaw(file, part.tensor, raw);
            if (part.tensor.type == ggml::kQ8_0) {
              const uint64_t rowBytes = uint64_t{blocks} * 34u;
              std::vector<uint8_t> perm;
              const uint8_t *srcBase = raw.data();
              if (part.gdpPermuteDim) {
                perm.resize(raw.size());
                permuteGdpRows(raw.data(), perm.data(), part.gdpPermuteDim, rowBytes);
                srcBase = perm.data();
              }
              auto run = [&](uint32_t rBegin, uint32_t rEnd) {
                for (uint32_t r = rBegin; r < rEnd; ++r)
                  unpackGgmlQ8Row(srcBase + uint64_t{r} * rowBytes, codes + (rowOff + r) * in,
                                  scales + (rowOff + r) * blocks, in, keepFp16Scales);
              };
              if (part.rows < 512u || workers == 1u) {
                run(0, part.rows);
              } else {
                std::vector<std::thread> threads;
                const uint32_t chunk = (part.rows + workers - 1u) / workers;
                for (uint32_t w = 0; w < workers; ++w) {
                  const uint32_t b = w * chunk, e = std::min(part.rows, b + chunk);
                  if (b < e) threads.emplace_back(run, b, e);
                }
                for (auto &th : threads) th.join();
              }
            } else {
              std::vector<uint16_t> bf(uint64_t{part.rows} * in);
              convertRawToBf16(part.tensor.type, raw.data(), bf.data(), part.rows, in);
              std::vector<uint16_t> perm;
              const uint16_t *srcBase = bf.data();
              if (part.gdpPermuteDim) {
                perm.resize(bf.size());
                permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data()), reinterpret_cast<uint8_t *>(perm.data()),
                               part.gdpPermuteDim, uint64_t{in} * 2u);
                srcBase = perm.data();
              }
              auto run = [&](uint32_t rBegin, uint32_t rEnd) {
                for (uint32_t r = rBegin; r < rEnd; ++r)
                  quantizeBf16RowToSplitQ8(srcBase + uint64_t{r} * in, codes + (rowOff + r) * in,
                                           scales + (rowOff + r) * blocks, in);
              };
              if (part.rows < 512u || workers == 1u) {
                run(0, part.rows);
              } else {
                std::vector<std::thread> threads;
                const uint32_t chunk = (part.rows + workers - 1u) / workers;
                for (uint32_t w = 0; w < workers; ++w) {
                  const uint32_t b = w * chunk, e = std::min(part.rows, b + chunk);
                  if (b < e) threads.emplace_back(run, b, e);
                }
                for (auto &th : threads) th.join();
              }
            }
            rowOff += part.rows;
          }
        });
    return {backend_->view(combined, 0, codeBytes), totalRows, in, backend_->view(combined, codeBytes, scaleBytes),
            keepFp16Scales};
  }

  static bool keepsRows(uint32_t type) noexcept { return type == kGgmlQ4K || type == kGgmlQ5K; }

  // Parts of one GGUF type as they are stored, row after row.
  TextMatrix packRows(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts, uint32_t totalRows,
                      uint32_t in) {
    TextMatrix m{{}, totalRows, in};
    m.trunkFormat = parts.front().tensor.type == kGgmlQ4K ? "q4k" : "q5k";
    const uint64_t stored = m.trunkRowBytes();
    const bool narrow = narrows(label, parts.front().tensor.type);
    if (narrow) m.trunkFormat = "q4k";
    const uint64_t rowBytes = m.trunkRowBytes();
    countFixed(rowBytes * totalRows);
    if (!storage_) return m;
    m.values = storage_->loadBuffer(
        label, rowBytes * totalRows,
        [&file, parts = std::move(parts), rowBytes, stored, narrow](std::span<uint8_t> dst, const MetalBuffer &) {
          uint64_t at = 0;
          for (const auto &part : parts) {
            auto to = dst.subspan(at, part.rows * rowBytes);
            std::vector<uint8_t> wide(narrow ? part.rows * stored : 0u);
            const std::span<uint8_t> out = narrow ? std::span<uint8_t>(wide) : to;
            if (part.gdpPermuteDim) {
              std::vector<uint8_t> raw(out.size());
              readGgufRaw(file, part.tensor, raw);
              permuteGdpRows(raw.data(), out.data(), part.gdpPermuteDim, stored);
            } else {
              readGgufRaw(file, part.tensor, out);
            }
            if (narrow) NemoChonk::narrowQ5Blocks(wide, to);
            at += to.size();
          }
          std::memset(dst.data() + at, 0, dst.size() - at);
        });
    return m;
  }

  // The parts --row-bits 4 loads narrower: those whose predictions move least (measured on UD-IQ2_XXS).
  [[nodiscard]] bool narrows(std::string_view label, uint32_t type) const noexcept {
    return rowBits_ == 4 && type == kGgmlQ5K &&
           (label.starts_with("output.weight") || label.ends_with(".in_q.rows") || label.ends_with(".in_v.rows"));
  }

  // The rows of an output keep-list's tokens, as output.weight stores them.
  TextMatrix keptHead(const GgufFile &file) {
    const GgufTensor &t = requireTensor(file, "output.weight", {WIDE_WIDTH, NemoChonk::vocabulary},
                                        {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K, kGgmlQ6K, kGgmlIQ4XS});
    // ponytail: native K-quant rows alone, the measured head; other forms when a pack needs them.
    if (!keepsRows(t.type)) throw WeightStoreError("--output-keep-list takes a Q4_K or Q5_K output.weight");
    TextMatrix m{{}, static_cast<uint32_t>(headRows_.size()), WIDE_WIDTH};
    m.trunkFormat = t.type == kGgmlQ4K ? "q4k" : "q5k";
    const uint64_t stored = m.trunkRowBytes();
    const bool narrow = narrows("output.weight", t.type);
    if (narrow) m.trunkFormat = "q4k";
    const uint64_t rowBytes = m.trunkRowBytes();
    countFixed(rowBytes * m.outputs);
    if (!storage_) return m;
    m.values = storage_->loadBuffer(
        "output.weight.kept", rowBytes * m.outputs,
        [&file, t, stored, narrow, outputs = m.outputs,
         keep = std::vector<uint32_t>(headRows_.begin(), headRows_.end())](std::span<uint8_t> dst, const MetalBuffer &) {
          const WeightSource &src = file.source(t.file);
          std::vector<uint8_t> wide(narrow ? outputs * stored : 0u);
          readKeptRows(keep, stored, narrow ? std::span<uint8_t>(wide) : dst,
                       [&](uint64_t at, std::span<uint8_t> to) { src.readData(t.offset + at, to); });
          if (narrow) NemoChonk::narrowQ5Blocks(wide, dst);
          src.checkUnchanged();
        });
    return m;
  }

  TextMatrix embeddingMatrix(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t =
        requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K, kGgmlQ6K});
    if (keepsRows(t.type)) return packRows(file, name + ".rows", {{t, out, 0u}}, out, in);
    countTrunk(t.type == ggml::kBF16 ? ggml::kBF16 : ggml::kQ8_0, out, in);
    if (t.type == ggml::kQ8_0) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in, true);
    if (quantizeTrunk_ || t.type != ggml::kBF16) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in, false);
    return {packBf16Parts(file, name, {{t, out, 0u}}, out, in), out, in};
  }

  TextMatrix trunkMatrix(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t =
        requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K, kGgmlQ6K, kGgmlIQ4XS});
    if (keepsRows(t.type)) return packRows(file, name + ".rows", {{t, out, 0u}}, out, in);
    countTrunk(t.type == ggml::kBF16 ? ggml::kBF16 : ggml::kQ8_0, out, in);
    const bool useQ8 = quantizeTrunk_ || t.type != ggml::kBF16;
    if (useQ8) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in);
    return {packBf16Parts(file, name, {{t, out, 0u}}, out, in), out, in};
  }

  Delta delta(const GgufFile &file, const std::string &p) {
    Delta result;
    const auto &tq = requireTensor(file, p + "attn_q.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[0]},
                                   {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    const auto &tk = requireTensor(file, p + "attn_k.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[1]},
                                   {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    const auto &tv = requireTensor(file, p + "attn_v.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[2]},
                                   {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    const auto &tg = requireTensor(file, p + "attn_gate.weight", {WIDE_WIDTH, GDP_OUTPUT},
                                   {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K, kGgmlQ6K});
    const auto &tb =
        requireTensor(file, p + "ssm_beta.weight", {WIDE_WIDTH, GDP_HEADS * GDP_STEPS}, {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    const auto &ta = requireTensor(file, p + "ssm_alpha.weight", {WIDE_WIDTH, GDP_HEADS}, {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    const bool rowsKept = keepsRows(tq.type) && tk.type == tq.type && tv.type == tq.type && tg.type == tq.type &&
                          tb.type == tq.type && ta.type == tq.type;
    const bool anyQ8 = tq.type != ggml::kBF16 || tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 ||
                       tg.type == ggml::kQ8_0 || tb.type == ggml::kQ8_0 || ta.type == ggml::kQ8_0;
    // Q, K and V stay as stored where each has native rows, of whichever of
    // the two types; the gates, betas and alphas behind them are one Q8_0 part.
    const bool byPart = !rowsKept && keepsRows(tq.type) && keepsRows(tk.type) && keepsRows(tv.type);
    constexpr uint32_t headRows = ops::DeltaProduct::widths[0] + ops::DeltaProduct::widths[1] + ops::DeltaProduct::widths[2];
    constexpr uint32_t tailRows = GDP_PACKED_WIDTH - headRows;
    if (!rowsKept)
      countTrunk(anyQ8 ? ggml::kQ8_0 : ggml::kBF16, byPart ? tailRows : uint32_t{GDP_PACKED_WIDTH}, WIDE_WIDTH);
    std::vector<MatrixPart> parts{
        {tq, ops::DeltaProduct::widths[0], 0u},
        {tk, ops::DeltaProduct::widths[1], GDP_KEY},
        {tv, ops::DeltaProduct::widths[2], GDP_VALUE},
        {tg, GDP_OUTPUT, 0u},
        {tb, GDP_HEADS * GDP_STEPS, 1u},
        {ta, GDP_HEADS, 0u},
    };
    if (byPart) {
      result.input = {{}, GDP_PACKED_WIDTH, WIDE_WIDTH};
      const char *const names[3] = {"in_q.rows", "in_k.rows", "in_v.rows"};
      uint32_t first = 0;
      for (uint32_t i = 0; i < 3u; ++i) {
        const uint32_t rows = ops::DeltaProduct::widths[i];
        ops::TextMatrix part = packRows(file, p + names[i], {parts[i]}, rows, WIDE_WIDTH);
        part.first = first;
        part.stride = GDP_PACKED_WIDTH;
        first += rows;
        result.input.parts.push_back(std::move(part));
      }
      ops::TextMatrix tail = packQ8Parts(file, p + "in_tail.q8", {parts.begin() + 3, parts.end()}, tailRows, WIDE_WIDTH);
      tail.first = first;
      tail.stride = GDP_PACKED_WIDTH;
      result.input.parts.push_back(std::move(tail));
    } else if (rowsKept) {
      result.input = packRows(file, p + "in_proj.rows", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else if (quantizeTrunk_ || anyQ8) {
      result.input = packQ8Parts(file, p + "in_proj.q8", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else {
      result.input = {packBf16Parts(file, p + "in_proj.weight", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH),
                      GDP_PACKED_WIDTH, WIDE_WIDTH};
    }

    constexpr uint32_t convTotal = ops::DeltaProduct::widths[0] + ops::DeltaProduct::widths[1] + ops::DeltaProduct::widths[2];
    const auto &tc = requireTensor(file, p + "ssm_conv1d.weight", {GDP_TAPS, convTotal}, {ggml::kF32, ggml::kBF16});
    const uint64_t convBytes = uint64_t{convTotal} * GDP_TAPS * 2u;
    countFixed(convBytes);
    if (storage_) {
      auto convBuf = storage_->loadBuffer(
          p + "ssm_conv1d.bf16", convBytes, [&file, tc](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint8_t> raw(tc.bytes);
            readGgufRaw(file, tc, raw);
            std::vector<uint16_t> bf(uint64_t{convTotal} * GDP_TAPS);
            convertRawToBf16(tc.type, raw.data(), bf.data(), convTotal, GDP_TAPS);
            constexpr uint64_t rowB = GDP_TAPS * 2u;
            const uint32_t w0 = ops::DeltaProduct::widths[0];
            const uint32_t w1 = ops::DeltaProduct::widths[1];
            const uint32_t w2 = ops::DeltaProduct::widths[2];
            std::memcpy(dst.data(), bf.data(), uint64_t{w0} * rowB);
            permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data() + uint64_t{w0} * GDP_TAPS),
                           dst.data() + uint64_t{w0} * rowB, GDP_KEY, rowB);
            permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data() + uint64_t{w0 + w1} * GDP_TAPS),
                           dst.data() + uint64_t{w0 + w1} * rowB, GDP_VALUE, rowB);
            (void)w2;
          });
      uint64_t off = 0;
      for (uint32_t j = 0; j < 3u; ++j) {
        const uint64_t len = uint64_t{ops::DeltaProduct::widths[j]} * GDP_TAPS * 2u;
        result.weights.convolution[j] = backend_->view(convBuf, off, len);
        off += len;
      }
    }

    const auto &tLogA = requireTensor(file, p + "ssm_a.weight", {GDP_HEADS}, {ggml::kF32, ggml::kBF16});
    countFixed(GDP_HEADS * 2u);
    if (storage_) {
      result.weights.logA = storage_->loadBuffer(
          p + "ssm_a.log", GDP_HEADS * 2u, [&file, tLogA](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint8_t> raw(tLogA.bytes);
            readGgufRaw(file, tLogA, raw);
            auto *out = reinterpret_cast<uint16_t *>(dst.data());
            for (uint32_t h = 0; h < GDP_HEADS; ++h) {
              float a = 0.0f;
              if (tLogA.type == ggml::kF32) std::memcpy(&a, raw.data() + h * 4u, 4);
              else {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + h * 2u, 2);
                a = bf16ToFloat(b);
              }
              if (!(a < 0.0f)) throw WeightStoreError("invalid non-negative ssm_a in " + tLogA.name);
              out[h] = floatToBf16(static_cast<float>(std::log(-double(a))));
            }
          });
    }
    result.weights.bias = tensorBf16(file, p + "ssm_dt.bias", {GDP_HEADS}, 1u, GDP_HEADS);
    result.weights.norm = tensorBf16(file, p + "ssm_norm.weight", {GDP_OUTPUT}, 1u, GDP_OUTPUT);
    result.output = trunkMatrix(file, p + "attn_output.weight", WIDE_WIDTH, GDP_OUTPUT);
    return result;
  }

  ops::SparseWeights sparse(const GgufFile &file, const std::string &p) {
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
    const auto &tq = requireTensor(file, p + "attn_q.weight", {WIDE_WIDTH, query}, {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    const auto &tk = requireTensor(file, p + "attn_k.weight", {WIDE_WIDTH, SPARSE_MQA_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tv = requireTensor(file, p + "attn_v.weight", {WIDE_WIDTH, SPARSE_MQA_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tik =
        requireTensor(file, p + "indexer.attn_k.weight", {WIDE_WIDTH, SPARSE_INDEX_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &th =
        requireTensor(file, p + "indexer.proj.weight", {WIDE_WIDTH, SPARSE_INDEX_HEADS},
                      {ggml::kF32, ggml::kBF16, ggml::kF16, kGgmlIQ2XXS});
    const bool kvikQ8 = quantizeTrunk_ || tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 || tik.type == ggml::kQ8_0;
    const bool qRows = keepsRows(tq.type);
    const bool qQ8 = quantizeTrunk_ || qRows || tq.type == ggml::kQ8_0;
    countTrunk((tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 || tik.type == ggml::kQ8_0) ? ggml::kQ8_0 : ggml::kBF16,
               kvikOut, WIDE_WIDTH);
    if (!qRows) countTrunk(tq.type, query, WIDE_WIDTH);
    countFixed(uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2u);

    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    TextMatrix kvik, kMat, vMat, ikMat;
    std::vector<MatrixPart> kvikParts{{tk, SPARSE_MQA_WIDTH, 0u}, {tv, SPARSE_MQA_WIDTH, 0u}, {tik, SPARSE_INDEX_WIDTH, 0u}};
    if (kvikQ8) {
      kvik = packQ8Parts(file, p + "kv_ik.q8", std::move(kvikParts), kvikOut, WIDE_WIDTH);
      auto sliceQ8 = [&](uint32_t rowOff, uint32_t rows) -> TextMatrix {
        return {viewOrEmpty(kvik.values, uint64_t{rowOff} * WIDE_WIDTH, uint64_t{rows} * WIDE_WIDTH), rows, WIDE_WIDTH,
                viewOrEmpty(kvik.scales, uint64_t{rowOff} * (WIDE_WIDTH / 32u) * 2u,
                            uint64_t{rows} * (WIDE_WIDTH / 32u) * 2u)};
      };
      kMat = sliceQ8(0u, SPARSE_MQA_WIDTH);
      vMat = sliceQ8(SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH);
      ikMat = sliceQ8(SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH);
    } else {
      auto kvikBuf = packBf16Parts(file, p + "kv_ik.weight", std::move(kvikParts), kvikOut, WIDE_WIDTH);
      const uint64_t kBytes = uint64_t{SPARSE_MQA_WIDTH} * WIDE_WIDTH * 2u;
      const uint64_t ikBytes = uint64_t{SPARSE_INDEX_WIDTH} * WIDE_WIDTH * 2u;
      kMat = {viewOrEmpty(kvikBuf, 0, kBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH};
      vMat = {viewOrEmpty(kvikBuf, kBytes, kBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH};
      ikMat = {viewOrEmpty(kvikBuf, 2u * kBytes, ikBytes), SPARSE_INDEX_WIDTH, WIDE_WIDTH};
      kvik = {kvikBuf, kvikOut, WIDE_WIDTH};
    }

    TextMatrix qMat, headsMat, qHeadsMat{};
    if (qQ8) {
      qMat = qRows ? packRows(file, p + "attn_q.rows", {{tq, query, 0u}}, query, WIDE_WIDTH)
                   : packQ8Parts(file, p + "attn_q.q8", {{tq, query, 0u}}, query, WIDE_WIDTH);
      headsMat = {packBf16Parts(file, p + "indexer.proj.bf16", {{th, SPARSE_INDEX_HEADS, 0u}}, SPARSE_INDEX_HEADS,
                                WIDE_WIDTH),
                  SPARSE_INDEX_HEADS, WIDE_WIDTH};
    } else {
      auto qhBuf = packBf16Parts(file, p + "q_heads.weight",
                                 {{tq, query, 0u}, {th, SPARSE_INDEX_HEADS, 0u}}, query + SPARSE_INDEX_HEADS, WIDE_WIDTH);
      const uint64_t qBytes = uint64_t{query} * WIDE_WIDTH * 2u;
      const uint64_t hBytes = uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2u;
      qMat = {viewOrEmpty(qhBuf, 0, qBytes), query, WIDE_WIDTH};
      headsMat = {viewOrEmpty(qhBuf, qBytes, hBytes), SPARSE_INDEX_HEADS, WIDE_WIDTH};
      qHeadsMat = {qhBuf, query + SPARSE_INDEX_HEADS, WIDE_WIDTH};
    }

    return {std::move(qMat),
            std::move(kMat),
            std::move(vMat),
            trunkMatrix(file, p + "attn_output.weight", WIDE_WIDTH, query),
            trunkMatrix(file, p + "indexer.attn_q_b.weight", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            std::move(ikMat),
            std::move(headsMat),
            tensorBf16(file, p + "indexer.q_norm.weight", {WIDE_WIDTH}, 1u, WIDE_WIDTH),
            tensorBf16(file, p + "indexer.q_norm.bias", {WIDE_WIDTH}, 1u, WIDE_WIDTH),
            tensorBf16(file, p + "indexer.k_norm.weight", {SPARSE_INDEX_WIDTH}, 1u, SPARSE_INDEX_WIDTH),
            tensorBf16(file, p + "indexer.k_norm.bias", {SPARSE_INDEX_WIDTH}, 1u, SPARSE_INDEX_WIDTH),
            std::move(kvik),
            std::move(qHeadsMat)};
  }

  ops::ExpertMatrix expertsResident(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    // Grid formats have streamed kernels only: planning takes them, and a
    // resident load refuses them.
    if (const GgufTensor &stored = file.require(name); !storage_ && stored.type != ggml::kMXFP4) {
      if (!ggufShapeMatches(stored.dims, {in, out, LATENT_EXPERTS}))
        throw WeightStoreError("unexpected GGUF shape for " + name);
      countFixed(uint64_t{LATENT_EXPERTS} * latentExpertMatrixBytes(expertFormat(stored)));
      return {};
    }
    const GgufTensor &t = requireTensor(file, name, {in, out, LATENT_EXPERTS}, {ggml::kMXFP4});
    const uint64_t codesPerExp = uint64_t{out} * (in / 2u);
    const uint64_t scalesPerExp = uint64_t{out} * (in / 32u);
    const uint64_t totalCodes = codesPerExp * LATENT_EXPERTS;
    const uint64_t totalScales = scalesPerExp * LATENT_EXPERTS;
    countFixed(totalCodes + totalScales);
    if (!storage_) return {};
    auto combined = storage_->loadBuffer(
        name + ".mxfp4", totalCodes + totalScales,
        [&file, t, codesPerExp, scalesPerExp, totalCodes](std::span<uint8_t> dst, const MetalBuffer &) {
          const uint64_t blocksPerExp = scalesPerExp;
          const uint64_t ggufBytesPerExp = blocksPerExp * 17u;
          const WeightSource &src = file.source(t.file);
          constexpr uint32_t kBatch = 16u;
          std::vector<uint8_t> chunkBuf(ggufBytesPerExp * kBatch);
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          uint8_t *codesBase = dst.data();
          uint8_t *scalesBase = dst.data() + totalCodes;
          for (uint32_t baseExp = 0; baseExp < LATENT_EXPERTS; baseExp += kBatch) {
            const uint32_t count = std::min<uint32_t>(kBatch, LATENT_EXPERTS - baseExp);
            src.readData(t.offset + uint64_t{baseExp} * ggufBytesPerExp, {chunkBuf.data(), ggufBytesPerExp * count});
            auto run = [&](uint32_t begin, uint32_t end) {
              for (uint32_t i = begin; i < end; ++i) {
                const uint32_t e = baseExp + i;
                unpackGgmlMxfp4Matrix(chunkBuf.data() + uint64_t{i} * ggufBytesPerExp,
                                      codesBase + uint64_t{e} * codesPerExp,
                                      scalesBase + uint64_t{e} * scalesPerExp, blocksPerExp);
              }
            };
            const uint32_t wCount = std::min(workers, count);
            if (wCount <= 1u) {
              run(0, count);
            } else {
              std::vector<std::thread> threads;
              const uint32_t step = (count + wCount - 1u) / wCount;
              for (uint32_t w = 0; w < wCount; ++w) {
                const uint32_t b = w * step, e = std::min(count, b + step);
                if (b < e) threads.emplace_back(run, b, e);
              }
              for (auto &th : threads) th.join();
            }
          }
          src.checkUnchanged();
        });
    return {backend_->view(combined, 0, totalCodes), backend_->view(combined, totalCodes, totalScales)};
  }

  // The streamed kernels' format of routed experts of a GGUF type.
  static uint32_t expertFormat(const GgufTensor &t) {
    for (uint32_t format : {GGUF_FMT_MXFP4, GGUF_FMT_IQ2XXS, GGUF_FMT_IQ2XS, GGUF_FMT_IQ2S, GGUF_FMT_IQ3XXS,
                            GGUF_FMT_IQ1S, GGUF_FMT_IQ1M})
      if (kQuantFormats[format].ggml_type == t.type) return format;
    throw WeightStoreError("unsupported GGUF type " + ggmlTypeName(t.type) + " for streamed experts " + t.name);
  }

  uint32_t collectStreamedExperts(const GgufFile &file, const std::string &p) {
    const GgufTensor &tw1 = file.require(p + "ffn_up_exps.weight");
    const GgufTensor &tw2 = file.require(p + "ffn_down_exps.weight");
    if (!ggufShapeMatches(tw1.dims, {LATENT_WIDTH, LATENT_HIDDEN, LATENT_EXPERTS}) ||
        !ggufShapeMatches(tw2.dims, {LATENT_HIDDEN, LATENT_WIDTH, LATENT_EXPERTS}))
      throw WeightStoreError("unexpected GGUF shape of routed experts in " + p);
    const uint32_t format1 = expertFormat(tw1), format2 = expertFormat(tw2);
    const uint64_t bytes1 = latentExpertMatrixBytes(format1), bytes2 = latentExpertMatrixBytes(format2);
    countFixed(uint64_t{LATENT_EXPERTS} * (bytes1 + bytes2));
    const WeightSource &src1 = file.source(tw1.file);
    const WeightSource &src2 = file.source(tw2.file);
    std::vector<LatentExpertSource> layerSources;
    layerSources.reserve(LATENT_EXPERTS);
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
      LatentExpertSource entry{};
      entry.ggufW1 = {&src1, tw1.offset + uint64_t{e} * bytes1, bytes1};
      entry.ggufW2 = {&src2, tw2.offset + uint64_t{e} * bytes2, bytes2};
      entry.w1Format = format1;
      entry.w2Format = format2;
      layerSources.push_back(entry);
    }
    const uint32_t index = static_cast<uint32_t>(streamSources_->size());
    streamSources_->push_back(std::move(layerSources));
    return index;
  }

  ops::LatentWeights latent(const GgufFile &file, const std::string &p) {
    ops::ExpertMatrix w1{}, w2{};
    uint32_t streamLayer = 0;
    if (streamSources_) {
      streamLayer = collectStreamedExperts(file, p);
    } else {
      w1 = expertsResident(file, p + "ffn_up_exps.weight", LATENT_HIDDEN, LATENT_WIDTH);
      w2 = expertsResident(file, p + "ffn_down_exps.weight", LATENT_WIDTH, LATENT_HIDDEN);
    }
    const auto &tg =
        requireTensor(file, p + "ffn_gate_inp.weight", {WIDE_WIDTH, LATENT_EXPERTS}, {ggml::kF32, ggml::kBF16});
    const auto &td =
        requireTensor(file, p + "ffn_latent_down.weight", {WIDE_WIDTH, LATENT_WIDTH},
                      {ggml::kBF16, ggml::kQ8_0, kGgmlQ4K, kGgmlQ5K});
    countFixed(uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u);
    if (!keepsRows(td.type)) countTrunk(td.type, LATENT_WIDTH, WIDE_WIDTH);

    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    const bool downQ8 = quantizeTrunk_ || td.type != ggml::kBF16;
    TextMatrix gateMat, downMat, gateDownMat{};
    if (downQ8) {
      // A trunk of 8 bits and fewer takes its routers in Q8_0 too: their rows
      // are read at every pass, and once more to foresee the next layer's.
      gateMat = packQ8Parts(file, p + "ffn_gate_inp.q8", {{tg, LATENT_EXPERTS, 0u}}, LATENT_EXPERTS, WIDE_WIDTH);
      downMat = keepsRows(td.type)
                    ? packRows(file, p + "ffn_latent_down.rows", {{td, LATENT_WIDTH, 0u}}, LATENT_WIDTH, WIDE_WIDTH)
                    : packQ8Parts(file, p + "ffn_latent_down.q8", {{td, LATENT_WIDTH, 0u}}, LATENT_WIDTH, WIDE_WIDTH);
    } else {
      auto gdBuf = packBf16Parts(file, p + "gate_down.weight", {{tg, LATENT_EXPERTS, 0u}, {td, LATENT_WIDTH, 0u}},
                                 LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH);
      const uint64_t gBytes = uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u;
      const uint64_t dBytes = uint64_t{LATENT_WIDTH} * WIDE_WIDTH * 2u;
      gateMat = {viewOrEmpty(gdBuf, 0, gBytes), LATENT_EXPERTS, WIDE_WIDTH};
      downMat = {viewOrEmpty(gdBuf, gBytes, dBytes), LATENT_WIDTH, WIDE_WIDTH};
      gateDownMat = {gdBuf, LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH};
    }
    return {std::move(gateMat),
            std::move(downMat),
            trunkMatrix(file, p + "ffn_latent_up.weight", WIDE_WIDTH, LATENT_WIDTH),
            tensorF32(file, p + "exp_probs_b.bias", {LATENT_EXPERTS}, LATENT_EXPERTS),
            tensorBf16(file, p + "ffn_routed_norm.weight", {LATENT_WIDTH}, 1u, LATENT_WIDTH),
            std::move(w1),
            std::move(w2),
            std::move(gateDownMat),
            nullptr,
            streamLayer};
  }

  Layer loadBlock(size_t b) {
    const auto &spec = kGgufBlocks[b];
    const std::string p = "blk." + std::to_string(b) + ".";
    Layer layer;
    auto &m = layer.mixer.emplace();
    m.reader = reader(target_, p + "hc_attn_read.weight", p + "attn_norm.weight");
    m.writer = writer(target_, p + "hc_attn_write.weight", p + "hc_attn_mix.weight");
    if (spec.sparse) m.attention = sparse(target_, p);
    else m.attention = delta(target_, p);
    if (spec.dense || spec.moe) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(target_, p + "hc_ffn_read.weight", p + "ffn_norm.weight");
      ffn.writer = writer(target_, p + "hc_ffn_write.weight", p + "hc_ffn_mix.weight");
      if (spec.dense) {
        ffn.up = trunkMatrix(target_, p + "ffn_up.weight", 12288u, WIDE_WIDTH);
        ffn.down = trunkMatrix(target_, p + "ffn_down.weight", WIDE_WIDTH, 12288u);
      } else {
        ffn.up = trunkMatrix(target_, p + "ffn_up_shexp.weight", LATENT_HIDDEN, WIDE_WIDTH);
        ffn.down = trunkMatrix(target_, p + "ffn_down_shexp.weight", WIDE_WIDTH, LATENT_HIDDEN);
        ffn.shortcut = Shortcut{reader(target_, p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight"),
                                latent(target_, p)};
      }
    }
    return layer;
  }
};

// Coordinates idle release/restore across trunk WeightImages, step scratch,
// KV history, and streamed experts (images -> step scratch -> KV history ->
// streamed expert floor). Restoring KV history before the streamed expert
// floor keeps elastic expert growth from taking the KV budget first.
class NemoWeightMemory final : public WeightMemory {
public:
  NemoWeightMemory(WeightImages &storage, WeightMemory *scratch, std::shared_ptr<LatentExpertStore> store) noexcept
      : storage_(storage), scratch_(scratch), store_(std::move(store)) {}

  void setKvMemory(WeightMemory *kv) noexcept { kv_ = kv; }

  [[nodiscard]] bool released() const noexcept override {
    return storage_.released() || (scratch_ && scratch_->released()) || (kv_ && kv_->released()) ||
           (store_ && store_->released());
  }
  void release() override {
    if (store_) store_->release();
    if (kv_) kv_->release();
    if (scratch_) scratch_->release();
    storage_.release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    if (storage_.released() || storage_.writing()) {
      if (!storage_.restore(admit)) return false;
      return !released();
    }
    if (scratch_ && scratch_->released()) {
      if (!scratch_->restore(admit)) return false;
      return !released();
    }
    if (kv_ && kv_->released()) {
      if (!kv_->restore(admit)) return false;
      return !released();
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
  WeightMemory *scratch_ = nullptr;
  WeightMemory *kv_ = nullptr;
  std::shared_ptr<LatentExpertStore> store_;
};

struct NemoDraftConfig final {
  DFlashDraftLayout layout;
  uint32_t maskToken = 0;
  bool blockReadoutTaps = false;
};

NemoDraftConfig readDraftConfig(const std::filesystem::path &configPath) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class])
      throw std::invalid_argument("invalid DFlash2 draft config.json");
    NSDictionary *d = parsed;
    auto reqObj = [](NSDictionary *dict, NSString *key, const char *label) -> NSDictionary * {
      id v = dict[key];
      if (![v isKindOfClass:NSDictionary.class])
        throw std::invalid_argument(std::string("missing or invalid ") + label);
      return v;
    };
    auto reqArr = [](NSDictionary *dict, NSString *key, const char *label) -> NSArray * {
      id v = dict[key];
      if (![v isKindOfClass:NSArray.class])
        throw std::invalid_argument(std::string("missing or invalid ") + label);
      return v;
    };
    auto reqWhole = [](id v, const char *label) -> uint32_t {
      if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID())
        throw std::invalid_argument(std::string("invalid integer ") + label);
      const double x = [v doubleValue];
      if (!std::isfinite(x) || x < 0 || x != std::floor(x) || x > UINT32_MAX)
        throw std::invalid_argument(std::string("out-of-range integer ") + label);
      return static_cast<uint32_t>(x);
    };
    auto reqBool = [](NSDictionary *dict, NSString *key, const char *label) -> bool {
      id v = dict[key];
      if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID())
        throw std::invalid_argument(std::string("missing or invalid boolean ") + label);
      return [v boolValue];
    };
    auto checkOptBool = [&](NSDictionary *dict, NSString *key, bool want, const char *label) {
      id v = dict[key];
      if (!v || v == [NSNull null]) return;
      if (reqBool(dict, key, label) != want) throw std::invalid_argument(std::string("unsupported ") + label);
    };

    NSArray *arch = reqArr(d, @"architectures", "draft architectures");
    if (arch.count != 1 || ![arch[0] isEqual:@"DFlash2DraftModel"])
      throw std::invalid_argument("draft is not a DFlash2DraftModel");
    const uint32_t slidingWindow = reqWhole(d[@"sliding_window"], "draft sliding_window");
    if (reqWhole(d[@"hidden_size"], "draft hidden_size") != WIDE_WIDTH ||
        reqWhole(d[@"vocab_size"], "draft vocab_size") != NemoChonk::vocabulary ||
        reqWhole(d[@"head_dim"], "draft head_dim") != SPLASH_DRAFT_HEAD_DIMENSION ||
        (slidingWindow != ExecutionLimits::draftContextTokens && slidingWindow != 4096u))
      throw std::invalid_argument("draft geometry does not match NemoChonk");
    if (![d[@"hidden_act"] isEqual:@"silu"] || reqBool(d, @"attention_bias", "draft attention_bias") ||
        reqBool(d, @"tie_word_embeddings", "draft tie_word_embeddings"))
      throw std::invalid_argument("unsupported draft activation, bias, or embedding tying");
    id epsObj = d[@"rms_norm_eps"];
    if (![epsObj isKindOfClass:NSNumber.class] || std::fabs([epsObj doubleValue] - SPLASH_RMS_EPSILON) > 1e-12)
      throw std::invalid_argument("draft rms_norm_eps must be 1e-6");
    checkOptBool(d, @"attention_sink_bias", false, "draft attention_sink_bias");
    checkOptBool(d, @"use_gemma_norm", false, "draft use_gemma_norm");
    checkOptBool(d, @"has_embed_tokens", false, "draft has_embed_tokens");
    checkOptBool(d, @"rope_is_neox_style", true, "draft rope_is_neox_style");
    checkOptBool(d, @"is_neox_style", true, "draft is_neox_style");
    if (d[@"draft_vocab_size"] && d[@"draft_vocab_size"] != [NSNull null] &&
        reqWhole(d[@"draft_vocab_size"], "draft_vocab_size") != NemoChonk::vocabulary)
      throw std::invalid_argument("draft_vocab_size must match NemoChonk vocabulary");
    std::optional<uint32_t> numTargetLayers;
    if (d[@"num_target_layers"] && d[@"num_target_layers"] != [NSNull null]) {
      numTargetLayers = reqWhole(d[@"num_target_layers"], "num_target_layers");
      if (*numTargetLayers != kLayers.size() && *numTargetLayers != kGgufBlocks.size())
        throw std::invalid_argument("draft num_target_layers must be 72 or 40 for NemoChonk");
    }

    NSDictionary *rope = reqObj(d, @"rope_parameters", "draft rope_parameters");
    if (![rope[@"rope_type"] isEqual:@"default"])
      throw std::invalid_argument("draft rope_parameters.rope_type must be default");
    id thetaObj = rope[@"rope_theta"];
    if (![thetaObj isKindOfClass:NSNumber.class] || !std::isfinite([thetaObj doubleValue]) ||
        [thetaObj doubleValue] <= 0.0)
      throw std::invalid_argument("draft rope_theta must be positive");
    const float theta = [thetaObj floatValue];
    checkOptBool(rope, @"use_fope", false, "draft rope_parameters.use_fope");

    NSDictionary *fc = reqObj(d, @"dflash_config", "draft dflash_config");
    if (fc[@"num_target_layers"] && fc[@"num_target_layers"] != [NSNull null]) {
      const uint32_t fcLayers = reqWhole(fc[@"num_target_layers"], "dflash_config.num_target_layers");
      if ((fcLayers != kLayers.size() && fcLayers != kGgufBlocks.size()) ||
          (numTargetLayers && *numTargetLayers != fcLayers))
        throw std::invalid_argument("dflash_config.num_target_layers must be 72 or 40 for NemoChonk");
      numTargetLayers = fcLayers;
    }
    checkOptBool(fc, @"attention_sink_bias", false, "dflash_config.attention_sink_bias");
    if (fc[@"attention_mode"] && fc[@"attention_mode"] != [NSNull null] && ![fc[@"attention_mode"] isEqual:@"gqa"])
      throw std::invalid_argument("dflash_config.attention_mode must be gqa");
    const uint32_t blockSize = reqWhole(fc[@"block_size"], "dflash_config.block_size");
    const uint32_t convTaps = reqWhole(fc[@"conv_kernel_size"], "dflash_config.conv_kernel_size");
    const uint32_t selectorTopK = reqWhole(fc[@"selector_top_k"], "dflash_config.selector_top_k");
    if ((blockSize != SPLASH_DRAFT_QUERY_ROWS && blockSize != SPLASH_TARGET_VERIFY_ROWS) ||
        reqWhole(fc[@"conv_group_size"], "dflash_config.conv_group_size") != SPLASH_DRAFT_CONVOLUTION_GROUP ||
        (convTaps != 2u && convTaps != 4u) ||
        reqWhole(fc[@"selector_rank"], "dflash_config.selector_rank") != SPLASH_DRAFT_SELECTOR_RANK ||
        (selectorTopK != SPLASH_DRAFT_CANDIDATES && selectorTopK != 32u))
      throw std::invalid_argument("unsupported dflash_config geometry");
    bool tapModeBlockReadout = false;
    if (fc[@"tap_mode"] && fc[@"tap_mode"] != [NSNull null]) {
      if ([fc[@"tap_mode"] isEqual:@"block_readout"]) tapModeBlockReadout = true;
      else throw std::invalid_argument("unsupported dflash_config.tap_mode");
    }
    const uint32_t maskToken = reqWhole(fc[@"mask_token_id"], "dflash_config.mask_token_id");
    if (maskToken >= NemoChonk::vocabulary)
      throw std::invalid_argument("dflash_config.mask_token_id exceeds vocabulary");

    NSArray *ids = reqArr(fc, @"target_layer_ids", "dflash_config.target_layer_ids");
    std::vector<uint32_t> targetLayers;
    targetLayers.reserve(ids.count);
    for (id v in ids) targetLayers.push_back(reqWhole(v, "dflash_config.target_layer_ids"));
    bool blockReadoutTaps = false;
    if (targetLayers.size() == NemoChonk::draftTapLayers.size() &&
        std::ranges::equal(targetLayers, NemoChonk::draftTapLayers) && !tapModeBlockReadout &&
        (!numTargetLayers || *numTargetLayers == kLayers.size())) {
      blockReadoutTaps = false;
    } else if (targetLayers.size() == NemoChonk::draftTapLayers.size() &&
               (tapModeBlockReadout || numTargetLayers == kGgufBlocks.size()) &&
               targetLayers.back() == kGgufBlocks.size() - 1 &&
               std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) == targetLayers.end()) {
      blockReadoutTaps = true;
    } else {
      throw std::invalid_argument(
          "NemoChonk DFlash2 draft target_layer_ids must be [5, 21, 39, 57, 72] or 5 ascending block_readout ids ending at 39");
    }

    const uint32_t numLayers = reqWhole(d[@"num_hidden_layers"], "draft num_hidden_layers");
    const uint32_t inter = reqWhole(d[@"intermediate_size"], "draft intermediate_size");
    NSArray *layerTypes = reqArr(d, @"layer_types", "draft layer_types");
    if (layerTypes.count != numLayers)
      throw std::invalid_argument("draft layer_types length must match num_hidden_layers");
    for (id lt in layerTypes)
      if (![lt isEqual:@"sliding_attention"] && ![lt isEqual:@"full_attention"])
        throw std::invalid_argument("draft layer_types must be sliding_attention or full_attention");

    uint32_t noRopeMask = 0;
    if (d[@"no_rope_layers"] && d[@"no_rope_layers"] != [NSNull null]) {
      NSArray *noRope = reqArr(d, @"no_rope_layers", "draft no_rope_layers");
      for (id v in noRope) {
        const uint32_t idx = reqWhole(v, "draft no_rope_layers");
        if (idx >= numLayers || idx >= 32u)
          throw std::invalid_argument("draft no_rope_layers index out of range");
        noRopeMask |= (1u << idx);
      }
    }

    const uint32_t qHeads = reqWhole(d[@"num_attention_heads"], "draft num_attention_heads");
    const uint32_t kvHeads = reqWhole(d[@"num_key_value_heads"], "draft num_key_value_heads");
    const uint32_t longestBlock =
        draft_heads_compiled(qHeads, kvHeads, blockSize) ? blockSize : SPLASH_DRAFT_QUERY_ROWS;
    const DraftAttentionHeads heads{.query = qHeads,
                                    .kv = kvHeads,
                                    .causal = reqBool(d, @"is_causal", "draft is_causal"),
                                    .longestBlock = longestBlock,
                                    .convTaps = convTaps,
                                    .noRopeLayerMask = noRopeMask};
    return {draftLayout(WIDE_WIDTH, NemoChonk::vocabulary, numLayers, inter, theta, targetLayers, heads,
                        SPLASH_RMS_EPSILON),
            maskToken, blockReadoutTaps};
  }
}

ops::LinearScratch allocateLinearScratch(MetalBackend &backend, const ops::LinearScratchSize &size,
                                         const char *label) {
  ops::LinearScratch s{};
  auto alloc = [&](uint64_t bytes, const char *suffix) -> MetalBuffer {
    if (!bytes) return {};
    MetalBuffer buf = shared(backend, bytes, std::string(label) + " " + suffix);
    std::memset(buf.contents(), 0, bytes);
    return buf;
  };
  s.input = alloc(size.input, "input");
  s.sums = alloc(size.sums, "sums");
  s.partials = alloc(size.partials, "partials");
  s.counters = alloc(size.counters, "counters");
  s.rotated = alloc(size.rotated, "rotated");
  s.loraDown = alloc(size.loraDown, "lora-down");
  s.loraRows = alloc(size.loraRows, "lora-rows");
  return s;
}

ops::ProjectionShape af4g64Shape(uint32_t out, uint32_t in) {
  return ops::Projection(out, in,
                         ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, out, in, {}, {}, {})}})
      .shape();
}

} // namespace

namespace {

// A list file's ids after its header "# splash-<kind> v1 vocab=262144", each
// given to `check` with its line.
template <class Check>
std::vector<uint32_t> readTokenList(const std::filesystem::path &path, const std::string &kind, Check check) {
  const auto refuse = [&](uint64_t line, const std::string &cause) -> void {
    throw WeightStoreError("the " + kind + " " + path.string() + (line ? ", line " + std::to_string(line) : "") + ": " +
                           cause);
  };
  std::ifstream file(path);
  if (!file) refuse(0, "cannot be opened");
  const std::string header = "# splash-" + kind + " v1 vocab=" + std::to_string(NemoChonk::vocabulary);
  std::string text;
  if (!std::getline(file, text) || text != header) refuse(1, "the header is not \"" + header + "\"");
  std::vector<uint32_t> ids;
  for (uint64_t line = 2; std::getline(file, text); ++line) {
    uint32_t id = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
    if (error != std::errc{} || end != text.data() + text.size() || id >= NemoChonk::vocabulary)
      refuse(line, "not a token id of the vocabulary");
    if (const char *cause = check(ids, id)) refuse(line, cause);
    ids.push_back(id);
  }
  if (file.bad()) refuse(0, "cannot be read");
  return ids;
}

} // namespace

std::vector<uint32_t> readNemoDraftList(const std::filesystem::path &path) {
  std::vector<bool> seen(NemoChonk::vocabulary);
  std::vector<uint32_t> ids =
      readTokenList(path, "draft-list", [&](const std::vector<uint32_t> &, uint32_t id) -> const char * {
        if (seen[id]) return "the token id is listed twice";
        seen[id] = true;
        return nullptr;
      });
  const auto refuse = [&](const std::string &cause) {
    throw WeightStoreError("the draft-list " + path.string() + ": " + cause);
  };
  if (ids.size() < TEXT_PROXY_BASE_ROWS)
    refuse("holds fewer than " + std::to_string(TEXT_PROXY_BASE_ROWS) + " tokens, the draft head's base");
  ids.resize(TEXT_PROXY_BASE_ROWS);
  // Distinct ids: the base holds every special token iff it holds 1000 ids below 1000.
  if (std::ranges::count_if(ids, [](uint32_t id) { return id < NemoChonk::firstTextToken; }) !=
      NemoChonk::firstTextToken)
    refuse("lacks a special, control or tool-call token in its base (all of 0 to 999 stay)");
  return ids;
}

std::vector<uint32_t> readNemoKeepList(const std::filesystem::path &path) {
  std::vector<uint32_t> ids =
      readTokenList(path, "keep-list", [](const std::vector<uint32_t> &before, uint32_t id) -> const char * {
        return !before.empty() && id <= before.back() ? "token ids do not ascend" : nullptr;
      });
  const auto refuse = [&](uint64_t, const std::string &cause) -> void {
    throw WeightStoreError("the keep-list " + path.string() + ": " + cause);
  };
  // Ascending ids: the special tokens are all there iff the 1000th is 999.
  constexpr uint32_t specials = NemoChonk::firstTextToken;
  if (ids.size() < specials || ids[specials - 1] != specials - 1)
    refuse(0, "lacks a special, control or tool-call token (all of 0 to 999 stay)");
  if (ids.size() < TEXT_PROXY_BASE_ROWS)
    refuse(0, "holds fewer than " + std::to_string(TEXT_PROXY_BASE_ROWS) + " tokens, the draft head's base");
  ids.resize((ids.size() + 63) / 64 * 64, ids.back());
  return ids;
}

bool NemoChonk::isResidentRoot(const std::filesystem::path &root) {
  std::error_code error;
  if (std::filesystem::is_regular_file(root / "target/params.json", error)) return true;
  const auto configPath = root / "config.json";
  if (!std::filesystem::is_regular_file(configPath, error)) return false;
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class]) return false;
    if ([parsed[@"model_type"] isEqual:@"nemochonk"]) return true;
    id text = parsed[@"text_config"];
    return [text isKindOfClass:NSDictionary.class] && [text[@"model_type"] isEqual:@"nemochonk"];
  }
}

static std::atomic<uint64_t> trunkSavedBytes{0};
// The routed experts of a GGUF of other formats than MXFP4, all of them in the
// store; 0 for the packs whose experts load without it.
static std::atomic<uint64_t> gridExpertBytes{0};

NemoLayout NemoChonk::weightLayout(const std::filesystem::path &directory) {
  std::error_code error;
  if (std::filesystem::is_regular_file(directory / "params.json", error)) return {};
  try {
    const OpenGguf headers(findTargetGgufs(directory), SourceContents::Headers);
    const GgufTensor *t = headers.file().find("blk.0.ffn_up.weight");
    const bool quantized = t && t->type != ggml::kBF16;
    // What this trunk's rows take less than the Q8_0 ones nonExpertBytes
    // counts, whose 34 bytes hold 32 weights.
    uint64_t saved = 0;
    if (quantized) {
      for (const auto &tensor : headers.file().tensors())
        if (tensor.name.find("_exps.") == std::string::npos &&
            (tensor.type == kGgmlQ4K || tensor.type == kGgmlQ5K))
          saved += tensor.elements() / 32u * 34u - tensor.bytes;
      trunkSavedBytes = saved;
    }
    return {.q8Trunk = quantized,
            .hasPredictor = headers.file().find(kEmbeddedPredictor) ||
                            std::filesystem::is_regular_file(directory.parent_path() / kPredictorFile, error)};
  } catch (...) {
    return {};
  }
}

void NemoChonk::inspect(const std::filesystem::path &directory, bool vision) {
  checkParameters(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  Loader(source, nullptr).load();
  if (vision) Loader(source, nullptr).vision();
}

void NemoChonk::inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                            std::optional<gguf::WeightModes> *weights) {
  (void)vision;
  const OpenGguf target(findTargetGgufs(targetHeaders), SourceContents::Headers);
  std::unique_ptr<OpenGguf> mtp;
  std::error_code error;
  const auto mtpPath = targetHeaders.parent_path() / kPredictorFile;
  if (std::filesystem::is_regular_file(mtpPath, error))
    mtp = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{mtpPath}, SourceContents::Headers);
  GgufLoader loader(target.file(), mtp ? &mtp->file() : nullptr, nullptr);
  loader.load();
  if (weights) *weights = loader.weightModes();
}

void NemoChonk::inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents) {
  const auto path = visionDirectory / "mmproj.gguf";
  const OpenGguf vision(std::vector<std::filesystem::path>{path}, contents);
  GgufLoader::loadVision(vision.file(), nullptr);
  if (contents == SourceContents::Files) vision.checkUnchanged();
}

void NemoChonk::inspectDraft(const std::filesystem::path &configPath) {
  static_cast<void>(readDraftConfig(configPath));
}

uint64_t NemoChonk::minimumExpertMemoryBytes() noexcept { return LatentExpertStore::minimumBytes(expertLayers); }

uint64_t NemoChonk::minimumExpertMemoryBytes(const std::filesystem::path &directory, bool externalDraft) {
  std::error_code error;
  if (std::filesystem::is_regular_file(directory / "params.json", error)) return minimumExpertMemoryBytes();
  std::vector<std::array<uint32_t, 2>> formats;
  const OpenGguf target(findTargetGgufs(directory), SourceContents::Headers);
  for (size_t b = 0; b < kGgufBlocks.size(); ++b)
    if (kGgufBlocks[b].moe) formats.push_back(GgufLoader::expertFormats(target.file(), "blk." + std::to_string(b) + "."));
  const auto mtpPath = directory.parent_path() / "predictor/mtp.gguf";
  if (!externalDraft && target.file().find("blk.40.nextn.eh_proj.weight"))
    formats.push_back(GgufLoader::expertFormats(target.file(), "blk.40."));
  else if (!externalDraft && std::filesystem::is_regular_file(mtpPath, error))
    formats.push_back(GgufLoader::expertFormats(OpenGguf({mtpPath}, SourceContents::Headers).file(), "blk.40."));
  const auto range = LatentExpertStore::rangeOf(formats);
  const bool grid = std::ranges::any_of(formats, [](const auto &layer) {
    return latentGridFormat(layer[0]) || latentGridFormat(layer[1]);
  });
  gridExpertBytes = grid ? range.whole : 0u;
  return range.minimum;
}

uint64_t NemoChonk::totalExpertMemoryBytes() noexcept {
  const uint64_t grid = gridExpertBytes.load();
  return grid ? grid : LatentExpertStore::totalBytes(expertLayers);
}

bool NemoChonk::expertsNeedStore() noexcept { return gridExpertBytes.load() != 0; }

bool NemoChonk::readsExperts(uint64_t expertMemoryBytes) noexcept {
  return expertMemoryBytes > 0 && expertMemoryBytes < totalExpertMemoryBytes();
}

uint32_t nemoFineSlot(std::span<const uint32_t> pages, std::span<const uint64_t> starts, std::span<const uint8_t> read,
                      const uint32_t *chosen, uint64_t windowPages, uint64_t commandStart) noexcept {
  uint32_t unread = UINT32_MAX, least = UINT32_MAX, oldest = 0;
  double leastScore = 0;
  for (uint32_t slot = 0; slot < pages.size(); ++slot) {
    if (pages[slot] == UINT32_MAX) return slot;
    if (starts[slot] < starts[oldest]) oldest = slot;
    if (!read[pages[slot]] && (unread == UINT32_MAX || starts[slot] < starts[unread])) unread = slot;
    if (!chosen || starts[slot] + windowPages >= commandStart) continue;
    const double score = double(chosen[pages[slot]]) / double(commandStart - starts[slot]);
    if (least == UINT32_MAX || score < leastScore) least = slot, leastScore = score;
  }
  return unread != UINT32_MAX ? unread : least != UINT32_MAX ? least : oldest;
}

// The slots of a window: its tokens, those kept behind it, what one command appends and each lane's partial pages.
static uint32_t finePageCount(const NemoKv &kv, uint64_t rows, uint32_t lanes) {
  if (!kv.window) return 0;
  const uint64_t pages =
      (uint64_t{kv.window} + kv.kept + rows + kv::kPageTokens - 1) / kv::kPageTokens + 2 * uint64_t{lanes};
  return static_cast<uint32_t>(std::min<uint64_t>(pages, SPARSE_MAX_FINE_PAGES));
}

static uint64_t finePageBytes(const NemoLayout &layout) {
  const uint64_t layers =
      (layout.kv.target == ops::SparseKv::Int4 ? static_cast<uint64_t>(std::ranges::count(kLayers, '*')) : 0u) +
      (layout.hasPredictor && layout.kv.predictor == ops::SparseKv::Int4);
  return layers * kv::kPageTokens * SPARSE_MQA_WIDTH;
}

uint64_t NemoChonk::nonExpertBytes(uint32_t context, uint32_t lanes, NemoLayout layout, bool externalDraft,
                                   uint32_t imagePatches, bool streamedExperts) {
  if (!lanes || lanes > maximumLanes)
    throw std::invalid_argument("invalid NemoChonk lane count");
  const uint64_t visionBytes =
      imagePatches ? ((3200ULL << 20) + ops::Pixtral::plannedArenaBytes(imagePatches)) : 0ULL;
  const uint64_t base =
      (layout.q8Trunk ? (6272ULL << 20) - trunkSavedBytes.load() : (11520ULL << 20)) + visionBytes;
  const uint64_t scoresBytes = uint64_t{64} * context * 4;
  // HybridText falls back to a standalone scores_ allocation when scores_ cannot
  // fit past the sparse attention views inside expertHidden_ (~150 MiB at 4096 rows).
  const uint64_t longContextScratch = scoresBytes > (150ULL << 20) ? scoresBytes : 0ULL;
  const uint64_t extraLanes = uint64_t{lanes - 1} * (224ULL << 20);
  const uint64_t draftExtra = externalDraft ? ((1280ULL << 20) + uint64_t{lanes} * (64ULL << 20)) : 0;
  const uint32_t chunkRows = std::clamp(context, 32u, 4096u);
  const uint32_t groupChunks =
      streamedExperts
          ? std::max<uint32_t>(1u, std::min<uint32_t>(streamedPrefillGroupChunks, (context + chunkRows - 1u) / chunkRows))
          : 1u;
  const uint64_t prefillGroupScratch =
      uint64_t{groupChunks - 1u} * uint64_t{chunkRows} * 3u * WIDE_WIDTH * 4u;
  const uint32_t capturedRows =
      (externalDraft && groupChunks > 1u)
          ? std::max(chunkRows, std::min<uint32_t>(chunkRows * groupChunks, lanes * ExecutionLimits::draftContextTokens))
          : chunkRows;
  const uint64_t draftGroupScratch =
      (externalDraft && capturedRows > chunkRows)
          ? uint64_t{capturedRows - chunkRows} * uint64_t{draftTapLayers.size()} * WIDE_WIDTH * 2u
          : 0ULL;
  layout.hasPredictor &= !externalDraft;
  const uint64_t expertMetadata = layout.int8Activations && !streamedExperts && chunkRows >= 128
                                      ? (expertLayers - 1) * kExpertInt8BaseBytes + kMaxExpertInt8CorrectionBytes
                                      : 0;
  return base + longContextScratch + extraLanes + draftExtra + prefillGroupScratch + draftGroupScratch +
         expertMetadata + uint64_t{poolPageCount(context, lanes)} * pageBytes(layout) +
         finePageCount(layout.kv, uint64_t{chunkRows} * groupChunks, lanes) * finePageBytes(layout);
}

uint64_t NemoChonk::requiredBytes(uint32_t context, uint32_t lanes, NemoLayout layout, uint64_t expertMemoryBytes,
                                  bool externalDraft, uint32_t imagePatches) {
  const uint64_t experts =
      expertMemoryBytes > 0 ? std::min(expertMemoryBytes, totalExpertMemoryBytes()) : totalExpertMemoryBytes();
  return nonExpertBytes(context, lanes, layout, externalDraft, imagePatches, readsExperts(expertMemoryBytes)) + experts;
}

struct NemoChonk::Impl final {
  // --output-keep-list's tokens, one a head row; none for the whole head.
  const NemoKv kvFormats;
  const std::vector<uint32_t> keptTokens;
  // --mtp-keep-list's tokens, the draft head's base; none for the first head rows.
  const std::vector<uint32_t> draftList;
  MetalBackend &backend;
  std::shared_ptr<SafetensorsCheckpoint> source;
  std::shared_ptr<OpenGguf> ggufTarget;
  std::shared_ptr<OpenGguf> ggufMtp;
  std::shared_ptr<OpenGguf> ggufVision;
  WeightImages storage;
  std::shared_ptr<LatentExpertStore> expertStore;
  std::unique_ptr<LatentExpertStorePool> expertPool;
  std::vector<ElasticPool *> elasticPools;
  uint32_t context, capacity, prefillChunks, numLanes, poolPages;
  bool hasPredictor = true;
  bool hasExternalDraft = false;
  static constexpr uint32_t rowBytes = WIDE_WIDTH * 2;
  static constexpr uint32_t tapCols = static_cast<uint32_t>(draftTapLayers.size()) * WIDE_WIDTH;
  static constexpr uint32_t tapRowBytes = tapCols * 2;
  Weights weights;
  ops::HybridText text;
  std::vector<MetalBuffer> chunkStreams;
  static constexpr uint32_t verifyRows = 1 + maxExternalProposals;

  struct ImageRow {
    uint32_t offset, count;
    MetalBuffer embeddings;
  };
  // An image of a lane's prompt whose encode has not run, in prompt order.
  struct StagedImage {
    uint32_t offset;
    ops::ImageGrid grid;
    MetalBuffer pixels, embeddings;
  };
  struct Lane {
    uint32_t used = 0, pending = 0;
    // From the lane's first command to the end of its request.
    bool running = false;
    bool predict = false;
    uint32_t batchRowOffset = 0, batchRows = 0;
    uint32_t verifyOffset = 0, verifyCount = 0;
    uint32_t predSlot = 0;
    float dflashInvTemp = 0.0f;
    mutable std::array<std::array<float, SPLASH_DRAFT_CANDIDATES>, SPLASH_DRAFT_MOST_PROPOSAL_TOKENS>
        dflashDistProbs{};
    uint32_t lastStartPos = 0;
    bool usedGpuArgmax = false, hasLogits = false, hasFiltered = false;
    bool prevReadoutOnGpu = false;
    bool pendingDraftCommit = false, needsDraftRebuild = false;
    uint32_t pendingContextStart = 0, pendingContextRows = 0;
    std::vector<ops::DeltaProductState> states;
    std::vector<ImageRow> images;
    std::deque<StagedImage> stagedImages;
    MetalBuffer pages;
    MetalBuffer logits;
    std::unique_ptr<DFlashDraftRing> draftRing;
    std::unique_ptr<StateAllocation> draftWindow;
    MetalBuffer pendingContextHidden;
  };

  std::unique_ptr<ops::Pixtral> encoder;
  std::vector<Lane> lanes;

  // --ane-delta (ops/AneDelta.hpp): each layer's place among those the split
  // takes, UINT32_MAX elsewhere, and whether the mixer being encoded has its
  // projection from it.
  std::unique_ptr<ops::AneDelta> aneDelta;
  std::vector<uint32_t> aneOrdinal;
  bool aneProjected = false;
  // What runs the last command again on the GPU if its split fails.
  struct AneRetry final {
    struct Item final {
      uint32_t lane = 0, used = 0;
      bool last = false, predict = false;
      std::vector<uint32_t> tokens, pages;
      NemoDraftOptions options{};
      std::vector<uint8_t> state;
    };
    std::vector<Item> items;
  } aneRetry;

  // Only delta layers with routed experts, whose work runs beside the split.
  void startAne() {
    std::vector<const TextMatrix *> projections;
    aneOrdinal.assign(weights.layers.size(), UINT32_MAX);
    for (size_t i = 0; i < weights.layers.size(); ++i) {
      const Layer &layer = weights.layers[i];
      if (!layer.mixer || !layer.ffn || !layer.ffn->shortcut) continue;
      if (const auto *d = std::get_if<Delta>(&layer.mixer->attention)) {
        aneOrdinal[i] = static_cast<uint32_t>(projections.size());
        projections.push_back(&d->input);
      }
    }
    try {
      aneDelta = std::make_unique<ops::AneDelta>(backend, std::move(projections), capacity);
    } catch (const std::exception &error) {
      logWarning("Neural Engine delta projection off: ", error.what());
    }
  }

  // The layer's place in the split, where this prompt chunk takes it.
  [[nodiscard]] uint32_t aneLayer(size_t layerIdx, uint32_t rows) const {
    return aneDelta && aneDelta->takes(rows) ? aneOrdinal[layerIdx] : UINT32_MAX;
  }

  // A delta layer's input projection on the Neural Engine beside its router
  // and routed experts; then `rest`, the layer's mixer and shared FFN, and the
  // experts' sum. The reads of streamed experts have nothing beside them.
  void encodeAne(CommandGraph &graph, uint32_t ordinal, const ops::LatentWeights &w, uint32_t rows,
                 bool groupContinue, uint32_t groupRows, const std::function<void()> &rest) {
    aneDelta->begin(graph, ordinal, text.input);
    text.routedPrepare(graph, w, rows);
    if (w.stream)
      w.stream->addLoad(graph, w.streamLayer, rows, true, text.routesBuffer(), text.tileDescsBuffer(), {},
                        groupContinue, groupRows);
    text.swapExpertOut(aneDelta->expertOut());
    text.routedExecute(graph, w, rows, false, false);
    aneDelta->join(graph);
    std::swap(text.delta.packed, aneDelta->packed());
    aneProjected = true;
    rest();
    aneProjected = false;
    std::swap(text.delta.packed, aneDelta->packed());
    text.routedCombine(graph, w, rows);
    text.swapExpertOut(aneDelta->expertOut());
  }

  [[nodiscard]] metal::CommandTicket submit(CommandGraph &graph, metal::CommandCompletion completion) {
    if (aneDelta && aneDelta->encoded()) return aneDelta->commit(graph, std::move(completion));
    return backend.submitCommandAsync(graph.command(), std::move(completion));
  }
  std::vector<ops::SparseHistory> history;
  // The window's slots: the page each refines, and each page's slot plus one.
  std::vector<uint32_t> finePages, fineSlots;
  // The count of pages begun when each slot was taken, and which pages the running requests read.
  std::vector<uint64_t> fineStarts;
  std::vector<uint8_t> readPages;
  // With kept pages: how often each page's keys were chosen.
  MetalBuffer chosenKeys;
  uint64_t pagesBegun = 0;
  bool kvHistoryReleased = false;
  MetalBuffer prevReadouts, batchReadout, targetIds, anchorIds, draftIds, draftHidden;
  MetalBuffer draftRowParams, packVerifyMeta, packCacheMeta, gatherIndices;
  MetalBuffer mtpCacheTokens, mtpCacheHidden;
  MetalBuffer batchGreedyIds, verifyRowMasks, batchLogits;
  MetalBuffer filterRowParams, filterSummaries, filterTgSums, filterCandidates;

  // Built-in 2-bit proxy draft head + 512-token dynamic context ring.
  ops::ProxyDraftHead proxyHead;
  MetalBuffer proxyPackPairs, proxySampleDist;
  std::vector<uint8_t> proxyInSub;
  std::array<uint32_t, TEXT_PROXY_CTX_ROWS> proxyCtxToks{};
  std::array<uint8_t, TEXT_PROXY_CTX_ROWS> proxyDirty{};
  std::vector<uint32_t> proxyDirtySlots;
  uint32_t proxyCtxCursor = 0;

  // --head-screen: every head row screened at two bits and the top 64 rescored exactly, in place of every row's
  // logit, where the GPU picks the token: no grammar, penalty or thinking budget near, which may want any token.
  bool headScreen = false;
  ops::ProxyDraftHead screenHead;
  MetalBuffer screenParams, screenDist;

  void buildHeadScreen() {
    if (!headScreen) return;
    const auto &head = weights.output;
    if (!head.trunkFormat || !head.rowTokens)
      throw WeightStoreError("--head-screen takes --output-keep-list and a Q4_K or Q5_K output head");
    screenHead.activeRows = head.outputs;
    screenHead.capacityRows = screenRows(head.outputs);
    const uint64_t lanes = uint64_t{screenHead.capacityRows} * TEXT_PROXY_GPS;
    screenHead.codes = shared(backend, lanes * 16u, "head screen codes");
    screenHead.scales = shared(backend, lanes * 4u, "head screen scales");
    screenHead.dv2v = shared(backend, uint64_t{screenHead.capacityRows} * 4u, "head screen rows");
    screenParams = shared(backend, 8u * sizeof(TextDraftRowParams), "head screen params");
    screenDist = shared(backend, 8u * sizeof(TextProxySampleDist), "head screen dist");
    // The last tile's rows past the head hold nothing.
    std::memset(screenHead.codes.contents(), 0, lanes * 16u);
    std::memset(screenHead.scales.contents(), 0, lanes * 4u);
    std::fill_n(static_cast<uint32_t *>(screenHead.dv2v.contents()), screenHead.capacityRows, UINT32_MAX);
    CommandGraph graph(8);
    text.packProxyRows(graph, head, screenHead, screenParams, head.outputs, true, 0u);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }

  // Screens the rows' tokens into batchGreedyIds, under each row's allow mask.
  void screenArgmax(CommandGraph &graph, const MetalBuffer &in, uint32_t rows, const std::array<uint32_t, 8> &masks) {
    auto *params = static_cast<TextDraftRowParams *>(screenParams.contents());
    for (uint32_t r = 0; r < rows; ++r) params[r] = TextDraftRowParams{masks[r], 0.0f, 0u, 0u, 0u, {0u, 0u, 0u}};
    text.proposeProxy(graph, weights.output, screenHead, in, screenParams, batchGreedyIds, screenDist, rows);
  }

  // The rows' logits for the CPU or the GPU filter. Screened where the GPU picks every last lane's token: its 64
  // candidates alone, so a sampled token is one of them.
  template <class Batch>
  void projectHead(CommandGraph &graph, const MetalBuffer &in, uint32_t rows, const Batch &batch) {
    bool screened = headScreen && rows <= 8;
    std::array<uint32_t, 8> masks{};
    for (const auto &item : batch) {
      if (!screened || !item.last) continue;
      const auto &options = item.options;
      screened = options.invTemperature > 0.0f ? options.gpuFilterLogits : options.allowMask != 0;
      const auto &lane = lanes[item.lane];
      for (uint32_t r = 0; screened && r < lane.verifyCount; ++r)
        masks[lane.verifyOffset + r] = options.allowMask ? options.allowMask : TEXT_ALLOW_ALL;
    }
    if (!screened) {
      text.project(graph, weights.output, in, batchLogits, rows, true);
      return;
    }
    screenArgmax(graph, in, rows, masks);
    text.screenLogits(graph, weights.output, batchLogits, rows);
  }

  // External DFlash2 draft state (populated only when draftDirectory is given).
  uint32_t dflashMaskToken = 0;
  uint32_t dflashLastLanes = 0;
  uint32_t dflashLastPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  bool dflashBlockReadoutTaps = false;
  DFlashDraftLayout dflashLayout{};
  DFlashDraftWeights dflashWeights;
  ops::Projection dflashHead;
  std::unique_ptr<ops::ExecutionPlans> dflashPlans;
  std::unique_ptr<DFlashDraft> dflash;
  std::shared_ptr<StateAllocationTracker> dflashStateTracker;
  DFlashDecodeBuffers dflashDecode{};
  DFlashPrefillBuffers dflashPrefill{};
  ops::DraftSelectorBuffers dflashSelector{};
  MetalBuffer dflashInvFreq, dflashInputTokens, dflashDraftPositions, dflashContextPositions;
  MetalBuffer dflashLengths, dflashPendingBuf, capturedHiddenBuf;
  std::array<uint32_t, 4> interiorTapPackedIndices{};
  std::unique_ptr<StepScratch> stepScratch;
  std::unique_ptr<NemoWeightMemory> weightMem;

  Impl(MetalBackend &device, const std::filesystem::path &directory, uint32_t window, uint32_t rows,
       uint32_t imagePatches, uint32_t laneCount, bool quantizeTrunk, NemoExpertStreaming expertStreaming,
       std::optional<std::filesystem::path> draftDirectory, uint32_t groupChunks, std::vector<uint32_t> keep,
       std::vector<uint32_t> drafts, bool useAneDelta, uint32_t rowBits, bool useHeadScreen, bool int8Activations,
       NemoKv kvAs)
      : kvFormats(kvAs), keptTokens(std::move(keep)), draftList(std::move(drafts)), backend(device), storage(device, {}), context(window), capacity(rows),
        prefillChunks(std::max<uint32_t>(1u, groupChunks)), numLanes(laneCount),
        poolPages(poolPageCount(window, laneCount)), hasExternalDraft(draftDirectory.has_value()),
        text(backend, rows, window, expertStreaming.perToken, int8Activations) {
    headScreen = useHeadScreen;
    // The split's buffers come out of the experts' memory, so that the model
    // keeps to the plan made without it.
    if (useAneDelta && hasExternalDraft) {
      logWarning("Neural Engine delta projection off: it does not run beside an external draft model.");
      useAneDelta = false;
    }
    if (useAneDelta && expertStreaming.memoryBytes) {
      const uint64_t planned = ops::AneDelta::plannedBytes(rows);
      if (expertStreaming.memoryBytes >= NemoChonk::minimumExpertMemoryBytes() + planned) {
        expertStreaming.memoryBytes -= planned;
        expertStreaming.floorBytes = std::min(expertStreaming.floorBytes, expertStreaming.memoryBytes);
      } else {
        logWarning("Neural Engine delta projection off: the experts' memory has no room for its ", planned >> 20,
                   " MiB.");
        useAneDelta = false;
      }
    }
    chunkStreams.reserve(prefillChunks);
    chunkStreams.push_back(text.streams);
    for (uint32_t c = 1; c < prefillChunks; ++c) {
      chunkStreams.push_back(shared(backend, uint64_t{rows} * 3u * WIDE_WIDTH * 4u,
                                    "wide streams chunk " + std::to_string(c)));
    }
    if (!numLanes || numLanes > maximumLanes)
      throw std::invalid_argument("invalid NemoChonk lane count");
    if (hasExternalDraft) {
      const NemoDraftConfig cfg = readDraftConfig(*draftDirectory / "config.json");
      dflashLayout = cfg.layout;
      dflashMaskToken = cfg.maskToken;
      dflashBlockReadoutTaps = cfg.blockReadoutTaps;
    }
    std::error_code fsErr;
    const bool isSafetensors = std::filesystem::is_regular_file(directory / "params.json", fsErr);
    if (isSafetensors) {
      if (!keptTokens.empty()) throw WeightStoreError("--output-keep-list takes a GGUF target");
      source = std::make_shared<SafetensorsCheckpoint>(directory);
      checkParameters(directory, imagePatches != 0);
      Loader(*source, nullptr).load(hasExternalDraft);
      if (imagePatches) {
        Loader(*source, nullptr).vision();
        encoder = std::make_unique<ops::Pixtral>(backend, Loader(*source, &storage).vision(), imagePatches);
      }
      if (expertStreaming.memoryBytes > 0) {
        std::vector<std::vector<LatentExpertSource>> streamSources;
        streamSources.reserve(expertLayers);
        weights = Loader(*source, &storage, &backend, quantizeTrunk, &streamSources).load(hasExternalDraft);
        uint32_t targetMoELayers = 0;
        for (const auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) ++targetMoELayers;
        LatentExpertStoreOptions opts;
        opts.memoryBytes = expertStreaming.memoryBytes;
        opts.floorBytes = expertStreaming.floorBytes;
        opts.elasticChunkBytes = 512ULL << 20;
        opts.prefillLayers = targetMoELayers;
        opts.fileCache = expertStreaming.fileCache;
        opts.readers = expertStreaming.readers;
        opts.routes = expertStreaming.perToken;
        opts.checkSources = [src = source] { src->checkUnchanged(); };
        expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), source, std::move(opts));
        for (auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) l.ffn->shortcut->weights.stream = expertStore.get();
        if (!hasExternalDraft) weights.predictor.routed.stream = expertStore.get();
        expertPool = std::make_unique<LatentExpertStorePool>(*expertStore);
        elasticPools.push_back(expertPool.get());
      } else {
        weights = Loader(*source, &storage, &backend, quantizeTrunk).load(hasExternalDraft);
      }
      if (hasExternalDraft) hasPredictor = false;
    } else {
      ggufTarget = std::make_shared<OpenGguf>(findTargetGgufs(directory));
      const auto mtpPath = directory.parent_path() / kPredictorFile;
      if (!hasExternalDraft && std::filesystem::is_regular_file(mtpPath, fsErr))
        ggufMtp = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{mtpPath});
      const GgufFile *mtpFile = ggufMtp ? &ggufMtp->file() : nullptr;
      GgufLoader(ggufTarget->file(), mtpFile, nullptr).load(&hasPredictor, hasExternalDraft);
      if (imagePatches) {
        const auto mmprojPath = directory.parent_path() / "vision/mmproj.gguf";
        ggufVision = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{mmprojPath});
        GgufLoader::loadVision(ggufVision->file(), nullptr);
        encoder = std::make_unique<ops::Pixtral>(backend, GgufLoader::loadVision(ggufVision->file(), &storage),
                                                 imagePatches);
      }
      if (expertStreaming.memoryBytes > 0) {
        std::vector<std::vector<LatentExpertSource>> streamSources;
        streamSources.reserve(expertLayers);
        weights =
            GgufLoader(ggufTarget->file(), mtpFile, &storage, &backend, quantizeTrunk, &streamSources, keptTokens, rowBits,
                       headScreen)
                .load(&hasPredictor, hasExternalDraft);
        uint32_t targetMoELayers = 0;
        for (const auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) ++targetMoELayers;
        struct GgufOwner final {
          std::shared_ptr<OpenGguf> target;
          std::shared_ptr<OpenGguf> mtp;
        };
        auto owner = std::make_shared<GgufOwner>(GgufOwner{ggufTarget, ggufMtp});
        LatentExpertStoreOptions opts;
        opts.memoryBytes = expertStreaming.memoryBytes;
        opts.floorBytes = expertStreaming.floorBytes;
        opts.elasticChunkBytes = 512ULL << 20;
        opts.prefillLayers = targetMoELayers;
        opts.fileCache = expertStreaming.fileCache;
        opts.readers = expertStreaming.readers;
        opts.routes = expertStreaming.perToken;
        opts.checkSources = [owner] {
          owner->target->checkUnchanged();
          if (owner->mtp) owner->mtp->checkUnchanged();
        };
        expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), owner, std::move(opts));
        for (auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) l.ffn->shortcut->weights.stream = expertStore.get();
        if (hasPredictor) weights.predictor.routed.stream = expertStore.get();
        expertPool = std::make_unique<LatentExpertStorePool>(*expertStore);
        elasticPools.push_back(expertPool.get());
      } else {
        weights = GgufLoader(ggufTarget->file(), mtpFile, &storage, &backend, quantizeTrunk, nullptr, keptTokens, rowBits,
                             headScreen)
                      .load(&hasPredictor, hasExternalDraft);
      }
    }

    // Its kernels take every route of a token and its own combine, not the split one of --ane-delta.
    if (int8Activations && !expertStore && !useAneDelta && expertStreaming.perToken == LATENT_ROUTES && rows >= 128)
      prepareExpertInt8(backend, storage, weights);

    uint32_t dflashHeadStorageRows = numLanes * verifyRows;
    if (hasExternalDraft) {
      // Map the 4 interior tap layers into weights.layers for both Safetensors
      // (44 packed layers) and GGUF (40 blocks). Legacy 72-layer taps read
      // [5, 21, 39, 57]; block_readout taps (40-block numbering, e.g.
      // [0, 10, 19, 29, 39]) read the normalized mixer input entering the
      // following block (b + 1), with slot 4 always coming from batchReadout.
      uint32_t packed = 0;
      uint32_t blockIdx = 0;
      std::array<uint32_t, 4> found{};
      uint32_t count = 0;
      for (uint32_t orig = 0; orig < kLayers.size(); ++orig) {
        if (kLayers[orig] == 'E' || (!isSafetensors && kLayers[orig] == '-')) continue;
        const bool isMixer = kLayers[orig] == 'M' || kLayers[orig] == '*';
        for (uint32_t slot = 0; slot < 4; ++slot) {
          if (dflashBlockReadoutTaps) {
            if (isMixer && blockIdx == dflashLayout.targetLayers[slot] + 1) {
              found[slot] = packed;
              ++count;
            }
          } else if (orig == draftTapLayers[slot]) {
            found[slot] = packed;
            ++count;
          }
        }
        if (isMixer) ++blockIdx;
        ++packed;
      }
      if (count != 4) throw std::logic_error("failed to resolve NemoChonk draft tap layers");
      interiorTapPackedIndices = found;

      DraftCheckpointLoader draftLoader(backend, storage, *draftDirectory, dflashLayout);
      dflashWeights = loadDFlashDraftWeights(backend, draftLoader, dflashLayout);

      struct HeadPlan final {
        std::shared_ptr<SafetensorsCheckpoint> stOwner;
        std::shared_ptr<OpenGguf> ggufOwner;
        gguf::Image image;
      };
      auto headPlan = std::make_shared<HeadPlan>();
      gguf::ImageBuilder headBuilder("output-draft.bin", 0, 1);
      std::function<void()> checkHeadSource;
      if (isSafetensors) {
        headPlan->stOwner = source;
        const SourceTensor &t = source->require("output.weight");
        if (t.dtype != "BF16" || t.shape != std::vector<uint64_t>{vocabulary, WIDE_WIDTH})
          throw WeightStoreError("unexpected output.weight shape or dtype for DFlash2 head");
        const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
        gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
        repack.sources.push_back({.name = "output",
                                  .type = fmt.ggml_type,
                                  .offset = t.offset,
                                  .rows = vocabulary,
                                  .rowBytes = ggufRowBytes(fmt, WIDE_WIDTH),
                                  .file = t.file,
                                  .origin = gguf::RowOrigin::QuantizedFloat16,
                                  .fileType = ggml::kBF16,
                                  .fileRowBytes = uint64_t{WIDE_WIDTH} * 2u});
        headBuilder.repack(std::move(repack));
        checkHeadSource = [src = source] { src->checkUnchanged(); };
      } else {
        headPlan->ggufOwner = ggufTarget;
        const GgufFile &gf = ggufTarget->file();
        const GgufTensor &t = gf.require("output.weight");
        if (!ggufShapeMatches(t.dims, {WIDE_WIDTH, vocabulary}))
          throw WeightStoreError("unexpected GGUF output.weight shape for DFlash2 head");
        const WeightSource &src = gf.source(t.file);
        if (t.type == ggml::kBF16) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back({.name = "output",
                                    .type = fmt.ggml_type,
                                    .offset = t.offset,
                                    .rows = vocabulary,
                                    .rowBytes = ggufRowBytes(fmt, WIDE_WIDTH),
                                    .file = &src,
                                    .origin = gguf::RowOrigin::QuantizedFloat16,
                                    .fileType = ggml::kBF16,
                                    .fileRowBytes = uint64_t{WIDE_WIDTH} * 2u});
          headBuilder.repack(std::move(repack));
        } else if (t.type == ggml::kQ8_0) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_Q80];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_Q80, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back(
              {"output", ggml::kQ8_0, t.offset, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src});
          headBuilder.repack(std::move(repack));
        } else if (t.type == kGgmlQ6K || t.type == kGgmlQ5K || t.type == kGgmlQ4K) {
          const uint32_t format = t.type == kGgmlQ6K ? GGUF_FMT_Q6K : t.type == kGgmlQ5K ? GGUF_FMT_Q5K : GGUF_FMT_Q4K;
          gguf::Repack repack = headBuilder.planes(format, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back(
              {"output", t.type, t.offset, vocabulary, ggufRowBytes(kQuantFormats[format], WIDE_WIDTH), {}, &src});
          headBuilder.repack(std::move(repack));
        } else if (t.type == ggml::kF16) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_Q80];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_Q80, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back({.name = "output",
                                    .type = ggml::kQ8_0,
                                    .offset = t.offset,
                                    .rows = vocabulary,
                                    .rowBytes = ggufRowBytes(fmt, WIDE_WIDTH),
                                    .file = &src,
                                    .origin = gguf::RowOrigin::QuantizedFloat16,
                                    .fileType = ggml::kF16,
                                    .fileRowBytes = uint64_t{WIDE_WIDTH} * 2u});
          headBuilder.repack(std::move(repack));
        } else {
          throw WeightStoreError("unsupported GGUF output.weight type for DFlash2 draft head: " +
                                 ggmlTypeName(t.type));
        }
        checkHeadSource = [owner = ggufTarget] { owner->checkUnchanged(); };
      }
      headPlan->image = headBuilder.finish();
      WeightFile headFile = loadImage(backend, storage, "draft/", {headPlan, &headPlan->image},
                                      std::move(checkHeadSource));
      dflashHead = readBlockProjection(headFile, vocabulary, WIDE_WIDTH, "output-draft");
      headFile.finish();
      dflashHead.destination = ops::FloatOutput::Float32;

      dflashPlans = std::make_unique<ops::ExecutionPlans>(backend.capabilities(), ops::Int8Activations::Off);
      dflash = std::make_unique<DFlashDraft>(dflashWeights, dflashLayout.longestBlock, backend, *dflashPlans,
                                             dflashHead, ops::DraftVocabulary{},
                                             ops::LogitFinishValues{0.0f, vocabulary}, ops::StopTokens{});
      dflashStateTracker = std::make_shared<StateAllocationTracker>();

      const auto &dl = dflashLayout;
      const ops::ProjectionShape headShape = dflashHead.shape();
      const std::array<ops::ProjectionShape, 6> decodeShapes = {
          af4g64Shape(dl.dynamicSize, dl.hiddenSize),   af4g64Shape(dl.qkvSize, dl.hiddenSize),
          af4g64Shape(dl.hiddenSize, dl.attentionSize), af4g64Shape(dl.intermediateSize, dl.hiddenSize),
          af4g64Shape(dl.hiddenSize, dl.intermediateSize), af4g64Shape(dl.selectorRank, dl.hiddenSize)};
      const std::array<ops::ProjectionShape, 2> contextShapes = {
          af4g64Shape(dl.hiddenSize, dl.targetHiddenSize()), af4g64Shape(dl.contextKvSize(), dl.hiddenSize)};

      ops::LinearScratchSize decScratch{};
      ops::DraftAttentionWorkspace maxAttnWs{};
      uint32_t maxLayerRows = 0;
      uint32_t maxHeadRows = 0;
      uint32_t dflashDecodeStorageRows = 0;
      uint64_t gateBytes = 0;
      for (uint32_t l = 1; l <= numLanes; ++l) {
        const uint32_t block = dflash->blockRows(l);
        const uint32_t layerRows = l * block;
        const uint32_t headRows = l * (block - 1u);
        maxLayerRows = std::max(maxLayerRows, layerRows);
        maxHeadRows = std::max(maxHeadRows, headRows);
        dflashHeadStorageRows =
            std::max(dflashHeadStorageRows, dflashPlans->decodeLinear().storageRows(headRows, headShape));
        dflashDecodeStorageRows = std::max({dflashDecodeStorageRows, layerRows, dflashHeadStorageRows});
        decScratch.include(dflashPlans->decodeLinear().scratchSize(headShape, headRows));
        for (size_t s = 0; s < decodeShapes.size(); ++s) {
          const uint32_t r = (s + 1 == decodeShapes.size()) ? headRows : layerRows;
          dflashDecodeStorageRows =
              std::max(dflashDecodeStorageRows, dflashPlans->draftLinear().storageRows(r, decodeShapes[s]));
          decScratch.include(dflashPlans->draftLinear().scratchSize(decodeShapes[s], r));
        }
        gateBytes = std::max(
            gateBytes, dflashPlans->draftLinear().gateUpWorkspace(af4g64Shape(dl.intermediateSize, dl.hiddenSize), layerRows));
        const auto ws = dflashPlans->draftAttention(dl.attentionShape(block), l).workspace();
        maxAttnWs.convolutionBytes = std::max(maxAttnWs.convolutionBytes, ws.convolutionBytes);
        maxAttnWs.qkvBytes = std::max(maxAttnWs.qkvBytes, ws.qkvBytes);
        maxAttnWs.groupedQueriesBytes = std::max(maxAttnWs.groupedQueriesBytes, ws.groupedQueriesBytes);
        maxAttnWs.queryKeysBytes = std::max(maxAttnWs.queryKeysBytes, ws.queryKeysBytes);
        maxAttnWs.queryValuesBytes = std::max(maxAttnWs.queryValuesBytes, ws.queryValuesBytes);
      }

      ops::LinearScratchSize preScratch{};
      constexpr uint32_t kPrefillBudget = ExecutionLimits::prefillTokenBudget;
      uint32_t prefillStorageRows = kPrefillBudget;
      for (const auto &sh : contextShapes) {
        preScratch.include(dflashPlans->draftLinear().scratchSize(sh, kPrefillBudget));
        prefillStorageRows = std::max(prefillStorageRows, dflashPlans->draftLinear().storageRows(kPrefillBudget, sh));
      }
      uint32_t pendingStorageRows = std::max<uint32_t>(numLanes * verifyRows, 64u);
      for (uint32_t r = 1; r <= numLanes * verifyRows; ++r)
        for (const auto &sh : contextShapes)
          pendingStorageRows = std::max(pendingStorageRows, dflashPlans->draftLinear().storageRows(r, sh));

      const uint64_t ds = dflashDecodeStorageRows;
      dflashDecode.linearScratch = allocateLinearScratch(backend, decScratch, "dflash dec");
      dflashDecode.hidden[0] = shared(backend, ds * dl.hiddenSize * 2u, "dflash h0");
      dflashDecode.hidden[1] = shared(backend, ds * dl.hiddenSize * 2u, "dflash h1");
      dflashDecode.normalized = shared(backend, ds * dl.hiddenSize * 2u, "dflash norm");
      dflashDecode.dynamic = shared(backend, ds * dl.dynamicSize * 2u, "dflash dyn");
      dflashDecode.convolved =
          shared(backend, std::max(maxAttnWs.convolutionBytes, ds * dl.hiddenSize * 2u), "dflash conv");
      dflashDecode.proposalQkv =
          shared(backend, std::max(maxAttnWs.qkvBytes, ds * dl.qkvSize * 2u), "dflash qkv");
      dflashDecode.attention =
          shared(backend, std::max(maxAttnWs.groupedQueriesBytes, ds * dl.attentionSize * 2u), "dflash attn");
      dflashDecode.projected = shared(backend, ds * dl.hiddenSize * 2u, "dflash proj");
      dflashDecode.residual = shared(backend, ds * dl.hiddenSize * 2u, "dflash res");
      dflashDecode.intermediate = shared(backend, ds * dl.intermediateSize * 2u, "dflash inter");
      dflashDecode.finalHidden = shared(backend, ds * dl.hiddenSize * 2u, "dflash finalH");
      dflashDecode.selectorHidden = shared(backend, ds * dl.selectorRank * 2u, "dflash selH");
      dflashDecode.queryKeys = shared(backend, maxAttnWs.queryKeysBytes, "dflash qK");
      dflashDecode.queryValues = shared(backend, maxAttnWs.queryValuesBytes, "dflash qV");
      const uint64_t decRopeBytes = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_ROPE_PAIRS * 4u;
      dflashDecode.ropeCos = shared(backend, decRopeBytes, "dflash dec cos");
      dflashDecode.ropeSin = shared(backend, decRopeBytes, "dflash dec sin");
      gateBytes = std::max(gateBytes, ds * dl.intermediateSize * 2u);
      dflashDecode.gateScratch = shared(backend, gateBytes, "dflash gate");
      dflashDecode.rings.resize(dl.layers);

      const uint64_t ps = prefillStorageRows;
      dflashPrefill.linearScratch = allocateLinearScratch(backend, preScratch, "dflash pre");
      dflashPrefill.projected = shared(backend, ps * dl.hiddenSize * 2u, "dflash pre proj");
      dflashPrefill.hidden = shared(backend, ps * dl.hiddenSize * 2u, "dflash pre hidden");
      dflashPrefill.contextKv = shared(backend, ps * dl.contextKvSize() * 2u, "dflash pre kv");
      const uint64_t preRopeBytes = uint64_t{kPrefillBudget} * SPLASH_DRAFT_ROPE_PAIRS * 4u;
      dflashPrefill.ropeCos = shared(backend, preRopeBytes, "dflash pre cos");
      dflashPrefill.ropeSin = shared(backend, preRopeBytes, "dflash pre sin");

      // Extra 128-row padding guarantees tail views always satisfy Linear::storageRows().
      const uint32_t capturedRows =
          std::max(rows, std::min<uint32_t>(rows * prefillChunks, numLanes * ExecutionLimits::draftContextTokens));
      capturedHiddenBuf = shared(backend, uint64_t{capturedRows + 128u} * tapRowBytes, "dflash captured hidden");
      dflashPendingBuf = shared(backend, uint64_t{pendingStorageRows} * tapRowBytes, "dflash pending hidden");
      dflashInvFreq = shared(backend, uint64_t{SPLASH_DRAFT_ROPE_PAIRS} * 4u, "dflash inv freq");
      auto *invPtr = static_cast<float *>(dflashInvFreq.contents());
      for (uint32_t dim = 0; dim < SPLASH_DRAFT_ROPE_PAIRS; ++dim)
        invPtr[dim] = std::pow(dl.rotaryTheta, -static_cast<float>(dim) / SPLASH_DRAFT_ROPE_PAIRS);
      dflashInputTokens = shared(backend, uint64_t{maxLayerRows} * 4u, "dflash input tokens");
      dflashDraftPositions =
          shared(backend, uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * 4u, "dflash draft positions");
      dflashContextPositions = shared(backend, uint64_t{kPrefillBudget} * 4u, "dflash context positions");
      dflashLengths = shared(backend, sizeof(DraftAttentionBatchParams), "dflash attn lengths");

      const ops::DraftSelectorWorkspace sw = ops::DraftSelector::workspace(maxHeadRows);
      const uint64_t treeRows = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS;
      dflashSelector.partialIds = shared(backend, sw.partialIdsBytes, "dflash sel pIds");
      dflashSelector.partialValues = shared(backend, sw.partialValuesBytes, "dflash sel pVals");
      dflashSelector.candidates = shared(backend, sw.candidatesBytes, "dflash sel cands");
      dflashSelector.unary = shared(backend, sw.unaryBytes, "dflash sel unary");
      dflashSelector.selectorHidden = dflashDecode.selectorHidden;
      dflashSelector.chainTokens =
          shared(backend, uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * 4u, "dflash sel chain tok");
      dflashSelector.chainRates = shared(
          backend, uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4u, "dflash sel chain rate");
      dflashSelector.treeTokens = shared(backend, treeRows * 4u, "dflash sel tree tok");
      dflashSelector.trees = shared(backend, treeRows * sizeof(SplashTreeRow), "dflash sel trees");
      dflashSelector.treeScores = shared(backend, treeRows * 8u, "dflash sel tree scores");
      dflashSelector.treeSizes = shared(backend, uint64_t{numLanes} * 4u, "dflash sel tree sizes");
      dflashSelector.treeCaps = shared(backend, treeRows * 4u, "dflash sel tree caps");
    }

    const uint32_t paddedRows = ops::DenseLinear::paddedRows(rows);
    prevReadouts = shared(backend, uint64_t{numLanes} * rowBytes, "previous target readouts");
    batchReadout = shared(backend, uint64_t{paddedRows} * rowBytes, "batch target readouts");
    targetIds = shared(backend, uint64_t{rows} * prefillChunks * 4, "batch token IDs");
    anchorIds = shared(backend, uint64_t{numLanes} * 4, "anchor token IDs");
    draftIds = shared(backend, uint64_t{1 + predictionDepth} * numLanes * 4, "draft token IDs");
    // A mixed batch gathers every verification row, up to eight per lane.
    const uint32_t maxVerifyTotal = numLanes * verifyRows;
    draftHidden = shared(backend, uint64_t{ops::DenseLinear::paddedRows(maxVerifyTotal)} * rowBytes,
                         "draft hidden rows");
    draftRowParams =
        shared(backend, uint64_t{predictionDepth} * numLanes * sizeof(TextDraftRowParams), "draft row params");
    packVerifyMeta = shared(backend, uint64_t{numLanes} * 16, "pack verify meta");
    packCacheMeta = shared(backend, uint64_t{prefillChunks} * numLanes * 16, "pack cache meta");
    gatherIndices = shared(backend, uint64_t{maxVerifyTotal} * 4, "gather row indices");
    if (hasPredictor) mtpCacheTokens = shared(backend, uint64_t{rows} * 4, "mtp cache tokens");
    // Predictor cache fill follows the final routed layer.
    mtpCacheHidden = text.shortcut;
    batchGreedyIds = shared(backend, uint64_t{maxVerifyTotal} * 4, "greedy verify IDs");
    verifyRowMasks = shared(backend, uint64_t{maxVerifyTotal} * 4, "verify row masks");
    const uint32_t logitsRows = std::max(maxVerifyTotal, dflashHeadStorageRows);
    batchLogits = shared(backend, uint64_t{logitsRows} * vocabulary * 4, "batch output logits");
    if (!keptTokens.empty()) {
      ops::TextMatrix &head = weights.output;
      head.vocabulary = vocabulary;
      head.tokenRows = shared(backend, uint64_t{vocabulary} * 4, "kept head token rows");
      head.rowTokens = shared(backend, keptTokens.size() * 4, "kept head row tokens");
      head.kept = shared(backend, uint64_t{logitsRows} * head.outputs * 4, "kept head logits");
      auto *rowOf = static_cast<uint32_t *>(head.tokenRows.contents());
      std::fill_n(rowOf, vocabulary, ~0u);
      // Downwards: a token the padding repeats keeps its first row.
      for (uint32_t row = head.outputs; row-- > 0;) rowOf[keptTokens[row]] = row;
      std::memcpy(head.rowTokens.contents(), keptTokens.data(), keptTokens.size() * 4);
    }
    if (hasExternalDraft) {
      dflashDecode.logits = batchLogits;
      dflashSelector.logits = batchLogits;
    }
    if (!draftList.empty() && !hasPredictor)
      throw WeightStoreError("--mtp-keep-list takes a pack that drafts with its predictor");
    if (hasPredictor) {
      constexpr uint64_t proxyCodeBytes = uint64_t{TEXT_PROXY_TILES} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16u;
      constexpr uint64_t proxyScaleBytes = uint64_t{TEXT_PROXY_TILES} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4u;
      proxyHead.codes = shared(backend, proxyCodeBytes, "proxy draft codes");
      proxyHead.scales = shared(backend, proxyScaleBytes, "proxy draft scales");
      proxyHead.dv2v = shared(backend, uint64_t{TEXT_PROXY_TOTAL_ROWS} * 4u, "proxy draft vocab");
      proxyHead.capacityRows = TEXT_PROXY_TOTAL_ROWS;
      proxyPackPairs = shared(backend, std::max<uint64_t>(TEXT_PROXY_CTX_ROWS, draftList.size()) * 8u,
                              "proxy pack pairs");
      proxySampleDist =
          shared(backend, uint64_t{predictionDepth} * numLanes * sizeof(TextProxySampleDist), "proxy sample dist");
      proxyInSub.assign(vocabulary, 0u);
      proxyDirtySlots.reserve(TEXT_PROXY_CTX_ROWS);
      initProxyHead();
    }
    buildHeadScreen();
    filterRowParams = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsFilterRow), "verify filter rows");
    filterSummaries = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsSummary), "verify filter summaries");
    filterTgSums = shared(backend, uint64_t{maxVerifyTotal} * TEXT_FILTER_GROUPS * 4, "verify filter sums");
    filterCandidates =
        shared(backend, uint64_t{maxVerifyTotal} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate), "verify filter cands");

    const uint32_t perLanePages = pageCount(context);
    lanes.resize(numLanes);
    for (uint32_t l = 0; l < numLanes; ++l) {
      auto &lane = lanes[l];
      lane.pages = shared(backend, uint64_t{perLanePages} * 4, "lane page table");
      for (uint32_t i = 0; i < perLanePages; ++i) static_cast<uint32_t *>(lane.pages.contents())[i] = i;
      lane.logits = shared(backend, uint64_t{vocabulary} * 4, "lane logits");
      if (hasExternalDraft) {
        lane.draftRing = std::make_unique<DFlashDraftRing>(backend, dflashStateTracker, dflashLayout.stateLayout(),
                                                           "dflash ring " + std::to_string(l));
        lane.draftWindow = std::make_unique<StateAllocation>(
            backend, dflashStateTracker, dflashLayout.stateLayout().windowBytes(), "dflash window " + std::to_string(l));
        lane.pendingContextHidden = shared(backend, uint64_t{verifyRows} * tapRowBytes, "dflash pending lane");
      }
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
    const uint64_t indexScaleBytes = positions * ops::SparseHistory::indexScaleBytes(int8Activations);
    // Keep KV history outside WeightImages so its lifetime follows the KV
    // pool extent (released via ResidentDecoder::releaseExtent when idle).
    auto cache = [&](const char *name, uint64_t size) {
      return shared(backend, size, name);
    };
    const size_t targetSparse = static_cast<size_t>(std::ranges::count(kLayers, '*'));
    // A format without scales (BF16) keeps none.
    auto scales = [&](const char *name, const ops::SparseKvFormat &format) {
      return format.scaleBytes ? cache(name, positions * format.scaleBytes) : MetalBuffer{};
    };
    const auto &targetKv = ops::sparseKvFormat(kvFormats.target);
    const auto &predictorKv = ops::sparseKvFormat(kvFormats.predictor);
    for (size_t i = 0; i < targetSparse; ++i)
      history.push_back({cache("sparse keys", positions * targetKv.bytes), scales("sparse key scales", targetKv),
                         cache("sparse values", positions * targetKv.bytes), scales("sparse value scales", targetKv),
                         cache("index keys", positions * SPARSE_INDEX_WIDTH), cache("index scales", indexScaleBytes),
                         kvFormats.target});
    if (hasPredictor) {
      history.push_back({cache("predictor keys", positions * predictorKv.bytes),
                         scales("predictor key scales", predictorKv),
                         cache("predictor values", positions * predictorKv.bytes),
                         scales("predictor value scales", predictorKv),
                         cache("predictor index", positions * SPARSE_INDEX_WIDTH),
                         cache("predictor index scales", indexScaleBytes), kvFormats.predictor});
    }
    if (const uint32_t slots = finePageCount(kvFormats, uint64_t{capacity} * prefillChunks, numLanes)) {
      if (kvFormats.kept) {
        chosenKeys = shared(backend, uint64_t{poolPages} * 4, "sparse key choices");
        std::memset(chosenKeys.contents(), 0, chosenKeys.sizeBytes());
        for (size_t i = 0; i < targetSparse; ++i) history[i].chosen = chosenKeys;
      }
      fineStarts.assign(slots, 0u);
      finePages.assign(slots, UINT32_MAX);
      fineSlots.assign(poolPages, 0u);
      readPages.assign(poolPages, uint8_t{0});
      const uint64_t bytes = uint64_t{slots} * kv::kPageTokens * (SPARSE_MQA_WIDTH / 2);
      for (auto &layer : history) {
        if (layer.kv != ops::SparseKv::Int4) continue;
        layer.fineKeys = cache("fine sparse keys", bytes);
        layer.fineValues = cache("fine sparse values", bytes);
      }
    }

    // Collect every non-KV base buffer (excluding aliases/views) so idle and
    // POST /v1/memory/release free all workspace scratch alongside WeightImages.
    std::vector<MetalBuffer> scratchBuffers;
    auto addScratch = [&](const MetalBuffer &b) {
      if (b) scratchBuffers.push_back(b);
    };
    for (const MetalBuffer &b : text.scratchBuffers()) addScratch(b);
    for (uint32_t c = 1; c < chunkStreams.size(); ++c) addScratch(chunkStreams[c]);
    if (encoder)
      for (const MetalBuffer &b : encoder->scratchBuffers()) addScratch(b);
    for (const MetalBuffer &b :
         {prevReadouts, batchReadout, targetIds, anchorIds, draftIds, draftHidden, draftRowParams, packVerifyMeta,
          packCacheMeta, gatherIndices, mtpCacheTokens, batchGreedyIds, verifyRowMasks, batchLogits, filterRowParams,
          filterSummaries, filterTgSums, filterCandidates, proxyHead.codes, proxyHead.scales, proxyHead.dv2v,
          proxyPackPairs, proxySampleDist, weights.output.kept})
      addScratch(b);
    if (hasExternalDraft) {
      auto addLinearScratch = [&](const ops::LinearScratch &s) {
        for (const MetalBuffer &b : {s.input, s.sums, s.partials, s.counters, s.rotated, s.loraDown, s.loraRows})
          addScratch(b);
      };
      addLinearScratch(dflashDecode.linearScratch);
      for (const MetalBuffer &b :
           {dflashDecode.hidden[0], dflashDecode.hidden[1], dflashDecode.normalized, dflashDecode.dynamic,
            dflashDecode.convolved, dflashDecode.proposalQkv, dflashDecode.attention, dflashDecode.projected,
            dflashDecode.residual, dflashDecode.intermediate, dflashDecode.finalHidden, dflashDecode.selectorHidden,
            dflashDecode.queryKeys, dflashDecode.queryValues, dflashDecode.ropeCos, dflashDecode.ropeSin,
            dflashDecode.gateScratch})
        addScratch(b);
      addLinearScratch(dflashPrefill.linearScratch);
      for (const MetalBuffer &b :
           {dflashPrefill.projected, dflashPrefill.hidden, dflashPrefill.contextKv, dflashPrefill.ropeCos,
            dflashPrefill.ropeSin, capturedHiddenBuf, dflashPendingBuf, dflashInvFreq, dflashInputTokens,
            dflashDraftPositions, dflashContextPositions, dflashLengths})
        addScratch(b);
      for (const MetalBuffer &b :
           {dflashSelector.partialIds, dflashSelector.partialValues, dflashSelector.candidates, dflashSelector.unary,
            dflashSelector.chainTokens, dflashSelector.chainRates, dflashSelector.treeTokens, dflashSelector.trees,
            dflashSelector.treeScores, dflashSelector.treeSizes, dflashSelector.treeCaps})
        addScratch(b);
    }
    for (const auto &lane : lanes) {
      addScratch(lane.pages);
      addScratch(lane.logits);
      if (lane.draftRing) addScratch(lane.draftRing->base());
      if (lane.draftWindow) addScratch(lane.draftWindow->buffer());
      addScratch(lane.pendingContextHidden);
      for (const auto &s : lane.states) {
        for (const auto &h : s.history) addScratch(h);
        addScratch(s.memory);
      }
    }
    stepScratch = std::make_unique<StepScratch>(backend, std::move(scratchBuffers), [this] {
      text.initializeConstants();
      if (encoder) encoder->initializeConstants();
      std::memset(prevReadouts.contents(), 0, prevReadouts.sizeBytes());
      initProxyHead();
      const uint32_t perLanePages = pageCount(context);
      for (const auto &lane : lanes) {
        auto *pageIds = static_cast<uint32_t *>(lane.pages.contents());
        for (uint32_t i = 0; i < perLanePages; ++i) pageIds[i] = i;
      }
      if (hasExternalDraft) {
        auto zeroLinear = [](const ops::LinearScratch &s) {
          for (const MetalBuffer &b : {s.input, s.sums, s.partials, s.counters, s.rotated, s.loraDown, s.loraRows})
            if (b) std::memset(b.contents(), 0, b.sizeBytes());
        };
        zeroLinear(dflashDecode.linearScratch);
        zeroLinear(dflashPrefill.linearScratch);
        auto *invPtr = static_cast<float *>(dflashInvFreq.contents());
        for (uint32_t dim = 0; dim < SPLASH_DRAFT_ROPE_PAIRS; ++dim)
          invPtr[dim] = std::pow(dflashLayout.rotaryTheta, -static_cast<float>(dim) / SPLASH_DRAFT_ROPE_PAIRS);
        for (const auto &lane : lanes) {
          std::memset(lane.draftRing->base().contents(), 0, lane.draftRing->base().sizeBytes());
          std::memset(lane.draftWindow->buffer().contents(), 0, lane.draftWindow->buffer().sizeBytes());
        }
      }
      for (uint32_t l = 0; l < numLanes; ++l) resetLane(l);
    });
    weightMem = std::make_unique<NemoWeightMemory>(storage, stepScratch.get(), expertStore);
    if (useAneDelta) startAne();
  }

  void initProxyHead() {
    if (!hasPredictor) return;
    proxyHead.activeRows = TEXT_PROXY_BASE_ROWS;
    auto *dvPtr = static_cast<uint32_t *>(proxyHead.dv2v.contents());
    std::fill_n(dvPtr, TEXT_PROXY_TOTAL_ROWS, UINT32_MAX);
    std::fill(proxyInSub.begin(), proxyInSub.end(), uint8_t{0});
    // The base: the head's first rows, or the draft list's. Marked, so the
    // context ring takes only tokens outside it.
    uint32_t baseCount = TEXT_PROXY_BASE_ROWS;
    if (draftList.empty()) {
      std::fill_n(proxyInSub.begin(), TEXT_PROXY_BASE_ROWS, uint8_t{1});
    } else {
      auto *pairs = static_cast<uint32_t *>(proxyPackPairs.contents());
      const auto &tokenRows = weights.output.tokenRows;
      baseCount = nemoDraftPairs(
          draftList, tokenRows ? static_cast<const uint32_t *>(tokenRows.contents()) : nullptr, pairs);
      for (uint32_t i = 0; i < baseCount; ++i) proxyInSub[pairs[2 * i + 1]] = 1u;
    }
    proxyCtxToks.fill(UINT32_MAX);
    proxyDirty.fill(0u);
    proxyDirtySlots.clear();
    proxyCtxCursor = 0;
    CommandGraph initGraph(8);
    text.packProxyRows(initGraph, weights.output, proxyHead, proxyPackPairs, baseCount, draftList.empty(), 0u);
    static_cast<void>(backend.submitCommandAsync(initGraph.command()).wait());  }

  void releaseKvHistory() {
    if (kvHistoryReleased) return;
    for (const auto &layer : history) {
      for (const MetalBuffer &buffer :
           {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales,
            layer.fineKeys, layer.fineValues}) {
        if (buffer) backend.releaseMemory(buffer);
      }
    }
    std::ranges::fill(finePages, UINT32_MAX);
    std::ranges::fill(fineSlots, 0u);
    kvHistoryReleased = true;
  }

  // Marks the pages of the running requests, those of the batch up to what the command appends.
  void markReadPages(std::span<const LaneSubmit> batch) {
    std::ranges::fill(readPages, uint8_t{0});
    for (const auto &item : batch) lanes[item.lane].running = false;
    for (const Lane &lane : lanes) {
      if (!lane.running) continue;
      const auto *table = static_cast<const uint32_t *>(lane.pages.contents());
      for (uint32_t i = 0; i * kv::kPageTokens < lane.used; ++i)
        readPages[table[i] & ((1u << SPARSE_PAGE_BITS) - 1u)] = 1;
    }
    for (const auto &item : batch) {
      Lane &lane = lanes[item.lane];
      lane.running = true;
      const uint32_t end = lane.used + static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      for (uint32_t i = 0; i * kv::kPageTokens < end; ++i) readPages[item.pages[i]] = 1;
    }
  }

  // Gives slots to the pages each lane of the batch starts; the pages that held them are INT4 alone from then on.
  // Before any page table of the batch is written, as one lane may take another's slots.
  void refinePages(std::span<const LaneSubmit> batch) {
    if (finePages.empty()) return;
    const uint64_t commandStart = pagesBegun;
    const auto *chosen = chosenKeys ? static_cast<const uint32_t *>(chosenKeys.contents()) : nullptr;
    markReadPages(batch);
    for (const auto &item : batch) {
      const uint32_t begin = lanes[item.lane].used;
      const uint32_t end = begin + static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      for (uint32_t i = (begin + kv::kPageTokens - 1) / kv::kPageTokens; i * kv::kPageTokens < end; ++i) {
        const uint32_t page = item.pages[i];
        if (fineSlots[page]) finePages[fineSlots[page] - 1] = UINT32_MAX;
        const uint32_t slot = nemoFineSlot(finePages, fineStarts, readPages, chosen,
                                           kvFormats.window / kv::kPageTokens, commandStart);
        if (finePages[slot] != UINT32_MAX) fineSlots[finePages[slot]] = 0;
        finePages[slot] = page;
        fineSlots[page] = slot + 1;
        fineStarts[slot] = pagesBegun++;
        if (chosenKeys) static_cast<uint32_t *>(chosenKeys.contents())[page] = 0;
      }
    }
  }

  void writePageTable(const Lane &lane, std::span<const uint32_t> pages) const {
    auto *table = static_cast<uint32_t *>(lane.pages.contents());
    for (size_t i = 0; i < pages.size(); ++i)
      table[i] = pages[i] | (fineSlots.empty() ? 0u : fineSlots[pages[i]] << SPARSE_PAGE_BITS);
  }

  void restoreKvHistory(const metal::AllocationAdmission &admit) {
    if (!kvHistoryReleased) return;
    std::vector<MetalBuffer> buffers;
    buffers.reserve(history.size() * 8u);
    for (const auto &layer : history) {
      for (const MetalBuffer &buffer :
           {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales,
            layer.fineKeys, layer.fineValues}) {
        if (buffer) buffers.push_back(buffer);
      }
    }
    backend.restoreMemory(buffers, admit, "the KV history");
    kvHistoryReleased = false;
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
    lane.running = false;
    lane.batchRowOffset = lane.batchRows = lane.verifyOffset = lane.verifyCount = lane.predSlot = 0;
    lane.lastStartPos = lane.pendingContextStart = lane.pendingContextRows = 0;
    lane.usedGpuArgmax = lane.hasLogits = lane.hasFiltered = lane.prevReadoutOnGpu = false;
    lane.pendingDraftCommit = lane.needsDraftRebuild = false;
  }

  void noteProxyTokens(std::span<const uint32_t> tokens) {
    if (!hasPredictor || tokens.empty()) return;
    if (tokens.size() > TEXT_PROXY_CTX_ROWS) tokens = tokens.last(TEXT_PROXY_CTX_ROWS);
    for (uint32_t tok : tokens) {
      // A kept head's proxy works in its rows; ~0 for a token without one.
      if (weights.output.tokenRows && tok < vocabulary)
        tok = static_cast<const uint32_t *>(weights.output.tokenRows.contents())[tok];
      if (tok >= vocabulary || proxyInSub[tok]) continue;
      const uint32_t slot = proxyCtxCursor;
      proxyCtxCursor = (proxyCtxCursor + 1u) % TEXT_PROXY_CTX_ROWS;
      const uint32_t prev = proxyCtxToks[slot];
      if (prev < vocabulary) proxyInSub[prev] = 0u;
      proxyCtxToks[slot] = tok;
      proxyInSub[tok] = 1u;
      const uint32_t dstRow = TEXT_PROXY_BASE_ROWS + slot;
      if (dstRow + 1u > proxyHead.activeRows) proxyHead.activeRows = dstRow + 1u;
      if (!proxyDirty[slot]) {
        proxyDirty[slot] = 1u;
        proxyDirtySlots.push_back(slot);
      }
    }
  }

  void flushProxyUpdates(CommandGraph &graph) {
    if (!hasPredictor || proxyDirtySlots.empty()) return;
    auto *pairs = static_cast<uint32_t *>(proxyPackPairs.contents());
    const uint32_t count = static_cast<uint32_t>(proxyDirtySlots.size());
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t slot = proxyDirtySlots[i];
      pairs[i * 2u + 0u] = TEXT_PROXY_BASE_ROWS + slot;
      pairs[i * 2u + 1u] = proxyCtxToks[slot];
      proxyDirty[slot] = 0u;
    }
    proxyDirtySlots.clear();
    text.packProxyRows(graph, weights.output, proxyHead, proxyPackPairs, count, false, 0u);
  }

  void encodePendingDraftContext(CommandGraph &graph, std::span<const uint32_t> laneIds) {
    if (!hasExternalDraft) return;
    for (const uint32_t laneIdx : laneIds) {
      auto &L = lanes[laneIdx];
      if (!L.needsDraftRebuild) continue;
      const uint32_t rows = std::min(L.used, ExecutionLimits::draftContextTokens);
      if (rows > 0) {
        const uint32_t startPos = L.used - rows;
        ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, rows,
                                       startPos, ExecutionLimits::prefillTokenBudget);
        dflash->addContextRebuild(graph, dflashPrefill, L.draftWindow->buffer(), L.draftRing->layers(), rows, startPos);
      }
      L.needsDraftRebuild = false;
    }
    uint32_t totalPending = 0;
    std::vector<DFlashPrefillSpan> spans;
    spans.reserve(laneIds.size());
    auto *dstHidden = static_cast<uint8_t *>(dflashPendingBuf.contents());
    auto *posPtr = static_cast<uint32_t *>(dflashContextPositions.contents());
    for (const uint32_t laneIdx : laneIds) {
      auto &L = lanes[laneIdx];
      if (!L.pendingContextRows) continue;
      const uint32_t count = L.pendingContextRows;
      std::memcpy(dstHidden + uint64_t{totalPending} * tapRowBytes, L.pendingContextHidden.contents(),
                  uint64_t{count} * tapRowBytes);
      for (uint32_t r = 0; r < count; ++r) posPtr[totalPending + r] = L.pendingContextStart + r;
      spans.push_back({totalPending, count, L.pendingContextStart, L.draftRing->layers(), L.draftWindow->buffer()});
      totalPending += count;
      L.pendingContextRows = 0;
    }
    if (totalPending > 0) {
      ops::RoPE::addTables(graph, {}, dflashContextPositions, {}, dflashInvFreq, {}, {}, dflashPrefill.ropeCos,
                           dflashPrefill.ropeSin, {.target_rows = 0, .draft_rows = totalPending, .target_scale = 1.0f},
                           ExecutionLimits::prefillTokenBudget);
      DFlashPrefillBuffers preBufs = dflashPrefill;
      preBufs.capturedTargetHidden = dflashPendingBuf;
      dflash->addContextPrefill(graph, preBufs, totalPending, spans, {});
    }
  }

  void flushPendingDraftContext(uint32_t laneIdx) {
    if (!hasExternalDraft) return;
    const auto &L = lanes[laneIdx];
    if (!L.pendingContextRows) return;
    CommandGraph graph(64);
    encodePendingDraftContext(graph, {&laneIdx, 1});
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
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

  void preparePipelines() {
    CommandGraph graph(1024);
    graph.prepareAlternates();

    text.embed(graph, targetIds, weights.embedding, 1u);
    const ops::WideWriter *sampleWriter = nullptr;
    const ops::TextMatrix *bf16Wide = nullptr;
    const ops::TextMatrix *bf16SmallOut = nullptr;
    const ops::TextMatrix *q8Wide = nullptr;
    const ops::TextMatrix *q8Unpack = nullptr;
    const ops::TextMatrix *gateDownMat = nullptr;
    const ops::TextMatrix *qHeadsMat = nullptr;
    const ops::TextMatrix *kvIndexKBf16 = nullptr;
    const ops::TextMatrix *kvIndexKQ8 = nullptr;
    const Delta *sampleDelta = nullptr;
    const ops::SparseWeights *sampleSparse = nullptr;
    const ops::LatentWeights *sampleRouted = nullptr;
    const FeedForward *sampleFfn = nullptr;

    std::function<void(const ops::TextMatrix &)> noteMatrix = [&](const ops::TextMatrix &m) {
      for (const ops::TextMatrix &part : m.parts) noteMatrix(part);
      if (!m.values || m.inputs != WIDE_WIDTH) return;
      if (m.isQ8()) {
        if (!q8Wide && m.outputs <= 7168u && m.outputs % 64u == 0u) q8Wide = &m;
        if (!q8Unpack && m.outputs <= 4096u && m.outputs % 128u == 0u && m.inputs % 128u == 0u) q8Unpack = &m;
      } else {
        if (!bf16Wide && m.outputs <= 7168u && m.outputs % 128u == 0u) bf16Wide = &m;
        if (!bf16SmallOut && m.outputs % 64u != 0u && m.outputs <= 7168u) bf16SmallOut = &m;
      }
    };
    auto noteSparse = [&](const ops::SparseWeights &s) {
      if (!sampleSparse) sampleSparse = &s;
      noteMatrix(s.q);
      noteMatrix(s.k);
      noteMatrix(s.v);
      noteMatrix(s.indexQ);
      noteMatrix(s.indexK);
      noteMatrix(s.heads);
      if (s.qHeads.values && !qHeadsMat) qHeadsMat = &s.qHeads;
      if (s.kvIndexK.values) {
        if (s.kvIndexK.isQ8() && !kvIndexKQ8) kvIndexKQ8 = &s.kvIndexK;
        if (!s.kvIndexK.isQ8() && !kvIndexKBf16) kvIndexKBf16 = &s.kvIndexK;
      }
    };
    auto noteRouted = [&](const ops::LatentWeights &r) {
      if (!sampleRouted || (r.int8 && r.int8->corrections)) sampleRouted = &r;
      noteMatrix(r.gate);
      noteMatrix(r.down);
      if (r.gateDown.values && !gateDownMat) gateDownMat = &r.gateDown;
    };

    for (const auto &layer : weights.layers) {
      if (layer.mixer) {
        if (!sampleWriter) sampleWriter = &layer.mixer->writer;
        if (const auto *d = std::get_if<Delta>(&layer.mixer->attention)) {
          if (!sampleDelta) sampleDelta = d;
          noteMatrix(d->input);
        } else {
          noteSparse(std::get<ops::SparseWeights>(layer.mixer->attention));
        }
      }
      if (layer.ffn) {
        if (!sampleFfn) sampleFfn = &*layer.ffn;
        noteMatrix(layer.ffn->up);
        if (layer.ffn->shortcut) noteRouted(layer.ffn->shortcut->weights);
      }
    }
    if (hasPredictor) {
      noteSparse(weights.predictor.attention);
      noteMatrix(weights.predictor.up);
      noteRouted(weights.predictor.routed);
    }

    // Wide HyperConnection read/write kernels.
    text.read(graph, weights.readout, text.input, 1u);
    text.readPair(graph, weights.readout, text.shortcut, weights.readout, text.input, 1u);
    if (sampleWriter) {
      text.write(graph, *sampleWriter, 1u);
      text.writeRead(graph, *sampleWriter, weights.readout, text.input, 1u);
      text.writeReadPair(graph, *sampleWriter, weights.readout, text.shortcut, weights.readout, text.input, 1u);
    }

    // Projection row classes across BF16 and Q8 matrices present in the checkpoint.
    const uint32_t maxSmallRows = std::min(capacity, 8u);
    auto prepareProjectMatrix = [&](const ops::TextMatrix &m, bool tryUnpack) {
      for (uint32_t r = 1; r <= maxSmallRows; ++r) {
        text.project(graph, m, text.input, text.delta.packed, r, false, ops::TextEpilogue::None);
        text.project(graph, m, text.input, text.delta.packed, r, false, ops::TextEpilogue::Relu2);
        text.project(graph, m, text.input, text.delta.packed, r, false, ops::TextEpilogue::Add);
        text.project(graph, m, text.input, text.delta.packed, r, true, ops::TextEpilogue::None);
      }
      if (capacity >= 9u) {
        text.project(graph, m, text.input, text.delta.packed, 9u, false);
        text.project(graph, m, text.input, text.delta.packed, 9u, true);
        if (m.isQ8()) {
          auto unpadded = backend.view(text.input, 0, uint64_t{9u} * m.inputs * 2u);
          text.project(graph, m, unpadded, text.delta.packed, 9u, false);
        }
      }
      if (capacity >= 16u) {
        text.project(graph, m, text.input, text.delta.packed, 16u, false);
        text.project(graph, m, text.input, text.delta.packed, 16u, true);
      }
      if (capacity >= 32u) text.project(graph, m, text.input, text.delta.packed, 32u, false);
      if (m.isQ8() && capacity >= 64u) text.project(graph, m, text.input, text.delta.packed, 64u, false);
      if (tryUnpack && capacity >= 2048u) text.project(graph, m, text.input, text.delta.packed, 2048u, false);
    };
    if (bf16Wide) prepareProjectMatrix(*bf16Wide, false);
    if (bf16SmallOut && capacity >= 9u) text.project(graph, *bf16SmallOut, text.input, text.delta.packed, 9u, false);
    if (bf16SmallOut && capacity >= 16u) text.project(graph, *bf16SmallOut, text.input, text.delta.packed, 16u, false);
    if (q8Wide) prepareProjectMatrix(*q8Wide, q8Unpack == q8Wide);
    if (q8Unpack && q8Unpack != q8Wide && capacity >= 2048u)
      text.project(graph, *q8Unpack, text.input, text.delta.packed, 2048u, false);
    text.project(graph, weights.output, batchReadout, batchLogits, 1u, true);

    for (uint32_t r = 1; r <= maxSmallRows; ++r) {
      if (gateDownMat)
        text.projectSplitF32Bf16(graph, *gateDownMat, text.shortcut, text.delta.packed, text.input,
                                 sampleRouted->gate.outputs, sampleRouted->down.outputs, r);
      if (qHeadsMat)
        text.projectSplit2(graph, *qHeadsMat, text.input, text.delta.packed, text.update, sampleSparse->q.outputs,
                           sampleSparse->heads.outputs, r);
      if (kvIndexKBf16)
        text.projectSplit3(graph, *kvIndexKBf16, text.input, text.update, text.shortcut, text.prediction,
                           sampleSparse->k.outputs, sampleSparse->v.outputs, sampleSparse->indexK.outputs, r);
      if (kvIndexKQ8)
        text.projectSplit3(graph, *kvIndexKQ8, text.input, text.update, text.shortcut, text.prediction,
                           sampleSparse->k.outputs, sampleSparse->v.outputs, sampleSparse->indexK.outputs, r);
    }
    if (sampleFfn && capacity >= 9u) text.dense(graph, sampleFfn->up, sampleFfn->down, 9u);

    // DeltaProduct single-lane (decode + prefill) and batched multi-lane kernels.
    if (sampleDelta && !lanes[0].states.empty()) {
      ops::DeltaProduct::add(graph, sampleDelta->weights, lanes[0].states[0], sliceDelta(0, 1u), 1u, false);
      if (capacity >= 17u)
        ops::DeltaProduct::add(graph, sampleDelta->weights, lanes[0].states[0], sliceDelta(0, 17u), 17u, false);
      if (numLanes > 1u && capacity >= 2u) {
        std::array<ops::DeltaBatchLane, 2> deltaLanes{
            ops::DeltaBatchLane{&lanes[0].states[0], 0u, 1u, false},
            ops::DeltaBatchLane{&lanes[1].states[0], 1u, 1u, false},
        };
        ops::DeltaProduct::addBatch(graph, sampleDelta->weights, deltaLanes, sliceDelta(0, 2u), 2u);
      }
    }

    // Routed MoE kernels (skip addLoad so warmup performs zero SSD I/O).
    if (sampleRouted) {
      for (const uint32_t r : {1u, 2u, 17u, 128u}) {
        if (r > capacity) break;
        text.routedPrepare(graph, *sampleRouted, r, true);
        text.routedExecute(graph, *sampleRouted, r, true);
      }
    }

    // Sparse attention and SparseSelect (dense, split MQA, unsharded & sharded top-k, batched).
    if (sampleSparse && !history.empty()) {
      auto prepAttn = [&](uint32_t pos, uint32_t rows) {
        if (rows <= capacity && uint64_t{pos} + rows <= context)
          text.attention(graph, *sampleSparse, history[0], pos, rows, ops::SparsePass::Target);
      };
      prepAttn(0u, 1u);
      prepAttn(SPARSE_MQA_SPLIT_KEYS, 1u);
      prepAttn(SPARSE_KEYS, 1u);
      prepAttn(SPARSE_KEYS, 2u);
      prepAttn(SPARSE_KEYS, 16u);
      prepAttn(8192u, 1u);
      // Compile the batch variants even on a single-lane INT8 startup.
      // This graph is never submitted, so both lanes can name one page table.
      if (capacity >= 2u && (numLanes > 1u || text.int8Activations())) {
        auto prepAttnBatch = [&](uint32_t pos) {
          if (uint64_t{pos} + 1u > context) return;
          const std::array<ops::AttentionLane, 2> two{
              ops::AttentionLane{0u, 1u, pos, lanes[0].pages},
              ops::AttentionLane{1u, 1u, pos, lanes[numLanes > 1u ? 1u : 0u].pages},
          };
          text.attention(graph, *sampleSparse, history[0], two, ops::SparsePass::Target);
        };
        prepAttnBatch(0u);
        prepAttnBatch(SPARSE_KEYS);
        prepAttnBatch(8192u);
      }
    }

    // Head argmax, logits argmax/filter, row copy, and row gather.
    ops::RowCopy::add(graph, text.input, {0u, WIDE_WIDTH, 0u}, batchReadout, {0u, WIDE_WIDTH, 0u}, 1u, WIDE_WIDTH);
    text.gatherRows(graph, batchReadout, gatherIndices, draftHidden, 1u);
    if (!weights.output.trunkFormat)
      text.projectArgmax(graph, weights.output, batchReadout, batchGreedyIds, 1u, TEXT_ALLOW_ALL);
    text.logitsArgmax(graph, batchLogits, verifyRowMasks, batchGreedyIds, 1u, vocabulary);
    text.filterLogits(graph, batchLogits, filterRowParams, filterSummaries, filterTgSums, filterCandidates, 1u,
                      vocabulary);

    // Built-in MTP predictor and 2-bit proxy draft head.
    if (hasPredictor) {
      text.packVerifyIds(graph, anchorIds, draftIds, packVerifyMeta, targetIds, 1u);
      text.packMtpCacheRows(graph, targetIds, batchReadout, prevReadouts, packCacheMeta, mtpCacheTokens, mtpCacheHidden,
                            1u, 1u);
      text.packProxyRows(graph, weights.output, proxyHead, proxyPackPairs, 1u, false, 0u);
      text.proposeProxy(graph, weights.output, proxyHead, text.prediction, draftRowParams, draftIds, proxySampleDist,
                        1u);
      const ops::AttentionLane predLane{0u, 1u, 0u, lanes[0].pages};
      text.predict(graph, weights.predictor, history.back(), mtpCacheTokens, weights.embedding, mtpCacheHidden,
                   {&predLane, 1}, true);
    }

    // External DFlash2 draft kernels (context prefill/rebuild + decode for 1..numLanes).
    if (hasExternalDraft) {
      ops::RowCopy::add(graph, text.input, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf, {0u, tapCols, 0u}, 1u, WIDE_WIDTH);
      text.packDFlashVerifyIds(graph, dflashSelector.treeTokens, dflashSelector.treeSizes, packVerifyMeta, targetIds, 1u);
      ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, 1u, 0u,
                                     ExecutionLimits::prefillTokenBudget);
      ops::RoPE::addTables(graph, {}, dflashDraftPositions, {}, dflashInvFreq, {}, {}, dflashDecode.ropeCos,
                           dflashDecode.ropeSin,
                           {.target_rows = 0, .draft_rows = SPLASH_TARGET_VERIFY_ROWS, .target_scale = 1.0f},
                           numLanes * SPLASH_TARGET_VERIFY_ROWS);
      if (weights.embedding.isQ8() || weights.embedding.isRows()) {
        text.embedRows(graph, dflashInputTokens, weights.embedding, dflashDecode.hidden[0], dflash->blockRows(1u));
      } else {
        ops::Embedding::add(graph, dflashInputTokens,
                            ops::EmbeddingWeights(vocabulary, WIDE_WIDTH, {weights.embedding.values, GGUF_FMT_BF16}),
                            dflashDecode.hidden[0], dflash->blockRows(1u));
      }
      for (uint32_t P = 1u; P <= numLanes; ++P) {
        const uint32_t qRows = dflash->blockRows(P);
        std::vector<MetalBuffer> ringKeys(P), ringValues(P);
        for (uint32_t layer = 0; layer < dflashLayout.layers; ++layer) {
          for (uint32_t p = 0; p < P; ++p) {
            ringKeys[p] = lanes[p].draftRing->layers()[layer].keys;
            ringValues[p] = lanes[p].draftRing->layers()[layer].values;
          }
          dflashDecode.rings[layer] = ops::laneTable({ringKeys, ringValues});
        }
        std::array<uint32_t, maximumLanes> cacheLengths{};
        std::array<std::span<const uint32_t>, maximumLanes> emptyTokens{};
        std::array<ops::DraftTreeLane, maximumLanes> trees{};
        for (uint32_t p = 0; p < P; ++p) {
          cacheLengths[p] = 1u;
          trees[p] = {.anchor = 0u,
                      .depth = 1u,
                      .chain = 0u,
                      .children = 1u,
                      .calibration = {},
                      .temperature = 0.0f,
                      .noise = 0u};
        }
        dflash->addMaskRows(graph, dflashDecode.hidden[0], P);
        ops::DraftAttention::writeLengths(dflashLengths, {cacheLengths.data(), P},
                                          dflashPlans->draftAttention(dflashLayout.attentionShape(qRows), P));
        dflash->addLayers(graph, dflashDecode, P, dflashLengths);
        const DFlashDraftStep dStep = dflash->step({emptyTokens.data(), P}, {trees.data(), P});
        dflash->addHead(graph, dflashDecode, dStep);
        dflash->addSelection(graph, dflashSelector, dStep);
      }
      const uint32_t prefillMax =
          std::min({capacity, ExecutionLimits::draftContextTokens, ExecutionLimits::prefillTokenBudget});
      for (const uint32_t rows : dflashPrefillWarmupRows(backend.capabilities(), prefillMax)) {
        DFlashPrefillBuffers preBufs = dflashPrefill;
        preBufs.capturedTargetHidden = capturedHiddenBuf;
        const DFlashPrefillSpan span{0u, rows, 0u, lanes[0].draftRing->layers(), lanes[0].draftWindow->buffer()};
        dflash->addContextPrefill(graph, preBufs, rows, {&span, 1}, {});
        if (rows == prefillMax)
          dflash->addContextRebuild(graph, dflashPrefill, lanes[0].draftWindow->buffer(),
                                    lanes[0].draftRing->layers(), rows, 0u);
      }
    }

    // Pixtral vision encoder and residual injection.
    if (encoder) {
      ops::Pixtral::inject(graph, batchReadout, text.streams, 0u, 1u);
      encoder->encode(graph, {2u, 2u}, text.input, batchReadout);
    }

    if (aneDelta) aneDelta->prepare(graph);
    backend.preparePipelines(graph.dispatches());
    if (expertStore) {
      // Trigger MetalBackend's awake host-step spin check (host_step_wait)
      // before serving begins so the first streamed request compiles zero
      // pipelines. Uses one 1-row scratch embed with a no-op awake host step.
      static_cast<uint32_t *>(targetIds.contents())[0] = 0;
      metal::CommandGraph awakeGraph(2);
      text.embed(awakeGraph, targetIds, weights.embedding, 1u);
      metal::EventStep step;
      step.before = 0;
      step.kind = metal::EventStep::Kind::Host;
      step.gpu = metal::HostStepGpu::Awake;
      step.work = [] {};
      (void)backend.submitCommandAsync(metal::Command{awakeGraph.dispatches(), {&step, 1}}).wait();
    }
  }

  metal::CommandTicket forwardPrefillGroup(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                           uint32_t totalRows) {
    struct StreamsGuard {
      MetalBuffer &slot;
      const MetalBuffer &base;
      ~StreamsGuard() { slot = base; }
    } restoreStreams{text.streams, chunkStreams[0]};

    struct ChunkPart {
      size_t batchIndex = 0;
      uint32_t lane = 0;
      uint32_t rowOffset = 0;
      uint32_t rows = 0;
      uint32_t startPos = 0;
      bool isLaneLast = false;
      uint32_t capSkip = 0;
      uint32_t capRows = 0;
      uint32_t capDstRow = 0;
    };
    struct ChunkPlan {
      uint32_t rows = 0;
      std::vector<ChunkPart> parts;
      std::vector<ops::AttentionLane> targetLanes;
      MetalBuffer targetIdView;
    };

    std::array<uint32_t, maximumLanes> laneCapBase{};
    std::array<uint32_t, maximumLanes> laneCapStartPos{};
    std::array<uint32_t, maximumLanes> laneCapNeed{};
    uint32_t nextCapRow = 0;
    uint32_t runningOffset = 0;
    refinePages(batch);
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size());
      const auto usedPages = item.pages.first((L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens);
      writePageTable(L, usedPages);
      L.batchRowOffset = runningOffset;
      L.batchRows = rows;
      L.lastStartPos = L.used;
      L.pendingDraftCommit = false;
      L.pending = 0;
      L.verifyCount = item.last ? 1u : 0u;
      L.verifyOffset = 0;
      L.usedGpuArgmax = false;
      L.hasLogits = false;
      L.hasFiltered = false;
      L.prevReadoutOnGpu = true;
      L.predSlot = 0;
      noteProxyTokens(item.tokens);
      if (hasExternalDraft) {
        const uint32_t need = std::min(rows, ExecutionLimits::draftContextTokens);
        laneCapBase[item.lane] = nextCapRow;
        laneCapStartPos[item.lane] = L.used + (rows - need);
        laneCapNeed[item.lane] = need;
        nextCapRow += need;
      }
      runningOffset += rows;
    }

    std::vector<ChunkPlan> chunks;
    chunks.reserve(prefillChunks);
    auto *targetIdBase = static_cast<uint32_t *>(targetIds.contents());
    for (size_t b = 0; b < batch.size(); ++b) {
      const auto &item = batch[b];
      const auto &L = lanes[item.lane];
      uint32_t consumed = 0;
      const uint32_t laneTotal = static_cast<uint32_t>(item.tokens.size());
      while (consumed < laneTotal) {
        if (chunks.empty() || chunks.back().rows == capacity) chunks.emplace_back();
        auto &ch = chunks.back();
        const uint32_t cIdx = static_cast<uint32_t>(chunks.size() - 1u);
        const uint32_t take = std::min(capacity - ch.rows, laneTotal - consumed);
        const uint32_t startPos = L.used + consumed;
        const uint32_t endPos = startPos + take;
        std::memcpy(targetIdBase + uint64_t{cIdx} * capacity + ch.rows, item.tokens.data() + consumed,
                    uint64_t{take} * 4u);
        ChunkPart part{};
        part.batchIndex = b;
        part.lane = item.lane;
        part.rowOffset = ch.rows;
        part.rows = take;
        part.startPos = startPos;
        part.isLaneLast = (consumed + take == laneTotal);
        if (hasExternalDraft && laneCapNeed[item.lane] > 0) {
          const uint32_t capBegin = laneCapStartPos[item.lane];
          const uint32_t capEnd = capBegin + laneCapNeed[item.lane];
          const uint32_t ovBegin = std::max(startPos, capBegin);
          const uint32_t ovEnd = std::min(endPos, capEnd);
          if (ovBegin < ovEnd) {
            part.capSkip = ovBegin - startPos;
            part.capRows = ovEnd - ovBegin;
            part.capDstRow = laneCapBase[item.lane] + (ovBegin - capBegin);
          }
        }
        ch.targetLanes.push_back({ch.rows, take, startPos, L.pages});
        ch.parts.push_back(part);
        ch.rows += take;
        consumed += take;
      }
    }
    for (size_t c = 0; c < chunks.size(); ++c) {
      chunks[c].targetIdView =
          backend.view(targetIds, uint64_t{c} * capacity * 4u, uint64_t{chunks[c].rows} * 4u);
    }

    CommandGraph graph(4096);
    if (aneDelta) aneDelta->start();
    if (hasExternalDraft) {
      std::array<uint32_t, maximumLanes> batchLanes{};
      for (size_t b = 0; b < batch.size(); ++b) batchLanes[b] = batch[b].lane;
      encodePendingDraftContext(graph, {batchLanes.data(), batch.size()});
    }

    // 1. Embed each chunk into its own FP32 wide-residual stream buffer.
    for (size_t c = 0; c < chunks.size(); ++c) {
      const auto &chunk = chunks[c];
      text.streams = chunkStreams[c];
      text.embed(graph, chunk.targetIdView, weights.embedding, chunk.rows);
      for (const auto &part : chunk.parts) {
        const auto &L = lanes[part.lane];
        for (const auto &image : L.images) {
          const auto begin = std::max(part.startPos, image.offset);
          const auto end = std::min(part.startPos + part.rows, image.offset + image.count);
          if (begin >= end) continue;
          auto imgView = backend.view(image.embeddings, uint64_t{begin - image.offset} * rowBytes,
                                      uint64_t{end - begin} * rowBytes);
          ops::Pixtral::inject(graph, imgView, text.streams, part.rowOffset + (begin - part.startPos), end - begin);
        }
      }
    }

    // 2. Layer-major forward pass: every chunk visits layer L while layer L's
    // routed experts stay resident in RAM and layer L+1 prefetches ahead.
    size_t stateIndex = 0, historyIndex = 0;
    for (size_t layerIdx = 0; layerIdx < weights.layers.size(); ++layerIdx) {
      const auto &layer = weights.layers[layerIdx];
      const size_t layerStateIndex = stateIndex;
      const size_t layerHistoryIndex = historyIndex;
      const bool hasDelta = layer.mixer && std::holds_alternative<Delta>(layer.mixer->attention);
      const bool hasSparse = layer.mixer && !hasDelta;

      for (size_t c = 0; c < chunks.size(); ++c) {
        const auto &chunk = chunks[c];
        text.streams = chunkStreams[c];
        const ops::WideWriter *pendingWriter = nullptr;
        bool inputReady = false;
        auto emitRead = [&](const ops::WideReader &r, const MetalBuffer &out) {
          if (pendingWriter) {
            text.writeRead(graph, *pendingWriter, r, out, chunk.rows);
            pendingWriter = nullptr;
          } else {
            text.read(graph, r, out, chunk.rows);
          }
        };
        auto emitReadPair = [&](const ops::WideReader &ra, const MetalBuffer &outA, const ops::WideReader &rb,
                                const MetalBuffer &outB) {
          if (pendingWriter) {
            text.writeReadPair(graph, *pendingWriter, ra, outA, rb, outB, chunk.rows);
            pendingWriter = nullptr;
          } else {
            text.readPair(graph, ra, outA, rb, outB, chunk.rows);
          }
        };
        auto runMixer = [&](const Mixer &m) {
          if (const auto *d = std::get_if<Delta>(&m.attention)) {
            if (!aneProjected) text.project(graph, d->input, text.input, text.delta.packed, chunk.rows);
            const bool canBatchDelta =
                chunk.parts.size() > 1 &&
                std::ranges::all_of(chunk.parts, [](const ChunkPart &p) { return p.rows <= 8; });
            if (canBatchDelta) {
              std::array<ops::DeltaBatchLane, 8> deltaLanes{};
              for (size_t i = 0; i < chunk.parts.size(); ++i) {
                auto &L = lanes[chunk.parts[i].lane];
                deltaLanes[i] = {&L.states.at(layerStateIndex), chunk.parts[i].rowOffset, chunk.parts[i].rows, false};
              }
              ops::DeltaProduct::addBatch(graph, d->weights, {deltaLanes.data(), chunk.parts.size()},
                                          sliceDelta(0, chunk.rows), chunk.rows);
            } else {
              for (const auto &part : chunk.parts) {
                auto &L = lanes[part.lane];
                const auto laneDelta = sliceDelta(part.rowOffset, part.rows);
                ops::DeltaProduct::add(graph, d->weights, L.states.at(layerStateIndex), laneDelta, part.rows, false);
              }
            }
            text.project(graph, d->output, text.delta.output, text.update, chunk.rows);
          } else {
            text.attention(graph, std::get<ops::SparseWeights>(m.attention), history.at(layerHistoryIndex),
                           chunk.targetLanes, ops::SparsePass::Target);
          }
          pendingWriter = &m.writer;
        };

        if (layer.ffn && layer.ffn->shortcut) {
          if (layer.mixer) {
            emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.mixer->reader, text.input);
            inputReady = true;
          } else {
            emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.ffn->reader, text.input);
            inputReady = true;
          }
        }
        if (hasExternalDraft) {
          for (uint32_t slot = 0; slot < 4; ++slot) {
            if (layerIdx == interiorTapPackedIndices[slot]) {
              if (!inputReady) {
                emitRead(layer.mixer ? layer.mixer->reader : layer.ffn->reader, text.input);
                inputReady = true;
              }
              for (const auto &part : chunk.parts) {
                if (!part.capRows) continue;
                ops::RowCopy::add(graph, text.input, {part.rowOffset + part.capSkip, WIDE_WIDTH, 0u},
                                  capturedHiddenBuf, {part.capDstRow, tapCols, slot * WIDE_WIDTH}, part.capRows,
                                  WIDE_WIDTH);
              }
              break;
            }
          }
        }
        // The last layer's FFN feeds the readout alone. A chunk that ends no prompt samples from no row, so it
        // goes without; the predictor caches its rows from the state before that FFN, which changes drafts only.
        const bool unread = !hasExternalDraft && layerIdx + 1 == weights.layers.size() && layer.ffn &&
                            !layer.ffn->shortcut && std::ranges::none_of(chunk.parts, [&](const ChunkPart &p) {
                              return p.isLaneLast && batch[p.batchIndex].last;
                            });
        if (unread) {
          if (layer.mixer) {
            if (!inputReady) emitRead(layer.mixer->reader, text.input);
            runMixer(*layer.mixer);
          }
        } else if (const uint32_t ordinal = aneLayer(layerIdx, chunk.rows); ordinal != UINT32_MAX) {
          const auto &ffn = *layer.ffn;
          encodeAne(graph, ordinal, ffn.shortcut->weights, chunk.rows, c > 0, totalRows, [&] {
            runMixer(*layer.mixer);
            emitRead(ffn.reader, text.input);
            text.dense(graph, ffn.up, ffn.down, chunk.rows);
          });
          pendingWriter = &ffn.writer;
        } else if (layer.ffn && layer.ffn->shortcut && layer.ffn->shortcut->weights.stream) {
          const auto &ffn = *layer.ffn;
          const auto &rw = ffn.shortcut->weights;
          text.routedPrepare(graph, rw, chunk.rows);
          rw.stream->addLoad(
              graph, rw.streamLayer, chunk.rows, true, text.routesBuffer(), text.tileDescsBuffer(),
              [&] {
                if (layer.mixer) {
                  const auto &m = *layer.mixer;
                  if (!inputReady) emitRead(m.reader, text.input);
                  inputReady = false;
                  runMixer(m);
                }
                if (!inputReady) emitRead(ffn.reader, text.input);
                text.dense(graph, ffn.up, ffn.down, chunk.rows);
              },
              c > 0, totalRows);
          text.routedExecute(graph, rw, chunk.rows);
          pendingWriter = &ffn.writer;
        } else {
          if (layer.mixer) {
            const auto &m = *layer.mixer;
            if (!inputReady) emitRead(m.reader, text.input);
            inputReady = false;
            runMixer(m);
          }
          if (layer.ffn) {
            const auto &ffn = *layer.ffn;
            if (!inputReady) emitRead(ffn.reader, text.input);
            text.dense(graph, ffn.up, ffn.down, chunk.rows);
            if (ffn.shortcut) text.routed(graph, ffn.shortcut->weights, chunk.rows, true);
            pendingWriter = &ffn.writer;
          }
        }
        if (pendingWriter) {
          text.write(graph, *pendingWriter, chunk.rows);
          pendingWriter = nullptr;
        }
      }

      if (hasDelta) ++stateIndex;
      if (hasSparse) ++historyIndex;
    }

    // 3. Readout per chunk + MTP cache fill + prevReadouts & final head rows.
    bool anyReadout = hasExternalDraft;
    uint32_t totalVerifyRows = 0;
    bool allLastGpuArgmax = true;
    bool anyGpuArgmax = false;
    bool anyGpuFilter = false;
    bool sameAllowMask = true;
    uint32_t commonAllowMask = 0;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      if (item.last || L.predict) anyReadout = true;
      if (!item.last) continue;
      L.verifyOffset = totalVerifyRows;
      totalVerifyRows += L.verifyCount;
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
      for (size_t c = 0; c < chunks.size(); ++c) {
        const auto &chunk = chunks[c];
        text.streams = chunkStreams[c];
        text.read(graph, weights.readout, batchReadout, chunk.rows);
        if (hasExternalDraft) {
          for (const auto &part : chunk.parts) {
            if (!part.capRows) continue;
            ops::RowCopy::add(graph, batchReadout, {part.rowOffset + part.capSkip, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                              {part.capDstRow, tapCols, 4u * WIDE_WIDTH}, part.capRows, WIDE_WIDTH);
          }
        } else {
          std::vector<ops::AttentionLane> cacheLanes;
          cacheLanes.reserve(chunk.parts.size());
          auto *cacheMetaPtr = static_cast<uint32_t *>(packCacheMeta.contents()) + c * numLanes * 4u;
          uint32_t cacheDstOff = 0;
          uint32_t maxCacheCount = 0;
          for (const auto &part : chunk.parts) {
            const auto &L = lanes[part.lane];
            const uint32_t skip = part.startPos ? 0u : 1u;
            if (!L.predict || part.rows <= skip) continue;
            const uint32_t count = part.rows - skip;
            const uint32_t idx = static_cast<uint32_t>(cacheLanes.size());
            cacheMetaPtr[idx * 4u + 0u] = cacheDstOff;
            cacheMetaPtr[idx * 4u + 1u] = part.rowOffset;
            cacheMetaPtr[idx * 4u + 2u] = count;
            cacheMetaPtr[idx * 4u + 3u] = (skip << 31) | part.lane;
            cacheLanes.push_back({cacheDstOff, count, part.startPos + skip - 1u, L.pages});
            cacheDstOff += count;
            maxCacheCount = std::max(maxCacheCount, count);
          }
          if (!cacheLanes.empty()) {
            auto metaView = backend.view(packCacheMeta, uint64_t{c} * numLanes * 16u, uint64_t{numLanes} * 16u);
            text.packMtpCacheRows(graph, chunk.targetIdView, batchReadout, prevReadouts, metaView, mtpCacheTokens,
                                  mtpCacheHidden, maxCacheCount, static_cast<uint32_t>(cacheLanes.size()));
            text.predict(graph, weights.predictor, history.back(), mtpCacheTokens, weights.embedding, mtpCacheHidden,
                         cacheLanes, true);
          }
        }
        for (const auto &part : chunk.parts) {
          const auto &item = batch[part.batchIndex];
          const auto &L = lanes[part.lane];
          const uint32_t lastRow = part.rowOffset + part.rows - 1u;
          if (L.predict || part.isLaneLast) {
            ops::RowCopy::add(graph, batchReadout, {lastRow, WIDE_WIDTH, 0u}, prevReadouts,
                              {part.lane, WIDE_WIDTH, 0u}, 1u, WIDE_WIDTH);
          }
          if (part.isLaneLast && item.last) {
            ops::RowCopy::add(graph, batchReadout, {lastRow, WIDE_WIDTH, 0u}, draftHidden,
                              {L.verifyOffset, WIDE_WIDTH, 0u}, 1u, WIDE_WIDTH);
          }
        }
      }
    }

    // Restore base stream buffer before LM head scratch ops (projectArgmax/logitsArgmax/filterLogits).
    text.streams = chunkStreams[0];

    if (totalVerifyRows > 0) {
      const MetalBuffer &headIn = draftHidden;
      if (allLastGpuArgmax && totalVerifyRows <= 8 && (headScreen || !weights.output.trunkFormat)) {
        if (sameAllowMask && !headScreen) {
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, commonAllowMask);
        } else {
          std::array<uint32_t, 8> masks{};
          for (const auto &item : batch) {
            if (!item.last) continue;
            const auto &L = lanes[item.lane];
            for (uint32_t r = 0; r < L.verifyCount; ++r) masks[L.verifyOffset + r] = item.options.allowMask;
          }
          if (headScreen) screenArgmax(graph, headIn, totalVerifyRows, masks);
          else text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, 0u, masks);
        }
        for (const auto &item : batch)
          if (item.last) lanes[item.lane].usedGpuArgmax = true;
      } else {
        projectHead(graph, headIn, totalVerifyRows, batch);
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
        if (anyGpuArgmax || allLastGpuArgmax)
          text.logitsArgmax(graph, batchLogits, verifyRowMasks, batchGreedyIds, totalVerifyRows, vocabulary);
        if (anyGpuFilter)
          text.filterLogits(graph, batchLogits, filterRowParams, filterSummaries, filterTgSums, filterCandidates,
                            totalVerifyRows, vocabulary);
      }
    }

    if (hasExternalDraft) {
      for (const auto &item : batch) {
        const auto &L = lanes[item.lane];
        const uint32_t need = laneCapNeed[item.lane];
        if (!need) continue;
        const uint32_t startPos = laneCapStartPos[item.lane];
        const uint64_t srcOffset = uint64_t{laneCapBase[item.lane]} * tapRowBytes;
        ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, need,
                                       startPos, ExecutionLimits::prefillTokenBudget);
        DFlashPrefillBuffers preBufs = dflashPrefill;
        preBufs.capturedTargetHidden =
            backend.view(capturedHiddenBuf, srcOffset, capturedHiddenBuf.sizeBytes() - srcOffset);
        const DFlashPrefillSpan span{0u, need, startPos, L.draftRing->layers(), L.draftWindow->buffer()};
        dflash->addContextPrefill(graph, preBufs, need, {&span, 1}, {});
      }
    }

    auto ticket = submit(graph, std::move(completion));
    for (const auto &item : batch) lanes[item.lane].used += lanes[item.lane].batchRows;
    return ticket;
  }

  metal::CommandTicket forwardBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                    Phase phase) {
    if (batch.empty() || batch.size() > numLanes) throw std::invalid_argument("invalid NemoChonk batch size");
    const bool allowPrefillGroup =
        phase == Phase::Prefill && prefillChunks > 1u &&
        std::ranges::all_of(batch, [](const LaneSubmit &it) { return !it.proposals && !it.externalProposals; });
    const uint32_t maxBatchRows = allowPrefillGroup ? (capacity * prefillChunks) : capacity;
    uint32_t totalRows = 0;
    uint32_t seenMask = 0;
    for (const auto &item : batch) {
      if (item.lane >= numLanes || (seenMask & (1u << item.lane)))
        throw std::invalid_argument("invalid or duplicate NemoChonk lane");
      seenMask |= 1u << item.lane;
      const auto &L = lanes[item.lane];
      const uint32_t maxPropLimit = hasExternalDraft ? SPLASH_DRAFT_PROPOSAL_TOKENS : predictionDepth;
      const bool canPropose = hasExternalDraft || (hasPredictor && L.predict);
      if (L.pending || item.proposals > maxPropLimit || item.externalProposals > maxExternalProposals ||
          (item.proposals && item.externalProposals) ||
          (item.proposals && (!canPropose || !L.used || !item.last || item.tokens.size() != 1)) ||
          (item.externalProposals && (!L.used || !item.last || item.tokens.size() != 1 + item.externalProposals)))
        throw std::invalid_argument("invalid prediction command");
      if (item.tokens.size() > maxBatchRows - totalRows || item.proposals > maxBatchRows - totalRows - item.tokens.size())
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

    if (allowPrefillGroup && totalRows > capacity)
      return forwardPrefillGroup(batch, std::move(completion), totalRows);

    // Reject the whole batch before writing IDs or leaving any lane pending.
    auto *targetIdPtr = static_cast<uint32_t *>(targetIds.contents());
    totalRows = 0;
    refinePages(batch);
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const auto usedPages = item.pages.first((L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens);
      writePageTable(L, usedPages);
      std::memcpy(targetIdPtr + totalRows, item.tokens.data(), item.tokens.size_bytes());
      L.batchRowOffset = totalRows;
      L.batchRows = rows;
      L.lastStartPos = L.used;
      L.pendingDraftCommit = hasExternalDraft && phase == Phase::Decode;
      const uint32_t pendingProps = item.proposals ? item.proposals : item.externalProposals;
      L.pending = pendingProps;
      L.verifyCount = item.last ? (pendingProps + 1) : 0;
      L.verifyOffset = 0;
      L.usedGpuArgmax = false;
      L.hasLogits = false;
      L.hasFiltered = false;
      L.prevReadoutOnGpu = false;
      L.predSlot = 0;
      noteProxyTokens(item.tokens);
      totalRows += rows;
    }

    CommandGraph graph(1024);

    if (hasExternalDraft) {
      std::array<uint32_t, maximumLanes> batchLanes{};
      for (size_t b = 0; b < batch.size(); ++b) batchLanes[b] = batch[b].lane;
      encodePendingDraftContext(graph, {batchLanes.data(), batch.size()});
    }

    // 1. Batched draft phase across all lanes requesting proposals.
    std::vector<size_t> predOrder;
    predOrder.reserve(batch.size());
    for (size_t b = 0; b < batch.size(); ++b)
      if (batch[b].proposals > 0) predOrder.push_back(b);
    if (!predOrder.empty() && hasExternalDraft) {
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t qRows = dflash->blockRows(P);
      dflashLastLanes = P;
      dflashLastPositions = qRows - 1u;
      auto *inTokPtr = static_cast<uint32_t *>(dflashInputTokens.contents());
      auto *posPtr = static_cast<uint32_t *>(dflashDraftPositions.contents());
      auto *verifyMetaPtr = static_cast<uint32_t *>(packVerifyMeta.contents());
      std::array<uint32_t, maximumLanes> cacheLengths{};
      std::array<ops::DraftTreeLane, maximumLanes> trees{};
      for (uint32_t p = 0; p < P; ++p) {
        const auto &item = batch[predOrder[p]];
        auto &L = lanes[item.lane];
        L.predSlot = p;
        L.dflashInvTemp = item.options.invTemperature;
        const uint32_t anchor = item.tokens[0];
        inTokPtr[p * qRows] = anchor;
        for (uint32_t r = 1; r < qRows; ++r)
          inTokPtr[p * qRows + r] = dflashMaskToken;
        for (uint32_t r = 0; r < qRows; ++r)
          posPtr[p * SPLASH_TARGET_VERIFY_ROWS + r] = L.used + r;
        for (uint32_t r = qRows; r < SPLASH_TARGET_VERIFY_ROWS; ++r)
          posPtr[p * SPLASH_TARGET_VERIFY_ROWS + r] = L.used;
        cacheLengths[p] = L.used;
        trees[p] = {.anchor = anchor,
                    .depth = item.proposals,
                    .chain = 0,
                    .children = 1,
                    .calibration = {},
                    .temperature = item.options.invTemperature > 0.0f ? (1.0f / item.options.invTemperature) : 0.0f,
                    .noise = item.options.seed};
        verifyMetaPtr[p * 4 + 0] = L.batchRowOffset;
        verifyMetaPtr[p * 4 + 1] = item.proposals;
        verifyMetaPtr[p * 4 + 2] = SPLASH_TARGET_VERIFY_ROWS;
        verifyMetaPtr[p * 4 + 3] = 0u;
      }
      std::vector<MetalBuffer> ringKeys(P), ringValues(P);
      for (uint32_t layer = 0; layer < dflashLayout.layers; ++layer) {
        for (uint32_t p = 0; p < P; ++p) {
          const auto &L = lanes[batch[predOrder[p]].lane];
          ringKeys[p] = L.draftRing->layers()[layer].keys;
          ringValues[p] = L.draftRing->layers()[layer].values;
        }
        dflashDecode.rings[layer] = ops::laneTable({ringKeys, ringValues});
      }
      ops::RoPE::addTables(graph, {}, dflashDraftPositions, {}, dflashInvFreq, {}, {}, dflashDecode.ropeCos,
                           dflashDecode.ropeSin,
                           {.target_rows = 0, .draft_rows = P * SPLASH_TARGET_VERIFY_ROWS, .target_scale = 1.0f},
                           numLanes * SPLASH_TARGET_VERIFY_ROWS);
      if (weights.embedding.isQ8() || weights.embedding.isRows()) {
        text.embedRows(graph, dflashInputTokens, weights.embedding, dflashDecode.hidden[0], P * qRows);
      } else {
        ops::Embedding::add(graph, dflashInputTokens,
                            ops::EmbeddingWeights(vocabulary, WIDE_WIDTH, {weights.embedding.values, GGUF_FMT_BF16}),
                            dflashDecode.hidden[0], P * qRows);
      }
      dflash->addMaskRows(graph, dflashDecode.hidden[0], P);
      ops::DraftAttention::writeLengths(dflashLengths, {cacheLengths.data(), P},
                                        dflashPlans->draftAttention(dflashLayout.attentionShape(qRows), P));
      dflash->addLayers(graph, dflashDecode, P, dflashLengths);
      std::array<std::span<const uint32_t>, maximumLanes> emptyTokens{};
      const DFlashDraftStep dStep = dflash->step({emptyTokens.data(), P}, {trees.data(), P});
      dflash->addHead(graph, dflashDecode, dStep);
      dflash->addSelection(graph, dflashSelector, dStep);
      text.packDFlashVerifyIds(graph, dflashSelector.treeTokens, dflashSelector.treeSizes, packVerifyMeta, targetIds, P);
    } else if (!predOrder.empty()) {
      flushProxyUpdates(graph);
      std::ranges::stable_sort(predOrder, [&](size_t a, size_t c) { return batch[a].proposals > batch[c].proposals; });
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t maxProp = batch[predOrder.front()].proposals;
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
        for (uint32_t p = 0; p < P; ++p) {
          const auto &item = batch[predOrder[p]];
          if (j >= item.proposals) break;
          const auto &L = lanes[item.lane];
          predLanes.push_back({p, 1u, L.used - 1 + j, L.pages});
          const uint32_t draftMask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          const uint64_t seed = item.options.seed + uint64_t{j} * 0x9e3779b97f4a7c15ULL;
          rowParamBase[j * numLanes + p] = TextDraftRowParams{draftMask,
                                                              item.options.invTemperature,
                                                              static_cast<uint32_t>(seed & 0xffffffffULL),
                                                              static_cast<uint32_t>(seed >> 32),
                                                              0u,
                                                              {0u, 0u, 0u}};
        }
        const uint32_t activeP = static_cast<uint32_t>(predLanes.size());
        auto inIds = backend.view(draftIds, uint64_t{j} * P * 4, uint64_t{activeP} * 4);
        auto outIds = backend.view(draftIds, uint64_t{j + 1} * P * 4, uint64_t{activeP} * 4);
        text.predict(graph, weights.predictor, history.back(), inIds, weights.embedding,
                     j ? text.prediction : draftHidden, predLanes, false);
        auto rpView = backend.view(draftRowParams, uint64_t{j} * numLanes * sizeof(TextDraftRowParams),
                                   uint64_t{activeP} * sizeof(TextDraftRowParams));
        auto distView = backend.view(proxySampleDist, uint64_t{j} * numLanes * sizeof(TextProxySampleDist),
                                     uint64_t{activeP} * sizeof(TextProxySampleDist));
        text.proposeProxy(graph, weights.output, proxyHead, text.prediction, rpView, outIds, distView, activeP);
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
    const bool isPrefillStep = phase == Phase::Prefill;
    auto runMixer = [&](const Mixer &m) {
      if (const auto *d = std::get_if<Delta>(&m.attention)) {
        if (!aneProjected) text.project(graph, d->input, text.input, text.delta.packed, totalRows);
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
    for (size_t layerIdx = 0; layerIdx < weights.layers.size(); ++layerIdx) {
      const auto &layer = weights.layers[layerIdx];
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
      if (hasExternalDraft) {
        for (uint32_t slot = 0; slot < 4; ++slot) {
          if (layerIdx == interiorTapPackedIndices[slot]) {
            if (!inputReady) {
              emitRead(layer.mixer ? layer.mixer->reader : layer.ffn->reader, text.input);
              inputReady = true;
            }
            ops::RowCopy::add(graph, text.input, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                              {0u, tapCols, slot * WIDE_WIDTH}, totalRows, WIDE_WIDTH);
            break;
          }
        }
      }
      // As in the grouped prompt path: a prompt command that ends no prompt reads no row behind the last layer.
      if (isPrefillStep && !hasExternalDraft && layerIdx + 1 == weights.layers.size() && layer.ffn &&
          !layer.ffn->shortcut && std::ranges::none_of(batch, [](const LaneSubmit &item) { return item.last; })) {
        if (layer.mixer) {
          if (!inputReady) emitRead(layer.mixer->reader, text.input);
          runMixer(*layer.mixer);
        }
        continue;
      }
      if (const uint32_t ordinal = isPrefillStep ? aneLayer(layerIdx, totalRows) : UINT32_MAX;
          ordinal != UINT32_MAX) {
        const auto &ffn = *layer.ffn;
        encodeAne(graph, ordinal, ffn.shortcut->weights, totalRows, false, 0, [&] {
          runMixer(*layer.mixer);
          emitRead(ffn.reader, text.input);
          text.dense(graph, ffn.up, ffn.down, totalRows);
        });
        pendingWriter = &ffn.writer;
        continue;
      }
      if (layer.ffn && layer.ffn->shortcut && layer.ffn->shortcut->weights.stream) {
        const auto &ffn = *layer.ffn;
        const auto &rw = ffn.shortcut->weights;
        // Shortcut MoE reads the pre-mixer residual, so routing runs first and
        // SSD expert loads overlap with this layer's mixer and shared FFN.
        text.routedPrepare(graph, rw, totalRows);
        // The next expert layer's routes, guessed from the residual this
        // layer starts from, give its reads a whole layer's time.
        const Layer *next = nullptr;
        static const bool foresees = !std::getenv("NANO_NO_FORESEE");
        if (foresees && ggufTarget && !isPrefillStep && totalRows <= ops::HybridText::kForeseenRows)
          for (size_t n = layerIdx + 1; n < weights.layers.size() && !next; ++n)
            if (weights.layers[n].ffn && weights.layers[n].ffn->shortcut) next = &weights.layers[n];
        if (next) text.foresee(graph, next->ffn->shortcut->reader, next->ffn->shortcut->weights, totalRows);
        const std::function<void()> beside = [&] {
          if (layer.mixer) {
            const auto &m = *layer.mixer;
            if (!inputReady) emitRead(m.reader, text.input);
            inputReady = false;
            runMixer(m);
          }
          if (!inputReady) emitRead(ffn.reader, text.input);
          text.dense(graph, ffn.up, ffn.down, totalRows);
        };
        const MetalBuffer nextRoutes = next ? text.foreseenRoutes() : MetalBuffer{};
        static const bool splits = !std::getenv("NANO_NO_SPLIT");
        if (!splits || isPrefillStep || !text.routedSplit(graph, rw, totalRows, nextRoutes, beside)) {
          rw.stream->addLoad(graph, rw.streamLayer, totalRows, isPrefillStep, text.routesBuffer(), text.tileDescsBuffer(),
                             beside, false, 0, nextRoutes);
          text.routedExecute(graph, rw, totalRows);
        }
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
    if (hasExternalDraft) anyReadout = true;
    if (anyReadout) {
      emitRead(weights.readout, batchReadout);
      if (hasExternalDraft) {
        ops::RowCopy::add(graph, batchReadout, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                          {0u, tapCols, 4u * WIDE_WIDTH}, totalRows, WIDE_WIDTH);
      }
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
          const uint32_t firstRow = (item.proposals || item.externalProposals) ? L.batchRowOffset : (L.batchRowOffset + L.batchRows - 1);
          for (uint32_t r = 0; r < L.verifyCount; ++r) idxPtr[outRow++] = firstRow + r;
        }
        text.gatherRows(graph, batchReadout, gatherIndices, draftHidden, totalVerifyRows);
        headIn = draftHidden;
      }

      if (allLastGpuArgmax && totalVerifyRows <= 8 && (headScreen || !weights.output.trunkFormat)) {
        if (sameAllowMask && !headScreen) {
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, commonAllowMask);
        } else {
          std::array<uint32_t, 8> masks{};
          for (const auto &item : batch) {
            if (!item.last) continue;
            const auto &L = lanes[item.lane];
            for (uint32_t r = 0; r < L.verifyCount; ++r) masks[L.verifyOffset + r] = item.options.allowMask;
          }
          if (headScreen) screenArgmax(graph, headIn, totalVerifyRows, masks);
          else text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, 0u, masks);
        }
        for (const auto &item : batch)
          if (item.last) lanes[item.lane].usedGpuArgmax = true;
      } else {
        projectHead(graph, headIn, totalVerifyRows, batch);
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
        if (anyGpuArgmax || allLastGpuArgmax)
          text.logitsArgmax(graph, batchLogits, verifyRowMasks, batchGreedyIds, totalVerifyRows, vocabulary);
        if (anyGpuFilter)
          text.filterLogits(graph, batchLogits, filterRowParams, filterSummaries, filterTgSums, filterCandidates,
                            totalVerifyRows, vocabulary);
      }
    }

    // 4. Draft context update: DFlash2 prefill context or built-in MTP KV rebuild.
    if (hasExternalDraft) {
      if (phase == Phase::Prefill) {
        for (const auto &item : batch) {
          const auto &L = lanes[item.lane];
          const uint32_t need = std::min(L.batchRows, ExecutionLimits::draftContextTokens);
          if (!need) continue;
          const uint32_t skip = L.batchRows - need;
          const uint32_t srcRow = L.batchRowOffset + skip;
          const uint32_t startPos = L.used + skip;
          const uint64_t srcOffset = uint64_t{srcRow} * tapRowBytes;
          ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, need,
                                         startPos, ExecutionLimits::prefillTokenBudget);
          DFlashPrefillBuffers preBufs = dflashPrefill;
          preBufs.capturedTargetHidden =
              backend.view(capturedHiddenBuf, srcOffset, capturedHiddenBuf.sizeBytes() - srcOffset);
          const DFlashPrefillSpan span{0u, need, startPos, L.draftRing->layers(), L.draftWindow->buffer()};
          dflash->addContextPrefill(graph, preBufs, need, {&span, 1}, {});
        }
      }
    } else {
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
        text.packMtpCacheRows(graph, targetIds, batchReadout, prevReadouts, packCacheMeta, mtpCacheTokens,
                              mtpCacheHidden, maxCacheCount, static_cast<uint32_t>(cacheLanes.size()));
        text.predict(graph, weights.predictor, history.back(), mtpCacheTokens, weights.embedding, mtpCacheHidden,
                     cacheLanes, true);
      }
    }

    auto ticket = submit(graph, std::move(completion));
    for (const auto &item : batch) lanes[item.lane].used += lanes[item.lane].batchRows;
    return ticket;
  }
};

NemoChonk::NemoChonk(MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
                     uint32_t imagePatches, uint32_t lanes, bool quantizeTrunk, NemoExpertStreaming expertStreaming,
                     std::optional<std::filesystem::path> draftDirectory, uint32_t prefillChunks,
                     const std::filesystem::path &outputKeepList, const std::filesystem::path &mtpKeepList,
                     bool aneDelta, uint32_t rowBits, bool headScreen, bool int8Activations, NemoKv kv)
    : impl_(std::make_unique<Impl>(
          backend, directory, context, chunk, imagePatches, lanes, quantizeTrunk, expertStreaming,
          std::move(draftDirectory), prefillChunks,
          outputKeepList.empty() ? std::vector<uint32_t>{} : readNemoKeepList(outputKeepList),
          mtpKeepList.empty() ? std::vector<uint32_t>{} : readNemoDraftList(mtpKeepList), aneDelta, rowBits,
          headScreen, int8Activations, kv)) {}

void NemoChonk::dequantBlock(uint32_t type, const uint8_t *block, float *out) { dequantGgmlBlock(type, block, out); }

void NemoChonk::narrowQ5Blocks(std::span<const uint8_t> from, std::span<uint8_t> to) {
  if (from.size() % 176u || to.size() < from.size() / 176u * 144u)
    throw std::invalid_argument("invalid Q5_K blocks to narrow");
  float x[256];
  for (uint64_t b = 0; b < from.size() / 176u; ++b) {
    dequantGgmlBlock(kGgmlQ5K, from.data() + b * 176u, x);
    encodeQ4K(x, to.data() + b * 144u);
  }
}

NemoChonk::~NemoChonk() = default;
std::vector<uint32_t> NemoChonk::dflashPrefillWarmupRows(const DeviceCapabilities &device, uint32_t maxRows) {
  if (!maxRows) return {};
  std::vector<uint32_t> rows = ops::ExecutionPlans(device, ops::Int8Activations::Off).prefillRowClasses(std::nullopt);
  std::erase_if(rows, [&](uint32_t r) { return !r || r > maxRows; });
  if (std::ranges::find(rows, maxRows) == rows.end()) rows.push_back(maxRows);
  return rows;
}
void NemoChonk::preparePipelines() { impl_->preparePipelines(); }
WeightMemory &NemoChonk::weightMemory() noexcept { return *impl_->weightMem; }
void NemoChonk::setKvMemory(WeightMemory *kv) noexcept { impl_->weightMem->setKvMemory(kv); }
void NemoChonk::releaseKvHistory() { impl_->releaseKvHistory(); }
void NemoChonk::restoreKvHistory(const metal::AllocationAdmission &admit) { impl_->restoreKvHistory(admit); }
bool NemoChonk::kvHistoryReleased() const noexcept { return impl_->kvHistoryReleased; }
std::span<ElasticPool *const> NemoChonk::pools() noexcept { return impl_->elasticPools; }
std::optional<ExpertStoreStats> NemoChonk::expertStoreStats() const {
  if (!impl_->expertStore) return std::nullopt;
  return impl_->expertStore->stats();
}
bool NemoChonk::streamsExperts() const noexcept { return impl_->expertStore != nullptr; }
bool NemoChonk::hasPredictor() const noexcept { return impl_->hasPredictor; }
bool NemoChonk::hasExternalDraft() const noexcept { return impl_->hasExternalDraft; }
uint32_t NemoChonk::maxProposals() const noexcept {
  return impl_->hasExternalDraft ? SPLASH_DRAFT_PROPOSAL_TOKENS : (impl_->hasPredictor ? predictionDepth : 0u);
}
uint64_t NemoChonk::visionArenaBytes() const noexcept { return impl_->encoder ? impl_->encoder->arenaBytes() : 0; }
uint32_t NemoChonk::lanes() const noexcept { return impl_->numLanes; }
uint32_t NemoChonk::context() const noexcept { return impl_->context; }
uint32_t NemoChonk::poolPages() const noexcept { return impl_->poolPages; }

void NemoChonk::reset(bool predict, uint32_t lane) {
  resolveAne();
  dropImages(lane);
  impl_->resetLane(lane);
  impl_->laneAt(lane).predict = predict && impl_->hasPredictor;
}

void NemoChonk::leaveLane(uint32_t lane) {
  dropImages(lane);
  impl_->laneAt(lane).running = false;
}

void NemoChonk::dropImages(uint32_t lane) {
  impl_->laneAt(lane).images.clear();
  impl_->laneAt(lane).stagedImages.clear();
}

uint32_t NemoChonk::stagedImages(uint32_t lane, uint32_t end) const {
  return static_cast<uint32_t>(
      std::ranges::count_if(impl_->laneAt(lane).stagedImages, [end](const auto &image) { return image.offset < end; }));
}

metal::CommandTicket NemoChonk::encodeImage(uint32_t lane, metal::CommandCompletion completion) {
  const auto &staged = impl_->laneAt(lane).stagedImages;
  if (staged.empty()) throw std::logic_error("no staged Pixtral image");
  CommandGraph graph;
  impl_->encoder->encode(graph, staged.front().grid, staged.front().pixels, staged.front().embeddings);
  return impl_->backend.submitCommandAsync(graph.dispatches(), std::move(completion));
}

void NemoChonk::finishImage(uint32_t lane) { impl_->laneAt(lane).stagedImages.pop_front(); }

void NemoChonk::prepareImages(const ModelRequest &request, uint32_t laneIndex) {
  auto &model = *impl_;
  auto &lane = model.laneAt(laneIndex);
  auto &backend = model.backend;
  auto pixels = request.imagePixels;
  for (const auto &image : request.images) {
    const auto bytes = image.pixelBytes(imagePatchPixels);
    const auto width = image.gridWidth / 2, height = image.gridHeight / 2;
    if (image.rowSeparators != imageRowSeparators || image.end() > request.prompt.size())
      throw std::invalid_argument("invalid Pixtral image span");
    if (image.end() <= request.restoredTokens) {
      if (!image.pixelsOmitted) {
        if (pixels.size() < bytes) throw std::invalid_argument("invalid Pixtral image span");
        pixels = pixels.subspan(bytes);
      }
      continue;
    }
    if (!model.encoder || image.pixelsOmitted || pixels.size() < bytes)
      throw std::invalid_argument("invalid Pixtral image span");
    const auto input = shared(backend, bytes, "Pixtral image");
    std::memcpy(input.contents(), pixels.data(), bytes);
    pixels = pixels.subspan(bytes);
    const auto output = shared(backend, image.tokens * Impl::rowBytes, "image embeddings");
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
    lane.stagedImages.push_back({image.offset, image.grid(), input, output});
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
    static_cast<void>(submitBatch({&item, 1}, {}, Phase::Prefill).wait());
    finishStep(0);
  }
  return logits(0);
}

metal::CommandTicket NemoChonk::submitBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                             Phase phase) {
  resolveAne();
  auto &model = *impl_;
  // What a prompt command that may split starts from, to run it again on the
  // GPU if its split fails: a lane's recurrent state is updated in place.
  Impl::AneRetry retry;
  uint64_t rows = 0;
  for (const auto &item : batch) rows += item.tokens.size();
  if (phase == Phase::Prefill && model.aneDelta && !model.aneDelta->retired() && rows >= model.capacity)
    for (const auto &item : batch) {
      const auto &L = model.laneAt(item.lane);
      std::vector<uint8_t> state(snapshotBytes());
      captureState(item.lane, state);
      retry.items.push_back({item.lane, L.used, item.last, L.predict, {item.tokens.begin(), item.tokens.end()},
                             {item.pages.begin(), item.pages.end()}, item.options, std::move(state)});
    }
  auto ticket = model.forwardBatch(batch, std::move(completion), phase);
  if (model.aneDelta && model.aneDelta->pending()) model.aneRetry = std::move(retry);
  return ticket;
}

void NemoChonk::resolveAne() {
  auto &model = *impl_;
  if (!model.aneDelta || !model.aneDelta->pending()) return;
  const Impl::AneRetry retry = std::exchange(model.aneRetry, {});
  if (model.aneDelta->finish()) return;
  std::vector<LaneSubmit> batch;
  for (const auto &item : retry.items) {
    restoreState(item.lane, item.used, item.state, item.predict);
    batch.push_back({item.lane, item.tokens, item.last, item.pages, 0u, item.options});
  }
  static_cast<void>(model.forwardBatch(batch, {}, Phase::Prefill).wait());
}

uint64_t NemoChonk::aneDeltaEvaluations() const noexcept {
  return impl_->aneDelta ? impl_->aneDelta->served() : 0;
}

void NemoChonk::failNextAneDelta() noexcept {
  if (impl_->aneDelta) impl_->aneDelta->failNext();
}

std::span<const float> NemoChonk::logits(uint32_t lane) const {
  return {static_cast<const float *>(impl_->laneAt(lane).logits.contents()), vocabulary};
}

uint32_t NemoChonk::proposal(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("prediction index");
  return static_cast<const uint32_t *>(impl_->targetIds.contents())[L.batchRowOffset + index + 1];
}

uint32_t NemoChonk::dflashProposalCount(uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (!impl_->hasExternalDraft || !L.pending) return 0;
  const uint32_t size = static_cast<const uint32_t *>(impl_->dflashSelector.treeSizes.contents())[L.predSlot];
  return size > 1 ? std::min<uint32_t>(L.pending, size - 1) : 0u;
}

NemoProposalDist NemoChonk::proposalDist(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("proposal distribution index");
  if (impl_->hasExternalDraft) {
    const uint32_t positions = impl_->dflashLastPositions;
    const auto *treeTokens = static_cast<const uint32_t *>(impl_->dflashSelector.treeTokens.contents());
    const uint64_t treeBase = uint64_t{L.predSlot} * SPLASH_TARGET_VERIFY_ROWS;
    const uint32_t token = treeTokens[treeBase + index + 1];
    const auto *allCands = static_cast<const uint32_t *>(impl_->dflashSelector.candidates.contents());
    const uint64_t rowBase = (uint64_t{L.predSlot} * positions + index) * SPLASH_DRAFT_CANDIDATES;
    const uint32_t *cands = allCands + rowBase;
    uint32_t pred = 0;
    if (index > 0) {
      const uint32_t parentToken = treeTokens[treeBase + index];
      const uint32_t *prevCands =
          allCands + (uint64_t{L.predSlot} * positions + (index - 1)) * SPLASH_DRAFT_CANDIDATES;
      for (uint32_t i = 0; i < SPLASH_DRAFT_CANDIDATES; ++i) {
        if (prevCands[i] == parentToken) {
          pred = i;
          break;
        }
      }
    }
    const auto *unary = static_cast<const float *>(impl_->dflashSelector.unary.contents()) + rowBase;
    const uint64_t edgeOrigin =
        uint64_t{impl_->dflashLastLanes} * positions * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * SPLASH_DRAFT_CANDIDATES;
    const auto *edges =
        static_cast<const float *>(impl_->dflashSelector.partialValues.contents()) + edgeOrigin +
        ((uint64_t{L.predSlot} * positions + index) * SPLASH_DRAFT_CANDIDATES + pred) * SPLASH_DRAFT_CANDIDATES;
    auto &probs = L.dflashDistProbs[index];
    if (L.dflashInvTemp > 0.0f) {
      // draft_select_tree scores candidates with sum / T - 0.5 * log(E_i), so the
      // Gumbel-max proposal distribution is softmax(sum * (2 / T)).
      constexpr float kDraftNoise = 0.5f;
      const float scale = L.dflashInvTemp / kDraftNoise;
      float best = -std::numeric_limits<float>::infinity();
      std::array<float, SPLASH_DRAFT_CANDIDATES> scores{};
      for (uint32_t i = 0; i < SPLASH_DRAFT_CANDIDATES; ++i) {
        const float sum = unary[i] + edges[i];
        scores[i] = std::isfinite(sum) ? sum * scale : -std::numeric_limits<float>::infinity();
        best = std::max(best, scores[i]);
      }
      double mass = 0.0;
      for (uint32_t i = 0; i < SPLASH_DRAFT_CANDIDATES; ++i) {
        const float w = std::isfinite(scores[i]) && std::isfinite(best) ? std::exp(scores[i] - best) : 0.0f;
        probs[i] = w;
        mass += w;
      }
      if (mass > 0.0) {
        const float inv = static_cast<float>(1.0 / mass);
        for (uint32_t i = 0; i < SPLASH_DRAFT_CANDIDATES; ++i) probs[i] *= inv;
      } else {
        probs.fill(0.0f);
      }
    } else {
      probs.fill(0.0f);
      for (uint32_t i = 0; i < SPLASH_DRAFT_CANDIDATES; ++i) {
        if (cands[i] == token) {
          probs[i] = 1.0f;
          break;
        }
      }
    }
    return {token, {cands, SPLASH_DRAFT_CANDIDATES}, {probs.data(), SPLASH_DRAFT_CANDIDATES}};
  }
  if (!impl_->hasPredictor) throw std::out_of_range("proposal distribution unavailable");
  const auto &d = static_cast<const TextProxySampleDist *>(impl_->proxySampleDist.contents())
      [uint64_t{index} * impl_->numLanes + L.predSlot];
  const uint32_t n = std::min<uint32_t>(d.count, TEXT_PROXY_TOP_CANDS);
  return {d.token, {d.ids, n}, {d.probs, n}};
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

void NemoChonk::commit(uint32_t acceptedProposals, uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.pending || acceptedProposals > L.pending) throw std::invalid_argument("invalid verified prefix");
  for (auto &state : L.states) ops::DeltaProduct::commit(state, acceptedProposals + 1);
  L.used -= L.pending - acceptedProposals;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + acceptedProposals} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (impl_->hasExternalDraft && L.pendingDraftCommit) {
    const uint32_t count = acceptedProposals + 1;
    const auto *srcTap = static_cast<const uint8_t *>(impl_->capturedHiddenBuf.contents()) +
                         uint64_t{L.batchRowOffset} * Impl::tapRowBytes;
    std::memcpy(L.pendingContextHidden.contents(), srcTap, uint64_t{count} * Impl::tapRowBytes);
    L.pendingContextStart = L.lastStartPos;
    L.pendingContextRows = count;
    L.pendingDraftCommit = false;
  }
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + acceptedProposals} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
  L.pending = 0;
}

void NemoChonk::finishStep(uint32_t laneIndex, bool copyLogits) {
  resolveAne();
  auto &L = impl_->laneAt(laneIndex);
  if (!L.batchRows) return;
  if (!L.prevReadoutOnGpu) {
    const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                             uint64_t{L.batchRowOffset + L.batchRows - 1} * Impl::rowBytes;
    auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
    std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  }
  L.prevReadoutOnGpu = false;
  if (impl_->hasExternalDraft && L.pendingDraftCommit) {
    const uint32_t count = std::min(L.batchRows, Impl::verifyRows);
    const uint32_t srcRow = L.batchRowOffset + (L.batchRows - count);
    const auto *srcTap =
        static_cast<const uint8_t *>(impl_->capturedHiddenBuf.contents()) + uint64_t{srcRow} * Impl::tapRowBytes;
    std::memcpy(L.pendingContextHidden.contents(), srcTap, uint64_t{count} * Impl::tapRowBytes);
    L.pendingContextStart = L.lastStartPos + (L.batchRows - count);
    L.pendingContextRows = count;
    L.pendingDraftCommit = false;
  }
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
}

uint64_t NemoChonk::pageBytes(NemoLayout layout) {
  const uint64_t targetLayers = static_cast<uint64_t>(std::ranges::count(kLayers, '*'));
  const auto layerBytes = [&](ops::SparseKv kv) -> uint64_t {
    const auto &format = ops::sparseKvFormat(kv);
    return 2 * (format.bytes + format.scaleBytes) + SPARSE_INDEX_WIDTH +
           ops::SparseHistory::indexScaleBytes(layout.int8Activations);
  };
  return kv::kPageTokens *
         (targetLayers * layerBytes(layout.kv.target) + layout.hasPredictor * layerBytes(layout.kv.predictor));
}

uint64_t NemoChonk::kvPageBytes() const noexcept {
  return pageBytes({.hasPredictor = impl_->hasPredictor,
                    .int8Activations = impl_->text.int8Activations(),
                    .kv = impl_->kvFormats});
}

std::string NemoChonk::packIdentity(const std::filesystem::path &root) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@((root / "model.json").c_str())];
    id record = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    id files = [record isKindOfClass:NSDictionary.class] ? record[@"files"] : nil;
    std::map<std::string, std::string> digests;
    if ([files isKindOfClass:NSDictionary.class])
      for (id name in files) {
        const std::string path = [name UTF8String];
        if (!path.starts_with("target/") && !path.starts_with("predictor/") && !path.starts_with("draft/") &&
            !path.starts_with("vision/"))
          continue;
        id entry = files[name];
        id digest = [entry isKindOfClass:NSDictionary.class] ? entry[@"digest"] : nil;
        if (![digest isKindOfClass:NSString.class])
          throw std::invalid_argument("model.json records no digest of " + path);
        digests[path] = [digest UTF8String];
      }
    if (digests.empty())
      throw std::invalid_argument("a persistent cache is named after the weights model.json records, and " +
                                  root.string() + " has no such record");
    std::string canonical;
    for (const auto &[path, digest] : digests) canonical += path + '\t' + digest + '\n';
    return weightDigest(canonical);
  }
}

uint64_t NemoChonk::stateSnapshotBytes(bool externalDraft) {
  const uint64_t deltaLayers = static_cast<uint64_t>(std::ranges::count(kLayers, 'M'));
  uint64_t perLayer = ops::DeltaProduct::stateBytes;
  for (uint32_t j = 0; j < 3; ++j) perLayer += uint64_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
  const uint64_t base = deltaLayers * perLayer + Impl::rowBytes;
  return externalDraft ? (base + ops::DraftAttention::contextWindowBytes(WIDE_WIDTH)) : base;
}

uint64_t NemoChonk::snapshotBytes() const noexcept { return stateSnapshotBytes(impl_->hasExternalDraft); }

void NemoChonk::captureState(uint32_t laneIndex, std::span<uint8_t> dst) const { writeState(laneIndex, 0u, dst); }

bool NemoChonk::captureReply(uint32_t laneIndex, uint32_t tokens, std::span<uint8_t> dst) const {
  const auto &L = impl_->laneAt(laneIndex);
  // The recurrent layers keep every row of a verify step, the last one in `slot`.
  if (impl_->hasExternalDraft || L.pending || L.states.empty() || tokens > L.used ||
      L.used - tokens > L.states.front().slot)
    return false;
  writeState(laneIndex, L.used - tokens, dst);
  return true;
}

// The state `back` rows before the lane's newest; only rows of its last step, or none.
void NemoChonk::writeState(uint32_t laneIndex, uint32_t back, std::span<uint8_t> dst) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (L.pending) throw std::logic_error("cannot capture uncommitted NemoChonk state");
  if (dst.size() != snapshotBytes()) throw std::invalid_argument("invalid NemoChonk state snapshot size");
  if (impl_->hasExternalDraft && L.pendingContextRows) impl_->flushPendingDraftContext(laneIndex);
  size_t off = 0;
  for (const auto &s : L.states) {
    const size_t slot = s.slot - back;
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      const auto *src = static_cast<const uint8_t *>(s.history[j].contents()) + slot * bytes;
      std::memcpy(dst.data() + off, src, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    const auto *src = static_cast<const uint8_t *>(s.memory.contents()) + slot * memBytes;
    std::memcpy(dst.data() + off, src, memBytes);
    off += memBytes;
  }
  // The newest row's readout is kept per lane; an earlier one is still in the step's rows.
  const auto *readout =
      back ? static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                 size_t{L.batchRowOffset + L.states.front().slot - back} * Impl::rowBytes
           : static_cast<const uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dst.data() + off, readout, Impl::rowBytes);
  off += Impl::rowBytes;
  if (impl_->hasExternalDraft) {
    const auto &win = L.draftWindow->buffer();
    std::memcpy(dst.data() + off, win.contents(), win.sizeBytes());
  }
}

void NemoChonk::restoreState(uint32_t laneIndex, uint32_t boundary, std::span<const uint8_t> src, bool predict) {
  resolveAne();
  auto &L = impl_->laneAt(laneIndex);
  if (boundary > impl_->context || src.size() != snapshotBytes())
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
  off += Impl::rowBytes;
  if (impl_->hasExternalDraft) {
    auto &win = L.draftWindow->buffer();
    std::memcpy(win.contents(), src.data() + off, win.sizeBytes());
    L.pendingContextRows = 0;
    L.pendingDraftCommit = false;
    L.needsDraftRebuild = boundary > 0;
  }
  L.used = boundary;
  L.pending = 0;
  L.predict = predict && impl_->hasPredictor;
  L.batchRowOffset = L.batchRows = L.verifyOffset = L.verifyCount = L.predSlot = 0;
  L.usedGpuArgmax = L.hasLogits = L.hasFiltered = L.prevReadoutOnGpu = false;
}

std::vector<std::span<std::byte>> NemoChonk::pageSpans(uint32_t page) const {
  if (impl_->kvHistoryReleased) throw std::logic_error("NemoChonk KV history is released");
  if (page >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  std::vector<std::span<std::byte>> spans;
  spans.reserve(impl_->history.size() * 6);
  for (const auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      spans.emplace_back(static_cast<std::byte *>(buffer.contents()) + page * bytes, bytes);
    }
  return spans;
}

uint64_t NemoChonk::pageSpanBytes() const noexcept {
  uint64_t bytes = 0;
  for (const auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales})
      bytes += buffer.sizeBytes() / impl_->poolPages;
  return bytes;
}

void NemoChonk::coarsenPage(uint32_t page) const {
  if (impl_->fineSlots.empty() || !impl_->fineSlots.at(page)) return;
  impl_->finePages[impl_->fineSlots[page] - 1] = UINT32_MAX;
  impl_->fineSlots[page] = 0;
}

void NemoChonk::copyPage(uint32_t from, uint32_t to) {
  coarsenPage(to);
  const auto source = pageSpans(from), target = pageSpans(to);
  for (size_t i = 0; i < source.size(); ++i) std::memmove(target[i].data(), source[i].data(), source[i].size());
}

void NemoChonk::clearPage(uint32_t page) {
  coarsenPage(page);
  for (const auto span : pageSpans(page)) std::memset(span.data(), 0, span.size());
}

} // namespace splash::model
