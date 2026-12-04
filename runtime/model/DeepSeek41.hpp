#pragma once

// DeepSeek-V4.1-Flash (GGUF architecture deepseek41, model type
// deepseek_v41_text): 40 layers, each a latent attention and a sparse MoE on a
// manifold hyper-connected residual, as dev/tools/deepseek41_reference.py
// computes them (its dimensions in QwenTargetDimensions::deepseek,
// DeepSeek41Dimensions).
//  - Attention of 64 query heads over one latent per token of 512 values,
//    its key and its value: queries from a low-rank latent of 1280 values,
//    the latent from the row's input, both RMS normalized and rotated by
//    RoPE on their last 32 pairs; a learned sink per head; the heads'
//    outputs rotated back and projected in 8 low-rank groups of 1024 values,
//    then to the hidden width.
//  - Every layer reads the 128 latents that end at its row (its window).
//    Layers 2 to 39 also read compressed latents of groups of earlier tokens,
//    of 2 tokens on layers 2 to 19 and of 1 on the others, which the
//    compressors of layers 2, 8, 14 and 20 make for the layers up to the
//    next; the indexers of layers 2, 8, 14, 20, 24, 28, 32 and 36 select the
//    512 groups a row of them reads, from layer 20 on only among the 2048
//    blocks of 8 groups that layer's scores rank highest.
//  - Four residual streams (ops::ManifoldHyperConnection): each sublayer's
//    mix weighs all of them, and the sublayer's output enters each stream by
//    that mix's post weights and comb matrix. A sublayer's input is the
//    streams summed by the pre weights of the mix before it (stream 0 alone
//    for the first), as the GGUF's conversion shifts them; the head's by the
//    last mix's.
//  - A MoE of 384 routed experts, 6 a token, weighted by sqrt(softplus) over
//    their sum times 1.5 after a selection that adds a bias per expert,
//    beside one ungated shared expert; every SwiGLU clamps at 10.
//  - Engram on layers 1 and 14: each token's n-gram hashes gather rows of a
//    table of their own in a GGUF of its own, which gate a value into each
//    stream (ops::Engram).
// Its weights load from a GGUF only. Norms take its epsilon of 1e-20.

#include "EngramHash.hpp"
#include "GgufFile.hpp"
#include "QwenHybridLayout.hpp"
#include "SparseRowStore.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/LatentAttention.h"
#include "metal/abi/LatentIndex.h"
#include "metal/abi/LatentRotation.h"
#include "metal/abi/ManifoldHyperConnection.h"
#include "ops/LaneRows.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace splash::model {

// A bit for each of `layers` (QwenTargetDimensions' layer masks).
consteval uint64_t layerBits(std::initializer_list<uint32_t> layers) {
  uint64_t bits = 0;
  for (const uint32_t layer : layers) bits |= uint64_t{1} << layer;
  return bits;
}
// A bit for each layer from `first` up to `end`.
consteval uint64_t layerRange(uint32_t first, uint32_t end) {
  uint64_t bits = 0;
  for (uint32_t layer = first; layer < end; ++layer) bits |= uint64_t{1} << layer;
  return bits;
}

struct DeepSeek41Layout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture; supports both
  // GGUF and native FP8+MXFP4 safetensors checkpoints, with DeepSeek-V4.1 vision.
  static constexpr std::string_view modelType = "deepseek_v41_text";
  static constexpr std::string_view ggufArchitecture = "deepseek41";
  static constexpr bool loadsSafetensors = true;
  static constexpr ops::VisionTower visionTower = ops::VisionTower::DeepSeek41;
  // DeepSeek-V4.1 图像占位符词元 ID（<｜deepseek_image｜>），用于 Engram 屏蔽与视觉路由。
  static constexpr uint32_t kImageTokenId = 129264u;

  // DeepSeek-V4.1-Flash's, its first family (kFamilies). Its native window is
  // YaRN's already (DeepSeek41Dimensions), which servedFor does not stretch.
  constexpr DeepSeek41Layout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = 40,
                          .hiddenSize = 5120,
                          .vocabularySize = 129280,
                          .attentionWidth = 64 * 512,
                          .attentionQueryHeads = 64,
                          .attentionKvHeads = 1,
                          .attentionHeadDimension = 512,
                          .attentionGate = false,
                          .attentionNormMean = 1.0F,
                          .rotaryPairs = 32,
                          .rotaryTheta = 10'000.0F,
                          .slidingWindow = 128,
                          .slidingLayers = layerRange(0, 40),
                          .fullAttentionPeriod = 1,
                          .stopTokens = {1},
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .experts = 384,
                          .expertsPerToken = 6,
                          .expertIntermediateSize = 2304,
                          .moeRouter = ops::MoeRouter::SqrtSoftplusNormalized,
                          .sharedExpertSlices = 1,
                          .sharedExpertGate = false,
                          .deepseek = {.queryRank = 1280,
                                       .outputRank = 1024,
                                       .outputGroups = 8,
                                       .compressedLayers = layerRange(2, 40),
                                       .pairedLayers = layerRange(2, 20),
                                       .compressorLayers = layerBits({2, 8, 14, 20}),
                                       .indexerLayers = layerBits({2, 8, 14, 20, 24, 28, 32, 36}),
                                       .indexerHeads = 32,
                                       .indexerHeadDimension = 128,
                                       .indexerTopGroups = 512,
                                       .candidateLayer = 20,
                                       .candidateBlockGroups = 8,
                                       .candidateTopBlocks = 2048,
                                       .engramLayers = layerBits({1, 14}),
                                       .engramHeads = 8,
                                       .engramHeadDimension = 256,
                                       .engramNgram = 4,
                                       .engramPadToken = 2,
                                       .sinkhornIterations = 20,
                                       .hcEpsilon = 1e-6F,
                                       .normEpsilon = 1e-20F,
                                       .swigluLimit = 10.0F,
                                       .routeScale = 1.5F,
                                       .compressRopeTheta = 160'000.0F,
                                       .yarnFactor = 16.0F,
                                       .yarnOriginalContextTokens = 65'536,
                                       .yarnBetaFast = 32.0F,
                                       .yarnBetaSlow = 1.0F}},
                         "DeepSeek-V4.1-Flash"} {}
  // A family of the architecture.
  constexpr explicit DeepSeek41Layout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const DeepSeek41Layout &) const = default;
};

// The family's kernels are compiled for its shape: the latent width, the
// residual's streams, the indexer's head width and heads, and the widest
// vector a rotation normalizes alone (the query latent).
static_assert(DeepSeek41Layout{}.attentionHeadDimension == LATENT_ATTENTION_DIM &&
                  DeepSeek41Layout{}.attentionQueryHeads <= LATENT_ATTENTION_MAX_HEADS,
              "the latent attention kernels are compiled for DeepSeek-V4.1's latents");
static_assert(DeepSeek41Layout{}.deepseek.indexerHeadDimension == LATENT_INDEX_DIM &&
                  DeepSeek41Layout{}.deepseek.indexerHeads <= LATENT_INDEX_MAX_HEADS,
              "the latent index kernels are compiled for DeepSeek-V4.1's indexer");
static_assert(DeepSeek41Layout{}.deepseek.queryRank <= LATENT_ROTATION_MAX_WIDTH &&
                  DeepSeek41Layout{}.hiddenSize <= MHC_MAX_HIDDEN,
              "the rotation and hyper-connection kernels hold DeepSeek-V4.1's widths");

// A sublayer's manifold hyper-connection mix (ops::ManifoldHyperConnection::
// addMix), all F32: its projection fn [MHC_MIXES][MHC_STREAMS * hidden], its
// scale (pre, post, comb) and base [MHC_MIXES].
struct DeepSeek41MixWeights final {
  metal::MetalBuffer fn;
  metal::MetalBuffer scale;
  metal::MetalBuffer base;
};

// A compressor layer's projections of its inputs into a group's latent, F32,
// BF16 or a quantized type's rows as the GGUF stores them, which the float
// projection runs in fp32: the latents [head dimension, hidden], on a layer
// of groups of 2 tokens the gate whose softmax over a group weighs them, the
// latent's norm;
// then the indexer's key [indexer head dimension, head dimension] of a
// group's latent and its norm.
struct DeepSeek41CompressorWeights final {
  ops::Projection kv;
  std::optional<ops::Projection> gate;
  ops::NormWeights norm;
  ops::Projection indexKey;
  ops::NormWeights indexKeyNorm;
};

// An indexer layer's queries [heads * head dimension, query rank] of the
// query latent and the weights [heads, hidden] of its heads' scores, as the
// compressor's are stored.
struct DeepSeek41IndexerWeights final {
  ops::Projection query;
  ops::Projection weights;
};

// An Engram layer's projection [(MHC_STREAMS + 1) * hidden, gathered width] of
// its gathered rows into a key per stream and a value, and its gate's
// weights, engram_gate F32 [MHC_STREAMS][hidden] (the product of DeepSeek's
// gate query and key), which ops::Engram::addGate reads.
struct DeepSeek41EngramWeights final {
  ops::Projection kv;
  metal::MetalBuffer gate;
};

// A layer, in its image's order (GgufImage.cpp DeepSeek41Gguf::layer).
struct DeepSeek41LayerWeights final {
  std::optional<DeepSeek41EngramWeights> engram;
  DeepSeek41MixWeights attentionMix;
  ops::NormWeights attentionNorm;
  ops::Projection queryA;
  ops::NormWeights queryNorm;
  ops::Projection queryB;
  ops::Projection kv;
  ops::NormWeights kvNorm;
  metal::MetalBuffer sinks;
  std::optional<DeepSeek41CompressorWeights> compressor;
  std::optional<DeepSeek41IndexerWeights> indexer;
  // The output's groups [output rank, group width] each, then their
  // projection [hidden, groups * output rank].
  std::vector<ops::Projection> outputA;
  ops::Projection outputB;
  DeepSeek41MixWeights ffnMix;
  ops::NormWeights ffnNorm;
  ops::BlockMoeWeights ffn;
};

struct DeepSeek41Weights final : QwenTargetWeightsBase {
  DeepSeek41Layout layout;
  std::vector<DeepSeek41LayerWeights> layers;
  // The norm the head reads the streams through (ops::ManifoldHyperConnection::addPreNorm).
  ops::NormWeights finalNorm;
  // The Engram hash's tables, which the host (engramHash) and a verify
  // step's hash read, from the GGUF's metadata (readDeepSeek41EngramHash):
  // each token's compressed id (I32 [vocabulary]); and per Engram layer its
  // multipliers (I64 [ngram]), primes and offsets (I64 [(ngram - 1) * heads]
  // each), its offsets from its first row in the tables.
  metal::MetalBuffer engramTokenMap;
  metal::MetalBuffer engramMultipliers;
  metal::MetalBuffer engramPrimes;
  metal::MetalBuffer engramOffsets;
  // With the Engram's tables streaming (streamedTable, their one row store),
  // where each Engram layer's rows start among the store's rows, and their
  // format (GGUF_FMT_*).
  std::vector<uint32_t> engramFirstRows;
  uint32_t engramFormat = 0;
  // 为 true 表示 Engram 流式表采用 ds4 E4M3+E8M0 264 字节行编码，需由 engram_gather_e4m3_e8m0 核函数解码。
  bool engramE4m3 = false;

  [[nodiscard]] EngramHashTables engramHash() const noexcept;
};

// The Engram's tables in the target's GGUF: per_layer_token_embd (IQ4_NL), or
// ds4 分层 blk.{L}.engram_embd (I8, e4m3_e8m0_32_row264), streamed through one row store.
struct DeepSeek41EngramTables final {
  SparseRowTable table;
  uint32_t file = 0;
  uint32_t format = 0;
  bool e4m3 = false;
};
// The Engram's tables the target GGUF `target` holds. Throws unless they are
// rows of IQ4_NL of the Engram's head width.
[[nodiscard]] DeepSeek41EngramTables deepSeek41EngramTables(const GgufFile &target, const DeepSeek41Layout &layout);
// The Engram hash the target GGUF's metadata states for the `tableRows` rows
// of its tables (deepseek41.engram.token_map and the ple.* arrays), in
// buffers of `backend`, each Engram layer's offsets from its first row
// (engramFirstRows), where its first head's lie. Throws unless every value
// is a whole number of its range and each head's rows lie inside the tables.
void readDeepSeek41EngramHash(metal::MetalBackend &backend, const GgufFile &target, uint64_t tableRows,
                              DeepSeek41Weights &weights);
// The bytes of the Engram hash's buffers (readDeepSeek41EngramHash).
[[nodiscard]] uint64_t deepSeek41EngramHashBytes(const DeepSeek41Layout &layout);

struct BlockTargetFormat;
struct MoeExperts;
struct SafetensorsTargetPlan;
class SafetensorsTargetLoader;
class WeightFile;

// 功能：构造 DeepSeek-V4.1 原生 FP8+MXFP4 safetensors 检查点的权重镜像规划（零 Q8_0 降级）。
// 参数：layout DeepSeek-V4.1 模型布局。
// 返回值：SafetensorsTargetPlan 镜像规划回调结构。
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const DeepSeek41Layout &layout);

// 功能：为 DeepSeek-V4.1 safetensors 检查点装载 Engram 哈希表（engram_hash.bin）与真 FP8 流式查表（E4M3+E8M0 264 字节行）。
// 参数：backend Metal 后端；loader safetensors 加载器；weights 待填充的 DeepSeek41Weights 权重结构。
// 返回值：无；哈希表或 Engram 张量缺失/维度不匹配时抛出 WeightStoreError。
void loadDeepSeek41SafetensorsEngram(metal::MetalBackend &backend, const SafetensorsTargetLoader &loader,
                                     DeepSeek41Weights &weights);

// A layer of `layout` from its image (GgufImage.cpp DeepSeek41Gguf::layer):
// the target's, or a DSpark draft's (model/DSpark.hpp), whose layers are the
// family's of window attention alone.
[[nodiscard]] DeepSeek41LayerWeights readDeepSeek41Layer(WeightFile &file, const BlockTargetFormat &format,
                                                         const DeepSeek41Layout &layout, const MoeExperts &experts,
                                                         uint32_t index);
// Loads the target from its GGUF's images (GgufImage.cpp DeepSeek41Gguf), its
// routed experts through a store when they stream, and its Engram's tables
// through a row store of the loader's table options where they give it memory
// (GgufTargetLoader::tableOptions), from the file the target's metadata
// names (deepSeek41EngramPath). Throws unless the layout is one the family's
// kernels and blocks serve (requireDeepSeek41Layout).
[[nodiscard]] DeepSeek41Weights loadDeepSeek41Weights(metal::MetalBackend &backend, DeepSeek41Layout layout,
                                                      const QwenTargetFiles &files);
// The family's target (model/DeepSeek41Target.hpp), whose prefill commands
// run up to `prefillChunks` chunks; the step scratch it keeps itself, with
// the Engram's rows of `tableRowBytes` each; and the projections its layers
// and head dispatch through ops::Linear (its float projections, the
// compressors', indexers' and routers', run on the float tile).
[[nodiscard]] QwenTargetGeometry qwenTargetGeometry(const DeepSeek41Weights &weights,
                                                    std::span<const uint32_t> captureLayers);
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const DeepSeek41Weights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const DeepSeek41Layout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);
// The rows of each lane of a decode step `step` in DeepSeek-V4.1's own layout
// of its lanes' rows (DeepSeek41Target): its lane cap, the most rows its
// packed layout gives a lane, whatever rows the step takes, so that a lane's
// rows are computed alike whether a draft proposes them or not (a step's
// projections and MoE plans follow its rows). DSpark's commit reads the
// target's captured rows so.
[[nodiscard]] constexpr uint32_t deepSeek41LaneStride(const ops::StepRows &step) noexcept { return step.laneCap; }
// The Engram rows a step stages and the read-ahead may have queued
// (SparseRowStoreOptions::stageRows and prefetchRows).
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const DeepSeek41Layout &layout);

// Throws unless the layout's dimensions are set and agree: latents of the
// width the kernels are compiled for, one KV head, whole output groups, a
// MoE on every layer with one ungated shared expert, an Engram of 2-grams at
// least, and each layer that attends compressed groups at or after a
// compressor and an indexer layer, all of them among its layers.
void requireDeepSeek41Layout(const DeepSeek41Layout &layout);

// RoPE's inverse frequencies of the layout's pairs: of a compressed layer,
// base compress_rope_theta stretched by YaRN, else rope_theta (the
// reference's rope_angles).
[[nodiscard]] std::vector<float> deepSeek41RopeFrequencies(const DeepSeek41Layout &layout, bool compressed);

} // namespace splash::model
