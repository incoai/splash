#pragma once

#include "model/RopeScaling.hpp"
#include "model/StateLayout.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace splash::model {

// 功能：检查 DeepSeek-V4.1 是否启用无损压缩 FP4 KV 页存储（64 KiB/页，较 BF16 省 4× 显存并减少 3.2×–3.56× 带宽；
//      默认开启，设 SPLASH_DS41_KV_FP4_PACKED=0/off/false 可退回 256 KiB BF16 页用于对照）。
// 参数：无。
// 返回值：启用返回 true，显式关闭返回 false。
[[nodiscard]] inline bool deepSeek41PackedFp4KvEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_KV_FP4_PACKED");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

enum class QwenFfnKind : uint8_t { Dense, SparseMoe };

// DeepSeek-V4.1's dimensions beyond the blocks the Qwen targets share
// (model/DeepSeek41.hpp), all zero for the Qwen families. Its layers attend
// through latents: queries from a low-rank latent of queryRank values, one
// latent per token that is its key and its value, and an output of
// outputGroups low-rank groups of outputRank values each. Past each layer's
// window, the layers of compressedLayers (a bit per layer, bit l for layer l)
// attend groups of compressed latents, of 2 tokens each on pairedLayers and
// of 1 on the others, which the compressor of the last of compressorLayers at
// or before the layer makes; the indexer of the last of indexerLayers at or
// before it selects indexerTopGroups of them, its indexerHeads heads of
// indexerHeadDimension values each scoring every group, and from
// candidateLayer on only among the candidateTopBlocks blocks of
// candidateBlockGroups groups that layer's scores rank highest. An Engram
// feeds each of engramLayers from a table of its own, engramHeads rows of
// engramHeadDimension values for each n-gram of 2 to engramNgram tokens. The
// residual is manifold hyper-connected (ops/ManifoldHyperConnection.hpp),
// its mixes balanced by sinkhornIterations; its norms take normEpsilon, its
// SwiGLUs clamp at swigluLimit, its routers scale their weights by
// routeScale, and its RoPE stretches by YaRN (RopeScaling's values, always
// on) beside its compressed latents' own base.
struct DeepSeek41Dimensions final {
  uint32_t queryRank = 0;
  uint32_t outputRank = 0;
  uint32_t outputGroups = 0;
  uint64_t compressedLayers = 0;
  uint64_t pairedLayers = 0;
  uint64_t compressorLayers = 0;
  uint64_t indexerLayers = 0;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopGroups = 0;
  uint32_t candidateLayer = 0;
  uint32_t candidateBlockGroups = 0;
  uint32_t candidateTopBlocks = 0;
  uint64_t engramLayers = 0;
  uint32_t engramHeads = 0;
  uint32_t engramHeadDimension = 0;
  uint32_t engramNgram = 0;
  uint32_t engramPadToken = 0;
  uint32_t sinkhornIterations = 0;
  float hcEpsilon = 0.0F;
  float normEpsilon = 0.0F;
  float swigluLimit = 0.0F;
  float routeScale = 0.0F;
  float compressRopeTheta = 0.0F;
  float yarnFactor = 0.0F;
  uint32_t yarnOriginalContextTokens = 0;
  float yarnBetaFast = 0.0F;
  float yarnBetaSlow = 0.0F;

  // Whether a target is DeepSeek-V4.1's.
  [[nodiscard]] constexpr bool present() const noexcept { return queryRank != 0; }
  [[nodiscard]] static constexpr bool has(uint64_t layers, uint32_t layer) noexcept {
    return layer < 64 && (layers >> layer & 1);
  }
  // The width of the values its attention's output groups project: a
  // group's share of the heads' values.
  [[nodiscard]] constexpr uint32_t groupWidth(uint32_t attentionWidth) const noexcept {
    return outputGroups ? attentionWidth / outputGroups : 0;
  }
  // An Engram's gathered values and its key per stream plus value.
  [[nodiscard]] constexpr uint32_t engramWidth() const noexcept {
    return engramNgram ? (engramNgram - 1) * engramHeads * engramHeadDimension : 0;
  }
  bool operator==(const DeepSeek41Dimensions &) const = default;
};

// The tokens a DFlash2 draft of the Qwen families' vocabulary of 248,320
// proposes from while a step's text stays in them: its first 148,288 tokens,
// those of English, code and Chinese (the rest of its scripts begin at
// 148,275), and its last 320, its chat, tool and thinking tokens (248,044 to
// 248,076); 59.8% of the vocabulary head's rows, whole 64-row tiles. Of the
// tokens Qwen3.8-27B and Qwen3.6-35B-A3B committed decoding agents, code and
// rewrites greedily, 99.98% lie in it; without its last tiles 1.0% would not,
// the agents' tool calls and turn ends, and a replay of the 27B's agent
// cycles puts what they would lose at 5.5% of their tokens.
inline constexpr ops::DraftVocabulary kQwenDraftVocabulary{148'288, 248'000};

// The dimensions and tokens of a Qwen hybrid target: GDN layers, every
// fullAttentionPeriod-th layer an attention layer instead (every layer with
// a period of 1, a target without GDN), each followed by a dense FFN or a
// sparse MoE. A family's layout (QwenHybridLayout) sets them, and every view
// of a target reads them from there: the target loaders, the GGUF planner
// and the runtime's QwenTargetGeometry.
struct QwenTargetDimensions {
  // The native window, the context max_position_embeddings states, and the
  // most context YaRN stretches it to (servedFor), as the family's model
  // card validates it: zero for a family YaRN does not serve. Both fit the
  // runtime's KV ceiling (kv::kMaximumLogicalTokens).
  uint32_t nativeContextTokens = 0;
  uint32_t yarnContextTokens = 0;
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t packedGdnWidth = 0;
  uint32_t packedFullWidth = 0;
  uint32_t convolutionDimension = 0;
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
  uint32_t gdnHeadDimension = 0;
  // Whether the GDN output gate is sigmoid(z) (the Qwen4 families') rather
  // than silu(z).
  bool gdnSigmoidGate = false;
  uint32_t attentionWidth = 0;
  uint32_t attentionQueryHeads = 0;
  uint32_t attentionKvHeads = 0;
  uint32_t attentionHeadDimension = 0;
  // Whether the attention's q projection holds each query head's output gate
  // after its queries, by whose sigmoid the attention's output rows multiply
  // (Qwen3.5's attn_output_gate); else it holds the queries alone.
  bool attentionGate = true;
  // Whether each attention layer holds a learned sink per query head, which
  // its reduce adds (Flint's).
  bool attentionSinks = false;
  // Whether the norm kernels of its geometry are compiled for F32 norms alone
  // (ops::CompiledAttention, ops::CompiledGdn: Flint's and the Qwen4
  // families'), so that its images widen norms a checkpoint stores
  // bf16; else they take bf16 norms as stored too.
  bool float32NormsOnly = false;
  // The mean of the multipliers its attention q and k norms hold, over every
  // full-attention layer, as measured on its checkpoints, by which a
  // safetensors checkpoint's storage of its norms is told
  // (safetensors::normStorage, where each family's measurement is stated).
  // Every family states it (model::kFamilies).
  float attentionNormMean = 0.0F;
  // The rotated dimension pairs of each attention head and their RoPE base.
  uint32_t rotaryPairs = 0;
  float rotaryTheta = 0.0F;
  // How the attention layers attend beyond reading every key up to their row
  // through the RoPE above, each a bit per attention layer, bit a for the
  // a-th (kv::Layout::windowedLayers), zero for none: those of slidingLayers
  // read the slidingWindow keys that end at their row, its own included (a
  // config's sliding_window), and those of unrotatedLayers take no RoPE
  // (NoPE). The attention kernels compile each such variant
  // (ops::AttentionVariant, QwenTargetGeometry::attentionVariant).
  uint32_t slidingWindow = 0;
  uint64_t slidingLayers = 0;
  uint64_t unrotatedLayers = 0;
  uint32_t fullAttentionPeriod = 0;
  // The token whose row a DFlash2 draft's mask rows read
  // (dflash_config.mask_token_id). A family whose vocabulary keeps none for
  // it (Flint's) names instead the tokens its drafts choose theirs among,
  // its reserved special tokens firstDraftMaskToken to lastDraftMaskToken:
  // maskToken is then its draft's (ModelDescriptor.mm describeSourceModel),
  // zero before a draft names one.
  uint32_t maskToken = 0;
  uint32_t firstDraftMaskToken = 0;
  uint32_t lastDraftMaskToken = 0;
  ops::StopTokens stopTokens{};
  // The tokens its DFlash2 drafts propose from while a step's text stays in
  // them (DFlashDraft::vocabulary): the Qwen families' kQwenDraftVocabulary;
  // the whole vocabulary for a family whose vocabulary keeps no such block
  // (Flint's mixes its scripts through all its tokens: its first 98,304 hold
  // 98.1% of English text's tokens and 88.5% of Russian text's).
  ops::DraftVocabulary draftVocabulary{};
  // The finish of its vocabulary head's logits (ops::LogitFinish), which
  // every target's head applies (QwenTarget::addHead), zero for none: a
  // softcap c tanh(l / c) of its tokens' logits, and its tokens, the first
  // vocabularyTokens of the head's vocabularySize rows, the rows past them
  // padding its converter added, which nothing selects. Its DFlash2
  // drafts, which project through the head, take the same finish: their
  // logits leave the padding out, and the softcap applies to each
  // candidate's score after its selector's edge, where DFlash2 trains a
  // draft of a softcapped head to take it (dflash_config
  // selector_softcap_mode after_correction).
  float logitSoftcap = 0.0F;
  uint32_t vocabularyTokens = 0;
  // How its DFlash2 drafts read it, as their producer captured it. At each
  // target layer id they read (DFlashDraftLayout::targetLayers), the rows
  // that layer writes; with draftReadsLayerInputs, the rows passed into that
  // layer, as the layer before wrote them (not a mix of them its norms read,
  // as Inkling 2's block residual makes), and at id `layers` the rows its
  // head reads, its final norm's (dflash_config capture_final_norm). A
  // hyper-connected target's drafts read at an id the mean of the streams
  // that layer leaves; with draftReadsNextMix, the mix of those streams the
  // next layer's mixer reads (its streams normalized, gated and averaged:
  // what SGLang's DFLASH capture of a Qwen4 target records, at the next
  // layer's attention input), so that they read no id of its last layer
  // (dflash_config target_hidden_reduction next_layer_mix). Their rows of
  // their own tokens are the token table's rows as its first layer reads
  // them, through the table's RMS norm with draftEmbeddingNorm
  // (dflash_config embedding_normalization folded_rmsnorm).
  bool draftReadsLayerInputs = false;
  bool draftEmbeddingNorm = false;
  bool draftReadsNextMix = false;
  QwenFfnKind ffnKind = QwenFfnKind::Dense;
  // The dense FFN's width.
  uint32_t intermediateSize = 0;
  // The sparse MoE's routed experts, those each token takes, and the width of
  // each; how its router weights them, and its shared expert: as wide as
  // sharedExpertSlices routed experts and weighted by the sigmoid of the
  // block's scalar gate or, without sharedExpertGate, by 1 (ops::MoeShape),
  // none at zero slices. A biased selection (expertSelectionBias) ranks the
  // experts by score plus each one's bias and scales their weights by
  // expertRoutedScale (1 otherwise); its experts' SwiGLU softcaps its gate
  // and up at expertGateSoftcap and expertUpSoftcap (c tanh(x / c); 0 for
  // silu(gate) * up).
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  ops::MoeRouter moeRouter = ops::MoeRouter::Softmax;
  uint32_t sharedExpertSlices = 1;
  bool sharedExpertGate = true;
  bool expertSelectionBias = false;
  float expertRoutedScale = 1.0F;
  uint32_t expertGateSoftcap = 0;
  uint32_t expertUpSoftcap = 0;
  // The first layers of a sparse MoE target, which run a dense FFN of
  // intermediateSize instead (a config's mlp_only_layers); its MoE blocks
  // are those of the layers after them, in layer order.
  uint32_t leadingDenseLayers = 0;
  // The Qwen4 architecture's additions (model/Qwen4Exp.hpp), which its families
  // take together and the Qwen3.5 families leave zero: hyper-connected streams
  // (hyperConnected), the residual's streams and the mixes' low rank; a QSA
  // indexer (hasIndexer), its heads of indexerHeadDimension values, past
  // indexerTopBlocks blocks of indexerBlockTokens tokens of which a row attends
  // sparsely; and a PLE n-gram embedding, its layer, n-gram size, heads per
  // n-gram, head width and convolution taps. Shared code reads them only where
  // zero means none: the KV pages' index region, a state cell's PLE history and
  // QSA pending keys, and the rows a mixer adds to (kvLayout, gdnStateLayout,
  // QwenTargetGeometry::mixersAddToHidden).
  uint32_t hyperConnections = 0;
  uint32_t hyperRank = 0;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopBlocks = 0;
  uint32_t indexerBlockTokens = 0;
  uint32_t pleLayer = 0;
  uint32_t pleNgram = 0;
  uint32_t pleHeadsPerNgram = 0;
  uint32_t pleHeadDimension = 0;
  uint32_t pleConvolutionTaps = 0;
  // The activations its plans take where a start gives no --activations (ModelDescriptor::activations): auto's,
  // rounded to int8 where an int8-activation path takes them (ops::Int8Activations), unless the family's default is
  // bf16 because those paths gain it little.
  ops::Int8Activations activations = ops::Int8Activations::On;
  DeepSeek41Dimensions deepseek{};

  [[nodiscard]] constexpr bool
  isFullAttentionLayer(uint32_t layer) const noexcept {
    return fullAttentionPeriod && (layer + 1) % fullAttentionPeriod == 0;
  }
  [[nodiscard]] constexpr uint32_t attentionLayerCount() const noexcept {
    return fullAttentionPeriod ? layers / fullAttentionPeriod : 0;
  }
  [[nodiscard]] constexpr uint32_t gdnLayerCount() const noexcept { return layers - attentionLayerCount(); }
  // Whether its drafts choose their mask token (firstDraftMaskToken).
  [[nodiscard]] constexpr bool draftChoosesMaskToken() const noexcept { return lastDraftMaskToken != 0; }
  // The tokens of its head's rows: vocabularyTokens, or every row.
  [[nodiscard]] constexpr uint32_t tokens() const noexcept {
    return vocabularyTokens ? vocabularyTokens : vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues logitFinish() const noexcept { return {logitSoftcap, tokens()}; }
  // Whether its head's finish changes its logits (a softcap, or padding).
  [[nodiscard]] constexpr bool finishesLogits() const noexcept {
    return logitSoftcap != 0.0F || tokens() != vocabularySize;
  }
  // The target layer ids its drafts may read: its layers, and its head's
  // with draftReadsLayerInputs; with draftReadsNextMix all but its last,
  // which no mixer follows.
  [[nodiscard]] constexpr uint32_t draftReadableLayers() const noexcept {
    return layers + (draftReadsLayerInputs ? 1u : 0u) - (draftReadsNextMix ? 1u : 0u);
  }
  // Whether layer `layer`'s FFN is a MoE block, and the block's index among
  // the target's (its ExpertStore block).
  [[nodiscard]] constexpr bool isMoeLayer(uint32_t layer) const noexcept {
    return ffnKind == QwenFfnKind::SparseMoe && layer >= leadingDenseLayers;
  }
  [[nodiscard]] constexpr uint32_t moeBlock(uint32_t layer) const noexcept { return layer - leadingDenseLayers; }
  // The shape of the MoE blocks but for the formats of their expert weights,
  // which the loaded weights give (QwenTargetGeometry::moeShape), with
  // DeepSeek-V4.1's routing scale and SwiGLU clamp.
  [[nodiscard]] constexpr ops::MoeShape moeBlockShape() const noexcept {
    return {.hiddenSize = hiddenSize,
            .experts = experts,
            .expertsPerToken = expertsPerToken,
            .expertIntermediateSize = expertIntermediateSize,
            .router = moeRouter,
            .routeScale = deepseek.present() ? deepseek.routeScale : 1.0F,
            .swigluLimit = deepseek.present() ? deepseek.swigluLimit : 0.0F,
            .sharedSlices = sharedExpertSlices,
            .sharedGate = sharedExpertGate,
            .selectionBias = expertSelectionBias,
            .routedScale = expertRoutedScale,
            .gateSoftcap = expertGateSoftcap,
            .upSoftcap = expertUpSoftcap};
  }
  // The window the target serves with `scaling`: the native one, or YaRN's,
  // the native one times its factor, rounded to the nearest token so that a
  // factor taken as a context over the native window (servedFor) serves that
  // context.
  [[nodiscard]] uint32_t servedContextTokens(const RopeScaling &scaling) const noexcept {
    if (!scaling.yarn())
      return nativeContextTokens;
    return static_cast<uint32_t>(std::lround(nativeContextTokens * scaling.factor));
  }
  // The most context the target serves: YaRN's window, or the native one
  // for a family YaRN does not stretch (yarnContextTokens 0).
  [[nodiscard]] constexpr uint32_t maximumContextTokens() const noexcept {
    return nativeContextTokens > yarnContextTokens ? nativeContextTokens : yarnContextTokens;
  }
  // Whether the residual is hyperConnections streams, which a mix joins
  // before each mixer, each FFN and the logits in place of a norm.
  [[nodiscard]] constexpr bool hyperConnected() const noexcept { return hyperConnections != 0; }
  // Whether each full-attention layer has a QSA indexer.
  [[nodiscard]] constexpr bool hasIndexer() const noexcept { return indexerHeads != 0; }
  [[nodiscard]] constexpr uint32_t streamWidth() const noexcept { return hyperConnections * hiddenSize; }
  [[nodiscard]] constexpr uint32_t pleHeads() const noexcept {
    return pleNgram ? (pleNgram - 1) * pleHeadsPerNgram : 0;
  }
  [[nodiscard]] constexpr uint32_t pleWidth() const noexcept { return pleHeads() * pleHeadDimension; }
  // The PLE convolution's history: (taps - 1) * dilation rows, the dilation
  // being the n-gram size.
  [[nodiscard]] constexpr uint32_t pleHistory() const noexcept {
    return pleConvolutionTaps ? (pleConvolutionTaps - 1) * pleNgram : 0;
  }
  // Its bytes in a state cell: bf16 rows of the streams.
  [[nodiscard]] constexpr uint64_t pleHistoryBytes() const noexcept {
    return uint64_t{pleHistory()} * streamWidth() * GdnStateLayout::bfloat16Bytes;
  }
  // The tokens a QSA row attends to sparsely past (the indexer's top_k).
  [[nodiscard]] constexpr uint32_t indexerTokens() const noexcept { return indexerTopBlocks * indexerBlockTokens; }
  // DeepSeek-V4.1's KV sources (its compressor layers): the attention
  // layers of its pages (QwenHybridLayout::kvLayout).
  [[nodiscard]] constexpr uint32_t deepseekKvSources() const noexcept {
    return static_cast<uint32_t>(std::popcount(deepseek.compressorLayers));
  }
  // A DeepSeek-V4.1 sequence's state beside its pages, a cell's auxiliary
  // bytes (gdnStateLayout): every layer's ring of its window's latents, bf16,
  // position p at place p % slidingWindow; then each paired KV source's open
  // group, the fp32 kv and gate projections of the first token of a group
  // whose second is to come.
  [[nodiscard]] constexpr uint64_t deepseekWindowBytes() const noexcept {
    return uint64_t{layers} * slidingWindow * attentionHeadDimension * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint64_t deepseekOpenGroupBytes() const noexcept {
    return uint64_t{static_cast<uint32_t>(std::popcount(deepseek.compressorLayers & deepseek.pairedLayers))} * 2 *
           attentionHeadDimension * sizeof(float);
  }
  // The QSA indexer's pending keys in a state cell, after the PLE history:
  // per attention layer the raw keys (bf16) of the tokens of the block a
  // sequence has not completed, all but its last, which no page holds
  // (kv::Layout::indexDimension).
  [[nodiscard]] constexpr uint64_t indexerPendingBytes() const noexcept {
    return indexerBlockTokens ? uint64_t{attentionLayerCount()} * (indexerBlockTokens - 1) * indexerHeadDimension *
                                    GdnStateLayout::bfloat16Bytes
                              : 0;
  }
  bool operator==(const QwenTargetDimensions &) const = default;
};

// A family's layout: its name, its dimensions and the cache layouts they
// make. A layout type is an architecture, whose code its families share; each
// family is a value of it (model::kFamilies) that sets every value its FFN
// uses. The type states its config's model type and the architecture of its
// GGUFs (modelType, ggufArchitecture), and, where its config.json holds the
// text model's keys at its top level instead of in a text_config (a
// multimodal Qwen checkpoint's), flatConfig; and the attention its layers
// run, relativeAttention: the variants of relative attention
// (ops::RelativeAttention) its layers attend in, each layer one of them, or
// none where they attend through the shared attention (ops::PagedAttention).
// Each architecture's target is compiled against it, the start warms each
// variant's kernels (ops::ExecutionPlans::prefillRowClasses), a target that
// runs any splits its decode step classes at their tile's changes
// (decodeRowClasses), and the kernel tests take the families' attention
// kernels from it.
struct QwenHybridLayout : QwenTargetDimensions {
  static constexpr bool flatConfig = false;
  // Whether a safetensors checkpoint of the family loads; DeepSeek-V4.1 loads
  // from a GGUF only.
  static constexpr bool loadsSafetensors = true;
  // The text model types its checkpoints name beside modelType, which a
  // layout type whose families' checkpoints name others states (the Qwen4
  // families: qwen4_exp_text and qwen4_moe_text).
  static constexpr std::array<std::string_view, 0> otherModelTypes{};
  // The vision tower of the family's models, which an installation loads
  // unless it serves text only.
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Qwen;

  // The family's name, as the installer pairs its draft (install/families.py).
  std::string_view family;

  // Its layers attend through the shared attention: no variant of relative
  // attention.
  [[nodiscard]] constexpr std::array<ops::RelativeAttentionVariant, 0> relativeAttention() const noexcept {
    return {};
  }
  // Its layers run no message gates (ops::MessageGate) and no block
  // residual mixes (ops::BlockResidualMix), whose decode kernels follow a
  // step's rows (ops::ExecutionPlans::decodeRowClasses).
  [[nodiscard]] constexpr bool messageGates() const noexcept { return false; }
  [[nodiscard]] constexpr bool blockResidualMixes() const noexcept { return false; }

  // The KV pages, which also hold a QSA indexer's pooled keys; a QSA target's
  // attention reads the blocks its indexer selects, in the value order that
  // reader takes. A sliding layer reads the slidingWindow - 1 keys before its
  // row's. DeepSeek-V4.1's hold each KV source's compressed groups instead: a
  // group's latent as the key of the place of the position that completes
  // it, its index key in that place's value, token-major, in BF16, which
  // holds their FP4 values exactly (fixedKvFormat).
  // DeepSeek-V4.1 压缩组默认以无损打包 FP4（Format::Fp4Packed，64 KiB/页）存储；
  // 设 packedFp4=false（SPLASH_DS41_KV_FP4_PACKED=0）可退回 256 KiB BF16 页对照。
  [[nodiscard]] constexpr kv::Layout kvLayout(bool packedFp4 = true) const noexcept {
    if (deepseek.present())
      return {.attentionLayers = deepseekKvSources(),
              .kvHeads = 1,
              .headDimension = attentionHeadDimension,
              .format = packedFp4 ? kv::Format::Fp4Packed : kv::Format::BFloat16,
              .valuesTokenMajor = true};
    const kv::Reads reads = hasIndexer() ? kv::Reads::SelectedBlocks : kv::Reads::EveryPage;
    return {.attentionLayers = attentionLayerCount(),
            .kvHeads = attentionKvHeads,
            .headDimension = attentionHeadDimension,
            .indexDimension = indexerHeadDimension,
            .valuesTokenMajor = kv::valuesTokenMajorFor(reads),
            .windowTokens = slidingWindow ? slidingWindow - 1 : 0,
            .windowedLayers = slidingLayers,
            .reads = reads};
  }
  // The GDN layers' state and, after it in a cell, a PLE convolution's
  // history and the QSA indexer's pending keys; DeepSeek-V4.1's windows and
  // open groups alone.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    if (deepseek.present()) return {.auxiliaryBytes = deepseekWindowBytes() + deepseekOpenGroupBytes()};
    return {.layers = gdnLayerCount(),
            .convolutionHistory = gdnLayerCount() ? kGdnConvolutionTaps - 1 : 0,
            .convolutionChannels = convolutionDimension,
            .recurrentGroups = gdnValueHeads,
            .recurrentRows = gdnHeadDimension,
            .recurrentColumns = gdnHeadDimension,
            .auxiliaryBytes = pleHistoryBytes() + indexerPendingBytes()};
  }
  // Whether its KV pages take the format kvLayout gives them rather than the
  // runtime's (--kv-format): DeepSeek-V4.1's BF16.
  [[nodiscard]] constexpr bool fixedKvFormat() const noexcept { return deepseek.present(); }
  bool operator==(const QwenHybridLayout &) const = default;
};

} // namespace splash::model
