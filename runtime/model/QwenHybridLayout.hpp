#pragma once

#include "metal/abi/ExecutionGeometry.h"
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
#include <cmath>
#include <cstdint>
#include <string_view>

namespace splash::model {

enum class QwenFfnKind : uint8_t { Dense, SparseMoe };

// The tokens a DFlash2 draft of the Qwen families' vocabulary of 248,320
// proposes from while a lane's text stays in them: its first 148,288 tokens,
// those of English, code and Chinese (the rest of its scripts begin at
// 148,275), and its last 320, its chat, tool and thinking tokens (248,044 to
// 248,076); 59.8% of the vocabulary head's rows, whole 64-row tiles. Of the
// tokens Qwen3.8-27B and Qwen3.6-35B-A3B committed decoding agents, code and
// rewrites greedily, 99.98% lie in it; without its last tiles 1.0% would not,
// the agents' tool calls and turn ends, and a replay of the 27B's agent
// cycles puts what they would lose at 5.5% of their tokens.
inline constexpr ops::DraftVocabulary kQwenDraftVocabulary{148'288, 248'000};
// The subset a Qwen draft tries first: kQwenDraftVocabulary's first tokens
// below 95,724 hold every Latin-script and code token of them, and 95,724 to
// 148,274 are CJK alone (52,551 tokens). Its head is 96,064 rows, 35% fewer;
// a lane whose tokens leave it proposes from kQwenDraftVocabulary.
inline constexpr ops::DraftVocabulary kQwenNarrowDraftVocabulary{95'744, 248'000};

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
  // Whether that gate follows every query head's queries, the gates in the
  // heads' order ([q | gate], Muse Glimmer's), rather than each head's queries
  // ([q_h | gate_h]): the attention's kernels are compiled for one of the two
  // for a geometry (ops::PagedAttention::compiles).
  bool attentionGatesAfterQueries = false;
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
  // The epsilon of its RMS norms, x * rsqrt(mean(x^2) + epsilon) * w (a
  // config's rms_norm_eps, a GGUF's attention.layer_norm_rms_epsilon), which
  // its DFlash2 drafts' norms share (DFlashDraftLayout::rmsEpsilon): a
  // constant its norms' kernels are compiled for (ops::NormWeights::epsilon).
  // Its sources are held to it (validateTextConfig, the GGUF plans' metadata
  // checks), and its images' norms carry it to their kernels
  // (BlockTargetFormat::rmsEpsilon), never a value a source states.
  double rmsEpsilon = SPLASH_RMS_EPSILON;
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
  // The tokens its DFlash2 drafts propose from while a lane's text stays in
  // them (DFlashDraft::proposesFrom): the Qwen families' kQwenDraftVocabulary;
  // the whole vocabulary for a family whose vocabulary keeps no such block
  // (Flint's mixes its scripts through all its tokens: its first 98,304 hold
  // 98.1% of English text's tokens and 88.5% of Russian text's).
  ops::DraftVocabulary draftVocabulary{};
  // A narrower subset of draftVocabulary, which a lane's steps propose from
  // while its tokens lie in it (DFlashDraft::step), none for none.
  ops::DraftVocabulary narrowDraftVocabulary{};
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
  // Whether its head is its token table (tie_word_embeddings): the head's
  // projection reads the table's tensor, as a checkpoint of it holds no
  // other (no GGUF output.weight, no lm_head). Gemma 4's is.
  bool tiedEmbeddings = false;
  // Whether its DFlash2 drafts' scores take its head's softcap, as above;
  // else they take none, as the drafts of a softcapped head trained without
  // one do (Muse Glimmer's).
  bool draftSoftcap = true;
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
  // Whether a dense FFN's output adds to its residual as it is, or through a
  // post norm (Muse Glimmer's), which the Neural Engine's split of an FFN
  // then runs after its join (ops::AneFfn::End). False also holds the
  // residual stream in fp32 (residualElement), to which every sublayer must
  // then add through its post norm (ops::Normalization::addRmsResidual): no
  // projection's or combine's epilogue writes fp32 rows.
  bool ffnEndsOnResidual = true;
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
  // rounded to int8 where an int8-activation path takes them (ops::Int8Activations), or bf16 where the family's
  // layout sets it so, which states its reason there.
  ops::Int8Activations activations = ops::Int8Activations::On;
  // The KV formats its starts take (--kv-format, kv::FormatFacts): INT8 and
  // BF16, every family's, and a format its attention was trained with
  // (Qwen4-35B-A3B's NVFP4). Any other start stops (kvFormatRefusal).
  kv::Formats kvFormats = kv::kElementFormats;
  // Gemma 4's additions (model/Gemma4.hpp), which its family sets
  // and every other family leaves at these defaults, so that shared code
  // reads them only where the default means none (attentionGeometry,
  // requireQwenLayout, the GGUF planner's metadata check).
  //
  // A second attention geometry: the attention layers slidingLayers does not
  // name (Gemma's full layers) attend with fullAttentionQueryHeads query
  // heads over fullAttentionKvHeads KV heads of fullAttentionHeadDimension,
  // through a NeoX RoPE of fullAttentionRotaryPairs pairs over the whole head
  // (inverse frequency theta^(-i / pairs)) at base fullAttentionRotaryTheta,
  // of which only the first fullAttentionRotatedPairs rotate: the GGUF's
  // rope_freqs holds a factor per pair, 1 for those and 1e30 (a frequency of
  // 0, an exact identity) for the rest ("proportional" RoPE). With
  // fullAttentionSharedKv they have no v projection: their values are the k
  // projection's rows (K = V), normed apart from the keys (valueNorm). The
  // sliding layers keep the geometry above (attention*, rotary*), which the KV
  // pages store (kvLayout): the full layers' K/V is a view inside a sliding
  // layer's slot, so fullAttentionKvHeads *
  // fullAttentionHeadDimension is at most attentionKvHeads *
  // attentionHeadDimension. Zero head dimension: one geometry.
  uint32_t fullAttentionQueryHeads = 0;
  uint32_t fullAttentionKvHeads = 0;
  uint32_t fullAttentionHeadDimension = 0;
  uint32_t fullAttentionRotaryPairs = 0;
  uint32_t fullAttentionRotatedPairs = 0;
  float fullAttentionRotaryTheta = 0.0F;
  bool fullAttentionSharedKv = false;
  // Whether every attention layer's values take a weightless RMS norm (v_norm,
  // epsilon SPLASH_RMS_EPSILON) before they are stored.
  bool valueNorm = false;
  // The attention's score scale; 0 for 1 / sqrt(head dimension). Gemma's is
  // 1: its q and k norms carry the scale.
  float attentionScale = 0.0F;
  // Sandwich norms: a layer's mixer output takes an RMS norm
  // (post_attention_norm) before the residual adds it, and its FFN output
  // another (post_ffw_norm) before the residual adds it.
  bool sandwichNorms = false;
  // A dense FFN of intermediateSize beside every MoE block, in place of a
  // shared expert (sharedExpertSlices 0): it reads its own RMS norm of the
  // layer's residual (ffn_norm), the experts another (pre_ffw_norm_2), and
  // their outputs are normed apart (post_ffw_norm_1, post_ffw_norm_2) and
  // summed into the FFN's output.
  bool parallelDenseFfn = false;
  // Whether GELU (tanh approximation) gates every FFN, the dense one's and
  // the experts', gelu(gate) * up, in place of silu(gate) * up.
  bool geluFfn = false;
  // Whether the router reads its own input, not the experts': the weightless
  // RMS norm of the layer's residual times hiddenSize^-1/2 times a learned
  // vector (ffn_gate_inp.scale). Its routing is then a softmax over every
  // expert, the top expertsPerToken renormalized to sum 1, each expert's
  // output times its own scale (ffn_down_exps.scale, the down projection's
  // expert scales: ops::BlockMoeWeights::expertScales).
  bool routerInputScale = false;
  // Whether each layer's output, the whole residual, is multiplied by a
  // learned scalar of the layer (layer_output_scale) at the layer's end.
  bool layerOutputScale = false;
  // The factor the token table's rows are multiplied by as the first layer
  // reads them; 0 for 1. Gemma's sqrt(hiddenSize) rounded to bf16: 53.
  float embeddingScale = 0.0F;
  // The routed experts a token takes as served (--experts-per-token,
  // servedExperts), 0 for expertsPerToken, the model's own; with
  // expertWeightMass (--expert-weight-scale mass) their weights keep the
  // share of the model's own count's mass (ops::MoeShape::massRanks). Their
  // MoE blocks' shape takes them (moeBlockShape); the configs' checks the
  // model's count.
  uint32_t servedExpertsPerToken = 0;
  bool expertWeightMass = false;

  // One attention layer's geometry (attentionGeometry).
  struct AttentionGeometry final {
    uint32_t queryHeads = 0;
    uint32_t kvHeads = 0;
    uint32_t headDimension = 0;
    uint32_t rotaryPairs = 0;
    uint32_t rotatedPairs = 0;
    float rotaryTheta = 0.0F;
    // No v projection: the values are the k projection's rows.
    bool sharedKv = false;

    [[nodiscard]] constexpr uint32_t queryWidth() const noexcept { return queryHeads * headDimension; }
    [[nodiscard]] constexpr uint32_t kvWidth() const noexcept { return kvHeads * headDimension; }
    // The rows of its fused input projection without an output gate: q, k
    // and, unless shared, v.
    [[nodiscard]] constexpr uint32_t projectedWidth() const noexcept {
      return queryWidth() + (sharedKv ? 1 : 2) * kvWidth();
    }
    bool operator==(const AttentionGeometry &) const = default;
  };
  // Whether its attention layers take two geometries.
  [[nodiscard]] constexpr bool twoAttentionGeometries() const noexcept { return fullAttentionHeadDimension != 0; }
  // The geometry attention layer `attention` (the a-th) attends
  // in: the full one for a layer slidingLayers does not name, of a target of
  // two geometries; else the one every layer of every other family takes.
  [[nodiscard]] constexpr AttentionGeometry attentionGeometry(uint32_t attention) const noexcept {
    if (twoAttentionGeometries() && !(attention < 64 && (slidingLayers >> attention & 1)))
      return fullAttentionGeometry();
    return {attentionQueryHeads, attentionKvHeads, attentionHeadDimension, rotaryPairs, rotaryPairs, rotaryTheta,
            false};
  }
  // The second geometry's values (all zero for one geometry).
  [[nodiscard]] constexpr AttentionGeometry fullAttentionGeometry() const noexcept {
    return {fullAttentionQueryHeads, fullAttentionKvHeads, fullAttentionHeadDimension, fullAttentionRotaryPairs,
            fullAttentionRotatedPairs, fullAttentionRotaryTheta, fullAttentionSharedKv};
  }
  // Whether Splash applies a LoRA adapter's updates to its projections
  // (model/LoraAdapter.hpp): the adapter's modules are the projections of
  // the Qwen layers' mixers and FFNs, which Muse Glimmer's own layers hold
  // too, so a family whose layers hold others (Inkling-2-Mini's) takes none,
  // and a root that holds an adapter for it is refused (inspectModelRoot).
  bool loraAdapters = true;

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
  // The finish its DFlash2 drafts' logits take: its head's tokens, and its
  // softcap where they take it (draftSoftcap).
  [[nodiscard]] constexpr ops::LogitFinishValues draftLogitFinish() const noexcept {
    return {draftSoftcap ? logitSoftcap : 0.0F, tokens()};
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
  // which the loaded weights give (QwenTargetGeometry::moeShape).
  [[nodiscard]] constexpr ops::MoeShape moeBlockShape() const noexcept {
    return {.hiddenSize = hiddenSize,
            .experts = experts,
            .expertsPerToken = servedExpertsPerToken ? servedExpertsPerToken : expertsPerToken,
            .expertIntermediateSize = expertIntermediateSize,
            .router = moeRouter,
            .sharedSlices = sharedExpertSlices,
            .sharedGate = sharedExpertGate,
            .selectionBias = expertSelectionBias,
            .routedScale = expertRoutedScale,
            .gateSoftcap = expertGateSoftcap,
            .upSoftcap = expertUpSoftcap,
            // Gemma 4's experts are GELU-tanh gated (geluFfn).
            .activation = geluFfn ? ops::MoeActivation::GeluTanh : ops::MoeActivation::Silu,
            .massRanks = expertWeightMass && servedExpertsPerToken ? expertsPerToken : 0};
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
  // The element of the residual stream's rows, the rows between its
  // sublayers (QwenTargetPrefillBuffers::hidden), as the runtime's buffers
  // and copies of them hold it: fp32 for a family whose sublayers end in a
  // post norm (ffnEndsOnResidual false), which adds them to it in fp32
  // (ops::Normalization::addRmsResidual), rounding only the normed rows its
  // projections read (Muse Glimmer); bf16 for the others, which add theirs
  // in their projections' and combines' bf16 epilogues.
  [[nodiscard]] constexpr ops::FloatOutput residualElement() const noexcept {
    return ffnEndsOnResidual ? ops::FloatOutput::BFloat16 : ops::FloatOutput::Float32;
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
// Each architecture's target is compiled against it, and the kernel tests take
// the families' attention kernels from it.
struct QwenHybridLayout : QwenTargetDimensions {
  static constexpr bool flatConfig = false;
  // The text model types its checkpoints name beside modelType, which a
  // layout type whose families' checkpoints name others states (the Qwen4
  // families: qwen4_exp_text and qwen4_moe_text).
  static constexpr std::array<std::string_view, 0> otherModelTypes{};
  // The vision tower of the family's models, which an installation loads
  // unless it serves text only.
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Qwen;
  // Whether its image rows take the positions of their tokens, as its text
  // rows do, instead of M-RoPE's (t, h, w) over the image's merged grid, after
  // which its text rows' positions advance by the grid's longer side
  // (Runtime's ropePosition).
  static constexpr bool sequentialImagePositions = false;

  // The family's name, as the installer pairs its draft (install/families.py).
  std::string_view family;

  // Its layers attend through the shared attention: no variant of relative
  // attention.
  [[nodiscard]] constexpr std::array<ops::RelativeAttentionVariant, 0> relativeAttention() const noexcept {
    return {};
  }
  // Its layers run no message gates (ops::MessageGate), whose decode kernels
  // follow a step's rows (ops::ExecutionPlans::decodeRowClasses).
  [[nodiscard]] constexpr bool messageGates() const noexcept { return false; }

  // The KV pages, which also hold a QSA indexer's pooled keys; a QSA target's
  // attention reads the blocks its indexer selects, in the value order that
  // reader takes. A sliding layer reads the slidingWindow - 1 keys before its
  // row's.
  [[nodiscard]] constexpr kv::Layout kvLayout() const noexcept {
    const kv::Reads reads = hasIndexer() ? kv::Reads::SelectedBlocks : kv::Reads::EveryPage;
    return {.attentionLayers = attentionLayerCount(),
            .kvHeads = attentionKvHeads,
            .headDimension = attentionHeadDimension,
            .indexDimension = indexerHeadDimension,
            .valuesTokenMajor = kv::valuesTokenMajorFor(reads),
            .windowTokens = slidingWindow ? slidingWindow - 1 : 0,
            .windowedLayers = slidingLayers,
            .reads = reads,
            // A second geometry's layers (Gemma 4's full layers,
            // those of the base page) store it as a view in their slots.
            .baseKvHeads = fullAttentionKvHeads,
            .baseHeadDimension = fullAttentionHeadDimension};
  }
  // The GDN layers' state and, after it in a cell, a PLE convolution's
  // history and the QSA indexer's pending keys.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    return {.layers = gdnLayerCount(),
            .convolutionHistory = gdnLayerCount() ? kGdnConvolutionTaps - 1 : 0,
            .convolutionChannels = convolutionDimension,
            .recurrentGroups = gdnValueHeads,
            .recurrentRows = gdnHeadDimension,
            .recurrentColumns = gdnHeadDimension,
            .auxiliaryBytes = pleHistoryBytes() + indexerPendingBytes()};
  }
  bool operator==(const QwenHybridLayout &) const = default;
};

} // namespace splash::model
