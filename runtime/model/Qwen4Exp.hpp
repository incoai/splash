#pragma once

// The Qwen4 architecture: Qwen3.8-Flash-Next (GGUF architecture qwen4exp,
// model type qwen4_exp) and Qwen4-35B-A3B (the same GGUF architecture, model
// type qwen4_moe), one layout of two families' sizes: the Qwen3.5 hybrid of
// GDN and gated full attention with a sparse MoE FFN, and three additions.
//  - Hyper-connections replace every norm: the residual is hyperConnections
//    parallel streams of hiddenSize values. Before each mixer and each FFN a mix
//    (Qwen4HyperWeights) normalizes every stream, gates it by a low-rank
//    projection of all of them and averages the streams into the block's
//    input; the block's output is added back to every stream scaled by its
//    own injection weight. A last mix without injection feeds the head; the
//    model has no output norm.
//  - QSA sparse attention: the full-attention layers attend, past the first
//    indexerTopBlocks blocks of indexerBlockTokens tokens, to the
//    indexerTopBlocks blocks an indexer scores highest and the current block.
//  - A PLE n-gram embedding feeds one GDN layer: the 2- and 3-gram hashes of
//    every token gather rows of a table of hundreds of millions of rows,
//    which gate a value added to every stream through a dilated convolution.
// Its weights load from a GGUF or an MLX checkpoint (model/SafetensorsImage.hpp).

#include "LayerLoop.hpp"
#include "Qwen4Loop.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/HyperConnection.h"
#include "metal/abi/NgramEmbedding.h"
#include "metal/abi/RoPE.h"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

struct Qwen4ExpLayout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture, which
  // Qwen4-35B-A3B's GGUFs share while its checkpoints name qwen4_moe_text;
  // an MLX checkpoint of it loads too.
  static constexpr std::string_view modelType = "qwen4_exp_text";
  static constexpr std::array<std::string_view, 1> otherModelTypes{"qwen4_moe_text"};
  static constexpr std::string_view ggufArchitecture = "qwen4exp";
  // The PLE n-gram hash's end-of-sequence token, the first stop token, which
  // cuts an n-gram short; and the token it reads at every position of an
  // image, which a prompt holds there (<|image_pad|>, server/frontend.py). A
  // GGUF states both (ple.eos_token_id, ple.image_token_id).
  uint32_t pleEosToken = stopTokens.ids[0];
  uint32_t pleImageToken = 248056;
  // The seed of the PLE hash's multipliers (qwen4PleMultipliers): the
  // reference's config seed, whose default (1234) every release keeps and no
  // config.json states.
  uint64_t pleSeed = 1234;
  // A loop adapter's loop (model/Qwen4Loop.hpp, withLoop): layers
  // loopFirstLayer to loopEndLayer - 1 run loopPasses times a token, and in
  // every pass after the first its mixers adjust the inputs of the weight
  // layers loopMixerLayers names (a bit each). Without one a single pass,
  // whose `layers` are its weight layers; with one, `layers` are its layer
  // applications (loop()), which the runtime's KV and state follow, while
  // its weights load as weightLayout()'s.
  uint32_t loopFirstLayer = 0;
  uint32_t loopEndLayer = 0;
  uint32_t loopPasses = 1;
  uint64_t loopMixerLayers = 0;
  // LoopCD-Hidden after the final core pass: extrapolates the final exit
  // streams against pass 0 (First) or pass loopPasses - 2 (Prev) when nonzero.
  float loopCdOmega = 0.0F;
  LoopCdRef loopCdRef = LoopCdRef::First;

  // Qwen3.8-Flash-Next's, its first family (kFamilies).
  constexpr Qwen4ExpLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 48,
                          .hiddenSize = 2560,
                          .vocabularySize = 248320,
                          // qkv 10240 | z 6144 | beta, alpha 96, to whole 64-column tiles.
                          .packedGdnWidth = 16512,
                          .packedFullWidth = 13312,
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 48,
                          .gdnHeadDimension = 128,
                          .gdnSigmoidGate = true,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 256,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.454F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248077,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .experts = 512,
                          .expertsPerToken = 10,
                          .expertIntermediateSize = 640,
                          .hyperConnections = 4,
                          .hyperRank = 320,
                          .indexerHeads = 4,
                          .indexerHeadDimension = 128,
                          .indexerTopBlocks = 512,
                          .indexerBlockTokens = 4,
                          .pleLayer = 1,
                          .pleNgram = 3,
                          .pleHeadsPerNgram = 8,
                          .pleHeadDimension = 160,
                          .pleConvolutionTaps = 4},
                         "Qwen3.8-Flash-Next"} {}
  // A family of the architecture.
  constexpr explicit Qwen4ExpLayout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const Qwen4ExpLayout &) const = default;

  [[nodiscard]] constexpr bool looped() const noexcept { return loopPasses > 1; }
  [[nodiscard]] constexpr bool loopCd() const noexcept { return looped() && loopCdOmega != 0.0F; }
  // Pass 0 and pass T - 2 coincide when T == 2, and loopExit already holds
  // pass T - 2's exit streams through the final pass; a carried copy of
  // pass 0 is needed only for First when T >= 3.
  [[nodiscard]] constexpr bool loopCdSavesFirst() const noexcept {
    return loopCd() && loopPasses >= 3 && loopCdRef == LoopCdRef::First;
  }
  [[nodiscard]] constexpr uint32_t weightLayers() const noexcept {
    return layers - (loopPasses - 1) * (loopEndLayer - loopFirstLayer);
  }
  [[nodiscard]] constexpr LayerLoop loop() const noexcept {
    return {weightLayers(), loopFirstLayer, loopEndLayer, loopPasses};
  }
  // Whether a loop of layers first to end - 1 over `passes` passes, with
  // mixers before `mixers`, fits a layout without one: whole periods of
  // attention layers, so that every application attends as its weight layer
  // does; after the PLE layer, whose history a pass would advance again; and
  // its mixers inside it.
  [[nodiscard]] constexpr bool loopFits(uint32_t first, uint32_t end, uint32_t passes,
                                        uint64_t mixers) const noexcept {
    const uint64_t below = [](uint32_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }(end);
    const uint64_t inside = first >= 64 ? 0 : below & ~((uint64_t{1} << first) - 1);
    return !looped() && passes >= 2 && first < end && end <= layers && first < 64 && fullAttentionPeriod &&
           (end - first) % fullAttentionPeriod == 0 && (!pleNgram || pleLayer < first) && (mixers & ~inside) == 0;
  }
  [[nodiscard]] constexpr Qwen4ExpLayout withLoop(uint32_t first, uint32_t end, uint32_t passes,
                                                  uint64_t mixers, float cdOmega = 0.0F,
                                                  LoopCdRef cdRef = LoopCdRef::First) const noexcept {
    Qwen4ExpLayout looped = *this;
    looped.layers = layers + (passes - 1) * (end - first);
    looped.loopFirstLayer = first;
    looped.loopEndLayer = end;
    looped.loopPasses = passes;
    looped.loopMixerLayers = mixers;
    looped.loopCdOmega = cdOmega == 0.0F ? 0.0F : cdOmega;
    looped.loopCdRef = cdRef;
    return looped;
  }
  // The layout its weights load as: its own without the loop.
  [[nodiscard]] constexpr Qwen4ExpLayout weightLayout() const noexcept {
    Qwen4ExpLayout base = *this;
    base.layers = weightLayers();
    base.loopFirstLayer = base.loopEndLayer = 0;
    base.loopPasses = 1;
    base.loopMixerLayers = 0;
    base.loopCdOmega = 0.0F;
    base.loopCdRef = LoopCdRef::First;
    return base;
  }
};

// Qwen4-35B-A3B: Qwen3.6-35B-A3B's sizes in the Qwen4 architecture, whose
// native window is the runtime's (SPLASH_MAXIMUM_CONTEXT_TOKENS), which YaRN
// does not stretch. Its DFlash2 draft (RadixArk's) reads at each id the mix
// the next layer's mixer reads, as SGLang's capture of it records
// (draftReadsNextMix); Flash-Next's reads each layer's stream mean.
inline constexpr Qwen4ExpLayout kQwen4_35BLayout{
    QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                      .yarnContextTokens = 0,
                      .layers = 40,
                      .hiddenSize = 2048,
                      .vocabularySize = 248320,
                      // qkv 8192 | z 4096 | beta, alpha 64, packed as Qwen3.6-35B-A3B's
                      // rows are, whose GDN kernels it runs (ops::GDN kCompiledGdn _vh32).
                      .packedGdnWidth = 12544,
                      .packedFullWidth = 9216,
                      .convolutionDimension = 8192,
                      .gdnKeyHeads = 16,
                      .gdnValueHeads = 32,
                      .gdnHeadDimension = 128,
                      .gdnSigmoidGate = true,
                      .attentionWidth = 4096,
                      .attentionQueryHeads = 16,
                      .attentionKvHeads = 2,
                      .attentionHeadDimension = 256,
                      .float32NormsOnly = true,
                      // Its release's q and k norms store 0.490 below theirs.
                      .attentionNormMean = 1.490F,
                      .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                      .rotaryTheta = 10'000'000.0F,
                      .fullAttentionPeriod = 4,
                      .maskToken = 248077,
                      .stopTokens = {248044, 248046},
                      .draftVocabulary = kQwenDraftVocabulary,
                      // RadixArk's draft reads the next layer's mix of each id.
                      .draftReadsNextMix = true,
                      .ffnKind = QwenFfnKind::SparseMoe,
                      .experts = 256,
                      .expertsPerToken = 8,
                      .expertIntermediateSize = 512,
                      .hyperConnections = 4,
                      .hyperRank = 256,
                      .indexerHeads = 4,
                      .indexerHeadDimension = 128,
                      .indexerTopBlocks = 512,
                      .indexerBlockTokens = 4,
                      .pleLayer = 1,
                      .pleNgram = 3,
                      .pleHeadsPerNgram = 8,
                      .pleHeadDimension = 128,
                      .pleConvolutionTaps = 4,
                      // Its int8-activation paths gain its GGUFs nothing, and move
                      // its logits most of any precision option.
                      .activations = ops::Int8Activations::Off},
                     "Qwen4-35B-A3B"}};

// The families' kernels are compiled for their shapes: the hyper-connection
// norm's streams and widths, the n-gram hash's n-grams and heads, and the QSA
// indexer's heads, head width and blocks, which are the sparse attention's.
constexpr bool compiledForQwen4Kernels(const Qwen4ExpLayout &layout) {
  return layout.hyperConnections == HYPER_CONNECTION_MAXIMUM_STREAMS &&
         hyper_connection_norm_compiled(layout.hiddenSize) && layout.pleNgram <= NGRAM_EMBEDDING_MAXIMUM_NGRAM &&
         layout.pleHeads() <= NGRAM_EMBEDDING_MAXIMUM_HEADS && layout.indexerHeads == BLOCK_INDEXER_HEADS &&
         layout.indexerHeadDimension == BLOCK_INDEXER_DIMENSION && layout.indexerBlockTokens == BLOCK_INDEXER_BLOCK;
}
static_assert(compiledForQwen4Kernels(Qwen4ExpLayout{}) && compiledForQwen4Kernels(kQwen4_35BLayout),
              "the hyper-connection, n-gram and QSA kernels are compiled for each Qwen4 family's shape");

// Looped-Qwen4-35B-A3B's loop: layers 12-27 three times a token, 72
// applications whose last pass's outputs the layers after read, attending
// as their weight layers do; its weights Qwen4-35B-A3B's.
static_assert([] {
  constexpr uint64_t mixers = uint64_t{1} << 15 | uint64_t{1} << 19 | uint64_t{1} << 23 | uint64_t{1} << 27;
  static_assert(kQwen4_35BLayout.loopFits(12, 28, 3, mixers) && kQwen4_35BLayout.loop().applications() == 40);
  constexpr Qwen4ExpLayout looped = kQwen4_35BLayout.withLoop(12, 28, 3, mixers);
  constexpr LayerLoop loop = looped.loop();
  for (uint32_t application = 0; application < looped.layers; ++application)
    if (looped.isFullAttentionLayer(application) != looped.isFullAttentionLayer(loop.weightLayer(application)))
      return false;
  return looped.layers == 72 && looped.weightLayout() == kQwen4_35BLayout && loop.weightLayer(28) == 12 &&
         loop.pass(59) == 2 && loop.weightLayer(60) == 28 && loop.lastApplication(19) == 51 &&
         loop.lastApplication(35) == 67 && looped.attentionLayerCount() == 18 && !looped.loopFits(12, 28, 3, mixers) &&
         !looped.loopCd() && !looped.loopCdSavesFirst() &&
         kQwen4_35BLayout.withLoop(12, 28, 3, mixers, 0.15F, LoopCdRef::First).loopCdSavesFirst() &&
         !kQwen4_35BLayout.withLoop(12, 28, 3, mixers, 0.15F, LoopCdRef::Prev).loopCdSavesFirst() &&
         !kQwen4_35BLayout.withLoop(12, 28, 2, mixers, 0.25F, LoopCdRef::First).loopCdSavesFirst();
}());

// The longest n-gram the PLE hash mixes (metal/abi/NgramEmbedding.h).
inline constexpr uint32_t kPleMaximumNgram = NGRAM_EMBEDDING_MAXIMUM_NGRAM;

// The hash of the PLE n-gram embedding, from the GGUF's metadata or a
// checkpoint's (model/Qwen4Exp.cpp readPleHash): the
// multiplier of each n-gram position (0 past pleNgram), each head's table
// rows and the table's rows.
struct Qwen4PleHash final {
  std::array<uint64_t, kPleMaximumNgram> multipliers{};
  std::vector<uint32_t> headOffsets;
  std::vector<uint32_t> headVocabularies;
  uint64_t tableRows = 0;
};

// The PLE hash's multipliers as the reference derives them (Qwen4's n-gram
// embedding, _build_layer_multipliers), its first pleNgram: for n-gram
// position i, 2 (splitmix64(pleSeed + 10007 l + 0x9E3779B97F4A7C15 (i + 1))
// mod h) + 1, h half the largest multiplier that keeps a token of the
// vocabulary times it below 2^63, l the PLE layer's index among the PLE
// layers (0: a layout has one). A checkpoint that keeps no hash buffers
// (mlx-community's Qwen4-35B-A3B conversions) has these, which equal the
// multipliers every Qwen4 GGUF states.
[[nodiscard]] std::vector<uint64_t> qwen4PleMultipliers(const Qwen4ExpLayout &layout);

// One hyper-connection mix of the streamWidth() values of the streams: their
// norm (streamWidth() F32 multipliers), the low-rank gate's down
// [hyperRank, streamWidth()] and up [streamWidth(), hyperRank] projections,
// and, for a mix that injects its block's output back, the injection weights
// [hyperConnections][streamWidth()] F32.
struct Qwen4HyperWeights final {
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
  metal::MetalBuffer inject;
};

// The QSA indexer of a full-attention layer: its query [heads * dim, hidden]
// and key [dim, hidden] projections (float tensors as the GGUF stores them,
// BF16 or F32) and their norms.
struct Qwen4IndexerWeights final {
  ops::Projection query;
  ops::Projection key;
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
};

// The PLE layer's projections of the gathered n-gram rows, its norms (each
// streamWidth() F32 multipliers) and its dilated convolution's taps
// ([streamWidth()][taps] F32: a channel's taps are adjacent).
struct Qwen4PleWeights final {
  ops::Projection key;
  ops::Projection value;
  ops::NormWeights keyNorm;
  ops::NormWeights queryNorm;
  ops::NormWeights convolutionNorm;
  metal::MetalBuffer convolution;
};

struct Qwen4ExpLayerWeights final {
  Qwen4HyperWeights mixerHyper;
  QwenMixerWeights mixer;
  std::optional<Qwen4IndexerWeights> indexer;
  Qwen4HyperWeights ffnHyper;
  ops::BlockMoeWeights ffn;
  std::optional<Qwen4PleWeights> ple;
};

struct Qwen4ExpWeights final : QwenTargetWeightsBase {
  Qwen4ExpLayout layout;
  std::vector<Qwen4ExpLayerWeights> layers;
  // The last mix, which feeds the head in place of a final norm.
  Qwen4HyperWeights finalHyper;
  // The PLE table's rows as stored, of pleHeadDimension values; empty when the
  // table streams from its file (--ple-memory), where streamedTable reads
  // the rows of pleFormat a step gathers.
  ops::EmbeddingWeights pleTable;
  uint32_t pleFormat = 0;
  Qwen4PleHash pleHash;
  // A looped layout's adapter (model/Qwen4Loop.hpp).
  std::optional<Qwen4LoopWeights> loop;
};

// With a looped layout, its adapter's weights too, from `adapter`.
[[nodiscard]] Qwen4ExpWeights loadQwen4ExpWeights(metal::MetalBackend &backend, Qwen4ExpLayout layout,
                                                  const QwenTargetFiles &files, Qwen4LoopFiles *adapter = nullptr);
// Its GGUF and checkpoint plans: its weight layers' (weightLayout()), whatever
// loop an adapter runs over them.
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Qwen4ExpLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Qwen4ExpLayout &layout);

// The family's target (model/Qwen4ExpTarget.hpp), whose prefill commands run
// up to `prefillChunks` chunks; the step scratch a target of its layout keeps
// itself, with the rows of a streamed PLE table of `tableRowBytes` each
// (zero: the table loads); and the projections its hyper-connection mixes,
// QSA indexers and PLE layer dispatch (qwenTargetGeometry).
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);
void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights);
// The rows of its PLE table, when it streams, that a step stages and the
// read-ahead may have queued (SparseRowStoreOptions::stageRows and
// prefetchRows; Qwen4Steps).
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Qwen4ExpLayout &layout);

} // namespace splash::model
