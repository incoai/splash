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

#include "ControlVector.hpp"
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
  // The control vector on its hyper-connection streams (--control-vector), if
  // any.
  std::optional<ControlVector> controlVector;
};

[[nodiscard]] Qwen4ExpWeights loadQwen4ExpWeights(metal::MetalBackend &backend, Qwen4ExpLayout layout,
                                                  const QwenTargetFiles &files);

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
