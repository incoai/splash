#pragma once

#include "Model.hpp"
#include "StateLayout.hpp"
#include "WeightMemory.hpp"
#include "WeightStore.hpp"
#include "metal/abi/DraftAttention.h"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <array>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace splash::model {

struct DFlashDraftRingLayer final {
  // K is [head][ring_position][dimension].
  metal::MetalBuffer keys;
  // V is [head][dimension][ring_position].
  metal::MetalBuffer values;
};

// A lane's draft rings: every draft layer's keys and values of the last
// SPLASH_DRAFT_SLIDING_WINDOW positions, which its decode attends to. Cached
// states keep their context window (DFlashContextWindow) instead.
class DFlashDraftRing final {
public:
  DFlashDraftRing(metal::MetalBackend &backend,
                  std::shared_ptr<StateAllocationTracker> tracker,
                  DraftStateLayout layout,
                  std::string_view label);
  ~DFlashDraftRing();
  DFlashDraftRing(const DFlashDraftRing &) = delete;
  DFlashDraftRing &operator=(const DFlashDraftRing &) = delete;

  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &layers() const noexcept {
    return layers_;
  }

private:
  std::shared_ptr<StateAllocationTracker> tracker_;
  std::vector<DFlashDraftRingLayer> layers_;
  uint64_t actualAllocatedBytes_ = 0;
};

// The context window of a lane or a cached state: the context rows the
// rings' keys and values are computed from (DraftStateLayout::windowBytes),
// which a cached state keeps in place of the rings.
class DFlashContextWindow final {
public:
  DFlashContextWindow(metal::MetalBackend &backend,
                      std::shared_ptr<StateAllocationTracker> tracker,
                      DraftStateLayout layout, std::string_view label);
  ~DFlashContextWindow();
  DFlashContextWindow(const DFlashContextWindow &) = delete;
  DFlashContextWindow &operator=(const DFlashContextWindow &) = delete;

  [[nodiscard]] const metal::MetalBuffer &buffer() const noexcept { return buffer_; }

private:
  std::shared_ptr<StateAllocationTracker> tracker_;
  metal::MetalBuffer buffer_;
  uint64_t actualAllocatedBytes_ = 0;
};

// The block drafts of the DFlash family Splash serves, as a checkpoint's
// architectures name them (ModelDescriptor.mm readDraftLayout). Both read
// their target's rows into every layer's keys and values and draft a block
// of rows from the anchor and mask tokens through attention and SiLU MLP
// layers, and both score each proposal position's 16 candidates after each
// of its predecessor's (ops::DraftSelector). They differ in what passes a
// row's features to the next row: DFlash2's dynamic convolutions around each
// attention and MLP, its block rows attending each other both ways (or
// causally, as RadixArk's Qwen4-35B-A3B draft), and a
// selector's codebooks for the candidates' edges; DSpine's code bridge after
// each layer (ops::DraftBridge), its block rows attending those before them,
// and the edges of its last write redone with each predecessor candidate.
enum class DraftKind : uint8_t { DFlash2, DSpine };

// The dimensions of a draft, as its checkpoint's config.json gives them
// (ModelDescriptor.mm readDraftLayout): its attention heads one of the pairs
// the kernels are built for, causal or not, and its kind's selector or bridge
// theirs; its layers, intermediate size, rotary base and the target layers it
// reads are its own, and its hidden size and vocabulary its target's.
struct DFlashDraftLayout final {
  DraftKind kind = DraftKind::DFlash2;
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t dynamicSize = 0;
  uint32_t qkvSize = 0;
  uint32_t attentionSize = 0;
  uint32_t intermediateSize = 0;
  uint32_t attentionHeadDimension = 0;
  float rotaryTheta = 0.0F;
  // A DFlash2 draft's selector rank, 0 for DSpine; a DSpine draft's code
  // bridge (SPLASH_DRAFT_BRIDGE_CODE, SPLASH_DRAFT_BRIDGE_RANK), 0 for
  // DFlash2. A DSpine draft's dynamicSize is 0: it has no convolutions.
  uint32_t selectorRank = 0;
  uint32_t codeSize = 0;
  uint32_t bridgeRank = 0;
  uint32_t kvHeads = 0;
  // Whether a block row attends only the block rows up to its own
  // (is_causal), as RadixArk's Qwen4-35B-A3B draft and every DSpine draft
  // were trained, or all of them, as the incoai DFlash2 drafts were.
  bool causalAttention = false;
  // The target layer ids whose rows the draft reads, ascending, as its
  // target's family names them (QwenTargetDimensions::draftReadsLayerInputs,
  // draftReadsNextMix):
  // the first targetLayerCount of targetLayers, targetHiddenSize() values a
  // row.
  std::array<uint32_t, ExecutionLimits::maximumDraftTargetLayers> targetLayers{};
  uint32_t targetLayerCount = 0;

  [[nodiscard]] constexpr DraftStateLayout stateLayout() const noexcept {
    return {layers, kvHeads, attentionHeadDimension, hiddenSize, kind == DraftKind::DSpine};
  }
  [[nodiscard]] constexpr std::span<const uint32_t> targetLayerIds() const noexcept {
    return {targetLayers.data(), targetLayerCount};
  }
  // A row of the target rows it reads: one of hiddenSize values per layer.
  [[nodiscard]] constexpr uint32_t targetHiddenSize() const noexcept { return hiddenSize * targetLayerCount; }
  [[nodiscard]] constexpr ops::DraftAttentionShape attentionShape() const noexcept {
    return {hiddenSize, dynamicSize, qkvSize, attentionSize,
            attentionSize / attentionHeadDimension, kvHeads,
            attentionHeadDimension, causalAttention, kind == DraftKind::DSpine};
  }
  // The key and value columns of the fused QKV projection, all the context
  // writers read.
  [[nodiscard]] constexpr uint32_t contextKvSize() const noexcept {
    return qkvSize - attentionSize;
  }

  bool operator==(const DFlashDraftLayout &) const = default;
};

// A DFlash2 draft's attention heads, as its config states them
// (num_attention_heads, num_key_value_heads, is_causal): by default the draft
// kernels' first pair, every block row seeing every other. A DSpine draft's
// are the first pair, causal.
struct DraftAttentionHeads final {
  uint32_t query = SPLASH_DRAFT_QUERY_HEADS;
  uint32_t kv = SPLASH_DRAFT_KV_HEADS;
  bool causal = false;
};

// The layout of a draft of `kind` of a target of `hiddenSize` and
// `vocabularySize` with `layers` (at least one) layers of `intermediateSize`
// (a positive multiple of 64), rotary base `rotaryTheta` (positive), reading
// the target's layers `targetLayers` (ascending, 1 to
// ExecutionLimits::maximumDraftTargetLayers), with attention `heads` (a pair
// the kernels are built for; a DSpine draft's the first, causal): its kind's
// selector or bridge is the kernels'.
[[nodiscard]] DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                                            uint32_t intermediateSize, float rotaryTheta,
                                            std::span<const uint32_t> targetLayers,
                                            DraftAttentionHeads heads = {},
                                            DraftKind kind = DraftKind::DFlash2);
// The layout of a draft of `kind` with its kind's default heads: DFlash2's
// the kernels' first pair, DSpine's that pair, causal.
[[nodiscard]] DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                                            uint32_t intermediateSize, float rotaryTheta,
                                            std::span<const uint32_t> targetLayers, DraftKind kind);

struct DFlashDecodeBuffers final {
  ops::LinearScratch linearScratch{};
  std::array<metal::MetalBuffer, 2> hidden;
  metal::MetalBuffer normalized;
  metal::MetalBuffer dynamic;
  metal::MetalBuffer convolved;
  metal::MetalBuffer proposalQkv;
  metal::MetalBuffer attention;
  metal::MetalBuffer projected;
  metal::MetalBuffer residual;
  metal::MetalBuffer intermediate;
  metal::MetalBuffer finalHidden;
  metal::MetalBuffer logits;
  metal::MetalBuffer selectorHidden;
  // A DSpine draft's bridge (DFlashBridgeBuffers), whose last layer's rows
  // the selection's edges read, and the edges' sender rows
  // (ops::DraftSenderEdges); none for DFlash2.
  metal::MetalBuffer bridgeRms;
  metal::MetalBuffer bridgeCodes;
  metal::MetalBuffer bridgePacked;
  metal::MetalBuffer bridgeMessage;
  metal::MetalBuffer senderCodes;
  metal::MetalBuffer senderValues;
  metal::MetalBuffer senderMessages;
  metal::MetalBuffer senderWritten;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer gateScratch;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentKeys;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentValues;
};

struct DFlashContextBuffers final {
  ops::LinearScratch linearScratch{};
  metal::MetalBuffer capturedTargetHidden;
  metal::MetalBuffer projected;
  metal::MetalBuffer hidden;
  metal::MetalBuffer contextKv;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  // Each lane's retained rows of its rows of the step, a mask
  // (acceptance's), and its rows of the step (SplashLaneRows, which the
  // step's proposer writes).
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentKeys;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentValues;
  // Each lane's context window, which keeps the rows the lane retained as
  // its rings do; none for a lane whose decode leaves its window behind
  // (Model::capturesInDecode).
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> windows;
};

struct DFlashPrefillSpan final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  std::span<const DFlashDraftRingLayer> ring;
  // The lane's context window, which keeps the span's context rows.
  metal::MetalBuffer window;
};

// Context rows of a span a prefill also stores in a cached state's context
// window: the rows below a state boundary inside the command
// (ModelBatchItem::stateCaptures), whose window the command's later rows
// overwrite in the lane's.
struct DFlashWindowCapture final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  metal::MetalBuffer window;
};

struct DFlashPrefillBuffers final {
  metal::MetalBuffer capturedTargetHidden;
  // What the context projections' plans take beside their buffers: split
  // partials and counters, a table they prepare (Linear::addProjection).
  ops::LinearScratch linearScratch;
  metal::MetalBuffer projected;
  metal::MetalBuffer hidden;
  metal::MetalBuffer contextKv;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
};

struct DFlashDraftLayerWeights final {
  ops::NormWeights inputNorm;
  metal::MetalBuffer attentionConvolution;
  ops::Projection attentionDynamic;
  ops::Projection qkvProjection;
  metal::MetalBuffer queryNorm;
  metal::MetalBuffer keyNorm;
  ops::Projection outputProjection;
  ops::NormWeights postAttentionNorm;
  metal::MetalBuffer mlpConvolution;
  ops::Projection mlpDynamic;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  // A DSpine layer's bridge (ops::DraftBridge): its read of each row's
  // output into a code, and its write of each row's message.
  ops::Projection bridgeRead;
  ops::Projection bridgeWrite;
};

struct DFlashDraftWeights final {
  DFlashDraftLayout layout;
  std::vector<DFlashDraftLayerWeights> layers;
  ops::Projection contextProjection;
  ops::NormWeights hiddenNorm;
  ops::NormWeights finalNorm;
  ops::Projection selectorProjection;
  metal::MetalBuffer predecessorCodebook;
  metal::MetalBuffer successorCodebook;
  // A DSpine draft's bridge: the projection of a code into its gate, its
  // predecessor gate and its predecessor value ([q; p; v], 3 x bridgeRank
  // rows) and the view of its last two (a predecessor candidate's p and v),
  // the gate's bias (BF16) and the codebook of the anchor codes (BF16
  // [vocabulary][codeSize]); and its sender table, each token's head row
  // through the final norm's weight and the last layer's write (BF16
  // [vocabulary][bridgeRank]), which DraftSenderTable computes from its
  // target's head.
  ops::Projection bridgeCode;
  ops::Projection bridgeSender;
  metal::MetalBuffer bridgeGateBias;
  metal::MetalBuffer bridgeCodebook;
  metal::MetalBuffer senderTable;
  // The mask token's BF16 embedding the checkpoint ships, or none
  // (kDraftMaskEmbedding).
  metal::MetalBuffer maskEmbedding;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

// A step's buffers of a DSpine layer's bridge (addDraftBridge): the layer's
// raw output rows, the rows it writes the bridge's output to, and its
// scratch, each a step's rows of the draft (lanes x SPLASH_DRAFT_QUERY_ROWS):
// normalized rows and written rows of the hidden size, the RMS of each row
// (fp32), codes of the code size, packed codes of three ranks and messages
// of one.
struct DFlashBridgeBuffers final {
  metal::MetalBuffer raw;
  metal::MetalBuffer output;
  metal::MetalBuffer normalized;
  metal::MetalBuffer rms;
  metal::MetalBuffer codes;
  metal::MetalBuffer packed;
  metal::MetalBuffer message;
  metal::MetalBuffer written;
  ops::LinearScratch scratch{};
};

// The buffers a sender table's build takes beside the table: the draft
// linear's scratch, the identity, the last write's columns and the head's
// outputs of 32 of them at a time. 20.7 MiB for a 27B's draft on a 40-core
// Apple10 GPU, 15.2 MiB of them the outputs.
struct SenderTableBuffers final {
  ops::LinearScratch scratch;
  metal::MetalBuffer identity;
  metal::MetalBuffer columns;
  metal::MetalBuffer outputs;
};
// The shape of a DSpine draft's last write as its loader reads it.
[[nodiscard]] ops::ProjectionShape bridgeWriteShape(const DFlashDraftLayout &layout);
// SenderTableBuffers' bytes for a draft of `layout` over a head of `head`'s
// shape, which the draft holds as weights (plannedDraftBytes).
[[nodiscard]] uint64_t senderTableBuildBytes(const ops::ExecutionPlans &operators, const DFlashDraftLayout &layout,
                                             const ops::ProjectionShape &head);
[[nodiscard]] SenderTableBuffers allocateSenderTableBuffers(metal::MetalBackend &backend,
                                                            const ops::ExecutionPlans &operators,
                                                            const DFlashDraftWeights &weights,
                                                            const ops::Projection &head);

// Fills a DSpine draft's sender table from its target's `head`: each token's
// head row through the final norm's weight and the last layer's write, the
// head's projection of the write's columns scaled by that weight, on the
// draft's plans, in `buffers`. It waits for the GPU: 1.3 TFLOP for a 27B's
// draft (512 x 248,320 x 5,120 multiply-adds), 42 ms on a 40-core Apple10 GPU
// over a Q8_0 head (136 ms the first time).
void buildSenderTable(metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                      const DFlashDraftWeights &weights, const ops::Projection &head,
                      const SenderTableBuffers &buffers);

// A DSpine draft's sender table as memory the engine gives back while idle
// (engine::ReleasableMemory): the table and its build's buffers, built when
// made, given back whole, and built again from the head on a restore, after
// the images' (the head's and the draft's), which it reads. A restore thus
// takes back no more than the release gave, which the engine's admission
// funds, though its arenas and cache have grown since the start; its build
// runs on the engine's thread (42 ms for a 27B's draft). Scoring the head's
// rows a step instead would need a gather of every quantized format's
// planes, which no kernel has.
class DraftSenderTable final : public WeightMemory {
public:
  DraftSenderTable(metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                   const DFlashDraftWeights &weights, const ops::Projection &head);

  [[nodiscard]] bool released() const noexcept override { return released_; }
  void release() override;
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override;

private:
  // The table, then its build's buffers.
  [[nodiscard]] std::array<metal::MetalBuffer, 9> memory() const;

  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  const DFlashDraftWeights &weights_;
  const ops::Projection &head_;
  SenderTableBuffers buffers_;
  bool released_ = false;
};

// Layer `layer`'s bridge of a DSpine draft over a step whose lanes' anchors
// are `anchors` (ops::DraftBridge): its projections on `linear`, the draft's
// plans, in BF16 activations as the release's reference computes them. The
// buffers keep what the last layer's leaves for the edges of its proposals:
// each row's raw output, RMS, packed code and message.
void addDraftBridge(metal::CommandGraph &graph, const DFlashDraftWeights &weights, uint32_t layer,
                    const ops::Linear &linear, const DFlashBridgeBuffers &buffers, std::span<const uint32_t> anchors);

class DraftCheckpointLoader;

// Reads a draft from the images DraftCheckpointLoader writes from a DFlash2
// checkpoint.
[[nodiscard]] DFlashDraftWeights
loadDFlashDraftWeights(metal::MetalBackend &backend, DraftCheckpointLoader &files,
                       DFlashDraftLayout layout);

// A draft decode step (DFlashDraft::step): each lane's cache length and its
// tree, which grows from its anchor, and the one vocabulary the step proposes
// from, whose columns its head writes (DFlashDraft::addDecode) and its
// selection reads (addSelection).
struct DFlashDraftStep final {
  std::span<const uint32_t> cacheLengths;
  std::span<const ops::DraftTreeLane> lanes;
  ops::DraftVocabulary vocabulary;
};

// Builds the draft layer graph and its proposal selection
// (ops::DraftSelector) from batch buffers and persistent context; the
// target's sampling and acceptance policy remain outside the model. Its
// logits are its target's vocabulary head's, `head`, over the whole
// vocabulary or over `subset` (QwenTargetDimensions::draftVocabulary), a view
// of the head's rows that reads that share of its weights, with the head's
// finish, `finish` (QwenTargetDimensions::logitFinish): no candidate of the
// rows past its tokens, which a head padded past them drafts over its whole
// vocabulary to leave out, and its softcap on each candidate's score after
// the selector's edge, as DFlash2 trains a draft of a softcapped head. Its
// trees end at its target's stop tokens, `stopTokens` (ops::DraftSelector).
class DFlashDraft final {
public:
  DFlashDraft(const DFlashDraftWeights &weights, metal::MetalBackend &backend,
               const ops::ExecutionPlans &operators, const ops::Projection &head,
               ops::DraftVocabulary subset, ops::LogitFinishValues finish, ops::StopTokens stopTokens);

  // A lane's tokens that choose the vocabulary of its steps: the last of the
  // tokens it read and its anchor (vocabulary).
  static constexpr uint32_t kVocabularyWindow = 64;
  // The vocabulary a step proposes from: `subset` while each lane's last
  // kVocabularyWindow tokens, the tail of `tokens[lane]` and `anchors[lane]`,
  // lie in it, else the whole vocabulary ({}). A token outside it ends the
  // draft's proposals there (a lane's lookup chain alone may hold it), so
  // text that leaves it drafts over the whole vocabulary until a window
  // passes in it: on 1.6.2, whose cycles verified the draft's chain, French
  // text, a tenth of whose tokens lie past the Qwen families' subset, kept
  // 0.2% fewer tokens a cycle than over the whole vocabulary through a window
  // of 64 (1.2% through 32, 22% with no window), and English agent cycles
  // drafted 93-100% of theirs over the subset.
  [[nodiscard]] static ops::DraftVocabulary vocabulary(ops::DraftVocabulary subset,
                                                       std::span<const std::span<const uint32_t>> tokens,
                                                       std::span<const uint32_t> anchors);
  // The step of lanes of `cacheLengths` and the trees `lanes` whose tokens
  // before their anchors are `tokens`, over the vocabulary they choose of
  // this draft's subset (vocabulary).
  [[nodiscard]] DFlashDraftStep step(std::span<const uint32_t> cacheLengths,
                                     std::span<const std::span<const uint32_t>> tokens,
                                     std::span<const ops::DraftTreeLane> lanes) const;

  void addContextPrefill(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers, uint32_t rows,
                         std::span<const DFlashPrefillSpan> spans,
                         std::span<const DFlashWindowCapture> windowCaptures) const;
  // Computes the rings' keys and values of `rows` positions from
  // startPosition on again from the context window they were kept in, as
  // addContextPrefill writes them from their context rows. The rows pass
  // through the context buffers, and the RoPE tables must hold the rows'
  // positions.
  void addContextRebuild(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers,
                         const metal::MetalBuffer &window,
                         std::span<const DFlashDraftRingLayer> ring,
                         uint32_t rows, uint32_t startPosition) const;

  // A step's draft layers and its logits over its vocabulary, then its
  // proposals from them, whose edges a DSpine draft scores from the step's
  // decode buffers.
  void addDecode(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, const DFlashDraftStep &step) const;
  void addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                    const DFlashDecodeBuffers &decode, const DFlashDraftStep &step) const;
  // Sets each of `lanes` lanes' mask rows of the draft input `rows` (all but
  // its anchor's, row 0 of its draftQueryRows) to the mask embedding the
  // checkpoint ships; without one they keep the target table's row.
  void addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const;

  // A decode step's context rows (`step`, among the target's captured rows):
  // those each lane retained, in path order, to its rings from its start
  // position on, rotated by the lane's RoPE rows (its block's positions), and
  // to its window when it has one (DFlashContextBuffers::windows). Its
  // normalized rows stay in buffers.hidden, which a state the step captures
  // stores in its own window.
  void addContextCommit(metal::CommandGraph &graph,
                        DFlashContextBuffers buffers,
                        std::span<const uint32_t> startPositions,
                        const ops::StepRows &step) const;

private:
  // Each layer's context keys and values of the `rows` context rows in the
  // buffers' hidden rows, written to the spans' rings.
  void addContextKv(metal::CommandGraph &graph, const DFlashPrefillBuffers &buffers,
                    uint32_t rows, std::span<const DFlashPrefillSpan> spans) const;

  // The head of the logits over `vocabulary`.
  [[nodiscard]] const ops::Projection &head(ops::DraftVocabulary vocabulary) const;

  const DFlashDraftWeights &weights_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  ops::DraftSelector selector_;
  const ops::Projection &head_;
  ops::DraftVocabulary subset_;
  ops::LogitFinishValues finish_;
  // The head's rows of the subset's tokens.
  ops::Projection subsetHead_;
  // Each layer's key and value rows of its QKV projection, views of its
  // planes, which the context writers project with.
  std::vector<ops::Projection> contextKvProjections_;
};

} // namespace splash::model
