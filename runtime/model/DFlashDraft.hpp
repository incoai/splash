#pragma once

#include "Model.hpp"
#include "StateLayout.hpp"
#include "WeightStore.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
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
  // K is [head][slot][dimension]; sliding layers wrap modulo window, full layers are linear.
  metal::MetalBuffer keys;
  // V is [head][dimension][slot]; stride between dimensions is kvSlots.
  metal::MetalBuffer values;
  uint32_t kvSlots = SPLASH_DRAFT_SLIDING_WINDOW;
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

// The dimensions of a DFlash2 draft, as its checkpoint's config.json gives
// them (ModelDescriptor.mm readDraftLayout): its attention heads one of the
// pairs the kernels are built for, causal or not, and its selector theirs;
// its layers, intermediate size, rotary base and the target layers it reads
// are its own, and its hidden size and vocabulary its target's.
struct DFlashDraftLayout final {
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t dynamicSize = 0;
  uint32_t qkvSize = 0;
  uint32_t attentionSize = 0;
  uint32_t intermediateSize = 0;
  uint32_t attentionHeadDimension = 0;
  float rotaryTheta = 0.0F;
  uint32_t selectorRank = 0;
  uint32_t kvHeads = 0;
  // Whether a block row attends only the block rows up to its own
  // (is_causal), as Qwen4-35B-A3B's drafts were trained, or all of them, as
  // the other families' drafts were.
  bool causalAttention = false;
  // Bitmask of full_attention layers (bit l set => window == 0, linear KV of
  // fullKvSlots slots, bidirectional over the block). Default 0 = all sliding.
  uint64_t fullLayerMask = 0;
  uint32_t fullKvSlots = SPLASH_DRAFT_SLIDING_WINDOW;
  // Muse Glimmer's packed INT4 assistant stores the context, attention
  // and MLP projections as fractional_q4. Its convolutions and selector
  // keep their BF16 sources.
  bool fractionalQ4 = false;
  // The epsilon of its RMS norms, its target's
  // (QwenTargetDimensions::rmsEpsilon): its layers' and its final norms',
  // which its weights carry to their kernels (ops::NormWeights::epsilon), and
  // its attention's q and k norms', which its attention's shape carries
  // (attentionShape).
  double rmsEpsilon = SPLASH_RMS_EPSILON;
  // The target layer ids whose rows the draft reads, ascending, as its
  // target's family names them (QwenTargetDimensions::draftReadsLayerInputs,
  // draftReadsNextMix):
  // the first targetLayerCount of targetLayers, targetHiddenSize() values a
  // row.
  std::array<uint32_t, ExecutionLimits::maximumDraftTargetLayers> targetLayers{};
  uint32_t targetLayerCount = 0;

  // No DFlash2 draft: a family that may run without one (draftOptional)
  // loaded from a root without draft/ decodes with plain steps, a lane's rows
  // its anchor and its host chain, and the chains of its target's own MTP
  // drafter where it has one (ModelDescriptor::targetDrafter).
  [[nodiscard]] constexpr bool absent() const noexcept { return layers == 0; }
  [[nodiscard]] constexpr DraftStateLayout stateLayout() const noexcept {
    return {layers, kvHeads, attentionHeadDimension, hiddenSize, fullLayerMask,
            fullLayerMask ? fullKvSlots : uint32_t{SPLASH_DRAFT_SLIDING_WINDOW}};
  }
  [[nodiscard]] constexpr std::span<const uint32_t> targetLayerIds() const noexcept {
    return {targetLayers.data(), targetLayerCount};
  }
  // A row of the target rows it reads: one of hiddenSize values per layer.
  [[nodiscard]] constexpr uint32_t targetHiddenSize() const noexcept { return hiddenSize * targetLayerCount; }
  [[nodiscard]] constexpr bool isFullLayer(uint32_t layer) const noexcept {
    return layer < 64 && ((fullLayerMask >> layer) & 1ULL) != 0;
  }
  [[nodiscard]] constexpr DraftLayerWindowParams layerWindowParams(uint32_t layer) const noexcept {
    return isFullLayer(layer)
               ? DraftLayerWindowParams{0u, fullKvSlots}
               : DraftLayerWindowParams{SPLASH_DRAFT_SLIDING_WINDOW, SPLASH_DRAFT_SLIDING_WINDOW};
  }
  [[nodiscard]] constexpr ops::DraftAttentionShape attentionShape() const noexcept {
    return {hiddenSize, dynamicSize, qkvSize, attentionSize,
            attentionSize / attentionHeadDimension, kvHeads,
            attentionHeadDimension, causalAttention, rmsEpsilon};
  }
  [[nodiscard]] constexpr ops::DraftAttentionShape fullAttentionShape() const noexcept {
    return {hiddenSize, dynamicSize, qkvSize, attentionSize,
            attentionSize / attentionHeadDimension, kvHeads,
            attentionHeadDimension, false};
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
// kernels' first pair, every block row seeing every other.
struct DraftAttentionHeads final {
  uint32_t query = SPLASH_DRAFT_QUERY_HEADS;
  uint32_t kv = SPLASH_DRAFT_KV_HEADS;
  bool causal = false;
};

// The layout of a DFlash2 draft of a target of `hiddenSize` and
// `vocabularySize` with `layers` (at least one) layers of `intermediateSize`
// (a positive multiple of 64), rotary base `rotaryTheta` (positive), reading
// the target's layers `targetLayers` (ascending, 1 to
// ExecutionLimits::maximumDraftTargetLayers), with attention `heads` (a pair
// the kernels are built for) and norms of `rmsEpsilon`, its target's; its
// selector is the kernels'.
[[nodiscard]] DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                                            uint32_t intermediateSize, float rotaryTheta,
                                            std::span<const uint32_t> targetLayers,
                                            DraftAttentionHeads heads, double rmsEpsilon);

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
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer gateScratch;
  // Each layer's table of the lanes' key and value rings
  // (ops::DraftDecodeAttentionBuffers::rings): a table a layer, as one of
  // every layer's rings would pass the 512 addresses a table holds.
  std::vector<ops::LaneTable> rings;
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
  // Each layer's table of the lanes' key and value rings, which the commit
  // writes (DFlashDecodeBuffers::rings).
  std::vector<ops::LaneTable> rings;
  // Each lane's context window, which keeps the rows the lane retained as
  // its rings do; none where decode leaves the windows behind
  // (Model::capturesInDecode).
  std::vector<metal::MetalBuffer> windows;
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
  // The mask token's BF16 embedding the checkpoint ships, or none
  // (kDraftMaskEmbedding).
  metal::MetalBuffer maskEmbedding;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

class DraftCheckpointLoader;

// Reads a draft from the images DraftCheckpointLoader writes from a DFlash2
// checkpoint.
[[nodiscard]] DFlashDraftWeights
loadDFlashDraftWeights(metal::MetalBackend &backend, DraftCheckpointLoader &files,
                       DFlashDraftLayout layout);

// A draft decode step (DFlashDraft::step): each lane's cache length and its
// tree, which grows from its anchor; the lanes in the order of their rows in
// the head, those of a wider vocabulary first; and how many of them, the
// first in that order, propose from each of the draft's vocabularies or a
// wider one, the narrowest first. The head writes their logits so
// (DFlashDraft::addHead) and the selection reads them (addSelection).
struct DFlashDraftStep final {
  // A draft's vocabularies: the narrower subset, the subset and the whole.
  static constexpr uint32_t kVocabularies = 3;
  std::span<const uint32_t> cacheLengths;
  std::span<const ops::DraftTreeLane> lanes;
  std::array<uint8_t, ExecutionLimits::maximumBatchWidth> order{};
  std::array<uint32_t, kVocabularies> holding{};
};

// Builds the draft layer graph and its proposal selection
// (ops::DraftSelector) from batch buffers and persistent context; the
// target's sampling and acceptance policy remain outside the model. Its
// logits are its target's vocabulary head's, `head`: a lane's over the whole
// vocabulary, or over `subset` (QwenTargetDimensions::draftVocabulary) or its
// part `narrowSubset` while its own text stays in it. Every lane's rows run
// the narrowest vocabulary's rows of the head, and the lanes of a wider one
// the rows it adds too, so that a step reads the rest of the head's weights
// for those lanes alone, and a lane's vocabulary follows its own text,
// whatever the lanes beside it hold. The rounding of its logits still follows
// the step, whose rows pick the tiles the layers, the head and the selector's
// projection run on.
// The finish of its logits, `finish` (QwenTargetDimensions::draftLogitFinish),
// leaves no candidate of the rows past its head's tokens, which a head padded
// past them drafts over its whole vocabulary to leave out, and its softcap,
// its head's where its target's drafts take one, applies to each candidate's
// score after the selector's edge, as DFlash2 trains a draft of a softcapped
// head. Its trees end at its target's stop tokens, `stopTokens`
// (ops::DraftSelector).
// A head of an output keep-list's rows alone, whose tokens `kept` names, it
// proposes those tokens from, its columns mapped to them as the selector
// writes its candidates: the target's head finishes every other token to
// -infinity, so a draft of one would be refused.
class DFlashDraft final {
public:
  DFlashDraft(const DFlashDraftWeights &weights, metal::MetalBackend &backend,
               const ops::ExecutionPlans &operators, const ops::Projection &head,
               ops::DraftVocabulary subset, ops::LogitFinishValues finish, ops::StopTokens stopTokens,
               ops::DraftVocabulary narrowSubset = {}, ops::DraftColumnTokens kept = {});

  // A lane's tokens that choose the vocabulary of its steps: the last of the
  // tokens it read and its anchor (proposesFrom).
  static constexpr uint32_t kVocabularyWindow = 64;
  // Whether a lane's steps may propose from `vocabulary`: its last
  // kVocabularyWindow tokens, the tail of `tokens` and `anchor`, lie in it.
  // A token outside it ends the draft's proposals there (a lane's lookup
  // chain alone may hold it), so text that leaves it drafts over a wider one
  // until a window passes in it: on 1.6.2, whose cycles verified the draft's
  // chain, French text, a tenth of whose tokens lie past the Qwen families'
  // subset, kept 0.2% fewer tokens a cycle than over the whole vocabulary
  // through a window of 64 (1.2% through 32, 22% with no window), and English
  // agent cycles drafted 93-100% of theirs over the subset.
  [[nodiscard]] static bool proposesFrom(ops::DraftVocabulary vocabulary, std::span<const uint32_t> tokens,
                                         uint32_t anchor);
  // The step of lanes of `cacheLengths` and the trees `lanes` whose tokens
  // before their anchors are `tokens`, each over the narrowest of this
  // draft's vocabularies its own tokens lie in (proposesFrom).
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

  // A step's draft layers, of `lanes` lanes, over each lane's history up to
  // its cache length in `lengths`, which the host (ops::DraftAttention::
  // writeLengths) or the GPU (addAhead) writes before the step runs; they
  // read no lane's tokens or vocabulary: the layers' last hidden rows stay in
  // buffers.hidden for addHead.
  void addLayers(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, uint32_t lanes,
                 const metal::MetalBuffer &lengths) const;
  // The step's logits, each lane's over its vocabulary, and its selector's
  // rows, a row of each lane's proposal positions, from the layers' last
  // hidden rows (addLayers).
  void addHead(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, const DFlashDraftStep &step) const;
  void addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                    const DFlashDraftStep &step) const;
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

  // One of the draft's vocabularies, the narrowest first, and the rows of the
  // head of the tokens it adds to the one before it.
  struct Vocabulary final {
    ops::DraftVocabulary tokens;
    std::array<ops::Projection::RowRange, 2> added;
    ops::Projection head;
  };
  // Where a step's logits lie: a block of each vocabulary's head for the lanes
  // that hold it, one after another; and the floats of vocabulary `index`'s,
  // the rows its head stores.
  [[nodiscard]] ops::DraftLogits logits(const DFlashDraftStep &step) const;
  [[nodiscard]] uint64_t logitFloats(const DFlashDraftStep &step, size_t index) const;

  const DFlashDraftWeights &weights_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  ops::DraftSelector selector_;
  ops::LogitFinishValues finish_;
  // Their heads are planned as the subset's (ops::Projection::plannedAs),
  // whose arenas then hold them on every device: a draft whose vocabulary
  // adds more rows past its subset than the subset holds is refused at
  // construction.
  std::vector<Vocabulary> vocabularies_;
  // Each layer's key and value rows of its QKV projection, views of its
  // planes, which the context writers project with.
  std::vector<ops::Projection> contextKvProjections_;
};

} // namespace splash::model
