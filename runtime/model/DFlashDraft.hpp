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
#include <utility>
#include <vector>

namespace splash::model {

struct DFlashDraftRingLayer final {
  // K is [head][ring_position][dimension].
  metal::MetalBuffer keys;
  // V is [head][dimension][ring_position].
  metal::MetalBuffer values;
};

// One allocation of a lane's or a cached state, which `tracker` counts while it lives.
class StateAllocation final {
public:
  StateAllocation(metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker, uint64_t bytes,
                  std::string_view label)
      : tracker_(std::move(tracker)), buffer_(backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label)) {
    tracker_->bytes.fetch_add(buffer_.allocatedBytes(), std::memory_order_relaxed);
  }
  ~StateAllocation() { tracker_->bytes.fetch_sub(buffer_.allocatedBytes(), std::memory_order_relaxed); }
  StateAllocation(const StateAllocation &) = delete;
  StateAllocation &operator=(const StateAllocation &) = delete;

  [[nodiscard]] const metal::MetalBuffer &buffer() const noexcept { return buffer_; }

private:
  std::shared_ptr<StateAllocationTracker> tracker_;
  metal::MetalBuffer buffer_;
};

// A lane's draft rings: every draft layer's keys and values of the last SPLASH_DRAFT_SLIDING_WINDOW positions.
class DFlashDraftRing final {
public:
  DFlashDraftRing(metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
                  DraftStateLayout layout, std::string_view label);

  // The one allocation the layers view.
  [[nodiscard]] const metal::MetalBuffer &base() const noexcept { return base_.buffer(); }
  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &layers() const noexcept {
    return layers_;
  }

private:
  StateAllocation base_;
  std::vector<DFlashDraftRingLayer> layers_;
};

// The dimensions of a DFlash2 draft, from its checkpoint's config.json.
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
  // Whether a block row attends only the block rows up to its own (is_causal).
  bool causalAttention = false;
  // Muse Glimmer's packed INT4 assistant: its context, attention and MLP projections are fractional_q4.
  bool fractionalQ4 = false;
  double rmsEpsilon = SPLASH_RMS_EPSILON;
  uint32_t convTaps = SPLASH_DRAFT_CONVOLUTION_TAPS;
  // The rows of every block of a draft that drafts no shorter one (TensorFold's, 16), else SPLASH_DRAFT_QUERY_ROWS.
  uint32_t queryRows = SPLASH_DRAFT_QUERY_ROWS;
  // Bitmask of draft layers that omit rotary position embeddings on Q and K.
  uint32_t noRopeLayerMask = 0;
  // The target layers whose rows the draft reads, ascending: the first targetLayerCount.
  std::array<uint32_t, ExecutionLimits::maximumDraftTargetLayers> targetLayers{};
  uint32_t targetLayerCount = 0;
  uint32_t longestBlock = SPLASH_DRAFT_QUERY_ROWS;

  [[nodiscard]] constexpr DraftStateLayout stateLayout() const noexcept {
    return {layers, kvHeads, attentionHeadDimension, hiddenSize};
  }
  [[nodiscard]] constexpr std::span<const uint32_t> targetLayerIds() const noexcept {
    return {targetLayers.data(), targetLayerCount};
  }
  [[nodiscard]] constexpr uint32_t targetHiddenSize() const noexcept { return hiddenSize * targetLayerCount; }
  [[nodiscard]] constexpr ops::DraftAttentionShape
  attentionShape(uint32_t block = 0) const noexcept {
    return {hiddenSize, dynamicSize, qkvSize, attentionSize,
            attentionSize / attentionHeadDimension, kvHeads,
            attentionHeadDimension, causalAttention, rmsEpsilon, block ? block : queryRows, convTaps};
  }
  // The key and value columns of the fused QKV projection.
  [[nodiscard]] constexpr uint32_t contextKvSize() const noexcept {
    return qkvSize - attentionSize;
  }

  bool operator==(const DFlashDraftLayout &) const = default;
};

struct DraftAttentionHeads final {
  uint32_t query = SPLASH_DRAFT_QUERY_HEADS;
  uint32_t kv = SPLASH_DRAFT_KV_HEADS;
  bool causal = false;
  uint32_t longestBlock = SPLASH_DRAFT_QUERY_ROWS;
  uint32_t convTaps = SPLASH_DRAFT_CONVOLUTION_TAPS;
  uint32_t queryRows = SPLASH_DRAFT_QUERY_ROWS;
  uint32_t noRopeLayerMask = 0;
};

// Throws unless the FFN is whole groups of 64, the target layers ascend and the kernels are built for `heads`.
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
  // A table a layer: one table of every layer's rings would pass the 512 addresses a table holds.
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
  // Each lane's mask of the rows it retained, and its rows of the step (SplashLaneRows).
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  std::vector<ops::LaneTable> rings;
  // Each lane's context window; none where decode leaves the windows behind (Model::capturesInDecode).
  std::vector<metal::MetalBuffer> windows;
};

struct DFlashPrefillSpan final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  std::span<const DFlashDraftRingLayer> ring;
  metal::MetalBuffer window;
};

// Context rows below a state boundary inside a prefill command, also stored in the captured state's window.
struct DFlashWindowCapture final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  metal::MetalBuffer window;
};

struct DFlashPrefillBuffers final {
  metal::MetalBuffer capturedTargetHidden;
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
  // The mask token's BF16 embedding, or none.
  metal::MetalBuffer maskEmbedding;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

class DraftCheckpointLoader;

[[nodiscard]] DFlashDraftWeights
loadDFlashDraftWeights(metal::MetalBackend &backend, DraftCheckpointLoader &files,
                       DFlashDraftLayout layout);

// A decode step: the lanes' order in the head, a wider vocabulary's first, and how many propose from each vocabulary or
// a wider one, the narrowest first.
struct DFlashDraftStep final {
  static constexpr uint32_t kVocabularies = 3;
  std::span<const ops::DraftTreeLane> lanes;
  std::array<uint8_t, ExecutionLimits::maximumBatchWidth> order{};
  std::array<uint32_t, kVocabularies> holding{};
};

// The draft layers and their proposal selection. A lane's logits cover the narrowest of the vocabularies its own text
// stays in; the lanes of a wider one also run the head rows it adds.
class DFlashDraft final {
public:
  // `longestBlock`: the most rows a lone lane's block drafts here, at most the layout's.
  DFlashDraft(const DFlashDraftWeights &weights, uint32_t longestBlock, metal::MetalBackend &backend,
               const ops::ExecutionPlans &operators, const ops::Projection &head,
               ops::DraftVocabulary subset, ops::LogitFinishValues finish, ops::StopTokens stopTokens,
               ops::DraftVocabulary narrowSubset = {});

  static constexpr uint32_t kVocabularyWindow = 64;
  // Whether a lane's last kVocabularyWindow tokens, the tail of `tokens` and `anchor`, lie in `vocabulary`.
  [[nodiscard]] static bool proposesFrom(ops::DraftVocabulary vocabulary, std::span<const uint32_t> tokens,
                                         uint32_t anchor);
  // `tokens` are each lane's before its anchor.
  [[nodiscard]] DFlashDraftStep step(std::span<const std::span<const uint32_t>> tokens,
                                     std::span<const ops::DraftTreeLane> lanes) const;

  void addContextPrefill(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers, uint32_t rows,
                         std::span<const DFlashPrefillSpan> spans,
                         std::span<const DFlashWindowCapture> windowCaptures) const;
  // Recomputes the rings of `rows` positions from the context window; the RoPE tables must hold those positions.
  void addContextRebuild(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers,
                         const metal::MetalBuffer &window,
                         std::span<const DFlashDraftRingLayer> ring,
                         uint32_t rows, uint32_t startPosition) const;

  [[nodiscard]] uint32_t blockRows(uint32_t lanes) const noexcept {
    const uint32_t fixed = weights_.layout.queryRows;
    return fixed > SPLASH_DRAFT_QUERY_ROWS ? fixed : operators_.draftBlockRows(longestBlock_, lanes);
  }
  // The tokens a lane's block proposes. A draft of a fixed longer block (queryRows) proposes as many as one of
  // SPLASH_DRAFT_QUERY_ROWS, which its caller's buffers are sized for.
  [[nodiscard]] uint32_t proposals(uint32_t lanes) const noexcept {
    return weights_.layout.queryRows > SPLASH_DRAFT_QUERY_ROWS ? SPLASH_DRAFT_PROPOSAL_TOKENS : blockRows(lanes) - 1;
  }
  // `lengths` holds each lane's cache length, written before the step runs; the last rows stay in buffers.hidden.
  void addLayers(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, uint32_t lanes,
                 const metal::MetalBuffer &lengths) const;
  void addHead(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, const DFlashDraftStep &step) const;
  void addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                    const DFlashDraftStep &step) const;
  // Sets the draft input's rows past each lane's anchor to the checkpoint's mask embedding, if it ships one.
  void addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const;

  // Writes each lane's retained context rows, in path order, to its rings and window; normalized rows stay in
  // buffers.hidden.
  void addContextCommit(metal::CommandGraph &graph,
                        DFlashContextBuffers buffers,
                        std::span<const uint32_t> startPositions,
                        const ops::StepRows &step) const;

private:
  void addContextKv(metal::CommandGraph &graph, const DFlashPrefillBuffers &buffers,
                    uint32_t rows, std::span<const DFlashPrefillSpan> spans) const;

  // The narrowest first; `added` are the head's rows of the tokens it adds to the one before it.
  struct Vocabulary final {
    ops::DraftVocabulary tokens;
    std::array<ops::Projection::RowRange, 2> added;
    ops::Projection head;
  };
  // Logits lie in a block a vocabulary, one after another; logitFloats is the size of vocabulary `index`'s.
  [[nodiscard]] ops::DraftLogits logits(const DFlashDraftStep &step) const;
  [[nodiscard]] uint64_t logitFloats(const DFlashDraftStep &step, size_t index) const;

  const DFlashDraftWeights &weights_;
  uint32_t longestBlock_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  ops::DraftSelector selector_;
  ops::LogitFinishValues finish_;
  // Their heads are planned as the subset's (ops::Projection::plannedAs), so none may add more rows than it holds.
  std::vector<Vocabulary> vocabularies_;
  // Each layer's key and value rows of its QKV projection, views of its planes.
  std::vector<ops::Projection> contextKvProjections_;
};

} // namespace splash::model
