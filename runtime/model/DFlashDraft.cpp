#include "DFlashDraft.hpp"
#include "Checked.hpp"
#include "DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "ops/Embedding.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

void requireLayout(const DFlashDraftLayout &layout) {
  if (!layout.layers || !layout.hiddenSize || !layout.vocabularySize ||
      !layout.dynamicSize || !layout.qkvSize || !layout.attentionSize ||
      !layout.intermediateSize || !layout.attentionHeadDimension ||
      !(layout.rotaryTheta > 0.0F) || !(layout.rmsEpsilon > 0.0) ||
      !layout.targetLayerCount || !layout.selectorRank ||
      !layout.kvHeads || !layout.convTaps || !layout.queryRows) {
    throw WeightStoreError("DFlash draft layout contains a zero dimension");
  }
  if (layout.convTaps != 2u && layout.convTaps != 4u) {
    throw WeightStoreError("draft convolution kernels are compiled for 2 or 4 taps");
  }
  if (layout.selectorRank != SPLASH_DRAFT_SELECTOR_RANK) {
    throw WeightStoreError("draft selector kernels are compiled for rank " +
                           std::to_string(SPLASH_DRAFT_SELECTOR_RANK));
  }
}

constexpr bool layerUsesRope(uint32_t noRopeLayerMask, uint32_t layer) noexcept {
  return layer >= 32u || ((noRopeLayerMask >> layer) & 1u) == 0u;
}

// The key and value rows of each layer's fused QKV projection, a view of its
// rows (ops::Projection::rows) without a copy.
std::vector<ops::Projection> contextKvRows(const metal::MetalBackend &backend,
                                           const DFlashDraftWeights &weights) {
  const DFlashDraftLayout &layout = weights.layout;
  std::vector<ops::Projection> result;
  result.reserve(weights.layers.size());
  for (const DFlashDraftLayerWeights &layer : weights.layers)
    result.push_back(layer.qkvProjection.rows(backend, {{layout.attentionSize, layout.contextKvSize()}}));
  return result;
}

} // namespace

DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                              uint32_t intermediateSize, float rotaryTheta, std::span<const uint32_t> targetLayers,
                              DraftAttentionHeads heads, double rmsEpsilon) {
  constexpr uint32_t most = ExecutionLimits::maximumDraftTargetLayers;
  if (targetLayers.empty() || targetLayers.size() > most ||
      std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) != targetLayers.end())
    throw std::invalid_argument("a DFlash2 draft reads 1 to " + std::to_string(most) +
                                " target layers, ascending");
  if (!layers) throw std::invalid_argument("a DFlash2 draft has at least one layer");
  // BF16 projections load in groups of 64. DraftCheckpoint checks packed
  // projections against the wider Q4_K block when it plans their images.
  if (!intermediateSize || intermediateSize % 64)
    throw std::invalid_argument("a DFlash2 draft's intermediate size is a positive multiple of 64");
  if (!(rotaryTheta > 0)) throw std::invalid_argument("a DFlash2 draft's rotary theta is positive");
  if (heads.convTaps != 2u && heads.convTaps != 4u)
    throw std::invalid_argument("a DFlash2 draft's convolution has 2 or 4 taps");
  if (!draft_heads_compiled(heads.query, heads.kv, heads.queryRows)) {
    std::vector<std::string> pairs;
#define SPLASH_DRAFT_HEADS_NAME(q, kv, rows, gq, suffix, kv_suffix) \
  pairs.push_back(std::to_string(q) + " over " + std::to_string(kv));
    SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_NAME)
#undef SPLASH_DRAFT_HEADS_NAME
    std::string compiled = pairs.front();
    for (size_t i = 1; i < pairs.size(); ++i) compiled += (i + 1 == pairs.size() ? " and " : ", ") + pairs[i];
    throw std::invalid_argument("a DFlash2 draft's attention has " + std::to_string(heads.query) + " query heads over " +
                                std::to_string(heads.kv) + " KV heads; the draft kernels are built for " + compiled);
  }
  DFlashDraftLayout layout{.layers = layers,
                           .hiddenSize = hiddenSize,
                           .vocabularySize = vocabularySize,
                           .dynamicSize = draft_dynamic_width(hiddenSize, heads.convTaps),
                           .qkvSize = draft_qkv_width(heads.query, heads.kv),
                           .attentionSize = draft_attention_width(heads.query),
                           .intermediateSize = intermediateSize,
                           .attentionHeadDimension = SPLASH_DRAFT_HEAD_DIMENSION,
                           .rotaryTheta = rotaryTheta,
                           .selectorRank = SPLASH_DRAFT_SELECTOR_RANK,
                           .kvHeads = heads.kv,
                           .causalAttention = heads.causal,
                           .rmsEpsilon = rmsEpsilon,
                           .convTaps = heads.convTaps,
                           .queryRows = heads.queryRows,
                           .noRopeLayerMask = heads.noRopeLayerMask,
                           .targetLayerCount = static_cast<uint32_t>(targetLayers.size())};
  std::ranges::copy(targetLayers, layout.targetLayers.begin());
  requireLayout(layout);
  return layout;
}

DFlashDraftRing::DFlashDraftRing(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)), layers_(layout.layers) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const metal::MetalBuffer base = backend.allocateBuffer(
      layout.ringBytes(), metal::BufferStorage::Shared, label);
  uint64_t cursor = 0;
  for (DFlashDraftRingLayer &layer : layers_) {
    layer.keys = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
    layer.values = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
  }
  if (cursor != layout.ringBytes())
    throw std::logic_error("draft ring accounting mismatch");
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.ringBytes())
    throw std::logic_error("draft ring allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraftRing::~DFlashDraftRing() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::DFlashContextWindow(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  buffer_ = backend.allocateBuffer(layout.windowBytes(), metal::BufferStorage::Shared, label);
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.windowBytes())
    throw std::logic_error("context window allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::~DFlashContextWindow() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraft::DFlashDraft(const DFlashDraftWeights &weights,
                         metal::MetalBackend &backend,
                         const ops::ExecutionPlans &operators,
                         const ops::Projection &head, ops::DraftVocabulary subset,
                         ops::LogitFinishValues finish, ops::StopTokens stopTokens,
                         ops::DraftVocabulary narrowSubset)
    : weights_(weights), backend_(backend), operators_(operators),
      selector_(finish.tokens, stopTokens), finish_(finish),
      contextKvProjections_(contextKvRows(backend, weights)) {
  if (head.outputSize != weights.layout.vocabularySize)
    throw std::invalid_argument("a draft's head is its vocabulary's");
  if (!finish.tokens || finish.tokens > head.outputSize || !(finish.softcap >= 0.0F) ||
      (finish.tokens != head.outputSize &&
       (subset != ops::DraftVocabulary{} || narrowSubset != ops::DraftVocabulary{})))
    throw std::invalid_argument("a draft's head finish holds its tokens, a padded head's over its whole vocabulary");
  constexpr ops::DraftVocabulary whole{};
  if (narrowSubset != whole && (subset == whole || narrowSubset.leading > subset.leading ||
                                narrowSubset.trailing < subset.trailing))
    throw std::invalid_argument("a draft's narrower subset is a part of its subset");
  if (subset == whole) {
    vocabularies_.push_back({whole, whole.rows(finish.tokens), head});
    return;
  }
  // Each vocabulary's head is planned as the subset's, which refuses one of
  // more rows (Projection::plannedAs): the narrower subset's and the rows the
  // subset adds are a part of it (above), and the rows the whole vocabulary
  // adds are fewer where the subset holds more than half of the vocabulary,
  // as a Qwen draft's does (99,712 rows past its 148,608).
  for (const ops::DraftVocabulary tokens : {narrowSubset, subset, whole}) {
    if (tokens == whole && vocabularies_.empty()) continue;
    const std::array<ops::Projection::RowRange, 2> added =
        vocabularies_.empty() ? tokens.rows(head.outputSize) : tokens.rowsPast(vocabularies_.back().tokens);
    vocabularies_.push_back(
        {tokens, added, head.rows(backend, {added[0], added[1]}).plannedAs(subset.columns(head.outputSize))});
  }
}

bool DFlashDraft::proposesFrom(ops::DraftVocabulary vocabulary, std::span<const uint32_t> tokens, uint32_t anchor) {
  const auto holds = [&](uint32_t token) { return vocabulary.holds(token); };
  return holds(anchor) &&
         std::ranges::all_of(tokens.last(std::min<size_t>(tokens.size(), kVocabularyWindow - 1)), holds);
}

DFlashDraftStep DFlashDraft::step(std::span<const uint32_t> cacheLengths,
                                  std::span<const std::span<const uint32_t>> tokens,
                                  std::span<const ops::DraftTreeLane> lanes) const {
  DFlashDraftStep step{.cacheLengths = cacheLengths, .lanes = lanes};
  if (cacheLengths.size() != lanes.size() || tokens.size() != lanes.size() || lanes.size() > step.order.size())
    throw std::invalid_argument("a draft step's lanes, a batch's at most, each have a cache length, tokens and a tree");
  // The last of the vocabularies, the whole one, holds every token.
  std::array<size_t, ExecutionLimits::maximumBatchWidth> narrowest{};
  for (size_t lane = 0; lane < lanes.size(); ++lane)
    while (!proposesFrom(vocabularies_[narrowest[lane]].tokens, tokens[lane], lanes[lane].anchor)) ++narrowest[lane];
  uint32_t place = 0;
  for (size_t vocabulary = vocabularies_.size(); vocabulary-- > 0;) {
    for (size_t lane = 0; lane < lanes.size(); ++lane)
      if (narrowest[lane] == vocabulary) step.order[place++] = static_cast<uint8_t>(lane);
    step.holding[vocabulary] = place;
  }
  return step;
}

ops::DraftLogits DFlashDraft::logits(const DFlashDraftStep &step) const {
  ops::DraftLogits result;
  for (size_t place = 0; place < step.lanes.size(); ++place) result.places[step.order[place]] = static_cast<uint8_t>(place);
  uint64_t first = 0;
  for (size_t index = 0; index < vocabularies_.size() && step.holding[index]; ++index) {
    const Vocabulary &vocabulary = vocabularies_[index];
    result.add(vocabulary.added, vocabulary.head.outputSize, step.holding[index], first);
    first += logitFloats(step, index);
  }
  return result;
}

uint64_t DFlashDraft::logitFloats(const DFlashDraftStep &step, size_t index) const {
  const ops::Projection &head = vocabularies_[index].head;
  const uint32_t rows = step.holding[index] * ExecutionLimits::draftProposalTokens;
  return uint64_t{operators_.decodeLinear().headStorageRows(rows, head.shape())} * head.outputSize;
}

void DFlashDraft::addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                               const DFlashDraftStep &step) const {
  selector_.add(graph, buffers, {weights_.predecessorCodebook, weights_.successorCodebook}, logits(step), step.lanes,
                operators_.draftSelectorShards(static_cast<uint32_t>(step.lanes.size())), finish_.softcap);
}

void DFlashDraft::addContextPrefill(
    metal::CommandGraph &graph, DFlashPrefillBuffers buffers, uint32_t rows,
    std::span<const DFlashPrefillSpan> spans,
    std::span<const DFlashWindowCapture> windowCaptures) const {
  if (!rows || rows > ExecutionLimits::prefillTokenBudget || spans.empty())
    throw std::invalid_argument("invalid draft context prefill");
  const DFlashDraftLayout &layout = weights_.layout;
  for (const DFlashPrefillSpan &span : spans) {
    if (span.ring.size() != layout.layers)
      throw std::invalid_argument("draft prefill ring layer mismatch");
  }
  operators_.draftLinear().addProjection(graph, buffers.capturedTargetHidden, weights_.contextProjection,
                                         buffers.projected, rows, buffers.linearScratch);
  ops::Normalization::addRms(graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize,
                             rows);
  const uint64_t rowBytes = uint64_t{layout.hiddenSize} * sizeof(uint16_t);
  const auto store = [&](uint32_t compactRow, uint32_t count, uint32_t startPosition,
                         const metal::MetalBuffer &window) {
    ops::DraftAttention::addWindowStore(graph,
                                        backend_.view(buffers.hidden, compactRow * rowBytes, count * rowBytes),
                                        window, count, startPosition, layout.hiddenSize);
  };
  for (const DFlashPrefillSpan &span : spans)
    store(span.compactRow, span.rows, span.startPosition, span.window);
  // Only the window: a cached state keeps no rings.
  for (const DFlashWindowCapture &capture : windowCaptures)
    store(capture.compactRow, capture.rows, capture.startPosition, capture.window);
  addContextKv(graph, buffers, rows, spans);
}

void DFlashDraft::addContextRebuild(metal::CommandGraph &graph,
                                    DFlashPrefillBuffers buffers,
                                    const metal::MetalBuffer &window,
                                    std::span<const DFlashDraftRingLayer> ring,
                                    uint32_t rows, uint32_t startPosition) const {
  static_assert(ExecutionLimits::draftContextTokens <= ExecutionLimits::prefillTokenBudget,
                "a whole draft window passes through buffers of one prefill chunk's rows");
  const DFlashDraftLayout &layout = weights_.layout;
  if (!rows || rows > ExecutionLimits::draftContextTokens || ring.size() != layout.layers)
    throw std::invalid_argument("invalid draft context rebuild");
  ops::DraftAttention::addWindowLoad(graph, window, buffers.hidden, rows, startPosition,
                                     layout.hiddenSize);
  const DFlashPrefillSpan span{0, rows, startPosition, ring, window};
  addContextKv(graph, buffers, rows, {&span, 1});
}

void DFlashDraft::addContextKv(metal::CommandGraph &graph,
                               const DFlashPrefillBuffers &buffers, uint32_t rows,
                               std::span<const DFlashPrefillSpan> spans) const {
  const DFlashDraftLayout &layout = weights_.layout;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    operators_.draftLinear().addProjection(graph, buffers.hidden, contextKvProjections_[layer], buffers.contextKv,
                                           rows, buffers.linearScratch);
    for (const DFlashPrefillSpan &span : spans) {
      const uint64_t kvOffset =
          uint64_t{span.compactRow} * layout.contextKvSize() * sizeof(uint16_t);
      const uint64_t ropeOffset =
          uint64_t{span.compactRow} * (layout.attentionHeadDimension / 2) * sizeof(float);
      ops::DraftAttention::addContextPrefill(
          graph,
          backend_.view(buffers.contextKv, kvOffset,
                        uint64_t{span.rows} * layout.contextKvSize() *
                            sizeof(uint16_t)),
          weights_.layers[layer].keyNorm,
          backend_.view(buffers.ropeCos, ropeOffset,
                        uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
          backend_.view(buffers.ropeSin, ropeOffset,
                        uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
          span.ring[layer].keys, span.ring[layer].values, span.rows,
          span.startPosition, layout.attentionShape(),
          layerUsesRope(layout.noRopeLayerMask, layer));
    }
  }
}

void DFlashDraft::addLayers(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers, uint32_t lanes,
                            const metal::MetalBuffer &lengths) const {
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || buffers.rings.size() != weights_.layout.layers)
    throw std::invalid_argument("invalid draft decode batch");
  const DFlashDraftLayout &layout = weights_.layout;
  const uint32_t rows = lanes * layout.queryRows;
  const auto attentionPlan =
      operators_.draftAttention(layout.attentionShape(), lanes);
  const ops::Linear &linear = operators_.draftLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const uint32_t current = layer & 1;
    const uint32_t next = current ^ 1;
    const DFlashDraftLayerWeights &weights = weights_.layers[layer];
    const ops::LinearPlan attentionDynamicPlan = linear.plan(weights.attentionDynamic, rows);
    const ops::PreparedInput attentionNormalized = ops::Normalization::addRms(
        graph, buffers.hidden[current], weights.inputNorm, buffers.normalized,
        layout.hiddenSize, rows, scratch, attentionDynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch,
                .prepared = attentionNormalized},
               weights.attentionDynamic, attentionDynamicPlan);
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.normalized, buffers.dynamic, weights.attentionConvolution,
         buffers.hidden[current], buffers.convolved},
        attentionPlan, ops::DraftConvolutionStage::Prepare);
    linear.add(graph, {.input = buffers.convolved, .output = buffers.proposalQkv, .scratch = scratch},
               weights.qkvProjection, linear.plan(weights.qkvProjection, rows));
    ops::DraftAttention::addPrepare(
        graph,
        {buffers.proposalQkv, buffers.attention, weights.queryNorm,
         weights.keyNorm, buffers.ropeCos, buffers.ropeSin, buffers.queryKeys,
         buffers.queryValues},
        attentionPlan, layerUsesRope(layout.noRopeLayerMask, layer));
    const ops::DraftDecodeAttentionBuffers attention{buffers.attention, buffers.rings[layer], buffers.queryKeys,
                                                     buffers.queryValues};
    ops::DraftAttention::addDecode(graph, attention, lengths, attentionPlan);
    linear.add(graph, {.input = buffers.attention, .output = buffers.projected, .scratch = scratch},
               weights.outputProjection, linear.plan(weights.outputProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.attentionConvolution,
         buffers.hidden[current], buffers.residual},
        attentionPlan, ops::DraftConvolutionStage::Residual);
    const ops::LinearPlan mlpDynamicPlan = linear.plan(weights.mlpDynamic, rows);
    const ops::PreparedInput mlpNormalized = ops::Normalization::addRms(
        graph, buffers.residual, weights.postAttentionNorm, buffers.normalized,
        layout.hiddenSize, rows, scratch, mlpDynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch,
                .prepared = mlpNormalized},
               weights.mlpDynamic, mlpDynamicPlan);
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.normalized, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.convolved},
        attentionPlan, ops::DraftConvolutionStage::Prepare);
    linear.addGateUp(graph, {.gate = &weights.gateProjection, .up = &weights.upProjection},
                     {.normalized = buffers.convolved, .gateScratch = buffers.gateScratch,
                      .intermediate = buffers.intermediate, .scratch = scratch},
                     rows);
    linear.add(graph, {.input = buffers.intermediate, .output = buffers.projected, .scratch = scratch},
               weights.downProjection, linear.plan(weights.downProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.hidden[next]},
        attentionPlan, ops::DraftConvolutionStage::Residual);
  }
}

void DFlashDraft::addHead(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers,
                          const DFlashDraftStep &step) const {
  const DFlashDraftLayout &layout = weights_.layout;
  const ops::Linear &linear = operators_.draftLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  // The lanes' proposal rows, packed in the step's order: a lane's first
  // query row is its anchor's, whose logits nothing reads, so the head
  // computes none. Lanes that follow each other in the batch are one copy;
  // where every other lane's vocabulary is another, 64 lanes' rows of the 27B
  // take a copy a lane and 0.41 ms in place of 0.10 (32-core M5 Max).
  constexpr uint32_t proposals = ExecutionLimits::draftProposalTokens;
  const uint32_t lanes = static_cast<uint32_t>(step.lanes.size()), rows = lanes * proposals;
  for (uint32_t place = 0, run = 0; place < lanes; place += run) {
    for (run = 1; place + run < lanes && step.order[place + run] == step.order[place] + run;) ++run;
    ops::RowCopy::add(graph, buffers.hidden[layout.layers & 1],
                      {.row = step.order[place], .stride = layout.queryRows * layout.hiddenSize, .column = layout.hiddenSize},
                      buffers.normalized, {.row = place, .stride = proposals * layout.hiddenSize}, run,
                      proposals * layout.hiddenSize);
  }
  // The final norm feeds the shared vocabulary head and the selector, which
  // reuses whatever table the head leaves when the layouts match. The head is
  // the target's weights, so it runs on the target's plans of a decode step,
  // as its storage and scratch are sized (draftStepLanes,
  // DecodeArena::linearScratchSize): only the draft's own projections keep
  // bf16 activations. It runs in one plan or in passes, as the target's
  // head does (ops::Linear::addHead), whose passes leave no table.
  const ops::Linear &target = operators_.decodeLinear();
  ops::PreparedInput prepared = ops::Normalization::addRms(
      graph, buffers.normalized, weights_.finalNorm, buffers.finalHidden, layout.hiddenSize, rows, scratch,
      target.headInput(vocabularies_.front().head, rows));
  // The logits are left as the head writes them: the selector reads only its
  // tokens' columns of a padded head's rows (the constructor holds such a
  // head to its whole vocabulary: a view of the head holds whole tiles of its
  // rows, QUANT_TILE_ROWS, which need not end at its tokens), and the softcap
  // waits for the selector's edges (addSelection).
  uint64_t first = 0;
  for (size_t index = 0; index < vocabularies_.size() && step.holding[index]; ++index) {
    const uint64_t floats = logitFloats(step, index);
    prepared = target.addHead(graph, backend_,
                              {.input = buffers.finalHidden,
                               .output = backend_.view(buffers.logits, first * sizeof(float), floats * sizeof(float)),
                               .scratch = scratch, .prepared = prepared},
                              vocabularies_[index].head, step.holding[index] * proposals);
    first += floats;
    // The selector's rows follow the first block, which holds every lane's:
    // no later block has more, so a table one prepares holds the next one's.
    if (!index)
      prepared = linear.add(graph,
                            {.input = buffers.finalHidden, .output = buffers.selectorHidden, .scratch = scratch,
                             .prepared = prepared},
                            weights_.selectorProjection, linear.plan(weights_.selectorProjection, rows));
  }
}

void DFlashDraft::addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const {
  if (!weights_.maskEmbedding) return;
  if (weights_.layout.queryRows == SPLASH_DRAFT_QUERY_ROWS) {
    ops::Embedding::addDraftMaskRows(graph, weights_.maskEmbedding, std::move(rows), weights_.layout.hiddenSize,
                                     lanes);
    return;
  }
  const uint32_t width = weights_.layout.hiddenSize;
  const uint32_t queryRows = weights_.layout.queryRows;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t r = 1; r < queryRows; ++r)
      ops::RowCopy::add(graph, weights_.maskEmbedding, {0u, width, 0u}, rows, {lane * queryRows + r, width, 0u}, 1u,
                        width);
}

void DFlashDraft::addContextCommit(
    metal::CommandGraph &graph, DFlashContextBuffers buffers,
    std::span<const uint32_t> startPositions, const ops::StepRows &step) const {
  const uint32_t lanes = static_cast<uint32_t>(startPositions.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || step.lanes != lanes ||
      buffers.rings.size() != weights_.layout.layers || (!buffers.windows.empty() && buffers.windows.size() != lanes))
    throw std::invalid_argument("invalid draft context batch");
  ops::requireStepRows(step);
  const DFlashDraftLayout &layout = weights_.layout;
  // The context projections run over the step's rows, on the draft's plans
  // of a decode step.
  const uint32_t rows = step.rows;
  const ops::Linear &linear = operators_.draftDecodeLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  linear.add(graph, {.input = buffers.capturedTargetHidden, .output = buffers.projected, .scratch = scratch},
             weights_.contextProjection, linear.plan(weights_.contextProjection, rows));
  // Every layer's key and value projection reads the same normalized rows,
  // prepared for the first layer's plan.
  ops::LinearPlan kvPlan = linear.plan(contextKvProjections_[0], rows);
  ops::PreparedInput hidden = ops::Normalization::addRms(
      graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize, rows,
      scratch, kvPlan.input());
  // A lane holds at most the cap's rows and the step's: a one-lane step of
  // 9 to 15 rows takes the cap of 16.
  for (uint32_t lane = 0; lane < buffers.windows.size(); ++lane)
    ops::DraftAttention::addWindowCommit(
        graph, buffers.hidden, buffers.windows[lane],
        backend_.view(buffers.retainedRows, lane * sizeof(uint32_t), sizeof(uint32_t)),
        backend_.view(buffers.laneRows, lane * sizeof(ops::LaneRows), sizeof(ops::LaneRows)), rows,
        std::min(step.laneCap, rows), startPositions[lane], layout.hiddenSize);

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const ops::Projection &projection = contextKvProjections_[layer];
    if (layer) kvPlan = linear.plan(projection, rows);
    hidden = linear.add(graph,
                        {.input = buffers.hidden, .output = buffers.contextKv, .scratch = scratch,
                         .prepared = hidden},
                        projection, kvPlan);
    ops::DraftAttention::addContextCommit(
        graph, buffers.contextKv, weights_.layers[layer].keyNorm, buffers.ropeCos,
        buffers.ropeSin, buffers.rings[layer], buffers.retainedRows, buffers.laneRows,
        startPositions, step, layout.attentionShape(),
        layerUsesRope(layout.noRopeLayerMask, layer));
  }
}

// Reads a draft's images in their section order: each layer, then model.bin.
DFlashDraftWeights loadDFlashDraftWeights(metal::MetalBackend &backend,
                                          DraftCheckpointLoader &files,
                                          DFlashDraftLayout layout) {
  requireLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  DFlashDraftWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  const uint64_t convolutionBytes = checkedMultiply<WeightStoreError>(
      checkedMultiply<WeightStoreError>(SPLASH_DRAFT_CONVOLUTION_STAGES * layout.convTaps,
                                        layout.hiddenSize, "draft convolution elements"),
      kBFloat16Bytes, "draft convolution bytes");
  const uint64_t headNormBytes = checkedMultiply<WeightStoreError>(
      layout.attentionHeadDimension, kBFloat16Bytes,
      "draft head norm bytes");

  // A norm's bf16 weights, of the draft's epsilon.
  const auto norm = [&](WeightFile &file, std::string_view label) {
    return readNorm(file, layout.hiddenSize, false, label, layout.rmsEpsilon);
  };
  for (uint32_t layerIndex = 0; layerIndex < layout.layers; ++layerIndex) {
    WeightFile file = files.layer(layerIndex);
    DFlashDraftLayerWeights layer;
    layer.inputNorm = norm(file, "input-norm");
    layer.attentionConvolution =
        file.section(convolutionBytes, "attention-convolution");
    layer.attentionDynamic = readBlockProjection(
        file, layout.dynamicSize, layout.hiddenSize,
        "attention-dynamic");
    layer.qkvProjection = readBlockProjection(
        file, layout.qkvSize, layout.hiddenSize, "qkv");
    layer.queryNorm = file.section(headNormBytes, "query-norm");
    layer.keyNorm = file.section(headNormBytes, "key-norm");
    layer.outputProjection = readBlockProjection(
        file, layout.hiddenSize, layout.attentionSize,
        "attention-output");
    layer.postAttentionNorm = norm(file, "post-attention-norm");
    layer.mlpConvolution = file.section(convolutionBytes, "mlp-convolution");
    layer.mlpDynamic = readBlockProjection(
        file, layout.dynamicSize, layout.hiddenSize, "mlp-dynamic");
    layer.gateProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection = readBlockProjection(
        file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
    file.finish();
    result.files.push_back(file.record());
    result.layers.push_back(std::move(layer));
  }

  {
    WeightFile file = files.model();
    result.contextProjection = readBlockProjection(
        file, layout.hiddenSize, layout.targetHiddenSize(),
        "context-projection");
    result.hiddenNorm = norm(file, "hidden-norm");
    result.finalNorm = norm(file, "final-norm");
    result.selectorProjection = readBlockProjection(
        file, layout.selectorRank, layout.hiddenSize, "selector");
    const uint64_t codebookBytes = checkedMultiply<WeightStoreError>(
        checkedMultiply<WeightStoreError>(layout.vocabularySize,
                                          layout.selectorRank,
                                          "draft codebook elements"),
        kBFloat16Bytes, "draft codebook bytes");
    result.predecessorCodebook =
        file.section(codebookBytes, "predecessor-codebook");
    result.successorCodebook =
        file.section(codebookBytes, "successor-codebook");
    if (files.hasMaskEmbedding())
      result.maskEmbedding = file.section(uint64_t{layout.hiddenSize} * kBFloat16Bytes, "mask-embedding");
    file.finish();
    result.files.push_back(file.record());
  }

  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

} // namespace splash::model
