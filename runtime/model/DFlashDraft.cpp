#include "DFlashDraft.hpp"
#include "Checked.hpp"
#include "DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/DraftBridge.h"
#include "ops/DraftBridge.hpp"
#include "ops/Embedding.hpp"

#include <algorithm>
#include <cstring>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

void requireLayout(const DFlashDraftLayout &layout) {
  if (!layout.layers || !layout.hiddenSize || !layout.vocabularySize ||
      !layout.qkvSize || !layout.attentionSize ||
      !layout.intermediateSize || !layout.attentionHeadDimension ||
      !(layout.rotaryTheta > 0.0F) ||
      !layout.targetLayerCount || !layout.kvHeads) {
    throw WeightStoreError("DFlash draft layout contains a zero dimension");
  }
  // A DFlash2 draft's convolutions and selector, or a DSpine draft's bridge,
  // as the kernels are compiled.
  const bool dspine = layout.kind == DraftKind::DSpine;
  if (!layout.dynamicSize != dspine)
    throw WeightStoreError(dspine ? "a DSpine draft has no convolutions" : "a DFlash2 draft has convolutions");
  if (layout.selectorRank != (dspine ? 0 : SPLASH_DRAFT_SELECTOR_RANK))
    throw WeightStoreError("draft selector kernels are compiled for rank " +
                           std::to_string(SPLASH_DRAFT_SELECTOR_RANK));
  if (layout.codeSize != (dspine ? SPLASH_DRAFT_BRIDGE_CODE : 0) ||
      layout.bridgeRank != (dspine ? SPLASH_DRAFT_BRIDGE_RANK : 0))
    throw WeightStoreError("draft bridge kernels are compiled for codes of " +
                           std::to_string(SPLASH_DRAFT_BRIDGE_CODE) + " and rank " +
                           std::to_string(SPLASH_DRAFT_BRIDGE_RANK));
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

// The head's rows of the subset's tokens (ops::DraftVocabulary::rows); the
// head itself for the whole vocabulary.
ops::Projection subsetRows(const metal::MetalBackend &backend, const ops::Projection &head,
                           ops::DraftVocabulary subset) {
  if (subset == ops::DraftVocabulary{}) return head;
  const std::array<ops::Projection::RowRange, 2> rows = subset.rows(head.outputSize);
  return head.rows(backend, {rows[0], rows[1]});
}

} // namespace

DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                              uint32_t intermediateSize, float rotaryTheta, std::span<const uint32_t> targetLayers,
                              DraftAttentionHeads heads, DraftKind kind) {
  constexpr uint32_t most = ExecutionLimits::maximumDraftTargetLayers;
  if (targetLayers.empty() || targetLayers.size() > most ||
      std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) != targetLayers.end())
    throw std::invalid_argument("a DFlash2 draft reads 1 to " + std::to_string(most) +
                                " target layers, ascending");
  if (!layers) throw std::invalid_argument("a DFlash2 draft has at least one layer");
  // Its projections quantize in groups of 64 columns (DraftCheckpoint.cpp).
  if (!intermediateSize || intermediateSize % 64)
    throw std::invalid_argument("a DFlash2 draft's intermediate size is a positive multiple of 64");
  if (!(rotaryTheta > 0)) throw std::invalid_argument("a DFlash2 draft's rotary theta is positive");
  if (!draft_heads_compiled(heads.query, heads.kv)) {
    std::vector<std::string> pairs;
#define SPLASH_DRAFT_HEADS_NAME(q, kv, suffix, kv_suffix) pairs.push_back(std::to_string(q) + " over " + std::to_string(kv));
    SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_NAME)
#undef SPLASH_DRAFT_HEADS_NAME
    std::string compiled = pairs.front();
    for (size_t i = 1; i < pairs.size(); ++i) compiled += (i + 1 == pairs.size() ? " and " : ", ") + pairs[i];
    throw std::invalid_argument("a DFlash2 draft's attention has " + std::to_string(heads.query) + " query heads over " +
                                std::to_string(heads.kv) + " KV heads; the draft kernels are built for " + compiled);
  }
  const bool dspine = kind == DraftKind::DSpine;
  // A DSpine draft's attention is the kernels' first pair, causal, as
  // Qwen3.8-27B-DSpine-b16's.
  if (dspine && (heads.query != SPLASH_DRAFT_QUERY_HEADS || heads.kv != SPLASH_DRAFT_KV_HEADS || !heads.causal))
    throw std::invalid_argument("a DSpine draft's attention has " + std::to_string(SPLASH_DRAFT_QUERY_HEADS) +
                                " query heads over " + std::to_string(SPLASH_DRAFT_KV_HEADS) + " KV heads, causal");
  DFlashDraftLayout layout{.kind = kind,
                           .layers = layers,
                           .hiddenSize = hiddenSize,
                           .vocabularySize = vocabularySize,
                           .dynamicSize = dspine ? 0 : draft_dynamic_width(hiddenSize),
                           .qkvSize = draft_qkv_width(heads.query, heads.kv),
                           .attentionSize = draft_attention_width(heads.query),
                           .intermediateSize = intermediateSize,
                           .attentionHeadDimension = SPLASH_DRAFT_HEAD_DIMENSION,
                           .rotaryTheta = rotaryTheta,
                           .selectorRank = dspine ? 0 : SPLASH_DRAFT_SELECTOR_RANK,
                           .codeSize = dspine ? SPLASH_DRAFT_BRIDGE_CODE : 0,
                           .bridgeRank = dspine ? SPLASH_DRAFT_BRIDGE_RANK : 0,
                           .kvHeads = heads.kv,
                           .causalAttention = heads.causal,
                           .targetLayerCount = static_cast<uint32_t>(targetLayers.size())};
  std::ranges::copy(targetLayers, layout.targetLayers.begin());
  requireLayout(layout);
  return layout;
}

DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                              uint32_t intermediateSize, float rotaryTheta, std::span<const uint32_t> targetLayers,
                              DraftKind kind) {
  return draftLayout(hiddenSize, vocabularySize, layers, intermediateSize, rotaryTheta, targetLayers,
                     DraftAttentionHeads{.causal = kind == DraftKind::DSpine}, kind);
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
                         ops::LogitFinishValues finish, ops::StopTokens stopTokens)
    : weights_(weights), backend_(backend), operators_(operators),
      selector_(finish.tokens, stopTokens), head_(head), subset_(subset), finish_(finish),
      subsetHead_(subsetRows(backend, head, subset)),
      contextKvProjections_(contextKvRows(backend, weights)) {
  if (head.outputSize != weights.layout.vocabularySize)
    throw std::invalid_argument("a draft's head is its vocabulary's");
  if (!finish.tokens || finish.tokens > head.outputSize || !(finish.softcap >= 0.0F) ||
      (finish.tokens != head.outputSize && subset != ops::DraftVocabulary{}))
    throw std::invalid_argument("a draft's head finish holds its tokens, a padded head's over its whole vocabulary");
}

ops::DraftVocabulary DFlashDraft::vocabulary(ops::DraftVocabulary subset,
                                             std::span<const std::span<const uint32_t>> tokens,
                                             std::span<const uint32_t> anchors) {
  if (tokens.size() != anchors.size())
    throw std::invalid_argument("a draft step's lanes each have tokens and an anchor");
  const auto holds = [&](uint32_t token) { return subset.holds(token); };
  for (size_t lane = 0; lane < anchors.size(); ++lane) {
    const std::span<const uint32_t> read = tokens[lane];
    if (!holds(anchors[lane]) ||
        !std::ranges::all_of(read.last(std::min<size_t>(read.size(), kVocabularyWindow - 1)), holds))
      return {};
  }
  return subset;
}

DFlashDraftStep DFlashDraft::step(std::span<const uint32_t> cacheLengths,
                                  std::span<const std::span<const uint32_t>> tokens,
                                  std::span<const ops::DraftTreeLane> lanes) const {
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> anchors{};
  if (cacheLengths.size() != lanes.size() || lanes.size() > anchors.size())
    throw std::invalid_argument("a draft step's lanes, a batch's at most, each have a cache length and a tree");
  std::ranges::transform(lanes, anchors.begin(), &ops::DraftTreeLane::anchor);
  return {cacheLengths, lanes, vocabulary(subset_, tokens, std::span(anchors).first(lanes.size()))};
}

const ops::Projection &DFlashDraft::head(ops::DraftVocabulary vocabulary) const {
  if (vocabulary == subset_) return subsetHead_;
  if (vocabulary == ops::DraftVocabulary{}) return head_;
  throw std::invalid_argument("a draft proposes from the whole vocabulary or its subset");
}

void DFlashDraft::addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                               const DFlashDecodeBuffers &decode, const DFlashDraftStep &step) const {
  const DFlashDraftLayout &layout = weights_.layout;
  ops::DraftEdges edges = ops::DraftCodebooks{weights_.predecessorCodebook, weights_.successorCodebook};
  if (layout.kind == DraftKind::DSpine)
    edges = ops::DraftSenderEdges{.linear = &operators_.draftLinear(),
                                  .scratch = decode.linearScratch,
                                  .sender = weights_.bridgeSender,
                                  .write = weights_.layers.back().bridgeWrite,
                                  .hidden = layout.hiddenSize,
                                  .raw = decode.projected,
                                  .output = decode.hidden[layout.layers & 1],
                                  .rms = decode.bridgeRms,
                                  .packed = decode.bridgePacked,
                                  .message = decode.bridgeMessage,
                                  .codebook = weights_.bridgeCodebook,
                                  .gateBias = weights_.bridgeGateBias,
                                  .senderTable = weights_.senderTable,
                                  .senderCodes = decode.senderCodes,
                                  .senderValues = decode.senderValues,
                                  .senderMessages = decode.senderMessages,
                                  .senderWritten = decode.senderWritten};
  selector_.add(graph, buffers, edges, step.vocabulary, head(step.vocabulary).outputSize, step.lanes,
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
          span.startPosition, layout.attentionShape());
    }
  }
}

void DFlashDraft::addDecode(metal::CommandGraph &graph, const DFlashDecodeBuffers &buffers,
                            const DFlashDraftStep &step) const {
  const std::span<const uint32_t> cacheLengths = step.cacheLengths;
  const uint32_t lanes = static_cast<uint32_t>(cacheLengths.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth ||
      buffers.persistentKeys.size() != weights_.layout.layers ||
      buffers.persistentValues.size() != weights_.layout.layers) {
    throw std::invalid_argument("invalid draft decode batch");
  }
  const DFlashDraftLayout &layout = weights_.layout;
  const uint32_t rows = lanes * ExecutionLimits::draftQueryRows;
  const auto attentionPlan =
      operators_.draftAttention(layout.attentionShape(), lanes);
  const ops::Linear &linear = operators_.draftLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;

  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> anchors{};
  std::ranges::transform(step.lanes, anchors.begin(), &ops::DraftTreeLane::anchor);
  // A layer's attention of its projected rows (proposalQkv) into
  // buffers.attention, over its persistent keys and values.
  const auto addAttention = [&](uint32_t layer) {
    const DFlashDraftLayerWeights &weights = weights_.layers[layer];
    ops::DraftAttention::addPrepare(graph,
                                    {buffers.proposalQkv, buffers.attention, weights.queryNorm, weights.keyNorm,
                                     buffers.ropeCos, buffers.ropeSin, buffers.queryKeys, buffers.queryValues},
                                    attentionPlan);
    ops::DraftAttention::addDecode(graph,
                                   {buffers.attention, buffers.persistentKeys[layer], buffers.persistentValues[layer],
                                    buffers.queryKeys, buffers.queryValues},
                                   cacheLengths, attentionPlan);
  };
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const uint32_t current = layer & 1;
    const uint32_t next = current ^ 1;
    const DFlashDraftLayerWeights &weights = weights_.layers[layer];
    if (layout.kind == DraftKind::DSpine) {
      // A Qwen3 layer, its attention block-causal (attentionShape), then its
      // bridge from its output to the next layer's input. The bridge's
      // normalized rows reuse the layer's and its written rows the
      // residual's, which the down projection has added by then; its raw
      // rows, the projected ones, and its RMSes, packed codes and messages
      // stay for the selection's edges after the last layer.
      const ops::LinearPlan qkvPlan = linear.plan(weights.qkvProjection, rows);
      const ops::PreparedInput attentionNormalized =
          ops::Normalization::addRms(graph, buffers.hidden[current], weights.inputNorm, buffers.normalized,
                                     layout.hiddenSize, rows, scratch, qkvPlan.input());
      linear.add(graph,
                 {.input = buffers.normalized, .output = buffers.proposalQkv, .scratch = scratch,
                  .prepared = attentionNormalized},
                 weights.qkvProjection, qkvPlan);
      addAttention(layer);
      linear.add(graph,
                 {.input = buffers.attention, .output = buffers.residual, .residual = buffers.hidden[current],
                  .scratch = scratch},
                 weights.outputProjection,
                 linear.plan(weights.outputProjection, rows, ops::LinearEpilogue::Residual));
      const ops::LinearPlan upPlan =
          linear.plan(weights.upProjection, rows, ops::LinearEpilogue::GateUp, &weights.gateProjection);
      const ops::PreparedInput mlpNormalized =
          ops::Normalization::addRms(graph, buffers.residual, weights.postAttentionNorm, buffers.normalized,
                                     layout.hiddenSize, rows, scratch, upPlan.input());
      linear.add(graph,
                 {.input = buffers.normalized, .output = buffers.intermediate, .gateScratch = buffers.gateScratch,
                  .scratch = scratch, .prepared = mlpNormalized},
                 weights.upProjection, upPlan, &weights.gateProjection);
      linear.add(graph,
                 {.input = buffers.intermediate, .output = buffers.projected, .residual = buffers.residual,
                  .scratch = scratch},
                 weights.downProjection, linear.plan(weights.downProjection, rows, ops::LinearEpilogue::Residual));
      addDraftBridge(graph, weights_, layer, linear,
                     {.raw = buffers.projected, .output = buffers.hidden[next], .normalized = buffers.normalized,
                      .rms = buffers.bridgeRms, .codes = buffers.bridgeCodes, .packed = buffers.bridgePacked,
                      .message = buffers.bridgeMessage, .written = buffers.residual, .scratch = scratch},
                     std::span(anchors).first(lanes));
      continue;
    }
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
    addAttention(layer);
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
    linear.add(graph,
               {.input = buffers.convolved, .output = buffers.intermediate, .gateScratch = buffers.gateScratch,
                .scratch = scratch},
               weights.upProjection,
               linear.plan(weights.upProjection, rows, ops::LinearEpilogue::GateUp, &weights.gateProjection),
               &weights.gateProjection);
    linear.add(graph, {.input = buffers.intermediate, .output = buffers.projected, .scratch = scratch},
               weights.downProjection, linear.plan(weights.downProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.hidden[next]},
        attentionPlan, ops::DraftConvolutionStage::Residual);
  }

  // The final norm feeds the shared vocabulary head and then the selector;
  // the selector reuses whatever table the head leaves when the layouts match.
  // The head is the target's weights, so it runs on the target's plans of a
  // decode step, as its storage and scratch are sized (draftStepLanes,
  // DecodeArena::linearScratchSize): only the draft's own projections keep
  // bf16 activations.
  const ops::Linear &target = operators_.decodeLinear();
  const ops::Projection &vocabularyProjection = head(step.vocabulary);
  const ops::LinearPlan headPlan = target.plan(vocabularyProjection, rows);
  const ops::PreparedInput finalHidden = ops::Normalization::addRms(
      graph, buffers.hidden[weights_.layout.layers & 1], weights_.finalNorm,
      buffers.finalHidden, layout.hiddenSize, rows, scratch, headPlan.input());
  const ops::PreparedInput afterHead = target.add(
      graph, {.input = buffers.finalHidden, .output = buffers.logits, .scratch = scratch, .prepared = finalHidden},
      vocabularyProjection, headPlan);
  // The logits are left as the head writes them: the selector reads only its
  // tokens' columns of a padded head's rows (the constructor holds such a
  // head to its whole vocabulary: a view of the head holds whole tiles of its
  // rows, QUANT_TILE_ROWS, which need not end at its tokens), and the softcap
  // waits for the selector's edges (addSelection).
  // A DSpine draft scores its edges from its bridge instead (addSelection).
  if (layout.kind == DraftKind::DFlash2)
    linear.add(graph,
               {.input = buffers.finalHidden, .output = buffers.selectorHidden, .scratch = scratch,
                .prepared = afterHead},
               weights_.selectorProjection, linear.plan(weights_.selectorProjection, rows));
}

void DFlashDraft::addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const {
  if (!weights_.maskEmbedding) return;
  ops::Embedding::addDraftMaskRows(graph, weights_.maskEmbedding, std::move(rows), weights_.layout.hiddenSize,
                                   lanes);
}

void DFlashDraft::addContextCommit(
    metal::CommandGraph &graph, DFlashContextBuffers buffers,
    std::span<const uint32_t> startPositions, const ops::StepRows &step) const {
  const uint32_t lanes = static_cast<uint32_t>(startPositions.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || step.lanes != lanes ||
      buffers.persistentKeys.size() != weights_.layout.layers ||
      buffers.persistentValues.size() != weights_.layout.layers) {
    throw std::invalid_argument("invalid draft context batch");
  }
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
  for (uint32_t lane = 0; lane < lanes; ++lane)
    if (buffers.windows[lane])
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
        buffers.ropeSin, buffers.persistentKeys[layer],
        buffers.persistentValues[layer], buffers.retainedRows, buffers.laneRows,
        startPositions, step, layout.attentionShape());
  }
}

void addDraftBridge(metal::CommandGraph &graph, const DFlashDraftWeights &weights, uint32_t layer,
                    const ops::Linear &linear, const DFlashBridgeBuffers &buffers, std::span<const uint32_t> anchors) {
  const DFlashDraftLayout &layout = weights.layout;
  if (layout.kind != DraftKind::DSpine || layer >= layout.layers)
    throw std::invalid_argument("a bridge is a DSpine layer's");
  const uint32_t lanes = static_cast<uint32_t>(anchors.size()), rows = lanes * ExecutionLimits::draftQueryRows;
  const DFlashDraftLayerWeights &bridge = weights.layers[layer];
  const auto project = [&](const metal::MetalBuffer &input, const ops::Projection &projection,
                           const metal::MetalBuffer &output) {
    linear.add(graph, {.input = input, .output = output, .scratch = buffers.scratch}, projection,
               linear.plan(projection, rows));
  };
  ops::DraftBridge::addRead(graph, buffers.raw, buffers.normalized, buffers.rms, lanes, layout.hiddenSize);
  project(buffers.normalized, bridge.bridgeRead, buffers.codes);
  ops::DraftBridge::addCodes(graph, buffers.codes, weights.bridgeCodebook, anchors, layout.vocabularySize);
  project(buffers.codes, weights.bridgeCode, buffers.packed);
  ops::DraftBridge::addMessage(graph, buffers.packed, weights.bridgeGateBias, buffers.message, lanes);
  project(buffers.message, bridge.bridgeWrite, buffers.written);
  ops::DraftBridge::addWrite(graph, buffers.raw, buffers.written, buffers.rms, buffers.output, lanes,
                             layout.hiddenSize);
}

namespace {

// The head runs on the draft's plans, in bf16 activations and outputs, as the
// table keeps them; 32 rows at a time keep its outputs to 16 MB on a
// vocabulary of 248,320.
constexpr uint32_t kSenderRowsAtOnce = 32;
static_assert(SPLASH_DRAFT_BRIDGE_RANK % kSenderRowsAtOnce == 0);

ops::Projection senderHead(const ops::Projection &head) {
  ops::Projection table = head;
  table.destination = ops::FloatOutput::BFloat16;
  return table;
}

// The sizes of SenderTableBuffers, each at least 16 bytes.
struct SenderBuildSizes final {
  ops::LinearScratchSize scratch;
  uint64_t identity = 0, columns = 0, outputs = 0;

  [[nodiscard]] std::array<uint64_t, 8> each() const noexcept {
    std::array<uint64_t, 8> result{scratch.input, scratch.sums,   scratch.partials, scratch.counters,
                                   scratch.rotated, identity, columns, outputs};
    for (uint64_t &size : result) size = std::max<uint64_t>(size, 16);
    return result;
  }
};

SenderBuildSizes senderBuildSizes(const ops::ExecutionPlans &operators, const DFlashDraftLayout &layout,
                                  const ops::ProjectionShape &write, const ops::ProjectionShape &head) {
  if (layout.kind != DraftKind::DSpine) throw std::invalid_argument("a sender table is a DSpine draft's");
  const uint32_t rank = layout.bridgeRank, hidden = layout.hiddenSize, vocabulary = layout.vocabularySize;
  if (head.outputSize != vocabulary || head.inputSize != hidden || write.outputSize != hidden ||
      write.inputSize != rank)
    throw std::invalid_argument("a sender table's head is its draft's vocabulary's, through its last write");
  const ops::Linear &linear = operators.draftLinear();
  SenderBuildSizes sizes{.scratch = linear.scratchSize(write, rank),
                         .identity = uint64_t{rank} * rank * kBFloat16Bytes,
                         .columns = uint64_t{rank} * hidden * kBFloat16Bytes,
                         .outputs = uint64_t{kSenderRowsAtOnce} * vocabulary * kBFloat16Bytes};
  sizes.scratch.include(linear.scratchSize(head, kSenderRowsAtOnce));
  return sizes;
}

} // namespace

ops::ProjectionShape bridgeWriteShape(const DFlashDraftLayout &layout) {
  return ops::Projection(layout.hiddenSize, layout.bridgeRank,
                         ops::BlockWeights{{ops::QuantizedSegment::planes(
                             quant_float16_form(GGUF_FMT_BF16, layout.bridgeRank), layout.hiddenSize,
                             layout.bridgeRank, {}, {}, {})}})
      .shape();
}

uint64_t senderTableBuildBytes(const ops::ExecutionPlans &operators, const DFlashDraftLayout &layout,
                               const ops::ProjectionShape &head) {
  uint64_t total = 0;
  for (const uint64_t size : senderBuildSizes(operators, layout, bridgeWriteShape(layout), head).each())
    total += size;
  return total;
}

SenderTableBuffers allocateSenderTableBuffers(metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                              const DFlashDraftWeights &weights, const ops::Projection &head) {
  if (weights.layers.empty()) throw std::invalid_argument("a sender table is a DSpine draft's");
  const auto sizes =
      senderBuildSizes(operators, weights.layout, weights.layers.back().bridgeWrite.shape(), head.shape()).each();
  const auto allocate = [&](size_t index, const char *label) {
    return backend.allocateBuffer(sizes[index], metal::BufferStorage::Shared, label);
  };
  return {.scratch = {allocate(0, "sender table input"), allocate(1, "sender table sums"),
                      allocate(2, "sender table partials"), allocate(3, "sender table counters"),
                      allocate(4, "sender table rotated")},
          .identity = allocate(5, "sender table identity"),
          .columns = allocate(6, "sender table columns"),
          .outputs = allocate(7, "sender table head outputs")};
}

void buildSenderTable(metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                      const DFlashDraftWeights &weights, const ops::Projection &head,
                      const SenderTableBuffers &buffers) {
  const DFlashDraftLayout &layout = weights.layout;
  if (layout.kind != DraftKind::DSpine || weights.layers.empty())
    throw std::invalid_argument("a sender table is a DSpine draft's");
  if (weights.finalNorm.float32) throw std::invalid_argument("a DSpine draft's final norm weight is bf16");
  const ops::Projection &write = weights.layers.back().bridgeWrite;
  const SenderBuildSizes sizes = senderBuildSizes(operators, layout, write.shape(), head.shape());
  const auto sized = sizes.each();
  const std::array held{buffers.scratch.input,    buffers.scratch.sums, buffers.scratch.partials,
                        buffers.scratch.counters, buffers.scratch.rotated, buffers.identity,
                        buffers.columns,          buffers.outputs};
  for (size_t i = 0; i < held.size(); ++i)
    if (held[i].sizeBytes() < sized[i]) throw std::invalid_argument("a sender table's build buffer is short");
  const uint32_t rank = layout.bridgeRank, hidden = layout.hiddenSize, vocabulary = layout.vocabularySize;
  const ops::Linear &linear = operators.draftLinear();
  const ops::Projection table = senderHead(head);
  std::memset(buffers.scratch.counters.contents(), 0, buffers.scratch.counters.sizeBytes());
  // The write's columns, one a row, are its projection of the identity.
  auto *bits = static_cast<uint16_t *>(buffers.identity.contents());
  std::fill_n(bits, uint64_t{rank} * rank, uint16_t{0});
  for (uint32_t i = 0; i < rank; ++i) bits[uint64_t{i} * rank + i] = 0x3f80;
  const uint64_t rowBytes = uint64_t{hidden} * kBFloat16Bytes;
  metal::CommandGraph graph;
  linear.add(graph, {.input = buffers.identity, .output = buffers.columns, .scratch = buffers.scratch}, write,
             linear.plan(write, rank));
  ops::DraftBridge::addSenderRows(graph, buffers.columns, weights.finalNorm.buffer, rank, hidden);
  for (uint32_t first = 0; first < rank; first += kSenderRowsAtOnce) {
    linear.add(graph,
               {.input = backend.view(buffers.columns, first * rowBytes, kSenderRowsAtOnce * rowBytes),
                .output = buffers.outputs, .scratch = buffers.scratch},
               table, linear.plan(table, kSenderRowsAtOnce));
    ops::DraftBridge::addSenderStore(graph, buffers.outputs, weights.senderTable, first, kSenderRowsAtOnce,
                                     vocabulary);
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

DraftSenderTable::DraftSenderTable(metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                   const DFlashDraftWeights &weights, const ops::Projection &head)
    : backend_(backend), operators_(operators), weights_(weights), head_(head),
      buffers_(allocateSenderTableBuffers(backend, operators, weights, head)) {
  buildSenderTable(backend, operators, weights, head, buffers_);
}

std::array<metal::MetalBuffer, 9> DraftSenderTable::memory() const {
  return {weights_.senderTable,     buffers_.scratch.input,   buffers_.scratch.sums,
          buffers_.scratch.partials, buffers_.scratch.counters, buffers_.scratch.rotated,
          buffers_.identity,         buffers_.columns,          buffers_.outputs};
}

void DraftSenderTable::release() {
  if (released_) return;
  for (const metal::MetalBuffer &buffer : memory()) backend_.releaseMemory(buffer);
  released_ = true;
}

bool DraftSenderTable::restore(const metal::AllocationAdmission &admit) {
  if (!released_) throw std::logic_error("a sender table is not released");
  // One admission takes back what release() gave: the table and its build's
  // buffers. A build that fails gives back what it took, so the table stays
  // released whole.
  const std::array<metal::MetalBuffer, 9> parts = memory();
  uint64_t bytes = 0;
  for (const metal::MetalBuffer &buffer : parts) bytes += buffer.sizeBytes();
  const metal::AllocationResult admitted = admit(bytes, [&] {
    size_t restored = 0;
    try {
      for (; restored < parts.size(); ++restored) backend_.restoreMemory(parts[restored]);
      buildSenderTable(backend_, operators_, weights_, head_, buffers_);
    } catch (...) {
      for (size_t index = 0; index < restored; ++index) backend_.releaseMemory(parts[index]);
      throw;
    }
  });
  if (!admitted)
    throw metal::MetalAllocationError(
        std::string("unable to restore a draft's sender table: ") + metal::allocationFailureName(admitted.failure),
        admitted.failure);
  released_ = false;
  return true;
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
      checkedMultiply<WeightStoreError>(SPLASH_DRAFT_CONVOLUTION_STAGES * SPLASH_DRAFT_CONVOLUTION_TAPS,
                                        layout.hiddenSize, "draft convolution elements"),
      kBFloat16Bytes, "draft convolution bytes");
  const uint64_t headNormBytes = checkedMultiply<WeightStoreError>(
      layout.attentionHeadDimension, kBFloat16Bytes,
      "draft head norm bytes");

  const bool dspine = layout.kind == DraftKind::DSpine;
  // A DSpine draft's norms round before they weight, as its release's
  // reference does (ops::NormWeights::roundsNormalized).
  const auto readHiddenNorm = [&](WeightFile &file, std::string_view label) {
    ops::NormWeights norm = readNorm(file, layout.hiddenSize, false, label);
    norm.roundsNormalized = dspine;
    return norm;
  };
  for (uint32_t layerIndex = 0; layerIndex < layout.layers; ++layerIndex) {
    WeightFile file = files.layer(layerIndex);
    DFlashDraftLayerWeights layer;
    layer.inputNorm = readHiddenNorm(file, "input-norm");
    if (!dspine) {
      layer.attentionConvolution = file.section(convolutionBytes, "attention-convolution");
      layer.attentionDynamic = readBlockProjection(file, layout.dynamicSize, layout.hiddenSize, "attention-dynamic");
    }
    layer.qkvProjection = readBlockProjection(
        file, layout.qkvSize, layout.hiddenSize, "qkv");
    layer.queryNorm = file.section(headNormBytes, "query-norm");
    layer.keyNorm = file.section(headNormBytes, "key-norm");
    layer.outputProjection = readBlockProjection(
        file, layout.hiddenSize, layout.attentionSize,
        "attention-output");
    layer.postAttentionNorm = readHiddenNorm(file, "post-attention-norm");
    if (!dspine) {
      layer.mlpConvolution = file.section(convolutionBytes, "mlp-convolution");
      layer.mlpDynamic = readBlockProjection(file, layout.dynamicSize, layout.hiddenSize, "mlp-dynamic");
    }
    layer.gateProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection = readBlockProjection(
        file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
    if (dspine) {
      layer.bridgeRead = readBlockProjection(file, layout.codeSize, layout.hiddenSize, "bridge-read");
      layer.bridgeWrite = readBlockProjection(file, layout.hiddenSize, layout.bridgeRank, "bridge-write");
    }
    file.finish();
    result.files.push_back(file.record());
    result.layers.push_back(std::move(layer));
  }

  {
    WeightFile file = files.model();
    result.contextProjection = readBlockProjection(
        file, layout.hiddenSize, layout.targetHiddenSize(),
        "context-projection");
    result.hiddenNorm = readHiddenNorm(file, "hidden-norm");
    result.finalNorm = readHiddenNorm(file, "final-norm");
    const auto codebookBytes = [&](uint32_t width) {
      return checkedMultiply<WeightStoreError>(
          checkedMultiply<WeightStoreError>(layout.vocabularySize, width, "draft codebook elements"), kBFloat16Bytes,
          "draft codebook bytes");
    };
    if (dspine) {
      const uint32_t rank = layout.bridgeRank;
      result.bridgeCode = readBlockProjection(file, 3 * rank, layout.codeSize, "bridge-code");
      result.bridgeSender = result.bridgeCode.rows(backend, {{rank, 2 * rank}});
      result.bridgeGateBias = file.section(uint64_t{rank} * kBFloat16Bytes, "bridge-gate-bias");
      result.bridgeCodebook = file.section(codebookBytes(layout.codeSize), "bridge-codebook");
      result.senderTable = backend.allocateBuffer(codebookBytes(rank), metal::BufferStorage::Private,
                                                  "draft sender table");
    } else {
      result.selectorProjection = readBlockProjection(file, layout.selectorRank, layout.hiddenSize, "selector");
      result.predecessorCodebook = file.section(codebookBytes(layout.selectorRank), "predecessor-codebook");
      result.successorCodebook = file.section(codebookBytes(layout.selectorRank), "successor-codebook");
    }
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
