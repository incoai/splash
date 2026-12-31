#include "model/QwenTarget.hpp"

#include "model/Flint.hpp"
#include "model/LoraAdapter.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Embedding.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Lora.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

// A sequence and each state it captures bind every GDN layer's cells, and the auxiliary cells if there are any.
void requirePrefillStates(const QwenTargetGeometry &geometry, const QwenTargetPrefillSequence &sequence) {
  const auto everyLayer = [&](std::span<const metal::MetalBuffer> views) {
    return views.size() == geometry.stateLayout.layers;
  };
  const bool auxiliary = geometry.stateLayout.auxiliaryBytes != 0;
  if (!everyLayer(sequence.convolutionIn) || !everyLayer(sequence.convolutionOut) ||
      !everyLayer(sequence.recurrentIn) || !everyLayer(sequence.recurrentOut) ||
      (auxiliary && (!sequence.auxiliaryIn || !sequence.auxiliaryOut)) ||
      !std::ranges::all_of(sequence.stateCaptures, [&](const QwenTargetStateCapture &capture) {
        return everyLayer(capture.convolution) && everyLayer(capture.recurrent) && (capture.auxiliary || !auxiliary);
      }) ||
      (!sequence.endCodes.empty() && !everyLayer(sequence.endCodes)))
    throw std::invalid_argument("Qwen prefill state layer mismatch");
}

} // namespace

void QwenTargetGeometry::finish(std::span<const ops::BlockMoeWeights *const> moeBlocks,
                                const ops::Projection &logits) {
  moeRouterFormat = ops::moeRouterFormat(moeBlocks);
  for (const auto *block : moeBlocks)
    routedLoraRank = std::max(routedLoraRank, block->routedLora.maxRank);
  moeInt8Routes = ops::moeInt8Routes(moeBlocks);
  moeCodedIntermediate = ops::moeCodedIntermediate(moeBlocks);
  moeGridLookupExperts = ops::moeGridLookupExperts(moeBlocks);
  // One workspace serves every layer, so a single trellis block decides for all.
  moeTrellisExperts =
      std::ranges::any_of(moeBlocks, [](const auto *block) { return block->gate.routed.isTrellis(); });
  prefillProjections = decodeProjections;
  include(logits);
  for (const ops::QuantizedSegment &segment : logits.blocks().segments)
    if (segment.norms) headNormBytes += alignWeightOffset(segment.norms.sizeBytes());
  // The draft's head is a view of some of the head's rows: the head's shape with fewer outputs and no LoRA update.
  ops::ProjectionShape subset = logits.shape();
  subset.loraValues = 0;
  if (logits.lora) decodeProjections.push_back(subset);
  subset.outputSize = draftVocabulary.columns(vocabularySize);
  decodeProjections.push_back(subset);
  if (narrowDraftVocabulary != ops::DraftVocabulary{}) {
    ops::ProjectionShape narrow = subset;
    narrow.outputSize = narrowDraftVocabulary.columns(vocabularySize);
    narrow.planOutputs = subset.outputSize;
    decodeProjections.push_back(narrow);
  }
  for (auto *shapes : {&prefillProjections, &decodeProjections, &gateUpProjections}) {
    std::sort(shapes->begin(), shapes->end());
    shapes->erase(std::unique(shapes->begin(), shapes->end()), shapes->end());
  }
}

void includeDenseFfn(QwenTargetGeometry &geometry, ops::SwiGluProjections ffn) {
  const ops::ProjectionShape gate = ffn.gate->shape(), up = ffn.up->shape();
  if (gate.outputSize != up.outputSize || gate.inputSize != up.inputSize || gate.rotated != up.rotated)
    throw WeightStoreError("fused gate/up projections must have matching shapes");
  geometry.include(*ffn.gate);
  geometry.include(*ffn.up);
  geometry.include(*ffn.down);
  geometry.gateUpProjections.push_back(up);
}

QwenTarget::QwenTarget(const QwenTargetWeightsBase &weights, const QwenTargetGeometry &geometry,
                       metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : weightsBase_(weights), geometry_(geometry), backend_(backend), operators_(operators) {
  if (!geometry_.valid()) throw std::invalid_argument("Qwen target weights do not match execution geometry");
}

void QwenTarget::requireSharedAttention() const {
  if (!ops::PagedAttention::compiles(geometry_.attentionQueryHeads, geometry_.kvLayout, geometry_.attentionGate,
                                     geometry_.rotaryPairs, geometry_.attentionGatesAfterQueries))
    throw std::invalid_argument("no attention kernel for the target's output gate and RoPE");
}

void QwenTarget::requireDraftRows(DraftReads reads, bool normedTokens) const {
  if (geometry_.draftReads != reads || geometry_.draftEmbeddingNorm != normedTokens)
    throw std::invalid_argument("the target captures and embeds other rows than its family's drafts read");
}

QwenTarget::~QwenTarget() = default;

QwenTargetScratchBytes QwenTarget::allocatedScratchBytes() const noexcept { return {}; }

std::vector<metal::MetalBuffer> QwenTarget::scratchBuffers() const { return {}; }

void QwenTarget::writeScratchConstants() {}

const ops::Projection &QwenTarget::vocabularyProjection() const noexcept {
  return weightsBase_.logitsProjection;
}

void QwenTarget::addInsideCapture(metal::CommandGraph &, metal::MetalBuffer, metal::MetalBuffer) const {}

void QwenTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                              metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                              const ops::HeadRanks &ranks, std::span<const ops::LinearLoraRows> owners,
                              metal::MetalBuffer loraInput) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {}, ranks, owners,
          std::move(loraInput));
}

void QwenTarget::prepareVerifyLane(uint32_t, uint64_t, const QwenTargetRequest &, std::span<const uint32_t>) {}

void QwenTarget::startVerifyReads() {}

std::vector<uint32_t> QwenTarget::verifyTableRows(const ops::LaneRows &) const { return {}; }

void QwenTarget::addVerifyInput(metal::CommandGraph &, const QwenVerifyInput &) const {}

void QwenTarget::addEmbedding(metal::CommandGraph &graph,
                              metal::MetalBuffer tokens,
                              metal::MetalBuffer hidden,
                              uint32_t rows, ops::StepKind step) const {
  const ops::EmbeddingWeights table = tokenTable(graph, tokens, rows, step, false);
  ops::Embedding::add(graph, std::move(tokens), table, std::move(hidden), rows, geometry_.residualElement());
}

ops::LinearLoraRows QwenTarget::headOwner(const RequestAdapter &adapter, uint32_t count) const {
  const auto &base = vocabularyProjection();
  const auto *update = !adapter ? (base.lora ? &base.lora : nullptr)
                                : (*adapter ? (*adapter)->find(0, LoraProjection::Head) : nullptr);
  const auto *saved = !adapter ? (weightsBase_.startupSavedHead ? &*weightsBase_.startupSavedHead : nullptr)
                               : (*adapter ? (*adapter)->savedHead() : nullptr);
  const uint32_t tokens = !adapter ? weightsBase_.startupTokenizerSize : (*adapter ? (*adapter)->tokenizerSize() : 0);
  return {count, update, {}, 0, saved, nullptr, tokens};
}

const ops::QuantizedSegment *QwenTarget::savedEmbedding(const RequestAdapter &adapter) const {
  return !adapter ? (weightsBase_.startupSavedEmbedding ? &*weightsBase_.startupSavedEmbedding : nullptr)
                  : (*adapter ? (*adapter)->savedEmbedding() : nullptr);
}

void QwenTarget::addSavedEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                                  uint32_t rows, const RequestAdapter &adapter, uint32_t count,
                                  uint32_t first, metal::MetalBuffer indices, uint32_t indexBase) const {
  if (const auto *table = savedEmbedding(adapter)) {
    const ops::EmbeddingWeights embedding(table->outputSize, table->inputSize,
                                           ops::StoredRows(table->plane0, table->formatId));
    ops::Embedding::addOwned(graph, tokens, embedding, hidden, rows, count, first, indices, indexBase,
                             geometry_.residualElement());
  }
  const auto *update = !adapter ? (weightsBase_.startupEmbeddingLora ? &*weightsBase_.startupEmbeddingLora : nullptr)
                                : (*adapter ? (*adapter)->embeddingLora() : nullptr);
  if (!count) return;
  const uint32_t width = weightsBase_.tokenEmbedding.inputSize;
  const uint32_t vocab = weightsBase_.tokenEmbedding.outputSize;
  const auto *replacement = !adapter
      ? (weightsBase_.startupEmbeddingTokens ? &*weightsBase_.startupEmbeddingTokens : nullptr)
      : (*adapter ? (*adapter)->embeddingTokens() : nullptr);
  if (replacement)
    ops::Embedding::addTokenRowsOwned(graph, tokens, replacement->tokenIds, replacement->rows, hidden, rows, width,
                                      replacement->count, count, first, indices, indexBase, geometry_.residualElement(),
                                      replacement->formatId);
  if (update)
    ops::Embedding::addLoraOwned(graph, tokens, update->tokenRows, update->hiddenColumns, update->magnitudes,
                                 hidden, rows, vocab, width, update->rank, count, first, indices, indexBase,
                                 geometry_.residualElement());
}

void QwenTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                                   uint32_t rows) const {
  const ops::EmbeddingWeights table = tokenTable(graph, tokens, rows, ops::StepKind::Decode, true);
  ops::Embedding::add(graph, std::move(tokens), table, std::move(hidden), rows);
}

ops::EmbeddingWeights QwenTarget::tokenTable(metal::CommandGraph &, metal::MetalBuffer &, uint32_t, ops::StepKind,
                                             bool) const {
  return weightsBase_.tokenEmbedding;
}

void QwenTarget::addStateCommit(metal::CommandGraph &, QwenTargetCommitBuffers buffers,
                                const ops::StepRows &step) const {
  if (!step.lanes || step.lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid Qwen state commit batch");
  if (geometry_.stateLayout.auxiliaryBytes &&
      (buffers.auxiliaryIn.size() != step.lanes || buffers.auxiliaryOut.size() != step.lanes))
    throw std::invalid_argument("Qwen state commit lane without its auxiliary state");
}

bool QwenTarget::foldsState() const noexcept { return !geometry_.stateLayout.auxiliaryBytes; }

void QwenTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                              const ops::StepRows &) const {
  if (!foldsState())
    throw std::logic_error("a target that folds no state captures none in decode");
  if (!geometry_.stateLayout.layers)
    return;
  ops::GDN::addFold(graph,
                    {std::move(buffers.state), std::move(buffers.gdnTape), std::move(buffers.retainedRows),
                     std::move(buffers.fold)},
                    geometry_.gdnShape(), geometry_.stateLayout.layers, rows, geometry_.stateLayout.strides(),
                    geometry_.stateLayout.cachedRecurrentLayerBytes(), geometry_.stateLayout.cachedCodes);
}

void QwenTarget::requireLayers(size_t layers, size_t attentionLayers) const {
  if (layers != geometry_.layers || attentionLayers != geometry_.kvLayout.attentionLayers)
    throw std::invalid_argument("Qwen target weights do not match execution geometry");
}

void QwenTarget::requireLayerPartition(uint32_t gdnLayers, uint32_t attentionLayers) const {
  if (gdnLayers != geometry_.stateLayout.layers || attentionLayers != geometry_.kvLayout.attentionLayers)
    throw std::logic_error("Qwen target layer partition mismatch");
}

void QwenTarget::requirePrefill(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                                QwenPrefillLayers layers) const {
  if (chunks.empty() || kv.layers().size() != geometry_.kvLayout.attentionLayers || layers.first >= layers.end ||
      layers.end > geometry_.layers)
    throw std::invalid_argument("invalid Qwen prefill");
}

ops::AneFfn *QwenTarget::splitOf(std::span<const QwenTargetPrefillChunk> chunks, QwenPrefillLayers layers,
                                 ops::AneFfn *aneFfn) const {
  uint32_t rows = 0;
  for (const QwenTargetPrefillChunk &chunk : chunks) rows += chunk.rows;
  if (!aneFfn || !aneFfn->splits(rows) ||
      std::ranges::any_of(chunks, [](const auto &chunk) {
        return std::ranges::any_of(chunk.sequences, [](const auto &sequence) {
          const auto &adapter = sequence.request.adapter;
          return adapter && *adapter && (*adapter)->affectsDenseFfn();
        });
      })) return nullptr;
  const uint32_t first = aneFfn->firstStepRows(rows);
  if (layers.first || layers.end != geometry_.layers || chunks.front().rows != first ||
      chunks.size() != (first < rows ? 2u : 1u))
    throw std::invalid_argument("a Qwen prefill the Neural Engine splits runs whole, in its steps' chunks");
  return aneFfn;
}

QwenTarget::PrefillStep QwenTarget::prefillStep(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                                const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                ops::AneFfn *aneFfn) const {
  if (chunk.sequences.empty() || chunk.sequences.size() > ExecutionLimits::maximumBatchWidth || !chunk.rows ||
      chunk.rows > ExecutionLimits::prefillTokenBudget)
    throw std::invalid_argument("invalid Qwen prefill chunk");
  PrefillStep step{graph, chunk.buffers, chunk.sequences, chunk.rows, kv.layers(), spilled};
  step.decode = chunk.decode;
  if (step.decode && (step.decode->step.lanes != chunk.sequences.size() || step.decode->step.rows != chunk.rows))
    throw std::invalid_argument("a Qwen decode step's lanes or rows do not match its chunk");
  for (size_t index = 0; index < chunk.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
    // A decode lane's states are the step's.
    if (!step.decode) requirePrefillStates(geometry_, sequence);
    else if (geometry_.stateLayout.auxiliaryBytes && !sequence.auxiliaryIn)
      throw std::invalid_argument("Qwen decode lane without its auxiliary state");
    step.chunks[index] = sequence.chunk;
    if (sequence.pageTables.size() != geometry_.kvLayout.blockPages())
      throw std::invalid_argument("a Qwen prefill sequence's page tables do not match its blocks' pages");
  }
  std::vector<metal::MetalBuffer> tables(chunk.sequences.size());
  for (uint32_t page = 0; page < geometry_.kvLayout.blockPages(); ++page) {
    for (size_t index = 0; index < chunk.sequences.size(); ++index)
      tables[index] = chunk.sequences[index].pageTables[page];
    step.pageTables.push_back(ops::laneTable({tables}));
  }
  if (geometry_.stateLayout.auxiliaryBytes) {
    std::vector<metal::MetalBuffer> in, out;
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
      in.push_back(sequence.auxiliaryIn);
      out.push_back(sequence.auxiliaryOut);
    }
    step.auxiliary = step.decode ? ops::laneTable({in}) : ops::laneTable({in, out});
  }
  if (geometry_.ffnKind == QwenFfnKind::SparseMoe)
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, chunk.rows,
                              chunk.decode ? ops::StepKind::Decode : ops::StepKind::Prefill);
  step.aneFfn = aneFfn;
  step.lora = chunk.lora;
  step.selectsAdapter = std::ranges::any_of(step.sequences, [](const auto &s) { return s.request.adapter.has_value(); });
  if (step.decode && step.selectsAdapter) {
    std::array<uint64_t, ExecutionLimits::maximumBatchWidth> masks{};
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto &adapter = step.sequences[lane].request.adapter;
      const auto found = std::find_if(step.verifyOwners.begin(), step.verifyOwners.end(),
                                      [&](const auto &owner) { return *owner.adapter == adapter; });
      const auto group = uint32_t(found - step.verifyOwners.begin());
      if (found == step.verifyOwners.end()) step.verifyOwners.push_back({.adapter = &adapter});
      masks[group] |= uint64_t{1} << lane;
    }
    // With one owner the physical padding may use its update too, unread.
    if (step.verifyOwners.size() == 1) {
      step.verifyOwners.front().count = step.rows;
    } else {
      const auto &layout = step.decode->step;
      uint64_t offset = 0;
      for (size_t i = 0; i < step.verifyOwners.size(); ++i) {
        auto &owner = step.verifyOwners[i];
        const uint64_t bytes = std::min(layout.rows, uint32_t(std::popcount(masks[i])) * layout.laneCap) *
                               sizeof(uint32_t);
        owner.indices = backend_.view(step.lora.verifyIndices, offset, bytes);
        owner.count = ops::lora::addVerifyOwnerRows(graph, chunk.buffers.laneRows, layout, masks[i], owner.indices);
        offset += bytes;
      }
    }
  }
  return step;
}

QwenTarget::PrefillStep::Owners QwenTarget::loraOwners(const PrefillStep &step, LoraProjection target,
                                                       const ops::Projection &base, bool outputRows) const {
  PrefillStep::Owners result;
  if (!step.selectsAdapter) return result;
  const bool global = target == LoraProjection::Head || target == LoraProjection::FinalHyperDown ||
                      target == LoraProjection::FinalHyperUp;
  const auto update = [&](const RequestAdapter &adapter) -> const ops::ProjectionLora * {
    if (!adapter) return base.lora ? &base.lora : nullptr;
    return *adapter ? (*adapter)->find(global ? 0 : step.weightLayer, target) : nullptr;
  };
  const auto replacement = [&](const RequestAdapter &adapter) -> const ops::ProjectionReplacement * {
    if (!adapter) return base.replacement ? &base.replacement : nullptr;
    return *adapter ? (*adapter)->findReplacement(global ? 0 : step.weightLayer, target)
                    : nullptr;
  };
  if (step.decode) {
    for (const auto &owner : step.verifyOwners)
      if (target == LoraProjection::Head) {
        auto selected = headOwner(*owner.adapter, owner.count);
        selected.indices = owner.indices;
        result.push_back(std::move(selected));
      } else result.push_back({owner.count, update(*owner.adapter), owner.indices, 0, nullptr,
                               replacement(*owner.adapter)});
  } else {
    for (const auto &sequence : step.sequences) {
      const uint32_t count = outputRows && !step.readRows.empty() ? 1 : sequence.rows;
      auto selected = target == LoraProjection::Head ? headOwner(sequence.request.adapter, count)
          : ops::LinearLoraRows{count, update(sequence.request.adapter), {}, 0, nullptr,
                                replacement(sequence.request.adapter)};
      if (!result.empty() && result.back().update == selected.update &&
          result.back().savedHead == selected.savedHead &&
          result.back().tokenizerSize == selected.tokenizerSize &&
          result.back().replacement == selected.replacement) result.back().count += count;
      else result.push_back(std::move(selected));
    }
  }
  return result;
}

ops::PreparedInput QwenTarget::addOwnedProjection(const PrefillStep &step, LoraProjection target,
                                                  ops::LinearBuffers buffers, const ops::Projection &base,
                                                  const ops::LinearPlan &plan, bool outputRows) const {
  const auto owners = loraOwners(step, target, base, outputRows);
  buffers.loraInput = step.lora.input;
  return linear(step).add(step.graph, std::move(buffers), base, plan, nullptr, {owners.data(), owners.size()});
}

ops::LinearInput QwenTarget::projectionInput(const PrefillStep &step, LoraProjection target,
                                             const ops::Projection &base, const ops::LinearPlan &plan,
                                             bool outputRows) const {
  const auto owners = loraOwners(step, target, base, outputRows);
  const bool adapted = base.lora || base.replacement ||
      (target == LoraProjection::Head && weightsBase_.startupSavedHead) ||
      std::ranges::any_of(owners, [](const auto &owner) {
    return owner.count && ((owner.update && bool(*owner.update)) || (owner.replacement && bool(*owner.replacement)) ||
                           owner.savedHead);
  });
  return adapted ? ops::LinearInput::Plain : plan.input();
}

void QwenTarget::planAttention(PrefillStep &step) const {
  const ops::AttentionWorkspace workspace{step.buffers.attentionPartials.sizeBytes(),
                                          step.buffers.attentionStatistics.sizeBytes()};
  const ops::StepKind kind = step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill;
  step.attention.emplace(operators_.attention(step.attentionSequences(), geometry_.attentionQueryHeads,
                                              geometry_.kvLayout, workspace, kind,
                                              {.selectedBlocks = geometry_.indexerTopBlocks}));
  if (const uint32_t window = geometry_.kvLayout.windowTokens)
    step.windowedAttention.emplace(operators_.attention(step.attentionSequences(), geometry_.attentionQueryHeads,
                                                        geometry_.kvLayout, workspace, kind,
                                                        {.windowTokens = window}));
  for (const auto *plan : {&step.attention, &step.windowedAttention})
    if (*plan && (*plan)->stepSplits())
      ops::PagedAttention::addStepSplits(step.graph, **plan, step.attentionRows(plan == &step.windowedAttention));
}

ops::LaneTable QwenTarget::addPrefillHistories(PrefillStep &step, uint32_t layer,
                                               std::span<ops::AttentionHistory> histories,
                                               std::span<const ops::AttentionBlocks> blocks) const {
  const ops::LaneTable &pageTables = step.pageTables[geometry_.kvLayout.blockPage(layer)];
  std::vector<metal::MetalBuffer> tables;
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const uint32_t firstPage = sequence.chunk.committed_tokens / kv::kPageTokens;
    // Only a single chunk's lists cover the whole command: a later chunk could attend to other blocks of this layer.
    const ops::AttentionBlocks lists = blocks.empty() ? ops::AttentionBlocks{} : blocks[index];
    const uint32_t count = step.alone && lists.stride ? step.attention->sequences()[index].lists() : 0;
    const uint32_t unread = count ? kv::attentionLists(step.unreadRows(sequence), lists.listRows) : 0;
    ops::AttentionBlocks read = lists;
    read.list += unread;
    const PrefillKv history =
        step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                             kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                             {(*pageTables)[index], step.kvLayers[layer]}, read, count - unread);
    histories[index] = {history.kv, lists};
    tables.push_back(history.table);
  }
  return step.spilled.active() ? ops::laneTable({tables}) : pageTables;
}

void QwenTarget::addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                                 const ops::LaneTable &pageTables, std::span<const uint32_t> committed,
                                 uint32_t laneRows, const metal::MetalBuffer &paths) const {
  ops::PagedAttention::addPathCommit(graph, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

void QwenTarget::planOutputRows(PrefillStep &step, uint32_t index, bool whole) const {
  step.readRows.clear();
  // A decode step reads every row's logits.
  if (step.decode || index + 1 != geometry_.layers || whole || step.sequences.size() == step.rows) return;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    step.readRows.push_back(sequence.rowBegin + sequence.rows - 1);
  if (step.moe)
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, step.outputRows(), ops::StepKind::Prefill);
}

metal::MetalBuffer QwenTarget::addReadResidual(const PrefillStep &step, metal::MetalBuffer rows,
                                               metal::MetalBuffer gathered) const {
  if (step.readRows.empty()) return rows;
  if (!gathered) gathered = step.buffers.normalized;
  addReadGather(step, rows, gathered, geometry_.hiddenSize, geometry_.residualElement());
  return gathered;
}

void QwenTarget::addReadGather(const PrefillStep &step, const metal::MetalBuffer &rows,
                               const metal::MetalBuffer &gathered, uint32_t width, ops::FloatOutput element) const {
  for (uint32_t row = 0; row < step.readRows.size(); ++row)
    ops::RowCopy::add(step.graph, rows, {step.readRows[row], width, 0, element}, gathered, {row, width, 0, element},
                      1, width);
}

void QwenTarget::addReadRows(const PrefillStep &step, const metal::MetalBuffer &compact,
                             const metal::MetalBuffer &output) const {
  const uint32_t width = geometry_.hiddenSize;
  const ops::FloatOutput element = geometry_.residualElement();
  for (auto row = static_cast<uint32_t>(step.readRows.size()); row--;)
    ops::RowCopy::add(step.graph, compact, {row, width, 0, element}, output, {step.readRows[row], width, 0, element},
                      1, width);
}

std::vector<ops::GdnPrefillCapture> QwenTarget::recurrentCaptures(const QwenTargetPrefillSequence &sequence,
                                                                  uint32_t layer) {
  std::vector<ops::GdnPrefillCapture> captures;
  captures.reserve(sequence.stateCaptures.size() + 1);
  for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
    captures.push_back({capture.row, capture.convolution[layer], capture.recurrent[layer]});
  if (!sequence.endCodes.empty())
    captures.push_back({sequence.rows, {}, sequence.endCodes[layer]});
  return captures;
}

// A decode step scans each lane's rows along its tree into its tape, a prompt sequence's in order.
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenGdnWeights &mixer, ops::PreparedInput normalized,
                                 BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;
  addOwnedProjection(step, LoraProjection::GdnInput,
                     {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch,
                      .prepared = std::move(normalized)},
                     mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));
  const ops::LinearPlan outputPlan = linear.plan(
      mixer.outputProjection, step.rows, output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
  const auto timeBias = [&](const RequestAdapter &adapter) -> const metal::MetalBuffer & {
    if (adapter) {
      if (*adapter)
        if (const auto *bias = (*adapter)->timeBias(step.weightLayer)) return *bias;
      return mixer.timeBias;
    }
    if (step.weightLayer < weightsBase_.startupTimeBias.size() && weightsBase_.startupTimeBias[step.weightLayer])
      return weightsBase_.startupTimeBias[step.weightLayer];
    return mixer.timeBias;
  };
  ops::PreparedInput hidden;
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const auto &firstBias = timeBias(step.sequences.front().request.adapter);
    const bool mixedBias = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
      return &timeBias(sequence.request.adapter) != &firstBias;
    });
    if (mixedBias) {
      for (uint32_t lane = 0; lane < step.sequences.size(); ++lane)
        ops::RowCopy::add(step.graph, timeBias(step.sequences[lane].request.adapter),
                          {0, geometry_.gdnValueHeads, 0}, b.gdnDecay,
                          {lane, geometry_.gdnValueHeads, 0}, 1, geometry_.gdnValueHeads);
    }
    hidden = ops::GDN::addDecode(
        step.graph,
        {b.gdnPacked, mixer.convolutionWeights, d->gdnStates, d->gdnPendingPaths, b.laneRows, step.rows,
         d->step.laneCap, mixer.decay, mixedBias ? b.gdnDecay : firstBias, mixer.mixerNorm, b.gdnHidden, d->tree,
         b.linearScratch, mixedBias},
        geometry_.gdnShape(), layer, geometry_.stateLayout.strides(), mixer.outputHeadOrder,
        projectionInput(step, LoraProjection::GdnOutput, mixer.outputProjection, outputPlan),
        operators_.gdnDecodeSimdgroups(geometry_.gdnShape(), d->step.lanes));
  } else {
    const ops::LinearInput input = projectionInput(step, LoraProjection::GdnOutput, mixer.outputProjection, outputPlan);
    hidden = {b.gdnHidden, input == ops::LinearInput::Plain ? input : outputPlan.int8Input()};
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      const auto f32 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<float>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      ops::GDN::addPrefill(
          step.graph, backend_,
          {u16(b.gdnPacked, geometry_.packedGdnWidth), mixer.convolutionWeights, sequence.convolutionIn[layer],
           sequence.convolutionOut[layer], b.gdnKeyRows, b.gdnValues, mixer.decay, timeBias(sequence.request.adapter),
           f32(b.gdnDecay, gdn_gate_values(geometry_.gdnKeyHeads, geometry_.gdnValueHeads)),
           u16(b.gdnBeta, geometry_.gdnValueHeads),
           sequence.recurrentIn[layer], sequence.recurrentOut[layer], u16(b.recurrent, geometry_.attentionWidth),
           mixer.mixerNorm, u16(b.gdnHidden, geometry_.attentionWidth)},
          geometry_.gdnShape(), sequence.rows, geometry_.stateLayout.format, mixer.outputHeadOrder,
          recurrentCaptures(sequence, layer), geometry_.stateLayout.cachedCodes,
          operators_.gdnPrefill(geometry_.gdnShape()),
          {b.linearScratch, hidden.layout, outputPlan.storageRows(), sequence.rowBegin});
    }
  }
  addOwnedProjection(step, LoraProjection::GdnOutput,
                     {.input = b.gdnHidden, .output = std::move(output.rows), .residual = std::move(output.residual),
                      .scratch = b.linearScratch, .prepared = std::move(hidden)},
                     mixer.outputProjection, outputPlan);
}

// With spilled history, a prompt sequence attends staging that the step's reads fill, and a decode step attends
// through lists that those reads locate: its rows read only Full pages through their page tables.
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenAttentionWeights &mixer, ops::PreparedInput normalized,
                                 BlockOutput output, std::span<const ops::AttentionBlocks> blocks) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  if (!blocks.empty() && blocks.size() != step.sequences.size())
    throw std::invalid_argument("Qwen attention blocks do not match its sequences");
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows = step.attentionRows(variant.windowTokens != 0);
  const ops::LaneTable &pageTables = step.pageTables[geometry_.kvLayout.blockPage(layer)];
  addOwnedProjection(step, LoraProjection::AttentionInput,
             {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
              .prepared = std::move(normalized)},
             mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));

  // The q/k projection stores each row's key and value in its page slot.
  ops::PagedAttention::addProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos, b.ropeSin,
                                     b.fullQueries, step.kvLayers[layer], pageTables, sequences, rows,
                                     geometry_.attentionQueryHeads, geometry_.kvLayout, variant);
  std::vector<ops::AttentionHistory> histories(sequences.size());
  ops::LaneTable historyTables = pageTables;
  if (step.decode) {
    std::vector<ops::AttentionBlocks> attended(sequences.size());
    std::ranges::copy(blocks, attended.begin());
    // Located blocks come from spilled pages, which the projection's stores into the step's own slots do not touch.
    if (step.spilled.active()) {
      if (blocks.empty() || !blocks.front().stride)
        throw std::logic_error("a decode step over spilled K/V attends without block lists");
      // The lanes' lists lie in one buffer, one lane after another, so the reads locate them all at once.
      ops::AttentionBlocks command = blocks.front();
      command.list = 0;
      const ops::AttentionBlocks located =
          step.spilled.verify(step.graph, layer, command, step.attention->sequences().front().lists());
      for (size_t index = 0; index < blocks.size(); ++index) {
        attended[index] = located;
        attended[index].list = blocks[index].list;
      }
    }
    for (size_t index = 0; index < sequences.size(); ++index)
      histories[index] = {step.kvLayers[layer], attended[index]};
  } else {
    historyTables = addPrefillHistories(step, layer, histories, blocks);
  }
  // Only each sequence's last row is read, so only the tile that holds it attends.
  const bool lastRows = !step.readRows.empty();
  const ops::AttentionPlan &plan = variant.windowTokens ? *step.windowedAttention : *step.attention;
  const ops::LinearPlan outputPlan =
      linear.plan(mixer.outputProjection, step.outputRows(),
                  output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None, nullptr, step.rows);
  const ops::PreparedInput hidden = ops::PagedAttention::addAttention(
      step.graph, lastRows ? ops::PagedAttention::lastTiles(plan) : plan, b.fullQueries, b.attentionPartials,
      b.attentionStatistics, sequences, historyTables, histories, rows,
      {b.fullPacked, b.attentionHidden, lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
       b.linearScratch, lastRows ? ops::LinearInput::Plain :
           projectionInput(step, LoraProjection::AttentionOutput, mixer.outputProjection, outputPlan, true)},
      mixer.sinks);
  // The residual is gathered into the normalized rows, which the input projection has read by now.
  metal::MetalBuffer residual =
      output.residual ? addReadResidual(step, std::move(output.residual)) : metal::MetalBuffer{};
  addOwnedProjection(step, LoraProjection::AttentionOutput,
             {.input = b.attentionHidden, .output = std::move(output.rows), .residual = std::move(residual),
              .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan, true);

}

void QwenTarget::addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                                    ops::SwiGluProjections ffn, metal::MetalBuffer residual,
                                    metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t rows = step.outputRows();
  const ops::PrefillFfnBuffers buffers = b.ffn();
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, rows,
                                 b.linearScratch, denseFfnInput(step, ffn));
  if (step.splitsFfn()) {
    step.aneFfn->add(step.graph, index, buffers, std::move(residual), std::move(output), rows);
    return;
  }
  const auto gate = loraOwners(step, LoraProjection::Gate, *ffn.gate, true);
  const auto up = loraOwners(step, LoraProjection::Up, *ffn.up, true);
  const auto down = loraOwners(step, LoraProjection::Down, *ffn.down, true);
  const ops::SwiGluLoraRows owners{{gate.data(), gate.size()}, {up.data(), up.size()},
                                   {down.data(), down.size()}, step.lora.input};
  linear.addSwiGlu(step.graph, ffn, buffers, std::move(residual), std::move(output), rows, step.rows, normalized, owners);
}

std::optional<ops::PreparedInput> QwenTarget::addPrefillPostNormedFfn(PrefillStep &step, uint32_t index,
                                                                      ops::SwiGluProjections ffn,
                                                                      ops::PreparedInput normalized,
                                                                      metal::MetalBuffer stream,
                                                                      const ops::PostNorm &postNorm) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t rows = step.outputRows(), width = geometry_.hiddenSize;
  const ops::PrefillFfnBuffers buffers = b.ffn();
  if (step.splitsFfn()) {
    step.aneFfn->add(step.graph, index, buffers, stream, stream, rows, &postNorm);
    return std::nullopt;
  }
  const auto gate = loraOwners(step, LoraProjection::Gate, *ffn.gate, true);
  const auto up = loraOwners(step, LoraProjection::Up, *ffn.up, true);
  const auto down = loraOwners(step, LoraProjection::Down, *ffn.down, true);
  const ops::SwiGluLoraRows owners{{gate.data(), gate.size()}, {up.data(), up.size()},
                                   {down.data(), down.size()}, step.lora.input};
  linear.addGateUp(step.graph, ffn, buffers, rows, step.rows, normalized, owners);
  addOwnedProjection(step, LoraProjection::Down,
                     {.input = buffers.intermediate, .output = postNorm.rows, .scratch = buffers.scratch},
                     *ffn.down, linear.plan(*ffn.down, rows, ops::LinearEpilogue::None, nullptr, step.rows), true);
  if (const std::optional<ops::NextNorm> &next = postNorm.next)
    return ops::Normalization::addRmsResidualRms(step.graph, postNorm.rows, postNorm.weights, std::move(stream),
                                                 next->weights, next->output, width, rows, next->scratch,
                                                 next->layout);
  ops::Normalization::addRmsResidual(step.graph, postNorm.rows, postNorm.weights, std::move(stream), width, rows);
  return std::nullopt;
}

ops::LinearInput QwenTarget::denseFfnInput(const PrefillStep &step, ops::SwiGluProjections ffn) const {
  if (step.splitsFfn()) return ops::LinearInput::Plain;
  const auto gate = loraOwners(step, LoraProjection::Gate, *ffn.gate, true);
  const auto up = loraOwners(step, LoraProjection::Up, *ffn.up, true);
  const ops::SwiGluLoraRows owners{{gate.data(), gate.size()}, {up.data(), up.size()}, {}, step.lora.input};
  if (step.selectsAdapter || ffn.gate->lora || ffn.up->lora || ffn.gate->replacement || ffn.up->replacement)
    return ops::LinearInput::Plain;
  return linear(step).swiGluInput(ffn, step.outputRows(), step.rows, owners.separatesGate());
}

// A decode step's lanes route their rows alone (ops::MoeBuffers::lanes).
void QwenTarget::planSharedExpert(PrefillStep &step, const ops::BlockMoeWeights &ffn) const {
  step.ffn.replaceShared = !step.selectsAdapter && ffn.sharedLora;
  step.ffn.sharedLora = step.selectsAdapter && ffn.gate.shared.outputSize;
  if (!step.selectsAdapter || !ffn.gate.shared.outputSize) return;
  const auto updated = [&](const RequestAdapter &adapter, LoraProjection target, const ops::Projection &base) {
    const auto *update = !adapter ? (base.lora ? &base.lora : nullptr)
                                  : (*adapter ? (*adapter)->find(step.weightLayer, target) : nullptr);
    const auto *replacement = !adapter ? (base.replacement ? &base.replacement : nullptr)
        : (*adapter ? (*adapter)->findReplacement(step.weightLayer, target) : nullptr);
    return (update && bool(*update)) || (replacement && bool(*replacement));
  };
  step.ffn.replaceShared = std::ranges::all_of(step.sequences, [&](const auto &sequence) {
    const auto &adapter = sequence.request.adapter;
    return updated(adapter, LoraProjection::SharedGate, ffn.sharedGateProjection) ||
           updated(adapter, LoraProjection::SharedUp, ffn.sharedUpProjection) ||
           updated(adapter, LoraProjection::SharedDown, ffn.sharedDownProjection);
  });
}

void QwenTarget::addOwnedRouting(PrefillStep &step, const ops::BlockMoeWeights &ffn) const {
  const auto router = loraOwners(step, LoraProjection::Router, ffn.routerProjection, true);
  const auto scalar = loraOwners(step, LoraProjection::SharedScalarGate, ffn.sharedScalarGateProjection, true);
  ops::MoE::addRouting(step.graph, step.ffn, ffn, *step.moe,
                       {router.data(), router.size()}, {scalar.data(), scalar.size()});
}

void QwenTarget::planRoutedExperts(PrefillStep &step, const ops::BlockMoeWeights &ffn) const {
  step.ffn.routedLoraOwners = {};
  if (step.routedLoraPlan) {
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, step.outputRows(),
                              step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill);
    step.routedLoraPlan = false;
  }
  if (!step.selectsAdapter && !ffn.routedLora.projectionMask) return;
  uint32_t begin = 0;
  bool routedAdapters = false;
  const bool compact = !step.readRows.empty();
  for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto &sequence = step.sequences[lane];
    const auto &adapter = sequence.request.adapter;
    const auto *layer = !adapter ? (ffn.routedLora.projectionMask ? &ffn.routedLora : nullptr)
                                 : (*adapter ? (*adapter)->routed(step.weightLayer) : nullptr);
    const uint32_t end = begin + (compact ? 1u : sequence.rows);
    step.ffn.routedLoraOwners[lane] = {layer, begin, end};
    routedAdapters = routedAdapters || (layer && layer->projectionMask);
    begin = end;
  }
  step.ffn.routedLoraScratch = step.lora.routedScratch;
  if (routedAdapters) {
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, step.outputRows(),
                              step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill, true);
    step.routedLoraPlan = true;
  }
}

void QwenTarget::addSharedExpert(PrefillStep &step, const ops::BlockMoeWeights &ffn,
                                  metal::MetalBuffer gateScratch, metal::MetalBuffer intermediate,
                                  metal::MetalBuffer zeros, metal::MetalBuffer output) const {
  if (!ffn.sharedLora && !(step.selectsAdapter && ffn.gate.shared.outputSize)) return;
  const auto &gateView = ffn.sharedGateProjection;
  const auto &upView = ffn.sharedUpProjection;
  const auto &downView = ffn.sharedDownProjection;
  const auto gate = loraOwners(step, LoraProjection::SharedGate, gateView, true);
  const auto up = loraOwners(step, LoraProjection::SharedUp, upView, true);
  const auto down = loraOwners(step, LoraProjection::SharedDown, downView, true);
  const auto updated = [](const auto &owners) {
    return std::ranges::any_of(owners, [](const auto &owner) {
      return owner.count && ((owner.update && bool(*owner.update)) ||
                             (owner.replacement && bool(*owner.replacement)));
    });
  };
  if (!step.ffn.replaceShared && !updated(gate) && !updated(up) && !updated(down)) return;
  const ops::SwiGluLoraRows owners{{gate.data(), gate.size()}, {up.data(), up.size()},
                                   {down.data(), down.size()}, step.lora.input};
  linear(step).addSwiGlu(step.graph, {&gateView, &upView, &downView},
                         {step.ffn.input, gateScratch, intermediate, step.buffers.linearScratch},
                         zeros, output, step.outputRows(), step.rows, {}, owners);
  ops::MoeBuffers shared = step.ffn;
  shared.output = output;
  if (step.ffn.replaceShared) {
    ops::lora::replaceSharedOutput(step.graph, shared, *step.moe);
  } else {
    ops::lora::replaceSharedOutput(step.graph, shared, *step.moe, gate);
    ops::lora::replaceSharedOutput(step.graph, shared, *step.moe, up);
    ops::lora::replaceSharedOutput(step.graph, shared, *step.moe, down);
  }
}

void QwenTarget::addPrefillMoeInput(PrefillStep &step, const ops::NormWeights &norm,
                                    metal::MetalBuffer residual, metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, step.outputRows());
  step.ffn = {.input = b.normalized, .residual = std::move(residual), .output = std::move(output), .scratch = b.moe};
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    step.ffn.lanes = d->step.lanes;
    step.ffn.laneRows = b.laneRows;
  }
}

void QwenTarget::addNormalizedHead(metal::CommandGraph &graph, const ops::Linear &linear,
                                   const ops::NormWeights &finalNorm, metal::MetalBuffer hidden,
                                   metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                   ops::LinearScratch scratch, const ops::HeadRanks &ranks,
                                   std::span<const ops::LinearLoraRows> owners, metal::MetalBuffer loraInput) const {
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(graph, {std::move(hidden), geometry_.residualElement()}, finalNorm, finalHidden,
                                 geometry_.hiddenSize, rows, scratch,
                                 (!owners.empty() || ranks.most || weightsBase_.startupSavedHead ||
                                  vocabularyProjection().lora || vocabularyProjection().replacement)
                                     ? ops::LinearInput::Plain : linear.plan(vocabularyProjection(), rows).input());
  addHead(graph, linear, std::move(finalHidden), std::move(logits), rows, scratch, normalized, ranks, owners,
          std::move(loraInput));
}

void QwenTarget::addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                         metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                         ops::PreparedInput prepared, const ops::HeadRanks &ranks,
                         std::span<const ops::LinearLoraRows> owners, metal::MetalBuffer loraInput) const {
  const auto startup = headOwner(RequestAdapter{}, rows);
  if (owners.empty() && startup.savedHead) owners = std::span(&startup, 1);
  const bool adapted = vocabularyProjection().lora || vocabularyProjection().replacement ||
      std::ranges::any_of(owners, [](const auto &owner) {
        return owner.count && (owner.savedHead || (owner.update && bool(*owner.update)) ||
                               (owner.replacement && bool(*owner.replacement)));
      });
  const bool finishes = geometry_.finishesLogits();
  const auto finish = finishes ? geometry_.logitFinish() : ops::LogitFinishValues{};
  const ops::LinearBuffers buffers{.input = std::move(input), .output = logits, .scratch = scratch,
                                   .prepared = prepared, .loraInput = std::move(loraInput)};
  if (ranks.most && !adapted) linear.addRankedHead(graph, buffers, vocabularyProjection(), rows, ranks);
  if (!ranks.most || adapted || graph.preparesAlternates())
    linear.addHead(graph, backend_, buffers, vocabularyProjection(), rows, owners, finish);
  const bool ownedHead = finishes && std::ranges::any_of(owners, [](const auto &owner) {
    return owner.count && owner.savedHead;
  });
  if (finishes && !ownedHead)
    ops::LogitFinish::add(graph, std::move(logits), geometry_.vocabularySize, rows, finish,
                          adapted ? metal::MetalBuffer{} : ranks.rows);
}

void QwenTarget::addCapture(metal::CommandGraph &graph, uint32_t slot, metal::MetalBuffer output,
                            uint32_t sourceRow, metal::MetalBuffer captured, uint32_t destinationRow,
                            uint32_t rows) const {
  const uint32_t width = geometry_.hiddenSize, capturedWidth = geometry_.capturedHiddenSize();
  ops::RowCopy::add(graph, std::move(output), {sourceRow, width, 0, geometry_.residualElement()}, std::move(captured),
                    {destinationRow, capturedWidth, slot * width}, rows, width);
}

void QwenTarget::addDraftCapture(const PrefillStep &step, uint32_t id, metal::MetalBuffer rows) const {
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(id))
      addCapture(step.graph, *slot, rows, 0, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, id, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t count) {
    addCapture(step.graph, slot, rows, source, step.buffers.captured, destination, count);
  });
}

namespace {

// Where a mixer's output projection writes the sum of its output and the layer's input rows.
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenGdnWeights &) {
  return b.gdnOutput;
}
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenAttentionWeights &) {
  return b.attentionOutput;
}

// The Qwen3.5 architecture, with dense or MoE FFNs. Layer l reads its rows from hidden[l & 1] and writes the other
// buffer; its mixer and its FFN each normalize their input and add their output to it.
template <class Layout, class Layer> class Qwen3_5Target final : public QwenTarget {
public:
  Qwen3_5Target(const QwenTargetWeights<Layout, Layer> &weights, const QwenTargetGeometry &geometry,
                metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    static_assert(Layout{}.relativeAttention().empty(), "the layout states the attention its target's layers run");
    requireLayers(std::span<const Layer>(weights.layers));
    requireSharedAttention();
    // Its drafts read the layers' outputs and the stored token rows.
    requireDraftRows(DraftReads::LayerOutputs, false);
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn) override {
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
    for (PrefillStep &step : steps) planAttention(step);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch, const ops::HeadRanks &ranks,
                    std::span<const ops::LinearLoraRows> owners, metal::MetalBuffer loraInput) const override {
    addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch, ranks, owners, std::move(loraInput));
  }

private:
  // For addPrefillLayers, which calls the private functions below.
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  // A layer that outputs only its read rows puts them over its input's first rows, which its mixer has read.
  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    const Layer &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const metal::MetalBuffer input = b.hidden[index & 1];
    planOutputRows(step, index);
    const metal::MetalBuffer residual = std::visit(
        [&](const auto &mixer) {
          const ops::PreparedInput normalized = ops::Normalization::addRms(
              step.graph, input, layer.inputNorm, b.normalized, geometry_.hiddenSize, step.rows, b.linearScratch,
              projectionInput(step,
                              std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>
                                  ? LoraProjection::GdnInput : LoraProjection::AttentionInput,
                              mixer.inputProjection, linear(step).plan(mixer.inputProjection, step.rows)));
          const BlockOutput block{mixerOutput(b, mixer), input};
          addPrefillMixer(step, mixer, normalized, block);
          return block.rows;
        },
        layer.mixer);
    addPrefillFfn(step, index, layer, residual, step.readRows.empty() ? b.hidden[(index & 1) ^ 1] : input);
  }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    const auto &ffn = *moe(index);
    ops::MoE::addExpertOutputs(step.graph, step.ffn, ffn, *step.moe);
    addSharedExpert(step, ffn, step.lora.sharedGate, step.lora.sharedIntermediate, {}, step.lora.sharedOutput);
    ops::MoE::addCombine(step.graph, step.ffn, ffn, *step.moe);
  }
  void addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
    const QwenTargetPrefillBuffers &b = step.buffers;
    addReadRows(step, b.hidden[index & 1], b.hidden[(index & 1) ^ 1]);
    addDraftCapture(step, index, b.hidden[(index & 1) ^ 1]);
  }
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      const auto owners = loraOwners(step, LoraProjection::Head, vocabularyProjection(), false);
      addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch, d->ranks, {owners.data(), owners.size()}, step.lora.input);
    }
    return hidden;
  }

  void addPrefillFfn(PrefillStep &step, uint32_t index, const Layer &layer, metal::MetalBuffer residual,
                     metal::MetalBuffer output) const {
    if (const std::optional<ops::SwiGluProjections> dense = denseFfn(layer))
      addPrefillDenseFfn(step, index, layer.postAttentionNorm, *dense, std::move(residual), std::move(output));
    else
      addPrefillMoeInput(step, layer.postAttentionNorm, std::move(residual), std::move(output));
  }
  const QwenTargetWeights<Layout, Layer> &weights_;
};

} // namespace

template <class Layout, class Layer>
std::unique_ptr<QwenTarget> makeQwenTarget(const QwenTargetWeights<Layout, Layer> &weights,
                                           const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                                           const ops::ExecutionPlans &operators, uint32_t) {
  return std::make_unique<Qwen3_5Target<Layout, Layer>>(weights, geometry, backend, operators);
}

template std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_8Weights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);
template std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_6MoeWeights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);
template std::unique_ptr<QwenTarget> makeQwenTarget(const FlintWeights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);

} // namespace splash::model
