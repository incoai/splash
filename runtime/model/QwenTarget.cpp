#include "model/QwenTarget.hpp"

#include "model/Flint.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Embedding.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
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
  moeInt8Routes = ops::moeInt8Routes(moeBlocks);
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

void QwenTarget::requireDraftRows(bool inputs, bool normedTokens) const {
  if (geometry_.draftReadsLayerInputs != inputs || geometry_.draftEmbeddingNorm != normedTokens)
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

void QwenTarget::prepareVerifyLane(uint32_t, uint64_t, const QwenTargetRequest &, std::span<const uint32_t>) {}

void QwenTarget::startVerifyReads() {}

std::vector<uint32_t> QwenTarget::verifyTableRows(const ops::LaneRows &) const { return {}; }

void QwenTarget::addVerifyInput(metal::CommandGraph &, const QwenVerifyInput &) const {}

void QwenTarget::addEmbedding(metal::CommandGraph &graph,
                              metal::MetalBuffer tokens,
                              metal::MetalBuffer hidden,
                              uint32_t rows) const {
  gatherTokens(graph, std::move(tokens), std::move(hidden), rows, geometry_.residualElement(), false);
}

void QwenTarget::gatherTokens(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                              uint32_t rows, ops::FloatOutput element, bool hostTokens) const {
  const ops::EmbeddingWeights &table = weightsBase_.tokenEmbedding;
  if (!weightsBase_.streamedTokenFormat) {
    ops::Embedding::add(graph, std::move(tokens), table, std::move(hidden), rows, element);
    return;
  }
  const uint64_t rowBytes = weightsBase_.streamedTable->table().rowBytes;
  auto staging = std::ranges::find_if(tokenStaging_, [&](const TokenStaging &s) { return s.hidden.sameView(hidden); });
  if (staging == tokenStaging_.end()) {
    const uint64_t capacity = hidden.sizeBytes() / (uint64_t{table.inputSize} * ops::elementBytes(element));
    TokenStaging added{hidden, backend_.allocateBuffer(capacity * rowBytes, metal::BufferStorage::Shared, "token rows"),
                       backend_.allocateBuffer(capacity * sizeof(uint32_t), metal::BufferStorage::Shared, "token slots")};
    staging = tokenStaging_.insert(tokenStaging_.end(), std::move(added));
  }
  if (staging->rows.sizeBytes() < rows * rowBytes || tokens.sizeBytes() < uint64_t{rows} * sizeof(uint32_t))
    throw std::logic_error("token staging is smaller than its step");
  // Decode stages only a few rows, so most reads hit cache and the GPU stays awake.
  const bool decode = rows <= ExecutionLimits::stepRows(ExecutionLimits::maximumBatchWidth);
  const auto stage = [store = weightsBase_.streamedTable, tokens, staged = staging->rows, slots = staging->slots, rows, rowBytes,
              decode] {
    store->stage({static_cast<const uint32_t *>(tokens.contents()), rows},
                 {static_cast<uint8_t *>(staged.contents()), rows * rowBytes},
                 {static_cast<uint32_t *>(slots.contents()), rows}, decode ? SparseRowUse::Decode : SparseRowUse::Prefill);
  };
  if (hostTokens) stage();
  else graph.host(stage, {}, decode ? metal::HostStepGpu::Awake : metal::HostStepGpu::Idle);
  const ops::EmbeddingWeights gathered{rows, table.inputSize,
                                       ops::StoredRows(staging->rows, *weightsBase_.streamedTokenFormat)};
  ops::Embedding::add(graph, staging->slots, gathered, std::move(hidden), rows, element);
}

void QwenTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                                   uint32_t rows) const {
  gatherTokens(graph, std::move(tokens), std::move(hidden), rows, ops::FloatOutput::BFloat16, true);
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
  if (!aneFfn || !aneFfn->splits(rows)) return nullptr;
  const uint32_t first = aneFfn->firstStepRows(rows);
  const uint32_t count = first < rows ? aneFfn->stepCount(rows) : 1;
  if (layers.first || layers.end != geometry_.layers || chunks.size() != count ||
      std::ranges::any_of(chunks.first(count - 1), [&](const QwenTargetPrefillChunk &chunk) { return chunk.rows != first; }))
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
  return step;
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

void QwenTarget::planHostPages(std::span<PrefillStep *const> steps, const kv::PageStorage &kv) const {
  if (steps.empty() || !steps.front()->splitsFfn() || !steps.front()->aneFfn->history()) return;
  for (const PrefillStep *step : steps)
    if (step->decode || step->sequences.size() != 1 ||
        step->sequences.front().lane != steps.front()->sequences.front().lane || step->spilled.active() ||
        !step->attention || step->attention->chunk || step->attention->sparse)
      return;
  const kv::ChunkedPrefillParams &first = steps.front()->chunks.front(), &last = steps.back()->chunks.front();
  const uint32_t pages = steps.front()->aneFfn->history()->pages(first.committed_tokens,
                                                                 last.committed_tokens + last.chunk_tokens);
  for (PrefillStep *step : steps) step->hostPages = pages, step->hostStorage = &kv;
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

void QwenTarget::planOutputRows(PrefillStep &step, uint32_t index) const {
  step.readRows.clear();
  // A decode step reads every row's logits.
  if (step.decode || index + 1 != geometry_.layers || !geometry_.isFullAttentionLayer(index) ||
      geometry_.captureSlot(index) || step.sequences.size() == step.rows)
    return;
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

// A decode step scans each lane's rows along its tree into its tape, a prompt sequence's in order.
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenGdnWeights &mixer, ops::PreparedInput normalized,
                                 BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;
  linear.add(step.graph,
             {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch,
              .prepared = std::move(normalized)},
             mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));
  const ops::LinearPlan outputPlan = linear.plan(
      mixer.outputProjection, step.rows, output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
  ops::PreparedInput hidden;
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    hidden = ops::GDN::addDecode(
        step.graph,
        {b.gdnPacked, mixer.convolutionWeights, d->gdnStates, d->gdnPendingPaths, b.laneRows, step.rows,
         d->step.laneCap, mixer.decay, mixer.timeBias, mixer.mixerNorm, b.gdnHidden, d->tree, b.linearScratch},
        geometry_.gdnShape(), layer, geometry_.stateLayout.strides(), mixer.outputHeadOrder, outputPlan.input(),
        operators_.gdnDecodeSimdgroups(geometry_.gdnShape(), d->step.lanes));
  } else {
    hidden = {b.gdnHidden, outputPlan.int8Input()};
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      const auto f32 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<float>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      std::vector<ops::GdnPrefillCapture> captures;
      captures.reserve(sequence.stateCaptures.size() + 1);
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        captures.push_back({capture.row, capture.convolution[layer], capture.recurrent[layer]});
      if (!sequence.endCodes.empty())
        captures.push_back({sequence.rows, {}, sequence.endCodes[layer]});
      ops::GDN::addPrefill(
          step.graph, backend_,
          {u16(b.gdnPacked, geometry_.packedGdnWidth), mixer.convolutionWeights, sequence.convolutionIn[layer],
           sequence.convolutionOut[layer], b.gdnKeyRows, b.gdnValues, mixer.decay, mixer.timeBias,
           f32(b.gdnDecay, geometry_.gdnValueHeads), u16(b.gdnBeta, geometry_.gdnValueHeads),
           sequence.recurrentIn[layer], sequence.recurrentOut[layer], u16(b.recurrent, geometry_.attentionWidth),
           mixer.mixerNorm, u16(b.gdnHidden, geometry_.attentionWidth)},
          geometry_.gdnShape(), sequence.rows, geometry_.stateLayout.format, mixer.outputHeadOrder, captures,
          geometry_.stateLayout.cachedCodes, operators_.gdnPrefill(geometry_.gdnShape()),
          {b.linearScratch, hidden.layout, outputPlan.storageRows(), sequence.rowBegin});
    }
  }
  linear.add(step.graph,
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
  const ops::LinearBuffers input{.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
                                 .prepared = std::move(normalized)};
  const ops::LinearPlan inputPlan = linear.plan(mixer.inputProjection, step.rows);
  // For split FFNs, the CPU computes gates from normalized rows beside the GPU's query, key, and value projections.
  const bool cpuGate = step.splitsFfn() && step.aneFfn->takesGates();
  linear.add(step.graph, input,
             cpuGate ? step.aneFfn->addGate(step.graph, layer, b.normalized, step.rows) : mixer.inputProjection, inputPlan);
  // The q/k projection stores each row's key and value in its page slot.
  ops::PagedAttention::addProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos, b.ropeSin,
                                     b.fullQueries, step.kvLayers[layer], pageTables, sequences, rows,
                                     geometry_.attentionQueryHeads, geometry_.kvLayout, variant);
  const bool lastRows = !step.readRows.empty();
  const ops::AttentionPlan &whole = variant.windowTokens ? *step.windowedAttention : *step.attention;
  // The CPU attends its history share from the queries, alongside the split.
  ops::HistoryShare *const host =
      step.hostPages && !variant.windowTokens && !lastRows ? step.aneFfn->history() : nullptr;
  std::optional<ops::AttentionPlan> shared;
  if (host) {
    shared.emplace(ops::PagedAttention::shared(whole, step.hostPages));
    host->add(step.graph, layer, *shared, b.fullQueries, sequences.front().chunk_stride, b.attentionPartials,
              b.attentionStatistics, [&] {
                cpu::HistoryAttention::History history;
                for (const uint32_t page : step.hostStorage->tablePages((*pageTables)[0], step.hostPages)) {
                  const auto spans = step.hostStorage->layerSpans(page, layer);
                  history.push_back({spans[SPLASH_KV_KEYS].data(), spans[SPLASH_KV_VALUES].data(),
                                     reinterpret_cast<const float *>(spans[SPLASH_KV_KEY_SCALES].data()),
                                     reinterpret_cast<const float *>(spans[SPLASH_KV_VALUE_SCALES].data())});
                }
                return history;
              });
  }
  // The reduce reads these rows first; waiting before other kernels adds no cost because the CPU finishes before
  // projection.
  if (cpuGate) step.aneFfn->joinGate(step.graph, b.fullPacked);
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
  // Only each sequence's last row is read (planOutputRows). Its tile or chunk part attends alone (lastTiles), and
  // writes its gated row to row `index`.
  const ops::AttentionPlan &plan = shared ? *shared : whole;
  const ops::LinearPlan outputPlan =
      linear.plan(mixer.outputProjection, step.outputRows(),
                  output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None, nullptr, step.rows);
  // The Neural Engine returns plain rows; the step joins the layer rest with them (AneFfn::joinOutput).
  const bool handsOutput = step.splitsOutput() && !output.residual;
  const ops::PreparedInput hidden = ops::PagedAttention::addAttention(
      step.graph, lastRows ? ops::PagedAttention::lastTiles(plan) : plan, b.fullQueries, b.attentionPartials,
      b.attentionStatistics, sequences, historyTables, histories, rows,
      {b.fullPacked, b.attentionHidden, lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
       b.linearScratch, lastRows || handsOutput ? ops::LinearInput::Plain : outputPlan.input()},
      mixer.sinks, host ? std::function<void()>([&] { host->wait(step.graph); }) : std::function<void()>{});
  if (handsOutput) {
    step.aneFfn->addOutput(step.graph, layer, b.attentionHidden, step.rows);
    return;
  }
  // The residual is gathered into the normalized rows, which the input projection has read by now.
  metal::MetalBuffer residual =
      output.residual ? addReadResidual(step, std::move(output.residual)) : metal::MetalBuffer{};
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = std::move(output.rows), .residual = std::move(residual),
              .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

void QwenTarget::addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                                    ops::SwiGluProjections ffn, metal::MetalBuffer residual,
                                    metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t rows = step.outputRows();
  const ops::PrefillFfnBuffers buffers = b.ffn();
  // The oldest step joins when this step is handed over (AneFfn::add), or here before reading rows that only the GPU
  // runs.
  if (step.aneFfn && !step.splitsFfn()) step.aneFfn->join(step.graph);
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, rows,
                                 b.linearScratch, denseFfnInput(step, ffn));
  if (step.splitsFfn()) {
    step.aneFfn->add(step.graph, index, buffers, std::move(residual), std::move(output), rows);
    return;
  }
  linear.addSwiGlu(step.graph, ffn, buffers, std::move(residual), std::move(output), rows, step.rows, normalized);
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
  if (step.aneFfn && !step.splitsFfn() && !step.restBefore) step.aneFfn->join(step.graph);
  if (step.splitsFfn()) {
    step.aneFfn->add(step.graph, index, buffers, stream, stream, rows, &postNorm);
    // Join writes the rows (AneFfn::join) before the step's next layer reads them.
    if (postNorm.next) return ops::PreparedInput{postNorm.next->output, postNorm.next->layout};
    return std::nullopt;
  }
  linear.addGateUp(step.graph, ffn, buffers, rows, step.rows, normalized);
  linear.addProjection(step.graph, buffers.intermediate, *ffn.down, postNorm.rows, rows, buffers.scratch, step.rows);
  if (const std::optional<ops::NextNorm> &next = postNorm.next)
    return ops::Normalization::addRmsResidualRms(step.graph, postNorm.rows, postNorm.weights, std::move(stream),
                                                 next->weights, next->output, width, rows, next->scratch,
                                                 next->layout);
  ops::Normalization::addRmsResidual(step.graph, postNorm.rows, postNorm.weights, std::move(stream), width, rows);
  return std::nullopt;
}

ops::LinearInput QwenTarget::denseFfnInput(const PrefillStep &step, ops::SwiGluProjections ffn) const {
  if (step.splitsFfn()) return ops::LinearInput::Plain;
  return linear(step).swiGluInput(ffn, step.outputRows(), step.rows);
}

// In a decode step each lane routes only its own rows.
void QwenTarget::addPrefillMoeInput(PrefillStep &step, const ops::NormWeights &norm, metal::MetalBuffer residual,
                                    metal::MetalBuffer output) const {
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
                                   ops::LinearScratch scratch, const ops::HeadRanks &ranks) const {
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(graph, {std::move(hidden), geometry_.residualElement()}, finalNorm, finalHidden,
                                 geometry_.hiddenSize, rows, scratch, linear.plan(vocabularyProjection(), rows).input());
  addHead(graph, linear, std::move(finalHidden), std::move(logits), rows, scratch, normalized, ranks);
}

void QwenTarget::addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                         metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                         ops::PreparedInput prepared, const ops::HeadRanks &ranks) const {
  const ops::LinearBuffers buffers{.input = std::move(input), .output = logits, .scratch = scratch, .prepared = prepared};
  if (ranks.most) linear.addRankedHead(graph, buffers, vocabularyProjection(), rows, ranks);
  if (!ranks.most || graph.preparesAlternates())
    linear.add(graph, buffers, vocabularyProjection(), linear.plan(vocabularyProjection(), rows));
  if (geometry_.finishesLogits())
    ops::LogitFinish::add(graph, std::move(logits), geometry_.vocabularySize, rows, geometry_.logitFinish(), ranks.rows);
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
  if (!step.buffers.takeCapturedLayer) {
  forEachPrefillCapture(step, id, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t count) {
    addCapture(step.graph, slot, rows, source, step.buffers.captured, destination, count);
  });
    return;
  }
  std::optional<uint32_t> captured;
  const uint32_t width = geometry_.hiddenSize;
  forEachPrefillCapture(step, id, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t count) {
    ops::RowCopy::add(step.graph, rows, {source, width, 0, geometry_.residualElement()}, step.buffers.capturedLayer,
                      {destination, width, 0}, count, width);
    captured = slot;
  });
  if (captured) step.buffers.takeCapturedLayer(step.graph, *captured);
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
    requireDraftRows(false, false);
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn) override {
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
    for (PrefillStep &step : steps) planAttention(step);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override {
    addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch);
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
              linear(step).plan(mixer.inputProjection, step.rows).input());
          const BlockOutput block{mixerOutput(b, mixer), input};
          addPrefillMixer(step, mixer, normalized, block);
          return block.rows;
        },
        layer.mixer);
    addPrefillFfn(step, index, layer, residual, step.readRows.empty() ? b.hidden[(index & 1) ^ 1] : input);
  }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    ops::MoE::addRouted(step.graph, step.ffn, *moe(index), *step.moe);
  }
  void addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
    const QwenTargetPrefillBuffers &b = step.buffers;
    addReadRows(step, b.hidden[index & 1], b.hidden[(index & 1) ^ 1]);
    addDraftCapture(step, index, b.hidden[(index & 1) ^ 1]);
  }
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode)
      addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch, d->ranks);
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
