#include "model/QwenTarget.hpp"

#include "model/Flint.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneAttention.hpp"
#include "ops/CpuPrefill.hpp"
#include "ops/Embedding.hpp"
#include "ops/Gemma4Ffn.hpp"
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

// A prefill sequence binds every GDN layer's state cells, in and out, and so
// does each state it captures; with auxiliary state, its cells too.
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
  moeInt8Experts = ops::moeInt8Experts(moeBlockShape(), moeBlocks);
  moeGridLookupExperts = ops::moeGridLookupExperts(moeBlocks);
  // A single workspace serves every layer. Ordinary experts use their own
  // gather and weight kernels with the same grouping.
  moeTrellisExperts =
      std::ranges::any_of(moeBlocks, [](const auto *block) { return block->gate.routed.isTrellis(); });
  prefillProjections = decodeProjections;
  include(logits);
  headRows = logits.outputSize;
  // The draft's head over its subset of the vocabulary: a view of the head's
  // rows, the head's shape over fewer of them, which the views it runs, its
  // narrower subset's rows and those each wider vocabulary adds (DFlashDraft),
  // are planned as (Projection::plannedAs), so that what holds it holds them.
  // The draft's head has no LoRA update (Runtime's draftHead): over the
  // whole vocabulary it is the head's shape without one.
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

void QwenTarget::takeCpuPrefill(double) {
  throw std::invalid_argument("--cpu-prefill splits a Gemma 4 target's prefill alone");
}

// With two geometries (Gemma 4) the full layers' too, in the
// pages' base view, rotating the pairs of their table (the rotated ones).
void QwenTarget::requireSharedAttention() const {
  const ops::AttentionTraits traits{.scoreScale = geometry_.attentionScale,
                                    .valueNorm = geometry_.valueNorm,
                                    .gatesAfterQueries = geometry_.attentionGatesAfterQueries};
  if (!ops::PagedAttention::compiles(geometry_.attentionQueryHeads, geometry_.kvLayout, geometry_.attentionGate,
                                     geometry_.rotaryPairs, traits))
    throw std::invalid_argument("no attention kernel for the target's output gate and RoPE");
  if (geometry_.twoAttentionGeometries()) {
    const QwenTargetDimensions::AttentionGeometry full = geometry_.fullAttentionGeometry();
    ops::AttentionTraits fullTraits = traits;
    fullTraits.sharedKv = full.sharedKv;
    if (!geometry_.kvLayout.hasBaseView() ||
        !ops::PagedAttention::compiles(full.queryHeads, geometry_.kvLayout.baseView(), geometry_.attentionGate,
                                       full.rotatedPairs, fullTraits))
      throw std::invalid_argument("no attention kernel for the target's full-attention geometry");
  }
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

bool QwenTarget::addHeadDraft(metal::CommandGraph &, const kv::PageStorage &, const QwenHeadDraftLane &) const {
  throw std::logic_error("the target has no proposal head");
}

void QwenTarget::addEmbedding(metal::CommandGraph &graph,
                              metal::MetalBuffer tokens,
                              metal::MetalBuffer hidden,
                              uint32_t rows) const {
  // A family whose first layer reads its rows scaled (Gemma 4's sqrt(hidden)); none of the others.
  // Scaled in fp32 before the gather's one rounding to bf16, as llama.cpp scales its F32 rows.
  if (geometry_.embeddingScale != 0.0F)
    ops::Gemma4Ffn::addScaledEmbedding(graph, tokens, weightsBase_.tokenEmbedding, hidden, rows,
                                       geometry_.embeddingScale);
  else
    ops::Embedding::add(graph, std::move(tokens), weightsBase_.tokenEmbedding, std::move(hidden), rows,
                        geometry_.residualElement());
}

void QwenTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                                   uint32_t rows) const {
  ops::Embedding::add(graph, std::move(tokens), weightsBase_.tokenEmbedding, std::move(hidden), rows);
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
    // A decode lane's states are the step's (QwenTargetDecodeBuffers).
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

// The plan of the layers no window bounds is in their geometry:
// with a base view (Gemma 4's full layers), the view's and its query heads.
void QwenTarget::planAttention(PrefillStep &step) const {
  const ops::AttentionWorkspace workspace{step.buffers.attentionPartials.sizeBytes(),
                                          step.buffers.attentionStatistics.sizeBytes()};
  const bool view = geometry_.kvLayout.hasBaseView();
  const ops::StepKind kind = step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill;
  step.attention.emplace(operators_.attention(
      step.attentionSequences(), view ? geometry_.fullAttentionQueryHeads : geometry_.attentionQueryHeads,
      view ? geometry_.kvLayout.baseView() : geometry_.kvLayout, workspace, kind,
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
    // Only a single chunk's lists cover the whole command. A later
    // chunk could attend to other blocks of this layer.
    const ops::AttentionBlocks lists = blocks.empty() ? ops::AttentionBlocks{} : blocks[index];
    const uint32_t count = step.singleStep && lists.stride ? kv::attentionLists(sequence.rows) : 0;
    const PrefillKv history =
        step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                             kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                             {(*pageTables)[index], step.kvLayers[layer]}, lists, count);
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
      geometry_.captureSlot(index) || step.sequences.size() == step.rows ||
      std::ranges::any_of(step.sequences, &QwenTargetPrefillSequence::everyRow))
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
  const uint32_t width = geometry_.hiddenSize;
  const ops::FloatOutput element = geometry_.residualElement();
  for (uint32_t row = 0; row < step.readRows.size(); ++row)
    ops::RowCopy::add(step.graph, rows, {step.readRows[row], width, 0, element}, gathered, {row, width, 0, element},
                      1, width);
  return gathered;
}

void QwenTarget::addReadRows(const PrefillStep &step, const metal::MetalBuffer &compact,
                             const metal::MetalBuffer &output) const {
  const uint32_t width = geometry_.hiddenSize;
  const ops::FloatOutput element = geometry_.residualElement();
  for (uint32_t row = 0; row < step.readRows.size(); ++row)
    ops::RowCopy::add(step.graph, compact, {row, width, 0, element}, output, {step.readRows[row], width, 0, element},
                      1, width);
}

// The mixer reads the normalized rows as its input projection's plan takes
// them (`normalized`, which the norm wrote), and its output projection reads
// the hidden rows as the decode GDN or the attention gate wrote them for its
// plan. A decode step's GDN scans each lane's rows along its tree from the
// lane's state into its tape (ops::GDN::addDecode); a prompt sequence's scans
// its rows in order from its states into theirs, capturing those inside.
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
           sequence.convolutionOut[layer], u16(b.gdnKeyRows, geometry_.gdnKeyRowsWidth()),
           u16(b.gdnValues, geometry_.attentionWidth), mixer.decay, mixer.timeBias,
           f32(b.gdnDecay, geometry_.gdnValueHeads), u16(b.gdnBeta, geometry_.gdnValueHeads),
           sequence.recurrentIn[layer], sequence.recurrentOut[layer], u16(b.recurrent, geometry_.attentionWidth),
           mixer.mixerNorm, u16(b.gdnHidden, geometry_.attentionWidth)},
          geometry_.gdnShape(), sequence.rows, geometry_.stateLayout.format, mixer.outputHeadOrder, captures,
          geometry_.stateLayout.cachedCodes, operators_.gdnPrefill());
    }
  }
  linear.add(step.graph,
             {.input = b.gdnHidden, .output = std::move(output.rows), .residual = std::move(output.residual),
              .scratch = b.linearScratch, .prepared = std::move(hidden)},
             mixer.outputProjection, outputPlan);
}

// A sequence with blocks attends through the lists of its tiles of rows. A
// prompt sequence whose history holds Index pages attends staging, which the
// step's reads of spilled K/V fill with the layer's history and the chunk's
// pages once stored; a decode step whose lanes hold Index pages attends
// through its lists, which those reads locate (SpilledKvReads::verify): its
// rows that read their page tables read only Full pages (SparseKvShape).
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenAttentionWeights &mixer, ops::PreparedInput normalized,
                                 BlockOutput output, std::span<const ops::AttentionBlocks> blocks) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  // The layer's geometry and the layout it attends in (its base
  // view for a full layer of two geometries), and its RoPE table: the full
  // layers' own (fullRopeCos) where they rotate other pairs.
  const uint32_t queryHeads = geometry_.attentionGeometry(layer).queryHeads;
  const kv::Layout layout = geometry_.kvLayout.layerLayout(layer);
  const bool fullTable = geometry_.twoAttentionGeometries() && layout.isView();
  if (!blocks.empty() && blocks.size() != step.sequences.size())
    throw std::invalid_argument("Qwen attention blocks do not match its sequences");
  // A layer that outputs its read rows alone adds its output to their
  // residual rows, which it gathers; a family whose sublayers add theirs
  // through a post norm (ffnEndsOnResidual false, or Gemma 4's sandwich
  // norms) passes none and gathers them itself (addReadResidual).
  if (!step.readRows.empty() && !output.residual && geometry_.ffnEndsOnResidual && !geometry_.sandwichNorms)
    throw std::logic_error("a Qwen prefill layer that outputs its read rows alone has no residual rows");
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows = step.attentionRows(variant.windowTokens != 0);
  const ops::LaneTable &pageTables = step.pageTables[geometry_.kvLayout.blockPage(layer)];
  if (cpuPrefill_ && !step.decode && cpuPrefill_->takes(step.rows) &&
      normalized.layout == ops::LinearInput::Plain)
    cpuPrefill_->add(step.graph, linear, layer, b.normalized, b.fullPacked, step.rows, b.linearScratch);
  else
    linear.add(step.graph,
               {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
                .prepared = std::move(normalized)},
               mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));
  // The q/k projection stores each row's key and value in its page slot.
  ops::PagedAttention::addProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm,
                                     fullTable ? b.fullRopeCos : b.ropeCos, fullTable ? b.fullRopeSin : b.ropeSin,
                                     b.fullQueries, step.kvLayers[layer], pageTables, sequences, rows, queryHeads,
                                     layout, variant);
  std::vector<ops::AttentionHistory> histories(sequences.size());
  ops::LaneTable historyTables = pageTables;
  if (step.decode) {
    std::vector<ops::AttentionBlocks> attended(sequences.size());
    std::ranges::copy(blocks, attended.begin());
    // The lists' located blocks resolve from spilled history pages, which
    // the projection's stores into the step's own slots do not touch.
    if (step.spilled.active()) {
      if (blocks.empty() || !blocks.front().stride)
        throw std::logic_error("a decode step over spilled K/V attends without block lists");
      // The lanes' lists lie in one buffer, the lists of each lane's tiles at
      // the lane cap after the lanes before it (Qwen4ExpTarget::addDecodeQsa),
      // which the reads locate at once.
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
  // Only each sequence's last row is read (planOutputRows): the tile or the
  // part of the chunk that holds it attends alone (lastTiles), and its gated
  // row is written row `index`.
  const bool lastRows = !step.readRows.empty();
  const ops::AttentionPlan &plan = variant.windowTokens ? *step.windowedAttention : *step.attention;
  const ops::LinearPlan outputPlan =
      linear.plan(mixer.outputProjection, step.outputRows(),
                  output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None, nullptr, step.rows);
  const ops::AttentionOutputRows attended{
      b.fullPacked, b.attentionHidden, lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
      b.linearScratch, lastRows ? ops::LinearInput::Plain : outputPlan.input()};
  // The history's oldest pieces that the Neural Engine takes of one sequence's rows over a whole history.
  const uint32_t pieces =
      aneAttention_ && !step.decode && !lastRows && !variant.windowTokens && !step.spilled.active() &&
              sequences.size() == 1 && ops::AneAttention::supports(layout)
          ? aneAttention_->pieces(sequences.front().committed_tokens, sequences.front().chunk_tokens)
          : 0;
  ops::PreparedInput hidden;
  if (pieces) {
    // The GPU attends the pages after them as a history of its own: K/V and queries hold their rotations, and a
    // tile's mask is relative to its history's length.
    const uint32_t pages = pieces * (ANE_ATTENTION_PIECE_TOKENS / kv::kPageTokens);
    std::array<kv::ChunkedPrefillParams, 1> rest{sequences.front()};
    rest[0].committed_tokens -= pieces * ANE_ATTENTION_PIECE_TOKENS;
    rest[0].page_table_entries -= pages;
    const metal::MetalBuffer &table = historyTables->front();
    const uint64_t skipped = uint64_t{pages} * sizeof(SplashKvPage);
    const std::vector<metal::MetalBuffer> after{backend_.view(table, skipped, table.sizeBytes() - skipped)};
    const ops::AttentionPlan shorter =
        operators_.attention(rest, queryHeads, layout,
                             {b.attentionPartials.sizeBytes(), b.attentionStatistics.sizeBytes()},
                             ops::StepKind::Prefill, {});
    const ops::AttentionJoin join =
        aneAttention_->add(step.graph, b.fullQueries, step.rows, rest[0].chunk_stride, historyTables,
                           histories.front().kv, pieces, rest[0].committed_tokens);
    hidden = ops::PagedAttention::addAttention(step.graph, shorter, b.fullQueries, b.attentionPartials,
                                               b.attentionStatistics, rest, ops::laneTable({after}), histories, rows,
                                               attended, mixer.sinks, &join);
  } else {
    hidden = ops::PagedAttention::addAttention(
        step.graph, lastRows ? ops::PagedAttention::lastTiles(plan) : plan, b.fullQueries, b.attentionPartials,
        b.attentionStatistics, sequences, historyTables, histories, rows, attended, mixer.sinks);
  }
  // A projection that adds its residual adds the read rows' own, gathered
  // into the normalized rows the input projection has read; a layer whose
  // output takes its residual later gathers them then (addReadResidual).
  metal::MetalBuffer residual =
      output.residual ? addReadResidual(step, std::move(output.residual)) : metal::MetalBuffer{};
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = std::move(output.rows), .residual = std::move(residual),
              .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

// The norm writes the rows as the FFN's first plan takes them (swiGluInput):
// a decode step's and a short chunk's gate/up plan, a longer chunk's gate.
void QwenTarget::addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                                    ops::SwiGluProjections ffn, metal::MetalBuffer residual,
                                    metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t rows = step.outputRows();
  const ops::PrefillFfnBuffers buffers = b.ffn();
  // The other step's split FFN joins once this step's mixer is encoded
  // (addPrefillLayers); read rows alone run on the GPU.
  if (step.aneFfn) step.aneFfn->join(step.graph);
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
  // The other step's split FFN joins once this step's mixer is encoded
  // (addPrefillLayers); read rows alone run on the GPU.
  if (step.aneFfn) step.aneFfn->join(step.graph);
  if (step.splitsFfn()) {
    step.aneFfn->add(step.graph, index, buffers, stream, stream, rows, &postNorm);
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

// A decode step's lanes route their rows alone (ops::MoeBuffers::lanes).
void QwenTarget::addPrefillMoeRouting(PrefillStep &step, const ops::NormWeights &norm,
                                      const ops::BlockMoeWeights &ffn, metal::MetalBuffer residual,
                                      metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, step.outputRows());
  step.ffn = {.input = b.normalized, .residual = std::move(residual), .output = std::move(output), .scratch = b.moe};
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    step.ffn.lanes = d->step.lanes;
    step.ffn.laneRows = b.laneRows;
  }
  ops::MoE::addRouting(step.graph, step.ffn, ffn, *step.moe);
}

void QwenTarget::addNormalizedHead(metal::CommandGraph &graph, const ops::Linear &linear,
                                   const ops::NormWeights &finalNorm, metal::MetalBuffer hidden,
                                   metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                   ops::LinearScratch scratch) const {
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(graph, {std::move(hidden), geometry_.residualElement()}, finalNorm, finalHidden,
                                 geometry_.hiddenSize, rows, scratch, linear.headInput(vocabularyProjection(), rows));
  addHead(graph, linear, std::move(finalHidden), std::move(logits), rows, scratch, normalized);
}

void QwenTarget::addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                         metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                         ops::PreparedInput prepared) const {
  const ops::Projection &head = vocabularyProjection();
  // Under an output keep-list the head writes its rows' logits apart, which
  // the finish then spreads over the vocabulary's.
  const metal::MetalBuffer &tokenRows = weightsBase_.headTokenRows;
  const uint32_t width = tokenRows ? head.outputSize : geometry_.vocabularySize;
  if (const uint64_t bytes = logits.sizeBytes() / geometry_.vocabularySize * width;
      tokenRows && keptLogits_.sizeBytes() < bytes)
    keptLogits_ = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "kept logits");
  const metal::MetalBuffer &output = tokenRows ? keptLogits_ : logits;
  linear.addHead(graph, backend_, {.input = std::move(input), .output = output, .scratch = scratch, .prepared = prepared},
                 head, rows);
  if (tokenRows)
    ops::LogitFinish::addKept(graph, keptLogits_, width, tokenRows, std::move(logits), geometry_.vocabularySize, rows,
                              geometry_.logitSoftcap);
  else if (geometry_.finishesLogits())
    ops::LogitFinish::add(graph, std::move(logits), geometry_.vocabularySize, rows, geometry_.logitFinish());
}

void QwenTarget::addCapture(metal::CommandGraph &graph, uint32_t slot, metal::MetalBuffer output,
                            uint32_t sourceRow, metal::MetalBuffer captured, uint32_t destinationRow,
                            uint32_t rows) const {
  const uint32_t width = geometry_.hiddenSize, capturedWidth = geometry_.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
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

// The rows a mixer's output projection adds to the layer's input rows into.
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenGdnWeights &) {
  return b.gdnOutput;
}
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenAttentionWeights &) {
  return b.attentionOutput;
}

// The Qwen3.5 architecture: Qwen3.8-27B (model/Qwen3_8.hpp, a dense FFN),
// Qwen3.6-35B-A3B (model/Qwen3_6Moe.hpp, a sparse MoE) and Flint
// (model/Flint.hpp: every layer attends, with its sinks, and its FFN is dense
// on the leading layers and a MoE block on the others). Layer l reads its
// input rows from buffers.hidden[l & 1]; its mixer and its FFN each read the
// RMS norm of the rows before them and add their output to them, into the
// other buffer. The layers the draft reads copy their output rows into the
// captured rows, and the head reads the final norm of the last layer's.
template <class Layout, class Layer> class Qwen3_5Target final : public QwenTarget {
public:
  Qwen3_5Target(const QwenTargetWeights<Layout, Layer> &weights, const QwenTargetGeometry &geometry,
                metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    static_assert(Layout{}.relativeAttention().empty(), "the layout states the attention its target's layers run");
    requireLayers(std::span<const Layer>(weights.layers));
    requireSharedAttention();
    // Its layers' outputs, which their loop captures, and its stored token
    // rows (addDraftEmbedding).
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
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                    metal::MetalBuffer) const override {
    addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch);
  }

private:
  // The shared prefill's layer loop runs the family's (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t index) const {
    return std::holds_alternative<QwenAttentionWeights>(weights_.layers[index].mixer);
  }
  // A layer whose output work runs on read rows alone (planOutputRows) ends
  // them over its input's first rows, which its mixer has read, and
  // addPrefillExperts places them.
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
    const QwenTargetPrefillBuffers &b = step.buffers;
    if (const ops::BlockMoeWeights *ffn = moe(index)) ops::MoE::addRouted(step.graph, step.ffn, *ffn, *step.moe);
    addReadRows(step, b.hidden[index & 1], b.hidden[(index & 1) ^ 1]);
    // The draft reads its layers' output rows.
    addDraftCapture(step, index, b.hidden[(index & 1) ^ 1]);
  }
  // A decode step's head reads every row's final norm.
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode)
      addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch);
    return hidden;
  }

  // The FFN of layer `index` (QwenTarget::addPrefillDenseFfn and its kin): a
  // dense FFN, or a MoE's routing, whose routed work addPrefillExperts adds.
  void addPrefillFfn(PrefillStep &step, uint32_t index, const Layer &layer, metal::MetalBuffer residual,
                     metal::MetalBuffer output) const {
    if (const std::optional<ops::SwiGluProjections> dense = denseFfn(layer))
      addPrefillDenseFfn(step, index, layer.postAttentionNorm, *dense, std::move(residual), std::move(output));
    else
      addPrefillMoeRouting(step, layer.postAttentionNorm, *qwenMoeBlock(layer), std::move(residual),
                           std::move(output));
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
