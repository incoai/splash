#include "model/NemoChonkTarget.hpp"

#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/DeltaProduct.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/TokenAttention.hpp"
#include "ops/TokenIndexer.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

constexpr uint32_t kStreams = NemoChonkLayout::kStreams;

// A read's, or a write's `part`: 0 for what it keeps, 1 for its gain.
ops::StreamFactors streamFactors(const metal::MetalBuffer &buffer, uint32_t part = 0) {
  if (!buffer.contents() || buffer.sizeBytes() < uint64_t{part + 1} * kStreams * sizeof(float))
    throw std::invalid_argument("NemoChonk's stream factors are not CPU-visible");
  ops::StreamFactors factors{};
  std::copy_n(static_cast<const float *>(buffer.contents()) + part * kStreams, kStreams, factors.begin());
  return factors;
}

} // namespace

NemoChonkTarget::NemoChonkTarget(const NemoChonkWeights &weights, const QwenTargetGeometry &geometry,
                                 metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                 uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(geometry_, backend, prefillChunks, weights.streamedTable ? weights.streamedTable->table().rowBytes : 0),
      readout_(streamFactors(weights.headRead)), pairsExperts_(geometry_.pairsExperts(operators)) {
  static_assert(NemoChonkLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights_.layers.size(),
                static_cast<size_t>(std::ranges::count_if(weights_.layers, [](const NemoChonkLayerWeights &layer) {
                  return std::holds_alternative<NemoChonkAttentionWeights>(layer.mixer);
                })));
  if (!ops::TokenAttention::compiles(weights_.layout.attention(), geometry_.kvLayout))
    throw std::invalid_argument("no token attention kernel for NemoChonk's heads and KV layout");
  requireDraftRows(DraftReads::MixerInputs, false);
  for (const NemoChonkLayerWeights &layer : weights_.layers) factors_.push_back(factors(layer));
}

NemoChonkTarget::Factors NemoChonkTarget::factors(const NemoChonkLayerWeights &layer) {
  Factors result{.mixerRead = streamFactors(layer.mixerRead),
                 .mixerKeep = streamFactors(layer.mixerWrite),
                 .mixerGain = streamFactors(layer.mixerWrite, 1)};
  if (layer.ffn) {
    result.ffnRead = streamFactors(layer.ffnRead);
    result.ffnKeep = streamFactors(layer.ffnWrite);
    result.ffnGain = streamFactors(layer.ffnWrite, 1);
  }
  if (layer.mixture) result.mixtureRead = streamFactors(layer.mixture->read);
  return result;
}

QwenTargetScratchBytes NemoChonkTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

std::vector<metal::MetalBuffer> NemoChonkTarget::scratchBuffers() const { return steps_.buffers(); }

// The staged rows serve as a table of their own, so a token's values are computed exactly as from the whole one.
ops::EmbeddingWeights NemoChonkTarget::tokenTable(metal::CommandGraph &graph, metal::MetalBuffer &tokens,
                                                  uint32_t rows, ops::StepKind step, bool written) const {
  const ops::EmbeddingWeights &table = weights_.tokenEmbedding;
  if (!weights_.streamedTable) return table;
  const NemoChonkSteps::TokenRows staged = steps_.tokenRows(rows);
  const bool decode = step == ops::StepKind::Decode;
  const auto stage = [store = weights_.streamedTable, tokens, staged, rows, decode] {
    store->stage({static_cast<const uint32_t *>(tokens.contents()), rows},
                 {static_cast<uint8_t *>(staged.rows.contents()), staged.rows.sizeBytes()},
                 {static_cast<uint32_t *>(staged.slots.contents()), rows},
                 decode ? SparseRowUse::Decode : SparseRowUse::Prefill);
  };
  if (written) stage();
  else graph.host(stage, {}, decode ? metal::HostStepGpu::Awake : metal::HostStepGpu::Idle);
  tokens = staged.slots;
  return {rows, table.inputSize, ops::StoredRows(staged.rows, table.rows().formatId)};
}

std::vector<metal::MetalBuffer> NemoChonkTarget::addPrefill(metal::CommandGraph &graph,
                                                            std::span<const QwenTargetPrefillChunk> chunks,
                                                            const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                            QwenPrefillLayers layers, ops::AneSplit *aneSplit) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneSplit);
  if (pairsExperts_ && steps.front().decode) graph.overlap();
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    std::vector<metal::MetalBuffer> tables;
    for (const QwenTargetPrefillSequence &sequence : step.sequences) tables.push_back(sequence.indexTable);
    step.indexTables = ops::laneTable({tables});
    step.indexLayerBytes = kv.indexLayerBytes();
    step.scratch = step.decode ? steps_.verifyScratch() : steps_.prefillScratch(index, step.buffers.transient);
    step.ffn = {.input = step.scratch.latentInput,
                .output = step.scratch.routedOutput,
                .scratch = step.buffers.moe,
                .routerInput = step.scratch.routerInput};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

ops::StreamShape NemoChonkTarget::streamShape(const PrefillStep &step) const {
  return {geometry_.hiddenSize, kStreams, NemoChonkSteps::streamElement(step.decode)};
}

void NemoChonkTarget::addPrefillBegin(PrefillStep &step) const {
  const auto [hidden, streams, element] = streamShape(step);
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams,
                                {.hidden = hidden, .streams = streams, .streamElement = element}, step.rows);
}

ops::StreamPass NemoChonkTarget::mixBefore(const PrefillStep &step, uint32_t block) const {
  ops::StreamPass pass;
  if (!block) return pass;
  const Factors &before = factors_[block - 1];
  ops::StreamFactors mixerGain{};
  for (uint32_t s = 0; s < kStreams; ++s) {
    pass.keep[s] = static_cast<float>(double{before.ffnKeep[s]} * before.mixerKeep[s]);
    mixerGain[s] = static_cast<float>(double{before.ffnKeep[s]} * before.mixerGain[s]);
  }
  pass.writes.push_back({step.scratch.mixerOutput, mixerGain});
  if (weights_.layers[block - 1].ffn) pass.writes.push_back({step.scratch.ffnOutput, before.ffnGain});
  return pass;
}

void NemoChonkTarget::addPrefillLayer(PrefillStep &step, uint32_t block) const {
  const NemoChonkLayerWeights &layer = weights_.layers[block];
  const Factors &factors = factors_[block];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const NemoChonkScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const auto input = [&](const ops::Projection &projection) { return linear.plan(projection, step.rows).input(); };
  // The draft reads the readout of the rows it captures. Attention and a mixture take every row.
  planOutputRows(step, block,
                 layer.mixture || std::holds_alternative<NemoChonkAttentionWeights>(layer.mixer) ||
                     std::ranges::any_of(step.sequences, [](const QwenTargetPrefillSequence &sequence) {
                       return !sequence.captures.empty();
                     }));
  ops::StreamPass pass = mixBefore(step, block);
  // The mixer's projection finds its table only where nothing else is projected before it.
  const ops::LinearInput mixerInput =
      layer.mixture || !step.alone
          ? ops::LinearInput::Plain
          : std::visit([&](const auto &mixer) { return input(mixer.inputProjection); }, layer.mixer);
  pass.reads.push_back({factors.mixerRead, {layer.mixerNorm, b.normalized, b.linearScratch, mixerInput}});
  if (const auto &mixture = layer.mixture)
    pass.reads.push_back(
        {factors.mixtureRead, {mixture->norm, s.routerInput, b.linearScratch, input(mixture->latentDown)}});
  const std::array<ops::PreparedInput, 2> prepared =
      ops::StreamMix::add(step.graph, s.streams, pass, streamShape(step), step.rows);
  step.normalized = prepared[0];
  addDraftCapture(step, block, b.normalized);
  if (layer.mixture)
    linear.add(step.graph,
               {.input = s.routerInput, .output = s.latentInput, .scratch = b.linearScratch, .prepared = prepared[1]},
               layer.mixture->latentDown, latentDownPlan(step, block));
}

ops::LinearPlan NemoChonkTarget::latentDownPlan(const PrefillStep &step, uint32_t block) const {
  const ops::Projection &down = weights_.layers[block].mixture->latentDown;
  const ops::LinearPlan split = linear(step).plan(down, step.rows);
  if (!pairsExperts_ || !step.decode) return split;
  const ops::LinearPlan whole = ops::Linear::plan(split.workload(), {.tile = split.configuration().tile}, down);
  return whole.scratchSize() == ops::LinearScratchSize{} ? whole : split;
}

bool NemoChonkTarget::pairsExperts(const PrefillStep &step, uint32_t block) const {
  return pairsExperts_ && step.decode && moe(block) && !weights_.layers[block].mixture->latentDown.lora &&
         latentDownPlan(step, block).scratchSize() == ops::LinearScratchSize{};
}

const ops::BlockMoeWeights *NemoChonkTarget::moe(uint32_t block) const {
  const auto &mixture = weights_.layers[block].mixture;
  return mixture ? &mixture->experts : nullptr;
}

void NemoChonkTarget::addPrefillBeside(PrefillStep &step, uint32_t block) const {
  const NemoChonkLayerWeights &layer = weights_.layers[block];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const NemoChonkScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  std::visit([&](const auto &mixer) { addMixer(step, mixer); }, layer.mixer);
  // The mixer wrote its read rows alone, from row 0 on.
  const uint32_t rows = step.outputRows();
  const ops::StreamShape streams = streamShape(step);
  addReadGather(step, s.streams, s.streams, streams.hidden * streams.streams, streams.element);
  if (!layer.ffn) return;
  const ops::LinearPlan up = linear.plan(layer.ffn->up, rows, ops::LinearEpilogue::ClampedSquare);
  const Factors &factors = factors_[block];
  const bool coded = up.int8Input() != ops::LinearInput::Plain;
  const ops::StreamPass pass{
      .keep = factors.mixerKeep,
      .writes = {{s.mixerOutput, factors.mixerGain}},
      .reads = {{factors.ffnRead,
                 {layer.ffnNorm, b.normalized, b.linearScratch, coded ? up.int8Input() : up.input(), coded}}},
      .stores = false};
  const ops::PreparedInput normalized = ops::StreamMix::add(step.graph, s.streams, pass, streams, rows)[0];
  linear.add(step.graph,
             {.input = b.normalized, .output = b.denseIntermediate, .scratch = b.linearScratch, .prepared = normalized},
             layer.ffn->up, up);
  linear.addProjection(step.graph, b.denseIntermediate, layer.ffn->down, s.ffnOutput, rows, b.linearScratch);
}

void NemoChonkTarget::addPrefillExperts(PrefillStep &step, uint32_t block) const {
  ops::MoE::addRouted(step.graph, step.ffn, *moe(block), *step.moe);
}

void NemoChonkTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t block) const {
  const auto &mixture = weights_.layers[block].mixture;
  if (!mixture) return;
  const NemoChonkScratch &s = step.scratch;
  const ops::LinearScratch &scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::LinearPlan up = linear.plan(mixture->latentUp, step.rows, ops::LinearEpilogue::Residual);
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(step.graph, s.routedOutput, mixture->routedNorm, s.latentInput,
                                 geometry_.expertInputSize, step.rows, scratch, up.input());
  linear.add(step.graph,
             {.input = s.latentInput, .output = s.ffnOutput, .residual = s.ffnOutput, .scratch = scratch,
              .prepared = normalized},
             mixture->latentUp, up);
}

metal::MetalBuffer NemoChonkTarget::addPrefillEnd(PrefillStep &step) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers *d = step.decode;
  const metal::MetalBuffer output = d ? d->finalHidden : b.hidden[1];
  ops::StreamPass pass = mixBefore(step, geometry_.layers);
  pass.reads.push_back({readout_,
                        {weights_.finalNorm, output, b.linearScratch,
                         d ? linear(step).plan(vocabularyProjection(), step.rows).input() : ops::LinearInput::Plain}});
  const ops::PreparedInput prepared =
      ops::StreamMix::add(step.graph, step.scratch.streams, pass, streamShape(step), step.outputRows())[0];
  addReadRows(step, output, output);
  addDraftCapture(step, geometry_.layers, output);
  if (d) addHead(step.graph, linear(step), output, d->logits, step.rows, b.linearScratch, prepared, d->ranks);
  return output;
}

void NemoChonkTarget::addMixerInput(PrefillStep &step, const ops::Projection &projection,
                                    const metal::MetalBuffer &packed) const {
  const ops::Linear &linear = this->linear(step);
  linear.add(step.graph,
             {.input = step.buffers.normalized, .output = packed, .scratch = step.buffers.linearScratch,
              .prepared = std::exchange(step.normalized, {})},
             projection, linear.plan(projection, step.rows));
}

void NemoChonkTarget::addMixer(PrefillStep &step, const NemoChonkDeltaWeights &mixer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::DeltaProductShape shape = geometry_.deltaProduct;
  const GdnStateLayout &state = geometry_.stateLayout;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;
  addMixerInput(step, mixer.inputProjection, b.gdnPacked);
  const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, step.outputRows());
  ops::PreparedInput hidden;
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    hidden = ops::DeltaProduct::addDecode(step.graph,
                                          {.packed = b.gdnPacked,
                                           .states = d->gdnStates,
                                           .pendingPaths = d->gdnPendingPaths,
                                           .laneRows = b.laneRows,
                                           .tree = d->tree,
                                           .rows = step.rows,
                                           .laneCap = d->step.laneCap,
                                           .hidden = b.gdnHidden,
                                           .linearScratch = b.linearScratch},
                                          mixer.rule, shape, layer, state.strides(), outputPlan.input());
  } else {
    for (uint32_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const auto rows = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      const bool whole = step.readRows.empty();
      const uint32_t firstRead = whole ? 0 : sequence.rows - 1, output = whole ? sequence.rowBegin : index;
      ops::DeltaProduct::addPrefill(step.graph, backend_,
                                    {.packed = rows(b.gdnPacked, shape.packedWidth),
                                     .convolutionIn = sequence.convolutionIn[layer],
                                     .convolutionOut = sequence.convolutionOut[layer],
                                     .keyBlocks = b.gdnKeyRows,
                                     .outputs = rows(b.recurrent, shape.outputWidth()),
                                     .recurrentIn = sequence.recurrentIn[layer],
                                     .recurrentOut = sequence.recurrentOut[layer],
                                     .hidden = rowsOf<uint16_t>(b.gdnHidden, output, sequence.rows - firstRead,
                                                                shape.outputWidth()),
                                     .firstRead = firstRead},
                                    mixer.rule, shape, sequence.rows, state.format, recurrentCaptures(sequence, layer),
                                    state.cachedCodes, operators_.calibration().matmulLanes);
    }
  }
  linear.add(step.graph,
             {.input = b.gdnHidden, .output = step.scratch.mixerOutput, .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

// The selection comes first: a prompt chunk's lies over the attention's rows. A writing step's has memory of its own, so
// its graph, which alone overlaps, runs it beside the mixer's input and the store.
void NemoChonkTarget::addMixer(PrefillStep &step, const NemoChonkAttentionWeights &mixer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const NemoChonkScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const ops::StepKind kind = step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill;
  const uint32_t layer = step.attentionLayer++;
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows = step.attentionRows(false);
  const ops::TokenIndexerShape indexer = weights_.layout.indexer();
  const ops::TokenIndexerRows indexed{s.indexInput, s.queries, s.projected, s.scores};
  const ops::TokenIndex index{step.indexTables, layer * step.indexLayerBytes};
  const ops::TokenAttentionShape shape = weights_.layout.attention();
  const ops::LaneTable &pageTables = step.pageTables.front();
  step.graph.pair(
      [&] {
        ops::TokenIndexer::addProject(step.graph, b.normalized, mixer.indexer, indexed, index, sequences, rows,
                                      indexer, linear.floatPlan(step.rows, mixer.indexer.query));
        ops::TokenIndexer::addSelect(step.graph, indexed, index, s.positions, sequences, rows, indexer);
      },
      [&] {
        addMixerInput(step, mixer.inputProjection, b.fullPacked);
        ops::TokenAttention::addStore(step.graph, b.fullPacked, step.kvLayers[layer], pageTables, sequences, rows,
                                      shape, geometry_.kvLayout);
      });
  const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, step.rows);
  const ops::TokenAttentionBuffers buffers{.packed = b.fullPacked,
                                           .hidden = b.attentionHidden,
                                           .partials = b.attentionPartials,
                                           .statistics = b.attentionStatistics,
                                           .positions = s.positions,
                                           .scratch = b.linearScratch,
                                           .input = step.decode ? outputPlan.input() : ops::LinearInput::Plain};
  const ops::PreparedInput hidden =
      ops::TokenAttention::add(step.graph, buffers, step.kvLayers[layer], pageTables, sequences, rows, shape,
                               geometry_.kvLayout, kind, operators_.calibration().matmulLanes);
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = s.mixerOutput, .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

void NemoChonkTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                     const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  ops::TokenIndexer::addCommit(graph, ops::laneTable({buffers.indexTables}), buffers.indexLayerBytes,
                               geometry_.kvLayout.attentionLayers, buffers.positions, buffers.retainedRows);
}

void NemoChonkTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                   const ops::StepRows &) const {
  const GdnStateLayout &state = geometry_.stateLayout;
  ops::DeltaProduct::addFold(graph,
                             {std::move(buffers.state), std::move(buffers.gdnTape), std::move(buffers.retainedRows),
                              std::move(buffers.fold)},
                             geometry_.deltaProduct, state.layers, rows, state.strides(),
                             state.cachedRecurrentLayerBytes(), state.cachedCodes);
}

void NemoChonkTarget::addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions,
                                      uint32_t extentPages, const ops::LaneTable &pageTables,
                                      std::span<const uint32_t> committed, uint32_t laneRows,
                                      const metal::MetalBuffer &paths) const {
  ops::TokenAttention::addPathCommit(graph, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

QwenTargetGeometry qwenTargetGeometry(const NemoChonkWeights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.kvLayout = weights.layout.kvLayout();
  geometry.stateLayout = weights.layout.gdnStateLayout();
  std::vector<const ops::BlockMoeWeights *> experts;
  for (const NemoChonkLayerWeights &layer : weights.layers) {
    std::visit([&](const auto &mixer) { includeMixer(geometry, mixer); }, layer.mixer);
    if (layer.ffn) {
      geometry.include(layer.ffn->up);
      geometry.include(layer.ffn->down);
    }
    if (layer.mixture) {
      geometry.include(layer.mixture->latentDown);
      geometry.include(layer.mixture->latentUp);
      experts.push_back(&layer.mixture->experts);
    }
  }
  geometry.finish(experts, weights.logitsProjection);
  return geometry;
}

std::unique_ptr<QwenTarget> makeQwenTarget(const NemoChonkWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<NemoChonkTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const NemoChonkLayout &, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  return NemoChonkSteps::scratchBytes(geometry, prefillChunks, tableRowBytes);
}

// The cache holds the tokens a text repeats, which are most of a step's.
SparseRowStoreOptions streamedTableRows(const NemoChonkLayout &) {
  return {.prefetchRows = 4096, .stageRows = ExecutionLimits::prefillTokenBudget};
}

// A prompt's rows attend without partials.
ops::AttentionWorkspace qwenTargetAttentionWorkspace(const NemoChonkLayout &layout, const ops::ExecutionPlans &,
                                                     const QwenTargetGeometry &geometry, ops::StepKind step) {
  if (step == ops::StepKind::Prefill) return {};
  return ops::TokenAttention::stepWorkspace(layout.attention(), geometry.stepRows());
}

} // namespace splash::model
