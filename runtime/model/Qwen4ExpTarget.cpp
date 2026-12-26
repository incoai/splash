#include "model/Qwen4ExpTarget.hpp"
#include "model/LoraAdapter.hpp"

#include "metal/abi/BlockIndexer.h"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/Lora.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

ops::HyperShape hyperShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.hyperRank, g.hyperStreamElement};
}
ops::NgramShape ngramShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.pleConvolutionTaps, g.pleNgram, g.hyperStreamElement};
}

// Trellis projections need the step's linear scratch; float ones share a dispatch where both take the same tile.
void addIndexerProjections(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                           const Qwen4IndexerWeights &indexer, metal::MetalBuffer query, metal::MetalBuffer key,
                           uint32_t rows, const ops::LinearScratch &scratch) {
  if (indexer.query.isTrellis()) {
    linear.addProjection(graph, input, indexer.query, query, rows, scratch);
    linear.addProjection(graph, input, indexer.key, key, rows, scratch);
    return;
  }
  const auto projection = [&](const ops::Projection &weights, metal::MetalBuffer output) {
    const auto &segments = weights.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the QSA indexer projections are single float segments");
    return ops::FloatProjection{&segments.front(), std::move(output), weights.outputSize, 0,
                                linear.floatPlan(rows, segments.front())};
  };
  const std::array<ops::FloatProjection, 2> projections{projection(indexer.query, std::move(query)),
                                                        projection(indexer.key, std::move(key))};
  ops::addGgufFloat(graph, std::move(input), projections, rows, ops::FloatOutput::Float32);
}

// For a step none of whose rows attends sparsely. True when `bf16Keys` is written already, as with float weights.
bool addIndexerKeyProjection(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                             const Qwen4IndexerWeights &indexer, metal::MetalBuffer fp32Key,
                             metal::MetalBuffer bf16Keys, uint32_t rows, const ops::LinearScratch &scratch) {
  const auto &segments = indexer.key.blocks().segments;
  if (indexer.key.isTrellis()) {
    linear.addProjection(graph, input, indexer.key, fp32Key, rows, scratch);
    return false;
  }
  if (segments.size() != 1 || !segments.front().isFloat())
    throw std::invalid_argument("the QSA indexer projections are single float segments");
  const ops::QuantizedSegment &segment = segments.front();
  const ops::FloatPlan plan = linear.floatPlan(rows, segment);
  if (!segment.quantizedRows()) {
    ops::addGgufFloat(graph, std::move(input), segment, std::move(bf16Keys), rows, indexer.key.outputSize, 0,
                      ops::FloatOutput::BFloat16, plan);
    return true;
  }
  ops::addGgufFloat(graph, std::move(input), segment, std::move(fp32Key), rows, indexer.key.outputSize, 0,
                    ops::FloatOutput::Float32, plan);
  return false;
}

std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

// The draft captures the mean of a layer's output streams.
void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

} // namespace

Qwen4ExpTarget::Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                               metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                               uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(weights, geometry_, backend, prefillChunks) {
  static_assert(Qwen4ExpLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  const LayerLoop loop = weights.layout.loop();
  if (weights.layers.size() != loop.weightLayers || weights.loop.has_value() != weights.layout.looped())
    throw std::invalid_argument("Qwen4 weights do not match their layout's loop");
  for (uint32_t application = 0; application < loop.applications(); ++application)
    applications_.push_back(&weights.layers[loop.weightLayer(application)]);
  requireLayers(applications_.size(),
                static_cast<size_t>(std::ranges::count_if(applications_, [](const Qwen4ExpLayerWeights *layer) {
                  return std::holds_alternative<QwenAttentionWeights>(layer->mixer);
                })));
  requireSharedAttention();
  requireDraftRows(false, false);
}

QwenTargetScratchBytes Qwen4ExpTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

std::vector<metal::MetalBuffer> Qwen4ExpTarget::scratchBuffers() const { return steps_.buffers(); }

void Qwen4ExpTarget::writeScratchConstants() { steps_.writeConstants(); }

std::vector<uint32_t> Qwen4ExpTarget::verifyTableRows(const ops::LaneRows &rows) const {
  return steps_.verifyPleRows(rows);
}

// Its steps refer to the rest, so it stays where it is.
struct Qwen4ExpTarget::LeadParts final {
  std::array<QwenTargetPrefillChunk, 2> chunks;
  std::array<QwenTargetPrefillSequence, 2> sequences;
  std::array<std::vector<QwenTargetStateCapture>, 2> captures;
  GdnParityBuffers between;
  std::vector<PrefillStep> steps;
};

std::unique_ptr<Qwen4ExpTarget::LeadParts> Qwen4ExpTarget::leadParts(const PrefillStep &step,
                                                                     const kv::PageStorage &kv,
                                                                     QwenPrefillLayers layers) const {
  const QwenTargetPrefillSequence &whole = step.sequences.front();
  // A state captured where the lead ends would need a run of its own.
  if (!layers.lead || !weights_.streamedTable || !step.ownScratch || step.sequences.size() != 1 ||
      step.selectsAdapter || step.lora.input || step.lora.routedScratch ||
      std::ranges::any_of(whole.stateCaptures, [&](const auto &capture) { return capture.row == layers.lead.rows; }))
    return nullptr;
  auto parts = std::make_unique<LeadParts>();
  const Qwen4Scratch &h = step.scratch;
  parts->between = groupCellBuffers(backend_, h.leadState, geometry_.stateLayout);
  const std::array<uint32_t, 3> bounds{0, layers.lead.rows, step.rows};
  for (uint32_t part = 0; part < 2; ++part) {
    const uint32_t first = bounds[part], end = bounds[part + 1], rows = end - first;
    static_cast<SplashLaneRows *>(h.leadRows.contents())[part] = {0, rows};
    QwenTargetPrefillSequence &sequence = parts->sequences[part] = whole;
    sequence.rows = rows;
    sequence.chunk = ops::PagedAttention::chunkParams(whole.chunk.committed_tokens + first, rows,
                                                      whole.chunk.page_table_entries);
    // The scans of the second part go on in place.
    if (part) {
      sequence.convolutionIn = parts->between.convolutionLayers;
      sequence.recurrentIn = whole.recurrentOut;
      sequence.auxiliaryIn = parts->between.auxiliary;
    } else {
      sequence.convolutionOut = parts->between.convolutionLayers;
      sequence.auxiliaryOut = parts->between.auxiliary;
      sequence.endCodes = {};
    }
    for (QwenTargetStateCapture capture : whole.stateCaptures) {
      if (capture.row <= first || capture.row > end) continue;
      capture.row -= first;
      parts->captures[part].push_back(capture);
    }
    sequence.stateCaptures = parts->captures[part];
    sequence.captures.clear();
    for (const QwenTargetPrefillCapture &span : whole.captures) {
      const uint32_t from = std::max(span.sourceStart, first), to = std::min(span.sourceStart + span.rows, end);
      if (from < to)
        sequence.captures.push_back({from - first, span.destinationStart + from - span.sourceStart, to - from});
    }
    QwenTargetPrefillChunk &chunk = parts->chunks[part];
    chunk = {.buffers = step.buffers, .sequences = std::span(&sequence, 1), .rows = rows};
    chunk.buffers.ropeCos = rowsOf<float>(step.buffers.ropeCos, first, rows, geometry_.rotaryPairs);
    chunk.buffers.ropeSin = rowsOf<float>(step.buffers.ropeSin, first, rows, geometry_.rotaryPairs);
    chunk.buffers.laneRows = backend_.view(h.leadRows, part * sizeof(SplashLaneRows), sizeof(SplashLaneRows));
  }
  parts->steps = prefillSteps<PrefillStep>(step.graph, parts->chunks, kv, step.spilled, layers, nullptr);
  uint32_t records = 0;
  for (uint32_t part = 0; part < 2; ++part) {
    PrefillStep &run = parts->steps[part];
    planAttention(run);
    run.ownScratch = true;
    run.scratch = steps_.rowsFrom(h, bounds[part]);
    run.indexOffsets = step.indexOffsets;
    run.rangeFirst = step.rangeFirst;
    run.rangeEnd = step.rangeEnd;
    run.ffn = {.input = run.buffers.normalized, .output = run.scratch.ffnBranch, .scratch = run.buffers.moe};
    const Qwen4Blocks &blocks = step.blocks.front();
    const uint32_t count = part ? blocks.count - records : Qwen4Steps::completedBlocks(run.sequences.front());
    run.blocks = {count ? Qwen4Blocks{backend_.view(blocks.records, records * sizeof(BlockIndexerBlock),
                                                    count * sizeof(BlockIndexerBlock)), count}
                        : Qwen4Blocks{}};
    records += count;
  }
  return parts;
}

std::vector<metal::MetalBuffer> Qwen4ExpTarget::addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
  // Inputs are written once, for the chunks' first layer.
  const bool begins = !layers.first;
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    planAttention(step);
    step.indexOffsets = offsets;
    step.rangeFirst = layers.first;
    step.rangeEnd = layers.end;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      // A decode step's inputs were prepared per lane.
      step.scratch = steps_.verifyScratch(geometry_.stepStorageRows());
      std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
      std::vector<metal::MetalBuffer> indexTables;
      for (uint32_t lane = 0; lane < d->step.lanes; ++lane) {
        positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
        indexTables.push_back(step.sequences[lane].indexTable);
      }
      step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
      step.indexTables = ops::laneTable({indexTables});
    } else {
      uint64_t end = 0;
      for (const kv::ChunkedPrefillParams &sequence : step.attentionSequences())
        end = std::max(end, uint64_t{sequence.committed_tokens} + sequence.chunk_tokens);
      step.scratch = steps_.prefillScratch(index, step.buffers.transient, static_cast<uint32_t>(end));
      step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
    }
    step.ffn = {.input = step.buffers.normalized,
                .output = step.scratch.ffnBranch,
                .scratch = step.buffers.moe};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  // Chunks with a staging of their own stage their PLE rows before the layers, whose work then runs beside the reads.
  const uint32_t ple = weights_.layout.pleLayer;
  const auto stageOf = [&](const PrefillStep &step) {
    return std::pair{step.scratch, step.rows * geometry_.pleHeads()};
  };
  if (!chunks.front().decode && layers.first <= ple && ple < layers.end) {
    if (const std::unique_ptr<LeadParts> lead = leadParts(steps.front(), kv, layers)) {
      // Each run of rows reads beside the work of the run before it. Where that work loads experts, in host steps that
      // wait for those before them, the SSD reads the rows between those steps, and a run stages its own.
      const bool own = applications_[ple]->ffn.loads();
      std::vector<PrefillStep *> runs{&lead->steps[0], &lead->steps[1]};
      for (size_t chunk = 1; chunk < steps.size(); ++chunk) runs.push_back(&steps[chunk]);
      const auto tableRows = [](const std::pair<Qwen4Scratch, uint32_t> &stage) {
        return std::span(static_cast<const uint32_t *>(stage.first.pleIndices.contents()), stage.second);
      };
      std::vector<uint32_t> behind;
      for (size_t run = 1; run < runs.size(); ++run) {
        PleStage &stage = runs[own ? run : run - 1]->stage;
        stage = {.steps = {stageOf(*runs[run])}, .own = own};
        const std::span<const uint32_t> rows = tableRows(stage.steps.front());
        behind.insert(behind.end(), rows.begin(), rows.end());
        if (run + 1 == runs.size()) stage.ahead = steps_.readAhead(chunks);
      }
      // The SSD begins while the command is still encoded.
      weights_.streamedTable->prefetch(tableRows(stageOf(*runs.front())));
      steps_.addPrefillStage(graph, {stageOf(*runs.front())}, std::move(behind));
      static_cast<void>(addPrefillLayers(std::span(steps), *this, {0, ple}));
      for (PrefillStep *run : runs)
        static_cast<void>(addPrefillLayers(std::span(run, 1), *this, {ple, layers.lead.end}));
      return addPrefillLayers(std::span(steps), *this, {layers.lead.end, layers.end});
    }
    if (steps.front().ownScratch) {
      std::vector<std::pair<Qwen4Scratch, uint32_t>> stages;
      for (const PrefillStep &step : steps) stages.push_back(stageOf(step));
      steps_.addPrefillStage(graph, std::move(stages), steps_.readAhead(chunks));
    } else {
      for (PrefillStep &step : steps) step.stage = {.steps = {stageOf(step)}, .own = true};
      steps.back().stage.ahead = steps_.readAhead(chunks);
    }
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

ops::HyperBranches Qwen4ExpTarget::pendingBranches(const PrefillStep &step, uint32_t index) const {
  const Qwen4Scratch &h = step.scratch;
  if (!index || !defersCombine(step, index - 1)) return {};
  if (!defersMixer(step, index - 1)) return {{{h.ffnBranch, h.ffnWeights}}};
  return {{{h.branch, h.weights}, {h.ffnBranch, h.ffnWeights}}};
}

ops::PreparedInput Qwen4ExpTarget::addMix(PrefillStep &step, const Qwen4HyperWeights &hyper,
                                          metal::MetalBuffer output, const ops::HyperBranches &branches,
                                          metal::MetalBuffer weights, ops::LinearInput next) const {
  const Qwen4Scratch &h = step.scratch;
  const ops::LinearScratch scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::HyperShape hs = hyperShape(geometry_);
  const uint32_t rows = step.outputRows();
  const bool final = &hyper == &weights_.finalHyper;
  const bool mixer = !final && &hyper == &weights_.layers[step.weightLayer].mixerHyper;
  const auto downTarget = final ? LoraProjection::FinalHyperDown : mixer ? LoraProjection::MixerHyperDown : LoraProjection::FfnHyperDown;
  const auto upTarget = final ? LoraProjection::FinalHyperUp : mixer ? LoraProjection::MixerHyperUp : LoraProjection::FfnHyperUp;
  const auto downOwners = loraOwners(step, downTarget, hyper.down, true);
  const auto upOwners = loraOwners(step, upTarget, hyper.up, true);
  const auto active = [](const auto &owners) {
    return std::ranges::any_of(owners, [](const auto &owner) {
      return (owner.update && bool(*owner.update)) || owner.replacement;
    });
  };
  const bool adapted = hyper.down.lora || hyper.up.lora || hyper.down.replacement || hyper.up.replacement ||
                       active(downOwners) || active(upOwners);
  if (!adapted && !step.decode && next == ops::LinearInput::Plain &&
      ops::HyperConnection::takesCodes(linear, hyper.down, hyper.up, rows)) {
    ops::HyperConnection::addCodedMix(step.graph, linear,
                                      {h.streams, hyper.norm, hyper.inject, hyper.down, hyper.up, h.normalized, h.low,
                                       std::move(output), std::move(weights)}, hs, rows, branches);
    return {};
  }
  ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm, hyper.inject, h.normalized, std::move(weights),
                                hs, rows, branches,
                                {h.normPartials, h.normCounters}, operators_.hyperNormGroupRows(rows));
  const ops::LinearPlan downPlan = linear.plan(hyper.down, rows), upPlan = linear.plan(hyper.up, rows);
  if (adapted) {
    addOwnedProjection(step, downTarget, {.input = h.normalized, .output = h.low, .scratch = scratch},
                       hyper.down, downPlan, true);
    ops::PreparedInput prepared = ops::HyperConnection::addLow(step.graph, h.low, hs, rows, scratch,
                                                                 ops::LinearInput::Plain);
    addOwnedProjection(step, upTarget,
                       {.input = h.low, .output = h.gate, .scratch = scratch, .prepared = std::move(prepared)},
                       hyper.up, upPlan, true);
    return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, rows, scratch, next);
  }
  const bool lowInDown =
      upPlan.input() == ops::LinearInput::Plain && ops::Linear::takesHyperLow(downPlan, hyper.down);
  linear.add(step.graph, {.input = h.normalized, .output = h.low, .scratch = scratch}, hyper.down,
             lowInDown ? linear.plan(hyper.down, rows, ops::LinearEpilogue::HyperLow) : downPlan);
  ops::PreparedInput prepared =
      lowInDown ? ops::PreparedInput{}
                : ops::HyperConnection::addLow(step.graph, h.low, hs, rows, scratch, upPlan.input());
  const std::optional<ops::LinearPlan> mixPlan =
      next == ops::LinearInput::Plain ? linear.hyperMixPlan(hyper.up, rows) : std::nullopt;
  if (mixPlan) {
    linear.add(step.graph,
               {.input = h.low, .output = std::move(output), .residual = h.normalized, .scratch = scratch,
                .prepared = std::move(prepared)},
               hyper.up, *mixPlan);
    return {};
  }
  linear.add(step.graph, {.input = h.low, .output = h.gate, .scratch = scratch, .prepared = std::move(prepared)},
             hyper.up, upPlan);
  return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, rows, scratch, next);
}

void Qwen4ExpTarget::addPrefillBegin(PrefillStep &step) const {
  // The arena puts Normalized over Hidden0: the streams must take these rows before the first mix writes there.
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                step.rows);
}

bool Qwen4ExpTarget::defersCombine(const PrefillStep &step, uint32_t index) const {
  if (!step.decode && (!step.ownScratch || index < step.rangeFirst ||
                       (index + 1 >= step.rangeEnd && step.rangeEnd != applications_.size())))
    return false;
  const bool next = index + 1 < applications_.size();
  const bool readsStreams = next && (applications_[index + 1]->ple || loops(index + 1));
  return !readsStreams && (geometry_.draftReadsNextMix || !geometry_.captureSlot(index));
}

bool Qwen4ExpTarget::defersMixer(const PrefillStep &step, uint32_t index) const {
  return step.outputRows() > HYPER_CONNECTION_NORM_STREAM_ROWS && defersCombine(step, index);
}

void Qwen4ExpTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const uint32_t rows = step.rows;
  const Qwen4ExpLayerWeights &layer = *applications_[index];
  // A prompt chunk's normalized, gate, PLE convolution and gated rows lie
  // over its QSA scores (Qwen4Steps::prefillScratch). That holds for the
  // order here: the loop's steps, the PLE through its captures' histories,
  // the mixer's mix, the QSA's scores and the FFN's mix, each done with its
  // rows before the next writes them.
  step.weightLayer = static_cast<uint32_t>(&layer - weights_.layers.data());

  addLoop(step, index);
  if (layer.ple) {
    const Qwen4PleWeights &ple = *layer.ple;
    const ops::NgramShape ps = ngramShape(geometry_);
    const ops::Linear &linear = this->linear(step);
    const auto stage = [&] {
      if (!step.stage.steps.empty())
        steps_.addPrefillStage(step.graph, std::move(step.stage.steps), std::move(step.stage.ahead));
    };
    if (step.stage.own) stage();
    addPleGather(step.graph, h, rows * geometry_.pleHeads());
    if (!step.stage.own) stage();
    addOwnedProjection(step, LoraProjection::PleKey,
                       {.input = h.pleRows, .output = h.gate, .scratch = b.linearScratch},
                       ple.key, linear.plan(ple.key, rows));
    addOwnedProjection(step, LoraProjection::PleValue,
                       {.input = h.pleRows, .output = h.pleValue, .scratch = b.linearScratch},
                       ple.value, linear.plan(ple.value, rows));
    ops::NgramEmbedding::addGate(step.graph, h.gate, h.pleValue, h.streams, ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated, h.pleConvolution, ps, rows);
    // One dispatch: a prompt sequence's rows in order, a lane's along its paths, whose commit writes the history.
    const metal::MetalBuffer tree = step.decode ? step.decode->tree : metal::MetalBuffer{};
    ops::NgramEmbedding::addConvolution(step.graph, rowsOf<uint16_t>(h.pleConvolution, 0, rows, ps.width()),
                                        step.auxiliary, ple.convolution, rowsOf<float>(h.pleGated, 0, rows, ps.width()),
                                        h.streams, ps, b.laneRows, step.layoutRows(), tree);
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        addCaptureHistory(step.graph, h, sequence.rowBegin, sequence.auxiliaryIn, capture);
  }
  std::visit(
      [&](const auto &mixer) {
        const ops::PreparedInput input =
            addMix(step, layer.mixerHyper, b.normalized, pendingBranches(step, index), h.weights,
                   projectionInput(step,
                       std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>
                           ? LoraProjection::GdnInput : LoraProjection::AttentionInput,
                       mixer.inputProjection, linear(step).plan(mixer.inputProjection, step.rows)));
        // The mix just written is what the draft reads as the previous layer's output.
        if (geometry_.draftReadsNextMix && index) addDraftCapture(step, index - 1, b.normalized);
        planOutputRows(step, index);
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>)
          addPrefillMixer(step, mixer, input, {h.branch, {}});
        else
          addPrefillMixer(step, mixer, input, {h.branch, {}},
                          step.decode ? addDecodeQsa(step, *layer.indexer) : addPrefillQsa(step, *layer.indexer));
      },
      layer.mixer);
  addReadGather(step, h.streams, h.streams, geometry_.streamWidth(), geometry_.hyperStreamElement);
  addReadGather(step, h.weights, h.weights, geometry_.hyperConnections, ops::FloatOutput::Float32);
  addMix(step, layer.ffnHyper, b.normalized, {{{h.branch, h.weights}}, !defersMixer(step, index)}, h.ffnWeights);
}

bool Qwen4ExpTarget::loops(uint32_t index) const {
  if (!weights_.loop) return false;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index);
  const auto &mixers = weights_.loop->mixers;
  return loop.isLoopLayer(layer) &&
         (layer == loop.first ||
          (loop.pass(index) && std::ranges::find(mixers, layer, &Qwen4LoopMixer::layer) != mixers.end()));
}

void Qwen4ExpTarget::addLoop(PrefillStep &step, uint32_t index) const {
  if (!loops(index)) return;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index), pass = loop.pass(index), rows = step.rows;
  const Qwen4Scratch &h = step.scratch;
  const Qwen4LoopWeights &adapter = *weights_.loop;
  const ops::HyperShape hs = hyperShape(geometry_);
  const uint32_t width = geometry_.streamWidth();
  if (pass == 0) {
    if (layer == loop.first)
      ops::RowCopy::add(step.graph, h.streams, {0, width, 0, hs.streamElement}, h.loopAnchor,
                        {0, width, 0, hs.streamElement}, rows, width);
    return;
  }
  const Qwen4LoopPass &gates = adapter.passes[pass - 1];
  if (layer == loop.first) {
    // The entry's projection input: the exit's norm, then the anchor's.
    ops::HyperConnection::addNorm(step.graph, h.streams, adapter.exitNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, 0}, rows, width);
    ops::HyperConnection::addNorm(step.graph, h.loopAnchor, adapter.anchorNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, width}, rows, width);
    addLoopProjection(step, h.loopInput, adapter.entryDown, adapter.entryUp);
    ops::HyperConnection::addLoopEntry(step.graph,
                                       {h.streams, h.loopExit, h.loopAnchor, h.loopDelta, adapter.exitNorm,
                                        gates.entry.first, gates.entry.second},
                                       hs, rows);
  }
  const auto mixer = std::ranges::find(adapter.mixers, layer, &Qwen4LoopMixer::layer);
  if (mixer == adapter.mixers.end()) return;
  const Qwen4LoopGates &mixerGates = gates.mixers[static_cast<size_t>(mixer - adapter.mixers.begin())];
  ops::HyperConnection::addNorm(step.graph, h.loopExit, mixer->norm, {}, h.normalized, {}, hs, rows);
  addLoopProjection(step, h.normalized, mixer->down, mixer->up);
  ops::HyperConnection::addLoopMixer(step.graph, h.streams, h.loopDelta, mixerGates.first, mixerGates.second, hs,
                                     rows);
}

void Qwen4ExpTarget::addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                                       const ops::Projection &up) const {
  const ops::Linear &linear = this->linear(step);
  const auto segment = [](const ops::Projection &projection) -> const ops::QuantizedSegment & {
    return projection.blocks().segments.front();
  };
  ops::addGgufFloat(step.graph, std::move(input), segment(down), step.scratch.low, step.rows, down.outputSize, 0,
                    ops::FloatOutput::BFloat16, linear.floatPlan(step.rows, segment(down)));
  ops::addGgufFloat(step.graph, step.scratch.low, segment(up), step.scratch.loopDelta, step.rows, up.outputSize, 0,
                    ops::FloatOutput::Float32, linear.floatPlan(step.rows, segment(up)));
}

const ops::BlockMoeWeights *Qwen4ExpTarget::moe(uint32_t index) const { return &applications_[index]->ffn; }

void Qwen4ExpTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const Qwen4Scratch &h = step.scratch;
  const auto &ffn = applications_[index]->ffn;
  ops::MoE::addExpertOutputs(step.graph, step.ffn, ffn, *step.moe);
  addSharedExpert(step, ffn, h.sharedGate ? h.sharedGate : step.lora.sharedGate,
                  h.sharedInter ? h.sharedInter : step.lora.sharedIntermediate, h.zeros, h.ffnBranch);
  ops::MoE::addCombine(step.graph, step.ffn, ffn, *step.moe);
}

void Qwen4ExpTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  const Qwen4Scratch &h = step.scratch;
  if (!defersCombine(step, index))
    ops::HyperConnection::addCombine(step.graph, h.streams, h.ffnBranch, h.ffnWeights, hyperShape(geometry_),
                                     step.outputRows());
  // Without draftReadsNextMix the draft reads the mean of the layer's streams.
  if (geometry_.draftReadsNextMix) return;
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    const uint64_t rowBytes = geometry_.streamRowBytes();
    addStreamCapture(step.graph, geometry_, slot, backend_.view(h.streams, source * rowBytes, rows * rowBytes),
                     step.buffers.captured, destination, rows);
  });
}

metal::MetalBuffer Qwen4ExpTarget::addPrefillEnd(PrefillStep &step) const {
  const ops::HyperBranches branches = pendingBranches(step, geometry_.layers);
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::Linear &linear = this->linear(step);
    const auto owners = loraOwners(step, LoraProjection::Head, vocabularyProjection(), false);
    addHead(step.graph, linear, d->finalHidden, d->logits, step.rows, step.buffers.linearScratch,
            addMix(step, weights_.finalHyper, d->finalHidden, branches, {},
                   d->ranks.most ? ops::LinearInput::Plain :
                       projectionInput(step, LoraProjection::Head, vocabularyProjection(),
                                       linear.plan(vocabularyProjection(), step.rows))), d->ranks,
            {owners.data(), owners.size()}, step.lora.input);
    return d->finalHidden;
  }
  // The arena puts Hidden1 over Normalized, which the last layer's experts have read before this mix writes there.
  addMix(step, weights_.finalHyper, step.buffers.hidden[1], branches, {});
  addReadRows(step, step.buffers.hidden[1], step.buffers.hidden[1]);
  return step.buffers.hidden[1];
}

// Projects the whole chunk; each sequence then pools its blocks and, where its rows attend sparsely, selects some.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto adapted = [&](LoraProjection target, const ops::Projection &projection) {
    const auto owners = loraOwners(step, target, projection, false);
    return bool(projection.lora) || bool(projection.replacement) || std::ranges::any_of(owners, [](const auto &owner) {
      return owner.update || owner.replacement;
    });
  };
  const bool adaptedKey = adapted(LoraProjection::IndexerKey, indexer.key);
  const auto owned = [&](LoraProjection target, const ops::Projection &projection, metal::MetalBuffer output) {
    addOwnedProjection(step, target, {.input = b.normalized, .output = std::move(output), .scratch = b.linearScratch},
                       projection, linear.plan(projection, step.rows));
  };
  // A sequence's rows are the whole of the views of them each dispatch takes.
  const auto qsaRows = [&](const QwenTargetPrefillSequence &sequence) {
    return ops::IndexerSequence{sequence.rows,
                                static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                sequence.indexTable,
                                step.indexOffsets[layer],
                                topBlocks,
                                h.maskWords};
  };
  bool sparse = false;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    sparse =
        sparse || ops::BlockIndexer::sparse(static_cast<uint32_t>(sequence.chunk.committed_tokens), sequence.rows, topBlocks);
  const metal::MetalBuffer allKeys = rowsOf<uint16_t>(h.qsaKeys, 0, step.rows, keyWidth);
  if (sparse) {
    if (adaptedKey || adapted(LoraProjection::IndexerQuery, indexer.query)) {
      owned(LoraProjection::IndexerQuery, indexer.query, h.indexerQuery);
      owned(LoraProjection::IndexerKey, indexer.key, h.indexerKey);
    } else {
      addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows,
                            b.linearScratch);
    }
    ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                  rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                  rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth), allKeys, b.laneRows,
                                  step.layoutRows());
  } else if (adaptedKey) {
    owned(LoraProjection::IndexerKey, indexer.key, h.indexerKey);
    ops::BlockIndexer::addProjectKeys(step.graph, rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), allKeys,
                                      b.laneRows, step.layoutRows());

  } else if (!addIndexerKeyProjection(step.graph, linear, b.normalized, indexer, h.indexerKey, allKeys, step.rows,
                                      b.linearScratch)) {
    ops::BlockIndexer::addProjectKeys(step.graph, rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), allKeys,
                                      b.laneRows, step.layoutRows());
  }
  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  ops::AttentionBlocks lists{.lists = h.qsaLists, .counts = h.qsaListCounts};
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, sequence.rowBegin, sequence.rows, keyWidth);
    const metal::MetalBuffer pending = steps_.qsaPending(sequence.auxiliaryIn, layer);
    const ops::IndexerSequence rows = qsaRows(sequence);
    ops::BlockIndexer::addPool(step.graph, {step.blocks[index].records, step.blocks[index].count, keys, pending},
                               indexer.keyNorm, b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(),
                               rows);
    ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(sequence.auxiliaryOut, layer),
                                  rows.firstPosition, sequence.rows);
    for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
      ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(capture.auxiliary, layer),
                                    rows.firstPosition, capture.row);
    if (!ops::BlockIndexer::sparse(rows.firstPosition, sequence.rows, topBlocks)) continue;
    // Rows whose tile does not attend select nothing; no tile reads the lists of their stale masks.
    const uint32_t unread = step.unreadRows(sequence);
    ops::IndexerSequence read = rows;
    read.rows -= unread;
    read.firstPosition += unread;
    ops::BlockIndexer::addSelect(
        step.graph, rowsOf<uint16_t>(h.qsaQueries, sequence.rowBegin + unread, read.rows, queryWidth), h.qsaScores,
        h.scoreRows, rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin + unread, read.rows, h.maskWords), read,
        operators_.indexerCodes(read.rows, ops::BlockIndexer::completeBlocks(read.firstPosition, read.rows)));
    lists.listRows = step.attention->sequences()[index].listRows;
    lists.stride = kv::attentionListStride(topBlocks, lists.listRows);
    blocks[index] = lists;
    sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists.list});
    lists.list += step.attention->sequences()[index].lists();
  }
  lists.list = 0;
  if (!sparseRows.empty())
    ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, sparseRows, {b.laneRows, step.rows}, lists);
  return blocks;
}

void Qwen4ExpTarget::addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                                       metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const {
  const ops::NgramShape ps = ngramShape(geometry_);
  ops::NgramEmbedding::addHistory(graph, rowsOf<uint16_t>(scratch.pleConvolution, rowBegin, capture.row, ps.width()),
                                  std::move(auxiliaryIn), capture.auxiliary, ps, capture.row);
}

void Qwen4ExpTarget::addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                      metal::MetalBuffer captured) const {
  addCaptureHistory(graph, steps_.verifyScratch(1), 0, std::move(auxiliaryIn), {.row = 1, .auxiliary = captured});
}

void Qwen4ExpTarget::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                       std::span<const uint32_t> path) {
  steps_.prepareVerifyLane(lane, position, request, path);
}

void Qwen4ExpTarget::startVerifyReads() { steps_.startVerifyReads(); }

PromptReads *Qwen4ExpTarget::promptReads() noexcept { return weights_.streamedTable ? &steps_ : nullptr; }

void Qwen4ExpTarget::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  steps_.addVerifyInput(graph, input);
}

// Once any lane attends sparsely every lane attends through its list, one that keeps every block through all.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto adapted = [&](LoraProjection target, const ops::Projection &projection) {
    const auto owners = loraOwners(step, target, projection, false);
    return bool(projection.lora) || bool(projection.replacement) || std::ranges::any_of(owners, [](const auto &owner) {
      return owner.update || owner.replacement;
    });
  };
  const bool adaptedKey = adapted(LoraProjection::IndexerKey, indexer.key);
  const auto owned = [&](LoraProjection target, const ops::Projection &projection, metal::MetalBuffer output) {
    addOwnedProjection(step, target, {.input = b.normalized, .output = std::move(output), .scratch = b.linearScratch},
                       projection, linear.plan(projection, step.rows));
  };
  const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  bool sparse = false;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = step.chunks[lane].committed_tokens;
    sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane], laneCap, topBlocks);
  }
  const ops::IndexerTreeRows tree{b.laneRows,
                                  d.tree,
                                  step.rows,
                                  laneCap,
                                  std::span(firstPositions).first(lanes),
                                  {step.indexTables, step.indexOffsets[layer]},
                                  topBlocks,
                                  h.maskWords};
  const metal::MetalBuffer queries = rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth);
  // The commit reads the keys and block keys after the last layer.
  const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.qsaBlockKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  const ops::IndexerBlocks pooled{step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
                                   step.laneBlocks.laneRecords, keys, step.auxiliary, steps_.qsaPendingOffset(layer)};
  if (!sparse) {
    if (adaptedKey) {
      owned(LoraProjection::IndexerKey, indexer.key, h.indexerKey);
      ops::BlockIndexer::addProjectKeys(step.graph, rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), keys,
                                        b.laneRows, {lanes, step.rows, laneCap});
    } else if (!addIndexerKeyProjection(step.graph, linear, b.normalized, indexer, h.indexerKey, keys, step.rows,
                                 b.linearScratch))
      ops::BlockIndexer::addProjectKeys(step.graph, rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), keys,
                                        b.laneRows, {lanes, step.rows, laneCap});
    ops::BlockIndexer::addTreePool(step.graph, pooled, blockKeys, indexer.keyNorm, b.ropeInverseFrequencies,
                                   geometry_.ropeScaling.attentionFactor(), tree);
    return std::vector<ops::AttentionBlocks>(lanes, {h.qsaLists, h.qsaListCounts, 0, 0});
  }
  if (adaptedKey || adapted(LoraProjection::IndexerQuery, indexer.query)) {
    owned(LoraProjection::IndexerQuery, indexer.query, h.indexerQuery);
    owned(LoraProjection::IndexerKey, indexer.key, h.indexerKey);
  } else {
    addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows,
                          b.linearScratch);
  }
  ops::BlockIndexer::addTreeProjectPool(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                        rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                        rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                        rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs), queries, pooled,
                                        blockKeys, indexer.keyNorm, b.ropeInverseFrequencies,
                                        geometry_.ropeScaling.attentionFactor(), tree);
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.qsaRowMasks, 0, step.rows, 1);
  const ops::AttentionBlocks lists{h.qsaLists, h.qsaListCounts, h.listStride, 0, {}, {}, rowMasks};
  ops::BlockIndexer::addTreeSelect(step.graph, queries, blockKeys, h.qsaScores,
                                   rowsOf<uint32_t>(h.qsaMask, 0, step.rows, h.maskWords), rowMasks, tree,
                                   h.qsaSelectScratch);
  // Each lane's lists follow those of the lanes before it; a tile past its rows has an empty list.
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].lists();
  }
  ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

void Qwen4ExpTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                  metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                                  const ops::HeadRanks &ranks, std::span<const ops::LinearLoraRows> owners, metal::MetalBuffer loraInput) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {}, ranks, owners,
          std::move(loraInput));
}

void Qwen4ExpTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                    const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  // The PLE history after each lane's accepted path, from the convolution inputs that the verify left.
  const ops::NgramShape shape = ngramShape(geometry_);
  const ops::LayoutRows rows{lanes, step.rows, step.laneCap};
  const Qwen4Scratch scratch = steps_.verifyScratch(rows.rows);
  ops::NgramEmbedding::addCommit(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, rows.rows, shape.width()),
                                 buffers.auxiliaryIn, buffers.auxiliaryOut, buffers.retainedRows, shape,
                                 buffers.laneRows, rows);
  // The blocks that each accepted path completes, and the pending keys after it.
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const auto positions = steps_.verifyPositions(lanes);
  ops::BlockIndexer::addCommit(graph, {scratch.qsaKeys, scratch.qsaBlockKeys, layers, scratch.keyLayerRows,
                                       buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                                       buffers.auxiliaryIn, buffers.auxiliaryOut, steps_.qsaPendingOffset(0),
                                       buffers.indexTables, buffers.indexLayerBytes});
}

void Qwen4ExpTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                  const ops::StepRows &step) const {
  QwenTarget::addStateFold(graph, buffers, rows, step);
  // Must write what addStateCommit writes for a lane that retained exactly its first `rows` rows.
  const ops::NgramShape shape = ngramShape(geometry_);
  const Qwen4Scratch scratch = steps_.verifyScratch(step.rows);
  ops::NgramEmbedding::addFold(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, step.rows, shape.width()),
                               buffers.auxiliaryIn, buffers.foldAuxiliary, buffers.retainedRows, shape,
                               buffers.laneRows, step.rows, rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const std::array<uint32_t, 1> anchor{buffers.position};
  ops::BlockIndexer::addFold(graph,
                             {.keys = scratch.qsaKeys,
                              .blockKeys = scratch.qsaBlockKeys,
                              .layers = layers,
                              .layerRows = scratch.keyLayerRows,
                              .paths = buffers.retainedRows,
                              .laneRows = buffers.laneRows,
                              .anchors = anchor,
                              .statesIn = std::span(&buffers.auxiliaryIn, 1),
                              .statesOut = std::span(&buffers.foldAuxiliary, 1),
                              .pendingOffset = steps_.qsaPendingOffset(0)},
                             rows);
}

void Qwen4ExpTarget::addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const {
  if (!weights_.streamedTable) {
    ops::Embedding::add(graph, scratch.pleIndices, weights_.pleTable, scratch.pleRows, count);
    return;
  }
  // Wait for the host step that stages these rows.
  graph.joinHost();
  // The staging serves as a table of `count` rows, so a row's values are computed exactly as from the full table.
  const ops::EmbeddingWeights staged{count, geometry_.pleHeadDimension,
                                     ops::StoredRows(scratch.pleStaging, weights_.pleFormat)};
  ops::Embedding::add(graph, scratch.pleSlots, staged, scratch.pleRows, count);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights) {
  const auto hyper = [&](const Qwen4HyperWeights &mix) {
    geometry.include(mix.down);
    geometry.include(mix.up);
  };
  for (const Qwen4ExpLayerWeights &layer : weights.layers) {
    hyper(layer.mixerHyper);
    hyper(layer.ffnHyper);
    if (layer.indexer) {
      geometry.include(layer.indexer->query);
      geometry.include(layer.indexer->key);
    }
    if (layer.ple) {
      geometry.include(layer.ple->key);
      geometry.include(layer.ple->value);
    }
    // An adapted shared expert runs these projections beside the MoE passes; included so that their plans calibrate.
    if (layer.ffn.sharedLora) {
      geometry.sharedExpertLora = true;
      geometry.include(layer.ffn.sharedGateProjection);
      geometry.include(layer.ffn.sharedUpProjection);
      geometry.include(layer.ffn.sharedDownProjection);
    }
  }
  hyper(weights.finalHyper);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Qwen4ExpTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  return Qwen4Steps::scratchBytes(geometry, tableRowBytes, prefillChunks, layout.looped());
}

// Room for a chunk's stage and, beside it, the read-ahead of a whole prefill group.
SparseRowStoreOptions streamedTableRows(const QwenTargetDimensions &layout) {
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * layout.pleHeads();
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
