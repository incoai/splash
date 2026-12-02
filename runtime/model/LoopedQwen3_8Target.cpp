#include "model/LoopedQwen3_8Target.hpp"

#include "ops/AneFfn.hpp"
#include "ops/GDN.hpp"
#include "ops/LoopedQwen.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenGdnWeights &) {
  return b.gdnOutput;
}
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenAttentionWeights &) {
  return b.attentionOutput;
}

} // namespace

QwenTargetGeometry loopedQwen3_8Geometry(const Qwen3_8Weights &weights, const LoopedQwen3_8Config &config,
                                         std::span<const uint32_t> physicalCaptureLayers) {
  const LoopedQwen3_8Schedule schedule(config);
  if (!schedule.valid()) throw std::invalid_argument("invalid LoopedQwen3_8Config");

  std::vector<uint32_t> mappedCaptures;
  mappedCaptures.reserve(physicalCaptureLayers.size());
  for (uint32_t phys : physicalCaptureLayers) {
    mappedCaptures.push_back(schedule.mapPhysicalToFinalApplication(phys));
  }

  const Qwen3_8Layout expanded = schedule.expandedLayout();
  QwenTargetGeometry geometry(expanded, mappedCaptures);
  geometry.kvLayout = expanded.kvLayout();
  geometry.stateLayout = expanded.gdnStateLayout();
  for (const Qwen3_8LayerWeights &layer : weights.layers) {
    includeMixer(geometry, layer.mixer);
    if (const auto dense = denseFfn(layer)) includeDenseFfn(geometry, *dense);
  }
  geometry.finish({}, weights.logitsProjection);
  return geometry;
}

QwenTargetScratchBytes loopedQwen3_8ScratchBytes(const QwenTargetGeometry &geometry, uint32_t prefillChunks) noexcept {
  const auto alignUp = [](uint64_t bytes) noexcept { return (bytes + 16383ull) & ~16383ull; };
  const uint32_t H = geometry.hiddenSize;
  const uint32_t inter = geometry.intermediateSize;
  const uint32_t maxRank = 256u;
  const uint32_t maxDeltaWidth = std::max({H, inter, geometry.packedFullWidth, geometry.convolutionDimension});
  const auto perStep = [&](uint32_t rows) noexcept -> uint64_t {
    const uint64_t r = rows;
    return alignUp(r * H * 2) * 6 +        // anchor, mPrev, mRef, wsSHat, normBuf, mixed
           alignUp(r * H * 2 * 2) +        // wsConcat
           alignUp(r * maxRank * 2) +      // lowRank
           alignUp(r * maxDeltaWidth * 2) +// delta
           alignUp(r * inter * 2);         // upScratch
  };
  const uint32_t chunks = std::max(1u, prefillChunks);
  return {.prefill = perStep(ExecutionLimits::prefillTokenBudget) * chunks,
          .decode = perStep(decodeStorageRows(geometry.lanes))};
}

LoopedQwen3_8StepScratch LoopedQwen3_8Target::allocateScratch(uint32_t rows, const char *prefix) {
  const uint32_t H = geometry_.hiddenSize;
  const uint32_t inter = geometry_.intermediateSize;
  const uint32_t maxRank = std::max({16u, adapter_.maxMixerRank, adapter_.maxLoraRank});
  const uint32_t maxDeltaWidth = std::max({H, inter, geometry_.packedFullWidth, geometry_.convolutionDimension});
  const auto alloc = [&](uint64_t elements, const char *name) {
    return backend_.allocateBuffer(elements * sizeof(uint16_t), metal::BufferStorage::Private,
                                   std::string(prefix) + "-" + name);
  };
  LoopedQwen3_8StepScratch s;
  s.anchor = alloc(uint64_t{rows} * H, "anchor");
  s.mPrev = alloc(uint64_t{rows} * H, "m-prev");
  s.mRef = alloc(uint64_t{rows} * H, "m-ref");
  s.wsSHat = alloc(uint64_t{rows} * H, "ws-shat");
  s.wsConcat = alloc(uint64_t{rows} * H * 2, "ws-concat");
  s.normBuf = alloc(uint64_t{rows} * H, "norm");
  s.lowRank = alloc(uint64_t{rows} * maxRank, "low-rank");
  s.delta = alloc(uint64_t{rows} * maxDeltaWidth, "delta");
  s.mixed = alloc(uint64_t{rows} * H, "mixed");
  s.upScratch = alloc(uint64_t{rows} * inter, "up");
  return s;
}

LoopedQwen3_8Target::LoopedQwen3_8Target(const Qwen3_8Weights &weights, const LoopedQwen3_8AdapterWeights &adapter,
                                         const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                                         const ops::ExecutionPlans &operators, uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), adapter_(adapter),
      schedule_(adapter.config) {
  if (!schedule_.valid()) throw std::invalid_argument("invalid LoopedQwen3_8 schedule");
  if (weights_.layers.size() != LoopedQwen3_8Schedule::kWeightLayers)
    throw std::invalid_argument("LoopedQwen3_8Target expects 64 physical Qwen3.8-27B weight layers");
  requireLayers(schedule_.applications(), schedule_.applications() / LoopedQwen3_8Schedule::kFullAttentionPeriod);
  requireSharedAttention();
  requireDraftRows(false, false);

  const uint32_t chunks = std::max(1u, prefillChunks);
  const uint64_t prefillBase = backend_.memoryStats().allocatedBytes;
  prefillScratch_.reserve(chunks);
  for (uint32_t i = 0; i < chunks; ++i) {
    prefillScratch_.push_back(allocateScratch(ExecutionLimits::prefillTokenBudget, "looped-prefill"));
  }
  scratchBytes_.prefill = metal::allocationDelta(prefillBase, backend_.memoryStats().allocatedBytes);

  const uint64_t decodeBase = backend_.memoryStats().allocatedBytes;
  decodeScratch_ = allocateScratch(decodeStorageRows(geometry_.lanes), "looped-decode");
  scratchBytes_.decode = metal::allocationDelta(decodeBase, backend_.memoryStats().allocatedBytes);
}

QwenTargetScratchBytes LoopedQwen3_8Target::allocatedScratchBytes() const noexcept { return scratchBytes_; }

std::vector<metal::MetalBuffer> LoopedQwen3_8Target::addPrefill(metal::CommandGraph &graph,
                                                                std::span<const QwenTargetPrefillChunk> chunks,
                                                                const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                                QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<LoopedPrefillStep> steps = prefillSteps<LoopedPrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (uint32_t i = 0; i < steps.size(); ++i) {
    LoopedPrefillStep &step = steps[i];
    step.loopScratch = step.decode ? &decodeScratch_ : &prefillScratch_[i % prefillScratch_.size()];
    planAttention(step);
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void LoopedQwen3_8Target::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                       metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                       ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void LoopedQwen3_8Target::addAdaptedGdnMixer(LoopedPrefillStep &step, const QwenGdnWeights &mixer,
                                             const LoopedQwen3_8LayerLora &lora, ops::PreparedInput normalized,
                                             BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen3_8StepScratch &ls = *step.loopScratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;

  linear.add(step.graph,
             {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch,
              .prepared = std::move(normalized)},
             mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));

  // Inject LoRA slices into packedGdn:
  //   gdn-qkv: [0, convolutionDimension) = [0, 10240)
  //   gdn-z:   [10240, 16384)            (unadapted)
  //   gdn-b:   [16384, 16384 + 48)
  //   gdn-a:   [16432, 16432 + 48)
  const uint32_t abBase = geometry_.convolutionDimension + geometry_.attentionWidth;
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnQkv, b.normalized, ls.lowRank, ls.delta, b.gdnPacked, step.rows,
                                   geometry_.packedGdnWidth, 0);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnB, b.normalized, ls.lowRank, ls.delta, b.gdnPacked, step.rows,
                                   geometry_.packedGdnWidth, abBase);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnA, b.normalized, ls.lowRank, ls.delta, b.gdnPacked, step.rows,
                                   geometry_.packedGdnWidth, abBase + geometry_.gdnValueHeads);

  const ops::LinearPlan outputPlan = linear.plan(
      mixer.outputProjection, step.rows, output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
  ops::PreparedInput hidden;
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    hidden = ops::GDN::addDecode(
        step.graph,
        {b.gdnPacked, mixer.convolutionWeights, d->currentGdnStates, d->nextGdnStates, d->gdnTape,
         std::span(d->gdnTapeLanes).first(d->step.lanes), b.laneRows, step.rows, d->step.laneCap, mixer.decay,
         mixer.timeBias, mixer.mixerNorm, b.gdnHidden, d->tree, b.linearScratch},
        geometry_.gdnShape(), layer, geometry_.stateLayout.strides(), mixer.outputHeadOrder, outputPlan.input());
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
      if (!sequence.endCodes.empty()) captures.push_back({sequence.rows, {}, sequence.endCodes[layer]});
      ops::GDN::addPrefill(
          step.graph, backend_,
          {u16(b.gdnPacked, geometry_.packedGdnWidth), mixer.convolutionWeights, sequence.convolutionIn[layer],
           sequence.convolutionOut[layer], u16(b.gdnQueries, geometry_.gdnKeyWidth()),
           u16(b.gdnKeys, geometry_.gdnKeyWidth()), u16(b.gdnValues, geometry_.attentionWidth), mixer.decay,
           mixer.timeBias, f32(b.gdnDecay, geometry_.gdnValueHeads), u16(b.gdnBeta, geometry_.gdnValueHeads),
           sequence.recurrentIn[layer], sequence.recurrentOut[layer], u16(b.recurrent, geometry_.attentionWidth),
           mixer.mixerNorm, u16(b.gdnHidden, geometry_.attentionWidth)},
          geometry_.gdnShape(), sequence.rows, geometry_.stateLayout.format, mixer.outputHeadOrder, captures,
          geometry_.stateLayout.cachedCodes);
    }
  }

  linear.add(step.graph,
             {.input = b.gdnHidden, .output = output.rows, .residual = std::move(output.residual),
              .scratch = b.linearScratch, .prepared = std::move(hidden)},
             mixer.outputProjection, outputPlan);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnOut, b.gdnHidden, ls.lowRank, ls.delta, output.rows, step.rows,
                                   geometry_.hiddenSize, 0);
}

void LoopedQwen3_8Target::addAdaptedAttentionMixer(LoopedPrefillStep &step, const QwenAttentionWeights &mixer,
                                                   const LoopedQwen3_8LayerLora &lora, ops::PreparedInput normalized,
                                                   BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen3_8StepScratch &ls = *step.loopScratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows{b.laneRows, step.rows, step.decode ? step.decode->tree : metal::MetalBuffer{}};
  const std::span<const metal::MetalBuffer> pageTables =
      std::span(step.pageTables[geometry_.kvLayout.blockPage(layer)]).first(sequences.size());

  linear.add(step.graph,
             {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
              .prepared = std::move(normalized)},
             mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));

  // Inject LoRA slices into packedFull:
  //   attn-q: [0, 2 * attentionWidth) = [0, 12288)
  //   attn-k: [12288, 13312)
  //   attn-v: [13312, 14336)
  const uint32_t qWidth = (geometry_.attentionGate ? 2u : 1u) * geometry_.attentionWidth;
  const uint32_t kvWidth = geometry_.attentionKvHeads * geometry_.attentionHeadDimension;
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnQ, b.normalized, ls.lowRank, ls.delta, b.fullPacked, step.rows,
                                   geometry_.packedFullWidth, 0);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnK, b.normalized, ls.lowRank, ls.delta, b.fullPacked, step.rows,
                                   geometry_.packedFullWidth, qWidth);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnV, b.normalized, ls.lowRank, ls.delta, b.fullPacked, step.rows,
                                   geometry_.packedFullWidth, qWidth + kvWidth);

  ops::PagedAttention::addProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos, b.ropeSin,
                                     b.fullQueries, step.kvLayers[layer], pageTables, sequences, rows,
                                     geometry_.attentionQueryHeads, geometry_.kvLayout, variant);

  std::array<ops::AttentionHistory, ExecutionLimits::maximumBatchWidth> histories{};
  if (step.decode) {
    for (size_t index = 0; index < sequences.size(); ++index)
      histories[index] = {step.kvLayers[layer], pageTables[index], ops::AttentionBlocks{}};
  } else {
    for (size_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const uint32_t firstPage = sequence.chunk.committed_tokens / kv::kPageTokens;
      const PrefillKv history =
          step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                               kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                               {pageTables[index], step.kvLayers[layer]});
      histories[index] = {history.kv, history.table, ops::AttentionBlocks{}};
    }
  }

  const bool lastRows = !step.readRows.empty();
  const ops::AttentionPlan &plan = variant.windowTokens ? *step.windowedAttention : *step.attention;
  const ops::LinearPlan outputPlan =
      linear.plan(mixer.outputProjection, step.outputRows(),
                  output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None, nullptr, step.rows);
  const ops::PreparedInput hidden = ops::PagedAttention::addAttention(
      step.graph, lastRows ? ops::PagedAttention::lastTiles(plan) : plan, b.fullQueries, b.attentionPartials,
      b.attentionStatistics, sequences, std::span(histories).first(sequences.size()), rows,
      {b.fullPacked, b.attentionHidden, lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
       b.linearScratch, lastRows ? ops::LinearInput::Plain : outputPlan.input()},
      mixer.sinks);

  metal::MetalBuffer residual = std::move(output.residual);
  if (lastRows) {
    for (uint32_t row = 0; row < step.readRows.size(); ++row)
      ops::RowCopy::add(step.graph, residual, {step.readRows[row], geometry_.hiddenSize, 0}, b.normalized,
                        {row, geometry_.hiddenSize, 0}, 1, geometry_.hiddenSize);
    residual = b.normalized;
  }
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = output.rows, .residual = std::move(residual),
              .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnO, b.attentionHidden, ls.lowRank, ls.delta, output.rows,
                                   step.outputRows(), geometry_.hiddenSize, 0);
}

void LoopedQwen3_8Target::addAdaptedDenseFfn(LoopedPrefillStep &step, uint32_t physicalLayer,
                                             const Qwen3_8LayerWeights &layer, const LoopedQwen3_8LayerLora &lora,
                                             metal::MetalBuffer residual, metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen3_8StepScratch &ls = *step.loopScratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t rows = step.outputRows();

  if (!lora.hasMlpUp()) {
    addPrefillDenseFfn(step, physicalLayer, layer.postAttentionNorm, *denseFfn(layer), residual, output);
    if (lora.mlpDown.active()) {
      ops::LoopedQwenOps::addLoraSlice(step.graph, lora.mlpDown, b.denseIntermediate, ls.lowRank, ls.delta, output,
                                       rows, geometry_.hiddenSize, 0);
    }
    return;
  }

  // Unfused gate + (up + up_lora) -> SwiGLU -> down + down_lora
  const ops::PreparedInput normGate = ops::Normalization::addRms(
      step.graph, residual, layer.postAttentionNorm, b.normalized, geometry_.hiddenSize, rows, b.linearScratch,
      linear.plan(layer.gateProjection, rows, ops::LinearEpilogue::None, nullptr, step.rows).input());
  linear.add(step.graph,
             {.input = b.normalized, .output = b.denseGateScratch, .scratch = b.linearScratch, .prepared = normGate},
             layer.gateProjection, linear.plan(layer.gateProjection, rows, ops::LinearEpilogue::None, nullptr, step.rows));
  linear.add(step.graph,
             {.input = b.normalized, .output = ls.upScratch, .scratch = b.linearScratch},
             layer.upProjection, linear.plan(layer.upProjection, rows, ops::LinearEpilogue::None, nullptr, step.rows));
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.mlpUp, b.normalized, ls.lowRank, ls.delta, ls.upScratch, rows,
                                   geometry_.intermediateSize, 0);
  ops::LoopedQwenOps::addSwiGlu(step.graph, b.denseGateScratch, ls.upScratch, b.denseIntermediate, rows,
                                geometry_.intermediateSize);
  linear.addResidualProjection(step.graph, b.denseIntermediate, layer.downProjection, std::move(residual), output, rows,
                               b.linearScratch, step.rows);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.mlpDown, b.denseIntermediate, ls.lowRank, ls.delta, output, rows,
                                   geometry_.hiddenSize, 0);
}

void LoopedQwen3_8Target::addPrefillLayer(LoopedPrefillStep &step, uint32_t application) const {
  const uint32_t physIdx = schedule_.weightLayer(application);
  const Qwen3_8LayerWeights &layer = weights_.layers[physIdx];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen3_8StepScratch &ls = *step.loopScratch;
  const uint32_t H = geometry_.hiddenSize;

  metal::MetalBuffer input = b.hidden[application & 1];

  // 1. At start of core pass p >= 1: run WorkspaceEntry(anchor, m_prev) -> input
  if (schedule_.runsWorkspaceEntry(application)) {
    const uint32_t pIdx = schedule_.pass(application) - 1;
    ops::LoopedQwenOps::addWorkspaceEntry(step.graph, adapter_.workspaceEntry, adapter_.workspacePasses[pIdx],
                                          ls.anchor, ls.mPrev, ls.wsSHat, ls.wsConcat, ls.lowRank, ls.delta, input,
                                          step.rows, H);
  }

  // 2. At start of coda when LoopCD-Hidden is active: mix m_final & m_ref -> input
  if (schedule_.runsLoopCd(application)) {
    ops::LoopedQwenOps::addLoopCdHidden(step.graph, ls.mPrev, ls.mRef, input, step.rows, H,
                                        schedule_.config.loopCdOmega, schedule_.config.loopCdRmsMatch);
  }

  // 3. On every core layer in pass p >= 1: run CrossPassMixer(input, m_prev) -> ls.mixed
  const LoopedQwen3_8LayerLora *activeLora = nullptr;
  if (schedule_.usesCoreAdapter(application)) {
    const uint32_t pIdx = schedule_.pass(application) - 1;
    const uint32_t j = schedule_.coreIndex(application);
    ops::LoopedQwenOps::addCrossPassMixer(step.graph, adapter_.mixers[j], adapter_.mixerGates[pIdx][j], input,
                                          ls.mPrev, ls.normBuf, ls.lowRank, ls.delta, ls.mixed, step.rows, H);
    input = ls.mixed;
    activeLora = &adapter_.coreLoras[pIdx][j];
  } else if (const auto codaIdx = schedule_.codaLoraIndex(application)) {
    if (*codaIdx < adapter_.codaLoras.size()) activeLora = &adapter_.codaLoras[*codaIdx];
  }

  planOutputRows(step, application);

  const metal::MetalBuffer residual = std::visit(
      [&](const auto &mixer) {
        const ops::PreparedInput normalized = ops::Normalization::addRms(
            step.graph, input, layer.inputNorm, b.normalized, H, step.rows, b.linearScratch,
            linear(step).plan(mixer.inputProjection, step.rows).input());
        const BlockOutput block{mixerOutput(b, mixer), input};
        if (activeLora) {
          if constexpr (std::is_same_v<std::decay_t<decltype(mixer)>, QwenGdnWeights>) {
            addAdaptedGdnMixer(step, mixer, *activeLora, normalized, block);
          } else {
            addAdaptedAttentionMixer(step, mixer, *activeLora, normalized, block);
          }
        } else {
          addPrefillMixer(step, mixer, normalized, block);
        }
        return block.rows;
      },
      layer.mixer);

  const metal::MetalBuffer layerOut = step.readRows.empty() ? b.hidden[(application & 1) ^ 1] : b.hidden[application & 1];
  if (activeLora) {
    addAdaptedDenseFfn(step, physIdx, layer, *activeLora, residual, layerOut);
  } else {
    addPrefillDenseFfn(step, physIdx, layer.postAttentionNorm, *denseFfn(layer), residual, layerOut);
  }
}

void LoopedQwen3_8Target::addPrefillExperts(LoopedPrefillStep &step, uint32_t application) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen3_8StepScratch &ls = *step.loopScratch;
  const uint32_t H = geometry_.hiddenSize;
  const metal::MetalBuffer out = b.hidden[(application & 1) ^ 1];

  addReadRows(step, b.hidden[application & 1], out);

  // Save prelude anchor after last prelude layer.
  if (schedule_.savesAnchor(application)) {
    ops::RowCopy::add(step.graph, out, {0, H, 0}, ls.anchor, {0, H, 0}, step.rows, H);
  }

  // Save core pass output into m_prev (and m_ref if this pass is LoopCD's reference).
  if (schedule_.isCorePassEnd(application) && schedule_.config.numPasses > 1) {
    ops::RowCopy::add(step.graph, out, {0, H, 0}, ls.mPrev, {0, H, 0}, step.rows, H);
    const uint32_t pass1Based = schedule_.pass(application) + 1;
    if (schedule_.config.loopCdOmega != 0.0F && pass1Based == schedule_.config.resolvedRefPass()) {
      ops::RowCopy::add(step.graph, out, {0, H, 0}, ls.mRef, {0, H, 0}, step.rows, H);
    }
  }

  addDraftCapture(step, application, out);
}

metal::MetalBuffer LoopedQwen3_8Target::addPrefillEnd(LoopedPrefillStep &step) const {
  const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
  if (const QwenTargetDecodeBuffers *d = step.decode)
    addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                      step.buffers.linearScratch);
  return hidden;
}

} // namespace splash::model
