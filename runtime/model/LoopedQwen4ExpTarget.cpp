#include "model/LoopedQwen4ExpTarget.hpp"

#include "metal/abi/BlockIndexer.h"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/GDN.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/LoopedQwen.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

ops::HyperShape hyperShape(const QwenTargetGeometry &g) { return {g.hiddenSize, g.hyperConnections, g.hyperRank}; }
ops::NgramShape ngramShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.pleConvolutionTaps, g.pleNgram};
}

ops::Projection makeSharedProjection(const ops::QuantizedSegment &seg) {
  return ops::Projection(seg.outputSize, seg.inputSize, ops::BlockWeights{{seg}});
}

void addIndexerProjections(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                           const Qwen4IndexerWeights &indexer, metal::MetalBuffer query, metal::MetalBuffer key,
                           uint32_t rows) {
  const auto projection = [&](const ops::Projection &weights, metal::MetalBuffer output) {
    const auto &segments = weights.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the QSA indexer projections are single float segments");
    return ops::FloatProjection{&segments.front(), std::move(output), weights.outputSize, 0,
                                linear.ggufFloatTile(rows, weights.outputSize, segments.front().formatId)};
  };
  const std::array<ops::FloatProjection, 2> projections{projection(indexer.query, std::move(query)),
                                                        projection(indexer.key, std::move(key))};
  ops::addGgufFloat(graph, std::move(input), projections, rows, ops::FloatOutput::Float32);
}

ops::LayoutRows promptRows(std::span<const QwenTargetPrefillSequence> sequences, uint32_t rows) {
  uint32_t longest = 0;
  for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
  return {static_cast<uint32_t>(sequences.size()), rows, longest};
}

std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

void copyF32Rows(metal::CommandGraph &graph, metal::MetalBuffer src, metal::MetalBuffer dst, uint32_t rows,
                 uint32_t floatsPerRow) {
  const uint32_t u16PerRow = floatsPerRow * 2u;
  ops::RowCopy::add(graph, std::move(src), {0, u16PerRow, 0}, std::move(dst), {0, u16PerRow, 0}, rows, u16PerRow);
}

} // namespace

QwenTargetGeometry loopedQwen4ExpGeometry(const Qwen4ExpWeights &weights, const LoopedQwen4ExpConfig &config,
                                          std::span<const uint32_t> physicalCaptureLayers) {
  const LoopedQwen4ExpSchedule schedule(config);
  if (!schedule.valid()) throw std::invalid_argument("invalid LoopedQwen4ExpConfig");

  std::vector<uint32_t> mappedCaptures;
  mappedCaptures.reserve(physicalCaptureLayers.size());
  for (uint32_t phys : physicalCaptureLayers) {
    mappedCaptures.push_back(schedule.mapPhysicalToFinalApplication(phys));
  }

  const Qwen4ExpLayout expanded = schedule.expandedLayout(weights.layout);
  QwenTargetGeometry geometry(expanded, mappedCaptures);
  geometry.kvLayout = expanded.kvLayout();
  geometry.stateLayout = expanded.gdnStateLayout();
  includeFamilyProjections(geometry, weights);
  std::vector<const ops::BlockMoeWeights *> moeBlocks;
  moeBlocks.reserve(weights.layers.size());
  for (const Qwen4ExpLayerWeights &layer : weights.layers) {
    includeMixer(geometry, layer.mixer);
    geometry.include(makeSharedProjection(layer.ffn.gate.shared));
    geometry.include(makeSharedProjection(layer.ffn.up.shared));
    geometry.include(makeSharedProjection(layer.ffn.down.shared));
    moeBlocks.push_back(&layer.ffn);
  }
  geometry.finish(moeBlocks, weights.logitsProjection);
  return geometry;
}

QwenTargetScratchBytes loopedQwen4ExpScratchBytes(const QwenTargetGeometry &geometry, uint64_t tableRowBytes,
                                                  uint32_t prefillChunks) noexcept {
  const QwenTargetScratchBytes base = Qwen4Steps::scratchBytes(geometry, tableRowBytes, prefillChunks, false);
  const auto alignUp = [](uint64_t bytes) noexcept { return (bytes + 16383ull) & ~16383ull; };
  const uint32_t H = geometry.hiddenSize;
  const uint32_t W = geometry.streamWidth();
  const uint32_t inter = geometry.expertIntermediateSize;
  const uint32_t maxRank = 256u;
  const auto perStep = [&](uint32_t rows) noexcept -> uint64_t {
    const uint64_t r = rows;
    return alignUp(r * W * 4) * 6 +       // anchor, mPrev, mRef, wsSHat, deltaF32, mixed (FP32)
           alignUp(r * W * 2 * 2) +       // wsConcat (BF16)
           alignUp(r * W * 2) +           // normBuf (BF16)
           alignUp(r * maxRank * 2) +     // lowRank (BF16)
           alignUp(r * 4) +               // sharedGate (FP32)
           alignUp(r * inter * 2) * 2 +   // shGate, shUp (BF16)
           alignUp(r * H * 2);            // shOut (BF16)
  };
  const uint32_t chunks = std::max(1u, prefillChunks);
  return {.prefill = base.prefill + perStep(ExecutionLimits::prefillTokenBudget) * chunks,
          .decode = base.decode + perStep(decodeStorageRows(geometry.lanes))};
}

LoopedQwen4ExpStepScratch LoopedQwen4ExpTarget::allocateLoopScratch(uint32_t rows, const char *prefix) {
  const uint32_t H = geometry_.hiddenSize;
  const uint32_t W = geometry_.streamWidth();
  const uint32_t inter = geometry_.expertIntermediateSize;
  const uint32_t maxRank = std::max({16u, adapter_.maxMixerRank, adapter_.maxLoraRank});
  const auto allocBytes = [&](uint64_t bytes, const char *name) {
    return backend_.allocateBuffer(bytes, metal::BufferStorage::Private, std::string(prefix) + "-" + name);
  };
  LoopedQwen4ExpStepScratch s;
  s.anchor = allocBytes(uint64_t{rows} * W * sizeof(float), "anchor");
  s.mPrev = allocBytes(uint64_t{rows} * W * sizeof(float), "m-prev");
  s.mRef = allocBytes(uint64_t{rows} * W * sizeof(float), "m-ref");
  s.wsSHat = allocBytes(uint64_t{rows} * W * sizeof(float), "ws-shat");
  s.wsConcat = allocBytes(uint64_t{rows} * W * 2 * sizeof(uint16_t), "ws-concat");
  s.normBuf = allocBytes(uint64_t{rows} * W * sizeof(uint16_t), "norm");
  s.lowRank = allocBytes(uint64_t{rows} * maxRank * sizeof(uint16_t), "low-rank");
  s.deltaF32 = allocBytes(uint64_t{rows} * W * sizeof(float), "delta-f32");
  s.mixed = allocBytes(uint64_t{rows} * W * sizeof(float), "mixed");
  s.sharedGate = allocBytes(uint64_t{rows} * sizeof(float), "shared-gate");
  s.shGate = allocBytes(uint64_t{rows} * inter * sizeof(uint16_t), "sh-gate");
  s.shUp = allocBytes(uint64_t{rows} * inter * sizeof(uint16_t), "sh-up");
  s.shOut = allocBytes(uint64_t{rows} * H * sizeof(uint16_t), "sh-out");
  return s;
}

LoopedQwen4ExpTarget::LoopedQwen4ExpTarget(const Qwen4ExpWeights &weights,
                                           const LoopedQwen4ExpAdapterWeights &adapter,
                                           const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                                           const ops::ExecutionPlans &operators, uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), adapter_(adapter),
      schedule_(adapter.config), steps_(weights, geometry_, backend, prefillChunks) {
  if (!schedule_.valid()) throw std::invalid_argument("invalid LoopedQwen4Exp schedule");
  if (weights_.layers.size() != LoopedQwen4ExpSchedule::kWeightLayers)
    throw std::invalid_argument("LoopedQwen4ExpTarget expects 48 physical Qwen3.8-Flash-Next weight layers");
  requireLayers(schedule_.applications(), schedule_.applications() / LoopedQwen4ExpSchedule::kFullAttentionPeriod);
  requireSharedAttention();
  requireDraftRows(false, false);

  sharedProjs_.reserve(weights_.layers.size());
  for (const Qwen4ExpLayerWeights &layer : weights_.layers) {
    sharedProjs_.push_back({makeSharedProjection(layer.ffn.gate.shared), makeSharedProjection(layer.ffn.up.shared),
                            makeSharedProjection(layer.ffn.down.shared)});
  }

  const uint32_t chunks = std::max(1u, prefillChunks);
  const uint64_t prefillBase = backend_.memoryStats().allocatedBytes;
  prefillLoopScratch_.reserve(chunks);
  for (uint32_t i = 0; i < chunks; ++i) {
    prefillLoopScratch_.push_back(allocateLoopScratch(ExecutionLimits::prefillTokenBudget, "loop4-prefill"));
  }
  loopScratchBytes_.prefill = metal::allocationDelta(prefillBase, backend_.memoryStats().allocatedBytes);

  const uint64_t decodeBase = backend_.memoryStats().allocatedBytes;
  decodeLoopScratch_ = allocateLoopScratch(decodeStorageRows(geometry_.lanes), "loop4-decode");
  loopScratchBytes_.decode = metal::allocationDelta(decodeBase, backend_.memoryStats().allocatedBytes);
}

QwenTargetScratchBytes LoopedQwen4ExpTarget::allocatedScratchBytes() const noexcept {
  const QwenTargetScratchBytes base = steps_.allocatedBytes();
  return {.prefill = base.prefill + loopScratchBytes_.prefill, .decode = base.decode + loopScratchBytes_.decode};
}

std::vector<uint32_t> LoopedQwen4ExpTarget::verifyTableRows(const ops::LaneRows &rows) const {
  return steps_.verifyPleRows(rows);
}

std::vector<metal::MetalBuffer> LoopedQwen4ExpTarget::addPrefill(metal::CommandGraph &graph,
                                                                 std::span<const QwenTargetPrefillChunk> chunks,
                                                                 const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                                 QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<LoopedPrefillStep> steps = prefillSteps<LoopedPrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
  const bool begins = !layers.first;
  for (uint32_t index = 0; index < steps.size(); ++index) {
    LoopedPrefillStep &step = steps[index];
    planAttention(step);
    step.indexOffsets = offsets;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.scratch = steps_.verifyScratch(decodeStorageRows(geometry_.lanes));
      step.loopScratch = &decodeLoopScratch_;
      std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
      for (uint32_t lane = 0; lane < d->step.lanes; ++lane)
        positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
      step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
    } else {
      step.scratch = steps_.prefillScratch(index);
      step.loopScratch = &prefillLoopScratch_[index % prefillLoopScratch_.size()];
      step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
    }
    step.ffn = {.input = step.buffers.normalized,
                .residual = step.scratch.zeros,
                .output = step.scratch.branch,
                .scratch = step.buffers.moe};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  if (begins && !chunks.front().decode) steps_.readAhead(chunks);
  return addPrefillLayers(std::span(steps), *this, layers);
}

ops::PreparedInput LoopedQwen4ExpTarget::addMix(LoopedPrefillStep &step, const Qwen4HyperWeights &hyper,
                                                metal::MetalBuffer output, const ops::Projection *next) const {
  const Qwen4Scratch &h = step.scratch;
  const ops::LinearScratch scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::HyperShape hs = hyperShape(geometry_);
  ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm, hyper.inject, h.normalized, h.weights, hs,
                                step.rows);
  linear.add(step.graph, {.input = h.normalized, .output = h.low, .scratch = scratch}, hyper.down,
             linear.plan(hyper.down, step.rows));
  const ops::LinearPlan upPlan = linear.plan(hyper.up, step.rows);
  ops::PreparedInput prepared = ops::HyperConnection::addLow(step.graph, h.low, hs, step.rows, scratch, upPlan.input());
  linear.add(step.graph, {.input = h.low, .output = h.gate, .scratch = scratch, .prepared = std::move(prepared)},
             hyper.up, upPlan);
  return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, step.rows, scratch,
                                      next ? linear.plan(*next, step.rows).input() : ops::LinearInput::Plain);
}

void LoopedQwen4ExpTarget::addPrefillBegin(LoopedPrefillStep &step) const {
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                step.rows);
}

bool LoopedQwen4ExpTarget::attends(uint32_t appIndex) const {
  const uint32_t phys = schedule_.weightLayer(appIndex);
  return std::holds_alternative<QwenAttentionWeights>(weights_.layers[phys].mixer);
}

const LoopedQwen4ExpLayerLora *LoopedQwen4ExpTarget::loraForApplication(uint32_t appIndex) const noexcept {
  if (schedule_.usesCoreAdapter(appIndex)) {
    const uint32_t pIdx = schedule_.pass(appIndex) - 1;
    const uint32_t ci = schedule_.coreIndex(appIndex);
    if (pIdx < adapter_.passes.size() && ci < adapter_.passes[pIdx].coreLoras.size())
      return &adapter_.passes[pIdx].coreLoras[ci];
  } else if (const auto codaIdx = schedule_.codaIndex(appIndex)) {
    if (*codaIdx < adapter_.codaLoras.size()) return &adapter_.codaLoras[*codaIdx];
  }
  return nullptr;
}

void LoopedQwen4ExpTarget::addAdaptedGdnMixer(LoopedPrefillStep &step, const QwenGdnWeights &mixer,
                                              const LoopedQwen4ExpLayerLora &lora, ops::PreparedInput normalized,
                                              BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen4ExpStepScratch &ls = *step.loopScratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;

  linear.add(step.graph,
             {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch,
              .prepared = std::move(normalized)},
             mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));

  // Inject LoRA slices into packedGdn:
  //   gdn-qkv: [0, convolutionDimension) = [0, 10240)
  //   gdn-z:   [10240, 16384)
  //   gdn-b:   [16384, 16384 + 48)
  //   gdn-a:   [16432, 16432 + 48)
  const uint32_t zBase = geometry_.convolutionDimension;
  const uint32_t abBase = zBase + geometry_.attentionWidth;
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnQkv, b.normalized, ls.lowRank, ls.shOut, b.gdnPacked, step.rows,
                                   geometry_.packedGdnWidth, 0);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnZ, b.normalized, ls.lowRank, ls.shOut, b.gdnPacked, step.rows,
                                   geometry_.packedGdnWidth, zBase);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnB, b.normalized, ls.lowRank, ls.shOut, b.gdnPacked, step.rows,
                                   geometry_.packedGdnWidth, abBase);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnA, b.normalized, ls.lowRank, ls.shOut, b.gdnPacked, step.rows,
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
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.gdnOut, b.gdnHidden, ls.lowRank, ls.shOut, output.rows, step.rows,
                                   geometry_.hiddenSize, 0);
}

void LoopedQwen4ExpTarget::addAdaptedQsaMixer(LoopedPrefillStep &step, const QwenAttentionWeights &mixer,
                                              const LoopedQwen4ExpLayerLora &lora, ops::PreparedInput normalized,
                                              BlockOutput output, std::span<const ops::AttentionBlocks> blocks) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const LoopedQwen4ExpStepScratch &ls = *step.loopScratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  if (!blocks.empty() && blocks.size() != step.sequences.size())
    throw std::invalid_argument("Qwen attention blocks do not match its sequences");
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows{b.laneRows, step.rows, step.decode ? step.decode->tree : metal::MetalBuffer{}};
  const std::span<const metal::MetalBuffer> pageTables =
      std::span(step.pageTables[geometry_.kvLayout.blockPage(layer)]).first(sequences.size());

  linear.add(step.graph,
             {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
              .prepared = std::move(normalized)},
             mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));

  const uint32_t qWidth = (geometry_.attentionGate ? 2u : 1u) * geometry_.attentionWidth;
  const uint32_t kvWidth = geometry_.attentionKvHeads * geometry_.attentionHeadDimension;
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnQ, b.normalized, ls.lowRank, ls.shOut, b.fullPacked, step.rows,
                                   geometry_.packedFullWidth, 0);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnK, b.normalized, ls.lowRank, ls.shOut, b.fullPacked, step.rows,
                                   geometry_.packedFullWidth, qWidth);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnV, b.normalized, ls.lowRank, ls.shOut, b.fullPacked, step.rows,
                                   geometry_.packedFullWidth, qWidth + kvWidth);

  ops::PagedAttention::addProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos, b.ropeSin,
                                     b.fullQueries, step.kvLayers[layer], pageTables, sequences, rows,
                                     geometry_.attentionQueryHeads, geometry_.kvLayout, variant);

  std::array<ops::AttentionHistory, ExecutionLimits::maximumBatchWidth> histories{};
  if (step.decode) {
    std::array<ops::AttentionBlocks, ExecutionLimits::maximumBatchWidth> attended{};
    std::copy(blocks.begin(), blocks.end(), attended.begin());
    if (step.spilled.active()) {
      if (blocks.empty() || !blocks.front().stride)
        throw std::logic_error("a decode step over spilled K/V attends without block lists");
      ops::AttentionBlocks command = blocks.front();
      command.list = 0;
      const ops::AttentionBlocks located =
          step.spilled.verify(step.graph, layer, command, step.attention->sequences().front().tiles());
      for (size_t index = 0; index < blocks.size(); ++index) {
        attended[index] = located;
        attended[index].list = blocks[index].list;
      }
    }
    for (size_t index = 0; index < sequences.size(); ++index)
      histories[index] = {step.kvLayers[layer], pageTables[index], attended[index]};
  } else {
    for (size_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const uint32_t firstPage = sequence.chunk.committed_tokens / kv::kPageTokens;
      const PrefillKv history =
          step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                               kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                               {pageTables[index], step.kvLayers[layer]});
      histories[index] = {history.kv, history.table, blocks.empty() ? ops::AttentionBlocks{} : blocks[index]};
    }
  }

  const bool lastRows = !step.readRows.empty();
  const ops::AttentionPlan &plan = variant.windowTokens ? *step.windowedAttention : *step.attention;
  const ops::LinearPlan outputPlan =
      linear.plan(mixer.outputProjection, step.outputRows(),
                  output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None, nullptr, step.rows);
  const ops::PreparedInput prepared = ops::PagedAttention::addAttention(
      step.graph, lastRows ? ops::PagedAttention::lastTiles(plan) : plan, b.fullQueries, b.attentionPartials,
      b.attentionStatistics, sequences, std::span(histories).first(sequences.size()), rows,
      {b.fullPacked, b.attentionHidden, lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
       b.linearScratch, lastRows ? ops::LinearInput::Plain : outputPlan.input()},
      mixer.sinks);

  linear.add(step.graph,
             {.input = b.attentionHidden, .output = output.rows, .residual = std::move(output.residual),
              .scratch = b.linearScratch, .prepared = std::move(prepared)},
             mixer.outputProjection, outputPlan);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.attnO, b.attentionHidden, ls.lowRank, ls.shOut, output.rows,
                                   step.rows, geometry_.hiddenSize, 0);
}

void LoopedQwen4ExpTarget::addAdaptedSharedExpert(LoopedPrefillStep &step, uint32_t physLayer,
                                                  const LoopedQwen4ExpLayerLora &lora) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const LoopedQwen4ExpStepScratch &ls = *step.loopScratch;
  const ops::Linear &linear = this->linear(step);
  const SharedExpertProjections &sp = sharedProjs_[physLayer];
  const uint32_t rows = step.rows;
  const uint32_t inter = geometry_.expertIntermediateSize;

  linear.addProjection(step.graph, b.normalized, sp.gate, ls.shGate, rows, b.linearScratch);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.shGate, b.normalized, ls.lowRank, ls.shOut, ls.shGate, rows, inter,
                                   0);

  linear.addProjection(step.graph, b.normalized, sp.up, ls.shUp, rows, b.linearScratch);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.shUp, b.normalized, ls.lowRank, ls.shOut, ls.shUp, rows, inter, 0);

  ops::LoopedQwenOps::addSwiGlu(step.graph, ls.shGate, ls.shUp, ls.shGate, rows, inter);

  linear.addProjection(step.graph, ls.shGate, sp.down, ls.shOut, rows, b.linearScratch);
  ops::LoopedQwenOps::addLoraSlice(step.graph, lora.shDown, ls.shGate, ls.lowRank, ls.shOut, ls.shOut, rows,
                                   geometry_.hiddenSize, 0);

  ops::LoopedQwenOps::addScaledBf16(step.graph, ls.shOut, ls.sharedGate, h.branch, rows, geometry_.hiddenSize);
}

void LoopedQwen4ExpTarget::addPrefillLayer(LoopedPrefillStep &step, uint32_t appIndex) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const LoopedQwen4ExpStepScratch &ls = *step.loopScratch;
  const uint32_t rows = step.rows;
  const uint32_t H = geometry_.hiddenSize;
  const uint32_t HC = geometry_.hyperConnections;
  const uint32_t W = geometry_.streamWidth();
  const uint32_t phys = schedule_.weightLayer(appIndex);

  if (schedule_.runsWorkspaceEntry(appIndex)) {
    const uint32_t pIdx = schedule_.pass(appIndex) - 1;
    ops::LoopedQwenOps::addHcWorkspaceEntry(step.graph, adapter_.workspaceEntry, adapter_.passes[pIdx].workspaceGates,
                                            ls.anchor, ls.mPrev, ls.wsSHat, ls.wsConcat, ls.lowRank, ls.deltaF32,
                                            h.streams, rows, HC, H);
  }
  if (schedule_.usesCoreAdapter(appIndex)) {
    const uint32_t pIdx = schedule_.pass(appIndex) - 1;
    const uint32_t ci = schedule_.coreIndex(appIndex);
    ops::LoopedQwenOps::addHcCrossPassMixer(step.graph, adapter_.mixers[ci], adapter_.passes[pIdx].mixerGates[ci],
                                            h.streams, ls.mPrev, ls.normBuf, ls.lowRank, ls.deltaF32, ls.mixed, rows,
                                            HC, H);
    copyF32Rows(step.graph, ls.mixed, h.streams, rows, W);
  }

  const auto f32Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<float>(buffer, begin, count, width);
  };
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<uint16_t>(buffer, begin, count, width);
  };

  const Qwen4ExpLayerWeights &layer = weights_.layers[phys];
  if (layer.ple && schedule_.isPrelude(appIndex)) {
    const Qwen4PleWeights &ple = *layer.ple;
    const ops::NgramShape ps = ngramShape(geometry_);
    const ops::Linear &linear = this->linear(step);
    addPleGather(step.graph, h, rows * geometry_.pleHeads());
    linear.addProjection(step.graph, h.pleRows, ple.key, h.gate, rows, b.linearScratch);
    linear.addProjection(step.graph, h.pleRows, ple.value, h.pleValue, rows, b.linearScratch);
    ops::NgramEmbedding::addGate(step.graph, h.gate, h.pleValue, h.streams, ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated, h.pleConvolution, ps, rows);
    std::vector<metal::MetalBuffer> historyIn, historyOut;
    ops::LayoutRows layoutRows;
    metal::MetalBuffer tree;
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      historyIn.push_back(sequence.auxiliaryIn);
      if (!step.decode) historyOut.push_back(sequence.auxiliaryOut);
    }
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      layoutRows = {d->step.lanes, d->step.rows, d->step.laneCap};
      tree = d->tree;
    } else {
      layoutRows = promptRows(step.sequences, rows);
    }
    ops::NgramEmbedding::addConvolution(step.graph, u16Rows(h.pleConvolution, 0, rows, ps.width()), historyIn,
                                        historyOut, ple.convolution, f32Rows(h.pleGated, 0, rows, ps.width()),
                                        f32Rows(h.streams, 0, rows, ps.width()), ps, b.laneRows, layoutRows, tree);
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        addCaptureHistory(step.graph, h, sequence.rowBegin, sequence.auxiliaryIn, capture);
  }

  const LoopedQwen4ExpLayerLora *lora = loraForApplication(appIndex);
  std::visit(
      [&](const auto &mixer) {
        const ops::PreparedInput input = addMix(step, layer.mixerHyper, b.normalized, &mixer.inputProjection);
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>) {
          if (lora && lora->hasGdnLora())
            addAdaptedGdnMixer(step, mixer, *lora, input, {h.branch, {}});
          else
            addPrefillMixer(step, mixer, input, {h.branch, {}});
        } else {
          const auto blocks = step.decode ? addDecodeQsa(step, *layer.indexer) : addPrefillQsa(step, *layer.indexer);
          if (lora && lora->hasAttnLora())
            addAdaptedQsaMixer(step, mixer, *lora, input, {h.branch, {}}, blocks);
          else
            addPrefillMixer(step, mixer, input, {h.branch, {}}, blocks);
        }
      },
      layer.mixer);

  ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_), rows);
  addMix(step, layer.ffnHyper, b.normalized);

  std::function<void(const metal::MetalBuffer &)> routerLora;
  if (lora && lora->hasMoeRouterLora()) {
    const uint32_t routerWidth = step.moe->shape().routerWidth();
    routerLora = [&](const metal::MetalBuffer &scores) {
      ops::LoopedQwenOps::addLoraSliceF32(step.graph, lora->moeGate, b.normalized, ls.lowRank, scores, rows,
                                          routerWidth, 0);
    };
  }
  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe, routerLora);
  if (lora && lora->hasSharedExpertLora()) {
    const ops::MoeShape ms = step.moe->shape();
    ops::LoopedQwenOps::addExtractSharedGate(step.graph, step.ffn.scratch.routingWeights, ls.sharedGate, rows,
                                             ms.routesPerToken(), ms.expertsPerToken);
  }
}

const ops::BlockMoeWeights *LoopedQwen4ExpTarget::moe(uint32_t appIndex) const {
  return &weights_.layers[schedule_.weightLayer(appIndex)].ffn;
}

void LoopedQwen4ExpTarget::addPrefillExperts(LoopedPrefillStep &step, uint32_t appIndex) const {
  const Qwen4Scratch &h = step.scratch;
  const LoopedQwen4ExpStepScratch &ls = *step.loopScratch;
  const uint32_t phys = schedule_.weightLayer(appIndex);
  const uint32_t W = geometry_.streamWidth();

  ops::MoE::addRouted(step.graph, step.ffn, weights_.layers[phys].ffn, *step.moe);
  if (const LoopedQwen4ExpLayerLora *lora = loraForApplication(appIndex); lora && lora->hasSharedExpertLora()) {
    addAdaptedSharedExpert(step, phys, *lora);
  }
  ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_), step.rows);

  if (schedule_.savesAnchor(appIndex)) copyF32Rows(step.graph, h.streams, ls.anchor, step.rows, W);
  if (schedule_.savesMPrev(appIndex)) copyF32Rows(step.graph, h.streams, ls.mPrev, step.rows, W);
  if (schedule_.savesCdRef(appIndex)) copyF32Rows(step.graph, h.streams, ls.mRef, step.rows, W);
  if (schedule_.runsLoopCd(appIndex)) {
    ops::LoopedQwenOps::addHcLoopCdHidden(step.graph, h.streams, ls.mRef, h.streams, step.rows, W,
                                          schedule_.config.loopCdOmega, schedule_.config.loopCdRmsMatch);
  }

  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(appIndex))
      addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, appIndex, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    addStreamCapture(step.graph, geometry_, slot, rowsOf<float>(h.streams, source, rows, W), step.buffers.captured,
                     destination, rows);
  });
}

metal::MetalBuffer LoopedQwen4ExpTarget::addPrefillEnd(LoopedPrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::Projection *head = step.rows <= ops::kMaximumDecodeTileRows ? &vocabularyProjection() : nullptr;
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch,
            addMix(step, weights_.finalHyper, d->finalHidden, head));
    return d->finalHidden;
  }
  addMix(step, weights_.finalHyper, step.buffers.hidden[1]);
  return step.buffers.hidden[1];
}

std::vector<ops::AttentionBlocks> LoopedQwen4ExpTarget::addPrefillQsa(LoopedPrefillStep &step,
                                                                      const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  const auto qsaRows = [&](const QwenTargetPrefillSequence &sequence) {
    return ops::IndexerSequence{sequence.rows,
                                static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                sequence.indexTable,
                                step.indexOffsets[layer],
                                topBlocks,
                                h.maskWords,
                                h.scoreStride};
  };
  addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows);
  ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs),
                                rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth),
                                rowsOf<uint16_t>(h.qsaKeys, 0, step.rows, keyWidth), b.laneRows,
                                promptRows(step.sequences, step.rows));
  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  uint32_t lists = 0;
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const metal::MetalBuffer keys = u16Rows(h.qsaKeys, sequence, keyWidth);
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
    ops::BlockIndexer::addSelect(step.graph, u16Rows(h.qsaQueries, sequence, queryWidth), h.qsaScores, h.scoreRows,
                                 rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin, sequence.rows, h.maskWords), rows);
    blocks[index] = {h.qsaLists, h.qsaListCounts, h.listStride, lists};
    sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists});
    lists += step.attention->sequences()[index].tiles();
  }
  if (!sparseRows.empty())
    ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, sparseRows, {b.laneRows, step.rows},
                                       {h.qsaLists, h.qsaListCounts, h.listStride, 0});
  return blocks;
}

void LoopedQwen4ExpTarget::addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                                             metal::MetalBuffer auxiliaryIn,
                                             const QwenTargetStateCapture &capture) const {
  const ops::NgramShape ps = ngramShape(geometry_);
  ops::NgramEmbedding::addHistory(graph, rowsOf<uint16_t>(scratch.pleConvolution, rowBegin, capture.row, ps.width()),
                                  std::move(auxiliaryIn), capture.auxiliary, ps, capture.row);
}

void LoopedQwen4ExpTarget::addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                            metal::MetalBuffer captured) const {
  addCaptureHistory(graph, steps_.prefillScratch(0), 0, std::move(auxiliaryIn), {.row = 1, .auxiliary = captured});
}

void LoopedQwen4ExpTarget::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                             std::span<const uint32_t> path) {
  steps_.prepareVerifyLane(lane, position, request, path);
}

void LoopedQwen4ExpTarget::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  steps_.addVerifyInput(graph, input);
}

std::vector<ops::AttentionBlocks> LoopedQwen4ExpTarget::addDecodeQsa(LoopedPrefillStep &step,
                                                                     const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
  addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows);
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> indexTables;
  bool sparse = false;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = step.chunks[lane].committed_tokens;
    indexTables[lane] = step.sequences[lane].indexTable;
    sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane], laneCap, topBlocks);
  }
  const ops::IndexerTreeRows tree{b.laneRows,
                                  d.tree,
                                  step.rows,
                                  laneCap,
                                  std::span(firstPositions).first(lanes),
                                  {std::span(indexTables).first(lanes), step.indexOffsets[layer]},
                                  topBlocks,
                                  h.maskWords,
                                  h.scoreStride};
  const metal::MetalBuffer queries = rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth);
  const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.qsaBlockKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> pending;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    pending[lane] = steps_.qsaPending(step.sequences[lane].auxiliaryIn, layer);
  ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs), queries, keys,
                                b.laneRows, {lanes, step.rows, laneCap});
  ops::BlockIndexer::addTreePool(step.graph,
                                 {step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
                                  step.laneBlocks.laneRecords, keys, std::span(pending).first(lanes)},
                                 blockKeys, indexer.keyNorm, b.ropeInverseFrequencies,
                                 geometry_.ropeScaling.attentionFactor(), tree);
  if (!sparse) return std::vector<ops::AttentionBlocks>(lanes, {h.qsaLists, h.qsaListCounts, 0, 0});
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.qsaRowMasks, 0, step.rows, 1);
  const ops::AttentionBlocks lists{h.qsaLists, h.qsaListCounts, h.listStride, 0, {}, {}, rowMasks};
  ops::BlockIndexer::addTreeSelect(step.graph, queries, blockKeys, h.qsaScores,
                                   rowsOf<uint32_t>(h.qsaMask, 0, step.rows, h.maskWords), rowMasks, tree);
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].tiles();
  }
  ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

void LoopedQwen4ExpTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                        metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void LoopedQwen4ExpTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                          const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  const ops::NgramShape shape = ngramShape(geometry_);
  const ops::LayoutRows rows{lanes, step.rows, step.laneCap};
  const Qwen4Scratch scratch = steps_.verifyScratch(rows.rows);
  ops::NgramEmbedding::addCommit(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, rows.rows, shape.width()),
                                 std::span(buffers.auxiliaryIn).first(lanes),
                                 std::span(buffers.auxiliaryOut).first(lanes), buffers.retainedRows, shape,
                                 buffers.laneRows, rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> in, out;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    in[lane] = steps_.qsaPending(buffers.auxiliaryIn[lane], 0, layers);
    out[lane] = steps_.qsaPending(buffers.auxiliaryOut[lane], 0, layers);
  }
  const auto positions = steps_.verifyPositions(lanes);
  ops::BlockIndexer::addCommit(graph, {scratch.qsaKeys, scratch.qsaBlockKeys, layers, scratch.keyLayerRows,
                                       buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                                       std::span(in).first(lanes), std::span(out).first(lanes),
                                       std::span(buffers.indexTables).first(lanes), buffers.indexLayerBytes});
}

void LoopedQwen4ExpTarget::addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const {
  if (!weights_.streamedTable) {
    ops::Embedding::add(graph, scratch.pleIndices, weights_.pleTable, scratch.pleRows, count);
    return;
  }
  const ops::EmbeddingWeights staged{count, geometry_.pleHeadDimension,
                                     ops::StoredRows(scratch.pleStaging, weights_.pleFormat)};
  ops::Embedding::add(graph, scratch.pleSlots, staged, scratch.pleRows, count);
}

} // namespace splash::model
