#include "model/NemotronHTarget.hpp"

#include "ops/AneFfn.hpp"
#include "ops/Mamba2.hpp"
#include "ops/Normalization.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace splash::model {

NemotronHTarget::NemotronHTarget(const NemotronHWeights &weights, const QwenTargetGeometry &geometry,
                                 metal::MetalBackend &backend, const ops::ExecutionPlans &operators, uint32_t)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  requireLayers(weights_.layers.size(), weights_.layout.attentionLayerCount());
  requireSharedAttention();
  requireDraftRows(false, false);
  if (geometry_.stateLayout.format != ops::GdnStateFormat::Float32 || geometry_.stateLayout.cachedCodes)
    throw std::invalid_argument("Nemotron-H requires exact FP32 Mamba-2 state");
  if (weights_.mtp) mtp_.emplace(backend, weights_, geometry_, operators);
}

std::vector<metal::MetalBuffer> NemotronHTarget::addPrefill(metal::CommandGraph &graph,
                                                            std::span<const QwenTargetPrefillChunk> chunks,
                                                            const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                            QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) planAttention(step);
  std::vector<metal::MetalBuffer> hidden = addPrefillLayers(std::span(steps), *this, layers);
  // A prompt chunk's rows into the MTP head's state, with the last layer (the
  // rows are all computed: it is no attention layer, whose prompt's last row
  // alone may be, planOutputRows); a decode step's its commit adds.
  if (mtp_)
    for (size_t index = 0; index < hidden.size(); ++index)
      if (!chunks[index].decode) mtp_->addPrefill(graph, chunks[index], hidden[index]);
  return hidden;
}

void NemotronHTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                     const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  if (mtp_) mtp_->addCommit(graph, buffers, step);
}

void NemotronHTarget::addHeadDraft(metal::CommandGraph &graph, const QwenHeadDraftLane &lane) const {
  if (!headDraftDepth()) return QwenTarget::addHeadDraft(graph, lane);
  mtp_->addDraft(graph, lane);
}

QwenTargetScratchBytes NemotronHTarget::allocatedScratchBytes() const noexcept {
  return {.decode = mtp_ ? NemotronHMtpHead::scratchBytes(weights_.layout) : 0};
}

void NemotronHTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                   metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                   ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void NemotronHTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                   const ops::StepRows &) const {
  if (mtp_) mtp_->addStateCopy(graph, buffers.auxiliaryOut, buffers.foldAuxiliary);
  if (!geometry_.stateLayout.layers) return;
  ops::Mamba2::addFold(graph, buffers.state, buffers.gdnTape, buffers.fold, buffers.stepSlot, rows,
                       geometry_.stateLayout.layers, geometry_.stateLayout.strides(), geometry_.mamba2Shape());
}

void NemotronHTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const NemotronHLayerWeights &layer = weights_.layers[index];
  const metal::MetalBuffer input = step.buffers.hidden[index & 1];
  const metal::MetalBuffer output = step.buffers.hidden[(index & 1) ^ 1];
  std::visit(
      [&](const auto &mixer) {
        using T = std::decay_t<decltype(mixer)>;
        if constexpr (std::is_same_v<T, NemotronHMamba2Weights>) {
          addMamba2Layer(step, mixer, layer.norm, input, output);
        } else if constexpr (std::is_same_v<T, NemotronHMoeWeights>) {
          addMoeLayerRouting(step, mixer, layer.norm, input, output);
        } else {
          addAttentionLayer(step, mixer, layer.norm, input, output);
        }
      },
      layer.mixer);
}

void NemotronHTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  if (const ops::BlockMoeWeights *ffn = moe(index)) ops::MoE::addRouted(step.graph, step.ffn, *ffn, *step.moe);
  addDraftCapture(step, index, step.buffers.hidden[(index & 1) ^ 1]);
}

metal::MetalBuffer NemotronHTarget::addPrefillEnd(PrefillStep &step) const {
  const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
  if (const QwenTargetDecodeBuffers *d = step.decode)
    addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                      step.buffers.linearScratch);
  return hidden;
}

void NemotronHTarget::addMamba2Layer(PrefillStep &step, const NemotronHMamba2Weights &mixer,
                                     const ops::NormWeights &norm, const metal::MetalBuffer &input,
                                     const metal::MetalBuffer &output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const ops::Mamba2Shape shape = geometry_.mamba2Shape();
  const uint32_t layer = step.gdnLayer++;

  const ops::LinearPlan inPlan = linear.plan(mixer.inputProjection, step.rows);
  const ops::PreparedInput normalized = ops::Normalization::addRms(
      step.graph, input, norm, b.normalized, geometry_.hiddenSize, step.rows, b.linearScratch, inPlan.input(),
      geometry_.normEpsilon);
  linear.add(step.graph,
             {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch, .prepared = normalized},
             mixer.inputProjection, inPlan);

  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const uint32_t lanes = d->step.lanes;
    std::array<uint64_t, ExecutionLimits::maximumBatchWidth> pendingTape{}, stepTape{};
    std::array<uint32_t, ExecutionLimits::maximumBatchWidth> pendingPath{};
    for (uint32_t l = 0; l < lanes; ++l) {
      pendingTape[l] = d->gdnTapeLanes[l].pendingSlot;
      stepTape[l] = d->gdnTapeLanes[l].stepSlot;
      pendingPath[l] = d->gdnTapeLanes[l].pendingPath;
    }
    ops::Mamba2::addDecode(step.graph, b.gdnPacked, mixer.mamba, std::span(d->currentGdnStates).first(lanes),
                           std::span(d->nextGdnStates).first(lanes), d->gdnTape,
                           std::span(pendingTape).first(lanes), std::span(stepTape).first(lanes),
                           std::span(pendingPath).first(lanes), b.recurrent, b.laneRows, step.rows, layer,
                           geometry_.stateLayout.strides(), shape);
  } else {
    const uint32_t convDim = shape.convolutionDimension();
    const uint32_t recRows = shape.heads * shape.headDimension;
    const uint32_t recColsU16 = shape.stateDimension * 2; // FP32 state copied as 2x uint16
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      // Split prefill at mid-sequence state capture boundaries so each
      // capture receives the exact conv + recurrent state at its row.
      std::vector<const QwenTargetStateCapture *> sortedCaptures;
      sortedCaptures.reserve(sequence.stateCaptures.size());
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures) sortedCaptures.push_back(&capture);
      std::sort(sortedCaptures.begin(), sortedCaptures.end(),
                [](const QwenTargetStateCapture *a, const QwenTargetStateCapture *b) { return a->row < b->row; });

      uint32_t segStart = 0;
      metal::MetalBuffer convIn = sequence.convolutionIn[layer];
      metal::MetalBuffer recIn = sequence.recurrentIn[layer];
      const QwenTargetStateCapture *endCapture = nullptr;

      for (const QwenTargetStateCapture *capture : sortedCaptures) {
        if (capture->row == sequence.rows) {
          endCapture = capture;
          continue;
        }
        if (capture->row <= segStart || capture->row > sequence.rows)
          throw std::invalid_argument("invalid Nemotron-H prefill state capture row");
        ops::Mamba2::addPrefill(step.graph, b.gdnPacked, mixer.mamba,
                                {convIn, recIn, capture->convolution[layer], capture->recurrent[layer]}, b.recurrent,
                                sequence.rowBegin + segStart, capture->row - segStart, shape);
        convIn = capture->convolution[layer];
        recIn = capture->recurrent[layer];
        segStart = capture->row;
      }

      ops::Mamba2::addPrefill(step.graph, b.gdnPacked, mixer.mamba,
                              {convIn, recIn, sequence.convolutionOut[layer], sequence.recurrentOut[layer]},
                              b.recurrent, sequence.rowBegin + segStart, sequence.rows - segStart, shape);

      if (endCapture) {
        ops::RowCopy::add(step.graph, sequence.convolutionOut[layer], {0, convDim, 0},
                          endCapture->convolution[layer], {0, convDim, 0}, kGdnConvolutionTaps - 1, convDim);
        ops::RowCopy::add(step.graph, sequence.recurrentOut[layer], {0, recColsU16, 0},
                          endCapture->recurrent[layer], {0, recColsU16, 0}, recRows, recColsU16);
      }
      if (!sequence.endCodes.empty()) {
        ops::RowCopy::add(step.graph, sequence.recurrentOut[layer], {0, recColsU16, 0}, sequence.endCodes[layer],
                          {0, recColsU16, 0}, recRows, recColsU16);
      }
    }
  }

  ops::Mamba2::addGroupNorm(step.graph, b.recurrent, mixer.mamba.norm, b.gdnHidden, step.rows, geometry_.normEpsilon,
                            shape);
  const ops::LinearPlan outPlan = linear.plan(mixer.outputProjection, step.rows, ops::LinearEpilogue::Residual);
  linear.add(step.graph,
             {.input = b.gdnHidden, .output = output, .residual = input, .scratch = b.linearScratch},
             mixer.outputProjection, outPlan);
}

void NemotronHTarget::addMoeLayerRouting(PrefillStep &step, const NemotronHMoeWeights &moe,
                                         const ops::NormWeights &norm, const metal::MetalBuffer &input,
                                         const metal::MetalBuffer &output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  ops::Normalization::addRms(step.graph, input, norm, b.normalized, geometry_.hiddenSize, step.rows, {},
                             ops::LinearInput::Plain, geometry_.normEpsilon);

  // Dense ReLU^2 shared expert -> b.gdnOutput = input + sharedDown(relu2(sharedUp(normalized))).
  // b.gdnOutput is TargetPhase::Carried so it persists across prefill group chunks until MoE::addRouted.
  linear.add(step.graph, {.input = b.normalized, .output = b.denseIntermediate, .scratch = b.linearScratch},
             moe.sharedUp, linear.plan(moe.sharedUp, step.rows));
  ops::MoE::addReluSquared(step.graph, b.denseIntermediate, uint64_t{step.rows} * geometry_.intermediateSize);
  linear.add(step.graph,
             {.input = b.denseIntermediate, .output = b.gdnOutput, .residual = input, .scratch = b.linearScratch},
             moe.sharedDown, linear.plan(moe.sharedDown, step.rows, ops::LinearEpilogue::Residual));

  step.ffn = {.input = b.normalized, .residual = b.gdnOutput, .output = output, .scratch = b.moe};
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    step.ffn.lanes = d->step.lanes;
    step.ffn.laneRows = b.laneRows;
  }
  ops::MoE::addRouting(step.graph, step.ffn, moe.routed, *step.moe);
}

void NemotronHTarget::addAttentionLayer(PrefillStep &step, const QwenAttentionWeights &attn,
                                        const ops::NormWeights &norm, const metal::MetalBuffer &input,
                                        const metal::MetalBuffer &output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::PreparedInput normalized = ops::Normalization::addRms(
      step.graph, input, norm, b.normalized, geometry_.hiddenSize, step.rows, b.linearScratch,
      linear(step).plan(attn.inputProjection, step.rows).input(), geometry_.normEpsilon);
  addPrefillMixer(step, attn, normalized, {output, input});
}

QwenTargetScratchBytes qwenTargetScratchBytes(const NemotronHLayout &layout, const QwenTargetGeometry &, uint32_t,
                                              uint64_t) {
  return {.decode = layout.mtpDepth ? NemotronHMtpHead::scratchBytes(layout) : 0};
}

std::unique_ptr<QwenTarget> makeQwenTarget(const NemotronHWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<NemotronHTarget>(weights, geometry, backend, operators, prefillChunks);
}

} // namespace splash::model
