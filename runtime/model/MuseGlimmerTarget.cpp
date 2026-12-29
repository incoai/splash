#include "model/MuseGlimmerTarget.hpp"

#include "ops/AneFfn.hpp"
#include "ops/Normalization.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {

MuseGlimmerTarget::MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  static_assert(MuseGlimmerLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  requireDraftRows(DraftReads::LayerOutputs, false);
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) {
    planAttention(step);
    if (steps.size() == 1) step.nextScratchEnd = layers.end;
    if (layers.first) step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), in place on the fp32 stream in buffers.hidden[0].
// Each post norm also writes the next sublayer's norm; the chunks of a group share scratch, so that norm is plain.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const MuseGlimmerLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}});
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const auto normLayout = [&](const ops::Projection &p, uint32_t rows) {
    if (width <= SPLASH_STAGED_RESIDUAL_NORM_WIDTH)
      if (const ops::LinearInput m = linear.matrixInt8Input(p, rows); m != ops::LinearInput::Plain) return m;
    return linear.plan(p, rows).input();
  };
  const ops::SwiGluProjections ffn = layer.ffn.projections();
  ops::LinearInput ffnLayout = denseFfnInput(step, ffn);
  if (!step.splitsFfn() && width <= SPLASH_STAGED_RESIDUAL_NORM_WIDTH)
    if (const ops::LinearInput m = linear.swiGluMatrixInt8Input(ffn, step.outputRows(), step.rows);
        m != ops::LinearInput::Plain)
      ffnLayout = m;
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, ffnLayout);
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  if (index + 1 < geometry_.layers)
    ffnPostNorm.next = ops::NextNorm{
        weights_.layers[index + 1].inputNorm, b.normalized, b.linearScratch,
        step.decode || index + 1 < step.nextScratchEnd
            ? normLayout(weights_.layers[index + 1].mixer.inputProjection, step.rows)
            : ops::LinearInput::Plain};
  else if (step.decode)
    ffnPostNorm.next = ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                                     normLayout(vocabularyProjection(), step.rows)};
  step.normalized = addPrefillPostNormedFfn(step, index, ffn, ffnInput, output, ffnPostNorm);
}

void MuseGlimmerTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
}

// A decode step's last layer wrote its final norm with its FFN's post norm.
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm,
            d->ranks);
  }
  return step.buffers.hidden[0];
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

} // namespace splash::model
