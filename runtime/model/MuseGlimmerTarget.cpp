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
  // Every layer attends, through the shared attention.
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  // Its layers' outputs, which their loop captures, and its stored token
  // rows (addDraftEmbedding).
  requireDraftRows(false, false);
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) {
    planAttention(step);
    // A command that begins past the first layer, which the Neural Engine's
    // split never runs, reads the input norm the command before it left in
    // the chunk's normalized rows (addPrefillLayer).
    if (layers.first) step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch, bool splitFree) const {
  addNormalizedHead(graph, splitFree ? operators_.scoreLinear() : operators_.linear(), weights_.finalNorm,
                    std::move(hidden), std::move(finalHidden), std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), on the fp32
// stream in buffers.hidden[0], in place: through the shared post-normed dense
// FFN (addPrefillPostNormedFfn), split with the Neural Engine where the step
// is. The attention's output projection and the FFN's down projection write
// their bf16 rows into buffers.attentionOutput without a residual epilogue,
// and each post norm adds their norm to the stream, in one dispatch with the
// norm the next sublayer reads of it (Normalization::addRmsResidualRms): the
// FFN's, and the next layer's input norm, or a decode step's final norm, where
// the FFN's post norm runs on the GPU, so that a layer's bits do not depend on
// where its command ends. A prompt chunk hands the next layer's input norm on
// as plain rows in its own buffers.normalized, which outlive the other
// chunks' layers between (the scratch of the consumer's tables does not: the
// chunks of a group share it), and the input projection prepares its table;
// a decode step, one alone, hands on its table. A prompt chunk's last
// layer outputs the rows the runtime reads alone (planOutputRows), read row i
// as row i: its input norm and its q/k projection, which stores every row's
// key and value, run on every row; the read rows of the stream are gathered
// into buffers.hidden[1] (addReadResidual), which the layer's output work
// adds to and addPrefillExperts places back.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const MuseGlimmerLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = *step.linear;
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm: the attention's
  // output, then the FFN's down projection's, in the attention output rows.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}});
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, denseFfnInput(step, layer.ffn()));
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  if (index + 1 < geometry_.layers)
    ffnPostNorm.next = ops::NextNorm{
        weights_.layers[index + 1].inputNorm, b.normalized, b.linearScratch,
        step.decode ? linear.plan(weights_.layers[index + 1].mixer.inputProjection, step.rows).input()
                    : ops::LinearInput::Plain};
  else if (step.decode)
    ffnPostNorm.next = ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                                     linear.headInput(vocabularyProjection(), step.rows)};
  step.normalized = addPrefillPostNormedFfn(step, index, layer.ffn(), ffnInput, output, ffnPostNorm);
}

void MuseGlimmerTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
}

// A decode step's last layer wrote its final norm with its FFN's post norm
// (decode runs on the GPU alone).
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm);
  }
  return step.buffers.hidden[0];
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

} // namespace splash::model
