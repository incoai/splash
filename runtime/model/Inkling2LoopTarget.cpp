#include "model/Inkling2LoopTarget.hpp"

#include "model/Inkling2Loop.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockResidualMix.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/MessageGate.hpp"
#include "ops/Normalization.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

ops::MessageGateWeights gateWeights(const Inkling2LoopGateWeights &gate) {
  const auto segment = [](const ops::Projection &projection) -> const ops::QuantizedSegment & {
    const auto &segments = projection.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("Inkling-2-Mini's message gates are single float segments");
    return segments.front();
  };
  return {segment(gate.down), segment(gate.forget), segment(gate.gain)};
}

} // namespace

Inkling2LoopTarget::Inkling2LoopTarget(const Inkling2LoopWeights &weights, const QwenTargetGeometry &geometry,
                                       metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                       uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights), schedule_(weights.layout.schedule()),
      steps_(geometry_, schedule_, backend, prefillChunks) {
  static_assert(!Inkling2LoopLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(schedule_.applications(), schedule_.applications());
  if (weights_.layers.size() != schedule_.weightLayers || !ops::RelativeAttention::stores(geometry_.kvLayout))
    throw std::invalid_argument("Inkling-2-Mini weights do not match its loop and attention");
  // The draft was trained on the rows passed into its applications and its normed token rows.
  requireDraftRows(true, true);
  // Messages mix the pass before's block states and its output, the last of the previous planes.
  static_assert(MESSAGE_GATE_MESSAGE_STATES == 2);
  if (schedule_.previousPlanes() != MESSAGE_GATE_MESSAGE_STATES)
    throw std::invalid_argument("Inkling-2-Mini's messages are of two states of the pass before");
  // Checked here rather than by a step's first call.
  for (size_t index = 0; index < weights_.layers.size(); ++index) {
    const Inkling2LoopLayerWeights &layer = weights_.layers[index];
    if (!layer.messages) continue;
    const auto &stored = layer.messages->gates;
    const std::array<ops::MessageGateWeights, 4> gates{gateWeights(stored[0]), gateWeights(stored[1]),
                                                       gateWeights(stored[2]), gateWeights(stored[3])};
    try {
      for (const Inkling2LoopGateCall &call : kInkling2LoopGateCalls)
        ops::MessageGate::requireWeights(std::span(gates).subspan(call.first, call.end - call.first),
                                         geometry_.hiddenSize);
    } catch (const std::invalid_argument &error) {
      throw std::invalid_argument("Inkling-2-Mini layer " + std::to_string(index) + ": " + error.what());
    }
  }
  for (const Inkling2LoopLayerWeights &layer : weights_.layers) keyValues_.push_back(keyValueProjection(layer));
  if (weights_.fv51) {
    const uint32_t maxRows = std::max(geometry_.stepStorageRows(), ExecutionLimits::prefillTokenBudget);
    fv51Scratch_ = ops::Fv51Scratch::allocate(backend, maxRows);
  }
  steps_.writeConstants(weights_);
}

QwenTargetScratchBytes Inkling2LoopTarget::allocatedScratchBytes() const noexcept {
  QwenTargetScratchBytes bytes = steps_.allocatedBytes();
  bytes.prefill += fv51Scratch_.allocatedBytes();
  return bytes;
}

std::vector<metal::MetalBuffer> Inkling2LoopTarget::scratchBuffers() const {
  std::vector<metal::MetalBuffer> out = steps_.buffers();
  for (metal::MetalBuffer &buf : fv51Scratch_.buffers()) out.push_back(std::move(buf));
  return out;
}

void Inkling2LoopTarget::writeScratchConstants() { steps_.writeConstants(weights_); }

std::vector<metal::MetalBuffer> Inkling2LoopTarget::addPrefill(metal::CommandGraph &graph,
                                                               std::span<const QwenTargetPrefillChunk> chunks,
                                                               const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                               QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    step.scratch = step.decode ? steps_.verifyScratch() : steps_.prefillScratch(index);
    planRelativeAttention(step);
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void Inkling2LoopTarget::planRelativeAttention(PrefillStep &step) const {
  const ops::AttentionWorkspace workspace{step.buffers.attentionPartials.sizeBytes(),
                                          step.buffers.attentionStatistics.sizeBytes()};
  const ops::Linear &linear = this->linear(step);
  const auto plan = [&](ops::RelativeAttentionVariant variant) {
    return ops::RelativeAttention::plan(step.attentionSequences(), geometry_.kvLayout,
                                        operators_.calibration().attention, linear.int8Activations(), workspace,
                                        variant, step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill);
  };
  step.fullAttention.emplace(plan(weights_.layout.fullAttention()));
  step.slidingAttention.emplace(plan(weights_.layout.slidingAttention()));
}

metal::MetalBuffer Inkling2LoopTarget::rows(const PrefillStep &step, Inkling2LoopRows where) const {
  const Inkling2LoopScratch &s = step.scratch;
  switch (where.kind) {
  case Inkling2LoopRowsKind::Hidden:
    return step.buffers.hidden[where.index];
  case Inkling2LoopRowsKind::Stack:
    return rowsOf<uint16_t>(s.stack, where.index * s.planeRows, s.planeRows, geometry_.hiddenSize);
  case Inkling2LoopRowsKind::Previous:
    return rowsOf<uint16_t>(s.previous, where.index * s.planeRows, s.planeRows, geometry_.hiddenSize);
  }
  throw std::logic_error("unknown Inkling-2-Mini rows");
}

// An image's rows take its tower's embeddings as they are, not normed (modeling_inkling2.py Inkling2Model).
void Inkling2LoopTarget::addPrefillBegin(PrefillStep &step) const {
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer input = rows(step, schedule_.input(0));
  ops::Normalization::addRms(step.graph, step.buffers.hidden[0], weights_.embeddingNorm, input, width, step.rows);
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    for (const QwenTargetImageRows &image : sequence.imageRows)
      ops::RowCopy::add(step.graph, step.buffers.hidden[0], {image.begin, width, 0}, input, {image.begin, width, 0},
                        image.rows, width);
}

const ops::BlockMoeWeights *Inkling2LoopTarget::moe(uint32_t application) const {
  return &weights_.layers[schedule_.weightLayer(application)].ffn;
}

// The planes are contiguous, so each state is one copy of the step's rows.
void Inkling2LoopTarget::addRestart(const PrefillStep &step) const {
  const uint32_t width = geometry_.hiddenSize;
  for (uint32_t plane = 0; plane + 1 < schedule_.previousPlanes(); ++plane)
    ops::RowCopy::add(step.graph, rows(step, {Inkling2LoopRowsKind::Stack, schedule_.firstPassPlane() + plane}),
                      {0, width, 0}, rows(step, {Inkling2LoopRowsKind::Previous, plane}), {0, width, 0}, step.rows,
                      width);
}

// The layer forward of modeling_inkling2_loop.py; at a block boundary the residual is the attention's output alone.
void Inkling2LoopTarget::addPrefillLayer(PrefillStep &step, uint32_t application) const {
  const Inkling2LoopLayerWeights &layer = weights_.layers[schedule_.weightLayer(application)];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Inkling2LoopScratch &s = step.scratch;
  const uint32_t hidden = geometry_.hiddenSize;
  if (schedule_.restarts(application)) addRestart(step);
  const metal::MetalBuffer input = rows(step, schedule_.input(application));
  // Drafts read the rows passed into an application, not the mixes its norms read of them.
  addDraftCapture(step, application, input);
  addAttention(step, application, addMixerInputs(step, application, input));
  const ops::ShortConvBuffers convolution{.input = b.attentionOutput,
                                          .taps = layer.mixer.outputConvolution,
                                          .residual = schedule_.boundary(application) ? metal::MetalBuffer{} : input,
                                          .output = s.residual};
  std::optional<ops::ShortConvVerify> convolved;
  // A decode step's mix runs the convolution itself.
  if (step.decode)
    convolved = stepConvolution(step, application, Inkling2LoopConvolution::Mixer, convolution);
  else
    addPromptConvolution(step, application, Inkling2LoopConvolution::Mixer, convolution, ops::ShortConvOutput::Sum);
  const ops::BlockResidualStates states{.stack = s.stack,
                                        .planeRows = s.planeRows,
                                        .current = s.residual,
                                        .currentFloat = true,
                                        .convolution = convolved ? &*convolved : nullptr};
  const ops::BlockResidualShape shape{.hidden = hidden, .stack = schedule_.ffnStates(application), .queries = 1};
  if (schedule_.gated(application)) {
    ops::BlockResidualMix::addMix(step.graph, states, layer.ffnQuery, s.mixed, s.gateRows, shape, step.rows);
    const Gate gate{.message = 3, .input = 0, .norm = layer.ffnNorm, .output = b.normalized};
    addGates(step, application, 1, std::span(&gate, 1));
  } else {
    ops::BlockResidualMix::addMixNorm(step.graph, states, layer.ffnQuery, std::span(&layer.ffnNorm, 1),
                                      std::span(&b.normalized, 1), shape, step.rows);
  }
  // No residual: its convolution reads the MoE's weighted sum alone.
  step.ffn.input = b.normalized;
  step.ffn.output = b.attentionOutput;
  step.ffn.scratch = b.moe;
}

// Layer 0 reads its input itself, a sliding layer one mix, a full layer three; later passes gate each by its message.
std::array<metal::MetalBuffer, 3> Inkling2LoopTarget::addMixerInputs(PrefillStep &step, uint32_t application,
                                                                    metal::MetalBuffer input) const {
  const uint32_t weightLayer = schedule_.weightLayer(application);
  const Inkling2LoopLayerWeights &layer = weights_.layers[weightLayer];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Inkling2LoopScratch &s = step.scratch;
  const uint32_t hidden = geometry_.hiddenSize, queries = weights_.layout.mixerQueries(weightLayer);
  const bool full = schedule_.full(application);
  const std::array<ops::NormWeights, 3> norms = std::visit(
      [](const auto &inputs) -> std::array<ops::NormWeights, 3> {
        if constexpr (std::is_same_v<std::decay_t<decltype(inputs)>, Inkling2LoopFullInputs>)
          return {inputs.queryNorm, inputs.keyNorm, inputs.valueNorm};
        else
          return {inputs.norm, inputs.norm, inputs.norm};
      },
      layer.inputs);
  const std::array<metal::MetalBuffer, 3> separate{b.normalized, s.keyInput, s.valueInput};
  const std::array<metal::MetalBuffer, 3> shared{b.normalized, b.normalized, b.normalized};
  const ops::BlockResidualStates states{.stack = s.stack, .planeRows = s.planeRows, .current = input};
  const ops::BlockResidualShape shape{.hidden = hidden, .stack = schedule_.mixerStates(application),
                                      .queries = queries};
  if (schedule_.gated(application)) {
    // The pass before's output is the last of the previous planes.
    const ops::BlockResidualMessages messages{
        .states = s.previous, .planeRows = s.planeRows, .queries = layer.messages->queries};
    ops::BlockResidualMix::addMix(step.graph, states, layer.mixerQueries, s.mixed, s.gateRows, shape, step.rows,
                                  &messages);
    std::array<Gate, 3> gates;
    for (uint32_t index = 0; index < 3; ++index)
      gates[index] = {.message = index, .input = full ? index : 0, .norm = norms[index], .output = separate[index]};
    addGates(step, application, queries, gates);
    return separate;
  }
  if (!queries) {
    ops::Normalization::addRms(step.graph, input, norms[0], b.normalized, hidden, step.rows);
    return shared;
  }
  ops::BlockResidualMix::addMixNorm(step.graph, states, layer.mixerQueries, std::span(norms).first(queries),
                                    std::span(separate).first(queries), shape, step.rows);
  return full ? separate : shared;
}

void Inkling2LoopTarget::addGates(const PrefillStep &step, uint32_t application, uint32_t queries,
                                  std::span<const Gate> gates) const {
  const Inkling2LoopMessageWeights &messages = *weights_.layers[schedule_.weightLayer(application)].messages;
  const Inkling2LoopScratch &s = step.scratch;
  std::array<ops::MessageGateInput, ops::MessageGate::kMaximumGates> inputs;
  if (gates.size() > inputs.size()) throw std::logic_error("more Inkling-2-Mini gates than a call takes");
  for (size_t index = 0; index < gates.size(); ++index) {
    const Gate &gate = gates[index];
    inputs[index] = {.weights = gateWeights(messages.gates[gate.message]),
                     .norm = gate.norm,
                     .input = gate.input,
                     .message = gate.message,
                     .output = gate.output};
  }
  const ops::MessageGateBuffers buffers{.x = s.mixed,
                                        .inputs = queries,
                                        .states = s.previous,
                                        .planeRows = s.planeRows,
                                        .rows = s.gateRows,
                                        .sums = s.gateSums,
                                        .gated = s.gatedRows,
                                        .squares = s.gateSquares,
                                        .counters = s.gateCounters};
  const auto count = static_cast<uint32_t>(gates.size());
  // At one row, fv51_msg_gate_{down,apply} runs vectorized bfloat4 matvecs
  // instead of 8x8 MMA tiles, saving ~0.5 ms per 48-application decode step on
  // M5 Max; multi-row steps keep Splash's hardware 8x8 MMA path.
  if (weights_.fv51 && step.rows == 1) {
    ops::Fv51::addMessageGates(step.graph, buffers, std::span(inputs).first(count), geometry_.hiddenSize);
    return;
  }
  ops::MessageGate::add(step.graph, buffers, std::span(inputs).first(count), geometry_.hiddenSize, step.rows,
                        operators_.messageGate(inputs[0].weights.down.formatId, count, step.rows));
}

// A decode step projects one row's keys and values side by side (keyValueProjection), each the bits of its own.
void Inkling2LoopTarget::addAttention(PrefillStep &step, uint32_t application,
                                      const std::array<metal::MetalBuffer, 3> &inputs) const {
  const uint32_t weightLayer = schedule_.weightLayer(application);
  const Inkling2LoopAttentionWeights &mixer = weights_.layers[weightLayer].mixer;
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Inkling2LoopScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const bool full = schedule_.full(application);
  const uint32_t rows = step.rows, kvLayer = step.attentionLayer++, kvWidth = schedule_.kvWidth;
  if (weights_.fv51) {
    const ops::Fv51LayerWeights &fl = weights_.fv51->layers[weightLayer];
    ops::Fv51::addAttentionQkv(step.graph, fl, inputs, b.fullPacked, mixer.inputProjection.outputSize, s.keys, s.values,
                               fl.sinkSegment, rows, fv51Scratch_);
  } else {
    linear.addProjection(step.graph, inputs[0], mixer.inputProjection, b.fullPacked, rows, b.linearScratch);
  }
  ops::ShortConvBuffers keys{.input = s.keys, .taps = mixer.keyConvolution, .output = s.convolvedKeys};
  ops::ShortConvBuffers values{.input = s.values, .taps = mixer.valueConvolution, .output = s.convolvedValues};
  const std::optional<ops::Projection> &keyValues = keyValues_[weightLayer];
  // A prompt chunk's scratch holds no rows of the pair.
  if (!weights_.fv51) {
    if (step.decode && keyValues && inputs[1].sameView(inputs[2])) {
      linear.addProjection(step.graph, inputs[1], *keyValues, s.keyValues, rows, b.linearScratch);
      keys.input = values.input = s.keyValues;
      keys.inputStride = values.inputStride = 2 * kvWidth;
      values.inputColumn = kvWidth;
    } else {
      linear.addProjection(step.graph, inputs[1], mixer.key, s.keys, rows, b.linearScratch);
      linear.addProjection(step.graph, inputs[2], mixer.value, s.values, rows, b.linearScratch);
    }
  }
  const ops::ShortConvShape kv{.channels = kvWidth, .dynamicHeads = full ? geometry_.attentionKvHeads : 0};
  if (full) {
    const auto &taps = std::get<Inkling2LoopFullInputs>(weights_.layers[weightLayer].inputs);
    linear.addProjection(step.graph, inputs[1], taps.keyTaps, s.keyTaps, rows, b.linearScratch);
    linear.addProjection(step.graph, inputs[2], taps.valueTaps, s.valueTaps, rows, b.linearScratch);
    keys.dynamicTaps = s.keyTaps;
    values.dynamicTaps = s.valueTaps;
    // The taps projections' rows are whole tiles wide.
    keys.dynamicStride = values.dynamicStride = taps.keyTaps.outputSize;
  }
  ops::ShortConvolution::addConvolutionPair(
      step.graph, std::array<ops::ShortConvBuffers, 2>{keys, values}, kv,
      std::array<ops::ShortConvState, 2>{convolutionState(application, Inkling2LoopConvolution::Key),
                                         convolutionState(application, Inkling2LoopConvolution::Value)},
      step.auxiliary, b.laneRows, step.layoutRows(), convolutionCaptures(step),
      step.decode ? step.decode->tree : metal::MetalBuffer{}, step.decode ? s.tape : metal::MetalBuffer{});

  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::LaneTable &pageTables = step.pageTables[geometry_.kvLayout.blockPage(kvLayer)];
  const ops::AttentionRows attentionRows{b.laneRows, rows, step.decode ? step.decode->tree : metal::MetalBuffer{}};
  const ops::RelativeAttentionRows layerRows{b.fullPacked, s.convolvedKeys, s.convolvedValues};
  const ops::RelativeAttentionWeights weights{mixer.queryScale, mixer.relativeScale, steps_.bias(weightLayer)};
  const ops::AttentionOutputRows output{
      b.fullPacked, b.attentionHidden, ops::AttentionOutput::Every, b.linearScratch,
      weights_.fv51 ? ops::LinearInput::Plain : linear.plan(mixer.outputProjection, rows).input()};
  const ops::RelativeAttentionPlan &attention = full ? *step.fullAttention : *step.slidingAttention;
  const std::vector<ops::AttentionHistory> histories(sequences.size(), {step.kvLayers[kvLayer]});
  if (attention.storesApart())
    ops::RelativeAttention::addStore(step.graph, layerRows, step.kvLayers[kvLayer], pageTables, sequences,
                                     attentionRows, geometry_.kvLayout);
  const ops::PreparedInput gated = ops::RelativeAttention::addAttention(
      step.graph, attention, layerRows, weights,
      {b.attentionPartials, b.attentionStatistics, s.attentionCounters}, sequences, pageTables, histories,
      attentionRows, output);
  if (weights_.fv51) {
    ops::Fv51::addAttentionOutput(step.graph, weights_.fv51->layers[weightLayer], b.attentionHidden, b.attentionOutput,
                                  rows, fv51Scratch_);
  } else {
    const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, rows);
    linear.add(step.graph,
               {.input = b.attentionHidden, .output = b.attentionOutput, .scratch = b.linearScratch, .prepared = gated},
               mixer.outputProjection, outputPlan);
  }
}

std::vector<ops::ShortConvCapture> Inkling2LoopTarget::convolutionCaptures(const PrefillStep &step) {
  std::vector<ops::ShortConvCapture> captures;
  for (uint32_t index = 0; index < step.sequences.size(); ++index)
    for (const QwenTargetStateCapture &capture : step.sequences[index].stateCaptures)
      captures.push_back({index, capture.row, capture.auxiliary});
  return captures;
}

ops::ShortConvState Inkling2LoopTarget::convolutionState(uint32_t application,
                                                         Inkling2LoopConvolution convolution) const {
  return {.column = schedule_.convolutionColumn(application, convolution), .stride = schedule_.stateColumns()};
}

ops::ShortConvVerify Inkling2LoopTarget::stepConvolution(const PrefillStep &step, uint32_t application,
                                                         Inkling2LoopConvolution convolution,
                                                         const ops::ShortConvBuffers &buffers) const {
  return {.buffers = buffers,
          .shape = {.channels = geometry_.hiddenSize},
          .matrices = step.auxiliary,
          .state = convolutionState(application, convolution),
          .layout = step.buffers.laneRows,
          .rows = step.layoutRows(),
          .tree = step.decode->tree,
          .tape = step.scratch.tape};
}

// A sequence's state after its rows goes to its auxiliaryOut, one captured inside them to the capture's cell.
void Inkling2LoopTarget::addPromptConvolution(const PrefillStep &step, uint32_t application,
                                              Inkling2LoopConvolution convolution,
                                              const ops::ShortConvBuffers &buffers,
                                              ops::ShortConvOutput output) const {
  ops::ShortConvolution::addConvolution(step.graph, buffers, {.channels = geometry_.hiddenSize}, output,
                                        step.auxiliary, convolutionState(application, convolution),
                                        step.buffers.laneRows, step.layoutRows(), convolutionCaptures(step));
}

ops::ShortConvBuffers Inkling2LoopTarget::ffnConvolution(const PrefillStep &step, uint32_t application) const {
  return {.input = step.buffers.attentionOutput,
          .taps = weights_.layers[schedule_.weightLayer(application)].ffnConvolution,
          .residual = step.scratch.residual,
          .output = rows(step, schedule_.output(application))};
}

// A decode step's combine runs the convolution itself; a prompt's rows may outnumber a threadgroup's.
void Inkling2LoopTarget::addPrefillExperts(PrefillStep &step, uint32_t application) const {
  std::optional<ops::ShortConvVerify> combined;
  if (step.decode)
    combined = stepConvolution(step, application, Inkling2LoopConvolution::Ffn, ffnConvolution(step, application));
  if (weights_.fv51) {
    const ops::Fv51LayerWeights &fl = weights_.fv51->layers[schedule_.weightLayer(application)];
    ops::Fv51::addMoeRouting(step.graph, fl, step.ffn, *moe(application), step.rows, fv51Scratch_);
    ops::Fv51::addMoeExperts(step.graph, *weights_.fv51, fl, step.ffn, step.rows, fv51Scratch_);
    ops::MoE::addCombine(step.graph, step.ffn, *moe(application), *step.moe, combined ? &*combined : nullptr);
    return;
  }
  ops::MoE::addRouted(step.graph, step.ffn, *moe(application), *step.moe, combined ? &*combined : nullptr);
}

void Inkling2LoopTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t application) const {
  if (!step.decode)
    addPromptConvolution(step, application, Inkling2LoopConvolution::Ffn, ffnConvolution(step, application),
                         ops::ShortConvOutput::RoundedSum);
}

// Every row of a decode step, a prompt chunk's captured rows (forEachPrefillCapture).
metal::MetalBuffer Inkling2LoopTarget::addPrefillEnd(PrefillStep &step) const {
  const Inkling2LoopScratch &s = step.scratch;
  const metal::MetalBuffer output = step.decode ? step.decode->finalHidden : step.buffers.hidden[1];
  const metal::MetalBuffer last = rows(step, schedule_.output(schedule_.applications() - 1));
  ops::BlockResidualMix::addMixNorm(
      step.graph, {.stack = s.stack, .planeRows = s.planeRows, .current = last},
      weights_.outputQuery, std::span(&weights_.finalNorm, 1), std::span(&output, 1),
      {.hidden = geometry_.hiddenSize, .stack = schedule_.headStates(), .queries = 1}, step.rows);
  addDraftCapture(step, schedule_.applications(), output);
  if (const QwenTargetDecodeBuffers *d = step.decode)
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, {}, d->ranks);
  return output;
}

void Inkling2LoopTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                      metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void Inkling2LoopTarget::addEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                      metal::MetalBuffer hidden, uint32_t rows) const {
  if (weights_.fv51) {
    ops::Fv51::addEmbedding(graph, *weights_.fv51, std::move(tokens), std::move(hidden), rows);
    return;
  }
  QwenTarget::addEmbedding(graph, std::move(tokens), std::move(hidden), rows);
}

void Inkling2LoopTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                           metal::MetalBuffer hidden, uint32_t rows) const {
  addEmbedding(graph, std::move(tokens), hidden, rows);
  ops::Normalization::addRms(graph, hidden, weights_.embeddingNorm, hidden, geometry_.hiddenSize, rows);
}

void Inkling2LoopTarget::addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                                 metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                                 ops::PreparedInput prepared, const ops::HeadRanks &ranks) const {
  if (weights_.fv51) {
    ops::Fv51::addHead(graph, *weights_.fv51, std::move(input), logits, geometry_.vocabularySize, rows, fv51Scratch_);
    if (geometry_.finishesLogits()) {
      ops::LogitFinish::add(graph, std::move(logits), geometry_.vocabularySize, rows, geometry_.logitFinish(),
                            ranks.rows);
    }
    return;
  }
  QwenTarget::addHead(graph, linear, std::move(input), std::move(logits), rows, scratch, prepared, ranks);
}

void Inkling2LoopTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                        const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  ops::ShortConvolution::addCommit(graph, steps_.verifyScratch().tape, buffers.auxiliaryIn, buffers.auxiliaryOut,
                                   buffers.retainedRows, schedule_.stateColumns(), buffers.laneRows,
                                   {lanes, step.rows, step.laneCap});
}

void Inkling2LoopTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                      const ops::StepRows &step) const {
  QwenTarget::addStateFold(graph, buffers, rows, step);
  ops::ShortConvolution::addFold(graph, steps_.verifyScratch().tape, std::move(buffers.auxiliaryIn),
                                 std::move(buffers.foldAuxiliary), std::move(buffers.retainedRows),
                                 schedule_.stateColumns(), std::move(buffers.laneRows), step.rows, rows);
}

void Inkling2LoopTarget::addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                                         const ops::LaneTable &pageTables, std::span<const uint32_t> committed,
                                         uint32_t laneRows, const metal::MetalBuffer &paths) const {
  ops::RelativeAttention::addPathCommit(graph, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Inkling2LoopWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Inkling2LoopTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Inkling2LoopLayout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t) {
  return Inkling2LoopSteps::scratchBytes(geometry, layout.schedule(), prefillChunks);
}

ops::AttentionWorkspace qwenTargetAttentionWorkspace(const Inkling2LoopLayout &, const ops::ExecutionPlans &,
                                                     const QwenTargetGeometry &geometry, ops::StepKind step) {
  return step == ops::StepKind::Decode ? ops::RelativeAttention::stepWorkspace(geometry.kvLayout, geometry.lanes)
                                       : ops::RelativeAttention::sequenceWorkspace(geometry.kvLayout);
}

} // namespace splash::model
