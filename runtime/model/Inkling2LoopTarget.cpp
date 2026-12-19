#include "model/Inkling2LoopTarget.hpp"

#include "model/Inkling2Loop.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockResidualMix.hpp"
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

// A message gate's projections, each one float segment (Inkling2Loop.cpp).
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
      steps_(geometry_, schedule_.shape, backend, prefillChunks) {
  static_assert(!Inkling2LoopLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  // A step runs an application a layer, each with its KV layer, and the
  // weights hold a layer per weight layer; the relative attention stores
  // the KV layout's pages.
  requireLayers(schedule_.applications(), schedule_.applications());
  if (weights_.layers.size() != schedule_.shape.weightLayers || !ops::RelativeAttention::stores(geometry_.kvLayout))
    throw std::invalid_argument("Inkling-2-Mini weights do not match its loop and attention");
  // Its draft's captures and rows are those its producer trained it on: the
  // rows passed into its applications and its normed token rows.
  requireDraftRows(true, true);
  // The messages that gate an application's inputs mix the pass before's
  // block states and then its output, the last of the previous planes: the
  // two states the gates' kernels take (MESSAGE_GATE_MESSAGE_STATES).
  static_assert(MESSAGE_GATE_MESSAGE_STATES == 2);
  for (uint32_t application = 0; application < schedule_.applications(); ++application)
    if (schedule_.gated(application) && schedule_.previousPlanes() != MESSAGE_GATE_MESSAGE_STATES)
      throw std::invalid_argument("Inkling-2-Mini's messages are of two states of the pass before");
  // A loop layer's calls of message gates (kInkling2LoopGateCalls), its q, k
  // and v gates and its FFN gate, take the gates' kernels (ops::MessageGate),
  // checked here rather than by a step's first call.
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
  steps_.writeConstants(weights_);
}

QwenTargetScratchBytes Inkling2LoopTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

std::vector<metal::MetalBuffer> Inkling2LoopTarget::scratchBuffers() const { return steps_.buffers(); }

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
  // The full layers' variant and the sliding layers', as its layout states
  // them (Inkling2LoopLayout::relativeAttention).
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

// The first application's input: the token embeddings' RMS norm. An image's
// rows take its tower's embeddings as they are, which the source scatters
// over the normed token embeddings (modeling_inkling2.py Inkling2Model).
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

// The planes are contiguous, so the pass before's block states are one copy
// of the step's rows of each plane.
void Inkling2LoopTarget::addRestart(const PrefillStep &step) const {
  const uint32_t width = geometry_.hiddenSize;
  for (uint32_t plane = 0; plane + 1 < schedule_.previousPlanes(); ++plane)
    ops::RowCopy::add(step.graph, rows(step, {Inkling2LoopRowsKind::Stack, schedule_.firstPassPlane() + plane}),
                      {0, width, 0}, rows(step, {Inkling2LoopRowsKind::Previous, plane}), {0, width, 0}, step.rows,
                      width);
}

// The source's layer forward (modeling_inkling2_loop.py
// Inkling2Loop*DecoderLayer): the mixer's inputs, its attention and the
// convolution of its output; at a block boundary the residual is that output
// alone (the layer's input is its stack plane already), otherwise the input
// plus it, in fp32; then the FFN's input, the mix of the stack, its own push
// included, and the residual, gated by its message in a later pass, through
// ffn_norm, and its routing. A decode step's mix runs the convolution itself,
// each row's threadgroup its row's (ops::BlockResidualStates::convolution),
// the same bits in one dispatch fewer an application; a prompt chunk's,
// which writes the states after its rows, stays a dispatch of its own.
void Inkling2LoopTarget::addPrefillLayer(PrefillStep &step, uint32_t application) const {
  const Inkling2LoopLayerWeights &layer = weights_.layers[schedule_.weightLayer(application)];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Inkling2LoopScratch &s = step.scratch;
  const uint32_t hidden = geometry_.hiddenSize;
  if (schedule_.restarts(application)) addRestart(step);
  const metal::MetalBuffer input = rows(step, schedule_.input(application));
  // Its drafts read the rows passed into an application, its block
  // residual's partial sum, not the mixes its norms read of them.
  addDraftCapture(step, application, input);
  addAttention(step, application, addMixerInputs(step, application, input));
  const ops::ShortConvBuffers convolution{.input = b.attentionOutput,
                                          .taps = layer.mixer.outputConvolution,
                                          .residual = schedule_.boundary(application) ? metal::MetalBuffer{} : input,
                                          .output = s.residual};
  const ops::ShortConvShape convolutionShape{.channels = hidden};
  std::optional<ops::ShortConvVerify> convolved;
  // A decode step's mix runs the convolution itself.
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    convolved.emplace(ops::ShortConvVerify{
        .buffers = convolution,
        .shape = convolutionShape,
        .matrices = step.auxiliary,
        .state = convolutionState(application, Inkling2LoopConvolution::Mixer),
        .layout = b.laneRows,
        .rows = step.layoutRows(),
        .tree = d->tree,
        .tape = s.tape});
  } else {
    addPromptConvolution(step, application, Inkling2LoopConvolution::Mixer, convolution, convolutionShape,
                         ops::ShortConvOutput::Sum);
  }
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
  // The MoE's weighted sum alone (added to zero rows), into the rows its
  // convolution reads after the layer's load, or a decode step's straight
  // into its convolution (addPrefillExperts).
  step.ffn.input = b.normalized;
  step.ffn.residual = s.zeros;
  step.ffn.output = b.attentionOutput;
  step.ffn.scratch = b.moe;
  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe);
}

// Layer 0 reads its input itself; a sliding layer one mix of it, which its
// one norm takes for its q, k and v inputs alike; a full layer three, each
// through its own norm. In a later pass each input is first gated by its
// message, the pass before's states mixed by the layer's message queries
// (Inkling2LoopTextModel.forward's message_input), the two mixes in one
// dispatch.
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
    // The messages mix the pass before's block states and then its output, the
    // last of the previous planes (checked at construction).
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
  ops::MessageGate::add(step.graph, buffers, std::span(inputs).first(count), geometry_.hiddenSize, step.rows,
                        operators_.messageGate(inputs[0].weights.down.formatId, count, step.rows));
}

// A full layer's key or value projection (or its key/value pair) of `input`
// and the taps projections of the same rows in one column-tile dispatch
// (Linear::addColumnFloats), each output the bits of its own dispatch,
// where it takes them: a step of one or two rows, the taps single float
// segments of one type and destination.
bool Inkling2LoopTarget::addTapped(PrefillStep &step, const metal::MetalBuffer &input,
                                   const ops::Projection &projection, const metal::MetalBuffer &output,
                                   std::span<const ops::Projection *const> taps,
                                   std::span<const metal::MetalBuffer> tapOutputs) const {
  const ops::Linear &linear = this->linear(step);
  std::array<ops::FloatProjection, 2> floats{};
  if (taps.empty() || taps.size() > floats.size() || taps.size() != tapOutputs.size()) return false;
  for (size_t i = 0; i < taps.size(); ++i) {
    const ops::Projection &p = *taps[i];
    const std::vector<ops::QuantizedSegment> &segments = p.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat() || p.rotation || p.lora ||
        p.destination != taps[0]->destination)
      return false;
    floats[i] = {&segments.front(), tapOutputs[i], p.outputSize, 0,
                 linear.floatPlan(step.rows, segments.front())};
  }
  return linear.addColumnFloats(step.graph, {.input = input, .output = output, .scratch = step.buffers.linearScratch},
                                projection, linear.plan(projection, step.rows), std::span(floats).first(taps.size()),
                                taps[0]->destination);
}

// Attends a prompt sequence's history through the command's reads of spilled
// K/V (QwenTarget::addPrefillMixer) and a decode lane's from its pages, which
// this target's dense layout never spills, by one kernel
// (ops::RelativeAttention::addAttention), after a dispatch that stores the rows'
// K/V where that kernel does not (RelativeAttentionPlan::storesApart). A decode
// step projects the keys and values of one row (a sliding layer's but where
// messages gate its inputs apart) side by side as one projection
// (keyValueProjection), each the bits of its own, in one dispatch from one
// prepared input on every tile but the staged tile of several row groups.
// The keys' and the values' convolutions share a dispatch
// (ops::ShortConvolution::addConvolutionPair), each the bits of its own.
void Inkling2LoopTarget::addAttention(PrefillStep &step, uint32_t application,
                                      const std::array<metal::MetalBuffer, 3> &inputs) const {
  const uint32_t weightLayer = schedule_.weightLayer(application);
  const Inkling2LoopAttentionWeights &mixer = weights_.layers[weightLayer].mixer;
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Inkling2LoopScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const bool full = schedule_.full(application);
  const uint32_t rows = step.rows, kvLayer = step.attentionLayer++, kvWidth = schedule_.shape.kvWidth;
  linear.addProjection(step.graph, inputs[0], mixer.inputProjection, b.fullPacked, rows, b.linearScratch);
  ops::ShortConvBuffers keys{.input = s.keys, .taps = mixer.keyConvolution, .output = s.convolvedKeys};
  ops::ShortConvBuffers values{.input = s.values, .taps = mixer.valueConvolution, .output = s.convolvedValues};
  const std::optional<ops::Projection> &keyValues = keyValues_[weightLayer];
  const Inkling2LoopFullInputs *taps =
      full ? &std::get<Inkling2LoopFullInputs>(weights_.layers[weightLayer].inputs) : nullptr;
  // Side by side on a decode step alone: it was measured on decode steps'
  // rows (fewer dispatches, and one table on the register tile), not on a
  // prompt chunk's, whose scratch holds no rows of the pair (keyValues). On
  // the column tile a full layer's taps projections run in the dispatch of
  // the projection that reads the same rows where it takes them (addTapped).
  bool keyTapped = false, valueTapped = false;
  if (step.decode && keyValues && inputs[1].sameView(inputs[2])) {
    if (taps)
      keyTapped = valueTapped = addTapped(step, inputs[1], *keyValues, s.keyValues,
                                          std::array{&taps->keyTaps, &taps->valueTaps},
                                          std::array{s.keyTaps, s.valueTaps});
    if (!keyTapped) linear.addProjection(step.graph, inputs[1], *keyValues, s.keyValues, rows, b.linearScratch);
    keys.input = values.input = s.keyValues;
    keys.inputStride = values.inputStride = 2 * kvWidth;
    values.inputColumn = kvWidth;
  } else {
    if (taps) {
      keyTapped = addTapped(step, inputs[1], mixer.key, s.keys, std::array{&taps->keyTaps}, std::array{s.keyTaps});
      valueTapped =
          addTapped(step, inputs[2], mixer.value, s.values, std::array{&taps->valueTaps}, std::array{s.valueTaps});
    }
    if (!keyTapped) linear.addProjection(step.graph, inputs[1], mixer.key, s.keys, rows, b.linearScratch);
    if (!valueTapped) linear.addProjection(step.graph, inputs[2], mixer.value, s.values, rows, b.linearScratch);
  }
  const ops::ShortConvShape kv{.channels = kvWidth, .dynamicHeads = full ? geometry_.attentionKvHeads : 0};
  if (taps) {
    if (!keyTapped) linear.addProjection(step.graph, inputs[1], taps->keyTaps, s.keyTaps, rows, b.linearScratch);
    if (!valueTapped)
      linear.addProjection(step.graph, inputs[2], taps->valueTaps, s.valueTaps, rows, b.linearScratch);
    keys.dynamicTaps = s.keyTaps;
    values.dynamicTaps = s.valueTaps;
    // The taps projections' rows, whole tiles wide (Inkling2LoopFullInputs).
    keys.dynamicStride = values.dynamicStride = taps->keyTaps.outputSize;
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
  const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, rows);
  const ops::AttentionOutputRows output{b.fullPacked, b.attentionHidden, ops::AttentionOutput::Every,
                                        b.linearScratch, outputPlan.input()};
  const ops::RelativeAttentionPlan &attention = full ? *step.fullAttention : *step.slidingAttention;
  std::vector<ops::AttentionHistory> histories(sequences.size(), {step.kvLayers[kvLayer]});
  ops::LaneTable historyTables = pageTables;
  if (attention.storesApart())
    ops::RelativeAttention::addStore(step.graph, layerRows, step.kvLayers[kvLayer], pageTables, sequences,
                                     attentionRows, geometry_.kvLayout);
  if (!step.decode)
    historyTables = addPrefillHistories(step, kvLayer, histories);
  else if (step.spilled.active())
    throw std::logic_error("an Inkling-2-Mini decode step over spilled K/V");
  const ops::PreparedInput gated = ops::RelativeAttention::addAttention(
      step.graph, attention, layerRows, weights,
      {b.attentionPartials, b.attentionStatistics, s.attentionCounters}, sequences, historyTables, histories,
      attentionRows, output);
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = b.attentionOutput, .scratch = b.linearScratch, .prepared = gated},
             mixer.outputProjection, outputPlan);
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

// A prompt sequence's state after its rows goes to its auxiliaryOut and a
// state captured inside them to the capture's cell.
void Inkling2LoopTarget::addPromptConvolution(const PrefillStep &step, uint32_t application,
                                              Inkling2LoopConvolution convolution,
                                              const ops::ShortConvBuffers &buffers, ops::ShortConvShape shape,
                                              ops::ShortConvOutput output) const {
  if (step.decode)
    throw std::logic_error("a decode step's convolutions run inside its mix and its experts' combine");
  ops::ShortConvolution::addConvolution(step.graph, buffers, shape, output, step.auxiliary,
                                        convolutionState(application, convolution), step.buffers.laneRows,
                                        step.layoutRows(), convolutionCaptures(step));
}

// A prompt chunk's MoE sum goes to the rows its convolution then reads; a
// decode step's combine runs the convolution of its lanes' rows along their
// trees itself, a lane's rows a threadgroup's
// (ops::MoE::addCombineConvolution), the same bits in one dispatch fewer an
// application. The convolution of a prompt's rows, which may outnumber a
// threadgroup's and write the states after them, stays a dispatch of its own.
void Inkling2LoopTarget::addPrefillExperts(PrefillStep &step, uint32_t application) const {
  const Inkling2LoopLayerWeights &layer = weights_.layers[schedule_.weightLayer(application)];
  const ops::ShortConvBuffers convolution{.input = step.buffers.attentionOutput,
                                          .taps = layer.ffnConvolution,
                                          .residual = step.scratch.residual,
                                          .output = rows(step, schedule_.output(application))};
  const ops::ShortConvShape shape{.channels = geometry_.hiddenSize};
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::ShortConvVerify combined{
        .buffers = convolution,
        .shape = shape,
        .matrices = step.auxiliary,
        .state = convolutionState(application, Inkling2LoopConvolution::Ffn),
        .layout = step.buffers.laneRows,
        .rows = step.layoutRows(),
        .tree = d->tree,
        .tape = step.scratch.tape};
    ops::MoE::addRouted(step.graph, step.ffn, layer.ffn, *step.moe, &combined);
    return;
  }
  ops::MoE::addRouted(step.graph, step.ffn, layer.ffn, *step.moe);
  addPromptConvolution(step, application, Inkling2LoopConvolution::Ffn, convolution, shape,
                       ops::ShortConvOutput::RoundedSum);
}

// A decode step's every row, and a prompt chunk's rows of its sequences'
// captures (forEachPrefillCapture).
// A decode step's head reads every row of the final norm.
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
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, {});
  return output;
}

void Inkling2LoopTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                      metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void Inkling2LoopTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                           metal::MetalBuffer hidden, uint32_t rows) const {
  addEmbedding(graph, std::move(tokens), hidden, rows);
  ops::Normalization::addRms(graph, hidden, weights_.embeddingNorm, hidden, geometry_.hiddenSize, rows);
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
  return Inkling2LoopSteps::scratchBytes(geometry, layout.loopShape(), prefillChunks);
}

ops::AttentionWorkspace qwenTargetAttentionWorkspace(const Inkling2LoopLayout &, const ops::ExecutionPlans &,
                                                     const QwenTargetGeometry &geometry, ops::StepKind step) {
  return step == ops::StepKind::Decode ? ops::RelativeAttention::stepWorkspace(geometry.kvLayout, geometry.lanes)
                                       : ops::RelativeAttention::sequenceWorkspace(geometry.kvLayout);
}

} // namespace splash::model
