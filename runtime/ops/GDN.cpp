#include "ops/GDN.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"
#include "ops/StateCodec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

// The output head order and gate (GDNGatePrefillParams::flags).
uint32_t headFlags(GdnShape shape, GdnHeadOrder order) noexcept {
  return (order == GdnHeadOrder::Tiled ? GDN_TILED_HEADS : 0u) | (shape.sigmoidGate ? GDN_SIGMOID_GATE : 0u);
}

static_assert(offsetof(GDNDecodeBatchParams, conv_layer_bytes) == 8);

// The rows of a lane's block and of its pending path the decode kernels hold
// (kernels/decode/gdn.metal): the narrow rows (SPLASH_GDN_NARROW_ROWS), and
// with _r16 every row of a verify block.
static_assert(SPLASH_TARGET_VERIFY_ROWS == 16 && SPLASH_GDN_NARROW_ROWS < SPLASH_TARGET_VERIFY_ROWS,
              "the _r16 kernels hold every row of a block");

// The compiled GDN shapes (kernels/prefill/gdn.metal, kernels/decode/gdn.metal),
// of either gate, and their kernels' name suffix. The scan reads no packed
// rows, so shapes of one head layout share its kernel (scanSuffix). The
// kernels that read the norm take the norm types the shape's families store
// (normKernel): F32 and bf16, or F32 alone for Qwen3.8-Flash-Next's, whose
// norms load as F32 from its GGUFs and its MLX images
// (model/SafetensorsImage.hpp float32Norms).
struct CompiledGdn final {
  GdnShape shape;
  std::string_view suffix;
  std::string_view scanSuffix;
};
constexpr std::array kCompiledGdn{
    CompiledGdn{{16, 48, 128, 10240, 16640}, "", ""},
    CompiledGdn{{16, 32, 128, 8192, 12544}, "_vh32", "_vh32"},
    // Qwen3.8-Flash-Next's 48 value heads, whose packed rows are 16512 columns wide.
    CompiledGdn{{16, 48, 128, 10240, 16512}, "_p16512", ""},
    CompiledGdn{{16, 64, 128, 12288, 20736}, "_vh64", "_vh64"},
};

[[nodiscard]] const CompiledGdn &compiledGdn(const GdnShape &shape) {
  if (!shape.valid())
    throw std::invalid_argument("invalid GDN shape");
  GdnShape heads = shape;
  heads.sigmoidGate = false;
  for (const CompiledGdn &compiled : kCompiledGdn)
    if (compiled.shape == heads) return compiled;
  throw std::invalid_argument("unsupported compiled GDN shape");
}

uint64_t valueWidth(const GdnShape &shape) { return uint64_t{shape.valueHeads} * shape.headDimension; }
// One layer's carried convolution rows and recurrent state, a head dimension
// square per value head.
uint64_t carriedBytes(const GdnShape &shape) {
  return uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension * 2;
}
uint64_t recurrentBytes(const GdnShape &shape, GdnStateFormat format) {
  return valueWidth(shape) * shape.headDimension * elementBytes(format);
}

// A bf16 state's kernels are the fp32 state's with _bf16_state appended.
std::string stateKernel(std::string name, GdnStateFormat format) {
  if (format == GdnStateFormat::BFloat16)
    name += "_bf16_state";
  return name;
}

// The values of a row of the packed projection the kernels read: its q, k
// and v convolution inputs, z, then beta and alpha per value head.
uint64_t packedValues(const GdnShape &shape) {
  return shape.convolutionDimension + valueWidth(shape) + 2 * shape.valueHeads;
}
// The bytes of `rows` packed rows, to the last row's last value read.
uint64_t packedBytes(const GdnShape &shape, uint64_t rows) {
  return rowBytes(rows, shape.packedWidth, packedValues(shape), 2);
}

// The convolution weights of every channel and a_scale and dt_bias of every
// value head.
void requireMixerWeights(const GdnShape &shape, const metal::MetalBuffer &convolution,
                         const metal::MetalBuffer &decay, const metal::MetalBuffer &timeBias) {
  requireBytes(convolution, uint64_t{shape.convolutionDimension} * SPLASH_GDN_CONVOLUTION_TAPS * 2,
               "GDN convolution weight");
  requireBytes(decay, uint64_t{shape.valueHeads} * sizeof(float), "GDN decay weight");
  requireBytes(timeBias, uint64_t{shape.valueHeads} * 2, "GDN time bias");
}

// The fp32 decay and bf16 beta gates of `rows` rows of value heads.
void requireGates(const GdnShape &shape, uint64_t rows, const metal::MetalBuffer &decay,
                  const metal::MetalBuffer &beta) {
  requireBytes(decay, rows * shape.valueHeads * sizeof(float), "GDN decay");
  requireBytes(beta, rows * shape.valueHeads * 2, "GDN beta");
}

// The bytes of a state cell to the end of layer `layer`'s state: its carried
// rows from layer x convolutionLayerBytes, its recurrent state from
// convolutionStateBytes + layer x recurrentLayerBytes.
uint64_t stateBytes(const GdnShape &shape, GdnStateStrides strides, uint32_t layer) {
  return std::max(uint64_t{layer} * strides.convolutionLayerBytes + carriedBytes(shape),
                  strides.convolutionStateBytes + uint64_t{layer} * strides.recurrentLayerBytes +
                      recurrentBytes(shape, strides.format));
}

// Each running lane's current and next state cells reach the end of layer
// `layer`'s state.
void requireStates(const GdnShape &shape, GdnStateStrides strides, uint32_t layer, uint32_t lanes,
                   std::span<const metal::MetalBuffer> current, std::span<const metal::MetalBuffer> next) {
  const uint64_t bytes = stateBytes(shape, strides, layer);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(current[lane], bytes, "GDN current state");
    requireBytes(next[lane], bytes, "GDN next state");
  }
}

} // namespace

void GDN::addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                     GdnPrefillBuffers buffers, GdnShape shape, uint32_t tokens,
                     GdnStateFormat state, GdnHeadOrder order,
                     std::span<const GdnPrefillCapture> captures, bool codes) {
  if (!tokens || !validFormat(state))
    throw std::invalid_argument("invalid GDN prefill geometry");
  const CompiledGdn &kernel = compiledGdn(shape);
  const std::string gate = normKernel(std::string("prefill_gdn_gate") + std::string(kernel.suffix),
                                      buffers.mixerNorm, shape.headDimension);
  const uint64_t keyWidth = uint64_t{shape.keyHeads} * shape.headDimension;
  const uint64_t keyRows = tokens * keyWidth * 2;
  const uint64_t valueRows = tokens * valueWidth(shape) * 2;
  requireBytes(buffers.packed, packedBytes(shape, tokens), "GDN packed");
  requireMixerWeights(shape, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias);
  requireBytes(buffers.convolutionIn, carriedBytes(shape), "GDN convolution state");
  requireBytes(buffers.convolutionOut, carriedBytes(shape), "GDN next convolution state");
  requireBytes(buffers.queries, keyRows, "GDN query");
  requireBytes(buffers.keys, keyRows, "GDN key");
  requireBytes(buffers.values, valueRows, "GDN value");
  requireGates(shape, tokens, buffers.decay, buffers.beta);
  requireBytes(buffers.recurrentIn, recurrentBytes(shape, state), "GDN recurrent state");
  requireBytes(buffers.recurrentOut, recurrentBytes(shape, state), "GDN next recurrent state");
  requireBytes(buffers.recurrentRows, valueRows, "GDN recurrent row");
  requireBytes(buffers.hidden, valueRows, "GDN hidden");
  // One layer's codes (ops::StateCodec), or its state as it is.
  const StateCodecShape codec{1,
                              shape.valueHeads * shape.headDimension,
                              shape.headDimension,
                              recurrentBytes(shape, state),
                              codes ? state_codec_layer_bytes(shape.valueHeads * shape.headDimension,
                                                              shape.headDimension)
                                    : recurrentBytes(shape, state),
                              state};
  uint32_t previous = 0;
  for (const GdnPrefillCapture &capture : captures) {
    if (capture.tokens <= previous || capture.tokens > tokens)
      throw std::invalid_argument("GDN prefill captures are not ascending within its rows");
    previous = capture.tokens;
    if (capture.tokens < tokens)
      requireBytes(capture.convolution, carriedBytes(shape), "GDN captured convolution state");
    requireBytes(capture.recurrent, codec.codesLayerBytes, "GDN captured recurrent codes");
  }
  const bool endCapture = !captures.empty() && captures.back().tokens == tokens;
  const size_t runs = captures.size() - (endCapture ? 1 : 0) + 1;
  const std::string prepare = std::string("prefill_gdn_prepare") + std::string(kernel.suffix);
  const std::string scan =
      stateKernel(std::string("prefill_gdn_scan") + std::string(kernel.scanSuffix), state);
  metal::MetalBuffer convolution = buffers.convolutionIn;
  metal::MetalBuffer recurrent = buffers.recurrentIn;
  const metal::MetalBuffer recurrentOut = buffers.recurrentOut;
  uint32_t begin = 0;
  for (size_t index = 0; index < runs; ++index) {
    const bool last = index + 1 == runs;
    const uint32_t end = last ? tokens : captures[index].tokens;
    const metal::MetalBuffer convolutionOut = last ? buffers.convolutionOut : captures[index].convolution;
    // The run's rows of a buffer whose rows are `stride` values of `bytes`
    // bytes apart, to the last row's `width` values the kernels read.
    const auto rows = [&](const metal::MetalBuffer &buffer, uint64_t stride, uint64_t width, uint64_t bytes) {
      return backend.view(buffer, begin * stride * bytes, rowBytes(end - begin, stride, width, bytes));
    };
    const metal::MetalBuffer queries = rows(buffers.queries, keyWidth, keyWidth, 2);
    const metal::MetalBuffer keys = rows(buffers.keys, keyWidth, keyWidth, 2);
    const metal::MetalBuffer values = rows(buffers.values, valueWidth(shape), valueWidth(shape), 2);
    const metal::MetalBuffer decay = rows(buffers.decay, shape.valueHeads, shape.valueHeads, sizeof(float));
    const metal::MetalBuffer beta = rows(buffers.beta, shape.valueHeads, shape.valueHeads, 2);
    const GDNPrefillParams params{end - begin};
    graph.add(prepare,
              {rows(buffers.packed, shape.packedWidth, packedValues(shape), 2), buffers.convolutionWeights,
               convolution, convolutionOut, queries, keys, values, buffers.decayWeights, buffers.timeBias, decay,
               beta},
              params, {uint64_t{end - begin} * shape.keyHeads, 1, 1}, {shape.headDimension, 1, 1});
    // A threadgroup loads the rows it carries before it stores them, and no
    // other one reads or writes those rows, so a run continues in place.
    graph.add(scan,
              {queries, keys, values, decay, beta, recurrent, recurrentOut,
               rows(buffers.recurrentRows, valueWidth(shape), valueWidth(shape), 2)},
              params, {uint64_t{shape.valueHeads} * shape.headDimension / SPLASH_GDN_SCAN_STATE_ROWS, 1, 1},
              {SPLASH_GDN_SCAN_THREADS, 1, 1});
    if (index < captures.size() && captures[index].tokens == end) {
      if (codes) {
        // The run continues from the state as cached, its codes decoded, as a
        // bf16 state continues from its rounding: so a prompt's rows past a
        // capture read the same state cold as a request restored from it
        // does (alone, a label's logprob moved by up to 0.32 on Qwen3.6-35B-A3B).
        StateCodec::addQuantize(graph, recurrentOut, captures[index].recurrent, codec);
        StateCodec::addDequantize(graph, captures[index].recurrent, recurrentOut, codec);
      } else {
        StateCodec::addCopy(graph, recurrentOut, captures[index].recurrent, codec);
      }
    }
    convolution = convolutionOut;
    recurrent = recurrentOut;
    begin = end;
  }
  graph.add(gate, {buffers.recurrentRows, buffers.packed, buffers.mixerNorm.buffer, buffers.hidden},
            GDNGatePrefillParams{headFlags(shape, order)}, {uint64_t{tokens} * shape.valueHeads, 1, 1},
            {128, 1, 1});
}

PreparedInput GDN::addDecode(metal::CommandGraph &graph, GdnDecodeBuffers buffers,
                             GdnShape shape, uint32_t layer,
                             GdnStateStrides state, GdnHeadOrder order, LinearInput input,
                             uint32_t simdgroups) {
  const uint32_t lanes = static_cast<uint32_t>(buffers.tapes.size());
  // Each lane holds 1 to laneCap of the step's rows.
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !state.valid() || !buffers.laneCap ||
      buffers.laneCap > SPLASH_TARGET_VERIFY_ROWS || buffers.rows < lanes || (simdgroups != 8 && simdgroups != 16))
    throw std::invalid_argument("invalid GDN decode geometry");
  const CompiledGdn &kernel = compiledGdn(shape);
  GDNDecodeBatchParams params{headFlags(shape, order),
                              layer,
                              state.convolutionLayerBytes,
                              state.recurrentLayerBytes,
                              state.convolutionStateBytes,
                              {},
                              {},
                              {}};
  const uint32_t rows = buffers.rows;
  requireBytes(buffers.packed, packedBytes(shape, rows), "GDN packed");
  requireMixerWeights(shape, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias);
  requireBytes(buffers.hidden, uint64_t{rows} * valueWidth(shape) * 2, "GDN hidden");
  requireBytes(buffers.tree, uint64_t{rows} * sizeof(SplashTreeRow), "GDN tree rows");
  requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "GDN lane rows");
  // Each lane reads its pending rows' tape of this layer and writes its
  // step's; no step's tape may overlap a tape another lane, or the step's own
  // lane, reads or writes.
  const uint64_t tapeBytes = gdnTapeLayerBytes(shape);
  // Validate the complete layer extent before adding the slot offset. An
  // overflowing offset could otherwise wrap past both the overlap and
  // buffer-extent checks below.
  const uint64_t layerOffset = uint64_t{layer} * tapeBytes;
  const uint64_t lastSlot = std::numeric_limits<uint64_t>::max() - layerOffset - tapeBytes;
  const auto overlaps = [&](uint64_t a, uint64_t b) { return a < b + tapeBytes && b < a + tapeBytes; };
  // A kernel holds every row of a lane's block and of its pending path.
  uint32_t most = buffers.laneCap;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const GdnTapeLane &tape = buffers.tapes[lane];
    most = std::max(most, static_cast<uint32_t>(std::popcount(tape.pendingPath)));
    if (tape.pendingSlot > lastSlot || tape.stepSlot > lastSlot)
      throw std::invalid_argument("invalid GDN decode tape");
    params.pending_tape[lane] = tape.pendingSlot + layerOffset;
    params.step_tape[lane] = tape.stepSlot + layerOffset;
    params.pending_path[lane] = tape.pendingPath;
    // A pending path holds rows of a step, its anchor's first.
    if ((tape.pendingPath && !(tape.pendingPath & 1)) || tape.pendingPath >> SPLASH_TARGET_VERIFY_ROWS ||
        params.pending_tape[lane] % 16 || params.step_tape[lane] % 16)
      throw std::invalid_argument("invalid GDN decode tape");
    for (uint32_t other = 0; other <= lane; ++other)
      if (overlaps(params.step_tape[lane], params.pending_tape[other]) ||
          overlaps(params.step_tape[other], params.pending_tape[lane]) ||
          (other != lane && overlaps(params.step_tape[lane], params.step_tape[other])))
        throw std::invalid_argument("invalid GDN decode tape");
    requireBytes(buffers.tape, std::max(params.pending_tape[lane], params.step_tape[lane]) + tapeBytes, "GDN tape");
  }
  // The widest production dispatch: two inputs, two states per lane, seven
  // tensors and two scratch buffers.
  static_assert(2 + 2 * SPLASH_MAXIMUM_BATCH_WIDTH + 7 + 2 <= metal::kInlineBufferBindings,
                "GDN decode bindings outgrow the inline binding capacity");
  metal::BufferList bindings{buffers.packed, buffers.convolutionWeights};
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input, shape.valueHeads * shape.headDimension, rows);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  requireStates(shape, state, layer, lanes, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(), {buffers.tape, buffers.decayWeights, buffers.timeBias, buffers.mixerNorm.buffer,
                                   buffers.hidden, buffers.tree, buffers.laneRows});
  if (prepare)
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  const std::string name = std::string("verify_gdn_fused") + tableSuffix(input) + std::string(kernel.suffix);
  graph.add(stateKernel(normKernel(name, buffers.mixerNorm, shape.headDimension) + (simdgroups == 16 ? "_sg16" : ""),
                        state.format) +
                (most > SPLASH_GDN_NARROW_ROWS ? "_r16" : ""),
            std::move(bindings), params, {shape.valueHeads, lanes, 1}, {32 * simdgroups, 1, 1});
  if (!prepare) return {};
  return {buffers.hidden, input};
}

uint32_t GDN::decodeSimdgroups(const GdnShape &shape, uint32_t lanes, uint32_t cores,
                               uint32_t ownCoreSimdgroups) noexcept {
  return uint64_t{shape.valueHeads} * lanes <= cores ? ownCoreSimdgroups : 8;
}

void GDN::addFold(metal::CommandGraph &graph, GdnFoldBuffers buffers, GdnShape shape,
                  uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                  bool codesFolded) {
  const uint64_t codes = codesFolded
                             ? state_codec_layer_bytes(shape.valueHeads * shape.headDimension, shape.headDimension)
                             : state.recurrentLayerBytes;
  if (!layers || !rows || rows > SPLASH_TARGET_VERIFY_ROWS || !state.valid() || buffers.stepSlot % 16 ||
      codesLayerBytes < codes)
    throw std::invalid_argument("invalid GDN fold geometry");
  const CompiledGdn &kernel = compiledGdn(shape);
  const uint64_t tapeBytes = uint64_t{layers} * gdnTapeLayerBytes(shape);
  if (buffers.stepSlot > std::numeric_limits<uint64_t>::max() - tapeBytes)
    throw std::invalid_argument("invalid GDN fold tape");
  requireBytes(buffers.tape, buffers.stepSlot + tapeBytes, "GDN tape");
  requireBytes(buffers.retainedRows, sizeof(uint32_t), "GDN retained rows");
  requireBytes(buffers.state, stateBytes(shape, state, layers - 1), "GDN state");
  // The cached cell keeps the lane cell's convolution rows where they are.
  requireBytes(buffers.fold,
               std::max(uint64_t{layers - 1} * state.convolutionLayerBytes + carriedBytes(shape),
                        state.convolutionStateBytes + uint64_t{layers - 1} * codesLayerBytes + codes),
               "GDN folded state");
  const GDNFoldParams params{state.convolutionLayerBytes, state.recurrentLayerBytes,
                             state.convolutionStateBytes, codesLayerBytes, buffers.stepSlot, rows, 0};
  graph.add(stateKernel(std::string(codesFolded ? "verify_gdn_fold" : "verify_gdn_fold_exact") +
                            std::string(kernel.scanSuffix),
                        state.format),
            {std::move(buffers.state), std::move(buffers.fold), std::move(buffers.tape),
             std::move(buffers.retainedRows)},
            params, {shape.valueHeads, layers, 1});
}

uint64_t gdnTapeLayerBytes(const GdnShape &shape) noexcept {
  return gdn_tape_layer_bytes(shape.convolutionDimension,
                              (shape.keyHeads + shape.valueHeads) * shape.headDimension,
                              shape.valueHeads);
}

} // namespace splash::ops
