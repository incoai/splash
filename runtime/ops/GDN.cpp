#include "ops/GDN.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"
#include "ops/StateCodec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

uint32_t headFlags(GdnShape shape, GdnHeadOrder order) noexcept {
  return (order == GdnHeadOrder::Tiled ? GDN_TILED_HEADS : 0u) | (shape.sigmoidGate ? GDN_SIGMOID_GATE : 0u);
}

static_assert(offsetof(GDNDecodeBatchParams, conv_layer_bytes) == 8);

// The decode kernels hold SPLASH_GDN_NARROW_ROWS rows of a lane, and the _r16 ones every row of a verify block.
static_assert(SPLASH_TARGET_VERIFY_ROWS == 16 && SPLASH_GDN_NARROW_ROWS < SPLASH_TARGET_VERIFY_ROWS &&
                  SPLASH_LONGEST_VERIFY_ROWS == 2 * SPLASH_TARGET_VERIFY_ROWS,
              "the _r16 kernels hold every row of a block");

// A GDN shape the Metal kernels are compiled for. The scans and the fold read no packed rows, so shapes of one head
// layout share those kernels, under scanSuffix.
struct CompiledGdn final {
  GdnShape shape;
  std::string_view suffix;
  std::string_view scanSuffix;
};
constexpr std::array kCompiledGdn{
    CompiledGdn{{16, 48, 128, 10240, 16640}, "", ""},
    CompiledGdn{{16, 32, 128, 8192, 12544}, "_vh32", "_vh32"},
    // Qwen3.8-Flash-Next's, with narrower packed rows.
    CompiledGdn{{16, 48, 128, 10240, 16512}, "_p16512", ""},
    CompiledGdn{{16, 64, 128, 12288, 20736}, "_vh64", "_vh64"},
};

// Whether the kernels are compiled for a shape's head layout under its scanSuffix.
constexpr bool layoutCompiled(const CompiledGdn &compiled) {
#define GDN_LAYOUT(Suffix, KeyHeads, ValueHeads)                                      \
  if (compiled.shape.keyHeads == KeyHeads && compiled.shape.valueHeads == ValueHeads) \
    return compiled.scanSuffix == #Suffix;
  SPLASH_GDN_HEAD_LAYOUTS(GDN_LAYOUT)
#undef GDN_LAYOUT
  return false;
}
static_assert(std::ranges::all_of(kCompiledGdn, layoutCompiled), "every compiled shape's head layout is compiled");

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
// One layer's carried convolution rows, and its recurrent state.
uint64_t carriedBytes(const GdnShape &shape) {
  return uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension * 2;
}
uint64_t recurrentBytes(const GdnShape &shape, GdnStateFormat format) {
  return valueWidth(shape) * shape.headDimension * elementBytes(format);
}

std::string stateKernel(std::string name, GdnStateFormat format) {
  if (format == GdnStateFormat::BFloat16)
    name += "_bf16_state";
  return name;
}

// The values the kernels read of a packed row: q, k and v convolution inputs, z, then beta and alpha.
uint64_t packedValues(const GdnShape &shape) {
  return shape.convolutionDimension + valueWidth(shape) + 2 * shape.valueHeads;
}
// Up to the last row's last value read.
uint64_t packedBytes(const GdnShape &shape, uint64_t rows) {
  return rowBytes(rows, shape.packedWidth, packedValues(shape), 2);
}

void requireMixerWeights(const GdnShape &shape, const metal::MetalBuffer &convolution,
                         const metal::MetalBuffer &decay, const metal::MetalBuffer &timeBias) {
  requireBytes(convolution, uint64_t{shape.convolutionDimension} * SPLASH_GDN_CONVOLUTION_TAPS * 2,
               "GDN convolution weight");
  requireBytes(decay, uint64_t{shape.valueHeads} * sizeof(float), "GDN decay weight");
  requireBytes(timeBias, uint64_t{shape.valueHeads} * 2, "GDN time bias");
}

// The fp32 decays and lengths and the bf16 betas of `rows` rows.
void requireGates(const GdnShape &shape, uint64_t rows, const metal::MetalBuffer &decay,
                  const metal::MetalBuffer &beta) {
  requireBytes(decay, rows * gdn_gate_values(shape.keyHeads, shape.valueHeads) * sizeof(float), "GDN decay");
  requireBytes(beta, rows * shape.valueHeads * 2, "GDN beta");
}

// The bytes of a state cell to the end of `layer`'s state: every layer's carried rows, then every recurrent state.
uint64_t stateBytes(const GdnShape &shape, GdnStateStrides strides, uint32_t layer) {
  return std::max(uint64_t{layer} * strides.convolutionLayerBytes + carriedBytes(shape),
                  strides.convolutionStateBytes + uint64_t{layer} * strides.recurrentLayerBytes +
                      recurrentBytes(shape, strides.format));
}

// The state rows of a threadgroup of the scan in blocks.
constexpr uint32_t kBlockStateRows = 32;
static_assert(kBlockStateRows % SPLASH_GDN_BLOCK_SCAN_STATE_ROWS == 0 &&
                  kBlockStateRows % SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS == 0,
              "a threadgroup of the scan in blocks is whole simdgroups");

} // namespace

void GDN::addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                     GdnPrefillBuffers buffers, GdnShape shape, uint32_t tokens,
                     GdnStateFormat state, GdnHeadOrder order,
                     std::span<const GdnPrefillCapture> captures, bool codes, GdnPrefillPlan plan,
                     const GdnOutputCodes &output) {
  if (!tokens || !validFormat(state))
    throw std::invalid_argument("invalid GDN prefill geometry");
  const CompiledGdn &kernel = compiledGdn(shape);
  const std::string gate = normKernel(std::string("prefill_gdn_gate") + std::string(kernel.suffix),
                                      buffers.mixerNorm, shape.headDimension);
  const uint64_t keyWidth = uint64_t{shape.keyHeads} * shape.headDimension;
  const uint64_t valueRows = tokens * valueWidth(shape) * 2;
  requireBytes(buffers.packed, packedBytes(shape, tokens), "GDN packed");
  requireMixerWeights(shape, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias);
  requireBytes(buffers.convolutionIn, carriedBytes(shape), "GDN convolution state");
  requireBytes(buffers.convolutionOut, carriedBytes(shape), "GDN next convolution state");
  requireBytes(buffers.keyRows, gdnScratchRows(tokens) * 2 * keyWidth * 2, "GDN key");
  requireBytes(buffers.values, gdnScratchRows(tokens) * valueWidth(shape) * 2, "GDN value");
  requireGates(shape, tokens, buffers.decay, buffers.beta);
  requireBytes(buffers.recurrentIn, recurrentBytes(shape, state), "GDN recurrent state");
  requireBytes(buffers.recurrentOut, recurrentBytes(shape, state), "GDN next recurrent state");
  requireBytes(buffers.recurrentRows, valueRows, "GDN recurrent row");
  requireBytes(buffers.hidden, valueRows, "GDN hidden");
  // One layer's codes, or its state as it is.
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
  const std::string blockSuffix = (plan.accelerators ? "" : "_alu") + std::string(kernel.scanSuffix);
  const std::string prepareBlocks = "prefill_gdn_prepare_blocks" + blockSuffix;
  const std::string scanBlocks =
      stateKernel(std::string("prefill_gdn_scan_blocks") + (plan.halves ? "_halves" : "") + blockSuffix, state);
  metal::MetalBuffer convolution = buffers.convolutionIn;
  metal::MetalBuffer recurrent = buffers.recurrentIn;
  const metal::MetalBuffer recurrentOut = buffers.recurrentOut;
  uint32_t begin = 0;
  for (size_t index = 0; index < runs; ++index) {
    const bool last = index + 1 == runs;
    const uint32_t end = last ? tokens : captures[index].tokens;
    const metal::MetalBuffer convolutionOut = last ? buffers.convolutionOut : captures[index].convolution;
    // The run's rows of a buffer: `stride` values apart, of which the kernels read `width`, each of `bytes` bytes.
    const auto rows = [&](const metal::MetalBuffer &buffer, uint64_t stride, uint64_t width, uint64_t bytes) {
      return backend.view(buffer, begin * stride * bytes, rowBytes(end - begin, stride, width, bytes));
    };
    const uint32_t count = end - begin;
    const GDNPrefillParams params{count, shape.packedWidth};
    const metal::MetalBuffer packed = rows(buffers.packed, shape.packedWidth, packedValues(shape), 2);
    const metal::MetalBuffer recurrentRows = rows(buffers.recurrentRows, valueWidth(shape), valueWidth(shape), 2);
    // A scan's threadgroup loads its state before it stores it, and no other touches it, so a run continues in place.
    if (plan.inBlocks(count)) {
      const uint64_t blocks = gdnScratchRows(count) / SPLASH_GDN_BLOCK_ROWS;
      const uint64_t solutionBytes = plan.accelerators ? sizeof(GDNBlockSolution) : sizeof(GDNBlockSolutionAlu);
      const metal::MetalBuffer keys =
          backend.view(buffers.keyRows, 0, blocks * shape.keyHeads * SPLASH_GDN_KEY_BLOCK_BYTES);
      const metal::MetalBuffer solutions = backend.view(buffers.values, 0, blocks * shape.valueHeads * solutionBytes);
      graph.add(prepareBlocks,
                {packed, buffers.convolutionWeights, convolution, convolutionOut, keys, buffers.decayWeights,
                 buffers.timeBias, solutions},
                params, {shape.keyHeads, blocks, 1}, {shape.headDimension, 1, 1});
      const uint32_t simdgroupRows =
          plan.accelerators ? SPLASH_GDN_BLOCK_SCAN_STATE_ROWS : SPLASH_GDN_BLOCK_SCAN_ALU_STATE_ROWS;
      const uint32_t groupRows = plan.halves ? kBlockStateRows / 2 : kBlockStateRows;
      graph.add(scanBlocks,
                {packed, buffers.convolutionWeights, convolution, keys, solutions, recurrent, recurrentOut,
                 recurrentRows},
                params, {uint64_t{shape.valueHeads} * shape.headDimension / groupRows, 1, 1},
                {32 * kBlockStateRows / simdgroupRows, 1, 1});
    } else {
      const metal::MetalBuffer keyRows = rows(buffers.keyRows, 2 * keyWidth, 2 * keyWidth, 2);
      const metal::MetalBuffer keys = backend.view(keyRows, 0, uint64_t{count} * keyWidth * 2);
      const metal::MetalBuffer queries =
          backend.view(keyRows, uint64_t{count} * keyWidth * 2, uint64_t{count} * keyWidth * 2);
      const metal::MetalBuffer values = rows(buffers.values, valueWidth(shape), valueWidth(shape), 2);
      const uint32_t gates = gdn_gate_values(shape.keyHeads, shape.valueHeads);
      const metal::MetalBuffer decay = rows(buffers.decay, gates, gates, sizeof(float));
      const metal::MetalBuffer beta = rows(buffers.beta, shape.valueHeads, shape.valueHeads, 2);
      graph.add(prepare,
                {packed, buffers.convolutionWeights, convolution, convolutionOut, queries, keys, values,
                 buffers.decayWeights, buffers.timeBias, decay, beta},
                params, {uint64_t{count} * shape.keyHeads, 1, 1}, {shape.headDimension, 1, 1});
      graph.add(scan, {queries, keys, values, decay, beta, recurrent, recurrentOut, recurrentRows}, params,
                {uint64_t{shape.valueHeads} * shape.headDimension / SPLASH_GDN_SCAN_STATE_ROWS, 1, 1},
                {SPLASH_GDN_SCAN_THREADS, 1, 1});
    }
    if (index < captures.size() && captures[index].tokens == end) {
      if (codes)
        StateCodec::addQuantize(graph, recurrentOut, captures[index].recurrent, codec);
      else
        StateCodec::addCopy(graph, recurrentOut, captures[index].recurrent, codec);
    }
    convolution = convolutionOut;
    recurrent = recurrentOut;
    begin = end;
  }
  const GDNGatePrefillParams params{headFlags(shape, order), tokens};
  const uint64_t heads = uint64_t{tokens} * shape.valueHeads;
  const metal::DispatchSize groups{(heads + SPLASH_GDN_GATE_HEADS - 1) / SPLASH_GDN_GATE_HEADS, 1, 1},
                            threads{SPLASH_GDN_GATE_HEADS / 4 * 32, 1, 1};
  if (output.layout == LinearInput::Plain) {
    graph.add(gate, {buffers.recurrentRows, buffers.packed, buffers.mixerNorm.buffer, buffers.hidden}, params, groups,
              threads);
    return;
  }
  const auto width = static_cast<uint32_t>(valueWidth(shape));
  if (output.layout < LinearInput::Int8Tiles || uint64_t{output.firstRow} + tokens > output.storageRows)
    throw std::invalid_argument("a GDN gate writes int8 rows by row tiles, inside their projection's");
  requireBytes(output.scratch.input, gguf_prefill_int8_table_bytes(width, output.storageRows), "GDN output codes");
  requireBytes(output.scratch.sums, gguf_int8_tiles_sums_bytes(width, output.storageRows), "GDN output scales");
  graph.add(gate + "_codes",
            {buffers.recurrentRows, buffers.packed, buffers.mixerNorm.buffer, output.scratch.input,
             output.scratch.sums},
            GDNGateCodesParams{params, output.firstRow, output.storageRows, uint32_t(output.layout)}, groups, threads);
  graph.alternate(gate);
}

PreparedInput GDN::addDecode(metal::CommandGraph &graph, GdnDecodeBuffers buffers,
                             GdnShape shape, uint32_t layer,
                             GdnStateStrides state, GdnHeadOrder order, LinearInput input,
                             uint32_t simdgroups) {
  const uint32_t lanes = static_cast<uint32_t>(buffers.pendingPaths.size());
  // Each lane holds 1 to laneCap of the step's rows.
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !state.valid() || !buffers.laneCap ||
      buffers.laneCap > (lanes == 1 ? SPLASH_LONGEST_VERIFY_ROWS : SPLASH_TARGET_VERIFY_ROWS) || buffers.rows < lanes ||
      (simdgroups != SPLASH_GDN_DECODE_SIMDGROUPS && simdgroups != 16))
    throw std::invalid_argument("invalid GDN decode geometry");
  const CompiledGdn &kernel = compiledGdn(shape);
  GDNDecodeBatchParams params{headFlags(shape, order),
                              layer,
                              state.convolutionLayerBytes,
                              state.recurrentLayerBytes,
                              state.convolutionStateBytes,
                              {}};
  const uint32_t rows = buffers.rows;
  requireBytes(buffers.packed, packedBytes(shape, rows), "GDN packed");
  requireMixerWeights(shape, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias);
  requireBytes(buffers.hidden, uint64_t{rows} * valueWidth(shape) * 2, "GDN hidden");
  requireBytes(buffers.tree, uint64_t{rows} * sizeof(SplashTreeRow), "GDN tree rows");
  requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "GDN lane rows");
  // The kernel must hold every row of a lane's block and of its pending path.
  uint32_t most = std::min(buffers.laneCap, SPLASH_TARGET_VERIFY_ROWS);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t path = buffers.pendingPaths[lane];
    // A pending path starts with a step's anchor.
    if ((path && !(path & 1)) || path >> SPLASH_TARGET_VERIFY_ROWS)
      throw std::invalid_argument("invalid GDN decode tape");
    most = std::max(most, static_cast<uint32_t>(std::popcount(path)));
    params.pending_path[lane] = path;
  }
  // The cells must reach the end of the layer's state, and the tapes the end of its tape.
  const uint64_t cellBytes = stateBytes(shape, state, layer);
  const uint64_t tapeBytes = (uint64_t{layer} + 1) * gdnTapeLayerBytes(shape);
  requireLaneTable(buffers.states, lanes,
                   {{cellBytes, "GDN current state"},
                    {cellBytes, "GDN next state"},
                    {tapeBytes, "GDN pending tape"},
                    {tapeBytes, "GDN step tape"}});
  const bool second = buffers.laneCap > SPLASH_TARGET_VERIFY_ROWS;
  if (second)
    for (const metal::MetalBuffer &block : buffers.blockRows)
      requireBytes(block, sizeof(SplashLaneRows), "GDN block rows");
  metal::BufferList bindings{buffers.packed, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias,
                             buffers.mixerNorm.buffer, buffers.hidden, buffers.tree,
                             second ? buffers.blockRows[0] : buffers.laneRows};
  const bool prepare = input != LinearInput::Plain;
  if (prepare) {
    requireTableScratch(buffers.linearScratch, input, shape.valueHeads * shape.headDimension, rows);
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  }
  const std::string name = std::string("verify_gdn_fused") + tableSuffix(input) + std::string(kernel.suffix);
  const std::string pipeline =
      stateKernel(normKernel(name, buffers.mixerNorm, shape.headDimension) + (simdgroups == 16 ? "_sg16" : ""),
                  state.format) +
      (most > SPLASH_GDN_NARROW_ROWS ? "_r16" : "");
  graph.add(pipeline, second ? bindings : std::move(bindings), params, {shape.valueHeads, lanes, 1},
            {32 * simdgroups, 1, 1});
  graph.addresses(buffers.states, true);
  if (second) {
    // The first block has folded the current cell and its pending rows into the next one, so the second writes there.
    auto states = std::make_shared<std::vector<metal::MetalBuffer>>(*buffers.states);
    std::swap((*states)[0], (*states)[1]);
    std::swap((*states)[2], (*states)[3]);
    // Its rows are a chain, whose ancestors' low bits are the block's own.
    bindings[7] = std::move(buffers.blockRows[1]);
    params.pending_path[0] = (1U << SPLASH_TARGET_VERIFY_ROWS) - 1U;
    graph.add(pipeline, std::move(bindings), params, {shape.valueHeads, lanes, 1}, {32 * simdgroups, 1, 1});
    graph.addresses(std::move(states), true);
  }
  if (!prepare) return {};
  return {buffers.hidden, input};
}

uint32_t GDN::decodeSimdgroups(const GdnShape &shape, uint32_t lanes, uint32_t cores,
                               uint32_t ownCoreSimdgroups) noexcept {
  return uint64_t{shape.valueHeads} * lanes <= cores ? ownCoreSimdgroups : SPLASH_GDN_DECODE_SIMDGROUPS;
}

void GDN::addFold(metal::CommandGraph &graph, GdnFoldBuffers buffers, GdnShape shape,
                  uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                  bool codesFolded) {
  const uint64_t codes = codesFolded
                             ? state_codec_layer_bytes(shape.valueHeads * shape.headDimension, shape.headDimension)
                             : state.recurrentLayerBytes;
  if (!layers || !rows || rows > SPLASH_LONGEST_VERIFY_ROWS || !state.valid() || codesLayerBytes < codes)
    throw std::invalid_argument("invalid GDN fold geometry");
  const CompiledGdn &kernel = compiledGdn(shape);
  requireBytes(buffers.tape, uint64_t{layers} * gdnTapeLayerBytes(shape), "GDN tape");
  requireBytes(buffers.retainedRows, sizeof(uint32_t), "GDN retained rows");
  requireBytes(buffers.state, stateBytes(shape, state, layers - 1), "GDN state");
  // The cached cell keeps the lane cell's convolution rows where they are.
  requireBytes(buffers.fold,
               std::max(uint64_t{layers - 1} * state.convolutionLayerBytes + carriedBytes(shape),
                        state.convolutionStateBytes + uint64_t{layers - 1} * codesLayerBytes + codes),
               "GDN folded state");
  const uint32_t first = rows > SPLASH_TARGET_VERIFY_ROWS ? SPLASH_TARGET_VERIFY_ROWS : 0;
  const GDNFoldParams params{state.convolutionLayerBytes, state.recurrentLayerBytes,
                             state.convolutionStateBytes, codesLayerBytes, rows - first, first};
  graph.add(stateKernel(std::string(codesFolded ? "verify_gdn_fold" : "verify_gdn_fold_exact") +
                            std::string(kernel.scanSuffix),
                        state.format),
            {std::move(buffers.state), std::move(buffers.fold), std::move(buffers.tape),
             std::move(buffers.retainedRows)},
            params, {shape.valueHeads, layers, 1}, {32 * SPLASH_GDN_DECODE_SIMDGROUPS, 1, 1});
}

uint64_t gdnTapeLayerBytes(const GdnShape &shape) noexcept {
  return gdn_tape_layer_bytes(shape.convolutionDimension,
                              (shape.keyHeads + shape.valueHeads) * shape.headDimension,
                              shape.valueHeads);
}

} // namespace splash::ops
