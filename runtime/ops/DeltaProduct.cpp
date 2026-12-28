#include "ops/DeltaProduct.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"
#include "ops/StateCodec.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

// Of the prompt's kernels: a threadgroup's threads, and the state rows it scans.
constexpr uint32_t kBlockThreads = 128, kScanRows = 16, kScanAluRows = 32;
constexpr uint32_t kGateSimdgroups = 8;

// Specializes the last dispatch, as every kernel is.
void specialize(metal::CommandGraph &graph, DeltaProductShape shape) {
  graph.specialize({{DELTA_PRODUCT_CONSTANT_HEADS, shape.heads},
                    {DELTA_PRODUCT_CONSTANT_PACKED_WIDTH, shape.packedWidth}});
}

std::string stateKernel(std::string name, GdnStateFormat format) {
  return format == GdnStateFormat::BFloat16 ? name + "_bf16_state" : name;
}

uint64_t packedBytes(DeltaProductShape shape, uint64_t rows) {
  return rowBytes(rows, shape.packedWidth, shape.packedValues(), 2);
}
uint64_t hiddenBytes(DeltaProductShape shape, uint64_t rows) { return rows * shape.outputWidth() * 2; }
// One layer's carried convolution rows, and its recurrent state.
uint64_t carriedBytes(DeltaProductShape shape) {
  return uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.channels() * 2;
}
uint64_t recurrentBytes(DeltaProductShape shape, GdnStateFormat format) {
  return uint64_t{shape.outputWidth()} * DELTA_PRODUCT_KEY * elementBytes(format);
}
// One layer's cached state: its codes, or the state as it is.
StateCodecShape cachedShape(DeltaProductShape shape, GdnStateFormat format, bool codes) {
  const uint64_t running = recurrentBytes(shape, format),
                 coded = state_codec_layer_bytes(shape.outputWidth(), DELTA_PRODUCT_KEY);
  return {1, shape.outputWidth(), DELTA_PRODUCT_KEY, running, codes ? coded : running, format};
}
// The bytes of a cell to the end of `layer`, whose recurrent layers are `strideBytes` apart.
uint64_t cellBytes(DeltaProductShape shape, GdnStateStrides state, uint32_t layer, uint64_t strideBytes,
                   uint64_t layerBytes) {
  return std::max(uint64_t{layer} * state.convolutionLayerBytes + carriedBytes(shape),
                  state.convolutionStateBytes + uint64_t{layer} * strideBytes + layerBytes);
}

void requireShape(DeltaProductShape shape) {
  if (!shape.valid()) throw std::invalid_argument("invalid delta product shape");
}

void requireWeights(const DeltaProductWeights &weights, DeltaProductShape shape) {
  requireBytes(weights.convolution, uint64_t{shape.channels()} * SPLASH_GDN_CONVOLUTION_TAPS * 2,
               "delta product convolution weight");
  requireBytes(weights.decay, uint64_t{shape.heads} * sizeof(float), "delta product decay weight");
  requireBytes(weights.timeBias, uint64_t{shape.heads} * sizeof(float), "delta product time bias");
  if (!weights.norm.float32 || weights.norm.epsilon != SPLASH_RMS_EPSILON_E5)
    throw std::invalid_argument("a delta product's norm is F32, of epsilon 1e-5");
  requireBytes(weights.norm.buffer, weights.norm.bytes(shape.outputWidth()), "delta product norm weight");
}

} // namespace

void DeltaProduct::addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                              const DeltaProductPrefillBuffers &buffers, const DeltaProductWeights &weights,
                              DeltaProductShape shape, uint32_t tokens, GdnStateFormat state,
                              std::span<const GdnPrefillCapture> captures, bool codes, MatmulLanes lanes) {
  requireShape(shape);
  requireWeights(weights, shape);
  if (!tokens || !validFormat(state)) throw std::invalid_argument("invalid delta product prefill geometry");
  requireBytes(buffers.packed, packedBytes(shape, tokens), "delta product packed");
  requireBytes(buffers.convolutionIn, carriedBytes(shape), "delta product convolution state");
  requireBytes(buffers.convolutionOut, carriedBytes(shape), "delta product next convolution state");
  requireBytes(buffers.recurrentIn, recurrentBytes(shape, state), "delta product recurrent state");
  requireBytes(buffers.recurrentOut, recurrentBytes(shape, state), "delta product next recurrent state");
  requireBytes(buffers.outputs, hiddenBytes(shape, tokens), "delta product output");
  if (buffers.firstRead >= tokens) throw std::invalid_argument("a delta product outputs no row");
  const uint32_t readRows = tokens - buffers.firstRead;
  requireBytes(buffers.hidden, hiddenBytes(shape, readRows), "delta product hidden");
  requireBytes(buffers.keyBlocks, workspace(shape, tokens).keyBlocks, "delta product key block");
  const StateCodecShape cached = cachedShape(shape, state, codes);
  uint32_t previous = 0;
  for (const GdnPrefillCapture &capture : captures) {
    if (capture.tokens <= previous || capture.tokens > tokens)
      throw std::invalid_argument("delta product captures are not ascending within its rows");
    previous = capture.tokens;
    if (capture.tokens < tokens)
      requireBytes(capture.convolution, carriedBytes(shape), "delta product captured convolution state");
    requireBytes(capture.recurrent, cached.codesLayerBytes, "delta product captured recurrent state");
  }
  const bool accelerators = lanes == MatmulLanes::Quads;
  const std::string blocksKernel =
      stateKernel(accelerators ? "delta_product_blocks" : "delta_product_blocks_alu", state);
  const uint32_t scans = shape.outputWidth() / (accelerators ? kScanRows : kScanAluRows);
  metal::MetalBuffer convolution = buffers.convolutionIn, recurrent = buffers.recurrentIn;
  // A capture ends a run too. A scan's threadgroup loads its state before it stores it, so runs continue in place.
  for (uint32_t begin = 0; begin < tokens;) {
    const GdnPrefillCapture *capture = captures.empty() ? nullptr : &captures.front();
    const uint32_t end = capture ? capture->tokens : tokens, count = end - begin;
    const metal::MetalBuffer convolutionOut = end < tokens ? capture->convolution : buffers.convolutionOut;
    const metal::MetalBuffer packed =
        backend.view(buffers.packed, uint64_t{begin} * shape.packedWidth * 2, packedBytes(shape, count));
    const metal::MetalBuffer outputs =
        backend.view(buffers.outputs, hiddenBytes(shape, begin), hiddenBytes(shape, count));
    // Each dispatch scans the run that the one before it solved.
    constexpr uint32_t Run = DELTA_PRODUCT_RUN_TOKENS, Block = DELTA_PRODUCT_BLOCK_TOKENS;
    for (uint32_t first = 0; first < count + Run; first += Run) {
      const uint32_t blocks = (std::min(count - std::min(first, count), Run) + Block - 1) / Block;
      graph.add(blocksKernel,
                {packed, weights.convolution, convolution, convolutionOut, weights.decay, weights.timeBias,
                 buffers.keyBlocks, recurrent, buffers.recurrentOut, outputs},
                DeltaProductPrefillParams{count, first}, {(first ? scans : 0) + shape.heads * blocks, 1, 1},
                {kBlockThreads, 1, 1});
      specialize(graph, shape);
      if (first) recurrent = buffers.recurrentOut;
    }
    if (capture) {
      if (codes) StateCodec::addQuantize(graph, buffers.recurrentOut, capture->recurrent, cached);
      else StateCodec::addCopy(graph, buffers.recurrentOut, capture->recurrent, cached);
      captures = captures.subspan(1);
    }
    convolution = convolutionOut;
    begin = end;
  }
  const uint32_t rowTasks = (shape.outputWidth() - 1) / DELTA_PRODUCT_GATE_VALUES + 1;
  const GDNGatePrefillParams params{0, readRows};
  const metal::DispatchSize groups{(uint64_t{readRows} * rowTasks - 1) / kGateSimdgroups + 1, 1, 1},
      threads{32 * kGateSimdgroups, 1, 1};
  const metal::MetalBuffer outputs =
      backend.view(buffers.outputs, hiddenBytes(shape, buffers.firstRead), hiddenBytes(shape, readRows));
  const metal::MetalBuffer packed = backend.view(
      buffers.packed, uint64_t{buffers.firstRead} * shape.packedWidth * 2, packedBytes(shape, readRows));
  graph.add("delta_product_gate", {outputs, packed, weights.norm.buffer, buffers.hidden}, params, groups, threads);
  specialize(graph, shape);
}

PreparedInput DeltaProduct::addDecode(metal::CommandGraph &graph, const DeltaProductDecodeBuffers &buffers,
                                      const DeltaProductWeights &weights, DeltaProductShape shape, uint32_t layer,
                                      GdnStateStrides state, LinearInput input) {
  requireShape(shape);
  requireWeights(weights, shape);
  const auto lanes = static_cast<uint32_t>(buffers.pendingPaths.size());
  requireStepRows({lanes, buffers.rows, buffers.laneCap});
  if (!state.valid()) throw std::invalid_argument("invalid delta product decode state");
  const uint32_t rows = buffers.rows;
  requireBytes(buffers.packed, packedBytes(shape, rows), "delta product packed");
  requireBytes(buffers.hidden, hiddenBytes(shape, rows), "delta product hidden");
  requireBytes(buffers.tree, uint64_t{rows} * sizeof(SplashTreeRow), "delta product tree rows");
  requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "delta product lane rows");
  GDNDecodeBatchParams params{0,
                              layer,
                              state.convolutionLayerBytes,
                              state.recurrentLayerBytes,
                              state.convolutionStateBytes,
                              {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t path = buffers.pendingPaths[lane];
    // A pending path starts with a step's anchor.
    if ((path && !(path & 1)) || path >> SPLASH_TARGET_VERIFY_ROWS)
      throw std::invalid_argument("invalid delta product decode tape");
    params.pending_path[lane] = path;
  }
  const uint64_t cell =
      cellBytes(shape, state, layer, state.recurrentLayerBytes, recurrentBytes(shape, state.format));
  const uint64_t tape = (uint64_t{layer} + 1) * tapeLayerBytes(shape);
  requireLaneTable(buffers.states, lanes,
                   {{cell, "delta product current state"},
                    {cell, "delta product next state"},
                    {tape, "delta product pending tape"},
                    {tape, "delta product step tape"}});
  metal::BufferList bindings{buffers.packed, weights.convolution, weights.decay, weights.timeBias,
                             weights.norm.buffer, buffers.hidden, buffers.tree, buffers.laneRows};
  const bool prepare = input != LinearInput::Plain;
  if (prepare) {
    requireTableScratch(buffers.linearScratch, input, shape.outputWidth(), rows);
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  }
  graph.add(stateKernel(std::string("delta_product_decode") + tableSuffix(input), state.format), std::move(bindings),
            params, {shape.heads, lanes, 1}, {32 * SPLASH_GDN_DECODE_SIMDGROUPS, 1, 1});
  specialize(graph, shape);
  graph.addresses(buffers.states, true);
  if (!prepare) return {};
  return {buffers.hidden, input};
}

void DeltaProduct::addFold(metal::CommandGraph &graph, const GdnFoldBuffers &buffers, DeltaProductShape shape,
                           uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                           bool codes) {
  requireShape(shape);
  const uint64_t cached = cachedShape(shape, state.format, codes).codesLayerBytes;
  if (!layers || !rows || rows > SPLASH_TARGET_VERIFY_ROWS || !state.valid() || codesLayerBytes < cached)
    throw std::invalid_argument("invalid delta product fold geometry");
  requireBytes(buffers.tape, layers * tapeLayerBytes(shape), "delta product tape");
  requireBytes(buffers.retainedRows, sizeof(uint32_t), "delta product retained rows");
  requireBytes(buffers.state,
               cellBytes(shape, state, layers - 1, state.recurrentLayerBytes, recurrentBytes(shape, state.format)),
               "delta product state");
  // The cached cell keeps the lane cell's convolution rows where they are.
  requireBytes(buffers.fold, cellBytes(shape, state, layers - 1, codesLayerBytes, cached),
               "delta product folded state");
  graph.add(stateKernel(codes ? "delta_product_fold" : "delta_product_fold_exact", state.format),
            {buffers.state, buffers.fold, buffers.tape, buffers.retainedRows},
            GDNFoldParams{state.convolutionLayerBytes, state.recurrentLayerBytes, state.convolutionStateBytes,
                          codesLayerBytes, rows, 0},
            {shape.heads, layers, 1}, {32 * SPLASH_GDN_DECODE_SIMDGROUPS, 1, 1});
  specialize(graph, shape);
}

} // namespace splash::ops
