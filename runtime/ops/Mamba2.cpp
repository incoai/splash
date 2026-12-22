#include "ops/Mamba2.hpp"

#include "metal/abi/Mamba2.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

constexpr uint32_t kMamba2HeadThreads = 128u;
constexpr uint32_t kMamba2NormThreads = 256u;

std::string_view requireCompiled(const Mamba2Shape &shape) {
  const std::string_view suffix = shape.compiledSuffix();
  if (suffix.empty()) throw std::invalid_argument("unsupported Mamba-2 shape");
  return suffix;
}

void validateWeights(const Mamba2Weights &weights, const Mamba2Shape &shape) {
  const uint64_t convDim = shape.convolutionDimension();
  requireBytes(weights.convolution, convDim * SPLASH_GDN_CONVOLUTION_TAPS * sizeof(float), "Mamba-2 conv weight");
  requireBytes(weights.convolutionBias, convDim * sizeof(float), "Mamba-2 conv bias");
  requireBytes(weights.a, uint64_t{shape.heads} * sizeof(float), "Mamba-2 A");
  requireBytes(weights.dtBias, uint64_t{shape.heads} * sizeof(float), "Mamba-2 dt bias");
  requireBytes(weights.d, uint64_t{shape.heads} * sizeof(float), "Mamba-2 D");
  requireBytes(weights.norm, uint64_t{shape.innerSize()} * sizeof(float), "Mamba-2 norm");
}

} // namespace

std::string_view Mamba2Shape::compiledSuffix() const noexcept {
  if (groups == 8 && heads == 64 && headDimension == 64 && stateDimension == 128) return "g8_h64";
  return {};
}

uint64_t mamba2TapeLayerBytes(const Mamba2Shape &shape) {
  requireCompiled(shape);
  return mamba2_tape_layer_bytes(shape.convolutionDimension(), shape.bxWidth(), shape.heads);
}

void Mamba2::addPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &packed, const Mamba2Weights &weights,
                        const Mamba2PrefillStates &states, const metal::MetalBuffer &y, uint32_t rowBegin,
                        uint32_t tokens, const Mamba2Shape &shape) {
  const std::string suffix(requireCompiled(shape));
  if (!tokens) throw std::invalid_argument("Mamba-2 prefill requires positive tokens");
  validateWeights(weights, shape);
  const uint64_t endRow = uint64_t{rowBegin} + tokens;
  requireBytes(packed, endRow * shape.packedWidth() * sizeof(uint16_t), "Mamba-2 packed input");
  requireBytes(y, endRow * shape.innerSize() * sizeof(float), "Mamba-2 output");
  const uint64_t convStateBytes = uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension() * 2;
  const uint64_t recStateBytes = uint64_t{shape.heads} * shape.headDimension * shape.stateDimension * sizeof(float);
  requireBytes(states.convolutionIn, convStateBytes, "Mamba-2 conv state in");
  requireBytes(states.convolutionOut, convStateBytes, "Mamba-2 conv state out");
  requireBytes(states.recurrentIn, recStateBytes, "Mamba-2 recurrent state in");
  requireBytes(states.recurrentOut, recStateBytes, "Mamba-2 recurrent state out");
  graph.add("prefill_mamba2_" + suffix,
            {packed, weights.convolution, weights.convolutionBias, states.convolutionIn, states.recurrentIn,
             states.convolutionOut, states.recurrentOut, weights.a, weights.dtBias, weights.d, y},
            Mamba2PrefillParams{rowBegin, tokens}, {shape.heads, 1, 1}, {kMamba2HeadThreads, 1, 1});
}

void Mamba2::addDecode(metal::CommandGraph &graph, const metal::MetalBuffer &packed, const Mamba2Weights &weights,
                       const LaneTable &states, std::span<const uint32_t> pendingPaths, const metal::MetalBuffer &y,
                       const metal::MetalBuffer &laneRows, uint32_t totalRows, uint32_t layer,
                       const GdnStateStrides &strides, const Mamba2Shape &shape) {
  const std::string suffix(requireCompiled(shape));
  const auto lanes = static_cast<uint32_t>(pendingPaths.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || totalRows < lanes)
    throw std::invalid_argument("invalid Mamba-2 decode batch");
  if (strides.format != GdnStateFormat::Float32) throw std::invalid_argument("Mamba-2 state requires FP32");
  validateWeights(weights, shape);
  requireBytes(packed, uint64_t{totalRows} * shape.packedWidth() * sizeof(uint16_t), "Mamba-2 packed input");
  requireBytes(y, uint64_t{totalRows} * shape.innerSize() * sizeof(float), "Mamba-2 output");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "Mamba-2 lane rows");
  // Each lane's cells reach the end of layer `layer`'s state, and their tapes
  // the end of its tape.
  const uint64_t cellBytes = strides.convolutionStateBytes + (uint64_t{layer} + 1) * strides.recurrentLayerBytes;
  const uint64_t tapeBytes = (uint64_t{layer} + 1) * mamba2TapeLayerBytes(shape);
  requireLaneTable(states, lanes,
                   {{cellBytes, "Mamba-2 current state"},
                    {cellBytes, "Mamba-2 next state"},
                    {tapeBytes, "Mamba-2 pending tape"},
                    {tapeBytes, "Mamba-2 step tape"}});
  GDNDecodeBatchParams params{};
  params.layer = layer;
  params.conv_layer_bytes = strides.convolutionLayerBytes;
  params.recurrent_layer_bytes = strides.recurrentLayerBytes;
  params.convolution_state_bytes = strides.convolutionStateBytes;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    // A pending path holds rows of a step, its anchor's first.
    const uint32_t path = pendingPaths[lane];
    if ((path && !(path & 1)) || path >> SPLASH_TARGET_VERIFY_ROWS)
      throw std::invalid_argument("invalid Mamba-2 pending path");
    params.pending_path[lane] = path;
  }
  graph.add("decode_mamba2_" + suffix,
            {packed, weights.convolution, weights.convolutionBias, weights.a, weights.dtBias, weights.d, y, laneRows},
            params, {shape.heads, lanes, 1}, {kMamba2HeadThreads, 1, 1});
  graph.addresses(states, true);
}

void Mamba2::addFold(metal::CommandGraph &graph, const metal::MetalBuffer &stateIn, const metal::MetalBuffer &tape,
                     const metal::MetalBuffer &stateOut, uint32_t rows, uint32_t layers, const GdnStateStrides &strides, const Mamba2Shape &shape) {
  const std::string suffix(requireCompiled(shape));
  if (!layers || rows > SPLASH_TARGET_VERIFY_ROWS) throw std::invalid_argument("invalid Mamba-2 fold");
  if (strides.format != GdnStateFormat::Float32) throw std::invalid_argument("Mamba-2 state requires FP32");
  const uint64_t cellBytes = strides.convolutionStateBytes + uint64_t{layers} * strides.recurrentLayerBytes;
  requireBytes(stateIn, cellBytes, "Mamba-2 fold state in");
  requireBytes(stateOut, cellBytes, "Mamba-2 fold state out");
  requireBytes(tape, uint64_t{layers} * mamba2TapeLayerBytes(shape), "Mamba-2 fold tape");
  const GDNFoldParams params{strides.convolutionLayerBytes,
                             strides.recurrentLayerBytes,
                             strides.convolutionStateBytes,
                             strides.recurrentLayerBytes,
                             rows,
                             0u};
  graph.add("fold_mamba2_" + suffix, {stateIn, tape, stateOut}, params, {shape.heads, layers, 1},
            {kMamba2HeadThreads, 1, 1});
}

void Mamba2::addGroupNorm(metal::CommandGraph &graph, const metal::MetalBuffer &y, const metal::MetalBuffer &norm,
                          const metal::MetalBuffer &hidden, uint32_t rows, float epsilon, const Mamba2Shape &shape) {
  const std::string suffix(requireCompiled(shape));
  if (!rows) throw std::invalid_argument("Mamba-2 group norm requires positive rows");
  requireBytes(y, uint64_t{rows} * shape.innerSize() * sizeof(float), "Mamba-2 group norm input");
  requireBytes(norm, uint64_t{shape.innerSize()} * sizeof(float), "Mamba-2 group norm weights");
  requireBytes(hidden, uint64_t{rows} * shape.innerSize() * sizeof(uint16_t), "Mamba-2 group norm output");
  graph.add("mamba2_group_norm_" + suffix, {y, norm, hidden}, Mamba2NormParams{epsilon}, {shape.groups, rows, 1},
            {kMamba2NormThreads, 1, 1});
}

} // namespace splash::ops
