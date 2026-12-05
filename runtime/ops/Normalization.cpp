#include "Normalization.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/BufferExtent.hpp"

#include <utility>
#include <stdexcept>

namespace splash::ops {

std::string normKernel(std::string_view name, const NormWeights &weights, uint32_t width) {
  requireBytes(weights.buffer, weights.bytes(width), "norm weight");
  if (weights.float32 && weights.roundsNormalized)
    throw std::invalid_argument("a norm that rounds its normalized values has bf16 weights");
  return std::string(name) + (weights.float32 ? "_f32" : weights.roundsNormalized ? "_rounded" : "");
}

void Normalization::requireLayer(const LayerNormWeights &weights, uint32_t width, const std::string &name) {
  requireBytes(weights.weight, uint64_t{width} * 2, name + " weight");
  requireBytes(weights.bias, uint64_t{width} * 2, name + " bias");
}

void Normalization::addLayer(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                             const LayerNormWeights &weights, const metal::MetalBuffer &output, uint32_t width,
                             uint32_t rows, float epsilon, FloatOutput outputElement) {
  // The weights are requireLayer's, which their owner checks once.
  requireBytes(input, uint64_t{rows} * width * 4, "norm input");
  requireBytes(output, uint64_t{rows} * width * elementBytes(outputElement), "norm output");
  graph.add(outputElement == FloatOutput::Float32 ? "norm_layer_f32" : "norm_layer",
            {input, weights.weight, weights.bias, output}, LayerNormParams{width, epsilon}, {rows, 1, 1});
}

RmsNormEpilogueParams RmsNormEpilogue::params(uint32_t rows, uint32_t width, uint32_t tiles) const {
  if (!rows || rows > RMS_NORM_EPILOGUE_MAXIMUM_ROWS || !width || width % 4 || !tiles)
    throw std::invalid_argument("invalid RMS norm epilogue");
  requireBytes(weights.buffer, weights.bytes(width), "RMS norm epilogue weights");
  if (weights.roundsNormalized) throw std::invalid_argument("an RMS norm epilogue weights its values unrounded");
  requireBytes(output, uint64_t{rows} * width * sizeof(uint16_t), "RMS norm epilogue output");
  requireBytes(partials, partialsBytes(tiles, rows), "RMS norm epilogue partials");
  requireBytes(counter, kCounterBytes, "RMS norm epilogue counter");
  return {rows, width, tiles, weights.float32 ? 1u : 0u};
}

PreparedInput Normalization::addRms(metal::CommandGraph &graph,
                                    metal::MetalBuffer input,
                                    const NormWeights &weight,
                                    metal::MetalBuffer output, uint32_t width,
                                    uint32_t rows, LinearScratch scratch,
                                    LinearInput layout) {
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(output, bytes, "norm output");
  if (layout != LinearInput::Plain) {
    requireTableScratch(scratch, layout, width, rows);
    graph.add(normKernel(std::string("norm_rms") + tableSuffix(layout) + "_decode", weight, width),
              {input, weight.buffer, output, scratch.input, scratch.sums}, width, {rows, 1, 1});
    return {std::move(output), layout};
  }
  if (rows <= SPLASH_STAGED_NORM_ROWS && width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0)
    graph.add(normKernel("norm_rms_staged", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1}, {SPLASH_STAGED_NORM_THREADS, 1, 1});
  else
    graph.add(normKernel("norm_rms", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1});
  return {};
}

} // namespace splash::ops
