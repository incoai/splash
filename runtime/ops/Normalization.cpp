#include "Normalization.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/BufferExtent.hpp"

#include <utility>
#include <stdexcept>

namespace splash::ops {

std::string normKernel(std::string_view name, const NormWeights &weights, uint32_t width, bool takesEpsilon) {
  requireBytes(weights.buffer, weights.bytes(width), "norm weight");
  if (weights.epsilon != float(SPLASH_RMS_EPSILON) && !takesEpsilon)
    throw std::invalid_argument(std::string(name) + " runs at the default epsilon, not at " +
                                std::to_string(weights.epsilon));
  return std::string(name) + (weights.float32 ? "_f32" : "");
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
  requireBytes(output, uint64_t{rows} * width * sizeof(uint16_t), "RMS norm epilogue output");
  requireBytes(partials, partialsBytes(tiles, rows), "RMS norm epilogue partials");
  requireBytes(counter, kCounterBytes, "RMS norm epilogue counter");
  if (weights.epsilon != float(SPLASH_RMS_EPSILON))
    throw std::invalid_argument("an RMS norm epilogue runs at the default epsilon alone");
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
    graph.add(normKernel(std::string("norm_rms") + tableSuffix(layout) + "_decode", weight, width, true),
              {input, weight.buffer, output, scratch.input, scratch.sums},
              LayerNormParams{width, weight.epsilon}, {rows, 1, 1});
    return {std::move(output), layout};
  }
  // The staged norm runs at SPLASH_RMS_EPSILON alone.
  if (rows <= SPLASH_STAGED_NORM_ROWS && width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0 &&
      weight.epsilon == float(SPLASH_RMS_EPSILON))
    graph.add(normKernel("norm_rms_staged", weight, width), {std::move(input), weight.buffer, output},
              width, {rows, 1, 1}, {SPLASH_STAGED_NORM_THREADS, 1, 1});
  else
    graph.add(normKernel("norm_rms", weight, width, true), {std::move(input), weight.buffer, output},
              LayerNormParams{width, weight.epsilon}, {rows, 1, 1});
  return {};
}

namespace {

LayerNormParams epsilonParams(uint32_t width, float epsilon) {
  if (!width || !(epsilon >= 0.0F)) throw std::invalid_argument("an epsilon norm needs a width and an epsilon");
  return {width, epsilon};
}

} // namespace

void Normalization::addRmsAdd(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                              metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t width, uint32_t rows,
                              float epsilon) {
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(residual, bytes, "norm residual");
  requireBytes(output, bytes, "norm output");
  if (weight.epsilon != epsilon)
    throw std::invalid_argument("norm_rms_add runs at " + std::to_string(epsilon) + ", not at its weights' " +
                                std::to_string(weight.epsilon));
  graph.add(normKernel("norm_rms_add", weight, width, true),
            {std::move(input), weight.buffer, std::move(residual), std::move(output)}, epsilonParams(width, epsilon),
            {rows, 1, 1}, {SPLASH_NORM_THREADS, 1, 1});
}

void Normalization::addRmsUnweighted(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                                     uint32_t width, uint32_t rows, float epsilon) {
  const uint64_t bytes = uint64_t{rows} * width * 2;
  requireBytes(input, bytes, "norm input");
  requireBytes(output, bytes, "norm output");
  graph.add("norm_rms_unweighted", {std::move(input), std::move(output)}, epsilonParams(width, epsilon),
            {rows, 1, 1}, {SPLASH_NORM_THREADS, 1, 1});
}

} // namespace splash::ops
