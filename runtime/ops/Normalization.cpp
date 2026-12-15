#include "Normalization.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "metal/abi/Hy4Forward.h"
#include "ops/BufferExtent.hpp"

#include <utility>
#include <stdexcept>

namespace splash::ops {

std::string normKernel(std::string_view name, const NormWeights &weights, uint32_t width) {
  requireBytes(weights.buffer, weights.bytes(width), "norm weight");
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

void Normalization::addRmsWithEpsilon(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                                      metal::MetalBuffer output, uint32_t width, uint32_t rows, float epsilon,
                                      FloatOutput destination, bool bfloat16Input) {
  if (!width || !rows || !(epsilon > 0) || !weight.float32)
    throw std::invalid_argument("invalid runtime epsilon RMS norm");
  const uint64_t values = uint64_t{rows} * width;
  requireBytes(input, values * (bfloat16Input ? sizeof(uint16_t) : sizeof(float)), "runtime RMS input");
  requireBytes(weight.buffer, weight.bytes(width), "runtime RMS weights");
  requireBytes(output, values * elementBytes(destination), "runtime RMS output");
  const std::string_view pipeline = bfloat16Input ?
      (destination == FloatOutput::Float32 ? "runtime_rms_bf16_to_f32" : "runtime_rms_bf16_to_bf16") :
      (destination == FloatOutput::Float32 ? "runtime_rms_f32" : "runtime_rms_bf16");
  graph.add(std::string(pipeline),
            {std::move(input), weight.buffer, std::move(output)}, RuntimeRmsParams{width, rows, epsilon},
            {rows, 1, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

} // namespace splash::ops
