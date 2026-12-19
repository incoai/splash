#include "Normalization.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "metal/abi/Hy4Forward.h"
#include "ops/BufferExtent.hpp"

#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::ops {

namespace {

// The suffix of the kernels compiled for a norm's epsilon
// (SPLASH_RMS_EPSILONS, metal/abi/ExecutionGeometry.h).
std::string_view epsilonSuffix(double epsilon) {
#define SPLASH_RMS_EPSILON_SUFFIX(compiled, type, suffix)                                                            \
  if (epsilon == (compiled)) return #suffix;
  SPLASH_RMS_EPSILONS(SPLASH_RMS_EPSILON_SUFFIX)
#undef SPLASH_RMS_EPSILON_SUFFIX
  std::ostringstream text;
  text << "no RMS norm kernel is compiled for epsilon " << epsilon;
  throw std::invalid_argument(text.str());
}

} // namespace

std::string normKernel(std::string_view name, const NormWeights &weights, uint32_t width) {
  requireBytes(weights.buffer, weights.bytes(width), "norm weight");
  return std::string(name) + std::string(epsilonSuffix(weights.epsilon)) + (weights.float32 ? "_f32" : "");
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
  // The epilogue's kernels take the weights' type as a parameter and compute
  // one epsilon.
  requireDefaultEpsilon(weights, "RMS norm epilogue's norm");
  requireBytes(weights.buffer, weights.bytes(width), "RMS norm epilogue weights");
  requireBytes(output, uint64_t{rows} * width * sizeof(uint16_t), "RMS norm epilogue output");
  requireBytes(partials, partialsBytes(tiles, rows), "RMS norm epilogue partials");
  requireBytes(counter, kCounterBytes, "RMS norm epilogue counter");
  return {rows, width, tiles, weights.float32 ? 1u : 0u};
}

PreparedInput Normalization::addRms(metal::CommandGraph &graph, NormRows input, const NormWeights &weight,
                                    NormRows output, uint32_t width, uint32_t rows, LinearScratch scratch,
                                    LinearInput layout) {
  const uint64_t values = uint64_t{rows} * width;
  requireBytes(input.buffer, values * elementBytes(input.element), "norm input");
  requireBytes(output.buffer, values * elementBytes(output.element), "norm output");
  const bool floatInput = input.element == FloatOutput::Float32;
  if (output.element == FloatOutput::Float32 && (!floatInput || layout != LinearInput::Plain))
    throw std::invalid_argument("a norm writes fp32 rows of fp32 rows alone, without a table");
  // A norm of fp32 rows names them: into bf16 rows (_f32_input), the
  // projections' input, or into fp32 rows (_f32_rows).
  const std::string rowsSuffix =
      !floatInput ? "" : output.element == FloatOutput::Float32 ? "_f32_rows" : "_f32_input";
  if (layout != LinearInput::Plain) {
    requireTableScratch(scratch, layout, width, rows);
    graph.add(normKernel(std::string("norm_rms") + tableSuffix(layout) + "_decode" + rowsSuffix, weight, width),
              {std::move(input.buffer), weight.buffer, output.buffer, scratch.input, scratch.sums}, width,
              {rows, 1, 1});
    return {std::move(output.buffer), layout};
  }
  // The staged kernel is compiled for bf16 rows and SPLASH_RMS_EPSILON alone:
  // another norm runs norm_rms at any size.
  if (!floatInput && weight.epsilon == SPLASH_RMS_EPSILON && rows <= SPLASH_STAGED_NORM_ROWS &&
      width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0)
    graph.add(normKernel("norm_rms_staged", weight, width), {std::move(input.buffer), weight.buffer, output.buffer},
              width, {rows, 1, 1}, {SPLASH_STAGED_NORM_THREADS, 1, 1});
  else
    graph.add(normKernel("norm_rms" + rowsSuffix, weight, width),
              {std::move(input.buffer), weight.buffer, output.buffer}, width, {rows, 1, 1});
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

void Normalization::addRmsResidual(metal::CommandGraph &graph, metal::MetalBuffer rows, const NormWeights &weight,
                                   metal::MetalBuffer stream, uint32_t width, uint32_t rowCount) {
  const uint64_t values = uint64_t{rowCount} * width;
  const uint64_t rowBytes = values * sizeof(uint16_t), streamBytes = values * sizeof(float);
  requireBytes(rows, rowBytes, "norm rows");
  requireBytes(stream, streamBytes, "norm stream");
  // The kernel rewrites the stream's rows: the rows it normalizes hold none
  // of their bytes, at whatever offset of their allocation they start.
  if (rows.overlaps(stream, rowBytes, streamBytes))
    throw std::invalid_argument("a norm's stream holds bytes of the rows it normalizes");
  graph.add(normKernel("norm_rms_residual", weight, width), {std::move(rows), weight.buffer, std::move(stream)},
            width, {rowCount, 1, 1});
}

PreparedInput Normalization::addRmsResidualRms(metal::CommandGraph &graph, metal::MetalBuffer rows,
                                               const NormWeights &post, metal::MetalBuffer stream,
                                               const NormWeights &next, metal::MetalBuffer output, uint32_t width,
                                               uint32_t rowCount, LinearScratch scratch, LinearInput layout) {
  const uint64_t values = uint64_t{rowCount} * width;
  const uint64_t rowBytes = values * sizeof(uint16_t), streamBytes = values * sizeof(float);
  if (width % 64 || post.float32 != next.float32)
    throw std::invalid_argument("a fused post norm takes whole 64-column spans and its norms' weights of one type");
  requireBytes(rows, rowBytes, "norm rows");
  requireBytes(stream, streamBytes, "norm stream");
  requireBytes(output, rowBytes, "norm output");
  requireBytes(post.buffer, post.bytes(width), "norm weight");
  if (rows.overlaps(stream, rowBytes, streamBytes) || output.overlaps(stream, rowBytes, streamBytes) ||
      rows.overlaps(output, rowBytes))
    throw std::invalid_argument("a norm's stream, rows and output share bytes");
  // Named for both norms: the post norm's epsilon, then the next norm's
  // kernel name as addRms gives it (its table, epsilon and weights' type).
  const std::string name = normKernel("norm_rms_residual" + std::string(epsilonSuffix(post.epsilon)) + "_rms" +
                                          (layout == LinearInput::Plain ? "" : tableSuffix(layout) + std::string("_decode")),
                                      next, width);
  std::vector<metal::MetalBuffer> buffers{std::move(rows), post.buffer, std::move(stream), next.buffer, output};
  if (layout != LinearInput::Plain) {
    requireTableScratch(scratch, layout, width, rowCount);
    buffers.push_back(scratch.input);
    buffers.push_back(scratch.sums);
  }
  graph.add(name, std::move(buffers), width, {rowCount, 1, 1});
  return {std::move(output), layout};
}

} // namespace splash::ops
