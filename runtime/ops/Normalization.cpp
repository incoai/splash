#include "Normalization.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/BufferExtent.hpp"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace splash::ops {

namespace {

// The kernels are compiled for each of SPLASH_RMS_EPSILONS (metal/abi/ExecutionGeometry.h).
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
                             uint32_t rows, float epsilon, FloatOutput outputElement, FloatOutput inputElement) {
  // The weights are requireLayer's, which their owner checks once.
  requireBytes(input, uint64_t{rows} * width * elementBytes(inputElement), "norm input");
  requireBytes(output, uint64_t{rows} * width * elementBytes(outputElement), "norm output");
  const bool bf16Rows = inputElement == FloatOutput::BFloat16;
  if (bf16Rows && outputElement == FloatOutput::Float32)
    throw std::invalid_argument("a layer norm writes fp32 rows of fp32 rows alone");
  graph.add(bf16Rows                                 ? "norm_layer_bf16_input"
            : outputElement == FloatOutput::Float32 ? "norm_layer_f32"
                                                    : "norm_layer",
            {input, weights.weight, weights.bias, output}, LayerNormParams{width, epsilon}, {rows, 1, 1});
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
  const std::string rowsSuffix =
      !floatInput ? "" : output.element == FloatOutput::Float32 ? "_f32_rows" : "_f32_input";
  if (layout != LinearInput::Plain) {
    requireTableScratch(scratch, layout, width, rows);
    graph.add(normKernel(std::string("norm_rms") + tableSuffix(layout) + "_decode" + rowsSuffix, weight, width),
              {std::move(input.buffer), weight.buffer, output.buffer, scratch.input, scratch.sums}, width,
              {rows, 1, 1});
    return {std::move(output.buffer), layout};
  }
  // The staged kernel is compiled for bf16 rows and SPLASH_RMS_EPSILON alone.
  if (!floatInput && weight.epsilon == SPLASH_RMS_EPSILON && rows <= SPLASH_STAGED_NORM_ROWS &&
      width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0)
    graph.add(normKernel("norm_rms_staged", weight, width), {std::move(input.buffer), weight.buffer, output.buffer},
              width, {rows, 1, 1}, {SPLASH_STAGED_NORM_THREADS, 1, 1});
  else
    graph.add(normKernel("norm_rms" + rowsSuffix, weight, width),
              {std::move(input.buffer), weight.buffer, output.buffer}, width, {rows, 1, 1});
  return {};
}

void Normalization::addRmsResidual(metal::CommandGraph &graph, metal::MetalBuffer rows, const NormWeights &weight,
                                   metal::MetalBuffer stream, uint32_t width, uint32_t rowCount) {
  const uint64_t values = uint64_t{rowCount} * width;
  const uint64_t rowBytes = values * sizeof(uint16_t), streamBytes = values * sizeof(float);
  requireBytes(rows, rowBytes, "norm rows");
  requireBytes(stream, streamBytes, "norm stream");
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
  if ((layout == LinearInput::Int8 || layout == LinearInput::Int8G32Pairs || layout == LinearInput::Int8TilePairs ||
       layout == LinearInput::Int8TilePairsOnly || layout == LinearInput::Int8TilePairs64) &&
      width <= SPLASH_STAGED_RESIDUAL_NORM_WIDTH) {
    const bool tilePairs = layout == LinearInput::Int8TilePairs || layout == LinearInput::Int8TilePairsOnly ||
                           layout == LinearInput::Int8TilePairs64;
    const bool g32Pairs = layout == LinearInput::Int8G32Pairs;
    const uint32_t storageRows = tilePairs ? prefillStorageRows(rowCount) : matrixStorageRows(rowCount);
    const uint64_t codeBytes = gguf_prefill_int8_table_bytes(width, storageRows);
    const uint64_t scaleBytes =
        g32Pairs                                      ? uint64_t{width / GGUF_PREFILL_INT8_TILES_GROUP} * storageRows * 8u
        : layout == LinearInput::Int8TilePairs ||
              layout == LinearInput::Int8TilePairsOnly
                                                  ? gguf_int8_tiles_sums_bytes(width, storageRows)
                                                  : gguf_prefill_int8_scale_bytes(width, storageRows);
    requireBytes(scratch.input, codeBytes, "norm int8 codes");
    requireBytes(scratch.sums, scaleBytes, "norm int8 scales");
    const char *const suffix = g32Pairs                                ? "int8_g32_pairs"
                               : layout == LinearInput::Int8TilePairs  ? "int8_tile_pairs"
                               : layout == LinearInput::Int8TilePairsOnly ? "int8_tile_pairs_only"
                               : layout == LinearInput::Int8TilePairs64 ? "int8_tile_pairs64"
                                                                        : "int8";
    const std::string name =
        normKernel("norm_rms_residual" + std::string(epsilonSuffix(post.epsilon)) + "_rms_" + suffix, next, width);
    const uint32_t gridRows = tilePairs ? storageRows / 4u : g32Pairs ? storageRows : rowCount;
    graph.add(name, {std::move(rows), post.buffer, std::move(stream), next.buffer, output, scratch.input, scratch.sums},
              RmsResidualInt8Params{width, rowCount, storageRows}, {gridRows, 1, 1},
              {SPLASH_STAGED_RESIDUAL_NORM_THREADS, 1, 1});
    return {std::move(output), layout};
  }
  const LinearInput effective = layout == LinearInput::Table16 ? layout : LinearInput::Plain;
  const std::string name = normKernel("norm_rms_residual" + std::string(epsilonSuffix(post.epsilon)) + "_rms" +
                                          (effective == LinearInput::Plain ? "" : tableSuffix(effective) + std::string("_decode")),
                                      next, width);
  metal::BufferList buffers{std::move(rows), post.buffer, std::move(stream), next.buffer, output};
  if (effective != LinearInput::Plain) {
    requireTableScratch(scratch, effective, width, rowCount);
    buffers.push_back(scratch.input);
    buffers.push_back(scratch.sums);
    graph.add(name, std::move(buffers), width, {rowCount, 1, 1});
  } else {
    const uint32_t threads = width <= SPLASH_STAGED_RESIDUAL_NORM_WIDTH ? SPLASH_STAGED_RESIDUAL_NORM_THREADS : 256u;
    graph.add(name, std::move(buffers), width, {rowCount, 1, 1}, {threads, 1, 1});
  }
  return {std::move(output), effective};
}

} // namespace splash::ops
