#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/Linear.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {

// An RMS norm's multipliers, bf16 or F32; `epsilon` is one of SPLASH_RMS_EPSILONS (metal/abi/ExecutionGeometry.h).
struct NormWeights final {
  metal::MetalBuffer buffer;
  bool float32 = false;
  double epsilon = SPLASH_RMS_EPSILON;

  [[nodiscard]] constexpr uint64_t bytes(uint32_t width) const noexcept {
    return uint64_t{width} * (float32 ? 4 : 2);
  }
};

// `name`, its epsilon's suffix, then _f32 for F32 weights; throws unless the buffer holds `width` multipliers of a
// compiled epsilon.
[[nodiscard]] std::string normKernel(std::string_view name, const NormWeights &weights,
                                     uint32_t width);
// For kernels that compute SPLASH_RMS_EPSILON alone and take no name from normKernel.
inline void requireDefaultEpsilon(const NormWeights &weights, std::string_view what) {
  if (weights.epsilon != SPLASH_RMS_EPSILON)
    throw std::invalid_argument("the " + std::string(what) + " is of another epsilon than its kernels compute");
}

// The rows a norm reads or writes: bf16, or fp32 rows of a residual stream.
struct NormRows final {
  metal::MetalBuffer buffer;
  FloatOutput element = FloatOutput::BFloat16;

  NormRows(metal::MetalBuffer rows, FloatOutput type = FloatOutput::BFloat16) // NOLINT(google-explicit-constructor)
      : buffer(std::move(rows)), element(type) {}
};

// The next sublayer's norm of a residual stream, written in the dispatch of the post norm before it.
struct NextNorm final {
  NormWeights weights;
  metal::MetalBuffer output;
  LinearScratch scratch{};
  LinearInput layout = LinearInput::Plain;
};

// The norm that ends a sublayer on its residual; `rows` are its last projection's, without the residual.
struct PostNorm final {
  NormWeights weights;
  metal::MetalBuffer rows;
  std::optional<NextNorm> next{};
};

struct LayerNormWeights final {
  metal::MetalBuffer weight;
  metal::MetalBuffer bias;
};

class Normalization final {
public:
  // Throws, naming `name`, unless both weights hold `width` bf16 columns.
  static void requireLayer(const LayerNormWeights &weights, uint32_t width, const std::string &name);
  // (x - mean) / sqrt(variance + epsilon) * weight + bias; Float32 output of Float32 rows may be in place.
  static void addLayer(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                       const LayerNormWeights &weights, const metal::MetalBuffer &output, uint32_t width,
                       uint32_t rows, float epsilon, FloatOutput outputElement = FloatOutput::BFloat16,
                       FloatOutput inputElement = FloatOutput::Float32);
  // By a checkpoint's own epsilon, of fp32 weights.
  static void addRmsWithEpsilon(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                                metal::MetalBuffer output, uint32_t width, uint32_t rows, float epsilon,
                                FloatOutput destination, bool bfloat16Input = false);
  // Also writes the consumer's `layout` table into `scratch` when it is not Plain, for bf16 output alone. Fp32 output
  // may be in place.
  static PreparedInput addRms(metal::CommandGraph &graph, NormRows input, const NormWeights &weight,
                              NormRows output, uint32_t width, uint32_t rows, LinearScratch scratch = {},
                              LinearInput layout = LinearInput::Plain);
  // Adds the normed `rows` to the fp32 `stream` in place; `rows` must not alias the stream.
  static void addRmsResidual(metal::CommandGraph &graph, metal::MetalBuffer rows, const NormWeights &weight,
                             metal::MetalBuffer stream, uint32_t width, uint32_t rowCount);
  // addRmsResidual, then addRms of the stream, in one dispatch: both weights of one type, `width` a multiple of 64.
  static PreparedInput addRmsResidualRms(metal::CommandGraph &graph, metal::MetalBuffer rows, const NormWeights &post,
                                         metal::MetalBuffer stream, const NormWeights &next,
                                         metal::MetalBuffer output, uint32_t width, uint32_t rowCount,
                                         LinearScratch scratch = {}, LinearInput layout = LinearInput::Plain);
};

} // namespace splash::ops
