#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/Linear.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {

// The per-channel multipliers of an RMS norm as stored: bf16 in an MLX
// target and the draft, F32 in a GGUF, which keeps its norms unquantized as
// llama.cpp does. Every kernel that reads them widens them to fp32, so the type only
// selects the kernel variant that loads them (normKernel). `epsilon` is that
// of the norm they scale, which its loader states: a value its kernel is
// compiled for (SPLASH_RMS_EPSILONS, metal/abi/ExecutionGeometry.h),
// SPLASH_RMS_EPSILON for every family that states no other.
struct NormWeights final {
  metal::MetalBuffer buffer;
  bool float32 = false;
  double epsilon = SPLASH_RMS_EPSILON;

  [[nodiscard]] constexpr uint64_t bytes(uint32_t width) const noexcept {
    return uint64_t{width} * (float32 ? 4 : 2);
  }
};

// The variant of kernel `name` that computes the norm of `weights`: `name`,
// then its epsilon's suffix (SPLASH_RMS_EPSILONS: none for
// SPLASH_RMS_EPSILON), then _f32 for F32 weights. Throws unless the buffer
// holds `width` multipliers, and for an epsilon no kernel is compiled for; of
// the others, a pipeline of the name exists where a source instantiates the
// kernel for them.
[[nodiscard]] std::string normKernel(std::string_view name, const NormWeights &weights,
                                     uint32_t width);
// Throws, naming `what`, unless `weights` scale a norm of SPLASH_RMS_EPSILON:
// the check of an operator whose kernels compute that epsilon alone and take
// no name from normKernel, where it takes its weights.
inline void requireDefaultEpsilon(const NormWeights &weights, std::string_view what) {
  if (weights.epsilon != SPLASH_RMS_EPSILON)
    throw std::invalid_argument("the " + std::string(what) + " is of another epsilon than its kernels compute");
}

// A producer's RMS norm epilogue (kernels/common/rms_norm_epilogue.h): the
// weighted RMS norm, with `weights`, of the bf16 rows a projection or combine
// writes, which the last of its output tiles to finish writes into `output`
// (bf16 rows, as addRms writes them): the norm's dispatch fewer. `partials`
// and `counter` are its scratch, which a step's dispatches share one after
// another: a float a tile and row, and a counter at zero before and after.
struct RmsNormEpilogue final {
  NormWeights weights;
  metal::MetalBuffer output;
  metal::MetalBuffer partials;
  metal::MetalBuffer counter;

  // The bytes of the partials of `tiles` tiles of `rows` rows, and of the
  // counter.
  [[nodiscard]] static constexpr uint64_t partialsBytes(uint32_t tiles, uint32_t rows) noexcept {
    return uint64_t{tiles} * rows * sizeof(float);
  }
  static constexpr uint64_t kCounterBytes = sizeof(uint32_t);
  // The parameters of a producer of `tiles` output tiles of `rows` rows of
  // `width` values, each buffer checked to hold them; throws otherwise.
  [[nodiscard]] RmsNormEpilogueParams params(uint32_t rows, uint32_t width, uint32_t tiles) const;
  // Its bindings, in the kernels' order: partials, counter, weights, output.
  [[nodiscard]] std::array<metal::MetalBuffer, 4> bindings() const { return {partials, counter, weights.buffer, output}; }
};

// The rows a norm reads or writes: bf16, or fp32 rows of a residual stream
// held in fp32 (QwenTargetDimensions::residualElement), each convertible from
// a buffer of bf16 rows.
struct NormRows final {
  metal::MetalBuffer buffer;
  FloatOutput element = FloatOutput::BFloat16;

  NormRows(metal::MetalBuffer rows, FloatOutput type = FloatOutput::BFloat16) // NOLINT(google-explicit-constructor)
      : buffer(std::move(rows)), element(type) {}
};

// The norm the next sublayer reads of a residual stream, which the post norm
// before it writes in its dispatch (Normalization::addRmsResidualRms): its
// weights, its bf16 rows and its consumer's table in `scratch` where `layout`
// is not Plain.
struct NextNorm final {
  NormWeights weights;
  metal::MetalBuffer output;
  LinearScratch scratch{};
  LinearInput layout = LinearInput::Plain;
};

// The norm that ends a sublayer on its residual (Normalization::
// addRmsResidual, Muse Glimmer's post norms): its weights, the bf16 rows the
// sublayer's last projection writes, without its residual, for it, and where
// given the norm the next sublayer reads of the stream, which it then writes
// too.
struct PostNorm final {
  NormWeights weights;
  metal::MetalBuffer rows;
  std::optional<NextNorm> next{};
};

// A LayerNorm's bf16 weight and bias of every column.
struct LayerNormWeights final {
  metal::MetalBuffer weight;
  metal::MetalBuffer bias;
};

class Normalization final {
public:
  // A LayerNorm's contract, which its owner checks once, where it takes the
  // weights: a bf16 weight and bias of each of `width` columns. Throws,
  // naming `name`, otherwise.
  static void requireLayer(const LayerNormWeights &weights, uint32_t width, const std::string &name);
  // LayerNorm with bias of `rows` fp32 rows of `width`, a tower's residual
  // stream, into bf16 rows: (x - mean) / sqrt(variance + epsilon) * weight +
  // bias, the mean and variance fp32 over the row, of weights requireLayer
  // took. Into fp32 rows instead with outputElement Float32, which may be the
  // input's own (the LayerNorm that starts Inkling 2's tower's residual
  // stream).
  static void addLayer(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                       const LayerNormWeights &weights, const metal::MetalBuffer &output, uint32_t width,
                       uint32_t rows, float epsilon, FloatOutput outputElement = FloatOutput::BFloat16);
  // Unpacked FP32 activations and weights with a checkpoint's runtime epsilon.
  static void addRmsWithEpsilon(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                               metal::MetalBuffer output, uint32_t width, uint32_t rows, float epsilon,
                               FloatOutput destination, bool bfloat16Input = false);
  // The weighted RMS norm of `rows` rows of `width` of `input` into
  // `output`: bf16 rows into bf16 rows, fp32 rows of a residual stream into
  // bf16 rows, the projections' input, or into fp32 rows, which may be the
  // input's own (Muse Glimmer's token norm). Also writes the consumer's
  // `layout` table into `scratch` when it is not Plain (bf16 output alone),
  // and throws when `scratch` cannot hold it; returns what the scratch then
  // describes.
  static PreparedInput addRms(metal::CommandGraph &graph, NormRows input, const NormWeights &weight,
                              NormRows output, uint32_t width, uint32_t rows, LinearScratch scratch = {},
                              LinearInput layout = LinearInput::Plain);
  // The norm that ends a sublayer on its residual: each of `rowCount` bf16
  // rows of `width` in `rows`, a projection's output written without its
  // residual, normed and scaled by `weight`, added to its row of `stream`,
  // the fp32 residual stream, in place: the stream is never rounded. `rows`
  // holds none of the stream's bytes.
  static void addRmsResidual(metal::CommandGraph &graph, metal::MetalBuffer rows, const NormWeights &weight,
                             metal::MetalBuffer stream, uint32_t width, uint32_t rowCount);
  // addRmsResidual, then the norm the next sublayer reads of the stream
  // (addRms of its fp32 rows into bf16 `output`, with `layout`'s table in
  // `scratch` where it is not Plain), in one dispatch that reads each row
  // once: `post` scales the rows' norm, `next` the stream's, both of one
  // weight type, at a width of whole 64-column spans. Returns what the
  // scratch then describes, as addRms does.
  static PreparedInput addRmsResidualRms(metal::CommandGraph &graph, metal::MetalBuffer rows, const NormWeights &post,
                                         metal::MetalBuffer stream, const NormWeights &next,
                                         metal::MetalBuffer output, uint32_t width, uint32_t rowCount,
                                         LinearScratch scratch = {}, LinearInput layout = LinearInput::Plain);
};

} // namespace splash::ops
