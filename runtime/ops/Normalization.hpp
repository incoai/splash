#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Normalization.h"
#include "ops/Linear.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace splash::ops {

// The per-channel multipliers of an RMS norm as stored: bf16 in an MLX
// target and the draft, F32 in a GGUF, which keeps its norms unquantized as
// llama.cpp does. Every kernel that reads them widens them to fp32, so the type only
// selects the kernel variant that loads them (normKernel). `epsilon` is the
// norm's where its family states another than SPLASH_RMS_EPSILON (zero), as
// Muse Glimmer's 1e-5: the kernels that take a norm's epsilon run at
// runEpsilon(), and the others refuse a stated one.
struct NormWeights final {
  metal::MetalBuffer buffer;
  bool float32 = false;
  float epsilon = 0.0F;

  [[nodiscard]] constexpr float runEpsilon() const noexcept {
    return epsilon != 0.0F ? epsilon : float(SPLASH_RMS_EPSILON);
  }

  [[nodiscard]] constexpr uint64_t bytes(uint32_t width) const noexcept {
    return uint64_t{width} * (float32 ? 4 : 2);
  }
};

// The variant of kernel `name` that loads `weights`: `name` for bf16,
// `name`_f32 for F32. Throws unless the buffer holds `width` multipliers, and
// where the norm states an epsilon, unless the kernel takes it
// (`takesEpsilon`): the others run at SPLASH_RMS_EPSILON alone.
[[nodiscard]] std::string normKernel(std::string_view name, const NormWeights &weights,
                                     uint32_t width, bool takesEpsilon = false);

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
  // Also writes the consumer's `layout` table into `scratch` when it is not
  // Plain, and throws when `scratch` cannot hold it; returns what the
  // scratch then describes.
  static PreparedInput addRms(metal::CommandGraph &graph, metal::MetalBuffer input,
                              const NormWeights &weight, metal::MetalBuffer output,
                              uint32_t width, uint32_t rows,
                              LinearScratch scratch = {},
                              LinearInput layout = LinearInput::Plain);
  // Norms of `rows` rows of `width` values with an epsilon of their own
  // (metal/abi/Normalization.h), not the compiled SPLASH_RMS_EPSILON: Muse
  // Glimmer's (model/MuseGlimmer.hpp). addRmsAdd writes `residual` plus the
  // weighted RMS norm of `input`, a post norm's output added to the rows
  // before the block, and refuses weights that state another epsilon;
  // addRmsUnweighted the RMS norm without weight. The output may be the
  // input, and addRmsAdd's the residual.
  static void addRmsAdd(metal::CommandGraph &graph, metal::MetalBuffer input, const NormWeights &weight,
                        metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t width, uint32_t rows,
                        float epsilon);
  static void addRmsUnweighted(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                               uint32_t width, uint32_t rows, float epsilon);
};

} // namespace splash::ops
