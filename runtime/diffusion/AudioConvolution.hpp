#pragma once

#include "model/SafetensorsCheckpoint.hpp"

#include <simd/simd.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

// What the audio VAE's encoder and decoder are made of: convolutions over the
// rows of a sound, fp32 [row][column], and the snake activations before them,
// on the CPU's cores.
namespace splash::diffusion {

using AudioRows = std::unique_ptr<float[]>;
[[nodiscard]] inline AudioRows allocateAudioRows(uint64_t values) {
  return std::make_unique_for_overwrite<float[]>(values);
}

// x + amplitude sin^2(frequency x). The sine, or its negative, is within
// 1.3e-7: that of the angle less its nearest multiple of pi, which is
// subtracted in three parts to lose none of its digits.
[[nodiscard]] inline simd_float8 snake(simd_float8 x, simd_float8 frequency, simd_float8 amplitude) {
  const simd_float8 angle = frequency * x, turns = simd::rint(angle * 0.318309886f);
  const simd_float8 r = angle - turns * 3.140625f - turns * 9.67502594e-4f - turns * 1.50995799e-7f, square = r * r;
  const simd_float8 sine =
      r + r * square *
              (-0.166666597f + square * (8.33307858e-3f + square * (-1.98106907e-4f + square * 2.60831598e-6f)));
  return x + amplitude * sine * sine;
}

// Writes rows [first, first + count) of the activation of `rows` rows.
using AudioActivation =
    std::function<void(const float *input, uint32_t rows, uint32_t first, uint32_t count, float *output)>;

// output[n] = bias + sum over taps of input[stride n + dilation tap - before]
// weights[tap], over rows, with zeros past both ends.
struct AudioConvolution final {
  uint32_t inputs = 0, outputs = 0, taps = 0, dilation = 1, stride = 1;
  std::vector<float> weights, bias;  // [tap][input][output], [output]
  // The taps lie around the `stride` rows that an output row stands for.
  [[nodiscard]] uint32_t before() const noexcept { return (taps - stride + 1) / 2 * dilation; }
};
// `outputs`: 0 for as many as the checkpoint gives it; a bias it does not give
// is zero.
[[nodiscard]] AudioConvolution loadAudioConvolution(const model::SafetensorsCheckpoint &checkpoint,
                                                    const std::string &name, uint32_t inputs, uint32_t outputs,
                                                    uint32_t taps, uint32_t dilation = 1, uint32_t stride = 1);

// output = residual + convolution(activation(input)), without the parts that
// are not there. The output may take the residual's place.
struct AudioPass final {
  const AudioActivation *activation;
  const AudioConvolution *convolution;
  const float *input, *residual;
  float *output;
};
// Runs passes over `rows` input rows each, whole strides of them. Their
// convolutions have one stride and as many outputs.
void runAudioPasses(std::span<const AudioPass> passes, uint32_t rows);

} // namespace splash::diffusion
