#include "diffusion/AudioConvolution.hpp"

#include "ParallelFor.hpp"
#include "diffusion/StoredWeights.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <utility>

namespace splash::diffusion {
namespace {

// A task computes about kTaskValues values, in rows for the width it has, so
// that narrow layers multiply matrices as large as wide ones do: 128 rows at
// every width took 1.4 times the CPU time.
constexpr uint32_t kTaskValues = 1u << 16, kTaskRows = 1024;
// The most inputs of a matrix multiplication, in whole taps: BLAS computes
// 1.7 times as much a second with 512 as with 4608.
constexpr uint32_t kProductInputs = 512;

// Output rows [first, first + count) of a pass over `rows` input rows.
void compute(const AudioPass &pass, uint32_t rows, uint32_t first, uint32_t count) {
  const auto &[inputs, outputs, taps, dilation, stride, weights, bias] = *pass.convolution;
  // The input rows these ones read: zeros, live ones, zeros.
  const uint32_t before = pass.convolution->before(), read = (count - 1) * stride + (taps - 1) * dilation + 1,
                 zeros = before - std::min(before, first * stride), start = first * stride + zeros - before,
                 live = std::min(rows, first * stride + read - before) - start;
  const AudioRows source = allocateAudioRows(uint64_t{read} * inputs);
  float *const liveRows = std::fill_n(source.get(), uint64_t{zeros} * inputs, 0.0f);
  if (pass.activation) (*pass.activation)(pass.input, rows, start, live, liveRows);
  else std::copy_n(pass.input + uint64_t{start} * inputs, uint64_t{live} * inputs, liveRows);
  std::fill_n(liveRows + uint64_t{live} * inputs, uint64_t{read - zeros - live} * inputs, 0.0f);

  float *const sums = pass.output + uint64_t{first} * outputs;
  for (uint32_t row = 0; row < count; ++row)
    for (uint32_t output = 0; output < outputs; ++output) {
      const uint64_t place = uint64_t{row} * outputs + output;
      sums[place] = bias[output] + (pass.residual ? pass.residual[uint64_t{first} * outputs + place] : 0.0f);
    }
  const uint32_t most = std::clamp(kProductInputs / inputs, 1u, taps);
  const AudioRows window = allocateAudioRows(uint64_t{count} * most * inputs);
  for (uint32_t tap = 0; tap < taps; tap += most) {
    const uint32_t end = std::min(taps, tap + most), width = (end - tap) * inputs;
    float *value = window.get();
    for (uint32_t row = 0; row < count; ++row)
      for (uint32_t t = tap; t < end; ++t)
        value = std::copy_n(source.get() + uint64_t{row * stride + t * dilation} * inputs, inputs, value);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, outputs, width, 1.0f, window.get(), width,
                &weights[uint64_t{tap} * inputs * outputs], outputs, 1.0f, sums, outputs);
  }
}

// Keeps the BLAS calls of this thread on it while it lives.
struct SingleThreadedBlas final {
  const BLAS_THREADING before = BLASGetThreading();
  SingleThreadedBlas() { BLASSetThreading(BLAS_THREADING_SINGLE_THREADED); }
  ~SingleThreadedBlas() { BLASSetThreading(before); }
};

} // namespace

AudioConvolution loadAudioConvolution(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                                      uint32_t inputs, uint32_t outputs, uint32_t taps, uint32_t dilation,
                                      uint32_t stride) {
  StoredTaps stored = loadTaps(checkpoint, name, {outputs, inputs, taps});
  return {inputs, stored.outputs, taps, dilation, stride, std::move(stored.weights), std::move(stored.bias)};
}

// The cores multiply side by side, a task each.
void runAudioPasses(std::span<const AudioPass> passes, uint32_t rows) {
  const AudioConvolution &convolution = *passes.front().convolution;
  const uint32_t made = rows / convolution.stride,
                 step = std::clamp(kTaskValues / convolution.outputs, 1u, kTaskRows);
  const uint32_t tasks = (made + step - 1) / step;
  parallelFor(passes.size() * tasks, [&](size_t index, unsigned) {
    const SingleThreadedBlas blas;
    const auto first = static_cast<uint32_t>(index % tasks * step);
    compute(passes[index / tasks], rows, first, std::min(step, made - first));
  });
}

} // namespace splash::diffusion
