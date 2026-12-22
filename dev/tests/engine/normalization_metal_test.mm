#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

// The RMS norms (ops::Normalization, kernels/shared/normalization.metal)
// against fp64: each epsilon and weights' type a norm kernel is compiled for,
// as models store them, plain and with its consumer's Table16, at the
// widths that take each of the kernels' paths and the rows of a decode step
// and of its lanes. A norm is judged by its error, not its bits: every value
// within half a bf16 step of the fp64 norm, as one rounding leaves it, and the
// values' RMS error that of one rounding. Rows of every magnitude a residual
// stream holds, and those whose mean square is at or below the epsilon, where
// the epsilon decides the norm: a kernel that computed another's would be off
// by a third to a factor of three there. A norm of fp32 rows of a residual
// stream held in fp32 (Muse Glimmer's) reads them unrounded, and the norm that
// ends a sublayer on that stream, and the token norm on it, write fp32: each
// within a few fp32 steps of fp64, which a bf16 rounding anywhere would miss
// by far.

namespace {

using namespace splash;
using test::bf16ToFloat;
using test::floatToBf16;
using test::rejects;
using test::require;
using test::ulpBf16;

// A value in [-1, 1) that depends on every bit of `seed`.
float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

metal::MetalBuffer zeroed(metal::MetalBackend &backend, uint64_t bytes) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 1));
  std::memset(buffer.contents(), 0, buffer.sizeBytes());
  return buffer;
}

// The root mean squares of the rows a case holds: a residual stream's, 1e-4
// and 10^-2.5, whose squares' means are 1e-8 and 1e-5, a large one, and none.
constexpr std::array kMagnitudes{1.0, 1e-4, 3.1622776601683795e-3, 3000.0, 0.0};

// `rows` bf16 rows of `width` values, uniform, of root mean square
// `magnitude`.
metal::MetalBuffer makeRows(metal::MetalBackend &backend, uint32_t width, uint32_t rows, double magnitude,
                            uint64_t seed) {
  metal::MetalBuffer buffer = zeroed(backend, uint64_t{rows} * width * 2);
  for (uint64_t i = 0; i < uint64_t{rows} * width; ++i)
    contents<uint16_t>(buffer)[i] = floatToBf16(float(magnitude * std::sqrt(3.0) * unit((seed << 32) + i)));
  return buffer;
}

// `rows` fp32 rows of `width` values, uniform, of root mean square
// `magnitude`, rows of a residual stream held in fp32: values bf16 does not
// hold.
metal::MetalBuffer makeFloatRows(metal::MetalBackend &backend, uint32_t width, uint32_t rows, double magnitude,
                                 uint64_t seed) {
  metal::MetalBuffer buffer = zeroed(backend, uint64_t{rows} * width * sizeof(float));
  for (uint64_t i = 0; i < uint64_t{rows} * width; ++i)
    contents<float>(buffer)[i] = float(magnitude * std::sqrt(3.0) * unit((seed << 32) + i));
  return buffer;
}

// Each fp32 value's distance from fp64's, in fp32 steps of the exact value,
// less `noise`: the bound a value of the fp32 stream keeps, a few steps of
// the norm's fp32 arithmetic, where one bf16 rounding is 2^15 steps.
struct FloatErrors final {
  double worst = 0;
  void add(float got, double exact, double noise = 0) {
    const double step = std::max(std::ldexp(std::fabs(exact), -23), std::ldexp(1.0, -149));
    const double error = std::max(std::fabs(double(got) - exact) - noise, 0.0) / step;
    worst = std::isfinite(error) ? std::max(worst, error) : INFINITY;
  }
  void check(const std::string &what, double bound) const {
    require(worst <= bound, what + ": a value is " + std::to_string(worst) + " fp32 steps from fp64's, more than " +
                                std::to_string(bound));
  }
};

// Norm weights about 1, as a model's are, of a norm of `epsilon`.
ops::NormWeights makeWeights(metal::MetalBackend &backend, uint32_t width, bool float32, double epsilon,
                             uint64_t seed) {
  return test::makeNormWeights(
      backend, width, float32, [&](uint32_t index) { return 1.0f + 0.75f * unit((seed << 32) + index); }, epsilon);
}

// The errors of some values, in bf16 steps of the fp64 values: each value's
// distance from the exact one, less `noise`, what the fp32 arithmetic before
// the rounding may add where a sum cancels.
struct Errors final {
  double worst = 0, squares = 0;
  uint64_t values = 0;

  void add(uint16_t got, double exact, double noise = 0) {
    const double error = std::max(std::fabs(bf16ToFloat(got) - exact) - noise, 0.0) / ulpBf16(float(exact));
    worst = std::isfinite(error) ? std::max(worst, error) : INFINITY;
    squares += error * error;
    ++values;
  }
  void add(const Errors &other) {
    worst = std::max(worst, other.worst);
    squares += other.squares;
    values += other.values;
  }
  [[nodiscard]] double rms() const { return values ? std::sqrt(squares / values) : 0; }
  // One rounding to bf16 leaves a value within half a step, up to the fp32
  // arithmetic's noise (test::roundedOnceToBf16), and the values' errors
  // uniform over it: a root mean square of 1/sqrt(12), 0.289 of a step.
  void check(const std::string &what) const {
    require(worst <= 0.5 * (1 + 1.0 / 256),
            what + ": a value is " + std::to_string(worst) + " bf16 steps from fp64's, more than one rounding leaves");
    require(rms() <= 0.31,
            what + ": the values' RMS error is " + std::to_string(rms()) + " bf16 steps, more than one rounding's");
  }
};

// An epsilon as a kernel's name spells it.
std::string epsilonName(double epsilon) {
  return epsilon == SPLASH_RMS_EPSILON ? "1e-6" : epsilon == SPLASH_RMS_EPSILON_E5 ? "1e-5" : "1e-8";
}

std::string describe(uint32_t width, uint32_t rows, const ops::NormWeights &norm, double magnitude) {
  return std::to_string(rows) + " rows of " + std::to_string(width) + ", root mean square " +
         std::to_string(magnitude) + ", epsilon " + epsilonName(norm.epsilon) +
         (norm.float32 ? ", F32 weights" : ", bf16 weights");
}

// The kernel a norm of `rows` rows of `width` runs: the staged one for few
// narrow rows of the epsilon it is compiled for, norm_rms otherwise, or with
// a table the one that writes it, each named for its epsilon and its weights'
// type.
std::string kernelOf(uint32_t width, uint32_t rows, const ops::NormWeights &norm, bool table, bool floatInput) {
  const bool staged = !table && !floatInput && norm.epsilon == SPLASH_RMS_EPSILON && rows <= SPLASH_STAGED_NORM_ROWS &&
                      width <= SPLASH_STAGED_NORM_WIDTH;
  return std::string(table ? "norm_rms_table16_decode" : staged ? "norm_rms_staged" : "norm_rms") +
         (floatInput ? "_f32_input" : "") + (norm.epsilon == SPLASH_RMS_EPSILON ? "" : "_e5") +
         (norm.float32 ? "_f32" : "");
}

// A norm of rows of each magnitude, bf16 rows or with `floatInput` fp32 rows
// of a stream held in fp32: its rows against fp64, and with `table` the
// Table16 it writes for its consumer against the consumer's own preparation of
// those rows, byte for byte, the sums as values.
Errors checkNorm(metal::MetalBackend &backend, uint32_t width, uint32_t rows, bool float32, double epsilon,
                 bool table, bool floatInput = false) {
  Errors all;
  for (size_t kind = 0; kind < kMagnitudes.size(); ++kind) {
    const uint64_t seed = (uint64_t{width} * 1024 + rows) * 64 + kind * 8 + (float32 ? 4 : 0) + (table ? 2 : 0) +
                          (epsilon == SPLASH_RMS_EPSILON ? 0 : 1) + (floatInput ? uint64_t{1} << 31 : 0);
    const ops::NormWeights norm = makeWeights(backend, width, float32, epsilon, seed * 2 + 1);
    const std::string what = describe(width, rows, norm, kMagnitudes[kind]) + (table ? ", with its table" : "") +
                             (floatInput ? ", of fp32 rows" : "");
    const metal::MetalBuffer input = floatInput ? makeFloatRows(backend, width, rows, kMagnitudes[kind], seed * 2)
                                                : makeRows(backend, width, rows, kMagnitudes[kind], seed * 2);
    // The table's tiles hold eight rows each, the last one's padding rows
    // zeros, which the reference prepares and no producer writes.
    const uint32_t tiles = (rows + 7) / 8;
    const metal::MetalBuffer output = zeroed(backend, uint64_t{tiles} * 8 * width * 2);
    const auto scratch = [&] {
      return ops::LinearScratch{zeroed(backend, ops::tableBytes(width, uint64_t{tiles} * 8)),
                                zeroed(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, rows)),
                                {},
                                {}};
    };
    const ops::LinearScratch written = table ? scratch() : ops::LinearScratch{};
    metal::CommandGraph graph;
    const ops::PreparedInput prepared = ops::Normalization::addRms(
        graph, {input, floatInput ? ops::FloatOutput::Float32 : ops::FloatOutput::BFloat16}, norm, output, width,
        rows, written, table ? ops::LinearInput::Table16 : ops::LinearInput::Plain);
    const std::string kernel = kernelOf(width, rows, norm, table, floatInput);
    require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel &&
                prepared.layout == (table ? ops::LinearInput::Table16 : ops::LinearInput::Plain),
            what + ": the norm does not run " + kernel);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    Errors errors;
    for (uint32_t row = 0; row < rows; ++row) {
      const std::vector<double> exact =
          floatInput ? test::rmsNorm(contents<float>(input) + uint64_t{row} * width, norm, width)
                     : test::rmsNorm(contents<uint16_t>(input) + uint64_t{row} * width, norm, width);
      for (uint32_t column = 0; column < width; ++column)
        errors.add(contents<uint16_t>(output)[uint64_t{row} * width + column], exact[column]);
    }
    errors.check(what);
    all.add(errors);
    if (!table) continue;
    const ops::LinearScratch expected = scratch();
    metal::CommandGraph reference;
    test::addReferencePreparation(reference, ops::LinearInput::Table16, output, expected.input, expected.sums, width,
                                  tiles);
    static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
    const auto *sums = contents<float>(written.sums), *preparedSums = contents<float>(expected.sums);
    require(!std::memcmp(written.input.contents(), expected.input.contents(), written.input.sizeBytes()) &&
                std::equal(sums, sums + written.sums.sizeBytes() / sizeof(float), preparedSums),
            what + ": the norm's table differs from its rows' preparation");
  }
  return all;
}

// The norm that ends a sublayer on its residual (Normalization::addRmsResidual):
// bf16 rows of each magnitude, a projection's output, normed with epsilon 1e-8
// and added to the fp32 stream in place, against fp64, over a stream of the
// norm's size, one far larger and none. The sum is never rounded to bf16: a
// value is within one fp32 rounding of fp64's sum, and what the norm's fp32
// arithmetic adds to its term, 2^-17 of it. A row past a chunk of the
// kernel's registers (10240) and a narrow one (2048) take the same path.
FloatErrors checkResidual(metal::MetalBackend &backend, uint32_t width, uint32_t rows) {
  FloatErrors all;
  constexpr std::array kResiduals{1.0, 50.0, 0.0};
  for (size_t kind = 0; kind < kMagnitudes.size(); ++kind)
    for (size_t against = 0; against < kResiduals.size(); ++against) {
      const uint64_t seed = ((uint64_t{width} * 1024 + rows) * 64 + kind * 8 + against) * 2 + (uint64_t{1} << 30);
      const ops::NormWeights norm = makeWeights(backend, width, true, SPLASH_RMS_EPSILON_E8, seed * 2 + 1);
      const std::string what = describe(width, rows, norm, kMagnitudes[kind]) + ", on a stream of " +
                               std::to_string(kResiduals[against]);
      const metal::MetalBuffer values = makeRows(backend, width, rows, kMagnitudes[kind], seed * 2);
      const metal::MetalBuffer stream = makeFloatRows(backend, width, rows, kResiduals[against], seed * 2 + 2);
      const auto *begin = contents<float>(stream);
      const std::vector<float> residual(begin, begin + uint64_t{rows} * width);
      metal::CommandGraph graph;
      ops::Normalization::addRmsResidual(graph, values, norm, stream, width, rows);
      require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == "norm_rms_residual_e8_f32",
              what + ": the norm does not run norm_rms_residual_e8_f32");
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      FloatErrors errors;
      for (uint32_t row = 0; row < rows; ++row) {
        const std::vector<double> term = test::rmsNorm(contents<uint16_t>(values) + uint64_t{row} * width, norm, width);
        for (uint32_t column = 0; column < width; ++column) {
          const uint64_t at = uint64_t{row} * width + column;
          errors.add(contents<float>(stream)[at], double(residual[at]) + term[column],
                     std::ldexp(std::fabs(term[column]), -17));
        }
      }
      errors.check(what, 0.5 * (1 + 1.0 / 256));
      all.worst = std::max(all.worst, errors.worst);
    }
  return all;
}

// The post norm on the fp32 stream and the next sublayer's norm of it in one
// dispatch (Normalization::addRmsResidualRms), Muse Glimmer's (epsilons 1e-8
// and 1e-5, F32 weights): the stream as checkResidual judges it, and the
// normed rows, plain and with Table16, as checkNorm judges a norm of the
// stream the kernel wrote: within one bf16 rounding of fp64's, and the table
// its consumer's own preparation of those rows, byte for byte; and the
// stream and the rows within a step of what the two dispatches it fuses write
// (addRmsResidual, then addRms of the stream), whose expressions it computes
// in their order: the same bits but where the GPU's compiler contracts or
// approximates them otherwise, as fast math leaves it to.
std::pair<FloatErrors, Errors> checkResidualRms(metal::MetalBackend &backend, uint32_t width, uint32_t rows,
                                                bool table) {
  std::pair<FloatErrors, Errors> all;
  constexpr std::array kResiduals{1.0, 50.0, 0.0};
  for (size_t kind = 0; kind < kMagnitudes.size(); ++kind)
    for (size_t against = 0; against < kResiduals.size(); ++against) {
      const uint64_t seed =
          ((uint64_t{width} * 1024 + rows) * 64 + kind * 8 + against) * 2 + (uint64_t{5} << 30) + (table ? 1 : 0);
      const ops::NormWeights post = makeWeights(backend, width, true, SPLASH_RMS_EPSILON_E8, seed * 4 + 1);
      const ops::NormWeights next = makeWeights(backend, width, true, SPLASH_RMS_EPSILON_E5, seed * 4 + 3);
      const std::string what = describe(width, rows, post, kMagnitudes[kind]) + ", on a stream of " +
                               std::to_string(kResiduals[against]) + ", then its norm" +
                               (table ? " with its table" : "");
      const metal::MetalBuffer values = makeRows(backend, width, rows, kMagnitudes[kind], seed * 2);
      const metal::MetalBuffer stream = makeFloatRows(backend, width, rows, kResiduals[against], seed * 2 + 2);
      const std::vector<float> residual(contents<float>(stream), contents<float>(stream) + uint64_t{rows} * width);
      const uint32_t tiles = (rows + 7) / 8;
      const metal::MetalBuffer output = zeroed(backend, uint64_t{tiles} * 8 * width * 2);
      const auto scratch = [&] {
        return ops::LinearScratch{zeroed(backend, ops::tableBytes(width, uint64_t{tiles} * 8)),
                                  zeroed(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, rows)),
                                  {},
                                  {}};
      };
      const ops::LinearScratch written = table ? scratch() : ops::LinearScratch{};
      const ops::LinearInput layout = table ? ops::LinearInput::Table16 : ops::LinearInput::Plain;
      // The two dispatches it fuses, over a copy of the stream.
      const metal::MetalBuffer apart = zeroed(backend, uint64_t{rows} * width * sizeof(float));
      std::memcpy(apart.contents(), residual.data(), apart.sizeBytes());
      const metal::MetalBuffer apartOutput = zeroed(backend, output.sizeBytes());
      const ops::LinearScratch apartWritten = table ? scratch() : ops::LinearScratch{};
      metal::CommandGraph unfused;
      ops::Normalization::addRmsResidual(unfused, values, post, apart, width, rows);
      ops::Normalization::addRms(unfused, {apart, ops::FloatOutput::Float32}, next, apartOutput, width, rows,
                                 apartWritten, layout);
      static_cast<void>(backend.submitCommandAsync(unfused.dispatches()).wait());
      metal::CommandGraph graph;
      const ops::PreparedInput prepared = ops::Normalization::addRmsResidualRms(graph, values, post, stream, next,
                                                                                output, width, rows, written, layout);
      const std::string kernel =
          table ? "norm_rms_residual_e8_rms_table16_decode_e5_f32" : "norm_rms_residual_e8_rms_e5_f32";
      require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel &&
                  prepared.layout == layout,
              what + ": the norm does not run " + kernel);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      // Each value within a step of the two dispatches': its bits, a sign and
      // a magnitude, one apart at most.
      const auto steps = [](uint32_t a, uint32_t b) { return a > b ? a - b : b - a; };
      bool near = true;
      for (uint64_t at = 0; at < uint64_t{rows} * width; ++at) {
        const float fused = contents<float>(stream)[at], two = contents<float>(apart)[at];
        const uint16_t fusedRow = contents<uint16_t>(output)[at], twoRow = contents<uint16_t>(apartOutput)[at];
        near &= fused == two || steps(std::bit_cast<uint32_t>(fused), std::bit_cast<uint32_t>(two)) <= 1;
        near &= bf16ToFloat(fusedRow) == bf16ToFloat(twoRow) || steps(fusedRow, twoRow) <= 1;
      }
      require(near, what + ": one dispatch wrote values more than a step from the two it fuses'");
      FloatErrors streamErrors;
      Errors normErrors;
      for (uint32_t row = 0; row < rows; ++row) {
        const std::vector<double> term = test::rmsNorm(contents<uint16_t>(values) + uint64_t{row} * width, post, width);
        for (uint32_t column = 0; column < width; ++column) {
          const uint64_t at = uint64_t{row} * width + column;
          streamErrors.add(contents<float>(stream)[at], double(residual[at]) + term[column],
                           std::ldexp(std::fabs(term[column]), -17));
        }
        const std::vector<double> exact = test::rmsNorm(contents<float>(stream) + uint64_t{row} * width, next, width);
        for (uint32_t column = 0; column < width; ++column)
          normErrors.add(contents<uint16_t>(output)[uint64_t{row} * width + column], exact[column]);
      }
      streamErrors.check(what, 0.5 * (1 + 1.0 / 256));
      normErrors.check(what);
      all.first.worst = std::max(all.first.worst, streamErrors.worst);
      all.second.add(normErrors);
      if (!table) continue;
      const ops::LinearScratch expected = scratch();
      metal::CommandGraph reference;
      test::addReferencePreparation(reference, ops::LinearInput::Table16, output, expected.input, expected.sums,
                                    width, tiles);
      static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
      const auto *sums = contents<float>(written.sums), *preparedSums = contents<float>(expected.sums);
      require(!std::memcmp(written.input.contents(), expected.input.contents(), written.input.sizeBytes()) &&
                  std::equal(sums, sums + written.sums.sizeBytes() / sizeof(float), preparedSums),
              what + ": the norm's table differs from its rows' preparation");
    }
  return all;
}

// The token norm of a stream held in fp32 (Muse Glimmer's), in place: fp32
// rows of each magnitude into fp32 rows, against fp64, within a few fp32
// steps (the fp32 sum of squares and inverse root's error, 2^-17 of a value).
FloatErrors checkFloatRows(metal::MetalBackend &backend, uint32_t width, uint32_t rows) {
  FloatErrors all;
  for (size_t kind = 0; kind < kMagnitudes.size(); ++kind) {
    const uint64_t seed = ((uint64_t{width} * 1024 + rows) * 64 + kind) * 2 + (uint64_t{3} << 30);
    const ops::NormWeights norm = makeWeights(backend, width, true, SPLASH_RMS_EPSILON_E5, seed * 2 + 1);
    const std::string what = describe(width, rows, norm, kMagnitudes[kind]) + ", fp32 rows in place";
    const metal::MetalBuffer stream = makeFloatRows(backend, width, rows, kMagnitudes[kind], seed * 2);
    std::vector<std::vector<double>> exact;
    for (uint32_t row = 0; row < rows; ++row)
      exact.push_back(test::rmsNorm(contents<float>(stream) + uint64_t{row} * width, norm, width));
    const ops::NormRows rowsOf{stream, ops::FloatOutput::Float32};
    metal::CommandGraph graph;
    ops::Normalization::addRms(graph, rowsOf, norm, rowsOf, width, rows);
    require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == "norm_rms_f32_rows_e5_f32",
            what + ": the norm does not run norm_rms_f32_rows_e5_f32");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    FloatErrors errors;
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t column = 0; column < width; ++column)
        errors.add(contents<float>(stream)[uint64_t{row} * width + column], exact[row][column],
                   std::ldexp(std::fabs(exact[row][column]), -17));
    errors.check(what, 0.5 * (1 + 1.0 / 256));
    all.worst = std::max(all.worst, errors.worst);
  }
  return all;
}

// What a norm's epsilon selects, and what it refuses: an epsilon no kernel
// is compiled for, by its value; and an operator whose kernels compute one
// epsilon (requireDefaultEpsilon), as the producers' epilogue, a norm of
// another.
void checkEpsilons(metal::MetalBackend &backend) {
  constexpr uint32_t kWidth = 2048;
  const metal::MetalBuffer buffer = zeroed(backend, uint64_t{kWidth} * 8);
  require(ops::normKernel("norm_rms", {buffer, false}, kWidth) == "norm_rms" &&
              ops::normKernel("norm_rms", {buffer, true}, kWidth) == "norm_rms_f32" &&
              ops::normKernel("norm_rms", {buffer, false, SPLASH_RMS_EPSILON_E5}, kWidth) == "norm_rms_e5" &&
              ops::normKernel("norm_rms_f32_input", {buffer, true, SPLASH_RMS_EPSILON_E5}, kWidth) ==
                  "norm_rms_f32_input_e5_f32" &&
              ops::normKernel("norm_rms_residual", {buffer, true, SPLASH_RMS_EPSILON_E8}, kWidth) ==
                  "norm_rms_residual_e8_f32",
          "a norm's kernel is not named for its epsilon and then its weights' type");
  rejects([&] { (void)ops::normKernel("norm_rms", {buffer, true, 1e-7}, kWidth); },
          "no RMS norm kernel is compiled for epsilon 1e-07", "a norm of an epsilon no kernel computes was named one");
  const ops::RmsNormEpilogue epilogue{{buffer, true, SPLASH_RMS_EPSILON_E5}, buffer, buffer, buffer};
  rejects([&] { (void)epilogue.params(1, kWidth, 1); },
          "the RMS norm epilogue's norm is of another epsilon than its kernels compute",
          "the epilogue took a norm of an epsilon it does not compute");
  ops::requireDefaultEpsilon({buffer, true}, "norm");
  for (const double epsilon : {SPLASH_RMS_EPSILON_E5, SPLASH_RMS_EPSILON_E8, 1e-7})
    rejects([&] { ops::requireDefaultEpsilon({buffer, false, epsilon}, "gate's norm"); },
            "the gate's norm is of another epsilon than its kernels compute",
            "a norm of another epsilon passed the check of kernels that compute one");
  // The norm on a residual rewrites the fp32 stream in place: the bf16 rows
  // it normalizes hold none of its bytes, and each buffer holds its rows.
  const ops::NormWeights last{buffer, true, SPLASH_RMS_EPSILON_E8};
  constexpr uint64_t kRow = uint64_t{kWidth} * 2, kStreamRow = uint64_t{kWidth} * 4;
  const metal::MetalBuffer rows = zeroed(backend, 2 * kStreamRow);
  metal::CommandGraph graph;
  const char *shared = "a norm's stream holds bytes of the rows it normalizes";
  rejects([&] { ops::Normalization::addRmsResidual(graph, rows, last, rows, kWidth, 2); }, shared,
          "a norm on its own rows as its stream was accepted");
  // Nor a range of the rows' allocation that holds a byte of theirs, at
  // another offset: rows that start inside the stream's second row, past the
  // length of the rows themselves, a stream two bytes after the rows, and the
  // allocation whole beside a view of it. Ranges of one allocation apart from
  // each other are a norm's as two buffers are.
  const metal::MetalBuffer four = zeroed(backend, 4 * kStreamRow);
  const auto from = [&](uint64_t byte) { return backend.view(four, byte, four.sizeBytes() - byte); };
  for (const auto &[first, second] :
       {std::pair{3 * kRow, 0 * kRow}, std::pair{0 * kRow, 2 * kRow - 2}, std::pair{2 * kRow - 2, 0 * kRow}})
    rejects([&] { ops::Normalization::addRmsResidual(graph, from(first), last, from(second), kWidth, 2); }, shared,
            "a norm took a stream that shares bytes with its rows at another offset");
  rejects([&] { ops::Normalization::addRmsResidual(graph, backend.view(four, kRow, 2 * kRow), last, four, kWidth, 2); },
          shared, "a norm took the allocation whose bytes its rows are as its stream");
  require(graph.empty(), "a refused norm encoded a dispatch");
  metal::CommandGraph apart;
  ops::Normalization::addRmsResidual(apart, four, last, from(2 * kRow), kWidth, 2);
  ops::Normalization::addRmsResidual(apart, from(2 * kStreamRow), last, backend.view(four, 0, 2 * kStreamRow), kWidth,
                                     2);
  require(apart.dispatches().size() == 2, "a norm refused a stream apart from its rows in their allocation");
  rejects([&] { ops::Normalization::addRmsResidual(graph, buffer, last, rows, kWidth, 5); }, "norm rows buffer holds",
          "a norm on a residual took rows its buffer does not hold");
  rejects([&] { ops::Normalization::addRmsResidual(graph, rows, last, buffer, kWidth, 3); },
          "norm stream buffer holds", "a norm on a residual took a stream its buffer does not hold");
  // The fused post norm and norm take whole spans, weights of one type, and
  // a stream, rows and output apart.
  const ops::NormWeights next{buffer, true, SPLASH_RMS_EPSILON_E5};
  const metal::MetalBuffer output = zeroed(backend, 2 * kRow);
  rejects([&] { (void)ops::Normalization::addRmsResidualRms(graph, four, last, from(2 * kRow), next, output, 2000, 2); },
          "a fused post norm takes whole 64-column spans", "a fused post norm took a row of a part of a span");
  rejects([&] {
    (void)ops::Normalization::addRmsResidualRms(graph, four, last, from(2 * kRow), {buffer, false, SPLASH_RMS_EPSILON_E5},
                                                output, kWidth, 2);
  },
          "and its norms' weights of one type", "a fused post norm took weights of two types");
  rejects([&] { (void)ops::Normalization::addRmsResidualRms(graph, four, last, from(2 * kRow), next, four, kWidth, 2); },
          "a norm's stream, rows and output share bytes", "a fused post norm wrote its output over its rows");
  rejects([&] {
    (void)ops::Normalization::addRmsResidualRms(graph, four, last, from(2 * kRow), next, from(3 * kRow), kWidth, 2);
  },
          "a norm's stream, rows and output share bytes", "a fused post norm wrote its output over its stream");
  // A norm writes fp32 rows of fp32 rows alone, and no table of them.
  const char *floatOutput = "a norm writes fp32 rows of fp32 rows alone, without a table";
  rejects([&] { ops::Normalization::addRms(graph, rows, last, {rows, ops::FloatOutput::Float32}, kWidth, 1); },
          floatOutput, "a norm of bf16 rows wrote fp32 rows");
  require(graph.empty(), "a refused norm encoded a dispatch");
  std::cout << "norm epsilons: kernels named for 1e-6, 1e-5 and 1e-8, another refused PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: normalization METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkEpsilons(backend);
    // The widths of each path of the kernels: a row a thread streams (2048,
    // staged in threadgroup memory where its rows are few), one it holds in
    // registers (6656), and one of more than a chunk of them (10240); 6656 at
    // a lane's rows, a step's of eight and of 64 lanes, and one row.
    constexpr std::array<std::pair<uint32_t, uint32_t>, 8> kShapes{
        {{2048, 1}, {2048, 64}, {2048, 65}, {6656, 1}, {6656, 8}, {6656, 64}, {6656, 512}, {10240, 3}}};
    // The norms of bf16 rows a kernel is compiled for: epsilon 1e-6 of either
    // weights' type, and 1e-5 of bf16 weights (Muse Glimmer's draft's). Its
    // target's norms of 1e-5, F32 weights, read fp32 rows (below).
    constexpr std::array<std::pair<double, bool>, 3> kNorms{
        {{SPLASH_RMS_EPSILON, false}, {SPLASH_RMS_EPSILON, true}, {SPLASH_RMS_EPSILON_E5, false}}};
    for (const auto &[epsilon, float32] : kNorms)
      for (const bool table : {false, true}) {
        Errors all;
        for (const auto &[width, rows] : kShapes) all.add(checkNorm(backend, width, rows, float32, epsilon, table));
        std::cout << "RMS norm" << (table ? " with Table16" : "") << ": epsilon "
                  << epsilonName(epsilon) << (float32 ? " F32" : " bf16")
                  << " weights, rows of 2048, 6656 and 10240 at root mean squares 0 to 3000: worst error "
                  << all.worst << " bf16 steps, RMS " << all.rms() << " PASS\n";
      }
    // The norms of a stream held in fp32 (Muse Glimmer's, of epsilon 1e-5
    // and F32 weights): its rows into the projections' bf16 rows, plain and
    // with Table16, and in place into fp32 rows, the token norm.
    for (const bool table : {false, true}) {
      Errors all;
      for (const auto &[width, rows] : kShapes)
        all.add(checkNorm(backend, width, rows, true, SPLASH_RMS_EPSILON_E5, table, true));
      std::cout << "RMS norm of fp32 rows" << (table ? " with Table16" : "")
                << ": epsilon 1e-5 F32 weights, rows of 2048, 6656 and 10240 at root mean squares 0 to 3000: worst"
                << " error " << all.worst << " bf16 steps, RMS " << all.rms() << " PASS\n";
    }
    FloatErrors floatRows, residual;
    for (const auto &[width, rows] : kShapes) {
      floatRows.worst = std::max(floatRows.worst, checkFloatRows(backend, width, rows).worst);
      residual.worst = std::max(residual.worst, checkResidual(backend, width, rows).worst);
    }
    std::cout << "RMS norm of fp32 rows in place: epsilon 1e-5 F32 weights, worst error " << floatRows.worst
              << " fp32 steps PASS\n";
    std::cout << "RMS norm on an fp32 stream, in place: epsilon 1e-8 F32 weights, rows of 2048, 6656 and 10240 at"
              << " root mean squares 0 to 3000 on streams of 0, 1 and 50: worst error " << residual.worst
              << " fp32 steps PASS\n";
    for (const bool table : {false, true}) {
      FloatErrors stream;
      Errors normed;
      for (const auto &[width, rows] : kShapes) {
        const auto [streamErrors, normErrors] = checkResidualRms(backend, width, rows, table);
        stream.worst = std::max(stream.worst, streamErrors.worst);
        normed.add(normErrors);
      }
      std::cout << "RMS norm on an fp32 stream and its next norm in one dispatch" << (table ? " with Table16" : "")
                << ", within a step of the two it fuses: stream worst error " << stream.worst
                << " fp32 steps, norm worst error " << normed.worst
                << " bf16 steps, RMS " << normed.rms() << " PASS\n";
    }
    std::cout << "normalization: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "normalization: FAIL: " << error.what() << '\n';
    return 1;
  }
}
