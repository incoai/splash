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

// The RMS norms against fp64, for every epsilon, weights' type and width a kernel is compiled for, plain and with
// Table16. A norm is judged by its error, not its bits: one bf16 rounding, or a few steps of an fp32 stream.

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

// A residual stream's root mean squares, whose squares' means are 1e-8 and 1e-5, a large one, and none.
constexpr std::array kMagnitudes{1.0, 1e-4, 3.1622776601683795e-3, 3000.0, 0.0};

// Uniform, of root mean square `magnitude`.
metal::MetalBuffer makeRows(metal::MetalBackend &backend, uint32_t width, uint32_t rows, double magnitude,
                            uint64_t seed) {
  metal::MetalBuffer buffer = zeroed(backend, uint64_t{rows} * width * 2);
  for (uint64_t i = 0; i < uint64_t{rows} * width; ++i)
    contents<uint16_t>(buffer)[i] = floatToBf16(float(magnitude * std::sqrt(3.0) * unit((seed << 32) + i)));
  return buffer;
}

// Of values bf16 does not hold.
metal::MetalBuffer makeFloatRows(metal::MetalBackend &backend, uint32_t width, uint32_t rows, double magnitude,
                                 uint64_t seed) {
  metal::MetalBuffer buffer = zeroed(backend, uint64_t{rows} * width * sizeof(float));
  for (uint64_t i = 0; i < uint64_t{rows} * width; ++i)
    contents<float>(buffer)[i] = float(magnitude * std::sqrt(3.0) * unit((seed << 32) + i));
  return buffer;
}

// Distances from fp64 in fp32 steps, less `noise`; one bf16 rounding would be 2^15 of them.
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

// About 1, as a model's are.
ops::NormWeights makeWeights(metal::MetalBackend &backend, uint32_t width, bool float32, double epsilon,
                             uint64_t seed) {
  return test::makeNormWeights(
      backend, width, float32, [&](uint32_t index) { return 1.0f + 0.75f * unit((seed << 32) + index); }, epsilon);
}

// Distances from fp64 in bf16 steps, less `noise`, what the fp32 arithmetic before the rounding may add.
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
  // One rounding to bf16 leaves a value within half a step and the errors uniform over it: a root mean square of 0.289
  // of a step.
  void check(const std::string &what) const {
    require(worst <= 0.5 * (1 + 1.0 / 256),
            what + ": a value is " + std::to_string(worst) + " bf16 steps from fp64's, more than one rounding leaves");
    require(rms() <= 0.31,
            what + ": the values' RMS error is " + std::to_string(rms()) + " bf16 steps, more than one rounding's");
  }
};

std::string epsilonName(double epsilon) {
  return epsilon == SPLASH_RMS_EPSILON ? "1e-6" : epsilon == SPLASH_RMS_EPSILON_E5 ? "1e-5" : "1e-8";
}

std::string describe(uint32_t width, uint32_t rows, const ops::NormWeights &norm, double magnitude) {
  return std::to_string(rows) + " rows of " + std::to_string(width) + ", root mean square " +
         std::to_string(magnitude) + ", epsilon " + epsilonName(norm.epsilon) +
         (norm.float32 ? ", F32 weights" : ", bf16 weights");
}

// The kernel a norm runs: the staged one for few narrow rows, norm_rms otherwise, or the one that writes the table.
std::string kernelOf(uint32_t width, uint32_t rows, const ops::NormWeights &norm, bool table, bool floatInput) {
  const bool staged = !table && !floatInput && norm.epsilon == SPLASH_RMS_EPSILON && rows <= SPLASH_STAGED_NORM_ROWS &&
                      width <= SPLASH_STAGED_NORM_WIDTH && width % 4 == 0;
  return std::string(table ? "norm_rms_table16_decode" : staged ? "norm_rms_staged" : "norm_rms") +
         (floatInput ? "_f32_input" : "") + (norm.epsilon == SPLASH_RMS_EPSILON ? "" : "_e5") +
         (norm.float32 ? "_f32" : "");
}

// A norm of rows of each magnitude against fp64, and with `table` its Table16 against the consumer's own, byte for
// byte, the sums as values.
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
    // The last tile's padding rows are zeros, which the reference prepares and no producer writes.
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

// Over a stream of the rows' size, one far larger and none. The sum is never rounded to bf16.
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

// The post norm and the next sublayer's norm in one dispatch, judged as checkResidual and checkNorm judge the two, and
// within a step of the two dispatches it fuses.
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
      // Within a step of the two dispatches': its bits, a sign and a magnitude, one apart at most.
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

// The token norm of an fp32 stream, in place, within a few fp32 steps of fp64.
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

// An epsilon no kernel is compiled for is refused, and one of another epsilon than an operator's kernels compute.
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
  ops::requireDefaultEpsilon({buffer, true}, "norm");
  for (const double epsilon : {SPLASH_RMS_EPSILON_E5, SPLASH_RMS_EPSILON_E8, 1e-7})
    rejects([&] { ops::requireDefaultEpsilon({buffer, false, epsilon}, "gate's norm"); },
            "the gate's norm is of another epsilon than its kernels compute",
            "a norm of another epsilon passed the check of kernels that compute one");
  // The norm on a residual rewrites the fp32 stream in place: the bf16 rows it normalizes hold none of its bytes.
  const ops::NormWeights last{buffer, true, SPLASH_RMS_EPSILON_E8};
  constexpr uint64_t kRow = uint64_t{kWidth} * 2, kStreamRow = uint64_t{kWidth} * 4;
  const metal::MetalBuffer rows = zeroed(backend, 2 * kStreamRow);
  metal::CommandGraph graph;
  const char *shared = "a norm's stream holds bytes of the rows it normalizes";
  rejects([&] { ops::Normalization::addRmsResidual(graph, rows, last, rows, kWidth, 2); }, shared,
          "a norm on its own rows as its stream was accepted");
  // Nor a range that holds a byte of the rows at another offset: rows inside the stream, a stream two bytes after the
  // rows, the allocation beside a view of it. Ranges apart are taken.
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
  // The fused post norm and norm take whole spans, weights of one type, and a stream, rows and output apart.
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
  const char *floatOutput = "a norm writes fp32 rows of fp32 rows alone, without a table";
  rejects([&] { ops::Normalization::addRms(graph, rows, last, {rows, ops::FloatOutput::Float32}, kWidth, 1); },
          floatOutput, "a norm of bf16 rows wrote fp32 rows");
  require(graph.empty(), "a refused norm encoded a dispatch");
  std::cout << "norm epsilons: kernels named for 1e-6, 1e-5 and 1e-8, another refused PASS\n";
}

// Sub-vector-aligned buffer views (4/8/12-byte fp32 offsets, 4-byte bf16 offsets), non-multiple-of-4 widths, and a
// sparse high-dynamic-range row where vector and scalar reduction orders differ by 24 in fp32 sum-of-squares.
void checkAlignmentAndEdgeReductions(metal::MetalBackend &backend) {
  const auto shifted = [&](uint64_t bytes, uint64_t offset) {
    metal::MetalBuffer base = zeroed(backend, bytes + 16);
    return backend.view(base, offset, bytes);
  };
  for (const uint32_t width : {2048U, 6656U, 10240U}) {
    constexpr uint32_t rows = 2;
    const uint64_t bf16Bytes = uint64_t{rows} * width * sizeof(uint16_t);
    const uint64_t f32Bytes = uint64_t{rows} * width * sizeof(float);
    const metal::MetalBuffer bf16Ref = makeRows(backend, width, rows, 3.5, width * 3 + 1);
    const metal::MetalBuffer f32Ref = makeFloatRows(backend, width, rows, 3.5, width * 3 + 2);
    const ops::NormWeights bf16W = makeWeights(backend, width, false, SPLASH_RMS_EPSILON, width * 5 + 1);
    const ops::NormWeights f32WE6 = makeWeights(backend, width, true, SPLASH_RMS_EPSILON, width * 5 + 2);
    const ops::NormWeights f32WE5 = makeWeights(backend, width, true, SPLASH_RMS_EPSILON_E5, width * 5 + 3);
    const ops::NormWeights f32WE8 = makeWeights(backend, width, true, SPLASH_RMS_EPSILON_E8, width * 5 + 4);

    // 4-byte-offset BF16 input/weight/output across staged (width=2048, rows=2, 1e-6) and norm_rms (e5 / wide).
    for (const double eps : {SPLASH_RMS_EPSILON, SPLASH_RMS_EPSILON_E5})
      for (const bool f32Weight : {false, true}) {
        const ops::NormWeights baseW = makeWeights(backend, width, f32Weight, eps, width * 7 + (f32Weight ? 1 : 0));
        metal::MetalBuffer wView = shifted(baseW.bytes(width), 4);
        std::memcpy(wView.contents(), baseW.buffer.contents(), baseW.bytes(width));
        const ops::NormWeights shiftedW{wView, f32Weight, eps};
        for (const uint64_t inOff : {0ULL, 4ULL})
          for (const uint64_t outOff : {0ULL, 4ULL}) {
            if (inOff == 0 && outOff == 0) continue;
            metal::MetalBuffer inView = shifted(bf16Bytes, inOff);
            std::memcpy(inView.contents(), bf16Ref.contents(), bf16Bytes);
            metal::MetalBuffer outView = shifted(bf16Bytes, outOff);
            metal::CommandGraph graph;
            ops::Normalization::addRms(graph, inView, shiftedW, outView, width, rows);
            static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
            Errors errors;
            for (uint32_t r = 0; r < rows; ++r) {
              const std::vector<double> exact =
                  test::rmsNorm(contents<uint16_t>(inView) + uint64_t{r} * width, shiftedW, width);
              for (uint32_t c = 0; c < width; ++c)
                errors.add(contents<uint16_t>(outView)[uint64_t{r} * width + c], exact[c]);
            }
            errors.check("unaligned bf16 addRms width " + std::to_string(width));
          }
      }

    // 4-, 8-, and 12-byte-offset FP32 input/stream/output across f32_input, in-place f32_rows, residual, and fused
    // plain + Table16.
    for (const uint64_t f32Off : {4ULL, 8ULL, 12ULL}) {
      // f32_input -> 4-byte-offset bf16 output
      {
        metal::MetalBuffer inView = shifted(f32Bytes, f32Off);
        std::memcpy(inView.contents(), f32Ref.contents(), f32Bytes);
        metal::MetalBuffer outView = shifted(bf16Bytes, 4);
        metal::CommandGraph graph;
        ops::Normalization::addRms(graph, {inView, ops::FloatOutput::Float32}, f32WE5, outView, width, rows);
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        Errors errors;
        for (uint32_t r = 0; r < rows; ++r) {
          const std::vector<double> exact =
              test::rmsNorm(contents<float>(inView) + uint64_t{r} * width, f32WE5, width);
          for (uint32_t c = 0; c < width; ++c)
            errors.add(contents<uint16_t>(outView)[uint64_t{r} * width + c], exact[c]);
        }
        errors.check("unaligned f32_input addRms width " + std::to_string(width));
      }
      // in-place f32_rows
      {
        metal::MetalBuffer streamView = shifted(f32Bytes, f32Off);
        std::memcpy(streamView.contents(), f32Ref.contents(), f32Bytes);
        std::vector<std::vector<double>> exact;
        for (uint32_t r = 0; r < rows; ++r)
          exact.push_back(test::rmsNorm(contents<float>(streamView) + uint64_t{r} * width, f32WE5, width));
        const ops::NormRows rowsOf{streamView, ops::FloatOutput::Float32};
        metal::CommandGraph graph;
        ops::Normalization::addRms(graph, rowsOf, f32WE5, rowsOf, width, rows);
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        FloatErrors errors;
        for (uint32_t r = 0; r < rows; ++r)
          for (uint32_t c = 0; c < width; ++c)
            errors.add(contents<float>(streamView)[uint64_t{r} * width + c], exact[r][c],
                       std::ldexp(std::fabs(exact[r][c]), -17));
        errors.check("unaligned in-place f32_rows width " + std::to_string(width), 0.5 * (1 + 1.0 / 256));
      }
      // residual + fused plain/Table16 across independent operand shifts (especially output-only and rows-only shifts
      // where post-norm and next-norm vector eligibility differ), verifying the 1-step unfused parity invariant.
      for (const bool table : {false, true})
        for (const auto &[rOff, pOff, sOff, nOff, oOff] :
             std::initializer_list<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>>{
                 {0, 0, 0, 0, 4}, {4, 0, 0, 0, 0}, {0, 0, f32Off, 0, 0}, {4, 4, f32Off, 4, 4}}) {
          metal::MetalBuffer rowsView = shifted(bf16Bytes, rOff);
          std::memcpy(rowsView.contents(), bf16Ref.contents(), bf16Bytes);
          metal::MetalBuffer postView = shifted(f32WE8.bytes(width), pOff);
          std::memcpy(postView.contents(), f32WE8.buffer.contents(), f32WE8.bytes(width));
          metal::MetalBuffer nextView = shifted(f32WE5.bytes(width), nOff);
          std::memcpy(nextView.contents(), f32WE5.buffer.contents(), f32WE5.bytes(width));
          const ops::NormWeights postW{postView, true, SPLASH_RMS_EPSILON_E8};
          const ops::NormWeights nextW{nextView, true, SPLASH_RMS_EPSILON_E5};
          metal::MetalBuffer streamView = shifted(f32Bytes, sOff);
          std::memcpy(streamView.contents(), f32Ref.contents(), f32Bytes);
          metal::MetalBuffer apartStream = shifted(f32Bytes, sOff);
          std::memcpy(apartStream.contents(), f32Ref.contents(), f32Bytes);
          const std::vector<float> before(contents<float>(streamView),
                                          contents<float>(streamView) + uint64_t{rows} * width);
          const uint32_t tiles = (rows + 7) / 8;
          metal::MetalBuffer outView = shifted(uint64_t{tiles} * 8 * width * 2, oOff);
          metal::MetalBuffer apartOut = shifted(uint64_t{tiles} * 8 * width * 2, oOff);
          const auto makeScratch = [&] {
            return table ? ops::LinearScratch{zeroed(backend, ops::tableBytes(width, uint64_t{tiles} * 8)),
                                              zeroed(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, rows)),
                                              {},
                                              {}}
                         : ops::LinearScratch{};
          };
          const ops::LinearInput layout = table ? ops::LinearInput::Table16 : ops::LinearInput::Plain;
          metal::CommandGraph unfused;
          ops::Normalization::addRmsResidual(unfused, rowsView, postW, apartStream, width, rows);
          ops::Normalization::addRms(unfused, {apartStream, ops::FloatOutput::Float32}, nextW, apartOut, width, rows,
                                     makeScratch(), layout);
          static_cast<void>(backend.submitCommandAsync(unfused.dispatches()).wait());

          metal::CommandGraph graph;
          ops::Normalization::addRmsResidualRms(graph, rowsView, postW, streamView, nextW, outView, width, rows,
                                                makeScratch(), layout);
          static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

          const auto steps = [](uint32_t a, uint32_t b) { return a > b ? a - b : b - a; };
          bool near = true;
          for (uint64_t at = 0; at < uint64_t{rows} * width; ++at) {
            const float fused = contents<float>(streamView)[at], two = contents<float>(apartStream)[at];
            const uint16_t fusedRow = contents<uint16_t>(outView)[at], twoRow = contents<uint16_t>(apartOut)[at];
            near &= fused == two || steps(std::bit_cast<uint32_t>(fused), std::bit_cast<uint32_t>(two)) <= 1;
            near &= bf16ToFloat(fusedRow) == bf16ToFloat(twoRow) || steps(fusedRow, twoRow) <= 1;
          }
          require(near, "mixed-alignment fused vs unfused exceeded 1 step at width " + std::to_string(width));

          FloatErrors streamErrors;
          Errors normErrors;
          for (uint32_t r = 0; r < rows; ++r) {
            const std::vector<double> term =
                test::rmsNorm(contents<uint16_t>(rowsView) + uint64_t{r} * width, postW, width);
            for (uint32_t c = 0; c < width; ++c) {
              const uint64_t at = uint64_t{r} * width + c;
              streamErrors.add(contents<float>(streamView)[at], double(before[at]) + term[c],
                               std::ldexp(std::fabs(term[c]), -17));
            }
            const std::vector<double> exact =
                test::rmsNorm(contents<float>(streamView) + uint64_t{r} * width, nextW, width);
            for (uint32_t c = 0; c < width; ++c)
              normErrors.add(contents<uint16_t>(outView)[uint64_t{r} * width + c], exact[c]);
          }
          streamErrors.check("unaligned fused stream width " + std::to_string(width), 0.5 * (1 + 1.0 / 256));
          normErrors.check("unaligned fused norm width " + std::to_string(width));
        }
    }
    static_cast<void>(bf16W);
    static_cast<void>(f32WE6);
  }

  // Non-multiple-of-4 widths exercise the scalar tail path on streaming, chunked, in-place fp32, and residual norms.
  for (const uint32_t width : {2046U, 6658U}) {
    checkNorm(backend, width, 2, false, SPLASH_RMS_EPSILON, false);
    checkNorm(backend, width, 2, true, SPLASH_RMS_EPSILON_E5, false, true);
    checkFloatRows(backend, width, 2);
    checkResidual(backend, width, 2);
  }

  // Sparse high-dynamic-range row (width 8192, x[0] = 4096, x[256 * i] = 1 for i = 1..31) across vector (aligned),
  // scalar (4-byte-offset), and mixed-alignment fused vs unfused (aligned rows/stream with 4-byte-offset output).
  {
    constexpr uint32_t kSparseWidth = 8192;
    const ops::NormWeights weights = makeWeights(backend, kSparseWidth, true, SPLASH_RMS_EPSILON_E5, 991);
    const ops::NormWeights postUnit =
        test::makeNormWeights(backend, kSparseWidth, true, [](uint32_t) { return 1.0f; }, SPLASH_RMS_EPSILON_E8);
    const ops::NormWeights nextUnit =
        test::makeNormWeights(backend, kSparseWidth, true, [](uint32_t) { return 1.0f; }, SPLASH_RMS_EPSILON_E5);
    for (const uint64_t off : {0ULL, 4ULL}) {
      metal::MetalBuffer bf16In = shifted(kSparseWidth * sizeof(uint16_t), off);
      metal::MetalBuffer bf16Out = shifted(kSparseWidth * sizeof(uint16_t), off);
      contents<uint16_t>(bf16In)[0] = floatToBf16(4096.0f);
      for (uint32_t i = 1; i < 32; ++i) contents<uint16_t>(bf16In)[256 * i] = floatToBf16(1.0f);
      metal::CommandGraph graph;
      ops::Normalization::addRms(graph, bf16In, weights, bf16Out, kSparseWidth, 1);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const std::vector<double> exact = test::rmsNorm(contents<uint16_t>(bf16In), weights, kSparseWidth);
      Errors errors;
      for (uint32_t c = 0; c < kSparseWidth; ++c) errors.add(contents<uint16_t>(bf16Out)[c], exact[c]);
      errors.check("sparse high-dynamic-range row offset " + std::to_string(off));
    }
    // Check sparse rows with independently aligned input and output views and a zero-initialized stream.
    for (const auto &[rOff, oOff] : {std::pair{0ULL, 4ULL}, {4ULL, 0ULL}, {0ULL, 0ULL}, {4ULL, 4ULL}}) {
      metal::MetalBuffer sparseRows = shifted(kSparseWidth * sizeof(uint16_t), rOff);
      contents<uint16_t>(sparseRows)[0] = floatToBf16(4096.0f);
      for (uint32_t i = 1; i < 32; ++i) contents<uint16_t>(sparseRows)[256 * i] = floatToBf16(1.0f);
      metal::MetalBuffer fusedStream = zeroed(backend, kSparseWidth * sizeof(float));
      metal::MetalBuffer twoStream = zeroed(backend, kSparseWidth * sizeof(float));
      metal::MetalBuffer fusedOut = shifted(uint64_t{8} * kSparseWidth * sizeof(uint16_t), oOff);
      metal::MetalBuffer twoOut = shifted(uint64_t{8} * kSparseWidth * sizeof(uint16_t), oOff);
      metal::CommandGraph unfused, fused;
      ops::Normalization::addRmsResidual(unfused, sparseRows, postUnit, twoStream, kSparseWidth, 1);
      ops::Normalization::addRms(unfused, {twoStream, ops::FloatOutput::Float32}, nextUnit, twoOut, kSparseWidth, 1);
      ops::Normalization::addRmsResidualRms(fused, sparseRows, postUnit, fusedStream, nextUnit, fusedOut, kSparseWidth,
                                            1);
      static_cast<void>(backend.submitCommandAsync(unfused.dispatches()).wait());
      static_cast<void>(backend.submitCommandAsync(fused.dispatches()).wait());
      const auto steps = [](uint32_t a, uint32_t b) { return a > b ? a - b : b - a; };
      for (uint32_t c = 0; c < kSparseWidth; ++c) {
        const uint32_t fs = std::bit_cast<uint32_t>(contents<float>(fusedStream)[c]);
        const uint32_t ts = std::bit_cast<uint32_t>(contents<float>(twoStream)[c]);
        const uint16_t fo = contents<uint16_t>(fusedOut)[c], to = contents<uint16_t>(twoOut)[c];
        require(steps(fs, ts) <= 1 && steps(fo, to) <= 1,
                "sparse mixed-alignment fused vs unfused exceeded 1 step");
      }
    }
  }
  std::cout << "norm alignment, non-vector widths and sparse reduction: PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: normalization METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkEpsilons(backend);
    checkAlignmentAndEdgeReductions(backend);
    // The widths of each path: a row a thread streams, one it holds in registers, and one of more than a chunk of them.
    constexpr std::array<std::pair<uint32_t, uint32_t>, 8> kShapes{
        {{2048, 1}, {2048, 64}, {2048, 65}, {6656, 1}, {6656, 8}, {6656, 64}, {6656, 512}, {10240, 3}}};
    constexpr std::array<std::pair<double, bool>, 4> kNorms{{{SPLASH_RMS_EPSILON, false},
                                                             {SPLASH_RMS_EPSILON, true},
                                                             {SPLASH_RMS_EPSILON_E5, false},
                                                             {SPLASH_RMS_EPSILON_E5, true}}};
    for (const auto &[epsilon, float32] : kNorms)
      for (const bool table : {false, true}) {
        Errors all;
        for (const auto &[width, rows] : kShapes) all.add(checkNorm(backend, width, rows, float32, epsilon, table));
        std::cout << "RMS norm" << (table ? " with Table16" : "") << ": epsilon "
                  << epsilonName(epsilon) << (float32 ? " F32" : " bf16")
                  << " weights, rows of 2048, 6656 and 10240 at root mean squares 0 to 3000: worst error "
                  << all.worst << " bf16 steps, RMS " << all.rms() << " PASS\n";
      }
    // The norms of a stream held in fp32: into bf16 rows, plain and with Table16, and in place into fp32 rows.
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
