// Muse Glimmer's norms and logits (model/MuseGlimmer.hpp) against fp64:
// the post norms' residual + rms(x) w (norm_rms_add, bf16 and F32 weights)
// and the embedding's rms(x) (norm_rms_unweighted), each at the epsilon it is
// given, in place over its input or residual as the layers run them; its
// other norms and its draft's at its stated epsilon (NormWeights::epsilon); and the
// head's scaled finish (logit_finish, ops::LogitFinish); then the
// buffers each reaches and the values each refuses.
//
//   glimmer-norms METALLIB

#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/MuseGlimmer.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Normalization.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace splash;
using test::bf16ToFloat;
using test::floatToBf16;
using test::rejects;
using test::require;

void run(metal::MetalBackend &backend, metal::CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

std::vector<uint16_t> bf16Rows(std::mt19937 &random, uint32_t count, float spread) {
  std::normal_distribution<float> value(0.0F, spread);
  std::vector<uint16_t> rows(count);
  for (uint16_t &row : rows) row = floatToBf16(value(random));
  return rows;
}

metal::MetalBuffer upload(metal::MetalBackend &backend, const std::vector<uint16_t> &values) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, values.size() * 2);
  std::memcpy(buffer.contents(), values.data(), values.size() * 2);
  return buffer;
}

// The fp64 inverse RMS of a bf16 row at `epsilon`.
double inverseRms(const uint16_t *row, uint32_t width, double epsilon) {
  double squares = 0;
  for (uint32_t column = 0; column < width; ++column) {
    const double value = bf16ToFloat(row[column]);
    squares += value * value;
  }
  return 1 / std::sqrt(squares / width + epsilon);
}

// Whether `got` is `exact` rounded once to bf16, up to the fp32 arithmetic of
// `terms` (the magnitudes the kernel adds) and its reduction.
bool roundedOnce(uint16_t got, double exact, double terms) {
  return std::fabs(bf16ToFloat(got) - exact) <= 0.5 * test::ulpBf16(float(exact)) * (1 + 1.0 / 256) + 4e-7 * terms;
}

// Where the output lands: its own buffer, over the input, or over the
// residual.
enum class Output { Separate, OverInput, OverResidual };

// Rows of the post norm: rows of `width`, the residual of order 1 and the
// block's output of `spread`, at `epsilon`, against residual + x inv w.
void checkRmsAdd(metal::MetalBackend &backend, uint32_t width, uint32_t rows, bool float32, float spread,
                 float epsilon, Output where) {
  std::mt19937 random(width * 31 + rows + (float32 ? 7 : 0) + static_cast<uint32_t>(where));
  const std::vector<uint16_t> input = bf16Rows(random, width * rows, spread);
  const std::vector<uint16_t> residual = bf16Rows(random, width * rows, 1.0F);
  std::normal_distribution<float> weight(1.0F, 0.3F);
  const ops::NormWeights norm = test::makeNormWeights(backend, width, float32, [&](uint32_t) { return weight(random); });
  const metal::MetalBuffer inputBuffer = upload(backend, input), residualBuffer = upload(backend, residual);
  const metal::MetalBuffer output = where == Output::OverInput      ? inputBuffer
                                    : where == Output::OverResidual ? residualBuffer
                                                                    : test::sharedBuffer(backend, input.size() * 2);
  metal::CommandGraph graph;
  ops::Normalization::addRmsAdd(graph, inputBuffer, norm, residualBuffer, output, width, rows, epsilon);
  run(backend, graph);
  const auto *got = static_cast<const uint16_t *>(output.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    const double inverse = inverseRms(&input[row * width], width, epsilon);
    for (uint32_t column = 0; column < width; ++column) {
      const size_t at = size_t{row} * width + column;
      const double normalized = bf16ToFloat(input[at]) * inverse * test::normWeight(norm, column);
      const double base = bf16ToFloat(residual[at]);
      require(roundedOnce(got[at], base + normalized, std::fabs(base) + std::fabs(normalized)),
              "norm_rms_add width " + std::to_string(width) + " row " + std::to_string(row) + " column " +
                  std::to_string(column) + ": " + std::to_string(bf16ToFloat(got[at])) + " against " +
                  std::to_string(base + normalized));
    }
  }
}

void checkRmsUnweighted(metal::MetalBackend &backend, uint32_t width, uint32_t rows, float spread, float epsilon,
                        bool inPlace) {
  std::mt19937 random(width * 17 + rows);
  const std::vector<uint16_t> input = bf16Rows(random, width * rows, spread);
  const metal::MetalBuffer inputBuffer = upload(backend, input);
  const metal::MetalBuffer output = inPlace ? inputBuffer : test::sharedBuffer(backend, input.size() * 2);
  metal::CommandGraph graph;
  ops::Normalization::addRmsUnweighted(graph, inputBuffer, output, width, rows, epsilon);
  run(backend, graph);
  const auto *got = static_cast<const uint16_t *>(output.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    const double inverse = inverseRms(&input[row * width], width, epsilon);
    for (uint32_t column = 0; column < width; ++column) {
      const size_t at = size_t{row} * width + column;
      const double exact = bf16ToFloat(input[at]) * inverse;
      require(roundedOnce(got[at], exact, std::fabs(exact)),
              "norm_rms_unweighted width " + std::to_string(width) + " row " + std::to_string(row) + " column " +
                  std::to_string(column));
    }
  }
}

// The epsilon is the one given: rows small enough that 1e-5 and 1e-8 give
// norms apart by far more than a bf16 step.
void checkEpsilonMatters(metal::MetalBackend &backend) {
  constexpr uint32_t kWidth = 512;
  std::mt19937 random(5);
  const std::vector<uint16_t> input = bf16Rows(random, kWidth, 1e-3F);
  std::vector<float> means;
  for (const float epsilon : {1e-8F, 1e-5F}) {
    const metal::MetalBuffer buffer = upload(backend, input);
    metal::CommandGraph graph;
    ops::Normalization::addRmsUnweighted(graph, buffer, buffer, kWidth, 1, epsilon);
    run(backend, graph);
    double squares = 0;
    for (uint32_t column = 0; column < kWidth; ++column) {
      const double value = bf16ToFloat(static_cast<const uint16_t *>(buffer.contents())[column]);
      squares += value * value;
    }
    means.push_back(static_cast<float>(squares / kWidth));
  }
  require(std::fabs(means[0] - 1.0F) < 0.02F && means[1] < 0.2F,
          "the epsilon norms do not take their epsilon: mean squares " + std::to_string(means[0]) + " at 1e-8, " +
              std::to_string(means[1]) + " at 1e-5");
}

// The norms at its stated epsilon (ops::NormWeights::epsilon): those before
// its attention and its FFN, its q/k and final norms (F32) and its draft's
// (bf16) run the register kernels at it, plain or writing the register
// tile's table (Table16), whose rows are the fp64 norm at 1e-5 rounded once.
// Every other row is of spread 1e-3, a mean square below the epsilon, where a
// norm at 1e-6 is 2.3 times the one at 1e-5. A row of 512 runs the register
// kernel too, not the staged one, which runs at SPLASH_RMS_EPSILON alone.
void checkStatedNorm(metal::MetalBackend &backend, uint32_t width, uint32_t rows, bool float32,
                     ops::LinearInput layout) {
  std::mt19937 random(width * 13 + rows + (float32 ? 3 : 0));
  std::vector<uint16_t> input;
  for (uint32_t row = 0; row < rows; ++row) {
    const std::vector<uint16_t> values = bf16Rows(random, width, row % 2 ? 1e-3F : 1.0F);
    input.insert(input.end(), values.begin(), values.end());
  }
  std::normal_distribution<float> weight(1.0F, 0.3F);
  ops::NormWeights norm = test::makeNormWeights(backend, width, float32, [&](uint32_t) { return weight(random); });
  norm.epsilon = model::MuseGlimmerLayout{}.statedNormEpsilon;
  const metal::MetalBuffer inputBuffer = upload(backend, input);
  const metal::MetalBuffer output = test::sharedBuffer(backend, input.size() * 2);
  const uint32_t tableRows = (rows + 7) / 8 * 8;
  const ops::LinearScratch scratch{
      .input = test::sharedBuffer(backend, ops::tableBytes(width, tableRows)),
      .sums = test::sharedBuffer(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, tableRows))};
  metal::CommandGraph graph;
  static_cast<void>(ops::Normalization::addRms(graph, inputBuffer, norm, output, width, rows, scratch, layout));
  const std::string kernel = std::string(layout == ops::LinearInput::Table16 ? "norm_rms_table16_decode" : "norm_rms") +
                             (float32 ? "_f32" : "");
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel,
          "a norm at the stated epsilon runs " + graph.dispatches()[0].pipelineName + ", not " + kernel);
  run(backend, graph);
  const auto *got = static_cast<const uint16_t *>(output.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    const std::vector<double> exact = test::rmsNorm(&input[size_t{row} * width], norm, width);
    for (uint32_t column = 0; column < width; ++column)
      require(test::roundedOnceToBf16(got[size_t{row} * width + column], exact[column]),
              kernel + " width " + std::to_string(width) + " row " + std::to_string(row) + " column " +
                  std::to_string(column) + ": " + std::to_string(bf16ToFloat(got[size_t{row} * width + column])) +
                  " against " + std::to_string(exact[column]));
  }
}

// `rows` rows of `vocabulary` logits through a finish, then canaries it
// leaves: each token's c tanh(s l / c) (s l without a softcap), -infinity
// past its tokens.
void checkLogits(metal::MetalBackend &backend, ops::LogitFinishValues finish, uint32_t vocabulary, uint32_t rows) {
  constexpr uint32_t kCanaries = 300;
  constexpr float kCanary = 12345.0F;
  const uint64_t count = uint64_t{vocabulary} * rows;
  std::mt19937 random(static_cast<uint32_t>(count));
  std::normal_distribution<float> logit(0.0F, 60.0F);
  std::vector<float> logits(count + kCanaries, kCanary);
  for (uint64_t index = 0; index < count; ++index) logits[index] = logit(random);
  logits[0] = 1e30F;
  if (count > 1) logits[1] = -1e30F;
  metal::MetalBuffer buffer = test::sharedBuffer(backend, logits.size() * sizeof(float));
  std::memcpy(buffer.contents(), logits.data(), logits.size() * sizeof(float));
  metal::CommandGraph graph;
  ops::LogitFinish::add(graph, buffer, vocabulary, rows, finish);
  run(backend, graph);
  const auto *got = static_cast<const float *>(buffer.contents());
  for (uint64_t index = 0; index < count; ++index) {
    if (index % vocabulary >= finish.tokens) {
      require(got[index] == -INFINITY, "a padding logit was not -infinity");
      continue;
    }
    const double scaled = double(logits[index]) * finish.scale;
    const double exact = finish.softcap > 0 ? finish.softcap * std::tanh(scaled / finish.softcap) : scaled;
    require(std::fabs(got[index] - exact) <= 4e-7 * std::fabs(scaled) + 4e-6 * finish.softcap + 1e-30,
            "logit " + std::to_string(index) + " of " + std::to_string(count) + ": " + std::to_string(got[index]) +
                " against " + std::to_string(exact));
  }
  for (uint64_t index = count; index < logits.size(); ++index)
    require(got[index] == kCanary, "the logit finish wrote past its logits");
}

void checkBounds(metal::MetalBackend &backend) {
  constexpr uint32_t kWidth = 96, kRows = 3;
  constexpr uint64_t kRowsBytes = uint64_t{kWidth} * kRows * 2;
  for (const bool float32 : {false, true}) {
    const uint64_t weight = uint64_t{kWidth} * (float32 ? 4 : 2);
    test::requireExtents(backend,
                         std::initializer_list<test::BufferExtent>{{0, kRowsBytes, 2, "norm input"},
                                                                   {1, weight, float32 ? 4U : 2U, "norm weight"},
                                                                   {2, kRowsBytes, 2, "norm residual"},
                                                                   {3, kRowsBytes, 2, "norm output"}},
                         [&](metal::CommandGraph &graph, const std::vector<metal::MetalBuffer> &b) {
                           ops::Normalization::addRmsAdd(graph, b[0], {b[1], float32}, b[2], b[3], kWidth, kRows,
                                                         1e-8F);
                         });
  }
  test::requireExtents(backend,
                       std::initializer_list<test::BufferExtent>{{0, kRowsBytes, 2, "norm input"},
                                                                 {1, kRowsBytes, 2, "norm output"}},
                       [&](metal::CommandGraph &graph, const std::vector<metal::MetalBuffer> &b) {
                         ops::Normalization::addRmsUnweighted(graph, b[0], b[1], kWidth, kRows, 1e-5F);
                       });
  test::requireExtents(backend, std::initializer_list<test::BufferExtent>{{0, 1000 * 4, 4, "logits"}},
                       [&](metal::CommandGraph &graph, const std::vector<metal::MetalBuffer> &b) {
                         ops::LogitFinish::add(graph, b[0], 1000, 1, {20.0F, 1000, 0.5F});
                       });
  const metal::MetalBuffer any = test::sharedBuffer(backend, 1 << 16);
  const ops::NormWeights norm{any, false};
  metal::CommandGraph refused;
  rejects([&] { ops::Normalization::addRmsAdd(refused, any, norm, any, any, 0, 1, 1e-8F); }, "a width and an epsilon",
          "a norm of no width was accepted");
  rejects([&] { ops::Normalization::addRmsUnweighted(refused, any, any, 64, 1, -1e-5F); },
          "a width and an epsilon", "a negative epsilon was accepted");
  rejects([&] { ops::Normalization::addRmsUnweighted(refused, any, any, 64, 1, NAN); }, "a width and an epsilon",
          "a NaN epsilon was accepted");
  rejects([&] { ops::Normalization::addRmsAdd(refused, any, {any, false, 1e-5F}, any, any, 64, 1, 1e-8F); },
          "not at its weights'", "a post norm at another epsilon than its weights' was accepted");
  const ops::RmsNormEpilogue epilogue{{any, false, 1e-5F}, any, any, any};
  rejects([&] { static_cast<void>(epilogue.params(1, 64, 1)); }, "default epsilon alone",
          "an RMS norm epilogue at a stated epsilon was accepted");
  rejects([&] { ops::LogitFinish::add(refused, any, 16, 1, {-20.0F, 16, 0.5F}); }, "invalid logit finish",
          "a negative softcap was accepted");
  rejects([&] { ops::LogitFinish::add(refused, any, 16, 1, {20.0F, 16, INFINITY}); }, "invalid logit finish",
          "an infinite scale was accepted");
  require(refused.empty(), "a refused norm or transform encoded a dispatch");
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: glimmer-norms METALLIB");
    metal::MetalBackend backend(argv[1]);
    constexpr model::MuseGlimmerLayout kGlimmer;
    const uint32_t hidden = kGlimmer.hiddenSize;
    for (const bool float32 : {true, false})
      for (const Output where : {Output::Separate, Output::OverInput, Output::OverResidual}) {
        checkRmsAdd(backend, hidden, 5, float32, 4.0F, kGlimmer.postNormEpsilon, where);
        checkRmsAdd(backend, 300, 9, float32, 0.05F, 1e-5F, where);
      }
    checkRmsAdd(backend, 7, 2, true, 1.0F, 1e-8F, Output::Separate);
    std::cout << "norm_rms_add PASS\n";
    checkRmsUnweighted(backend, hidden, 6, 0.02F, kGlimmer.embeddingNormEpsilon, true);
    checkRmsUnweighted(backend, hidden, 6, 0.02F, kGlimmer.embeddingNormEpsilon, false);
    checkRmsUnweighted(backend, 129, 3, 3.0F, 1e-8F, true);
    checkEpsilonMatters(backend);
    std::cout << "norm_rms_unweighted PASS\n";
    for (const bool float32 : {true, false}) {
      for (const ops::LinearInput layout : {ops::LinearInput::Plain, ops::LinearInput::Table16})
        checkStatedNorm(backend, hidden, 8, float32, layout);
      checkStatedNorm(backend, hidden, 5, float32, ops::LinearInput::Plain);
      checkStatedNorm(backend, 512, 3, float32, ops::LinearInput::Plain);
    }
    std::cout << "norms at the stated epsilon PASS\n";
    checkLogits(backend, kGlimmer.logitFinish(), kGlimmer.vocabularySize, 3);
    checkLogits(backend, kGlimmer.logitFinish(), kGlimmer.vocabularySize, 1);
    checkLogits(backend, {.tokens = 1000, .scale = 0.25F}, 1000, 2);
    checkLogits(backend, {.softcap = 20.0F, .tokens = 250, .scale = 0.5F}, 257, 2);
    std::cout << "scaled logit_finish PASS\n";
    checkBounds(backend);
    std::cout << "bounds PASS\n";
    std::cout << "Muse Glimmer norms and logits: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "glimmer-norms: " << error.what() << '\n';
    return 1;
  }
}
