#include "diffusion/AffineMap.hpp"

#include "ParallelFor.hpp"

// Its BLAS header of today; the one it includes by default is deprecated.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>

namespace splash::diffusion {

void AffineMap::apply(const float *rows, size_t count, float *output) const {
  multiply(rows, count, output);
  parallelFor(count, [&](size_t row, unsigned) {
    float *values = output + row * outputs();
    vDSP_vadd(values, 1, bias.data(), 1, values, 1, outputs());
  });
}

std::vector<float> AffineMap::apply(std::span<const float> row) const {
  std::vector<float> result(outputs());
  apply(row.data(), 1, result.data());
  return result;
}

AffineMap AffineMap::after(const AffineMap &first) const {
  AffineMap both{std::vector<float>(outputs() * first.inputs()), apply(first.bias)};
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, outputs(), first.inputs(), inputs(), 1.0f, weights.data(),
              inputs(), first.weights.data(), first.inputs(), 0.0f, both.weights.data(), first.inputs());
  return both;
}

// A normalized row is (row - mean) times one factor, so both go to the map's
// few outputs instead of the row's thousands of values.
void AffineMap::applyNormalized(const float *rows, size_t count, float epsilon, bool centered, float *output) const {
  multiply(rows, count, output);
  std::vector<float> sums(outputs());  // of each output's weights, by which a row's mean reaches it
  if (centered)
    for (size_t i = 0; i < outputs(); ++i) vDSP_sve(&weights[i * inputs()], 1, &sums[i], inputs());
  parallelFor(count, [&](size_t row, unsigned) {
    const float *const from = rows + row * inputs();
    float *const values = output + row * outputs();
    float mean = 0.0f;
    if (centered) vDSP_meanv(from, 1, &mean, inputs());
    const float less = -mean, scale = normalizer(from, inputs(), epsilon, mean);
    vDSP_vsma(sums.data(), 1, &less, values, 1, values, 1, outputs());
    vDSP_vsma(values, 1, &scale, bias.data(), 1, values, 1, outputs());
  });
}

void AffineMap::multiply(const float *rows, size_t count, float *output) const {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, outputs(), inputs(), 1.0f, rows, inputs(),
              weights.data(), inputs(), 0.0f, output, outputs());
}

float normalizer(const float *row, size_t width, float epsilon, float mean) {
  float squares = 0.0f;
  vDSP_svesq(row, 1, &squares, width);
  return 1.0f / std::sqrt(squares / float(width) - mean * mean + epsilon);
}

// x / 2 (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))
void gelu(std::span<float> values) {
  std::vector<float> curve(values.size());
  std::ranges::transform(values, curve.begin(), [](float x) { return 0.79788456f * (x + 0.044715f * x * x * x); });
  const int count = static_cast<int>(curve.size());
  vvtanhf(curve.data(), curve.data(), &count);
  std::ranges::transform(values, curve, values.begin(), [](float x, float y) { return 0.5f * x * (1.0f + y); });
}

void silu(std::span<float> values) {
  for (float &value : values) value /= 1.0f + std::exp(-value);
}

} // namespace splash::diffusion
