#include "video/image/TorchGenerator.hpp"

#include <math.h>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace splash::video::image {
namespace {

// ATen normal_fill_16 (mean 0, std 1) over data[j], data[j + 8], with libm's logf and one __sincosf_stret per angle,
// and the + 0 of torch's fma(value, std 1, mean 0).
void fill16(float *data) {
#pragma clang fp contract(off)
  for (int j = 0; j < 8; ++j) {
    const float u1 = 1.0f - data[j];
    const float u2 = data[j + 8];
    const float radius = std::sqrt(-2.0f * logf(u1));
    const float theta = static_cast<float>(2.0f * std::numbers::pi_v<double> * u2);
    const struct __float2 trig = __sincosf_stret(theta);
    const float first = radius * trig.__cosval;
    const float second = radius * trig.__sinval;
    data[j] = first + 0.0f;
    data[j + 8] = second + 0.0f;
  }
}

} // namespace

TorchGenerator::TorchGenerator(uint64_t seed)
    : engine_(static_cast<std::mt19937::result_type>(seed & 0xffffffffu)) {}

// at::uniform_real_distribution<float>(0, 1): the low 24 bits of one 32-bit draw, times 2^-24
float TorchGenerator::uniform() {
  ++words_;
  return static_cast<float>(engine_() & ((1u << 24) - 1)) * (1.0f / static_cast<float>(1u << 24));
}

void TorchGenerator::randn(size_t count, float *out) {
  if (count < 16)
    throw std::invalid_argument("TorchGenerator::randn: " + std::to_string(count) + " < 16 elements");
  for (size_t i = 0; i < count; ++i) out[i] = uniform();
  for (size_t i = 0; i + 16 <= count; i += 16) fill16(out + i);
  if (count % 16) {
    float *tail = out + count - 16;
    for (int i = 0; i < 16; ++i) tail[i] = uniform();
    fill16(tail);
  }
}

} // namespace splash::video::image
