#pragma once


#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Normalization.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace splash::test {

// F32 as a GGUF stores them, bf16 otherwise.
template <class Value>
ops::NormWeights makeNormWeights(metal::MetalBackend &backend, uint32_t size, bool float32,
                                 Value value, double epsilon = SPLASH_RMS_EPSILON) {
  ops::NormWeights norm{{}, float32, epsilon};
  norm.buffer = sharedBuffer(backend, norm.bytes(size));
  for (uint32_t index = 0; index < size; ++index) {
    const float weight = value(index);
    if (float32)
      static_cast<float *>(norm.buffer.contents())[index] = weight;
    else
      static_cast<uint16_t *>(norm.buffer.contents())[index] = floatToBf16(weight);
  }
  return norm;
}

inline double normWeight(const ops::NormWeights &norm, uint32_t index) {
  return norm.float32
      ? static_cast<const float *>(norm.buffer.contents())[index]
      : bf16ToFloat(static_cast<const uint16_t *>(norm.buffer.contents())[index]);
}

// The fp64 RMS norm of a row, a bf16 one or an fp32 one of a residual stream.
inline double rowValue(uint16_t value) { return bf16ToFloat(value); }
inline double rowValue(float value) { return value; }
template <class T>
inline std::vector<double> rmsNorm(const T *row, const ops::NormWeights &norm, uint32_t size) {
  double squares = 0;
  for (uint32_t index = 0; index < size; ++index) {
    const double value = rowValue(row[index]);
    squares += value * value;
  }
  const double inverse = 1 / std::sqrt(squares / size + norm.epsilon);
  std::vector<double> normalized(size);
  for (uint32_t index = 0; index < size; ++index)
    normalized[index] = rowValue(row[index]) * inverse * normWeight(norm, index);
  return normalized;
}

// Up to the fp32 arithmetic's noise. A norm whose weights were rounded to bf16 on the way misses this for about a
// quarter of its values.
inline bool roundedOnceToBf16(uint16_t got, double exact) {
  return std::fabs(bf16ToFloat(got) - exact) <=
      0.5 * ulpBf16(float(exact)) * (1 + 1.0 / 256);
}

} // namespace splash::test
