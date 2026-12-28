#pragma once

// An independent fp64 reference of the rotated KV formats (kernels/common/kv_rotation.h, kv_packed.h).

#include "LinearNumerics.hpp"
#include "TestChecks.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace splash::test {

// The dimensions that share a factor.
inline constexpr uint32_t kCodeGroup = 32;
static_assert(kv::formatFacts(kv::Format::Rotated4)->codeGroup == kCodeGroup);

inline uint32_t keyBits(kv::Format format) { return kv::formatFacts(format)->dataBits; }
inline uint32_t valueBits(kv::Format format) {
  const kv::FormatFacts *facts = kv::formatFacts(format);
  return facts->valueBits ? facts->valueBits : facts->dataBits;
}
inline bool quantized(kv::Format format) { return kv::formatFacts(format)->tokenScaleBytes != 0; }

// Dimension d's sign: bit d % 32 of the kernels' eight words.
inline double rotationSign(uint32_t dimension) {
  constexpr std::array<uint32_t, 8> kWords{0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2f8bu,
                                           0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu, 0x165667b1u};
  return (kWords[(dimension / 32) % 8] >> (dimension % 32)) & 1u ? -1.0 : 1.0;
}

// The unnormalized Walsh-Hadamard transform of a power-of-two vector.
inline void hadamard(std::vector<double> &values) {
  for (size_t stride = 1; stride < values.size(); stride *= 2)
    for (size_t i = 0; i < values.size(); ++i)
      if (!(i & stride)) {
        const double x = values[i], y = values[i + stride];
        values[i] = x + y;
        values[i + stride] = x - y;
      }
}

// R x = H diag(s) x / sqrt(D), and R^T y = diag(s) H y / sqrt(D).
inline std::vector<double> rotate(std::span<const double> head) {
  std::vector<double> result(head.size());
  for (size_t d = 0; d < head.size(); ++d) result[d] = head[d] * rotationSign(uint32_t(d));
  hadamard(result);
  for (double &value : result) value /= std::sqrt(double(head.size()));
  return result;
}

inline std::vector<double> unrotate(std::span<const double> head) {
  std::vector<double> result(head.begin(), head.end());
  hadamard(result);
  for (size_t d = 0; d < head.size(); ++d) result[d] *= rotationSign(uint32_t(d)) / std::sqrt(double(head.size()));
  return result;
}

// `maximum` is the row's largest magnitude, 127 scales; `extreme` the group's value of largest magnitude.
inline int q4Factor(double extreme, double maximum) {
  return maximum == 0 ? 0 : int(std::nearbyint(-127.0 * extreme / maximum));
}
inline int q4Level(uint32_t code, int factor) {
  const int signed_code = int(code & 0xfu) - (code & 0x8u ? 16 : 0);
  return (signed_code * factor + 4) >> 3;
}
// As the store's search, in fp32.
inline constexpr std::array<float, 8> kSearchShrink{1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f, 0.82f, 0.79f};
inline double q4Step(int factor, double scale) { return factor * scale / 8; }
inline uint32_t q4Code(double value, int factor, double scale) {
  const double step = q4Step(factor, scale);
  return step == 0 ? 0 : uint32_t(int(std::clamp(std::nearbyint(value / step), -8.0, 7.0))) & 0xfu;
}
// Of a tie, the positive one.
inline double q4Extreme(std::span<const double> row, uint32_t first) {
  double extreme = 0;
  for (uint32_t d = first; d < first + kCodeGroup; ++d)
    if (std::fabs(row[d]) > std::fabs(extreme) || (std::fabs(row[d]) == std::fabs(extreme) && row[d] > extreme))
      extreme = row[d];
  return extreme;
}

inline uint32_t tensorBits(kv::Format format, uint32_t tensor) {
  return tensor == SPLASH_KV_KEYS ? keyBits(format) : valueBits(format);
}

// With a 4-bit tensor's factors.
inline uint64_t headBytes(kv::Layout layout, uint32_t tensor) {
  uint64_t bytes = 0;
  for (const uint64_t part : layout.tokenParts(tensor == SPLASH_KV_VALUES)) bytes += part * kv::kPageTokens;
  return bytes;
}

// The byte of a page's slab that holds dimension d of `token` of a head, and that of its group's factor.
inline uint64_t elementByte(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token, uint32_t d) {
  const uint32_t bits = tensorBits(layout.format, tensor);
  const uint32_t values = bits == 4 ? 2 : 1, dimension = layout.headDimension / values;
  const uint64_t element = tensor == SPLASH_KV_KEYS || layout.valuesTokenMajor
                               ? uint64_t{token} * dimension + d / values
                               : uint64_t{d / values} * kv::kPageTokens + token;
  return head * headBytes(layout, tensor) + element * (bits == 16 ? 2 : 1);
}

inline uint64_t factorByte(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token, uint32_t d) {
  const uint32_t groups = layout.headDimension / kCodeGroup, group = d / kCodeGroup;
  const std::array<uint64_t, 2> parts = layout.tokenParts(tensor == SPLASH_KV_VALUES);
  const uint64_t place = tensor == SPLASH_KV_KEYS || layout.valuesTokenMajor
                             ? uint64_t{token} * groups + group
                             : uint64_t{group} * kv::kPageTokens + token;
  return head * headBytes(layout, tensor) + kv::kPageTokens * parts[0] + place;
}

inline std::vector<uint64_t> rowBytes(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token) {
  const uint32_t bits = tensorBits(layout.format, tensor);
  std::vector<uint64_t> bytes;
  for (uint32_t d = 0; d < layout.headDimension; d += bits == 4 ? 2 : 1)
    for (uint64_t byte = 0; byte < (bits == 16 ? 2u : 1u); ++byte)
      bytes.push_back(elementByte(layout, tensor, head, token, d) + byte);
  if (bits == 4)
    for (uint32_t d = 0; d < layout.headDimension; d += kCodeGroup)
      bytes.push_back(factorByte(layout, tensor, head, token, d));
  return bytes;
}

inline double storedValue(kv::Layout layout, uint32_t tensor, const std::byte *data, const float *scales, uint32_t head,
                          uint32_t token, uint32_t d) {
  const uint32_t bits = tensorBits(layout.format, tensor);
  const std::byte *at = data + elementByte(layout, tensor, head, token, d);
  if (bits == 16) {
    uint16_t value = 0;
    std::memcpy(&value, at, sizeof(value));
    const uint32_t widened = uint32_t{value} << 16;
    float result = 0;
    std::memcpy(&result, &widened, sizeof(result));
    return result;
  }
  const double scale = scales[splash_kv_scale_element(head, token)];
  if (bits == 8) return double(int8_t(*at)) * scale;
  const uint32_t code = (uint32_t(*at) >> (d % 2 ? 4 : 0)) & 0xfu;
  return q4Level(code, int(int8_t(data[factorByte(layout, tensor, head, token, d)]))) * scale;
}

// Each group's factor is one that the search tries, of least squared error within the error of the values; each code is
// its value's nearest; the scale is the least-squares fit to the stored levels.
inline void checkSearchedRow(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token,
                             const std::vector<double> &expected, double maximum, double error, const std::byte *data,
                             double stored) {
  const uint32_t kDim = layout.headDimension;
  if (maximum == 0) {
    require(stored == 0, "a 4-bit tensor's zero row has a scale");
    return;
  }
  const double scale = maximum / 127, slack = error / std::max(scale, 1e-30);
  const auto levelOf = [&](uint32_t d, int factor) {
    const uint32_t code = (uint32_t(data[elementByte(layout, tensor, head, token, d)]) >> (d % 2 ? 4 : 0)) & 0xfu;
    return q4Level(code, factor);
  };
  const auto nearest = [&](double z, int factor) {
    double best = std::numeric_limits<double>::infinity();
    for (uint32_t code = 0; code < 16; ++code) best = std::min(best, std::fabs(z - q4Level(code, factor)));
    return best;
  };
  double xt = 0, tt = 0;
  for (uint32_t first = 0; first < kDim; first += kCodeGroup) {
    const int factor = int(int8_t(data[factorByte(layout, tensor, head, token, first)]));
    // The error can make another value the extreme, or move the factor by one.
    const double extreme = q4Extreme(expected, first);
    std::vector<int> bases;
    for (uint32_t g = first; g < first + kCodeGroup; ++g)
      if (std::fabs(expected[g]) >= std::fabs(extreme) - 2 * error)
        for (int b = q4Factor(expected[g], maximum) - 1; b <= q4Factor(expected[g], maximum) + 1; ++b)
          bases.push_back(b);
    bool candidate = false;
    double least = -1;
    for (const int b : bases) {
      bool mine = false;
      double fewest = std::numeric_limits<double>::infinity();
      for (const float shrink : kSearchShrink) {
        const int f = int(std::nearbyint(float(b) * shrink));
        mine = mine || f == factor;
        double sum = 0;
        for (uint32_t d = first; d < first + kCodeGroup; ++d) sum += std::pow(nearest(expected[d] / scale, f), 2);
        fewest = std::min(fewest, sum);
      }
      if (mine) least = std::max(least, fewest);
      candidate = candidate || mine;
    }
    require(candidate, "a 4-bit group factor is not a candidate of its extreme's: factor " + std::to_string(factor) +
                           ", extreme's " + std::to_string(q4Factor(extreme, maximum)) + ", tensor " +
                           std::to_string(tensor) + ", group " + std::to_string(first / kCodeGroup));
    double own = 0;
    for (uint32_t d = first; d < first + kCodeGroup; ++d) {
      const double z = expected[d] / scale;
      const int level = levelOf(d, factor);
      require(std::fabs(z - level) <= nearest(z, factor) + 2 * slack + 1e-3,
              "a 4-bit code is not its value's nearest level at its group's factor");
      own += (z - level) * (z - level);
      xt += expected[d] * level;
      tt += double(level) * level;
    }
    require(own <= least * (1 + 1e-3) + 64 * slack * (1 + std::sqrt(least)) + 1e-3,
            "a 4-bit group factor is not the search's of least squared error");
  }
  const double fit = tt > 0 ? xt / tt : 0;
  require(std::fabs(stored - fit) <= 1e-4 * std::fabs(fit) + error / 8,
          "a 4-bit tensor's scale is not the least-squares fit of its row to its levels");
}

// One head's row against the fp64 head before its rotation, `reference`, within `bound` a dimension. A rotated value
// moves by at most the bounds' sum over sqrt(D). `value_bound`: as `bound`, of values that a kernel computed.
template <class Slab>
void checkRotatedRow(kv::Layout layout, bool query, uint32_t head, uint32_t token, const std::vector<double> &reference,
                     const std::vector<double> &bound, const uint16_t *values, const uint16_t *staged, Slab slab,
                     std::span<const double> value_bound = {}) {
  const uint32_t kDim = layout.headDimension;
  double drift = 1e-6;
  for (const double each : bound) drift += each / std::sqrt(double(kDim));
  const std::vector<double> rotated = rotate(reference);
  if (query) {
    for (uint32_t d = 0; d < kDim; ++d)
      require(std::fabs(bf16ToFloat(staged[d]) - rotated[d]) <= ulpBf16(float(rotated[d])) + drift,
              "a rotated format's staged query is not its rotated head");
    return;
  }
  std::vector<double> value(kDim);
  for (uint32_t d = 0; d < kDim; ++d) value[d] = bf16ToFloat(values[d]);
  double value_drift = 1e-6;
  for (const double each : value_bound) value_drift += each / std::sqrt(double(kDim));
  for (const auto &[tensor, scales, expected, error] :
       {std::tuple{SPLASH_KV_KEYS, SPLASH_KV_KEY_SCALES, rotated, drift},
        std::tuple{SPLASH_KV_VALUES, SPLASH_KV_VALUE_SCALES, rotate(value), value_drift}}) {
    const auto *scale = reinterpret_cast<const float *>(slab(scales));
    const double stored = scale[splash_kv_scale_element(head, token % 32)];
    double maximum = 0;
    for (const double each : expected) maximum = std::max(maximum, std::fabs(each));
    const double wanted = maximum / 127;
    if (tensorBits(layout.format, tensor) == 4) {
      checkSearchedRow(layout, tensor, head, token % 32, expected, maximum, error, slab(tensor), stored);
      continue;
    }
    require(std::fabs(stored - wanted) <= 1e-5 * wanted + error / 127,
            "a rotated format's scale is not its row's largest magnitude over 127");
    for (uint32_t d = 0; d < kDim; ++d) {
      const double read = storedValue(layout, tensor, slab(tensor), scale, head, token % 32, d);
      require(std::fabs(read - expected[d]) <= 0.5 * stored * (1 + 1e-4) + error,
              "a rotated format's INT8 code is not its value over its scale, rounded");
    }
  }
}

} // namespace splash::test
