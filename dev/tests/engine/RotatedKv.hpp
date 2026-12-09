#pragma once

// An independent host reference of the rotated KV formats (kv::Format
// Rotated8, RotatedK8V4, RotatedK5V4, Rotated4; kernels/common/kv_rotation.h and kv_packed.h):
// the rotation of a head, its inverse, the 4-bit codebook, a stored
// element's value, in fp64, and the check of a staged or stored row, for the
// attention tests to check the kernels against.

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

// The dimensions of a 4- or 5-bit plane's group, one int8 factor each
// (kv::FormatFacts::codeGroup).
inline constexpr uint32_t kCodeGroup = 32;
static_assert(kv::formatFacts(kv::Format::Rotated4)->codeGroup == kCodeGroup);

// A format's bits of keys and of values (kv::FormatFacts dataBits, and
// valueBits where the values' differ), and whether it has a scale per
// (KV head, token).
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

// A 4- or 5-bit tensor's group factor of a row's scale (its largest
// magnitude `maximum` over 127; `extreme` the group's value of largest
// magnitude), a code's int8 level at its group's factor, and the code of
// `value`: its nearest of -8 .. 7 steps of factor x scale / 8, or 5-bit of
// -16 .. 15 steps of factor x scale / 16.
inline int q4Factor(double extreme, double maximum) {
  return maximum == 0 ? 0 : int(std::nearbyint(-127.0 * extreme / maximum));
}
inline int q4Level(uint32_t code, int factor, uint32_t bits = 4) {
  const uint32_t mask = (1u << bits) - 1, sign = 1u << (bits - 1);
  const int signed_code = int(code & mask) - (code & sign ? int(mask + 1) : 0);
  return (signed_code * factor + int(sign / 2)) >> (bits - 1);
}
// The shrinks of a 4-bit group's factor its store tries
// (kernels/common/kv_packed.h splash_kv_packed_search), applied in fp32 as
// the kernels do.
inline constexpr std::array<float, 8> kSearchShrink{1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f, 0.82f, 0.79f};
inline double q4Step(int factor, double scale, uint32_t bits = 4) { return factor * scale / double(1u << (bits - 1)); }
inline uint32_t q4Code(double value, int factor, double scale, uint32_t bits = 4) {
  const double step = q4Step(factor, scale, bits), steps = double(1u << (bits - 1));
  return step == 0 ? 0 : uint32_t(int(std::clamp(std::nearbyint(value / step), -steps, steps - 1))) & ((1u << bits) - 1);
}
// The group's extreme of a row's values from dimension `first`: the value of
// largest magnitude, the positive one of a tie.
inline double q4Extreme(std::span<const double> row, uint32_t first) {
  double extreme = 0;
  for (uint32_t d = first; d < first + kCodeGroup; ++d)
    if (std::fabs(row[d]) > std::fabs(extreme) || (std::fabs(row[d]) == std::fabs(extreme) && row[d] > extreme))
      extreme = row[d];
  return extreme;
}

// The bits a format stores a tensor's values in (SPLASH_KV_KEYS or VALUES).
inline uint32_t tensorBits(kv::Format format, uint32_t tensor) {
  return tensor == SPLASH_KV_KEYS ? keyBits(format) : valueBits(format);
}

// A head's bytes of one page and tensor: a 4- or 5-bit tensor's low bits, a
// 5-bit one's words of fifth bits, then its group factors
// (kernels/common/kv_packed.h).
inline uint64_t headBytes(kv::Layout layout, uint32_t tensor) {
  uint64_t bytes = 0;
  for (const uint64_t part : layout.tokenParts(tensor == SPLASH_KV_VALUES)) bytes += part * kv::kPageTokens;
  return bytes;
}

// The byte of a page's slab of one tensor, `slab` at its token 0 of head 0,
// that holds dimension d of `token` of a head (a 4-bit tensor: its pair's
// byte), in a layout's order.
inline uint64_t elementByte(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token, uint32_t d) {
  const uint32_t bits = tensorBits(layout.format, tensor);
  const uint32_t values = bits == 4 || bits == 5 ? 2 : 1, dimension = layout.headDimension / values;
  const uint64_t element = tensor == SPLASH_KV_KEYS || layout.valuesTokenMajor
                               ? uint64_t{token} * dimension + d / values
                               : uint64_t{d / values} * kv::kPageTokens + token;
  return head * headBytes(layout, tensor) + element * (bits == 16 ? 2 : 1);
}

// The byte of a 4- or 5-bit tensor's slab that holds the factor of
// dimension d's group of `token` of a head, and of a 5-bit one's that holds
// d's fifth bit (bit d % 8; the group's word, token-major).
inline uint64_t factorByte(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token, uint32_t d) {
  const uint32_t groups = layout.headDimension / kCodeGroup, group = d / kCodeGroup;
  const std::array<uint64_t, 3> parts = layout.tokenParts(tensor == SPLASH_KV_VALUES);
  const uint64_t place = tensor == SPLASH_KV_KEYS || layout.valuesTokenMajor
                             ? uint64_t{token} * groups + group
                             : uint64_t{group} * kv::kPageTokens + token;
  return head * headBytes(layout, tensor) + kv::kPageTokens * (parts[0] + parts[1]) + place;
}
inline uint64_t fifthByte(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token, uint32_t d) {
  const uint32_t groups = layout.headDimension / kCodeGroup;
  return head * headBytes(layout, tensor) + uint64_t{kv::kPageTokens} * layout.headDimension / 2 +
         (uint64_t{token} * groups + d / kCodeGroup) * 4 + d % kCodeGroup / 8;
}

// The bytes of a slab that hold `token`'s row of a head of a tensor: its
// elements and, 4- or 5-bit, its fifth bits and group factors.
inline std::vector<uint64_t> rowBytes(kv::Layout layout, uint32_t tensor, uint32_t head, uint32_t token) {
  const uint32_t bits = tensorBits(layout.format, tensor);
  std::vector<uint64_t> bytes;
  for (uint32_t d = 0; d < layout.headDimension; d += bits == 4 || bits == 5 ? 2 : 1)
    for (uint64_t byte = 0; byte < (bits == 16 ? 2u : 1u); ++byte)
      bytes.push_back(elementByte(layout, tensor, head, token, d) + byte);
  if (bits == 5)
    for (uint32_t d = 0; d < layout.headDimension; d += 8)
      bytes.push_back(fifthByte(layout, tensor, head, token, d));
  if (bits == 4 || bits == 5)
    for (uint32_t d = 0; d < layout.headDimension; d += kCodeGroup)
      bytes.push_back(factorByte(layout, tensor, head, token, d));
  return bytes;
}

// A stored element's value: an INT8 or 4-bit code times its row's scale, or
// a BF16 value, at dimension d of a token of a page's slabs (`data` and
// `scales` at head 0's token 0).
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
  uint32_t code = (uint32_t(*at) >> (d % 2 ? 4 : 0)) & 0xfu;
  if (bits == 5) code |= (uint32_t(data[fifthByte(layout, tensor, head, token, d)]) >> (d % 8) & 1u) << 4;
  return q4Level(code, int(int8_t(data[factorByte(layout, tensor, head, token, d)])), bits) * scale;
}

// A 4-bit tensor's stored row (splash_kv_packed_search): each group's stored
// factor one of the search's candidates of its extreme's factor (or, within
// the error, of a value as large of either sign, or of a neighbour of one),
// of least squared error at the row's scale m / 127 of those candidates
// (within the error), each code its value's nearest level at that factor, and
// the stored scale the least-squares fit of the row's values to the stored
// levels.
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
    // The search's base: the extreme's factor, or within the error that of a
    // value as large (of either sign), or a neighbour of one.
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

// A rotated format's row of one head as the prepare stages or stores it,
// against the fp64 reference of the head before its rotation (`reference`,
// within `bound` a dimension): a query staged as R q, rounded once to bf16;
// a key and a value (the row's bf16 `values`) stored as the codes of R k
// and R v at their scales (rotate, RotatedKv.hpp): each tensor's scale its
// largest magnitude over 127; an INT8 tensor's code its value's over it,
// rounded; a 5-bit tensor's group factor its extreme's (q4Factor) and each
// code its nearest step's at that factor; a 4-bit tensor's as
// checkSearchedRow checks. A rotated value moves by at most
// the bounds' sum over sqrt(D), which every comparison allows, so a factor
// may differ by one where its quotient sits at a half, or follow another
// value within the error of the extreme's magnitude, and a code may take
// either step about a half; a value computed in the kernel (the row's `values`
// within `value_bound` a dimension, none without) moves its rotation alike.
// `slab` gives a page tensor's slab.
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
    const bool eight = tensorBits(layout.format, tensor) == 8;
    const double wanted = maximum / 127;
    if (tensorBits(layout.format, tensor) == 4) {
      checkSearchedRow(layout, tensor, head, token % 32, expected, maximum, error, slab(tensor), stored);
      continue;
    }
    require(std::fabs(stored - wanted) <= 1e-5 * wanted + error / 127,
            "a rotated format's scale is not its row's largest magnitude over 127");
    for (uint32_t d = 0; d < kDim; ++d) {
      const double read = storedValue(layout, tensor, slab(tensor), scale, head, token % 32, d);
      if (eight) {
        require(std::fabs(read - expected[d]) <= 0.5 * stored * (1 + 1e-4) + error,
                "a rotated format's INT8 code is not its value over its scale, rounded");
        continue;
      }
      const int factor = int(int8_t(slab(tensor)[factorByte(layout, tensor, head, token % 32, d)]));
      if (d % kCodeGroup == 0) {
        // The extreme's quotient, or within the error that of a value as
        // large.
        const double extreme = q4Extreme(expected, d), slack = 127.0 * 2 * error / std::max(maximum, 1e-30) + 1e-4;
        bool near = false;
        for (uint32_t g = d; g < d + kCodeGroup; ++g)
          near = near || (std::fabs(expected[g]) >= std::fabs(extreme) - 2 * error &&
                          std::fabs(factor + 127.0 * expected[g] / std::max(maximum, 1e-30)) <= 0.5 + slack);
        require(near, "a rotated format's 5-bit group factor is not its extreme's over the row's largest magnitude");
      }
      const uint32_t bits = tensorBits(layout.format, tensor);
      const double step = q4Step(factor, stored, bits);
      const double nearest = q4Level(q4Code(expected[d], factor, stored, bits), factor, bits) * stored;
      const double units = step == 0 ? 0 : expected[d] / step;
      require(std::fabs(read - nearest) <= 1e-9 ||
                  std::fabs(std::fabs(units - std::floor(units)) - 0.5) <= error / std::max(std::fabs(step), 1e-30) + 1e-3,
              "a rotated format's 5-bit code is not its value's nearest step at its group's factor");
    }
  }
}

} // namespace splash::test
