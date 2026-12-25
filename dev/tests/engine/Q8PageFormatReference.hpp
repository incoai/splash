#pragma once

#include "metal/abi/KvExtent.h"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace splash::kv {

using BFloat16Bits = uint16_t;

inline constexpr Layout kOracleLayout{16, 4, 256};
inline constexpr uint32_t kKvHeads = kOracleLayout.kvHeads;
inline constexpr uint32_t kHeadDimension = kOracleLayout.headDimension;
inline constexpr int32_t kQuantizedMinimum = -127;
inline constexpr int32_t kQuantizedMaximum = 127;
inline constexpr uint64_t kElementsPerLayerPage =
    uint64_t{kPageTokens} * kKvHeads * kHeadDimension;
inline constexpr uint64_t kScalesPerTensorLayerPage =
    kElementsPerLayerPage / kOracleLayout.elementsPerScale();
inline constexpr uint64_t kKeyDataBytesPerLayerPage =
    kOracleLayout.dataBytesPerLayerPage();
inline constexpr uint64_t kKeyScaleBytesPerLayerPage =
    kOracleLayout.scaleBytesPerLayerPage();
inline constexpr uint64_t kValueDataBytesPerLayerPage =
    kOracleLayout.valueBytesPerLayerPage();
inline constexpr uint64_t kValueScaleBytesPerLayerPage =
    kOracleLayout.scaleBytesPerLayerPage();
inline constexpr uint64_t kBytesPerLayerPage =
    kOracleLayout.bytesPerLayerPage();
inline constexpr uint64_t kBytesPerModelPage =
    kOracleLayout.bytesPerModelPage();

struct Q8LayerPage final {
  std::array<int8_t, kElementsPerLayerPage> keys{};
  std::array<float, kScalesPerTensorLayerPage> keyScales{};
  std::array<int8_t, kElementsPerLayerPage> values{};
  std::array<float, kScalesPerTensorLayerPage> valueScales{};
};

static_assert(sizeof(Q8LayerPage) == kBytesPerLayerPage);
static_assert(std::is_standard_layout_v<Q8LayerPage>);

struct Q8KVMetalPageParams final {
  uint32_t sourcePage = 0;
  uint32_t destinationPage = 0;
  uint32_t validTokens = kPageTokens;
  uint32_t reserved = 0;
};

static_assert(sizeof(Q8KVMetalPageParams) == 16);
static_assert(std::is_standard_layout_v<Q8KVMetalPageParams>);

constexpr uint64_t logicalIndex(uint32_t token, uint32_t head,
                                uint32_t dimension) {
  return (uint64_t{token} * kKvHeads + head) * kHeadDimension + dimension;
}

inline BFloat16Bits floatToBFloat16(float value) {
  uint32_t bits = std::bit_cast<uint32_t>(value);
  if ((bits & 0x7f800000U) == 0x7f800000U) {
    uint16_t upper = static_cast<uint16_t>(bits >> 16);
    if ((bits & 0x007fffffU) && !(upper & 0x007fU))
      upper |= 1;
    return upper;
  }
  const uint32_t roundingBias = 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<uint16_t>((bits + roundingBias) >> 16);
}

inline float bfloat16ToFloat(BFloat16Bits value) {
  return std::bit_cast<float>(uint32_t{value} << 16);
}

namespace reference_detail {

constexpr uint64_t logicalElements(uint32_t validTokens) {
  return uint64_t{validTokens} * kKvHeads * kHeadDimension;
}

inline void validateInput(std::span<const float> values,
                          uint32_t validTokens, const char *name) {
  if (validTokens > kPageTokens)
    throw std::invalid_argument("Q8 KV valid token count exceeds one page");
  if (values.size() != logicalElements(validTokens))
    throw std::invalid_argument(std::string(name) +
                                " has the wrong logical page size");
  if (std::any_of(values.begin(), values.end(),
                  [](float value) { return !std::isfinite(value); }))
    throw std::invalid_argument(std::string(name) +
                                " contains a non-finite value");
}

inline void validateOutput(std::span<float> values, const char *name) {
  if (values.size() != kElementsPerLayerPage)
    throw std::invalid_argument(std::string(name) +
                                " has the wrong logical page size");
}

inline float storedScale(float maximum) {
  return maximum == 0.0F ? 0.0F : maximum / float(kQuantizedMaximum);
}

inline int8_t quantize(float value, float maximum) {
  if (maximum == 0.0F)
    return 0;
  long quantized = static_cast<long>(
      std::nearbyint(value * float(kQuantizedMaximum) / maximum));
  quantized =
      std::clamp<long>(quantized, kQuantizedMinimum, kQuantizedMaximum);
  return static_cast<int8_t>(quantized);
}

inline void checkElement(uint32_t head, uint32_t token, uint32_t dimension) {
  if (head >= kKvHeads || token >= kPageTokens || dimension >= kHeadDimension)
    throw std::out_of_range("Q8 KV element is outside the page");
}

} // namespace reference_detail

inline float dequantizeKey(const Q8LayerPage &source, uint32_t head,
                           uint32_t token, uint32_t dimension) {
  reference_detail::checkElement(head, token, dimension);
  return float(source.keys[splash_kv_key_element(head, token, dimension, kHeadDimension)]) *
         source.keyScales[splash_kv_scale_element(head, token)];
}

inline float dequantizeValue(const Q8LayerPage &source, uint32_t head,
                             uint32_t token, uint32_t dimension) {
  reference_detail::checkElement(head, token, dimension);
  return float(source.values[splash_kv_value_element(head, token, dimension, kHeadDimension)]) *
         source.valueScales[splash_kv_scale_element(head, token)];
}

inline void quantizeLayerPage(std::span<const float> logicalKeys,
                              std::span<const float> logicalValues,
                              uint32_t validTokens,
                              Q8LayerPage &destination) {
  reference_detail::validateInput(logicalKeys, validTokens, "logical keys");
  reference_detail::validateInput(logicalValues, validTokens,
                                  "logical values");
  destination = {};
  for (uint32_t head = 0; head < kKvHeads; ++head) {
    for (uint32_t token = 0; token < validTokens; ++token) {
      float keyMaximum = 0.0F;
      float valueMaximum = 0.0F;
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        keyMaximum = std::max(
            keyMaximum,
            std::abs(logicalKeys[logicalIndex(token, head, dimension)]));
        valueMaximum = std::max(
            valueMaximum,
            std::abs(logicalValues[logicalIndex(token, head, dimension)]));
      }
      destination.keyScales[splash_kv_scale_element(head, token)] =
          reference_detail::storedScale(keyMaximum);
      destination.valueScales[splash_kv_scale_element(head, token)] =
          reference_detail::storedScale(valueMaximum);
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        destination.keys[splash_kv_key_element(head, token, dimension, kHeadDimension)] =
            reference_detail::quantize(
                logicalKeys[logicalIndex(token, head, dimension)], keyMaximum);
        destination.values[splash_kv_value_element(head, token, dimension, kHeadDimension)] =
            reference_detail::quantize(
                logicalValues[logicalIndex(token, head, dimension)],
                valueMaximum);
      }
    }
  }
}

inline void dequantizeLayerPage(const Q8LayerPage &source,
                                uint32_t validTokens,
                                std::span<float> logicalKeys,
                                std::span<float> logicalValues) {
  if (validTokens > kPageTokens)
    throw std::invalid_argument("Q8 KV valid token count exceeds one page");
  reference_detail::validateOutput(logicalKeys, "logical keys");
  reference_detail::validateOutput(logicalValues, "logical values");
  std::fill(logicalKeys.begin(), logicalKeys.end(), 0.0F);
  std::fill(logicalValues.begin(), logicalValues.end(), 0.0F);
  for (uint32_t token = 0; token < validTokens; ++token) {
    for (uint32_t head = 0; head < kKvHeads; ++head) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        const uint64_t output = logicalIndex(token, head, dimension);
        logicalKeys[output] = dequantizeKey(source, head, token, dimension);
        logicalValues[output] =
            dequantizeValue(source, head, token, dimension);
      }
    }
  }
}

// An INT8 latent row of a keys-only page (KvExtent.h SPLASH_KV_LATENT_ROW_BYTES)
// from a key's bf16 values, as Hy4's cache kernel writes it, and the bf16
// values the latent attention reads back from it: a code times its group's
// scale, rounded to bf16; the RoPE part's bits as they are.
inline std::vector<uint8_t> encodeLatentRow(std::span<const BFloat16Bits> key) {
  if (key.size() <= SPLASH_KV_LATENT_ROPE || (key.size() - SPLASH_KV_LATENT_ROPE) % SPLASH_KV_LATENT_GROUP)
    throw std::invalid_argument("a latent row's key has no whole groups and RoPE part");
  const size_t codes = key.size() - SPLASH_KV_LATENT_ROPE;
  std::vector<uint8_t> row(SPLASH_KV_LATENT_ROW_BYTES(key.size(), 8));
  for (size_t group = 0; group < codes / SPLASH_KV_LATENT_GROUP; ++group) {
    float maximum = 0.0F;
    for (size_t i = 0; i < SPLASH_KV_LATENT_GROUP; ++i)
      maximum = std::max(maximum, std::abs(bfloat16ToFloat(key[group * SPLASH_KV_LATENT_GROUP + i])));
    for (size_t i = 0; i < SPLASH_KV_LATENT_GROUP; ++i) {
      const size_t at = group * SPLASH_KV_LATENT_GROUP + i;
      row[at] = std::bit_cast<uint8_t>(reference_detail::quantize(bfloat16ToFloat(key[at]), maximum));
    }
    const float scale = reference_detail::storedScale(maximum);
    std::memcpy(row.data() + codes + 2 * SPLASH_KV_LATENT_ROPE + group * sizeof(float), &scale, sizeof(float));
  }
  std::memcpy(row.data() + codes, key.data() + codes, 2 * SPLASH_KV_LATENT_ROPE);
  return row;
}

inline std::vector<BFloat16Bits> decodeLatentRow(std::span<const uint8_t> row, size_t width) {
  const size_t codes = width - SPLASH_KV_LATENT_ROPE;
  if (row.size() != SPLASH_KV_LATENT_ROW_BYTES(width, 8)) throw std::invalid_argument("a latent row of another width");
  std::vector<BFloat16Bits> key(width);
  for (size_t at = 0; at < codes; ++at) {
    float scale;
    std::memcpy(&scale, row.data() + codes + 2 * SPLASH_KV_LATENT_ROPE + at / SPLASH_KV_LATENT_GROUP * sizeof(float),
                sizeof(float));
    key[at] = floatToBFloat16(float(std::bit_cast<int8_t>(row[at])) * scale);
  }
  std::memcpy(key.data() + codes, row.data() + codes, 2 * SPLASH_KV_LATENT_ROPE);
  return key;
}

} // namespace splash::kv
