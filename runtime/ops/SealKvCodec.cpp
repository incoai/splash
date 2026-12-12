#include "ops/SealKvCodec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMaximumWindow = 16;
constexpr uint16_t kCptcA0 = 0x39c0;
constexpr uint16_t kCptcA1 = 0x4e00;

double normalCdf(double value) { return 0.5 * std::erfc(-value / std::sqrt(2.0)); }

double normalQuantile(double probability) {
  double lower = -10.0;
  double upper = 10.0;
  for (uint32_t iteration = 0; iteration < 64; ++iteration) {
    const double middle = (lower + upper) * 0.5;
    if (normalCdf(middle) < probability)
      lower = middle;
    else
      upper = middle;
  }
  return (lower + upper) * 0.5;
}

float roundBFloat16(float value) {
  uint32_t bits = std::bit_cast<uint32_t>(value);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return std::bit_cast<float>(bits & 0xffff0000u);
}

uint16_t toBFloat16(float value) {
  return static_cast<uint16_t>(std::bit_cast<uint32_t>(roundBFloat16(value)) >> 16);
}

float fromBFloat16(uint16_t value) {
  return std::bit_cast<float>(uint32_t{value} << 16);
}

uint16_t toFloat16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exponent = (bits >> 23) & 0xffu;
  const uint32_t fraction = bits & 0x7fffffu;
  if (exponent == 0xffu)
    return static_cast<uint16_t>(sign | (fraction ? 0x7e00u : 0x7c00u));

  int32_t halfExponent = static_cast<int32_t>(exponent) - 127 + 15;
  if (halfExponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (halfExponent <= 0) {
    if (halfExponent < -10) return static_cast<uint16_t>(sign);
    const uint32_t significand = fraction | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - halfExponent);
    uint32_t rounded = significand >> shift;
    const uint32_t remainderMask = (1u << shift) - 1u;
    const uint32_t remainder = significand & remainderMask;
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
    return static_cast<uint16_t>(sign | rounded);
  }

  uint32_t roundedFraction = fraction >> 13;
  const uint32_t remainder = fraction & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (roundedFraction & 1u))) {
    ++roundedFraction;
    if (roundedFraction == 0x400u) {
      roundedFraction = 0;
      ++halfExponent;
      if (halfExponent == 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(halfExponent) << 10) | roundedFraction);
}

float fromFloat16(uint16_t value) {
  const uint32_t sign = uint32_t{value & 0x8000u} << 16;
  uint32_t exponent = (value >> 10) & 0x1fu;
  uint32_t fraction = value & 0x3ffu;
  uint32_t bits = sign;
  if (!exponent) {
    if (fraction) {
      int32_t adjusted = -14;
      while (!(fraction & 0x400u)) {
        fraction <<= 1;
        --adjusted;
      }
      fraction &= 0x3ffu;
      bits |= (static_cast<uint32_t>(adjusted + 127) << 23) | (fraction << 13);
    }
  } else if (exponent == 0x1fu) {
    bits |= 0x7f800000u | (fraction << 13);
  } else {
    exponent = exponent - 15 + 127;
    bits |= (exponent << 23) | (fraction << 13);
  }
  return std::bit_cast<float>(bits);
}

uint8_t meanCode(std::span<const uint8_t> packed, uint32_t dimension) {
  const uint8_t byte = packed[dimension / 2];
  return dimension & 1u ? byte >> 4 : byte & 0x0fu;
}

void setMeanCode(std::span<uint8_t> packed, uint32_t dimension, uint8_t value) {
  uint8_t &byte = packed[dimension / 2];
  if (dimension & 1u)
    byte = static_cast<uint8_t>((byte & 0x0fu) | (value << 4));
  else
    byte = static_cast<uint8_t>((byte & 0xf0u) | value);
}

void storeU16(std::span<std::byte> storage, uint64_t offset, uint16_t value) {
  storage[offset] = std::byte(value & 0xffu);
  storage[offset + 1] = std::byte(value >> 8);
}

uint16_t loadU16(std::span<const std::byte> storage, uint64_t offset) {
  return static_cast<uint16_t>(std::to_integer<uint8_t>(storage[offset]) |
                               (uint16_t{std::to_integer<uint8_t>(storage[offset + 1])} << 8));
}

std::array<float, SealKvCodec::kCodebookEntries> makeCodebook() {
  std::array<uint32_t, 127> counts{};
  for (uint32_t window = 0; window < SealKvCodec::kCodebookEntries; ++window) {
    const uint32_t x0 = ((uint32_t{kCptcA0} * window) & 0xffffu) >> 10;
    const uint32_t x1 = ((uint32_t{kCptcA1} * window) & 0xffffu) >> 10;
    ++counts[x0 + x1];
  }

  std::array<float, 63> half{};
  double cumulative = 0.0;
  for (uint32_t index = 0; index < half.size(); ++index) {
    const double probability = double(counts[index]) / SealKvCodec::kCodebookEntries;
    const double lower = cumulative;
    cumulative += probability;
    if (!counts[index]) continue;
    const double upper = cumulative;
    const double z0 = normalQuantile(lower);
    const double z1 = normalQuantile(upper);
    const auto density = [](double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::numbers::pi); };
    // SealKV targets N(0, 4): twice the conditional mean of a standard
    // normal over this CPTC index's cumulative-probability cell.
    half[index] = roundBFloat16(static_cast<float>(2.0 * (density(z0) - density(z1)) / probability));
  }

  std::array<float, SealKvCodec::kCodebookEntries> table{};
  for (uint32_t window = 0; window < table.size(); ++window) {
    const uint32_t x0 = ((uint32_t{kCptcA0} * window) & 0xffffu) >> 10;
    const uint32_t x1 = ((uint32_t{kCptcA1} * window) & 0xffffu) >> 10;
    const uint32_t index = x0 + x1;
    if (index < 63)
      table[window] = half[index];
    else if (index == 63)
      table[window] = 0.0f;
    else
      table[window] = -half[126 - index];
  }
  return table;
}

uint32_t symbolBits(std::span<const uint8_t> packed, uint64_t bit, uint32_t width) {
  uint32_t result = 0;
  for (uint32_t offset = 0; offset < width; ++offset) {
    const uint64_t position = bit + offset;
    result |= uint32_t((packed[position / 8] >> (position % 8)) & 1u) << offset;
  }
  return result;
}

void putSymbol(std::span<uint8_t> packed, uint64_t bit, uint32_t width, uint32_t value) {
  for (uint32_t offset = 0; offset < width; ++offset) {
    const uint64_t position = bit + offset;
    const uint8_t mask = static_cast<uint8_t>(1u << (position % 8));
    if ((value >> offset) & 1u)
      packed[position / 8] |= mask;
    else
      packed[position / 8] &= static_cast<uint8_t>(~mask);
  }
}

uint32_t circularWindow(std::span<const uint8_t> packed, uint32_t values, uint32_t payloadBits,
                        uint32_t position) {
  const uint64_t streamBits = uint64_t{values} * payloadBits;
  const uint64_t firstBit = uint64_t{position} * payloadBits;
  uint32_t window = 0;
  for (uint32_t offset = 0; offset < SealKvCodec::kTrellisBits; ++offset) {
    const uint64_t bit = (firstBit + offset) % streamBits;
    window |= symbolBits(packed, bit, 1) << offset;
  }
  return window;
}

void validate(uint32_t values, uint32_t payloadBits, std::span<const float> codebook) {
  if ((payloadBits != 2 && payloadBits != 4) || !values || values > std::numeric_limits<uint32_t>::max() / payloadBits ||
      codebook.size() != SealKvCodec::kCodebookEntries)
    throw std::invalid_argument("invalid SealKV CPTC geometry");
  if (values * payloadBits < SealKvCodec::kTrellisBits)
    throw std::invalid_argument("SealKV CPTC row is shorter than its trellis window");
  if (SealKvCodec::kTrellisBits <= payloadBits || SealKvCodec::kTrellisBits > kMaximumWindow ||
      SealKvCodec::kTrellisBits < 2 * payloadBits)
    throw std::logic_error("SealKV CPTC trellis geometry is unsupported");
}

struct Backlink final {
  uint16_t previous = 0;
  uint8_t symbol = 0;
  bool set = false;
};

} // namespace

std::array<float, SealKvCodec::kCodebookEntries> SealKvCodec::codebook() {
  static const std::array<float, kCodebookEntries> table = makeCodebook();
  return table;
}

std::vector<uint8_t> SealKvCodec::encode(std::span<const float> row, uint32_t payloadBits,
                                         std::span<const float> codebook) {
  if (row.size() > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("SealKV CPTC row is too long");
  const uint32_t values = static_cast<uint32_t>(row.size());
  validate(values, payloadBits, codebook);

  const uint32_t stateBits = kTrellisBits - payloadBits;
  const uint32_t states = 1u << stateBits;
  const uint32_t branches = 1u << payloadBits;
  const uint32_t appendedShift = stateBits - payloadBits;
  const uint64_t streamBits = uint64_t{values} * payloadBits;
  std::vector<uint8_t> bestPacked((streamBits + 7) / 8, 0);
  double bestCost = std::numeric_limits<double>::infinity();
  std::vector<double> costs(states), nextCosts(states);
  std::vector<Backlink> links(uint64_t{values} * states);

  // Tail-biting means the state after the last symbol must equal the first
  // state. Solve once per possible initial state and retain its cheapest
  // closed path. For every transition, the state is the next L-b bits in the
  // circular stream; the branch contributes the high b bits of this value's
  // L-bit reconstruction window.
  for (uint32_t initial = 0; initial < states; ++initial) {
    std::fill(costs.begin(), costs.end(), std::numeric_limits<double>::infinity());
    costs[initial] = 0.0;
    for (Backlink &link : links) link.set = false;
    for (uint32_t index = 0; index < values; ++index) {
      std::fill(nextCosts.begin(), nextCosts.end(), std::numeric_limits<double>::infinity());
      for (uint32_t state = 0; state < states; ++state) {
        if (!std::isfinite(costs[state])) continue;
        for (uint32_t symbol = 0; symbol < branches; ++symbol) {
          const uint32_t window = state | (symbol << stateBits);
          const uint32_t next = (state >> payloadBits) | (symbol << appendedShift);
          const double delta = double(row[index]) - double(codebook[window]);
          const double candidate = costs[state] + delta * delta;
          if (candidate < nextCosts[next]) {
            nextCosts[next] = candidate;
            links[uint64_t{index} * states + next] = {
                static_cast<uint16_t>(state), static_cast<uint8_t>(symbol), true};
          }
        }
      }
      costs.swap(nextCosts);
    }
    if (!(costs[initial] < bestCost)) continue;

    std::vector<uint8_t> symbols(values);
    uint32_t state = initial;
    bool valid = true;
    for (uint32_t index = values; index-- > 0;) {
      const Backlink link = links[uint64_t{index} * states + state];
      if (!link.set) {
        valid = false;
        break;
      }
      symbols[index] = link.symbol;
      state = link.previous;
    }
    if (!valid || state != initial) continue;

    // The path spells L-b initial bits followed by one b-bit branch per
    // value. Tail-biting duplicates the initial bits at the stream's end;
    // emit the first b*T bits only.
    std::vector<uint8_t> candidatePacked((streamBits + stateBits + 7) / 8, 0);
    uint64_t bit = 0;
    for (uint32_t offset = 0; offset < stateBits; ++offset)
      putSymbol(candidatePacked, bit++, 1, (initial >> offset) & 1u);
    for (uint8_t symbol : symbols) {
      putSymbol(candidatePacked, bit, payloadBits, symbol);
      bit += payloadBits;
    }
    if (bit != streamBits + stateBits)
      throw std::logic_error("SealKV CPTC path did not cover the circular stream");
    candidatePacked.resize((streamBits + 7) / 8);
    double materializedCost = 0.0;
    for (uint32_t index = 0; index < values; ++index) {
      const uint32_t window = circularWindow(candidatePacked, values, payloadBits, index);
      const double delta = double(row[index]) - double(codebook[window]);
      materializedCost += delta * delta;
    }
    if (std::abs(materializedCost - costs[initial]) > 1e-9 * (1.0 + costs[initial]))
      throw std::logic_error("SealKV CPTC path does not match its circular code stream");
    bestCost = costs[initial];
    bestPacked = std::move(candidatePacked);
  }
  if (!std::isfinite(bestCost)) throw std::runtime_error("SealKV CPTC found no tail-biting path");
  bestPacked.resize((streamBits + 7) / 8);
  return bestPacked;
}

void SealKvCodec::decode(std::span<const uint8_t> packed, uint32_t values, uint32_t payloadBits,
                         std::span<const float> codebook, std::span<float> output) {
  validate(values, payloadBits, codebook);
  const uint64_t streamBits = uint64_t{values} * payloadBits;
  if (packed.size() < (streamBits + 7) / 8 || output.size() < values)
    throw std::invalid_argument("SealKV CPTC input or output buffer is too short");
  for (uint32_t index = 0; index < values; ++index)
    output[index] = codebook[circularWindow(packed, values, payloadBits, index)];
}

SealKvCodec::Block SealKvCodec::encodeBlock(std::span<const float> rows, uint32_t dimensions,
                                            uint32_t payloadBits) {
  if ((payloadBits != 2 && payloadBits != 4) || dimensions < 8 || dimensions % 4 ||
      rows.size() != uint64_t{kBlockTokens} * dimensions)
    throw std::invalid_argument("invalid SealKV block geometry");
  for (float value : rows)
    if (!std::isfinite(value)) throw std::invalid_argument("SealKV block contains a non-finite value");

  Block block{.dimensions = dimensions,
              .payloadBits = payloadBits,
              .meanScale = 0,
              .meanCodes = std::vector<uint8_t>(dimensions / 2),
              .residualScales = {},
              .payload = std::vector<uint8_t>(uint64_t{kBlockTokens} * dimensions * payloadBits / 8)};
  std::vector<float> means(dimensions, 0.0f);
  for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
    std::array<float, kBlockTokens> partial{};
    for (uint32_t token = 0; token < kBlockTokens; ++token)
      partial[token] = rows[uint64_t{token} * dimensions + dimension];
    for (uint32_t stride = 1; stride < kBlockTokens; stride *= 2)
      for (uint32_t index = 0; index < kBlockTokens; index += stride * 2)
        partial[index] += partial[index + stride];
    means[dimension] = partial[0] / static_cast<float>(kBlockTokens);
  }

  float largestMean = 0.0f;
  for (float mean : means) largestMean = std::max(largestMean, std::abs(mean));
  block.meanScale = toBFloat16(largestMean / 7.0f);
  const float meanScale = fromBFloat16(block.meanScale);
  for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
    const float ratio = meanScale == 0.0f ? 0.0f : means[dimension] / std::max(meanScale, 1.0e-30f);
    const int32_t signedCode = std::clamp(static_cast<int32_t>(std::nearbyint(ratio)), -8, 7);
    setMeanCode(block.meanCodes, dimension, static_cast<uint8_t>(signedCode + 8));
  }

  const auto table = codebook();
  std::vector<float> normalized(dimensions);
  const uint32_t rowBytes = dimensions * payloadBits / 8;
  for (uint32_t token = 0; token < kBlockTokens; ++token) {
    float residualMean = 0.0f;
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
      const float mean = meanScale * (static_cast<int32_t>(meanCode(block.meanCodes, dimension)) - 8);
      residualMean += rows[uint64_t{token} * dimensions + dimension] - mean;
    }
    residualMean /= static_cast<float>(dimensions);
    float variance = 0.0f;
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
      const float mean = meanScale * (static_cast<int32_t>(meanCode(block.meanCodes, dimension)) - 8);
      const float centered = rows[uint64_t{token} * dimensions + dimension] - mean - residualMean;
      variance += centered * centered;
    }
    const float rho = std::max(std::sqrt(variance / static_cast<float>(dimensions)), 1.0e-12f);
    block.residualScales[token] = toBFloat16(rho / 2.0f);
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
      const float mean = meanScale * (static_cast<int32_t>(meanCode(block.meanCodes, dimension)) - 8);
      // The paper normalizes e itself; std(e) centers only the scale estimate.
      normalized[dimension] = fromFloat16(toFloat16(2.0f * (rows[uint64_t{token} * dimensions + dimension] - mean) / rho));
    }
    const auto packed = encode(normalized, payloadBits, table);
    std::copy(packed.begin(), packed.end(), block.payload.begin() + uint64_t{token} * rowBytes);
  }
  return block;
}

void SealKvCodec::decodeBlock(const Block &block, std::span<float> rows) {
  const uint32_t dimensions = block.dimensions;
  if ((block.payloadBits != 2 && block.payloadBits != 4) || dimensions < 8 || dimensions % 4 ||
      block.meanCodes.size() != dimensions / 2 ||
      block.payload.size() != uint64_t{kBlockTokens} * dimensions * block.payloadBits / 8 ||
      rows.size() < uint64_t{kBlockTokens} * dimensions)
    throw std::invalid_argument("invalid SealKV encoded block");

  const float meanScale = fromBFloat16(block.meanScale);
  const auto table = codebook();
  const uint32_t rowBytes = dimensions * block.payloadBits / 8;
  std::vector<float> decoded(dimensions);
  for (uint32_t token = 0; token < kBlockTokens; ++token) {
    const std::span<const uint8_t> packed(block.payload.data() + uint64_t{token} * rowBytes, rowBytes);
    decode(packed, dimensions, block.payloadBits, table, decoded);
    const float residualScale = fromBFloat16(block.residualScales[token]);
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
      const float mean = meanScale * (static_cast<int32_t>(meanCode(block.meanCodes, dimension)) - 8);
      rows[uint64_t{token} * dimensions + dimension] = residualScale * decoded[dimension] + mean;
    }
  }
}

void SealKvCodec::storeBlock(const Block &block, Tensor tensor, const SealKvStorageLayout &layout,
                             uint32_t layer, uint32_t head, uint32_t blockBegin,
                             std::span<std::byte> storage) {
  if (tensor != Tensor::Key && tensor != Tensor::Value)
    throw std::invalid_argument("invalid SealKV tensor role");
  const uint32_t expectedBits = tensor == Tensor::Key ? layout.keyPayloadBits : layout.valuePayloadBits;
  const uint64_t payloadBytes = uint64_t{kBlockTokens} * layout.headDimension * expectedBits / 8;
  if (!layout.valid() || block.dimensions != layout.headDimension || block.payloadBits != expectedBits ||
      blockBegin < SealKvPolicy::kPrefixTokens ||
      (blockBegin - SealKvPolicy::kPrefixTokens) % kBlockTokens ||
      uint64_t{blockBegin} + kBlockTokens > layout.sealedCapacityEnd() ||
      block.meanCodes.size() != layout.headDimension / 2 || block.payload.size() != payloadBytes ||
      storage.size() < layout.totalBytes() || layer >= layout.attentionLayers || head >= layout.kvHeads)
    throw std::invalid_argument("SealKV block does not fit its sidecar layout");

  const uint64_t meanScaleOffset = tensor == Tensor::Key
                                       ? layout.meanKeyScaleOffset(layer, head, blockBegin)
                                       : layout.meanValueScaleOffset(layer, head, blockBegin);
  const uint64_t meanCodesOffset = tensor == Tensor::Key
                                       ? layout.meanKeyCodesOffset(layer, head, blockBegin)
                                       : layout.meanValueCodesOffset(layer, head, blockBegin);
  storeU16(storage, meanScaleOffset, block.meanScale);
  std::memcpy(storage.data() + meanCodesOffset, block.meanCodes.data(), block.meanCodes.size());

  const uint32_t rowBytes = layout.headDimension * expectedBits / 8;
  for (uint32_t token = 0; token < kBlockTokens; ++token) {
    const uint32_t position = blockBegin + token;
    const uint64_t codesOffset = tensor == Tensor::Key ? layout.keyCodesOffset(layer, head, position)
                                                       : layout.valueCodesOffset(layer, head, position);
    const uint64_t scaleOffset = tensor == Tensor::Key ? layout.keyScaleOffset(layer, head, position)
                                                       : layout.valueScaleOffset(layer, head, position);
    std::memcpy(storage.data() + codesOffset, block.payload.data() + uint64_t{token} * rowBytes, rowBytes);
    storeU16(storage, scaleOffset, block.residualScales[token]);
  }
}

SealKvCodec::Block SealKvCodec::loadBlock(Tensor tensor, const SealKvStorageLayout &layout,
                                          uint32_t layer, uint32_t head, uint32_t blockBegin,
                                          std::span<const std::byte> storage) {
  if (tensor != Tensor::Key && tensor != Tensor::Value)
    throw std::invalid_argument("invalid SealKV tensor role");
  if (!layout.valid() || blockBegin < SealKvPolicy::kPrefixTokens ||
      (blockBegin - SealKvPolicy::kPrefixTokens) % kBlockTokens ||
      uint64_t{blockBegin} + kBlockTokens > layout.sealedCapacityEnd() ||
      storage.size() < layout.totalBytes() || layer >= layout.attentionLayers || head >= layout.kvHeads)
    throw std::invalid_argument("SealKV block is outside its sidecar layout");
  const uint32_t bits = tensor == Tensor::Key ? layout.keyPayloadBits : layout.valuePayloadBits;
  Block block{.dimensions = layout.headDimension,
              .payloadBits = bits,
              .meanScale = 0,
              .meanCodes = std::vector<uint8_t>(layout.headDimension / 2),
              .residualScales = {},
              .payload = std::vector<uint8_t>(uint64_t{kBlockTokens} * layout.headDimension * bits / 8)};
  const uint64_t meanScaleOffset = tensor == Tensor::Key
                                       ? layout.meanKeyScaleOffset(layer, head, blockBegin)
                                       : layout.meanValueScaleOffset(layer, head, blockBegin);
  const uint64_t meanCodesOffset = tensor == Tensor::Key
                                       ? layout.meanKeyCodesOffset(layer, head, blockBegin)
                                       : layout.meanValueCodesOffset(layer, head, blockBegin);
  block.meanScale = loadU16(storage, meanScaleOffset);
  std::memcpy(block.meanCodes.data(), storage.data() + meanCodesOffset, block.meanCodes.size());
  const uint32_t rowBytes = layout.headDimension * bits / 8;
  for (uint32_t token = 0; token < kBlockTokens; ++token) {
    const uint32_t position = blockBegin + token;
    const uint64_t codesOffset = tensor == Tensor::Key ? layout.keyCodesOffset(layer, head, position)
                                                       : layout.valueCodesOffset(layer, head, position);
    const uint64_t scaleOffset = tensor == Tensor::Key ? layout.keyScaleOffset(layer, head, position)
                                                       : layout.valueScaleOffset(layer, head, position);
    std::memcpy(block.payload.data() + uint64_t{token} * rowBytes, storage.data() + codesOffset, rowBytes);
    block.residualScales[token] = loadU16(storage, scaleOffset);
  }
  return block;
}

} // namespace splash::ops
