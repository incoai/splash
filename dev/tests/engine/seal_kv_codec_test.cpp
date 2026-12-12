#include "ops/SealKvCodec.hpp"
#include "ops/SealKvPolicy.hpp"
#include "ops/SealKvStorageLayout.hpp"
#include "TestChecks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using splash::ops::SealKvCodec;
using splash::ops::SealKvPolicy;
using splash::ops::SealKvStorageLayout;
using splash::test::rejects;
using splash::test::require;

namespace {

void testCodebook() {
  const auto table = SealKvCodec::codebook();
  const auto [minimum, maximum] = std::minmax_element(table.begin(), table.end());
  std::set<float> unique(table.begin(), table.end());
  require(*minimum < -6.0f && *maximum > 6.0f, "CPTC codebook lost one signed tail");
  require(std::abs(*minimum + *maximum) < 1e-6f, "CPTC codebook tails are not symmetric");
  require(unique.size() == 127, "CPTC codebook no longer has 127 values");
  double mean = 0.0, secondMoment = 0.0;
  for (uint32_t window = 0; window < table.size(); ++window) {
    require(std::isfinite(table[window]), "CPTC table contains a non-finite entry");
    mean += table[window];
    secondMoment += double(table[window]) * table[window];
  }
  mean /= table.size();
  secondMoment /= table.size();
  require(std::abs(mean) < 1e-6, "CPTC codebook mean is not zero");
  require(std::abs(std::sqrt(secondMoment - mean * mean) - 2.0008) < 0.01,
          "CPTC codebook standard deviation differs from the paper");
}

void testPayload(uint32_t bits) {
  const auto table = SealKvCodec::codebook();
  std::vector<float> input(128), decoded(input.size());
  for (uint32_t i = 0; i < input.size(); ++i)
    input[i] = 2.25f * std::sin(float(i) * 0.13f) + 0.4f * std::cos(float(i) * 0.031f);

  const auto packed = SealKvCodec::encode(input, bits, table);
  require(packed.size() == (input.size() * bits + 7) / 8, "CPTC payload size is not bit packed");
  SealKvCodec::decode(packed, static_cast<uint32_t>(input.size()), bits, table, decoded);
  for (float value : decoded) require(std::isfinite(value), "CPTC decoder produced a non-finite value");

  double mse = 0.0;
  for (uint32_t i = 0; i < input.size(); ++i) {
    const double error = input[i] - decoded[i];
    mse += error * error;
  }
  mse /= input.size();
  require(mse < (bits == 2 ? 0.5 : 0.05), "CPTC reconstruction error exceeded smoke bound");
  rejects([&] { SealKvCodec::decode(std::span<const uint8_t>(packed).first(packed.size() - 1),
                                    static_cast<uint32_t>(input.size()), bits, table, decoded); },
          "buffer is too short", "CPTC decoder accepted a truncated payload");
}

void testTailBitingOptimum() {
  const auto table = SealKvCodec::codebook();
  std::vector<float> input(5), decoded(input.size());
  for (uint32_t i = 0; i < input.size(); ++i) input[i] = 1.1f * std::sin(float(i) * 0.8f);
  const auto packed = SealKvCodec::encode(input, 2, table);
  SealKvCodec::decode(packed, static_cast<uint32_t>(input.size()), 2, table, decoded);
  double encodedCost = 0.0;
  for (uint32_t i = 0; i < input.size(); ++i) {
    const double error = input[i] - decoded[i];
    encodedCost += error * error;
  }

  // Five two-bit symbols form a ten-bit circular stream, small enough to
  // enumerate every possible code and independently verify Viterbi optimality.
  double optimum = INFINITY;
  for (uint32_t code = 0; code < (1u << 10); ++code) {
    double cost = 0.0;
    for (uint32_t i = 0; i < input.size(); ++i) {
      uint32_t window = 0;
      for (uint32_t bit = 0; bit < SealKvCodec::kTrellisBits; ++bit) {
        const uint32_t position = (2 * i + bit) % 10;
        window |= ((code >> position) & 1u) << bit;
      }
      const double error = input[i] - table[window];
      cost += error * error;
    }
    optimum = std::min(optimum, cost);
  }
  require(std::abs(encodedCost - optimum) < 1e-8, "tail-biting Viterbi path is not globally optimal");
}

void testBlockCodec(uint32_t bits) {
  constexpr uint32_t dimensions = 128;
  std::vector<float> input(SealKvCodec::kBlockTokens * dimensions);
  for (uint32_t token = 0; token < SealKvCodec::kBlockTokens; ++token)
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension)
      input[uint64_t{token} * dimensions + dimension] =
          0.3f * std::sin(float(dimension) * 0.1f) +
          0.4f * std::cos(float(token) * 0.45f + float(dimension) * 0.07f) +
          0.015f * float(token) * std::sin(float(dimension) * 0.31f);

  const auto encoded = SealKvCodec::encodeBlock(input, dimensions, bits);
  require(encoded.bytes() == 2 + dimensions / 2 + 2 * SealKvCodec::kBlockTokens +
                                   uint64_t{SealKvCodec::kBlockTokens} * dimensions * bits / 8,
          "SealKV block storage accounting is wrong");
  std::vector<float> decoded(input.size());
  SealKvCodec::decodeBlock(encoded, decoded);
  double mse = 0.0;
  for (uint32_t i = 0; i < input.size(); ++i) {
    require(std::isfinite(decoded[i]), "SealKV block decoder produced a non-finite value");
    const double error = input[i] - decoded[i];
    mse += error * error;
  }
  mse /= input.size();
  require(mse < (bits == 2 ? 0.1 : 0.02), "SealKV block BMS/CPTC error exceeded smoke bound");
  rejects([&] { (void)SealKvCodec::encodeBlock(std::span<const float>(input).first(input.size() - 1), dimensions,
                                               bits); },
          "block geometry", "SealKV block encoder accepted a partial block");
}

void testFramePolicy() {
  require(SealKvPolicy::prefillSealEnd(64) == 64,
          "SealKV prefill end exceeded a short context's length");
  require(SealKvPolicy::prefillSealCount(64) == 0,
          "SealKV prefill count underflowed below the prefix");
  constexpr auto shortFrame = SealKvPolicy::frame(383);
  static_assert(shortFrame.dense && shortFrame.prefixEnd == 383 && shortFrame.middleEnd == 383 &&
                shortFrame.tailBegin == 383);
  require(shortFrame.inDenseTail(0) && shortFrame.inDenseTail(382) && !shortFrame.inDenseTail(383),
          "short SealKV context was not kept dense");

  constexpr auto firstFrame = SealKvPolicy::frame(384);
  static_assert(!firstFrame.dense && firstFrame.prefixEnd == 128 && firstFrame.middleEnd == 128 &&
                firstFrame.tailBegin == 128);
  constexpr auto frame = SealKvPolicy::frame(416);
  static_assert(frame.middleEnd == 160 && frame.tailBegin == 160);
  require(frame.inPrefix(127) && !frame.inPrefix(128) && frame.inSealedMiddle(128) &&
              !frame.inSealedMiddle(160) && frame.inDenseTail(160) && !frame.inDenseTail(416),
          "SealKV frame regions do not meet at their boundaries");

  SealKvPolicy::Seal seal{};
  require(SealKvPolicy::decodeSeal(416, seal), "SealKV decode schedule skipped its eligible token");
  require(seal.position == 190 && seal.blockBegin == 176 && seal.middleRow == 62 && seal.ringRow == 62,
          "SealKV decode seal location differs from the 226-token schedule");
  require(SealKvPolicy::prefillSealEnd(416) == 192,
          "SealKV prefill did not round the eligible prefix to complete blocks");
  require(SealKvPolicy::prefillSealCount(416) == 4 &&
              SealKvPolicy::prefillSeal(416, 0, seal) && seal.blockBegin == 128 &&
              seal.position == 143 && seal.ringRow == SealKvPolicy::ringRow(143) &&
              SealKvPolicy::prefillSeal(416, 3, seal) && seal.blockBegin == 176 &&
              !SealKvPolicy::prefillSeal(416, 4, seal),
          "SealKV prefill seal descriptors do not enumerate complete eligible blocks");
  require(!SealKvPolicy::decodeSeal(383, seal) && SealKvPolicy::prefillSealEnd(383) == 128,
          "short SealKV context was scheduled for sealing");
  using PageRepresentation = SealKvPolicy::PageRepresentation;
  require(SealKvPolicy::pageRepresentation(416, 128) == PageRepresentation::Sealed &&
              SealKvPolicy::pageRepresentation(416, 160) == PageRepresentation::Dense &&
              SealKvPolicy::pageRepresentation(416, 96) == PageRepresentation::Dense &&
              SealKvPolicy::pageRepresentation(383, 128) == PageRepresentation::Dense &&
              SealKvPolicy::pageRepresentation(416, 129) == PageRepresentation::Dense,
          "SealKV page replacement did not respect aligned active-frame boundaries");

  constexpr auto million = SealKvPolicy::frame(1'000'000);
  static_assert(million.middleEnd == 999'744 && million.tailBegin == 999'744);
  require(SealKvPolicy::decodeSeal(1'000'000, seal) && seal.position == 999'774 &&
              seal.ringRow == SealKvPolicy::ringRow(seal.position),
          "million-token SealKV schedule or ring mapping is wrong");
}

void testStorageLayout() {
  constexpr SealKvStorageLayout k4v4{40, 2, 128, 4, 4, 1'000'000};
  constexpr SealKvStorageLayout k4v2{40, 2, 128, 4, 2, 1'000'000};
  constexpr SealKvStorageLayout k2v2{40, 2, 128, 2, 2, 1'000'000};
  static_assert(k4v4.valid() && k4v4.meanRecordBytes() == 144 && k4v4.tokenRecordBytes() == 132 &&
                k4v4.blockBytes() == 2256);
  static_assert(k4v2.valid() && k4v2.blockBytes() == 1744);
  static_assert(k2v2.valid() && k2v2.blockBytes() == 1232);
  static_assert(k4v4.blockCount() == 62478 && k4v4.sealedCapacityEnd() == 999'776);
  require(k4v4.blockOffset(0, 0, 128) == 0 &&
              k4v4.tokenOffset(0, 0, 143) - k4v4.tokenOffset(0, 0, 128) == 15 * 132 &&
              k4v4.blockOffset(0, 0, 144) - k4v4.blockOffset(0, 0, 128) == 2256,
          "SealKV block or token addressing is wrong");
  require(k4v4.meanValueScaleOffset(0, 0, 128) == 66 &&
              k4v4.meanValueCodesOffset(0, 0, 128) == 68 &&
              k4v4.valueCodesOffset(0, 0, 128) == k4v4.tokenOffset(0, 0, 128) + 64 &&
              k4v4.keyScaleOffset(0, 0, 128) == k4v4.tokenOffset(0, 0, 128) + 128,
          "SealKV sidecar record fields are laid out incorrectly");
  require(k4v4.blockOffset(39, 1, 999'775) < k4v4.totalBytes() &&
              k4v4.blockOffset(40, 0, 128) == SealKvStorageLayout::kInvalidOffset &&
              k4v4.blockOffset(0, 0, 999'776) == SealKvStorageLayout::kInvalidOffset,
          "SealKV sidecar bounds are wrong");
  const SealKvStorageLayout unsupported{40, 2, 256, 3, 2, 1'000'000};
  require(!unsupported.valid(), "SealKV sidecar accepted an unsupported payload width");
  require(!SealKvStorageLayout{40, 2, 256, 4, 4, 64}.valid(),
          "SealKV sidecar accepted a context too short for sealing");

  // Qwen4-35B's attention geometry is D=256, two KV heads and 40 layers.
  // Keep this number pinned because it is a major part of the memory budget
  // for the million-token target (4-bit K/V, before alignment/allocator cost).
  constexpr SealKvStorageLayout qwen4{40, 2, 256, 4, 4, 1'000'000};
  static_assert(qwen4.valid() && qwen4.blockCount() == 62478 &&
                qwen4.blockBytes() == 4432 && qwen4.totalBytes() == 22'152'199'680ull);
}

void testSidecarRoundTrip() {
  constexpr uint32_t dimensions = 128;
  constexpr SealKvStorageLayout layout{1, 1, dimensions, 4, 2, 416};
  std::vector<float> input(SealKvCodec::kBlockTokens * dimensions);
  for (uint32_t token = 0; token < SealKvCodec::kBlockTokens; ++token)
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension)
      input[uint64_t{token} * dimensions + dimension] =
          0.2f * float(token) + std::sin(float(dimension + token) * 0.17f);
  const auto key = SealKvCodec::encodeBlock(input, dimensions, 4);
  const auto value = SealKvCodec::encodeBlock(input, dimensions, 2);
  std::vector<std::byte> storage(layout.totalBytes());
  SealKvCodec::storeBlock(key, SealKvCodec::Tensor::Key, layout, 0, 0, 128, storage);
  SealKvCodec::storeBlock(value, SealKvCodec::Tensor::Value, layout, 0, 0, 128, storage);
  const auto loadedKey = SealKvCodec::loadBlock(SealKvCodec::Tensor::Key, layout, 0, 0, 128, storage);
  const auto loadedValue = SealKvCodec::loadBlock(SealKvCodec::Tensor::Value, layout, 0, 0, 128, storage);
  require(loadedKey.meanScale == key.meanScale && loadedKey.meanCodes == key.meanCodes &&
              loadedKey.residualScales == key.residualScales && loadedKey.payload == key.payload &&
              loadedValue.meanScale == value.meanScale && loadedValue.meanCodes == value.meanCodes &&
              loadedValue.residualScales == value.residualScales && loadedValue.payload == value.payload,
          "SealKV sidecar changed a serialized block");
  rejects([&] { SealKvCodec::storeBlock(key, SealKvCodec::Tensor::Key, layout, 0, 0, 129, storage); },
          "does not fit", "SealKV sidecar accepted a misaligned block");
  rejects([&] { SealKvCodec::storeBlock(key, static_cast<SealKvCodec::Tensor>(2), layout, 0, 0, 128, storage); },
          "tensor role", "SealKV sidecar accepted an invalid tensor role for writing");
  rejects([&] { (void)SealKvCodec::loadBlock(static_cast<SealKvCodec::Tensor>(2), layout, 0, 0, 128, storage); },
          "tensor role", "SealKV sidecar accepted an invalid tensor role for reading");
}

} // namespace

int main() {
  try {
    testCodebook();
    testPayload(2);
    testPayload(4);
    testTailBitingOptimum();
    testBlockCodec(2);
    testBlockCodec(4);
    testFramePolicy();
    testStorageLayout();
    testSidecarRoundTrip();
    std::cout << "seal_kv_codec_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "seal_kv_codec_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
