#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/SealKv.h"
#include "ops/SealKvCodec.hpp"

#include "TestBuffers.hpp"
#include "TestChecks.hpp"

#import <Foundation/Foundation.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace splash;
using splash::test::require;

uint16_t toBFloat16(float value) {
  uint32_t bits = std::bit_cast<uint32_t>(value);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

template <class T> T *data(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

void runCase(metal::MetalBackend &backend, uint32_t bits) {
  constexpr uint32_t dimensions = 128;
  std::vector<float> input(ops::SealKvCodec::kBlockTokens * dimensions);
  for (uint32_t token = 0; token < ops::SealKvCodec::kBlockTokens; ++token)
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension)
      input[uint64_t{token} * dimensions + dimension] =
          0.2f * float(token) + 0.8f * std::sin(float(dimension) * 0.11f + float(token) * 0.29f);
  const ops::SealKvCodec::Block encoded = ops::SealKvCodec::encodeBlock(input, dimensions, bits);
  const uint32_t rowBytes = dimensions * bits / 8;
  const auto table = ops::SealKvCodec::codebook();
  std::vector<uint16_t> codebook(table.size());
  for (size_t i = 0; i < table.size(); ++i) codebook[i] = toBFloat16(table[i]);

  const metal::MetalBuffer payload = test::sharedBuffer(backend, encoded.payload.size());
  const metal::MetalBuffer meanCodes = test::sharedBuffer(backend, encoded.meanCodes.size());
  const metal::MetalBuffer meanScale = test::sharedBuffer(backend, sizeof(uint16_t));
  const metal::MetalBuffer residualScales = test::sharedBuffer(backend, sizeof(uint16_t) * encoded.residualScales.size());
  const metal::MetalBuffer codebookBuffer = test::sharedBuffer(backend, sizeof(uint16_t) * codebook.size());
  const metal::MetalBuffer output = test::sharedBuffer(backend, sizeof(uint16_t) * input.size());
  std::memcpy(payload.contents(), encoded.payload.data(), encoded.payload.size());
  std::memcpy(meanCodes.contents(), encoded.meanCodes.data(), encoded.meanCodes.size());
  std::memcpy(meanScale.contents(), &encoded.meanScale, sizeof(encoded.meanScale));
  std::memcpy(residualScales.contents(), encoded.residualScales.data(), sizeof(encoded.residualScales));
  std::memcpy(codebookBuffer.contents(), codebook.data(), sizeof(uint16_t) * codebook.size());

  std::vector<float> referenceRows(input.size());
  ops::SealKvCodec::decodeBlock(encoded, referenceRows);
  metal::CommandGraph graph;
  graph.add("seal_kv_decode_reference",
            {payload, meanCodes, meanScale, residualScales, codebookBuffer, output},
            SplashSealKvDecodeParams{dimensions, bits, rowBytes}, {dimensions, ops::SealKvCodec::kBlockTokens, 1},
            {1, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const uint16_t *got = data<uint16_t>(output);
  for (size_t i = 0; i < input.size(); ++i)
    require(got[i] == toBFloat16(referenceRows[i]),
            "Metal SealKV CPTC/BMS decode differs from the host reference at element " + std::to_string(i));
  std::cout << "SealKV Metal decode " << bits << "-bit: bit-exact\n";
}

void runPageCase(metal::MetalBackend &backend) {
  constexpr uint32_t dimensions = 128;
  constexpr ops::SealKvStorageLayout layout{1, 1, dimensions, 4, 2, 416};
  const uint64_t pageOffset = layout.blockOffset(0, 0, 128);
  std::vector<float> keyRows(32 * dimensions), valueRows(32 * dimensions);
  for (uint32_t token = 0; token < 32; ++token)
    for (uint32_t dimension = 0; dimension < dimensions; ++dimension) {
      const size_t at = uint64_t{token} * dimensions + dimension;
      keyRows[at] = 0.3f * float(token) + std::sin(float(dimension + token) * 0.07f);
      valueRows[at] = 0.2f * float(dimension) - std::cos(float(token) * 0.19f);
    }

  const auto key0 = ops::SealKvCodec::encodeBlock(
      std::span(keyRows).first(16 * dimensions), dimensions, 4);
  const auto key1 = ops::SealKvCodec::encodeBlock(
      std::span(keyRows).subspan(16 * dimensions), dimensions, 4);
  const auto value0 = ops::SealKvCodec::encodeBlock(
      std::span(valueRows).first(16 * dimensions), dimensions, 2);
  const auto value1 = ops::SealKvCodec::encodeBlock(
      std::span(valueRows).subspan(16 * dimensions), dimensions, 2);
  std::vector<std::byte> sidecar(layout.totalBytes());
  ops::SealKvCodec::storeBlock(key0, ops::SealKvCodec::Tensor::Key, layout, 0, 0, 128, sidecar);
  ops::SealKvCodec::storeBlock(value0, ops::SealKvCodec::Tensor::Value, layout, 0, 0, 128, sidecar);
  ops::SealKvCodec::storeBlock(key1, ops::SealKvCodec::Tensor::Key, layout, 0, 0, 144, sidecar);
  ops::SealKvCodec::storeBlock(value1, ops::SealKvCodec::Tensor::Value, layout, 0, 0, 144, sidecar);

  const auto codebookFloat = ops::SealKvCodec::codebook();
  std::vector<uint16_t> codebook(codebookFloat.size());
  for (size_t i = 0; i < codebook.size(); ++i) codebook[i] = toBFloat16(codebookFloat[i]);
  const metal::MetalBuffer sidecarBuffer = test::sharedBuffer(backend, sidecar.size());
  const metal::MetalBuffer codebookBuffer = test::sharedBuffer(backend, sizeof(uint16_t) * codebook.size());
  const metal::MetalBuffer keyOutput = test::sharedBuffer(backend, sizeof(uint16_t) * keyRows.size());
  const metal::MetalBuffer valueOutput = test::sharedBuffer(backend, sizeof(uint16_t) * valueRows.size());
  std::memcpy(sidecarBuffer.contents(), sidecar.data(), sidecar.size());
  std::memcpy(codebookBuffer.contents(), codebook.data(), sizeof(uint16_t) * codebook.size());

  const auto params = [&](bool value) {
    const uint32_t bits = value ? layout.valuePayloadBits : layout.keyPayloadBits;
    const uint64_t token = layout.tokenOffset(0, 0, 128);
    const uint64_t mean = layout.blockOffset(0, 0, 128);
    return SplashSealKvPageParams{
        .page_offset = pageOffset,
        .dimensions = dimensions,
        .payload_bits = bits,
        .block_bytes = static_cast<uint32_t>(layout.blockBytes()),
        .mean_record_bytes = static_cast<uint32_t>(layout.meanRecordBytes()),
        .token_record_bytes = static_cast<uint32_t>(layout.tokenRecordBytes()),
        .payload_row_bytes = dimensions * bits / 8,
        .mean_scale_offset = static_cast<uint32_t>(
            value ? layout.meanValueScaleOffset(0, 0, 128) - mean
                  : layout.meanKeyScaleOffset(0, 0, 128) - mean),
        .mean_codes_offset = static_cast<uint32_t>(
            value ? layout.meanValueCodesOffset(0, 0, 128) - mean
                  : layout.meanKeyCodesOffset(0, 0, 128) - mean),
        .code_offset = static_cast<uint32_t>(
            value ? layout.valueCodesOffset(0, 0, 128) - token
                  : layout.keyCodesOffset(0, 0, 128) - token),
        .residual_scale_offset = static_cast<uint32_t>(
            value ? layout.valueScaleOffset(0, 0, 128) - token
                  : layout.keyScaleOffset(0, 0, 128) - token)};
  };

  metal::CommandGraph graph;
  graph.add("seal_kv_decode_page_reference", {sidecarBuffer, codebookBuffer, keyOutput}, params(false),
            {1, 1, 1}, {256, 1, 1});
  graph.add("seal_kv_decode_page_reference", {sidecarBuffer, codebookBuffer, valueOutput}, params(true),
            {1, 1, 1}, {256, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  std::vector<float> decodedKeys(keyRows.size()), decodedValues(valueRows.size());
  ops::SealKvCodec::decodeBlock(key0, std::span(decodedKeys).first(16 * dimensions));
  ops::SealKvCodec::decodeBlock(key1, std::span(decodedKeys).subspan(16 * dimensions));
  ops::SealKvCodec::decodeBlock(value0, std::span(decodedValues).first(16 * dimensions));
  ops::SealKvCodec::decodeBlock(value1, std::span(decodedValues).subspan(16 * dimensions));
  const uint16_t *keys = data<uint16_t>(keyOutput);
  const uint16_t *values = data<uint16_t>(valueOutput);
  for (size_t i = 0; i < decodedKeys.size(); ++i) {
    require(keys[i] == toBFloat16(decodedKeys[i]),
            "Metal SealKV K page decode differs from the host reference at element " + std::to_string(i));
    require(values[i] == toBFloat16(decodedValues[i]),
            "Metal SealKV V page decode differs from the host reference at element " + std::to_string(i));
  }
  std::cout << "SealKV Metal Page32 reconstruction: bit-exact\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: seal-kv-decode-metal <metallib>");
    metal::MetalBackend backend(argv[1]);
    runCase(backend, 2);
    runCase(backend, 4);
    runPageCase(backend);
    std::cout << "seal_kv_decode_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "seal_kv_decode_metal_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
