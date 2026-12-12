#include "ops/SealKvSidecar.hpp"
#include "TestChecks.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using splash::ops::SealKvCodec;
using splash::ops::SealKvPolicy;
using splash::ops::SealKvSidecar;
using splash::ops::SealKvStorageLayout;
using splash::test::rejects;
using splash::test::require;

namespace {

// Geometry: two layers, two KV heads, 64 dimensions, 2-bit payloads, and a
// maximum context whose frame seals exactly three blocks — enough to walk
// the schedule to completion and stop at the frame's target.
constexpr SealKvStorageLayout kLayout{2, 2, 64, 2, 2, 386};

std::vector<float> rows(uint32_t layer, uint32_t head, SealKvCodec::Tensor tensor) {
  std::vector<float> out(SealKvCodec::kBlockTokens * kLayout.headDimension);
  const float seed = 0.31f * float(layer + 1) + 0.17f * float(head + 1) +
                   (tensor == SealKvCodec::Tensor::Key ? 0.0f : 0.5f);
  for (uint32_t token = 0; token < SealKvCodec::kBlockTokens; ++token)
    for (uint32_t dimension = 0; dimension < kLayout.headDimension; ++dimension)
      out[token * kLayout.headDimension + dimension] =
          0.4f * std::sin(seed + float(token) * 0.37f + float(dimension) * 0.11f) +
          0.02f * float(token);
  return out;
}

void storeWholeBlock(SealKvSidecar &sidecar, uint32_t blockBegin) {
  for (uint32_t layer = 0; layer < kLayout.attentionLayers; ++layer)
    for (uint32_t head = 0; head < kLayout.kvHeads; ++head) {
      const auto keys = rows(layer, head, SealKvCodec::Tensor::Key);
      sidecar.sealBlock(blockBegin, SealKvCodec::Tensor::Key, layer, head, keys);
      const auto values = rows(layer, head, SealKvCodec::Tensor::Value);
      sidecar.sealBlock(blockBegin, SealKvCodec::Tensor::Value, layer, head, values);
    }
  sidecar.commitBlock(blockBegin);
}

void testConstruction() {
  std::vector<std::byte> storage(kLayout.totalBytes());
  const SealKvStorageLayout invalid{0, 2, 64, 2, 2, 386};
  rejects([&] { (void)SealKvSidecar{invalid, storage}; },
          "not valid", "SealKV sidecar accepted an invalid layout");
  storage.pop_back();
  rejects([&] { (void)SealKvSidecar{kLayout, storage}; },
          "too small", "SealKV sidecar accepted storage below its layout");
}

void testSchedule() {
  // Below the prefix nothing is sealable, and the count cannot underflow.
  require(SealKvPolicy::prefillSealCount(64) == 0, "SealKV seal count underflowed below the prefix");
  std::vector<std::byte> storage(kLayout.totalBytes());
  SealKvSidecar sidecar(kLayout, storage);
  require(sidecar.sealedBlocks() == 0, "SealKV sidecar started above its high-water");
  require(sidecar.sealTarget(64) == 0 && sidecar.sealTarget(384) == 2 && sidecar.sealTarget(386) == 3,
          "SealKV sidecar target does not follow the frame");
  require(sidecar.sealTarget(100000) == kLayout.blockCount(), "SealKV sidecar target exceeded the layout's capacity");

  uint32_t index = 99;
  SealKvPolicy::Seal seal;
  require(!sidecar.pendingSeal(64, index, seal), "SealKV sidecar found a pending block below the prefix");
  require(sidecar.pendingSeal(386, index, seal) && index == 0 && seal.blockBegin == 128,
          "SealKV sidecar pending seal is not the first block");

  // Out-of-order and short rows are rejected before anything is stored.
  rejects([&] { sidecar.sealBlock(144, SealKvCodec::Tensor::Key, 0, 0, rows(0, 0, SealKvCodec::Tensor::Key)); },
          "next block", "SealKV sidecar sealed a block out of order");
  const auto partial = rows(0, 0, SealKvCodec::Tensor::Key);
  rejects(
      [&] { sidecar.sealBlock(128, SealKvCodec::Tensor::Key, 0, 0, std::span<const float>(partial).first(15 * 64)); },
      "full block", "SealKV sidecar accepted a partial block");
  rejects([&] { sidecar.commitBlock(128); }, "unstored", "SealKV sidecar committed an incomplete block");

  // The walk completes in schedule order and stops at the frame's target.
  storeWholeBlock(sidecar, 128);
  require(sidecar.sealedBlocks() == 1, "SealKV sidecar did not advance past the first block");
  require(sidecar.pendingSeal(386, index, seal) && index == 1 && seal.blockBegin == 144,
          "SealKV sidecar pending seal is not the second block");
  storeWholeBlock(sidecar, 144);
  // Once the walk catches up, its pending block is the decode frontier's.
  SealKvPolicy::Seal decodeSeal;
  require(SealKvPolicy::decodeSeal(386, decodeSeal) && decodeSeal.blockBegin == 160,
          "SealKV decode schedule moved off its published position");
  require(sidecar.pendingSeal(386, index, seal) && index == 2 && seal.blockBegin == decodeSeal.blockBegin,
          "SealKV sidecar walk did not meet the decode frontier");
  storeWholeBlock(sidecar, 160);
  require(sidecar.sealedBlocks() == 3 && !sidecar.pendingSeal(386, index, seal),
          "SealKV sidecar kept sealing past the frame's target");
}

void testStoredBytesDecodeBack() {
  std::vector<std::byte> storage(kLayout.totalBytes());
  SealKvSidecar sidecar(kLayout, storage);
  storeWholeBlock(sidecar, 128);
  for (uint32_t layer = 0; layer < kLayout.attentionLayers; ++layer)
    for (uint32_t head = 0; head < kLayout.kvHeads; ++head)
      for (const auto tensor : {SealKvCodec::Tensor::Key, SealKvCodec::Tensor::Value}) {
        const auto stored = rows(layer, head, tensor);
        const auto loaded = SealKvCodec::loadBlock(tensor, kLayout, layer, head, 128, sidecar.storage());
        std::vector<float> decoded(SealKvCodec::kBlockTokens * kLayout.headDimension);
        SealKvCodec::decodeBlock(loaded, decoded);
        double mse = 0.0;
        for (size_t i = 0; i < decoded.size(); ++i)
          mse += double(decoded[i] - stored[i]) * double(decoded[i] - stored[i]);
        require(mse / double(decoded.size()) < 0.1, "SealKV sidecar storage did not decode back to its rows");
      }
}

} // namespace

int main() {
  try {
    testConstruction();
    testSchedule();
    testStoredBytesDecodeBack();
    std::cout << "seal_kv_sidecar_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "seal_kv_sidecar_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}