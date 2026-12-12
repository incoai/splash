#include "ops/SealKvSealer.hpp"
#include "TestChecks.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using splash::ops::SealKvCodec;
using splash::ops::SealKvPolicy;
using splash::ops::SealKvSealer;
using splash::ops::SealKvStorageLayout;
using splash::test::require;

namespace {

// Geometry mirrors the sidecar test: two layers, two KV heads, 64
// dimensions, and 2-bit payloads, with a maximum context whose sealed
// capacity (ten blocks) leaves room to step the schedule and to stop at
// the layout's target.
constexpr SealKvStorageLayout kLayout{2, 2, 64, 2, 2, 512};

// One block's rows of one head's role, varying with the block: the
// sealer must hand the source the walk's own block, never a fixed one.
std::vector<float> rows(uint32_t blockBegin, uint32_t layer, uint32_t head, SealKvCodec::Tensor tensor) {
  std::vector<float> out(SealKvCodec::kBlockTokens * kLayout.headDimension);
  const float seed = 0.31f * float(layer + 1) + 0.17f * float(head + 1) +
                   (tensor == SealKvCodec::Tensor::Key ? 0.0f : 0.5f) + 0.01f * float(blockBegin);
  for (uint32_t token = 0; token < SealKvCodec::kBlockTokens; ++token)
    for (uint32_t dimension = 0; dimension < kLayout.headDimension; ++dimension)
      out[token * kLayout.headDimension + dimension] =
          0.4f * std::sin(seed + float(token) * 0.37f + float(dimension) * 0.11f) +
          0.02f * float(blockBegin + token);
  return out;
}

void fill(uint32_t blockBegin, uint32_t layer, uint32_t head, SealKvCodec::Tensor tensor,
          std::span<float> out) {
  const auto block = rows(blockBegin, layer, head, tensor);
  for (size_t i = 0; i < block.size(); ++i)
    out[i] = block[i];
}

// Stands in for the engine's row source: it reads a block's rows from
// wherever the context keeps them and fills the staging span. `ready`
// gates whether the source can serve a block at all; `skip` withholds
// one layer and head, to prove a partially stored block resumes.
struct Source {
  bool ready = true;
  bool skip = false;

  bool operator()(uint32_t blockBegin, uint32_t layer, uint32_t head, SealKvCodec::Tensor tensor,
                  std::span<float> out) const {
    require(out.size() == SealKvCodec::kBlockTokens * kLayout.headDimension,
            "SealKV sealer staging is not one full block of the head dimension");
    if (!ready)
      return false;
    if (skip && layer == 1 && head == 1)
      return false;
    fill(blockBegin, layer, head, tensor, out);
    return true;
  }
};

void testSchedule() {
  Source source;
  std::vector<std::byte> storage(kLayout.totalBytes());
  SealKvSealer sealer(kLayout, storage, source);
  require(sealer.advance(64) == 0, "SealKV sealer sealed below the prefix");
  require(sealer.advance(353) == 0, "SealKV sealer sealed inside a dense frame");
  require(sealer.sidecar().sealedBlocks() == 0, "SealKV sealer walked above its high-water");
  require(sealer.advance(384) == 2, "SealKV prefill at the frame's start did not seal two blocks");
  require(sealer.advance(386) == 1, "SealKV the frame's third block did not seal at 386");
  // Decode stepping: the frame completes one more block per sixteen
  // tokens of context, and the walk seals exactly that.
  require(sealer.advance(401) == 0, "SealKV sealer sealed a block the frame had not completed");
  require(sealer.advance(402) == 1, "SealKV decode steps did not seal one block per sixteen tokens");
  require(sealer.sidecar().sealedBlocks() == 4, "SealKV sealer's high-water does not follow the walk");
}

void testCapacity() {
  Source source;
  std::vector<std::byte> storage(kLayout.totalBytes());
  SealKvSealer sealer(kLayout, storage, source);
  require(sealer.advance(100000) == kLayout.blockCount(),
          "SealKV walk passed the layout's sealed capacity");
  require(sealer.advance(200000) == 0, "SealKV walk kept sealing past the capacity");
  require(sealer.sidecar().sealedBlocks() == kLayout.blockCount(),
          "SealKV capacity walk did not stop at the layout's capacity");
}

void testWaitingRows() {
  Source source;
  source.ready = false;
  std::vector<std::byte> storage(kLayout.totalBytes());
  // The sealer holds the source by copy, so the test hands it a lambda
  // that reaches the live one — the engine's source reads state that
  // changes as the context grows.
  SealKvSealer sealer(
      kLayout, storage,
      [&source](uint32_t b, uint32_t l, uint32_t h, SealKvCodec::Tensor t, std::span<float> o) {
        return source(b, l, h, t, o);
      });
  require(sealer.advance(386) == 0, "SealKV sealer sealed a block whose rows were not ready");
  require(sealer.sidecar().sealedBlocks() == 0, "SealKV sealer's high-water moved without stored rows");
  source.ready = true;
  require(sealer.advance(386) == 3, "SealKV walk did not resume when rows became ready");
  require(sealer.sidecar().sealedBlocks() == 3, "SealKV resumed walk did not store every block");
}

void testPartialBlockResumes() {
  Source source;
  source.skip = true;
  std::vector<std::byte> storage(kLayout.totalBytes());
  SealKvSealer sealer(
      kLayout, storage,
      [&source](uint32_t b, uint32_t l, uint32_t h, SealKvCodec::Tensor t, std::span<float> o) {
        return source(b, l, h, t, o);
      });
  require(sealer.advance(386) == 0, "SealKV sealer sealed past a block whose layer was unavailable");
  source.skip = false;
  require(sealer.advance(386) == 3, "SealKV walk did not resume a partially stored block");
  require(sealer.sidecar().sealedBlocks() == 3, "SealKV resumed partial walk did not store every block");
}

void testStoredBytes() {
  Source source;
  std::vector<std::byte> storage(kLayout.totalBytes());
  SealKvSealer sealer(kLayout, storage, source);
  require(sealer.advance(402) == 4, "SealKV sealer setup did not seal four blocks");
  // Recompute what the codec stores for the same rows and compare: the
  // sealer must store each block's own rows at the layout's offsets.
  std::vector<std::byte> expected(kLayout.totalBytes());
  for (uint32_t block = 0; block < sealer.sidecar().sealedBlocks(); ++block) {
    const uint32_t blockBegin = SealKvPolicy::kPrefixTokens + block * SealKvPolicy::kBlockTokens;
    for (uint32_t layer = 0; layer < kLayout.attentionLayers; ++layer)
      for (uint32_t head = 0; head < kLayout.kvHeads; ++head)
        for (const SealKvCodec::Tensor tensor : {SealKvCodec::Tensor::Key, SealKvCodec::Tensor::Value}) {
          const auto blockRows = rows(blockBegin, layer, head, tensor);
          const auto encoded = SealKvCodec::encodeBlock(
              blockRows, kLayout.headDimension,
              tensor == SealKvCodec::Tensor::Key ? kLayout.keyPayloadBits : kLayout.valuePayloadBits);
          SealKvCodec::storeBlock(encoded, tensor, kLayout, layer, head, blockBegin, expected);
        }
  }
  require(storage == expected, "SealKV sealer stored bytes the codec does not produce for those rows");
}

} // namespace

int main() {
  testSchedule();
  testCapacity();
  testWaitingRows();
  testPartialBlockResumes();
  testStoredBytes();
  std::cout << "seal_kv_sealer_test: PASS\n";
  return 0;
}