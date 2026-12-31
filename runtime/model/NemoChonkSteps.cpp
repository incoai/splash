#include "model/NemoChonkSteps.hpp"

#include "Checked.hpp"
#include "metal/abi/TokenIndexer.h"
#include "ops/TokenIndexer.hpp"

#include <algorithm>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
constexpr uint64_t kSlotsBytes = alignUp(kChunkRows * sizeof(uint32_t));

constexpr uint64_t tokenRowsBytes(uint64_t tableRowBytes) noexcept {
  return tableRowBytes ? kSlotsBytes + alignUp(kChunkRows * tableRowBytes) : 0;
}

} // namespace

std::vector<NemoChonkSteps::Tensor> NemoChonkSteps::place(const QwenTargetGeometry &g, bool decode, uint32_t chunks,
                                                          QwenTargetScratchBytes &bytes) {
  const uint64_t hidden = g.hiddenSize, latent = g.expertInputSize;
  const uint32_t rows = decode ? g.stepStorageRows() : kChunkRows;
  using S = NemoChonkScratch;
  std::vector<Tensor> tensors{
      {&S::streams, g.residualStreams * hidden * ops::elementBytes(streamElement(decode)), 0, true},
      {&S::mixerOutput, bytesFor<uint16_t>(hidden), 0, true},
      {&S::ffnOutput, bytesFor<uint16_t>(hidden), 0, true},
      {&S::routerInput, bytesFor<uint16_t>(hidden), 0, true},
      {&S::latentInput, bytesFor<uint16_t>(latent), 0, true},
      {&S::routedOutput, bytesFor<uint16_t>(latent), 0, true},
      {&S::positions, bytesFor<uint32_t>(g.indexerTokens())},
      {&S::indexInput, bytesFor<uint16_t>(hidden), 0, false, !decode},
      {&S::queries, bytesFor<float>(g.indexerHeads * g.indexerHeadDimension), 0, false, !decode},
      {&S::projected, 0, bytesFor<float>(ops::TokenIndexer::projectedRows(rows) * TOKEN_INDEXER_PROJECTED), false,
       !decode},
      {&S::scores, sizeof(TokenIndexScores), 0, false, !decode},
  };
  uint64_t &own = decode ? bytes.decode : bytes.prefill;
  for (Tensor &tensor : tensors) {
    uint64_t &cursor = tensor.transient ? bytes.transient : own;
    tensor.offset = cursor;
    cursor += alignUp(tensor.rowBytes * rows + tensor.fixedBytes) * (tensor.carried ? chunks : 1);
  }
  return tensors;
}

NemoChonkSteps::NemoChonkSteps(const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                               uint32_t prefillChunks, uint64_t tableRowBytes)
    : backend_(backend), prefillChunks_(prefillChunks), storageRows_(geometry.stepStorageRows()),
      tableRowBytes_(tableRowBytes), prefillTensors_(place(geometry, false, prefillChunks, bytes_)),
      decodeTensors_(place(geometry, true, 1, bytes_)),
      prefill_(backend.allocateBuffer(bytes_.prefill + tokenRowsBytes(tableRowBytes), metal::BufferStorage::Shared,
                                      "nemochonk-prefill-scratch")),
      decode_(backend.allocateBuffer(bytes_.decode, metal::BufferStorage::Shared, "nemochonk-decode-scratch")) {}

QwenTargetScratchBytes NemoChonkSteps::scratchBytes(const QwenTargetGeometry &geometry, uint32_t prefillChunks,
                                                    uint64_t tableRowBytes) {
  QwenTargetScratchBytes bytes;
  static_cast<void>(place(geometry, false, prefillChunks, bytes));
  static_cast<void>(place(geometry, true, 1, bytes));
  bytes.prefill += tokenRowsBytes(tableRowBytes);
  return bytes;
}

QwenTargetScratchBytes NemoChonkSteps::allocatedBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes()};
}

std::vector<metal::MetalBuffer> NemoChonkSteps::buffers() const { return {prefill_, decode_}; }

// A chunk's view of a carried tensor runs to its end, as a run of expert passes takes the next chunk's rows too.
NemoChonkScratch NemoChonkSteps::prefillScratch(uint32_t index, const metal::MetalBuffer &transient) const {
  if (index >= prefillChunks_) throw std::out_of_range("NemoChonk prefill chunk");
  NemoChonkScratch scratch;
  for (const Tensor &tensor : prefillTensors_) {
    const uint64_t bytes = tensor.rowBytes * kChunkRows + tensor.fixedBytes;
    const uint32_t first = tensor.carried ? index : 0, chunks = tensor.carried ? prefillChunks_ - index : 1;
    scratch.*tensor.field = backend_.view(tensor.transient ? transient : prefill_,
                                          tensor.offset + first * alignUp(bytes), chunks * bytes);
  }
  return scratch;
}

NemoChonkScratch NemoChonkSteps::verifyScratch() const {
  NemoChonkScratch scratch;
  for (const Tensor &tensor : decodeTensors_)
    scratch.*tensor.field = backend_.view(decode_, tensor.offset, tensor.rowBytes * storageRows_ + tensor.fixedBytes);
  return scratch;
}

NemoChonkSteps::TokenRows NemoChonkSteps::tokenRows(uint32_t rows) const {
  if (!tableRowBytes_ || rows > kChunkRows) throw std::out_of_range("NemoChonk token rows");
  return {backend_.view(prefill_, bytes_.prefill, rows * sizeof(uint32_t)),
          backend_.view(prefill_, bytes_.prefill + kSlotsBytes, rows * tableRowBytes_)};
}

} // namespace splash::model
