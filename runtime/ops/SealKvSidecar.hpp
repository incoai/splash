#pragma once

#include "ops/SealKvCodec.hpp"
#include "ops/SealKvPolicy.hpp"
#include "ops/SealKvStorageLayout.hpp"

#include <span>
#include <stdexcept>
#include <vector>

namespace splash::ops {

// A request's sealed middle, stored and walked by the schedule.
//
// The sidecar owns the frame's bytes — one layout's totalBytes over
// caller storage, exactly as SealKvStorageLayout accounts for it — plus
// the frame's seal schedule: which blocks the context has completed and
// the frame says to seal, and which of those it has stored already.
// Prefill and decode share one walk, because prefillSealCount grows the
// target as the context grows and the first unstored block below the
// target is the same block either way: pendingSeal names it, sealBlock
// encodes one role block of it, and commitBlock — once every attention
// layer's head is stored — advances the walk. Nothing else decides when
// a block is ready; the caller reads each block's K/V rows from the ring
// or the pool and stores them.
//
// Sealing is strictly in order: a block's index is its position in the
// schedule, and sealBlock only accepts the walk's next block. A block is
// stored in full — every layer, every head — before commitBlock moves on;
// the guard is the stored bitmap, so a skipped layer fails at the commit
// instead of reading stale bytes at attention time.
class SealKvSidecar final {
public:
  SealKvSidecar(SealKvStorageLayout layout, std::span<std::byte> storage) : layout_(layout), storage_(storage) {
    if (!layout.valid()) throw std::invalid_argument("SealKV sidecar layout is not valid");
    if (storage.size() < layout.totalBytes()) throw std::invalid_argument("SealKV sidecar storage is too small");
    stored_.assign(size_t{layout.attentionLayers} * layout.kvHeads, 0);
  }

  [[nodiscard]] const SealKvStorageLayout &layout() const noexcept { return layout_; }
  [[nodiscard]] std::span<std::byte> storage() noexcept { return storage_; }

  // The sidecar's high-water: blocks [0, sealedBlocks()) are stored.
  [[nodiscard]] uint32_t sealedBlocks() const noexcept { return sealedBlocks_; }

  // The frame's target for a context: the complete blocks it may seal.
  // Grows monotonically as the context grows; never exceeds the layout's
  // block count, because the layout's sealed capacity is exactly that.
  [[nodiscard]] uint32_t sealTarget(uint32_t contextTokens) const noexcept {
    const uint32_t target = SealKvPolicy::prefillSealCount(contextTokens);
    return target < layout_.blockCount() ? target : layout_.blockCount();
  }

  // The next block below the target the walk has not stored: its index in
  // the schedule and the frame's Seal descriptor for it, or false when
  // every block the target names is stored.
  [[nodiscard]] bool pendingSeal(uint32_t contextTokens, uint32_t &index, SealKvPolicy::Seal &seal) const noexcept {
    if (sealedBlocks_ >= sealTarget(contextTokens)) return false;
    index = sealedBlocks_;
    return SealKvPolicy::prefillSeal(contextTokens, index, seal);
  }

  // Encode one role block of blockBegin — the walk's next block, no
  // earlier — and store it at the layout's offsets for this layer and
  // head. Keys and values are 16 rows of the layer's head dimension in
  // floats, token-major, the shape the codec's block encoder takes.
  void sealBlock(uint32_t blockBegin, SealKvCodec::Tensor tensor, uint32_t layer, uint32_t head,
                 std::span<const float> rows) {
    if (blockBegin != SealKvPolicy::kPrefixTokens + sealedBlocks_ * SealKvPolicy::kBlockTokens)
      throw std::invalid_argument("SealKV sidecar block is not the walk's next block");
    if (layer >= layout_.attentionLayers) throw std::invalid_argument("SealKV sidecar layer is out of range");
    if (head >= layout_.kvHeads) throw std::invalid_argument("SealKV sidecar head is out of range");
    if (rows.size() != SealKvCodec::kBlockTokens * size_t{layout_.headDimension})
      throw std::invalid_argument("SealKV sidecar rows are not one full block of the head dimension");
    const uint32_t payloadBits = tensor == SealKvCodec::Tensor::Key ? layout_.keyPayloadBits : layout_.valuePayloadBits;
    const auto encoded = SealKvCodec::encodeBlock(rows, layout_.headDimension, payloadBits);
    SealKvCodec::storeBlock(encoded, tensor, layout_, layer, head, blockBegin, storage_);
    stored_[size_t{layer} * layout_.kvHeads + head] = 1;
  }

  // Advance the walk past blockBegin. Every attention layer's head must
  // have been stored since the last commit; a skipped layer fails here,
  // at the commit, rather than surfacing as stale bytes at attention.
  void commitBlock(uint32_t blockBegin) {
    if (blockBegin != SealKvPolicy::kPrefixTokens + sealedBlocks_ * SealKvPolicy::kBlockTokens)
      throw std::invalid_argument("SealKV sidecar commit is not the walk's next block");
    for (const uint8_t flag : stored_)
      if (flag == 0) throw std::invalid_argument("SealKV sidecar commit found an unstored layer or head");
    stored_.assign(stored_.size(), 0);
    ++sealedBlocks_;
  }

private:
  SealKvStorageLayout layout_;
  std::span<std::byte> storage_;
  uint32_t sealedBlocks_ = 0;
  std::vector<uint8_t> stored_;
};

} // namespace splash::ops