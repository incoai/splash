#pragma once

#include "ops/SealKvSidecar.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace splash::ops {

// Drives one context's seal walk: the sidecar's owner and the frame's
// executor. At every context length it seals the blocks the policy says
// are complete — prefill seals everything the prompt end allows, decode
// one more as the context grows past the seal distance, because
// prefillSealCount is the same schedule either way — in walk order,
// encoding each (layer, head, tensor) block from the rows its source
// supplies and committing the block once every layer and head is stored.
//
// The source is the caller's: it reads a block's rows from wherever the
// context keeps them (the ring while they are resident, the pool after),
// promotes them to float, and fills the sealer's staging span. Returning
// false leaves the block unstored and the walk stops before it — a block
// whose rows are not resident yet waits for the next advance instead of
// sealing short. A retried block re-encodes its stored roles; sealing is
// idempotent, and the commit's bitmap still fails a genuinely skipped
// layer.
class SealKvSealer final {
public:
  using RowSource = std::function<bool(uint32_t blockBegin, uint32_t layer, uint32_t head,
                                       SealKvCodec::Tensor tensor, std::span<float> rows)>;

  SealKvSealer(SealKvStorageLayout layout, std::span<std::byte> storage, RowSource rows)
      : sidecar_(layout, storage), rows_(std::move(rows)),
        staging_(size_t{SealKvPolicy::kBlockTokens} * layout.headDimension, 0.0f) {}

  // Seals every block the frame says `contextTokens` completes and the
  // walk has not stored, in order, and returns how many this call sealed.
  // Advance again as the context grows; the walk resumes where it stopped.
  uint32_t advance(uint32_t contextTokens) {
    uint32_t sealed = 0;
    for (;;) {
      uint32_t index = 0;
      SealKvPolicy::Seal seal;
      if (!sidecar_.pendingSeal(contextTokens, index, seal))
        return sealed;
      for (uint32_t layer = 0; layer < sidecar_.layout().attentionLayers; ++layer) {
        for (uint32_t head = 0; head < sidecar_.layout().kvHeads; ++head) {
          if (!rows_(seal.blockBegin, layer, head, SealKvCodec::Tensor::Key, staging_))
            return sealed;
          sidecar_.sealBlock(seal.blockBegin, SealKvCodec::Tensor::Key, layer, head, staging_);
          if (!rows_(seal.blockBegin, layer, head, SealKvCodec::Tensor::Value, staging_))
            return sealed;
          sidecar_.sealBlock(seal.blockBegin, SealKvCodec::Tensor::Value, layer, head, staging_);
        }
      }
      sidecar_.commitBlock(seal.blockBegin);
      ++sealed;
    }
  }

  [[nodiscard]] SealKvSidecar &sidecar() noexcept { return sidecar_; }
  [[nodiscard]] const SealKvSidecar &sidecar() const noexcept { return sidecar_; }

private:
  SealKvSidecar sidecar_;
  RowSource rows_;
  std::vector<float> staging_;
};

} // namespace splash::ops