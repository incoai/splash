#pragma once

#include "metal/abi/ExecutionGeometry.h"

#include <cstdint>

namespace splash::ops {

// The frame and scheduling constants from SealKV Appendix H. They are kept
// separate from kv::Layout because SealKV has two simultaneous physical
// representations: a BF16 prefix/ring and a compressed sealed middle.
class SealKvPolicy final {
public:
  static constexpr uint32_t kPrefixTokens = 128;
  static constexpr uint32_t kWindowTokens = 256;
  static constexpr uint32_t kBlockTokens = 16;
  static constexpr uint32_t kStageTokens = 32;
  static constexpr uint32_t kSealDistance = 226;
  static constexpr uint32_t kMinimumContext = 384;
  static constexpr uint32_t kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
  static_assert(kPageTokens == 2 * kBlockTokens,
                "SealKV replaces whole pages made of two sealed blocks");

  enum class PageRepresentation : uint8_t { Dense, Sealed };

  struct Frame final {
    uint32_t contextTokens = 0;
    uint32_t prefixEnd = 0;
    uint32_t middleEnd = 0;
    uint32_t tailBegin = 0;
    bool dense = true;

    [[nodiscard]] constexpr bool inPrefix(uint32_t position) const noexcept {
      return !dense && position < prefixEnd && position < contextTokens;
    }
    [[nodiscard]] constexpr bool inSealedMiddle(uint32_t position) const noexcept {
      return !dense && position >= kPrefixTokens && position < middleEnd;
    }
    [[nodiscard]] constexpr bool inDenseTail(uint32_t position) const noexcept {
      return (dense || position >= tailBegin) && position < contextTokens;
    }
  };

  struct Seal final {
    uint32_t position = 0;
    uint32_t blockBegin = 0;
    uint32_t middleRow = 0;
    uint32_t ringRow = 0;
  };

  // The active read frame rounds its end to a 32-token stage and retains the
  // last 256 tokens in BF16. Contexts under 384 remain entirely BF16.
  [[nodiscard]] static constexpr Frame frame(uint32_t contextTokens) noexcept {
    if (contextTokens < kMinimumContext)
      return {contextTokens, contextTokens, contextTokens, contextTokens, true};
    const uint32_t roundedEnd = (contextTokens + kStageTokens - 1) / kStageTokens * kStageTokens;
    const uint32_t middleEnd = roundedEnd - kWindowTokens;
    return {contextTokens, kPrefixTokens, middleEnd, middleEnd, false};
  }

  // A logical Page32 is replaced by SealKV only when the active frame puts
  // every token of that page in the sealed middle. The prefill sealer can
  // run ahead of this boundary while the page remains resident in the ring.
  [[nodiscard]] static constexpr PageRepresentation pageRepresentation(
      uint32_t contextTokens, uint32_t pageBegin) noexcept {
    if (contextTokens < kMinimumContext || pageBegin % kPageTokens ||
        pageBegin < kPrefixTokens)
      return PageRepresentation::Dense;
    const uint64_t pageEnd = uint64_t{pageBegin} + kPageTokens;
    const Frame active = frame(contextTokens);
    return pageEnd <= active.middleEnd ? PageRepresentation::Sealed
                                      : PageRepresentation::Dense;
  }

  // Decode seals one position per step, 226 tokens behind the new context
  // length. It is encoded while still in the ring, 30 tokens before it can
  // enter the sealed reader's middle frame.
  [[nodiscard]] static constexpr bool decodeSeal(uint32_t contextTokens, Seal &seal) noexcept {
    if (contextTokens < kMinimumContext) return false;
    const uint32_t position = contextTokens - kSealDistance;
    if (position < kPrefixTokens) return false;
    seal = {position,
            kPrefixTokens + (position - kPrefixTokens) / kBlockTokens * kBlockTokens,
            position - kPrefixTokens,
            (position - kPrefixTokens) % kWindowTokens};
    return true;
  }

  // Prefill may seal complete blocks whose starting positions are at least
  // the seal distance behind the prompt end. The returned end is exclusive.
  [[nodiscard]] static constexpr uint32_t prefillSealEnd(uint32_t contextTokens) noexcept {
    if (contextTokens < kMinimumContext)
      return contextTokens < kPrefixTokens ? contextTokens : kPrefixTokens;
    if (contextTokens < kSealDistance + kPrefixTokens) return kPrefixTokens;
    const uint32_t lastStart = contextTokens - kSealDistance;
    const uint32_t blocks = (lastStart - kPrefixTokens) / kBlockTokens + 1;
    return kPrefixTokens + blocks * kBlockTokens;
  }

  // The complete blocks a prefill can seal, in absolute-position order.
  // Returning individual descriptors lets a caller encode them into the
  // sidecar without rebuilding the frame arithmetic in its host or Metal
  // dispatch code.
  [[nodiscard]] static constexpr uint32_t prefillSealCount(uint32_t contextTokens) noexcept {
    const uint32_t end = prefillSealEnd(contextTokens);
    return end > kPrefixTokens ? (end - kPrefixTokens) / kBlockTokens : 0u;
  }

  [[nodiscard]] static constexpr bool prefillSeal(uint32_t contextTokens, uint32_t index,
                                                   Seal &seal) noexcept {
    if (index >= prefillSealCount(contextTokens)) return false;
    const uint32_t blockBegin = kPrefixTokens + index * kBlockTokens;
    const uint32_t position = blockBegin + kBlockTokens - 1;
    seal = {position, blockBegin, blockBegin - kPrefixTokens,
            ringRow(position)};
    return true;
  }

  [[nodiscard]] static constexpr uint32_t ringRow(uint32_t position) noexcept {
    return (position - kPrefixTokens) % kWindowTokens;
  }
};

} // namespace splash::ops
