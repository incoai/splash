#pragma once

#include "metal/abi/KvExtent.h"
#include "ops/PagedKv.hpp"
#include "ops/SealKvSealer.hpp"

#include <array>
#include <bit>
#include <functional>
#include <span>
#include <stdexcept>

namespace splash::ops {

// NVFP4's read, mirroring kernels/common/kv_nvfp4.h on the host: a pool's
// NVFP4 tensor stores, per block of 16 consecutive dimensions of a (KV head,
// token), E2M1 codes two to a byte — dimension 2j in the low nibble, 2j + 1
// in the high one — and one E4M3 scale byte, whose 0x7F makes every value of
// the block NaN. The magnitudes and scales are exact in float, so the
// kernel's BF16 rounding changes nothing a row sees.
inline constexpr float kNvfp4Magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// The scale an E4M3 byte holds; 0x7F (and 0xFF) read NaN, as the kernel's
// half route reads them through its infinity times zero.
[[nodiscard]] inline float nvfp4ScaleOf(uint8_t byte) {
  if ((byte & 0x7Fu) == 0x7Fu) return std::bit_cast<float>(0x7FC00000u);
  const uint32_t exponent = (byte >> 3) & 0xFu;
  const float magnitude = exponent
      ? (1.0f + float(byte & 7u) * 0.125f) * std::bit_cast<float>((120u + exponent) << 23)
      : float(byte & 7u) * 0.001953125f; // 2^-9, an E4M3 subnormal's unit
  return (byte & 0x80u) ? -magnitude : magnitude;
}

// The pool side of a context's seal walk: it maps the context's logical
// pages onto pool pages, reads each sealed block's K/V rows out of the
// pool's tensors exactly as the kernels wrote them, and drives a
// SealKvSealer over them.
//
// The page spans are the caller's — PageStorage::layerSpans in the engine,
// a synthetic extent in a test — so the store owns no Metal and reads rows
// through one function of (page, layer). The page table is the context's:
// logical page to pool page, kAbsentPage or past the table's end where the
// context has no page. A block whose page is not there stops the walk the
// way the sealer asks: the block stays unstored and the next advance
// retries it, so a page that lands late seals late instead of short.
//
// Rows are read in the pool's own storage order: keys always token-major,
// values token-major when the layout says so and dimension-major otherwise;
// INT8 data dequantizes by its per-(head, token) scale, NVFP4 decodes E2M1
// codes at E4M3 scales, BF16 widens. The
// sidecar layout must describe the pool's heads and a leading run of its
// attention layers — the sealer walks layer 0 upward, and a layer of the
// sidecar is the pool's same-numbered layer.
class SealKvStore final {
public:
  // The four tensor spans of one layer on one page, in SPLASH_KV_KEYS
  // order: keys, key scales, values, value scales.
  using PageSpans = std::function<std::array<std::span<std::byte>, 4>(uint32_t page, uint32_t layer)>;

  SealKvStore(kv::Layout pool, PageSpans pageSpans, std::span<const uint32_t> pageTable,
              SealKvStorageLayout sidecar, std::span<std::byte> sidecarStorage)
      : pool_(pool), pageSpans_(std::move(pageSpans)), pageTable_(pageTable),
        sealer_(sidecar, sidecarStorage,
                [this](uint32_t blockBegin, uint32_t layer, uint32_t head, SealKvCodec::Tensor tensor,
                       std::span<float> rows) { return readBlock(blockBegin, layer, head, tensor, rows); }) {
    if (!pool_.valid()) throw std::invalid_argument("SealKV store pool layout is not valid");
    if (!sidecar.valid()) throw std::invalid_argument("SealKV store sidecar layout is not valid");
    if (sidecar.kvHeads != pool_.kvHeads || sidecar.headDimension != pool_.headDimension)
      throw std::invalid_argument("SealKV store sidecar does not match the pool's heads");
    if (sidecar.attentionLayers > pool_.attentionLayers)
      throw std::invalid_argument("SealKV store sidecar has more layers than the pool");
  }

  [[nodiscard]] SealKvSealer &sealer() noexcept { return sealer_; }
  [[nodiscard]] const SealKvSealer &sealer() const noexcept { return sealer_; }

  // Seals every block `contextTokens` completes and the walk has not
  // stored, from the pool's pages; returns how many this call sealed.
  uint32_t advance(uint32_t contextTokens) { return sealer_.advance(contextTokens); }

private:
  bool readBlock(uint32_t blockBegin, uint32_t layer, uint32_t head,
                 SealKvCodec::Tensor tensor, std::span<float> rows) {
    // The pool holds the context: a sealed block's rows sit at their
    // context positions, and a 16-aligned blockBegin keeps the block
    // inside one 32-token page.
    const uint32_t token = blockBegin;
    const uint32_t logicalPage = token / kv::kPageTokens;
    if (logicalPage >= pageTable_.size()) return false;
    const uint32_t page = pageTable_[logicalPage];
    if (page == kv::kAbsentPage) return false;
    std::array<std::span<std::byte>, 4> spans;
    try {
      spans = pageSpans_(page, layer);
    } catch (const std::logic_error &) {
      // A page in Index form has no Full extent to read: the block stays
      // unstored and the next advance retries it, the same as an absent
      // page. The engine's layerSpans throws exactly so.
      return false;
    }
    const bool key = tensor == SealKvCodec::Tensor::Key;
    const std::span<std::byte> data = key ? spans[SPLASH_KV_KEYS] : spans[SPLASH_KV_VALUES];
    const std::span<std::byte> scales = key ? spans[SPLASH_KV_KEY_SCALES] : spans[SPLASH_KV_VALUE_SCALES];
    const uint32_t firstToken = token % kv::kPageTokens;
    for (uint32_t i = 0; i < SealKvPolicy::kBlockTokens; ++i) {
      const uint32_t pageToken = firstToken + i;
      // Never crosses the page: firstToken is 0 or 16 and the block is 16.
      for (uint32_t dimension = 0; dimension < pool_.headDimension; ++dimension) {
        const uint64_t element =
            key || pool_.valuesTokenMajor
                ? splash_kv_key_element(head, pageToken, dimension, pool_.headDimension)
                : splash_kv_value_element(head, pageToken, dimension, pool_.headDimension);
        float value;
        if (pool_.format == kv::Format::Int8) {
          const int8_t quantized = reinterpret_cast<const int8_t *>(data.data())[element];
          const float scale = reinterpret_cast<const float *>(scales.data())[
              splash_kv_scale_element(head, pageToken)];
          value = static_cast<float>(quantized) * scale;
        } else if (pool_.format == kv::Format::Nvfp4) {
          // kv_nvfp4.h's byte layout: one E4M3 scale byte per 16 dimensions
          // of the (head, token), E2M1 codes two to a byte with dimension 2j
          // in the low nibble. An NVFP4 pool holds token-major values
          // (FormatFacts), so `element` already indexes 4-bit units.
          const uint32_t groups = pool_.headDimension / 16u;
          const float scale = nvfp4ScaleOf(reinterpret_cast<const uint8_t *>(scales.data())[
              (size_t{head} * kv::kPageTokens + pageToken) * groups + dimension / 16u]);
          const uint8_t codeByte = reinterpret_cast<const uint8_t *>(data.data())[element / 2u];
          const uint32_t code = (element % 2u) ? (codeByte >> 4) : (codeByte & 0xFu);
          value = kNvfp4Magnitudes[code & 7u] * scale * ((code & 8u) ? -1.0f : 1.0f);
        } else {
          // The pool's BF16 widens exactly as model::widenBfloat16 does;
          // ops may not include model, so the shift lives here.
          value = std::bit_cast<float>(
              uint32_t{reinterpret_cast<const uint16_t *>(data.data())[element]} << 16);
        }
        rows[size_t{i} * pool_.headDimension + dimension] = value;
      }
    }
    return true;
  }

  kv::Layout pool_;
  PageSpans pageSpans_;
  std::span<const uint32_t> pageTable_;
  SealKvSealer sealer_;
};

} // namespace splash::ops