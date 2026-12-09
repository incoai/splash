#include "ops/SealKvStore.hpp"
#include "model/Bfloat16.hpp"
#include "TestChecks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using splash::kv::kAbsentPage;
using splash::kv::kPageTokens;
using splash::kv::Format;
using splash::kv::Layout;
using splash::model::roundBfloat16;
using splash::model::widenBfloat16;
using splash::ops::SealKvCodec;
using splash::ops::SealKvPolicy;
using splash::ops::SealKvStorageLayout;
using splash::ops::SealKvStore;
using splash::test::rejects;
using splash::test::require;

namespace {

// Geometry: two layers, two KV heads, 64 dimensions, 4-bit payloads, and a
// maximum context the frame seals whole blocks of below. The pool holds
// ten logical pages, so the sealed blocks (which live in logical pages 4
// and 5) reach the pool through the page table.
constexpr uint32_t kLayers = 2;
constexpr uint32_t kHeads = 2;
constexpr uint32_t kDim = 64;
constexpr uint32_t kPages = 10;
constexpr SealKvStorageLayout kSidecar{kLayers, kHeads, kDim, 4, 4, 386};

Layout poolLayout(Format format, bool valuesTokenMajor) {
  Layout layout;
  layout.attentionLayers = kLayers;
  layout.kvHeads = kHeads;
  layout.headDimension = kDim;
  layout.format = format;
  layout.valuesTokenMajor = valuesTokenMajor;
  return layout;
}

// The cell a pool page holds: a deterministic function of the ABSOLUTE
// token, so a store that reads the wrong page or the wrong token inside a
// page produces rows no other mapping does.
float cell(uint32_t token, uint32_t layer, uint32_t head, bool key, uint32_t dimension) {
  const float seed = 0.31f * float(layer + 1) + 0.17f * float(head + 1) + (key ? 0.0f : 0.5f);
  return 0.4f * std::sin(seed + float(token) * 0.37f + float(dimension) * 0.11f) +
         0.02f * float(token);
}

// A synthetic pool: every page its own extent, filled through the same
// element geometry PageStorage hands the kernels. INT8 pages hold symmetric
// per-(head, token) quantized data; BF16 pages hold widened bf16. valueAt
// decodes a stored cell, which is what the expected rows are built from.
struct FakePool final {
  Layout layout;
  std::vector<std::vector<std::byte>> extent; // indexed by physical page
  // The page whose spans() throws, as an Index-form page whose Full extent
  // is gone does in the engine; a sentinel past the end never throws.
  uint32_t throwingPage = kPages;

  explicit FakePool(Layout layout_) : layout(layout_), extent(kPages) {
    for (uint32_t page = 0; page < kPages; ++page) {
      extent[page].assign(layout.attentionLayers * layout.bytesPerLayerPage(), std::byte{0});
      fillPage(page);
    }
  }

  void fillPage(uint32_t page) {
    const uint32_t data = static_cast<uint32_t>(layout.dataBytesPerLayerPage());
    const uint32_t scale = static_cast<uint32_t>(layout.scaleBytesPerLayerPage());
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
      for (uint32_t head = 0; head < layout.kvHeads; ++head)
        for (const bool key : {true, false})
          for (uint32_t tokenInPage = 0; tokenInPage < kPageTokens; ++tokenInPage) {
            float group[kDim];
            float maxAbs = 0.0f;
            for (uint32_t dim = 0; dim < kDim; ++dim) {
              group[dim] = cell(page * kPageTokens + tokenInPage, layer, head, key, dim);
              maxAbs = std::max(maxAbs, std::fabs(group[dim]));
            }
            const float step = layout.format == Format::Int8 ? std::max(maxAbs / 127.0f, 1e-8f) : 0.0f;
            for (uint32_t dim = 0; dim < kDim; ++dim) {
              const uint64_t element =
                  key || layout.valuesTokenMajor
                      ? splash_kv_key_element(head, tokenInPage, dim, kDim)
                      : splash_kv_value_element(head, tokenInPage, dim, kDim);
              const uint64_t tensor = key ? SPLASH_KV_KEYS : SPLASH_KV_VALUES;
              if (layout.format == Format::Int8) {
                const int32_t rounded = std::lround(group[dim] / step);
                const int32_t quantized = std::clamp(rounded, -127, 127);
                auto *base = reinterpret_cast<int8_t *>(
                    extent[page].data() + splash_kv_offset(1, data, scale, layer, tensor, 0));
                base[element] = static_cast<int8_t>(quantized);
                auto *scaleBase = reinterpret_cast<float *>(
                    extent[page].data() + splash_kv_offset(1, data, scale, layer, tensor + 1, 0));
                scaleBase[splash_kv_scale_element(head, tokenInPage)] = step;
              } else {
                auto *base = reinterpret_cast<uint16_t *>(
                    extent[page].data() + splash_kv_offset(1, data, scale, layer, tensor, 0));
                base[element] = roundBfloat16(group[dim]);
              }
            }
          }
  }

  // What the page stores for one cell, decoded — the expected rows.
  float valueAt(uint32_t page, uint32_t tokenInPage, uint32_t layer, uint32_t head, bool key,
                uint32_t dim) const {
    const uint64_t element =
        key || layout.valuesTokenMajor
            ? splash_kv_key_element(head, tokenInPage, dim, kDim)
            : splash_kv_value_element(head, tokenInPage, dim, kDim);
    const uint32_t data = static_cast<uint32_t>(layout.dataBytesPerLayerPage());
    const uint32_t scale = static_cast<uint32_t>(layout.scaleBytesPerLayerPage());
    const uint64_t tensor = key ? SPLASH_KV_KEYS : SPLASH_KV_VALUES;
    const auto *contents = extent[page].data();
    if (layout.format == Format::Int8) {
      const auto *base = reinterpret_cast<const int8_t *>(
          contents + splash_kv_offset(1, data, scale, layer, tensor, 0));
      const auto *scaleBase = reinterpret_cast<const float *>(
          contents + splash_kv_offset(1, data, scale, layer, tensor + 1, 0));
      return static_cast<float>(base[element]) * scaleBase[splash_kv_scale_element(head, tokenInPage)];
    }
    const auto *base = reinterpret_cast<const uint16_t *>(
        contents + splash_kv_offset(1, data, scale, layer, tensor, 0));
    return widenBfloat16(base[element]);
  }

  SealKvStore::PageSpans spans() {
    return [this](uint32_t page, uint32_t layer) {
      if (page == throwingPage) throw std::logic_error("page is in Index form");
      const uint32_t data = static_cast<uint32_t>(layout.dataBytesPerLayerPage());
      const uint32_t scale = static_cast<uint32_t>(layout.scaleBytesPerLayerPage());
      std::array<std::span<std::byte>, 4> out;
      for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor)
        out[tensor] = {extent[page].data() + splash_kv_offset(1, data, scale, layer, tensor, 0),
                       splash_kv_page_bytes(data, scale, tensor)};
      return out;
    };
  }
};

// The rows a sealed block holds: every (layer, head, tensor) block of
// kBlockTokens rows at the block's absolute tokens, read through the page
// table's mapping.
std::vector<float> expectedRows(const FakePool &pool, const std::vector<uint32_t> &table,
                                uint32_t blockBegin, uint32_t layer, uint32_t head, bool key) {
  std::vector<float> rows(SealKvCodec::kBlockTokens * kDim);
  for (uint32_t i = 0; i < SealKvCodec::kBlockTokens; ++i) {
    const uint32_t token = blockBegin + i;
    const uint32_t page = table[token / kPageTokens];
    for (uint32_t dim = 0; dim < kDim; ++dim)
      rows[size_t{i} * kDim + dim] = pool.valueAt(page, token % kPageTokens, layer, head, key, dim);
  }
  return rows;
}

// The storage the codec produces for those rows — what a correct store
// leaves behind, byte for byte.
std::vector<std::byte> expectedStorage(const FakePool &pool, const std::vector<uint32_t> &table,
                                       uint32_t sealedBlocks) {
  std::vector<std::byte> storage(kSidecar.totalBytes());
  for (uint32_t block = 0; block < sealedBlocks; ++block) {
    const uint32_t blockBegin = SealKvPolicy::kPrefixTokens + block * SealKvPolicy::kBlockTokens;
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t head = 0; head < kHeads; ++head)
        for (const bool key : {true, false}) {
          const auto rows = expectedRows(pool, table, blockBegin, layer, head, key);
          const auto encoded =
              SealKvCodec::encodeBlock(rows, kDim, key ? kSidecar.keyPayloadBits : kSidecar.valuePayloadBits);
          SealKvCodec::storeBlock(encoded, key ? SealKvCodec::Tensor::Key : SealKvCodec::Tensor::Value,
                                  kSidecar, layer, head, blockBegin, storage);
        }
  }
  return storage;
}

// A bijection that shuffles logical pages onto physical ones, so a store
// that ignores the table reads the wrong page's content.
std::vector<uint32_t> shuffledTable() {
  std::vector<uint32_t> table(kPages);
  for (uint32_t logical = 0; logical < kPages; ++logical) table[logical] = (logical * 7 + 3) % kPages;
  return table;
}

uint32_t sealedExpectation() {
  return std::min(SealKvPolicy::prefillSealCount(386), kSidecar.blockCount());
}

void testInt8PoolSeals() {
  auto pool = FakePool{poolLayout(Format::Int8, false)};
  const auto table = shuffledTable();
  std::vector<std::byte> storage(kSidecar.totalBytes());
  SealKvStore store{pool.layout, pool.spans(), table, kSidecar, storage};
  const uint32_t sealed = store.advance(386);
  require(sealed == sealedExpectation(), "SealKV store sealed the wrong number of INT8 pool blocks");
  require(store.sealer().sidecar().sealedBlocks() == sealed, "SealKV store sidecar disagrees with its walk");
  require(storage == expectedStorage(pool, table, sealed),
          "SealKV store stored bytes the codec does not produce for those rows");
}

void testBfloat16TokenMajorValuesSeal() {
  auto pool = FakePool{poolLayout(Format::BFloat16, true)};
  const auto table = shuffledTable();
  std::vector<std::byte> storage(kSidecar.totalBytes());
  SealKvStore store{pool.layout, pool.spans(), table, kSidecar, storage};
  require(store.advance(386) == sealedExpectation(), "SealKV store sealed the wrong number of BF16 pool blocks");
  require(storage == expectedStorage(pool, table, sealedExpectation()),
          "SealKV store read BF16 token-major values from the wrong place");
}

void testAbsentPageWaits() {
  auto pool = FakePool{poolLayout(Format::Int8, false)};
  auto table = shuffledTable();
  std::vector<std::byte> storage(kSidecar.totalBytes());
  SealKvStore store{pool.layout, pool.spans(), table, kSidecar, storage};
  // The first sealed block lives in logical page 4 (context tokens
  // 128..143); while the table has no page there, nothing seals.
  table[4] = kAbsentPage;
  require(store.advance(386) == 0, "SealKV store sealed past an absent page");
  require(store.sealer().sidecar().sealedBlocks() == 0, "SealKV store committed a block with an absent page");
  // The page lands: the same walk seals everything the frame allows.
  table[4] = (4 * 7 + 3) % kPages;
  require(store.advance(386) == sealedExpectation(), "SealKV store did not resume once its page landed");
  require(storage == expectedStorage(pool, table, sealedExpectation()),
          "SealKV store stored bytes the codec does not produce after the late page");
}

void testTableEndWaits() {
  auto pool = FakePool{poolLayout(Format::Int8, false)};
  const auto table = shuffledTable();
  std::vector<std::byte> storage(kSidecar.totalBytes());
  // A table that ends before the last sealed block's page stops the walk
  // there: the first two blocks live in logical page 4, the third in
  // logical page 5, so a table of pages 0..4 seals two and waits on the
  // third.
  const std::span<const uint32_t> shortTable{table.data(), 5};
  SealKvStore store{pool.layout, pool.spans(), shortTable, kSidecar, storage};
  require(store.advance(386) == sealedExpectation() - 1, "SealKV store sealed past the end of its page table");
  require(storage == expectedStorage(pool, table, sealedExpectation() - 1),
          "SealKV store stored bytes the codec does not produce for the truncated table");
}

// A page the pool cannot answer — an Index-form page whose Full extent is
// gone — reads like an absent one: the block stays unstored, and the walk
// resumes once the page answers again.
void testIndexPageWaits() {
  auto pool = FakePool{poolLayout(Format::Int8, false)};
  const auto table = shuffledTable();
  std::vector<std::byte> storage(kSidecar.totalBytes());
  SealKvStore store{pool.layout, pool.spans(), table, kSidecar, storage};
  // Logical page 5 (context tokens 160..175) holds the third block; while
  // it throws, only the first two blocks seal.
  pool.throwingPage = table[5];
  require(store.advance(386) == sealedExpectation() - 1,
          "SealKV store sealed past a page that could not answer");
  require(storage == expectedStorage(pool, table, sealedExpectation() - 1),
          "SealKV store stored bytes the codec does not produce for the waiting block");
  // The page answers again: the walk seals the waiting block, and the
  // sidecar holds every block the frame allows.
  pool.throwingPage = kPages;
  require(store.advance(386) == 1, "SealKV store did not seal the waiting block once the page answered");
  require(store.sealer().sidecar().sealedBlocks() == sealedExpectation(),
          "SealKV store's sidecar does not hold every block after the late page");
  require(storage == expectedStorage(pool, table, sealedExpectation()),
          "SealKV store stored bytes the codec does not produce after the late page");
}

void testValidation() {
  auto pool = FakePool{poolLayout(Format::Int8, false)};
  const auto table = shuffledTable();
  std::vector<std::byte> storage(kSidecar.totalBytes());
  rejects([&] {
    SealKvStorageLayout mismatched{kLayers, 3, kDim, 4, 4, 386};
    std::vector<std::byte> theirs(mismatched.totalBytes());
    (void)SealKvStore{pool.layout, pool.spans(), table, mismatched, theirs};
  },
          "does not match", "SealKV store accepted a sidecar with other heads");
  rejects([&] {
    SealKvStorageLayout tooMany{kLayers + 1, kHeads, kDim, 4, 4, 386};
    std::vector<std::byte> theirs(tooMany.totalBytes());
    (void)SealKvStore{pool.layout, pool.spans(), table, tooMany, theirs};
  },
          "more layers", "SealKV store accepted a sidecar with more layers than the pool");
  rejects([&] {
    Layout invalid;
    (void)SealKvStore{invalid, pool.spans(), table, kSidecar, storage};
  },
          "not valid", "SealKV store accepted an invalid pool layout");
}

} // namespace

int main() {
  testInt8PoolSeals();
  testBfloat16TokenMajorValuesSeal();
  testAbsentPageWaits();
  testTableEndWaits();
  testIndexPageWaits();
  testValidation();
  std::cout << "seal_kv_store_test: PASS\n";
  return 0;
}