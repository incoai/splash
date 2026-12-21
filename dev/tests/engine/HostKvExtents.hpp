#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::test {

// The extents of a KV pool in CPU-visible memory, for the kernel tests and
// benchmarks that fill and read pages on the host. Page p sits in extent
// p / extentPages at index p % extentPages, every layer's region where
// splash_kv_offset places the layer's slot (kv::Layout::slot), on the page
// of its block that holds it (kv::Layout::blockPage), and the index plane
// after them, as in production extents (kv::PageStorage); an extent of Index
// pages holds only the index plane. Kernels reach a page
// only through its entries, in a GPU table that names the extents' memory
// (reachThrough), as kv::PageStorage's tables do. The constructors size each extent exactly, so
// an access past one fails under shader validation; contiguous() extents
// lie extentStride() apart in one region, and an access past one runs into
// its neighbour unchecked.
class HostKvExtents final {
public:
  struct Extent final {
    std::byte *contents = nullptr;
    uint64_t gpuAddress = 0;
    kv::PageForm form = kv::PageForm::Full;
  };

  [[nodiscard]] static uint64_t extentBytes(kv::Layout layout, uint32_t extentPages,
                                            kv::PageForm form = kv::PageForm::Full) noexcept {
    return uint64_t{extentPages} * layout.bytesPerModelPage(form);
  }
  // The distance between extents laid out one after another in a buffer:
  // every extent starts 16 KiB-aligned, as page entries need.
  [[nodiscard]] static uint64_t extentStride(kv::Layout layout,
                                             uint32_t extentPages) noexcept {
    constexpr uint64_t alignment = uint64_t{SPLASH_KV_PAGE_INDEX_MASK} + 1;
    return (extentBytes(layout, extentPages) + alignment - 1) / alignment * alignment;
  }

  // Extents of a test pool of at least `pages` pages: three or more, of a
  // page count that is not a power of two, so that a page table crosses
  // extents and an index computed with a shift or a mask would fail.
  struct Geometry final {
    uint32_t extentPages = 0;
    uint32_t extents = 0;
  };
  [[nodiscard]] static Geometry spread(uint32_t pages) noexcept {
    uint32_t extentPages = std::clamp((pages + 2) / 3, 3U, SPLASH_KV_PAGE_INDEX_MASK);
    if (std::has_single_bit(extentPages)) ++extentPages;
    return {extentPages, std::max(3U, (pages + extentPages - 1) / extentPages)};
  }
  // Extents of a pool of at least `pages` pages for measurements: whole
  // alignment units, so that every region starts 64 KiB-aligned as in
  // production, and as few extents as the page index allows.
  [[nodiscard]] static Geometry aligned(kv::Layout layout, uint32_t pages) noexcept {
    const uint32_t unit = layout.extentAlignmentPages();
    const uint32_t largest = SPLASH_KV_PAGE_INDEX_MASK / unit * unit;
    const uint32_t extentPages = std::min(largest, (pages + unit - 1) / unit * unit);
    return {extentPages, (pages + extentPages - 1) / extentPages};
  }

  // Shared buffers of the backend, zero-filled and addressed
  // (metal::BufferReach) as the pool's extents. `extents` Full extents, or an
  // extent of each form of `forms`.
  HostKvExtents(metal::MetalBackend &backend, kv::Layout layout,
                uint32_t extentPages, uint32_t extents)
      : HostKvExtents(backend, layout, extentPages, std::vector(extents, kv::PageForm::Full)) {}
  HostKvExtents(metal::MetalBackend &backend, kv::Layout layout,
                uint32_t extentPages, std::span<const kv::PageForm> forms)
      : layout_(layout), extentPages_(extentPages), backend_(&backend) {
    for (const kv::PageForm form : forms) {
      metal::MetalBuffer buffer = backend.allocateBuffer(
          extentBytes(layout, extentPages, form), metal::BufferStorage::Shared,
          "host-kv-extent", metal::BufferReach::Addressed);
      auto *contents = static_cast<std::byte *>(buffer.contents());
      std::fill_n(contents, buffer.sizeBytes(), std::byte{0});
      extents_.push_back({contents, buffer.gpuAddress(), form});
      buffers_.push_back(std::move(buffer));
    }
    validate();
  }

  // Extents the caller allocated, sized by extentBytes(), which it makes
  // resident for its own commands: only the host writes tables of them.
  HostKvExtents(kv::Layout layout, uint32_t extentPages,
                std::vector<Extent> extents)
      : layout_(layout), extentPages_(extentPages), extents_(std::move(extents)) {
    validate();
  }

  // `extents` extents one after another from the start of `base`, an
  // Addressed buffer of the backend's, extentStride() bytes each.
  [[nodiscard]] static HostKvExtents contiguous(metal::MetalBackend &backend, kv::Layout layout,
                                                uint32_t extentPages, uint32_t extents,
                                                const metal::MetalBuffer &base) {
    const uint64_t stride = extentStride(layout, extentPages);
    auto *contents = static_cast<std::byte *>(base.contents());
    std::vector<Extent> placed;
    for (uint32_t index = 0; index < extents; ++index)
      placed.push_back({contents + index * stride, base.gpuAddress() + index * stride});
    HostKvExtents result(layout, extentPages, std::move(placed));
    result.backend_ = &backend;
    result.buffers_.push_back(base);
    return result;
  }

  [[nodiscard]] uint32_t extentPages() const noexcept { return extentPages_; }
  [[nodiscard]] uint32_t extentCount() const noexcept {
    return static_cast<uint32_t>(extents_.size());
  }
  [[nodiscard]] uint32_t pageCount() const noexcept {
    return extentPages_ * extentCount();
  }
  // Every byte of one extent.
  [[nodiscard]] std::span<std::byte> bytes(uint32_t index) const {
    const Extent &extent = extents_.at(index);
    return {extent.contents, extentBytes(layout_, extentPages_, extent.form)};
  }
  [[nodiscard]] SplashKvLayer layer(uint32_t index) const {
    if (index >= layout_.attentionLayers)
      throw std::out_of_range("host KV layer is outside the layout");
    return splash_kv_layer(extentPages_, keyBytes(), valueBytes(), scaleBytes(), layout_.slot(index));
  }
  // Writes the entries of `pages` to the start of a CPU-visible table, as
  // kv::PageStorage::writeEntries: SPLASH_KV_PAGE_ABSENT for an Index page.
  void writeTable(std::span<const uint32_t> pages, void *table) const {
    auto *entries = static_cast<SplashKvPage *>(table);
    for (size_t index = 0; index < pages.size(); ++index) {
      const Extent &placed = extent(pages[index]);
      entries[index] = placed.form == kv::PageForm::Index
                           ? SPLASH_KV_PAGE_ABSENT
                           : splash_kv_page_entry(placed.gpuAddress, pages[index] % extentPages_);
    }
  }
  // Names the extents' memory as what a GPU table of their entries reaches
  // (metal::MetalBackend::setTableReach), as kv::PageStorage does for each
  // table it writes. std::logic_error for extents the caller allocated.
  void reachThrough(const metal::MetalBuffer &table) const {
    if (!backend_)
      throw std::logic_error("host KV extents the caller allocated reach no GPU table of theirs");
    backend_->setTableReach(table, buffers_);
  }
  // Writes a GPU table, a Shared buffer, and names what it reaches.
  void writeTable(std::span<const uint32_t> pages, const metal::MetalBuffer &table) const {
    writeTable(pages, table.contents());
    reachThrough(table);
  }
  // The same for an index table (kv::PageStorage::writeIndexEntries): the
  // entries that reach the pages' block index, in their extent's index
  // plane. std::logic_error without an index, and for a Full extent whose
  // plane leaves no room for the page index, which only extents of whole
  // alignment units (aligned()) rule out.
  void writeIndexTable(std::span<const uint32_t> pages, void *table) const {
    if (!layout_.indexDimension)
      throw std::logic_error("host KV pages of a layout without an index have no index entries");
    auto *entries = static_cast<SplashKvPage *>(table);
    for (size_t index = 0; index < pages.size(); ++index) {
      const Extent &placed = extent(pages[index]);
      const uint64_t plane = placed.gpuAddress + indexPlaneOffset(placed.form);
      if (plane & SPLASH_KV_PAGE_INDEX_MASK)
        throw std::logic_error("host KV index plane leaves no room for the page index");
      entries[index] = splash_kv_page_entry(plane, pages[index] % extentPages_);
    }
  }
  // Where a layer's block index sits in every extent's index plane, as
  // kv::PageStorage::indexOffset places it.
  [[nodiscard]] uint64_t indexOffset(uint32_t layer) const {
    if (!layout_.indexDimension || layer >= layout_.attentionLayers)
      throw std::out_of_range("host KV layer has no index region");
    return uint64_t{extentPages_} * layer * layout_.indexBytesPerLayerPage();
  }
  // A page's bytes as kv::PageStorage::layerSpans and indexSpans give them:
  // one layer's tensors, by SPLASH_KV_KEYS to SPLASH_KV_VALUE_SCALES (empty
  // scales for BF16), and each layer's block index.
  [[nodiscard]] std::array<std::span<std::byte>, 4> layerSpans(uint32_t page, uint32_t layer) const {
    if (layer >= layout_.attentionLayers)
      throw std::out_of_range("host KV layer is outside the layout");
    std::array<std::span<std::byte>, 4> result;
    for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor)
      result[tensor] = {slab<std::byte>(layer, tensor, page), splash_kv_page_bytes(keyBytes(), valueBytes(), scaleBytes(), tensor)};
    return result;
  }
  [[nodiscard]] std::vector<std::span<std::byte>> indexSpans(uint32_t page) const {
    std::vector<std::span<std::byte>> result;
    const Extent &placed = extent(page);
    const uint64_t bytes = layout_.indexBytesPerLayerPage();
    for (uint32_t layer = 0; layout_.indexDimension && layer < layout_.attentionLayers; ++layer)
      result.emplace_back(placed.contents + indexPlaneOffset(placed.form) + indexOffset(layer) +
                              page % extentPages_ * bytes,
                          bytes);
    return result;
  }
  // Where one value of a KV head sits in a page's slab of values, in the
  // layout's value order (kv::Layout::valuesTokenMajor).
  [[nodiscard]] uint64_t valueElement(uint32_t head, uint32_t token, uint32_t dimension) const noexcept {
    return layout_.valuesTokenMajor ? splash_kv_key_element(head, token, dimension, layout_.headDimension)
                                    : splash_kv_value_element(head, token, dimension, layout_.headDimension);
  }
  // The host address of one tensor of one page in one layer, on a page that
  // holds K/V: the layer's slot there.
  template <typename T>
  [[nodiscard]] T *slab(uint32_t layer, uint32_t tensor, uint32_t page) const {
    const Extent &placed = extent(page);
    if (placed.form == kv::PageForm::Index)
      throw std::logic_error("host KV page holds only its index");
    return reinterpret_cast<T *>(placed.contents + offset(layer, tensor, page % extentPages_));
  }
  // A KV head's token's row of a page's keys, token-major values or scales in
  // one layer, as T: the format's bytes a (KV head, token) (kv::Layout::
  // dataBytesPerTokenHead, valueBytesPerTokenHead, scaleBytesPerTokenHead),
  // where the kernels' SplashKvAddressing places them. A grouped plane's
  // token holds its parts apart (kv::Layout::tokenParts), and no one row.
  template <typename T>
  [[nodiscard]] T *row(uint32_t layer, uint32_t tensor, uint32_t page, uint32_t head, uint32_t token) const {
    if (tensor == SPLASH_KV_VALUES && !layout_.valuesTokenMajor)
      throw std::logic_error("dimension-major values hold no token's row");
    if (!(tensor % 2) && layout_.tokenParts(tensor == SPLASH_KV_VALUES)[1])
      throw std::logic_error("a grouped plane's token holds no one row");
    const uint64_t width = tensor % 2 ? layout_.scaleBytesPerTokenHead() : layout_.dataBytesPerTokenHead();
    return reinterpret_cast<T *>(slab<std::byte>(layer, tensor, page) +
                                 (uint64_t{head} * kv::kPageTokens + token) * width);
  }
  // Every byte a KV head's token holds of a tensor of a page in one layer, in
  // order: its row (row()), or of dimension-major values each dimension's
  // element; none of a format's scales it has none of. A grouped plane's
  // token holds bytes of each of its parts (kv::Layout::tokenParts), which a
  // head's slab holds one after another, [token][byte] or, of
  // dimension-major values, [byte][token].
  [[nodiscard]] std::vector<std::byte *> tokenBytes(uint32_t layer, uint32_t tensor, uint32_t page, uint32_t head,
                                                    uint32_t token) const {
    std::vector<std::byte *> bytes;
    if (const std::array<uint64_t, 2> parts = layout_.tokenParts(tensor == SPLASH_KV_VALUES);
        !(tensor % 2) && parts[1]) {
      const bool tokenMajor = tensor == SPLASH_KV_KEYS || layout_.valuesTokenMajor;
      std::byte *first = slab<std::byte>(layer, tensor, page);
      uint64_t offset = head * (parts[0] + parts[1]) * kv::kPageTokens;
      for (const uint64_t part : parts) {
        for (uint64_t byte = 0; byte < part; ++byte)
          bytes.push_back(first + offset + (tokenMajor ? token * part + byte : byte * kv::kPageTokens + token));
        offset += part * kv::kPageTokens;
      }
      return bytes;
    }
    if (tensor == SPLASH_KV_VALUES && !layout_.valuesTokenMajor) {
      // A dimension-major plane transposes whole bytes (pairs of dimensions for Q4).
      const uint32_t width = layout_.dataBytesPerTokenHead();
      const uint32_t element = std::max(1U, width / layout_.headDimension), columns = width / element;
      std::byte *values = slab<std::byte>(layer, tensor, page);
      for (uint32_t column = 0; column < columns; ++column)
        for (uint32_t byte = 0; byte < element; ++byte)
          bytes.push_back(values + splash_kv_value_element(head, token, column, columns) * element + byte);
      return bytes;
    }
    const uint64_t width = tensor % 2 ? layout_.scaleBytesPerTokenHead() : layout_.dataBytesPerTokenHead();
    std::byte *first = width ? row<std::byte>(layer, tensor, page, head, token) : nullptr;
    for (uint64_t byte = 0; byte < width; ++byte) bytes.push_back(first + byte);
    return bytes;
  }
  // `count` distinct pages of a pool for a request's table: the first and
  // last page of every extent, then the others, each group shuffled.
  [[nodiscard]] static std::vector<uint32_t>
  mixedPages(Geometry geometry, uint32_t count, uint32_t seed) {
    std::vector<uint32_t> boundaries, interior;
    for (uint32_t page = 0; page < geometry.extentPages * geometry.extents; ++page) {
      const uint32_t index = page % geometry.extentPages;
      (index == 0 || index + 1 == geometry.extentPages ? boundaries : interior)
          .push_back(page);
    }
    std::mt19937 random(seed);
    std::shuffle(boundaries.begin(), boundaries.end(), random);
    std::shuffle(interior.begin(), interior.end(), random);
    boundaries.insert(boundaries.end(), interior.begin(), interior.end());
    if (count > boundaries.size())
      throw std::out_of_range("host KV pool holds fewer pages than requested");
    boundaries.resize(count);
    return boundaries;
  }

private:
  void validate() const {
    if (!layout_.valid() || !extentPages_ || extentPages_ > SPLASH_KV_PAGE_INDEX_MASK ||
        extents_.empty())
      throw std::invalid_argument("invalid host KV extent geometry");
    for (const Extent &extent : extents_) {
      if (!extent.contents || !extent.gpuAddress ||
          extent.gpuAddress & SPLASH_KV_PAGE_INDEX_MASK)
        throw std::invalid_argument("host KV extent is not visible or not 16 KiB-aligned");
      if (extent.form == kv::PageForm::Index && !layout_.spillable())
        throw std::invalid_argument("host KV pages of a layout that cannot spill are all Full");
    }
  }
  [[nodiscard]] const Extent &extent(uint32_t page) const {
    if (page >= pageCount())
      throw std::out_of_range("host KV page is outside the extents");
    return extents_[page / extentPages_];
  }
  // Where an extent's index plane starts: after the regions its form holds.
  [[nodiscard]] uint64_t indexPlaneOffset(kv::PageForm form) const noexcept {
    return uint64_t{extentPages_} * layout_.regions(form) * layout_.bytesPerLayerPage();
  }
  [[nodiscard]] uint32_t keyBytes() const noexcept { return keyBytes_; }
  [[nodiscard]] uint32_t valueBytes() const noexcept { return valueBytes_; }
  [[nodiscard]] uint32_t scaleBytes() const noexcept { return scaleBytes_; }
  [[nodiscard]] uint64_t offset(uint32_t layer, uint32_t tensor, uint32_t index) const {
    return splash_kv_offset(extentPages_, keyBytes(), valueBytes(), scaleBytes(), layout_.slot(layer), tensor, index);
  }

  kv::Layout layout_;
  // The layout's bytes a layer's page, which every slab a reference reads
  // element by element places.
  uint32_t keyBytes_ = static_cast<uint32_t>(layout_.dataBytesPerLayerPage());
  uint32_t valueBytes_ = static_cast<uint32_t>(layout_.valueBytesPerLayerPage());
  uint32_t scaleBytes_ = static_cast<uint32_t>(layout_.scaleBytesPerLayerPage());
  uint32_t extentPages_ = 0;
  // The backend of the extents' memory, and the buffers that hold it: null
  // and none for extents the caller allocated.
  metal::MetalBackend *backend_ = nullptr;
  std::vector<Extent> extents_;
  std::vector<metal::MetalBuffer> buffers_;
};

} // namespace splash::test
