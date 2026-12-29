#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "ops/PagedKv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace splash::kv {

// Paged KV in extents, shared Metal buffers that KvPool alone allocates and releases: per page slot a region of every
// page's keys, key scales, values and value scales (abi/KvExtent.h), then per layer one of every page's pooled keys.
class PageStorage final : public ExtentStorage {
public:
  // pageCount is whole extents, extentPages whole alignment units of the layout (Layout::extentPagesFor).
  PageStorage(metal::MetalBackend &backend,
              metal::AllocationAdmission admitAllocation,
              Layout layout,
              uint32_t pageCount,
              uint32_t extentPages);

  PageStorage(const PageStorage &) = delete;
  PageStorage &operator=(const PageStorage &) = delete;

  [[nodiscard]] uint32_t pageCount() const noexcept override {
    return pageCount_;
  }
  [[nodiscard]] uint64_t bytesPerPage(PageForm form = PageForm::Full) const noexcept override {
    return layout_.bytesPerModelPage(form);
  }
  [[nodiscard]] Layout layout() const noexcept { return layout_; }
  [[nodiscard]] uint32_t extentPages() const noexcept override {
    return extentPages_;
  }
  // One page where layers differ in size, so that a page's two layouts cannot overlap its neighbors in an extent.
  [[nodiscard]] uint32_t layerExtentPages() const noexcept { return layout_.mixed() ? 1 : extentPages_; }
  [[nodiscard]] uint64_t extentBytes(PageForm form = PageForm::Full) const noexcept {
    return uint64_t{extentPages_} * layout_.bytesPerModelPage(form);
  }
  // Measured from the buffers; KvPool's record of its extents must match.
  [[nodiscard]] uint64_t actualAllocatedBytes() const noexcept;
  [[nodiscard]] bool isAllocated(uint32_t page) const;
  // Index pages need a layout that can spill (Layout::spillable).
  [[nodiscard]] metal::AllocationResult allocateExtent(uint32_t extent,
                                                       PageForm form = PageForm::Full) override;
  [[nodiscard]] metal::AllocationResult allocateExtent(uint32_t extent, PageForm form,
                                                       const metal::AllocationAdmission &admit);
  // The caller must prove that nothing references a page of the extent; GPU page tables rely on it.
  void releaseExtent(uint32_t extent) override;
  // Copies what both pages hold: only the index between an Index page and a Full one.
  void copyPages(std::span<const PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;
  // By layer, where its K/V region sits in every extent.
  [[nodiscard]] std::span<const SplashKvLayer> layers() const noexcept {
    return layers_;
  }
  // Where a layer's pooled keys sit in every extent's index plane, in bytes.
  [[nodiscard]] uint32_t indexOffset(uint32_t layer) const;
  // Zero without an index.
  [[nodiscard]] uint32_t indexLayerBytes() const noexcept;

  [[nodiscard]] PageForm form(uint32_t page) const;

  // Writes `pages`' entries from index `first` on to a CPU-visible GPU page table and names the extents they reach
  // (metal::MetalBackend::setTableReach); an Index page's entry is SPLASH_KV_PAGE_ABSENT.
  void writeEntries(std::span<const uint32_t> pages, uint32_t first,
                    const metal::MetalBuffer &table) const;
  // The complete reach of a previous write of one table. Its length makes
  // the set reusable only when that whole table is the unchanged prefix:
  // first == entries. Replacing entries must recompute reach, since an
  // extent reached only by the old tail may have been released already.
  struct TableReach final {
    size_t entries = 0;
    std::vector<uint32_t> extents;
  };
  // The same, returning the complete sorted/unique reach for the next
  // write. A cached append walks only the tail; every other write collects
  // reach from all pages, still leaving entries before `first` untouched.
  // The caller supplies the previous write's result for this table, whose
  // entries before `first` are unchanged (ModelBatchItem's contract), or
  // an empty cache when there is none.
  [[nodiscard]] TableReach writeEntries(std::span<const uint32_t> pages, uint32_t first,
                                        const metal::MetalBuffer &table,
                                        const TableReach &reachedBefore) const;
  // The same for an index table (ops::BlockIndex::tables), whose entries
  // reach the pages' block index, every page's whatever its form: the GPU
  // address of its extent's index plane, with the page's index in the low
  // bits (SPLASH_KV_PAGE_INDEX_MASK). std::logic_error also without an index.
  void writeIndexEntries(std::span<const uint32_t> pages, uint32_t first,
                         const metal::MetalBuffer &table) const;
  [[nodiscard]] TableReach writeIndexEntries(std::span<const uint32_t> pages, uint32_t first,
                                             const metal::MetalBuffer &table,
                                             const TableReach &reachedBefore) const;
  // The page's memory as the host reaches it, and the only code that names
  // it: the bytes of each tensor in each slot the page's form holds, slot
  // by slot as keys, key scales, values and value scales, where
  // splash_kv_offset places them for the kernels, then each layer's pooled
  // keys (indexOffset): an Index page's its pooled keys alone. BF16 pages
  // have no scale bytes. Throws std::logic_error for a page whose extent is
  // not allocated.
  [[nodiscard]] std::vector<std::span<std::byte>> spans(uint32_t page) const;
  // A block's memory, base page first, in the order of its tier slot (kv::SlotFormat). A tier's reader calls it beside
  // the engine thread, under records_; with `part`, it accesses no page of the other component.
  [[nodiscard]] std::vector<std::span<std::byte>> blockSpans(
      std::span<const uint32_t> pages, std::optional<Component> part = std::nullopt) const;
  // By SPLASH_KV_KEYS to SPLASH_KV_VALUE_SCALES; a BF16 layer's scales are empty.
  [[nodiscard]] std::array<std::span<std::byte>, 4> layerSpans(uint32_t page, uint32_t layer) const;
  [[nodiscard]] std::vector<std::span<std::byte>> indexSpans(uint32_t page) const;

private:
  struct Extent final {
    // Empty while the extent is not allocated.
    metal::MetalBuffer buffer;
    // The buffer's GPU address, zero while it is not allocated.
    uint64_t address = 0;
    PageForm form = PageForm::Full;
  };

  [[nodiscard]] size_t extentIndex(uint32_t page) const;
  [[nodiscard]] const Extent &allocatedExtent(uint32_t page) const;
  [[nodiscard]] uint64_t indexPlaneOffset(PageForm form) const noexcept {
    return uint64_t{extentPages_} * layout_.regions(form) * layout_.bytesPerLayerPage();
  }
  // The page's first `regions` slots, then its index.
  [[nodiscard]] std::vector<std::span<std::byte>> spans(uint32_t page, uint32_t regions) const;
  [[nodiscard]] std::array<std::span<std::byte>, 4> slotSpans(uint32_t page, uint32_t slot, Layout layout) const;
  template <class Entry>
  [[nodiscard]] TableReach writeTable(std::span<const uint32_t> pages, uint32_t first,
                                      const metal::MetalBuffer &table, Entry entry,
                                      const TableReach &reachedBefore) const;

  metal::MetalBackend &backend_;
  metal::AllocationAdmission admitAllocation_;
  Layout layout_;
  uint32_t pageCount_ = 0;
  uint32_t extentPages_ = 0;
  std::vector<SplashKvLayer> layers_;
  // The layer of each region, in region order (Layout::region).
  std::vector<uint32_t> regionLayers_;
  std::vector<Extent> extents_;
  // Guards extents_ against a tier's reader, whose block's base page may be released while it finds the spans.
  mutable std::mutex records_;
};

} // namespace splash::kv
