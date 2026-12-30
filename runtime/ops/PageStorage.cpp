#include "ops/PageStorage.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::kv {

PageStorage::PageStorage(metal::MetalBackend &backend,
    metal::AllocationAdmission admitAllocation, Layout layout,
    uint32_t pageCount, uint32_t extentPages)
    : backend_(backend), admitAllocation_(std::move(admitAllocation)),
      layout_(layout), pageCount_(pageCount), extentPages_(extentPages) {
    if (!admitAllocation_) {
        throw std::invalid_argument(
            "KV page storage requires allocation admission");
    }
    if (!layout_.valid()) {
        throw std::invalid_argument("KV page storage layout is invalid");
    }
    // SplashKvLayer places a layer's region with a 32-bit offset, so an extent stays below 4 GiB.
    if (!extentPages_ || extentPages_ % layout_.extentAlignmentPages() ||
        extentPages_ > SPLASH_KV_PAGE_INDEX_MASK ||
        extentBytes() > std::numeric_limits<uint32_t>::max() ||
        extentBytes() > backend_.capabilities().maxBufferLengthBytes) {
        throw std::invalid_argument("KV extent geometry is invalid");
    }
    if (!pageCount_ || pageCount_ % extentPages_) {
        throw std::invalid_argument(
            "KV page pool is not a whole number of extents");
    }
    // splash_kv_offset places an extent's slot regions one after another.
    regionLayers_.resize(layout_.attentionLayers);
    for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer) {
        const Layout physical = layout_.forLayer(layer);
        layers_.push_back(splash_kv_layer(layerExtentPages(), static_cast<uint32_t>(physical.dataBytesPerLayerPage()),
                                          static_cast<uint32_t>(physical.scaleBytesPerLayerPage()), layout_.slot(layer)));
        regionLayers_[layout_.region(layer)] = layer;
    }
    extents_.resize(pageCount_ / extentPages_);
}

size_t PageStorage::extentIndex(uint32_t page) const {
    if (page >= pageCount_) throw std::out_of_range("invalid KV page id");
    return page / extentPages_;
}

const PageStorage::Extent &PageStorage::allocatedExtent(uint32_t page) const {
    const Extent &extent = extents_[extentIndex(page)];
    if (!extent.address) {
        throw std::logic_error("KV page " + std::to_string(page) +
                               " is in an extent that is not allocated");
    }
    return extent;
}

uint64_t PageStorage::actualAllocatedBytes() const noexcept {
    uint64_t bytes = 0;
    for (const Extent &extent : extents_)
        bytes += extent.buffer.sizeBytes();
    return bytes;
}

bool PageStorage::isAllocated(uint32_t page) const {
    return static_cast<bool>(extents_[extentIndex(page)].buffer);
}

metal::AllocationResult PageStorage::allocateExtent(uint32_t extent, PageForm form) {
    return allocateExtent(extent, form, admitAllocation_);
}

metal::AllocationResult PageStorage::allocateExtent(uint32_t extent, PageForm form,
                                                    const metal::AllocationAdmission &admit) {
    Extent &record = extents_.at(extent);
    if (record.buffer) {
        throw std::logic_error(
            "KV extent " + std::to_string(extent) + " is already allocated");
    }
    if (form == PageForm::Index && !layout_.spillable()) {
        throw std::invalid_argument(
            "KV pages of a layout that cannot spill are all Full");
    }
    const uint64_t bytes = extentBytes(form);
    const std::string label = form == PageForm::Full ? "kv-extent-" : "kv-index-extent-";
    return admit(bytes, [&] {
        metal::MetalBuffer allocated = backend_.allocateBuffer(
            bytes, metal::BufferStorage::Shared,
            label + std::to_string(extent * extentPages_), metal::BufferReach::Addressed);
        if (allocated.gpuAddress() & SPLASH_KV_PAGE_INDEX_MASK) {
            throw std::logic_error(
                "KV extent address leaves no room for the page index");
        }
        const uint64_t address = allocated.gpuAddress();
        const std::lock_guard lock(records_);
        record = {std::move(allocated), address, form};
    });
}

void PageStorage::releaseExtent(uint32_t extent) {
    Extent &record = extents_.at(extent);
    if (!record.buffer) {
        throw std::logic_error(
            "KV extent " + std::to_string(extent) + " is not allocated");
    }
    if (backend_.commandInFlight()) {
        throw std::logic_error(
            "cannot release a KV extent while a command is in flight");
    }
    // Freed after the lock is let go.
    Extent released;
    {
        const std::lock_guard lock(records_);
        released = std::exchange(record, {});
    }
}

void PageStorage::copyPages(std::span<const PageCopy> copies) {
    if (backend_.commandInFlight()) {
        throw std::logic_error(
            "cannot copy KV pages while a command is in flight");
    }
    for (const PageCopy &copy : copies) {
        if (!isAllocated(copy.from) || !isAllocated(copy.to)) {
            throw std::logic_error(
                "cannot copy a KV page of an extent that is not allocated");
        }
    }
    for (const PageCopy &copy : copies) {
        const uint32_t regions = std::min(layout_.regions(form(copy.from)),
                                          layout_.regions(form(copy.to)));
        const auto source = spans(copy.from, regions);
        const auto destination = spans(copy.to, regions);
        for (size_t tensor = 0; tensor < source.size(); ++tensor) {
            std::memcpy(destination[tensor].data(), source[tensor].data(),
                        source[tensor].size());
        }
    }
}

void PageStorage::clearPages(std::span<const uint32_t> pages) {
    for (const uint32_t page : pages) {
        if (!isAllocated(page)) {
            throw std::logic_error(
                "cannot clear a KV page of an extent that is not allocated");
        }
    }
    for (const uint32_t page : pages) {
        for (const std::span<std::byte> tensor : spans(page))
            std::memset(tensor.data(), 0, tensor.size());
    }
}

uint32_t PageStorage::indexOffset(uint32_t layer) const {
    if (!layout_.indexDimension || layer >= layout_.attentionLayers)
        throw std::out_of_range("KV layer has no index region");
    return layer * indexLayerBytes();
}

uint32_t PageStorage::indexLayerBytes() const noexcept {
    return static_cast<uint32_t>(uint64_t{extentPages_} * layout_.indexBytesPerLayerPage());
}

PageForm PageStorage::form(uint32_t page) const { return allocatedExtent(page).form; }

template <class Entry>
void PageStorage::writeTable(std::span<const uint32_t> pages, uint32_t first,
                             const metal::MetalBuffer &table, Entry entry) const {
    auto *entries = static_cast<SplashKvPage *>(table.contents());
    if (!entries || table.sizeBytes() / sizeof(SplashKvPage) < pages.size()) {
        throw std::logic_error(
            "KV page table is not CPU-visible or too small for its entries");
    }
    if (first > pages.size()) {
        throw std::invalid_argument(
            "KV page table entries start past the end of its pages");
    }
    // The extents of the kept entries as well as the written ones; an absent entry reaches none.
    std::vector<uint32_t> reachedExtents;
    for (size_t index = 0; index < pages.size(); ++index) {
        const uint32_t page = pages[index];
        if (page == kAbsentPage) {
            if (index >= first) entries[index] = SPLASH_KV_PAGE_ABSENT;
            continue;
        }
        const Extent &extent = allocatedExtent(page);
        if (index >= first) entries[index] = entry(extent, page % extentPages_);
        if (entries[index] == SPLASH_KV_PAGE_ABSENT) continue;
        if (reachedExtents.empty() || reachedExtents.back() != page / extentPages_)
            reachedExtents.push_back(page / extentPages_);
    }
    std::ranges::sort(reachedExtents);
    const auto [last, end] = std::ranges::unique(reachedExtents);
    reachedExtents.erase(last, end);
    std::vector<metal::MetalBuffer> reached;
    reached.reserve(reachedExtents.size());
    for (const uint32_t extent : reachedExtents) reached.push_back(extents_[extent].buffer);
    backend_.setTableReach(table, reached);
}

void PageStorage::writeEntries(std::span<const uint32_t> pages,
                               uint32_t first,
                               const metal::MetalBuffer &table) const {
    writeTable(pages, first, table, [this](const Extent &extent, uint32_t index) {
        if (layout_.mixed()) return extent.address + index * layout_.bytesPerModelPage();
        return extent.form == PageForm::Index ? SPLASH_KV_PAGE_ABSENT
                                              : splash_kv_page_entry(extent.address, index);
    });
}

void PageStorage::writeIndexEntries(std::span<const uint32_t> pages,
                                    uint32_t first,
                                    const metal::MetalBuffer &table) const {
    if (!layout_.indexDimension)
        throw std::logic_error("KV pages of a layout without an index have no index entries");
    writeTable(pages, first, table, [this](const Extent &extent, uint32_t index) {
        return splash_kv_page_entry(extent.address + indexPlaneOffset(extent.form), index);
    });
}

std::vector<uint32_t> PageStorage::tablePages(const metal::MetalBuffer &table, uint32_t count) const {
    const auto *entries = static_cast<const SplashKvPage *>(table.contents());
    if (!entries || table.sizeBytes() / sizeof(SplashKvPage) < count)
        throw std::logic_error("KV page table is not CPU-visible or too small for its entries");
    std::vector<uint32_t> pages;
    pages.reserve(count);
    const uint64_t step = layout_.mixed() ? layout_.bytesPerModelPage() : 1;
    // Return pages for the first `count` table entries written by `writeEntries()`. Throws std::logic_error if an entry
    // is outside an allocated Full extent.
    size_t extent = 0;
    const auto within = [&](SplashKvPage entry) {
        const Extent &record = extents_[extent];
        return record.buffer && record.form == PageForm::Full && entry >= record.address &&
               entry - record.address < extentPages_ * step && (entry - record.address) % step == 0;
    };
    for (uint32_t index = 0; index < count; ++index) {
        const SplashKvPage entry = entries[index];
        for (size_t tried = 0; !within(entry); ++tried, extent = (extent + 1) % extents_.size())
            if (tried == extents_.size()) throw std::logic_error("a KV page table entry reaches no page");
        pages.push_back(static_cast<uint32_t>(extent * extentPages_ + (entry - extents_[extent].address) / step));
    }
    return pages;
}

std::vector<std::span<std::byte>> PageStorage::spans(uint32_t page) const {
    return spans(page, layout_.regions(form(page)));
}

std::vector<std::span<std::byte>> PageStorage::spans(uint32_t page, uint32_t regions) const {
    std::vector<std::span<std::byte>> result;
    result.reserve(size_t{regions} * (layout_.scaleBytesPerLayerPage() ? 4 : 2) +
                   (layout_.indexDimension ? layout_.attentionLayers : 0));
    for (uint32_t slot = 0; slot < regions; ++slot) {
        for (const std::span<std::byte> tensor : slotSpans(page, slot, layout_)) {
            if (!tensor.empty()) result.push_back(tensor);
        }
    }
    const std::vector<std::span<std::byte>> index = indexSpans(page);
    result.insert(result.end(), index.begin(), index.end());
    return result;
}

std::vector<std::span<std::byte>> PageStorage::blockSpans(std::span<const uint32_t> pages,
                                                         std::optional<Component> part) const {
    if (pages.size() != layout_.blockPages() && pages.size() != 1)
        throw std::invalid_argument("a KV block has " + std::to_string(layout_.blockPages()) +
                                    " pages, or its base page alone");
    std::vector<std::span<std::byte>> result;
    result.reserve(size_t{layout_.attentionLayers} * (layout_.scaleBytesPerLayerPage() ? 4 : 2) +
                   (layout_.indexDimension ? layout_.attentionLayers : 0));
    const std::lock_guard lock(records_);
    for (const uint32_t layer : regionLayers_) {
        const uint32_t at = layout_.blockPage(layer);
        if (at >= pages.size() || (part && *part != (at ? Component::Window : Component::Base))) continue;
        for (const std::span<std::byte> tensor : layerSpans(pages[at], layer)) {
            if (!tensor.empty()) result.push_back(tensor);
        }
    }
    if (part == Component::Window) return result;
    const std::vector<std::span<std::byte>> index = indexSpans(pages.front());
    result.insert(result.end(), index.begin(), index.end());
    return result;
}

std::array<std::span<std::byte>, 4> PageStorage::layerSpans(uint32_t page, uint32_t layer) const {
    if (layer >= layout_.attentionLayers)
        throw std::out_of_range("KV layer is outside the layout");
    return slotSpans(page, layout_.slot(layer), layout_.forLayer(layer));
}

std::array<std::span<std::byte>, 4> PageStorage::slotSpans(uint32_t page, uint32_t slot, Layout layout) const {
    const Extent &extent = allocatedExtent(page);
    if (extent.form == PageForm::Index)
        throw std::logic_error("KV page " + std::to_string(page) + " holds only its index");
    auto *contents = static_cast<std::byte *>(extent.buffer.contents());
    const auto data = static_cast<uint32_t>(layout.dataBytesPerLayerPage());
    const auto scale = static_cast<uint32_t>(layout.scaleBytesPerLayerPage());
    uint32_t index = page % extentPages_;
    if (layout_.mixed()) {
        contents += index * layout_.bytesPerModelPage();
        index = 0;
    }
    std::array<std::span<std::byte>, 4> result;
    for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
        result[tensor] = {contents + splash_kv_offset(layerExtentPages(), data, scale, slot, tensor, index),
                          splash_kv_page_bytes(data, scale, tensor)};
    }
    return result;
}

std::vector<std::span<std::byte>> PageStorage::indexSpans(uint32_t page) const {
    const Extent &extent = allocatedExtent(page);
    std::vector<std::span<std::byte>> result;
    if (!layout_.indexDimension) return result;
    std::byte *plane = static_cast<std::byte *>(extent.buffer.contents()) + indexPlaneOffset(extent.form);
    const uint64_t bytes = layout_.indexBytesPerLayerPage();
    const uint32_t index = page % extentPages_;
    result.reserve(layout_.attentionLayers);
    for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer)
        result.emplace_back(plane + indexOffset(layer) + index * bytes, bytes);
    return result;
}

}  // namespace splash::kv
