#pragma once

#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace splash::engine {

// The allocated extents of one page form, or of both.
struct KvPoolFormSnapshot {
  // Requests hold the active pages, the cache the prefix ones.
  uint32_t pagesAllocated = 0;
  uint32_t pagesFree = 0;
  uint32_t pagesActive = 0;
  uint32_t pagesPrefix = 0;
  uint64_t allocatedBytes = 0;
  // Of extents none of whose pages is held.
  uint64_t reclaimableBytes = 0;
  // Extents that hold a page a request holds.
  uint32_t extentsActive = 0;
  uint64_t activeBytes = 0;
};

struct KvPoolSnapshot : KvPoolFormSnapshot {
  // Includes the runway allocated at construction.
  uint64_t extentAllocations = 0;
  uint64_t extentReleases = 0;
  double extentAllocateMaxMilliseconds = 0.0;
  double extentReleaseMaxMilliseconds = 0.0;
  uint64_t extentCompactions = 0;
  uint64_t pagesMoved = 0;
  // Index pages alone, included in the counts above.
  KvPoolFormSnapshot index{};
};

struct KvPageMoves final {
  // Sorted by moved page.
  std::vector<kv::PageCopy> moved;

  [[nodiscard]] bool empty() const noexcept { return moved.empty(); }
  [[nodiscard]] uint32_t follow(uint32_t page) const noexcept {
    const auto found = std::ranges::lower_bound(moved, page, {}, &kv::PageCopy::from);
    return found != moved.end() && found->from == page ? found->to : page;
  }
};

struct KvPageAcquisition {
  std::vector<uint32_t> pages;
  metal::AllocationFailure failure = metal::AllocationFailure::None;

  [[nodiscard]] bool granted() const noexcept {
    return failure == metal::AllocationFailure::None;
  }
};

struct KvPageMoveResult final {
  KvPageMoves moves;
  metal::AllocationFailure failure = metal::AllocationFailure::None;

  [[nodiscard]] bool granted() const noexcept {
    return failure == metal::AllocationFailure::None;
  }
};

// An extent holds pages of one kv::PageForm for its life; free pages come first from extents requests reach.
class KvPool final {
public:
  // Allocates the Full extents of pages [0, runwayPages); throws metal::MetalAllocationError when refused.
  KvPool(kv::ExtentStorage &storage, uint32_t runwayPages);

  // Holds the runway, or pages [0, pages), against use and release; rethrows, holding none, when refused.
  class RunwayHold final {
  public:
    explicit RunwayHold(KvPool &pool, std::optional<uint32_t> pages = std::nullopt);
    ~RunwayHold();
    RunwayHold(const RunwayHold &) = delete;
    RunwayHold &operator=(const RunwayHold &) = delete;

  private:
    KvPool &pool_;
    uint32_t pages_;
  };

  // Each page comes with the requester's reference; `held` free pages of the form stay free.
  [[nodiscard]] KvPageAcquisition acquirePages(uint32_t count, kv::PageForm form = kv::PageForm::Full,
                                               uint32_t held = 0);
  void retainPage(uint32_t page, bool prefixOwner);
  void releasePage(uint32_t page, bool prefixOwner);
  // Rows the requester never writes then read zero; std::logic_error for a page anyone else holds.
  void clearPage(uint32_t page);

  [[nodiscard]] uint32_t pageCount() const noexcept;
  [[nodiscard]] uint64_t bytesPerPage(kv::PageForm form = kv::PageForm::Full) const noexcept;
  [[nodiscard]] uint32_t extentPages() const noexcept { return extentPages_; }
  [[nodiscard]] uint32_t runwayPages() const noexcept { return runwayPages_; }
  [[nodiscard]] uint32_t freePageCount(kv::PageForm form = kv::PageForm::Full) const noexcept;
  // std::logic_error for a page of an unallocated extent.
  [[nodiscard]] kv::PageForm form(uint32_t page) const;
  // Whether a request holds the page, as its own or through a cached chain.
  [[nodiscard]] bool pageActive(uint32_t page) const;
  // Called as a page gains its first request reference, loses its last or moves; std::logic_error for a second one.
  void observeActivity(std::function<void(uint32_t page)> observer);
  // Between commands, all or none. std::logic_error for a page that is free, already of form `to` or listed twice.
  [[nodiscard]] KvPageMoveResult movePages(std::span<const uint32_t> pages, kv::PageForm to, uint32_t held = 0);
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  // Free pages and those only the cache holds.
  [[nodiscard]] uint32_t reusablePages(kv::PageForm form = kv::PageForm::Full) const noexcept {
    const FormRecord &record = formRecord(form);
    return record.allocatedExtents * extentPages_ - record.activePages;
  }
  [[nodiscard]] uint32_t allocatedExtents(kv::PageForm form) const noexcept {
    return formRecord(form).allocatedExtents;
  }
  [[nodiscard]] uint32_t emptyExtents(kv::PageForm form) const noexcept {
    return formRecord(form).reclaimableExtents.count;
  }

  // Releases at most `limit` empty extents and returns their bytes; keepRunway keeps one of each form.
  [[nodiscard]] uint64_t reclaimEmptyExtents(bool keepRunway, uint32_t limit,
                                             std::optional<kv::PageForm> form = std::nullopt);
  // Allocates an empty extent of the form unless there is one.
  [[nodiscard]] metal::AllocationResult fillRunway(kv::PageForm form);
  // Empties the emptiest extent, Full first, none of its pages `fixed`; the caller re-points what names a moved page.
  [[nodiscard]] KvPageMoves compactExtent(std::span<const uint32_t> fixed,
                                          std::optional<kv::PageForm> form = std::nullopt);
  // The extents compactExtent() may empty.
  [[nodiscard]] uint32_t unfixedExtents(std::span<const uint32_t> fixed, kv::PageForm form) const;
  [[nodiscard]] KvPoolSnapshot snapshot() const;

private:
  static constexpr uint32_t noIndex = std::numeric_limits<uint32_t>::max();

  // The extent compactExtent() empties, ties to the lowest index; none when other extents' free pages don't cover it.
  [[nodiscard]] std::optional<uint32_t> compactable(kv::PageForm form) const noexcept;

  // A record's place in an IndexList.
  struct Link {
    uint32_t previous = noIndex;
    uint32_t next = noIndex;
  };

  struct IndexList {
    uint32_t head = noIndex;
    uint32_t count = 0;
  };

  template <class Record>
  static void push(IndexList &list, std::vector<Record> &records, uint32_t index) noexcept {
    records[index].link = {noIndex, list.head};
    if (list.head != noIndex)
      records[list.head].link.previous = index;
    list.head = index;
    ++list.count;
  }
  template <class Record>
  static void take(IndexList &list, std::vector<Record> &records, uint32_t index) noexcept {
    const Link link = std::exchange(records[index].link, {});
    if (!list.count || (link.previous == noIndex && list.head != index))
      std::terminate();
    (link.previous == noIndex ? list.head : records[link.previous].link.next) = link.next;
    if (link.next != noIndex)
      records[link.next].link.previous = link.previous;
    --list.count;
  }

  struct PageRecord {
    uint32_t activeReferences = 0;
    // Its place among its extent's free pages.
    Link link;
    bool prefixOwned = false;
    bool onFreeList = false;
  };

  struct ExtentRecord {
    uint32_t usedPages = 0;
    uint32_t activePages = 0;
    // Its place among its form's reclaimable extents.
    Link link;
    // Only an allocated extent lists any.
    IndexList freePages;
    kv::PageForm form = kv::PageForm::Full;
    bool allocated = false;
  };

  struct FormRecord {
    uint32_t allocatedExtents = 0;
    uint32_t freePages = 0;
    uint32_t activePages = 0;
    uint32_t prefixPages = 0;
    uint32_t activeExtents = 0;
    // The extent being filled, valid while only it changes.
    uint32_t fillingExtent = noIndex;
    // The allocated extents with no held page, the last emptied first.
    IndexList reclaimableExtents;
  };

  [[nodiscard]] FormRecord &formRecord(kv::PageForm form) noexcept {
    return forms_[static_cast<size_t>(form)];
  }
  [[nodiscard]] const FormRecord &formRecord(kv::PageForm form) const noexcept {
    return forms_[static_cast<size_t>(form)];
  }
  [[nodiscard]] uint32_t extentOf(uint32_t page) const noexcept {
    return page / extentPages_;
  }
  [[nodiscard]] uint32_t firstPage(uint32_t extent) const noexcept {
    return extent * extentPages_;
  }
  [[nodiscard]] FormRecord &formOf(uint32_t page) noexcept {
    return formRecord(extents_[extentOf(page)].form);
  }
  [[nodiscard]] bool pageFree(uint32_t page) const;
  // noIndex when all are allocated.
  [[nodiscard]] uint32_t unallocatedExtent() const noexcept;
  // At the lowest free page ids; refused, as by the budget, when every extent is allocated.
  [[nodiscard]] metal::AllocationResult growExtent(kv::PageForm form);
  // Leaves `held` on the free lists; puts the pages back when an extent is refused.
  [[nodiscard]] KvPageAcquisition takeFreePages(uint32_t count, kv::PageForm form, uint32_t held = 0);
  // Frees the page the content was copied from.
  void moveReferences(const kv::PageCopy &copy) noexcept;
  [[nodiscard]] KvPoolFormSnapshot formSnapshot(kv::PageForm form) const noexcept;
  void insertFree(uint32_t page) noexcept;
  void removeFree(uint32_t page) noexcept;
  [[nodiscard]] uint32_t popFree(kv::PageForm form) noexcept;
  [[nodiscard]] uint32_t fillingExtent(kv::PageForm form) noexcept;
  void markUsed(uint32_t page) noexcept;
  void markFree(uint32_t page) noexcept;
  // A page gains its first request's reference or loses its last.
  void markActive(uint32_t page) noexcept;
  void markInactive(uint32_t page) noexcept;
  void setExtentAllocated(uint32_t extent, bool allocated) noexcept;

  // Every allocation and release of an extent goes through these, which time and count it.
  [[nodiscard]] metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form);
  void allocateRunwayExtent(uint32_t extent);
  void releaseExtent(uint32_t extent);

  kv::ExtentStorage &storage_;
  uint32_t extentPages_ = 0;
  uint32_t runwayPages_ = 0;
  uint64_t extentAllocations_ = 0;
  uint64_t extentReleases_ = 0;
  double extentAllocateMaxMilliseconds_ = 0.0;
  double extentReleaseMaxMilliseconds_ = 0.0;
  uint64_t extentCompactions_ = 0;
  uint64_t pagesMoved_ = 0;
  std::vector<PageRecord> pages_;
  std::vector<ExtentRecord> extents_;
  std::vector<uint32_t> extentFixedStamp_;
  uint32_t extentFixedGeneration_ = 0;
  // By kv::PageForm.
  std::array<FormRecord, kv::kPageForms> forms_;
  std::function<void(uint32_t page)> activity_;
};

} // namespace splash::engine
