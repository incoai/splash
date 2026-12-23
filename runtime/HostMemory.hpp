#pragma once

#include "Checked.hpp"

#include <mach/mach.h>
#include <sys/sysctl.h>

#include <cstdint>
#include <optional>

namespace splash {

// The host's pages by what macOS can do with them.
struct HostMemoryPages {
  // Mach's free_count, which includes the speculative pages.
  uint64_t free = 0;
  uint64_t speculative = 0;
  uint64_t fileBacked = 0;
  uint64_t purgeable = 0;
  // Anonymous pages outside the compressor, and the compressor's own pages
  // and the pages it holds, whose ratio is what compressing them saves.
  uint64_t anonymous = 0;
  uint64_t compressor = 0;
  uint64_t compressed = 0;
};

// What macOS can hand out without swapping, two ways. Both count the free
// pages and the pageable file-backed and purgeable pages, active or
// inactive; memory in no VM queue (the firmware carve-out, tag storage) is
// never counted. With compression, available adds what compressing the
// anonymous pages frees at the compressor's present ratio, at most 2:1
// (2:1 also while the compressor holds nothing): what memory a request needs
// may take, other applications paying with compression. spare adds half of
// that credit (at most a quarter of the anonymous pages): what memory no
// request needs, the cache, may take, other applications paying half as much.
struct HostMemory final {
  uint64_t available = 0;
  uint64_t spare = 0;
};

// What compressing the anonymous pages frees: the share the compressor does
// not keep at its ratio of held to own pages, at most half of them.
[[nodiscard]] inline uint64_t compressionSavings(const HostMemoryPages &pages) noexcept {
  if (!pages.compressor || pages.compressed / 2 >= pages.compressor) return pages.anonymous / 2;
  if (pages.compressed <= pages.compressor) return 0;
  return pages.anonymous -
         static_cast<uint64_t>(static_cast<unsigned __int128>(pages.anonymous) * pages.compressor / pages.compressed);
}

[[nodiscard]] inline HostMemory estimateHostMemory(const HostMemoryPages &statistics, uint64_t pageSize,
                                                   bool compression) noexcept {
  // free_count includes the speculative pages, which external_page_count
  // also counts; wired file pages are in neither.
  if (!pageSize || statistics.speculative > statistics.free) return {};
  uint64_t pages = statistics.free - statistics.speculative;
  for (uint64_t reclaimable : {statistics.fileBacked, statistics.purgeable})
    if (!checkedAdd(pages, reclaimable, pages)) return {};
  const uint64_t credit = compression ? compressionSavings(statistics) : 0;
  uint64_t available = 0;
  if (!checkedAdd(pages, credit, available) || !checkedMultiply(available, pageSize, available)) return {};
  return {available, (pages + credit / 2) * pageSize};
}

// The host's page counts as Mach has them, and the size of a page.
struct HostPageCounts final {
  vm_statistics64_data_t counts{};
  uint64_t pageSize = 0;

  [[nodiscard]] HostMemory memory(bool compression) const noexcept {
    return estimateHostMemory({.free = counts.free_count,
                               .speculative = counts.speculative_count,
                               .fileBacked = counts.external_page_count,
                               .purgeable = counts.purgeable_count,
                               .anonymous = counts.internal_page_count,
                               .compressor = counts.compressor_page_count,
                               .compressed = counts.total_uncompressed_pages_in_compressor},
                              pageSize, compression);
  }
};
// None when macOS does not report them.
[[nodiscard]] inline std::optional<HostPageCounts> sampleHostPages() noexcept {
  const mach_port_t host = mach_host_self();
  HostPageCounts pages;
  vm_size_t pageSize = 0;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const bool sampled =
      host_page_size(host, &pageSize) == KERN_SUCCESS &&
      host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&pages.counts), &count) == KERN_SUCCESS;
  mach_port_deallocate(mach_task_self(), host);
  pages.pageSize = pageSize;
  return sampled && pageSize ? std::optional(pages) : std::nullopt;
}

// The pages of the file cache that macOS keeps however short memory is, below
// which it compresses other memory before it takes a file page; none when it does
// not report them.
[[nodiscard]] inline std::optional<uint64_t> fileCacheFloorPages() noexcept {
  uint32_t pages = 0;
  size_t size = sizeof(pages);
  if (sysctlbyname("vm.vm_page_filecache_min", &pages, &size, nullptr, 0) || size != sizeof(pages)) return std::nullopt;
  return pages;
}

} // namespace splash
