#include "model/SparseRowStore.hpp"

#include "AwakeClock.hpp"
#include "model/SlotIndex.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

namespace splash::model {

void SparseRowTable::validate() const {
  if (!rows || !rowBytes) throw std::invalid_argument("streamed table " + name + " has no rows");
  if (rowBytes > kSparseRowMaximumBytes)
    throw std::invalid_argument("streamed table " + name + " has rows wider than the store takes");
  // Row ids are 32-bit in the GPU's index buffers and the staging slots.
  if (rows > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("streamed table " + name + " has more rows than 32-bit ids address");
  if (rows > (std::numeric_limits<uint64_t>::max() - offset) / rowBytes)
    throw std::invalid_argument("streamed table " + name + " ends past the largest file offset");
}

namespace {

using Clock = AwakeClock;
static_assert(kSparseRowMaximumBytes <= kBlockReadBytes);

// Reads the source as it was opened: a new file at its path changes nothing. Uncached rows are read as whole aligned
// blocks, which the SSD serves faster than reads at a row's own offset.
class SourceRowReader final : public RowReader {
public:
  SourceRowReader(std::shared_ptr<const WeightSource> source, TableFileCache fileCache, const SparseRowTable &table)
      : source_(std::move(source)),
        cached_(fileCache == TableFileCache::Off ? nullptr : reopenWeightSource(*source_, WeightReads::Cached)) {
    if (cached_)
      spans_.emplace(std::vector{CachedSpans::Span{cached_.get(), table.offset, table.rows * table.rowBytes}},
                     fileCache);
  }
  WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (spans_ && spans_->cached()) {
      cached_->readFile(offset, bytes);
      return WeightReads::Cached;
    }
    source_->readFile(offset, bytes, SourceRead::Blocks);
    return WeightReads::Uncached;
  }
  void checkUnchanged() override { source_->checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return source_->bytes(); }
  [[nodiscard]] CachedSpans *cachedSpans() noexcept override { return spans_ ? &*spans_ : nullptr; }

private:
  std::shared_ptr<const WeightSource> source_, cached_;
  std::optional<CachedSpans> spans_;
};

uint64_t nanosecondsSince(Clock::time_point start) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

} // namespace

uint64_t SparseRowStore::cacheBytesFor(uint64_t rows, uint32_t rowBytes) noexcept {
  return rows * rowBytes + SlotIndex<uint32_t>::bytesFor(rows) + SlotLinks::bytesFor(rows) + rows;
}

uint64_t SparseRowStore::workingBytes(uint32_t rowBytes, uint32_t prefetchRows, uint32_t stageRows) noexcept {
  // A prefetched row's id in its batch, its node and bucket; what a stage allocates; each reading thread's buffers.
  const uint64_t prefetch = uint64_t{prefetchRows} * (sizeof(uint32_t) + 4 * sizeof(void *));
  const uint64_t stage = SlotIndex<uint32_t>::bytesFor(stageRows) + stageRows * sizeof(uint32_t);
  return prefetch + stage + uint64_t{kSparseRowReadingThreads} * (blockReadBufferBytes(rowBytes) + rowBytes);
}

uint64_t SparseRowStore::cacheRowsFor(uint64_t cacheBytes, uint32_t rowBytes) noexcept {
  if (!rowBytes) return 0;
  // Slot numbers are 32-bit, and one of them is reserved.
  uint64_t low = 0, high = std::min<uint64_t>(cacheBytes / rowBytes, std::numeric_limits<uint32_t>::max() - 1);
  while (low < high) {
    const uint64_t middle = low + (high - low + 1) / 2;
    if (cacheBytesFor(middle, rowBytes) <= cacheBytes) low = middle;
    else high = middle - 1;
  }
  return low;
}

struct SparseRowStore::Impl {
  SparseRowTable table;
  std::unique_ptr<RowReader> reader;
  SparseRowStoreOptions options;

  // S3-FIFO: 10% small queue filters one-hit scans, 90% main queue keeps hot rows with 2-bit frequency.
  static constexpr uint8_t kInMain = 4u, kPrefetched = 8u;
  mutable std::mutex cacheMutex;
  uint32_t capacity = 0;
  uint32_t smallTarget = 1;
  std::unique_ptr<uint8_t[]> rows;
  SlotIndex<uint32_t> cache;
  SlotLinks links;
  SlotOrder small, main;
  std::vector<uint8_t> meta; // bits 0..1: 2-bit freq (0..3), bit 2: kInMain, bit 3: kPrefetched
  uint64_t evictions = 0;

  // The prefetches that have not ended, and their rows that no stage has asked for.
  std::mutex prefetchMutex;
  std::vector<std::shared_ptr<SsdReaders::Batch>> prefetching;
  std::unordered_set<uint32_t> prefetchingIds;

  std::atomic<bool> poisoned{false};
  mutable std::mutex failureMutex;
  std::string failure;

  struct UseCounters final {
    std::atomic<uint64_t> stages{0}, requested{0}, unique{0}, hits{0}, read{0};
    std::atomic<uint64_t> readStages{0}, cachedStages{0}, cachedRead{0};
    LatencyHistogram latency;
  };
  std::array<UseCounters, kSparseRowUses> uses;
  std::atomic<uint64_t> readBytes{0}, readRetries{0}, readErrors{0};
  std::atomic<uint64_t> prefetchRequested{0}, prefetchRead{0}, prefetchDropped{0};
  LatencyHistogram readLatency;

  Impl(SparseRowTable table, std::unique_ptr<RowReader> reader, SparseRowStoreOptions options)
      : table(std::move(table)), reader(std::move(reader)), options(std::move(options)) {}

  [[nodiscard]] uint8_t *slotRow(uint32_t slot) const noexcept { return rows.get() + uint64_t{slot} * table.rowBytes; }

  void allocate(uint64_t cacheBytes) {
    const uint64_t working = workingBytes(table.rowBytes, options.prefetchRows, options.stageRows);
    capacity = cacheBytes > working ? static_cast<uint32_t>(cacheRowsFor(cacheBytes - working, table.rowBytes)) : 0;
    if (!capacity) throw std::invalid_argument("the row cache holds no row of " + table.name);
    smallTarget = std::max<uint32_t>(1u, capacity / 10u);
    rows = std::make_unique_for_overwrite<uint8_t[]>(uint64_t{capacity} * table.rowBytes);
    cache.resize(capacity);
    links.resize(capacity);
    meta.assign(capacity, 0u);
  }

  // All need cacheMutex held.
  void touch(uint32_t slot, uint8_t bump = 1u) noexcept {
    if (meta[slot] & kPrefetched) {
      meta[slot] &= static_cast<uint8_t>(~kPrefetched);
      if (bump <= 1u) return;
      --bump;
    }
    const uint8_t freq = meta[slot] & 3u;
    const uint8_t next = static_cast<uint8_t>(std::min<uint32_t>(3u, freq + bump));
    meta[slot] = static_cast<uint8_t>((meta[slot] & ~3u) | next);
  }
  uint32_t evictSlot() noexcept {
    for (;;) {
      if (small.count > 0 && (small.count >= smallTarget || main.count == 0)) {
        const uint32_t slot = small.head;
        links.unlink(small, slot);
        if ((meta[slot] & 3u) > 0u) {
          meta[slot] = kInMain; // promote to main with freq 0
          links.append(main, slot);
          continue;
        }
        cache.erase(slot);
        ++evictions;
        return slot;
      }
      const uint32_t slot = main.head;
      links.unlink(main, slot);
      if ((meta[slot] & 3u) > 0u) {
        --meta[slot];
        links.append(main, slot);
        continue;
      }
      cache.erase(slot);
      ++evictions;
      return slot;
    }
  }
  void insert(uint32_t id, const uint8_t *bytes, uint8_t initialFreq = 0u, bool prefetched = false) noexcept {
    uint32_t slot = cache.find(id);
    if (slot != kNoSlot) {
      touch(slot, static_cast<uint8_t>(1u + initialFreq));
      return;
    }
    const uint32_t total = small.count + main.count;
    if (total < capacity) {
      slot = total;
    } else {
      slot = evictSlot();
    }
    cache.insert(id, slot);
    meta[slot] = static_cast<uint8_t>(std::min<uint8_t>(initialFreq, 3u) | (prefetched ? kPrefetched : 0u));
    links.append(small, slot);
    std::memcpy(slotRow(slot), bytes, table.rowBytes);
  }

  [[nodiscard]] bool cached(uint32_t id) const {
    const std::lock_guard lock(cacheMutex);
    return cache.find(id) != kNoSlot;
  }

  void poison(const std::string &message) {
    {
      const std::lock_guard lock(failureMutex);
      if (failure.empty()) failure = message;
    }
    poisoned.store(true, std::memory_order_release);
  }
  [[noreturn]] void throwPoisoned() const {
    const std::lock_guard lock(failureMutex);
    throw SparseRowError("rows of " + table.name + " are unavailable: " + failure);
  }

  WeightReads readRow(uint32_t id, uint8_t *destination) {
    const auto started = Clock::now();
    const WeightReads reads =
        reader->read(table.offset + uint64_t{id} * table.rowBytes, {destination, table.rowBytes});
    readLatency.add(nanosecondsSince(started));
    readBytes.fetch_add(table.rowBytes, std::memory_order_relaxed);
    return reads;
  }
  void count(const SsdReaders::Tally &tally) {
    readRetries.fetch_add(tally.retries, std::memory_order_relaxed);
    readErrors.fetch_add(tally.failures, std::memory_order_relaxed);
  }

  void readAhead(uint32_t id) {
    if (cached(id)) return;
    alignas(16) std::array<uint8_t, 512> stackRow;
    std::vector<uint8_t> heapRow;
    uint8_t *dst = table.rowBytes <= stackRow.size() ? stackRow.data() : (heapRow.resize(table.rowBytes), heapRow.data());
    static_cast<void>(readRow(id, dst));
    prefetchRead.fetch_add(1, std::memory_order_relaxed);
    const std::lock_guard lock(cacheMutex);
    insert(id, dst, 0u, true);
  }
  // Runs on the thread that ended the last row. One that could not be read is dropped, as a prefetch is only a hint.
  void endPrefetch(std::span<const uint32_t> ids, const SsdReaders::Batch &batch) {
    const SsdReaders::Tally tally = batch.tally();
    count(tally);
    prefetchDropped.fetch_add(tally.failures, std::memory_order_relaxed);
    const std::lock_guard lock(prefetchMutex);
    for (const uint32_t id : ids) prefetchingIds.erase(id);
    std::erase_if(prefetching, [&](const auto &each) { return each.get() == &batch; });
  }

  std::vector<std::shared_ptr<SsdReaders::Batch>> inFlight() {
    const std::lock_guard lock(prefetchMutex);
    return prefetching;
  }
};

SparseRowStore::SparseRowStore(SparseRowTable table, std::unique_ptr<RowReader> reader,
                               SparseRowStoreOptions options) {
  table.validate();
  if (!reader) throw std::invalid_argument("streamed table " + table.name + " has no reader");
  if (table.offset + table.rows * table.rowBytes > reader->size())
    throw std::invalid_argument("streamed table " + table.name + " ends past its file");
  if (!options.readers) throw std::invalid_argument("streamed table " + table.name + " has no readers");
  const uint64_t cacheBytes = options.cacheBytes;
  impl_ = std::make_unique<Impl>(std::move(table), std::move(reader), std::move(options));
  impl_->allocate(cacheBytes);
}

SparseRowStore::~SparseRowStore() {
  // A prefetch still running would write into the cache.
  for (const auto &prefetch : impl_->inFlight()) impl_->options.readers->stop(*prefetch);
}

const SparseRowTable &SparseRowStore::table() const noexcept { return impl_->table; }

uint64_t SparseRowStore::committedBytes() const noexcept {
  return cacheBytesFor(impl_->capacity, impl_->table.rowBytes) +
         workingBytes(impl_->table.rowBytes, impl_->options.prefetchRows, impl_->options.stageRows);
}

void SparseRowStore::commit() {
  Impl &s = *impl_;
  const std::lock_guard lock(s.cacheMutex);
  const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  // Write to every page: a read alone would not give it memory of its own. The index and links are written already.
  const uint64_t bytes = uint64_t{s.capacity} * s.table.rowBytes;
  auto *const rows = static_cast<volatile uint8_t *>(s.rows.get());
  for (uint64_t at = 0; at < bytes; at += page) rows[at] = rows[at];
  rows[bytes - 1] = rows[bytes - 1];
}

SparseRowStageResult SparseRowStore::stage(std::span<const uint32_t> ids, std::span<uint8_t> rows,
                                           std::span<uint32_t> slots, SparseRowUse use) {
  Impl &s = *impl_;
  const auto started = Clock::now();
  const uint32_t rowBytes = s.table.rowBytes;
  if (slots.size() < ids.size() || rows.size() / rowBytes < ids.size())
    throw std::invalid_argument("staging of " + s.table.name + " is smaller than its rows");
  if (ids.size() > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("too many rows staged at once");
  if (s.poisoned.load(std::memory_order_acquire)) s.throwPoisoned();

  SlotIndex<uint32_t> distinct(static_cast<uint32_t>(ids.size()));
  std::vector<uint8_t> repeats(ids.size(), 0u);
  uint32_t unique = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint32_t id = ids[i];
    if (id >= s.table.rows)
      throw SparseRowError("row " + std::to_string(id) + " is past the end of " + s.table.name);
    slots[i] = distinct.insert(id, unique);
    if (slots[i] == unique) ++unique;
    else if (repeats[slots[i]] < 3u) ++repeats[slots[i]];
  }

  {
    // The rows leave their prefetches at once, so that the next one has room.
    const std::lock_guard lock(s.prefetchMutex);
    for (uint32_t u = 0; u < unique; ++u) s.prefetchingIds.erase(distinct.key(u));
  }

  const auto staged = [&](uint32_t u) { return rows.data() + uint64_t{u} * rowBytes; };
  std::vector<uint32_t> missing;
  // Copy under the lock, as rows may be evicted without it.
  {
    const std::lock_guard lock(s.cacheMutex);
    for (uint32_t u = 0; u < unique; ++u) {
      const uint32_t slot = s.cache.find(distinct.key(u));
      if (slot == kNoSlot) {
        missing.push_back(u);
        continue;
      }
      std::memcpy(staged(u), s.slotRow(slot), rowBytes);
      s.touch(slot, static_cast<uint8_t>(1u + repeats[u]));
    }
  }

  std::atomic<uint32_t> cachedRows{0};
  // Once run() returns, even by an exception, no reader writes into `rows` any more.
  SsdReaders::Tally tally;
  try {
    s.options.readers->run(
        missing.size(),
        [&](size_t index) {
          const uint32_t u = missing[index];
          if (s.readRow(distinct.key(u), staged(u)) == WeightReads::Cached)
            cachedRows.fetch_add(1, std::memory_order_relaxed);
        },
        &tally);
    // The cached rows too were read from the file as it was opened.
    s.reader->checkUnchanged();
  } catch (const std::exception &error) {
    s.count(tally);
    s.poison(error.what());
    s.throwPoisoned();
  }
  s.count(tally);
  {
    const std::lock_guard lock(s.cacheMutex);
    for (const uint32_t u : missing) s.insert(distinct.key(u), staged(u), repeats[u]);
  }

  SparseRowStageResult result;
  result.uniqueRows = unique;
  result.readRows = uint32_t(missing.size());
  result.hitRows = result.uniqueRows - result.readRows;
  result.cachedRows = cachedRows.load(std::memory_order_relaxed);
  result.nanoseconds = nanosecondsSince(started);
  Impl::UseCounters &counters = s.uses[static_cast<uint32_t>(use)];
  counters.stages.fetch_add(1, std::memory_order_relaxed);
  counters.requested.fetch_add(ids.size(), std::memory_order_relaxed);
  counters.unique.fetch_add(result.uniqueRows, std::memory_order_relaxed);
  counters.hits.fetch_add(result.hitRows, std::memory_order_relaxed);
  counters.read.fetch_add(result.readRows, std::memory_order_relaxed);
  counters.readStages.fetch_add(result.readRows != 0, std::memory_order_relaxed);
  counters.cachedStages.fetch_add(result.cachedRows != 0, std::memory_order_relaxed);
  counters.cachedRead.fetch_add(result.cachedRows, std::memory_order_relaxed);
  counters.latency.add(result.nanoseconds);
  return result;
}

void SparseRowStore::prefetch(std::span<const uint32_t> ids, bool idle) {
  Impl &s = *impl_;
  if (ids.empty() || s.poisoned.load(std::memory_order_acquire)) return;
  const std::lock_guard prefetchLock(s.prefetchMutex);
  s.prefetchRequested.fetch_add(ids.size(), std::memory_order_relaxed);
  const auto wanted = std::make_shared<std::vector<uint32_t>>();
  {
    const std::lock_guard lock(s.cacheMutex);
    for (const uint32_t id : ids) {
      if (id >= s.table.rows || s.cache.find(id) != kNoSlot || s.prefetchingIds.contains(id)) continue;
      if (s.prefetchingIds.size() == s.options.prefetchRows) {
        s.prefetchDropped.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      s.prefetchingIds.insert(id);
      wanted->push_back(id);
    }
  }
  if (wanted->empty()) return;
  s.prefetching.push_back(s.options.readers->start(
      wanted->size(), [&s, wanted](size_t index) { s.readAhead((*wanted)[index]); },
      std::max(1u, s.options.readers->readers()),
      [&s, wanted](const SsdReaders::Batch &batch) { s.endPrefetch(*wanted, batch); }, idle));
}

double SparseRowStore::readMilliseconds(std::span<const uint32_t> ids) {
  Impl &s = *impl_;
  const LatencyStats read = s.readLatency.snapshot();
  if (!read.count) return 0.0;
  SlotIndex<uint32_t> distinct(static_cast<uint32_t>(ids.size()));
  uint32_t unread = 0;
  const std::lock_guard lock(s.cacheMutex);
  for (const uint32_t id : ids)
    if (s.cache.find(id) == kNoSlot && distinct.insert(id, unread) == unread) ++unread;
  return double(unread) * read.totalMilliseconds / double(read.count) / std::max(1u, s.options.readers->readers());
}

uint64_t SparseRowStore::prefetchRows() const noexcept { return impl_->options.prefetchRows; }

void SparseRowStore::drainPrefetch() {
  for (const auto &prefetch : impl_->inFlight()) impl_->options.readers->finish(*prefetch);
}

SparseRowStats SparseRowStore::stats() const {
  const Impl &s = *impl_;
  SparseRowStats result;
  result.table = s.table.name;
  result.tableBytes = s.table.rows * s.table.rowBytes;
  result.cacheBytes = committedBytes();
  result.cacheCapacityRows = s.capacity;
  {
    const std::lock_guard lock(s.cacheMutex);
    result.cachedRows = s.small.count + s.main.count;
    result.evictions = s.evictions;
  }
  for (uint32_t use = 0; use < kSparseRowUses; ++use) {
    const Impl::UseCounters &counters = s.uses[use];
    result.uses[use] = {counters.stages.load(),     counters.requested.load(),    counters.unique.load(),
                        counters.hits.load(),       counters.read.load(),         counters.latency.snapshot(),
                        counters.readStages.load(), counters.cachedStages.load(), counters.cachedRead.load()};
  }
  result.readBytes = s.readBytes.load();
  result.readRetries = s.readRetries.load();
  result.readErrors = s.readErrors.load();
  result.prefetchRequestedRows = s.prefetchRequested.load();
  result.prefetchReadRows = s.prefetchRead.load();
  result.prefetchDroppedRows = s.prefetchDropped.load();
  result.read = s.readLatency.snapshot();
  if (CachedSpans *spans = s.reader->cachedSpans()) result.fileCache = spans->stats();
  result.poisoned = s.poisoned.load();
  {
    const std::lock_guard lock(s.failureMutex);
    result.failure = s.failure;
  }
  return result;
}

std::unique_ptr<RowReader> openRowReader(std::shared_ptr<const WeightSource> source, TableFileCache fileCache,
                                         const SparseRowTable &table) {
  return std::make_unique<SourceRowReader>(std::move(source), fileCache, table);
}

} // namespace splash::model
