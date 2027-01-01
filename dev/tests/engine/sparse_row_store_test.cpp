#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightSource.hpp"

#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;

namespace {

// main sets each in turn: 160 values in IQ4_NL (90 bytes) and in Q8_0 (170).
uint32_t rowBytes = 0;
constexpr uint64_t kOffset = 77; // rows start past a header
// The ids every test store reserves stage scratch for.
constexpr uint32_t kStageRows = 1024;

std::vector<uint8_t> randomBytes(size_t count, uint32_t seed) {
  std::mt19937 random(seed);
  std::vector<uint8_t> bytes(count);
  for (uint8_t &byte : bytes) byte = uint8_t(random());
  return bytes;
}

// Rows in memory; a hook before every read may fail or block.
class MemoryReader final : public RowReader {
public:
  explicit MemoryReader(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {}
  WeightReads read(uint64_t offset, std::span<uint8_t> out) override {
    reads.fetch_add(1);
    if (hook) hook((offset - kOffset) / rowBytes);
    if (offset + out.size() > bytes_.size()) throw SparseRowError("truncated streamed table: memory");
    std::memcpy(out.data(), bytes_.data() + offset, out.size());
    return cached ? WeightReads::Cached : WeightReads::Uncached;
  }
  void checkUnchanged() override {
    if (changed) throw SparseRowError("streamed table source was written while the model is loaded: memory");
  }
  [[nodiscard]] uint64_t size() const override { return bytes_.size(); }
  [[nodiscard]] CachedSpans *cachedSpans() noexcept override { return spans; }

  std::function<void(uint64_t row)> hook;
  std::atomic<bool> changed{false}, cached{false};
  std::atomic<uint64_t> reads{0};
  CachedSpans *spans = nullptr;

private:
  std::vector<uint8_t> bytes_;
};

// A gate readers wait at until it opens.
struct Gate final {
  std::mutex mutex;
  std::condition_variable opened;
  bool open = false;
  std::atomic<uint32_t> waiting{0};
  void wait() {
    std::unique_lock lock(mutex);
    waiting.fetch_add(1);
    opened.wait(lock, [&] { return open; });
    waiting.fetch_sub(1);
  }
  void release() {
    {
      const std::lock_guard lock(mutex);
      open = true;
    }
    opened.notify_all();
  }
};

SparseRowTable tableOf(uint64_t rows) { return {"test-table", rows, rowBytes, kOffset}; }

// The bytes of a store whose cache holds `rows` rows.
uint64_t bytesFor(uint64_t rows, uint32_t prefetchRows) {
  return SparseRowStore::cacheBytesFor(rows, rowBytes) +
         SparseRowStore::workingBytes(rowBytes, prefetchRows, kStageRows);
}

// A store's options: its bytes, `readers` readers of its own, the prefetch
// bound and the stage scratch.
SparseRowStoreOptions optionsOf(uint64_t bytes, uint32_t readers, uint32_t prefetchRows) {
  return {bytes, std::make_shared<SsdReaders>(readers), prefetchRows, kStageRows};
}

struct Fixture final {
  std::vector<uint8_t> bytes;
  MemoryReader *reader = nullptr;
  std::unique_ptr<SparseRowStore> store;
  Fixture(uint64_t rows, uint64_t cacheRows, uint32_t readers = 4, uint32_t prefetchRows = 1u << 16) {
    bytes = randomBytes(kOffset + rows * rowBytes, uint32_t(rows));
    auto owned = std::make_unique<MemoryReader>(bytes);
    reader = owned.get();
    store = std::make_unique<SparseRowStore>(tableOf(rows), std::move(owned),
                                             optionsOf(bytesFor(cacheRows, prefetchRows), readers, prefetchRows));
    require(store->stats().cacheCapacityRows == cacheRows, "a store's cache holds other than its rows");
    require(store->committedBytes() <= bytesFor(cacheRows, prefetchRows), "a store holds more than its bytes");
  }
  const uint8_t *row(uint32_t id) const { return bytes.data() + kOffset + uint64_t{id} * rowBytes; }
  // Stages `ids` and checks every id's staged row against the source.
  SparseRowStageResult stage(const std::vector<uint32_t> &ids, SparseRowUse use = SparseRowUse::Decode) {
    std::vector<uint8_t> rows(ids.size() * rowBytes);
    std::vector<uint32_t> slots(ids.size());
    const SparseRowStageResult result = store->stage(ids, rows, slots, use);
    std::set<uint32_t> distinct(ids.begin(), ids.end());
    require(result.uniqueRows == distinct.size(), "staged rows are not the distinct ids");
    for (size_t i = 0; i < ids.size(); ++i) {
      require(slots[i] < result.uniqueRows, "a slot is past the staged rows");
      require(std::memcmp(rows.data() + uint64_t{slots[i]} * rowBytes, row(ids[i]), rowBytes) == 0,
              "a staged row differs from its source row");
    }
    return result;
  }
};

void cacheBytesHoldTheirRows() {
  for (const uint64_t budget : {uint64_t{1} << 20, uint64_t{64} << 20, uint64_t{1} << 30, uint64_t{3} << 30}) {
    const uint64_t rows = SparseRowStore::cacheRowsFor(budget, rowBytes);
    require(rows > 0 && SparseRowStore::cacheBytesFor(rows, rowBytes) <= budget,
            "a cache's rows take more than its budget");
    require(SparseRowStore::cacheBytesFor(rows + 1, rowBytes) > budget, "a cache's budget holds another row");
  }
  require(SparseRowStore::cacheRowsFor(100, rowBytes) == 0, "a budget below one row holds a row");
  // The row, its id and two links, and at least two 4-byte buckets: 20 to 28
  // bytes a row more than its own.
  const uint64_t gib = SparseRowStore::cacheRowsFor(uint64_t{1} << 30, rowBytes);
  require(gib > (uint64_t{1} << 30) / (rowBytes + 28) && gib < (uint64_t{1} << 30) / (rowBytes + 20),
          "1 GiB holds an unexpected row count");
  rejects([] { Fixture(1000, 0); }, "holds no row", "a cache without a row was accepted");
}

// The process's physical footprint: the memory it holds, which a page
// counts toward once written.
uint64_t footprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  require(task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS,
          "the task's memory is unknown");
  return info.phys_footprint;
}

// Must run first, before the allocator holds freed memory that a store could take already resident.
void commitTakesTheCacheMemory() {
  const uint64_t cacheRows = (uint64_t{256} << 20) / (rowBytes + 16);
  const uint64_t cacheBytes = SparseRowStore::cacheBytesFor(cacheRows, rowBytes);
  const uint64_t before = footprint();
  Fixture f(10'000, cacheRows);
  std::vector<uint32_t> ids(1000);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i * 7;
  require(f.stage(ids).readRows == ids.size(), "a store's first stage did not read its rows");
  const uint64_t built = footprint();
  f.store->commit();
  const uint64_t committed = footprint();
  const auto grown = [&](uint64_t now) { return now > before ? now - before : 0; };
  require(grown(built) < cacheBytes / 2, "a store's cache took its memory before it was committed");
  require(grown(committed) >= cacheBytes / 100 * 95, "a committed store's cache does not hold its memory");
  require(f.stage(ids).hitRows == ids.size(), "a store's cached rows were lost when it was committed");
}

void stagesExactRowsOnce() {
  Fixture f(100'000, 20'000);
  std::mt19937 random(7);
  for (int batch = 0; batch < 300; ++batch) {
    std::vector<uint32_t> ids(1 + random() % 4096);
    for (uint32_t &id : ids) id = random() % (batch % 3 ? 100'000 : 3'000); // some batches repeat rows
    const auto before = f.reader->reads.load();
    const SparseRowStageResult result = f.stage(ids);
    require(f.reader->reads.load() - before == result.readRows, "a stage read a row more than once");
  }
  const SparseRowStats stats = f.store->stats();
  require(stats.cachedRows <= stats.cacheCapacityRows, "the cache holds more rows than it has room for");
  require(stats.uses[1].stages == 300 && !stats.poisoned, "stage statistics are wrong");
}

void evictsLeastRecentlyUsed() {
  Fixture f(1000, 100, 2);
  std::vector<uint32_t> first(100), second(50), third(50);
  for (uint32_t i = 0; i < 100; ++i) first[i] = i;
  for (uint32_t i = 0; i < 50; ++i) second[i] = 100 + i, third[i] = 50 + i;
  require(f.stage(first).readRows == 100, "a cold stage hit");
  require(f.stage(first).hitRows == 100, "a warm stage missed");
  require(f.stage(second).readRows == 50, "new rows hit");
  // 0..49 were the least recently used, 50..99 stay.
  require(f.stage(third).hitRows == 50, "recently used rows were evicted");
  require(f.stage({0, 1, 2}).readRows == 3, "least recently used rows were kept");
  require(f.store->stats().evictions == 53, "evictions are miscounted");
}

void retriesOnceThenPoisons() {
  Fixture f(1000, 500, 2);
  std::atomic<int> failures{1};
  f.reader->hook = [&](uint64_t row) {
    if (row == 5 && failures.fetch_sub(1) > 0) throw SparseRowError("injected EIO");
  };
  f.stage({4, 5, 6});
  require(f.store->stats().readRetries == 1 && !f.store->stats().poisoned, "a transient error was not retried");
  failures = 2;
  f.reader->hook = [&](uint64_t row) {
    if (row == 7 && failures.fetch_sub(1) > 0) throw SparseRowError("injected EIO");
  };
  const uint64_t cached = f.store->stats().cachedRows;
  rejects([&] { f.stage({7, 8, 9}); }, "injected EIO", "a failed read was accepted");
  require(f.store->stats().poisoned && f.store->stats().cachedRows == cached,
          "a failed batch's rows were cached or the store was not poisoned");
  f.reader->hook = nullptr;
  rejects([&] { f.stage({4}); }, "unavailable", "a poisoned store staged a cached row");
  const uint64_t reads = f.reader->reads.load();
  f.store->prefetch(std::vector<uint32_t>{100, 101});
  f.store->drainPrefetch();
  require(f.reader->reads.load() == reads && !f.store->stats().prefetchRequestedRows,
          "a poisoned store took a prefetch");
}

void aWrittenSourcePoisons() {
  Fixture f(1000, 500, 2);
  f.stage({1, 2, 3});
  f.reader->changed = true;
  // Every row is cached, and the source is still checked.
  rejects([&] { f.stage({1, 2, 3}); }, "written while", "a written source was accepted");
  require(f.store->stats().poisoned, "a written source did not poison the store");
}

void aWriteDuringReadsCachesNothing() {
  Fixture f(1000, 500, 2);
  f.reader->hook = [&](uint64_t) {
    if (!f.reader->changed.exchange(true)) throw SparseRowError("injected EIO");
  };
  rejects([&] { f.stage({10, 11}); }, "written while", "rows read while the source changed were accepted");
  require(f.store->stats().cachedRows == 0, "rows read while the source changed were cached");
  require(f.store->stats().readRetries == 1, "one retry was counted " + std::to_string(f.store->stats().readRetries) +
                                                 " times");
}

void rejectsBadCallsWithoutPoison() {
  Fixture f(1000, 500, 2);
  rejects([&] { f.stage({1, 1000}); }, "past the end", "an id past the table was staged");
  std::vector<uint8_t> rows(rowBytes);
  std::vector<uint32_t> slots(2), ids{1, 2};
  rejects([&] { f.store->stage(ids, rows, slots, SparseRowUse::Decode); }, "smaller than its rows",
          "too small a staging was accepted");
  require(!f.store->stats().poisoned, "a caller's error poisoned the store");
  f.stage({1, 2});
  // A table past its file is refused.
  rejects([] {
    SparseRowStore(tableOf(10), std::make_unique<MemoryReader>(std::vector<uint8_t>(kOffset + 9 * rowBytes)),
                   optionsOf(bytesFor(10, 16), 1, 16));
  }, "ends past its file", "a table past its file was accepted");
  rejects([] { SparseRowTable{"wide", uint64_t{1} << 32, rowBytes, 0}.validate(); }, "32-bit",
          "a table past 32-bit ids was accepted");
}

void stagesWithoutReaders() {
  Fixture f(5000, 64, 0, 32);
  std::vector<uint32_t> ids(32);
  for (uint32_t batch = 0; batch < 300; ++batch) {
    for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = (batch * 32 + i) % 5000;
    require(f.stage(ids).readRows == ids.size(), "a store without readers did not read cold rows");
  }
  require(f.store->stats().evictions > 9000, "zero-reader stages did not turn the cache over");
  // Each prefetch fills the bound of 32 rows: one kept past its stage or
  // drain would leave the next no room.
  for (uint32_t batch = 0; batch < 300; ++batch) {
    for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = (batch * 32 + i + 2000) % 5000;
    const uint64_t reads = f.reader->reads.load();
    f.store->prefetch(ids, true);
    require(f.reader->reads.load() == reads, "a zero-reader prefetch was read before a stage or a drain");
    if (batch % 2) f.store->drainPrefetch(); // the caller helps without readers
    require(f.stage(ids).readRows == (batch % 2 ? 0 : ids.size()), "a stage did not read what no reader had begun");
    require(f.reader->reads.load() - reads == ids.size(), "zero-reader prefetch read rows twice");
  }
  require(f.store->stats().prefetchReadRows == 150 * ids.size() && !f.store->stats().prefetchDroppedRows,
          "zero-reader prefetches stopped turning over");
}

// Every reader is held inside a prefetch's read: the stage reads its rows
// itself.
void stagesWhileReadersAreBlocked() {
  Fixture f(5000, 2000, 3);
  Gate gate;
  f.reader->hook = [&](uint64_t row) {
    if (row >= 4000) gate.wait();
  };
  std::vector<uint32_t> ahead(64);
  for (uint32_t i = 0; i < ahead.size(); ++i) ahead[i] = 4000 + i;
  f.store->prefetch(ahead);
  while (gate.waiting.load() < 3) std::this_thread::yield();
  require(f.stage({1, 2, 3, 2, 1}).readRows == 3, "a stage behind blocked readers failed");
  gate.release();
  f.store->drainPrefetch();
  require(f.stage(ahead).hitRows == ahead.size(), "prefetched rows were not cached");
  require(f.store->stats().prefetchReadRows == ahead.size(), "prefetched rows are miscounted");
}

// A stage finds the rows an unfinished prefetch has read and reads the others
// itself, while every reader is blocked, and no row is read twice.
void findsRowsReadAheadBeforeTheirPrefetchEnds() {
  Fixture f(50'000, 40'000, 4);
  std::vector<uint32_t> chunk(8192);
  std::mt19937 random(3);
  for (uint32_t &id : chunk) id = random() % 49'000;
  Gate gate;
  f.reader->hook = [&](uint64_t row) {
    if (row >= 49'000) gate.wait();
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  };
  std::vector<uint32_t> ahead = chunk;
  ahead.insert(ahead.begin() + 4000, {49'000, 49'001, 49'002, 49'003});
  f.store->prefetch(ahead);
  while (gate.waiting.load() < 4) std::this_thread::yield();
  const SparseRowStageResult result = f.stage(chunk, SparseRowUse::Prefill);
  require(result.readRows && result.hitRows, "a stage did not share its rows with a prefetch in flight");
  gate.release();
  f.store->drainPrefetch();
  require(f.reader->reads.load() == result.uniqueRows + 4, "rows were read twice");
}

void boundsQueuedPrefetch() {
  Fixture f(1000, 500, 1, 10);
  Gate gate;
  f.reader->hook = [&](uint64_t) { gate.wait(); };
  std::vector<uint32_t> ids(25);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
  f.store->prefetch(ids);
  f.store->prefetch(ids); // the bound is full, and ten rows are being read
  require(f.store->stats().prefetchDroppedRows == 30, "rows past the prefetch bound were not dropped");
  gate.release();
  f.store->drainPrefetch();
  require(f.store->stats().prefetchReadRows == 10, "a bounded prefetch read the wrong rows");
}

// A prefetch skips the rows an earlier one is still reading.
void skipsRowsInFlight() {
  Fixture f(1000, 500, 1, 100);
  Gate gate;
  f.reader->hook = [&](uint64_t) { gate.wait(); };
  std::vector<uint32_t> first(10), second(20);
  for (uint32_t i = 0; i < first.size(); ++i) first[i] = i;
  for (uint32_t i = 0; i < second.size(); ++i) second[i] = i;
  f.store->prefetch(first);
  f.store->prefetch(second);
  gate.release();
  f.store->drainPrefetch();
  require(f.reader->reads.load() == 20 && f.store->stats().prefetchReadRows == 20,
          "a prefetch read again a row another was reading");
}

// A store destroyed while its readers read a prefetch waits for the rows they
// took and their end: nothing touches the store after it went (ASan, TSan).
void tearsDownWithAPrefetchInFlight() {
  Gate gate;
  {
    Fixture f(1000, 500, 2, 100);
    f.reader->hook = [&](uint64_t) { gate.wait(); };
    std::vector<uint32_t> ids(40);
    for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
    f.store->prefetch(ids);
    while (gate.waiting.load() < 2) std::this_thread::yield();
    std::thread opener([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      gate.release();
    });
    f.store.reset();
    opener.join();
  }
}

// A row a prefetch fails to read (twice) is dropped, a hint: the store stays
// usable, and the stage that needs the row reads it.
void dropsAFailedPrefetch() {
  Fixture f(1000, 500, 2);
  std::atomic<int> failures{2};
  f.reader->hook = [&](uint64_t row) {
    if (row == 21 && failures.fetch_sub(1) > 0) throw SparseRowError("injected EIO");
  };
  f.store->prefetch(std::vector<uint32_t>{20, 21, 22});
  f.store->drainPrefetch();
  const SparseRowStats stats = f.store->stats();
  require(!stats.poisoned && stats.prefetchReadRows == 2 && stats.prefetchDroppedRows == 1 &&
              stats.readRetries == 1 && stats.readErrors == 1,
          "a failed prefetch poisoned the store, or its rows are miscounted");
  require(f.stage({20, 21, 22}).readRows == 1, "a stage did not read the row its prefetch failed to");
}

void countsReadsThroughTheFileCache(const std::filesystem::path &directory) {
  Fixture f(1000, 1000);
  require(!f.store->stats().fileCache, "a reader that keeps no page in the file cache reported pages");
  f.stage({1, 2, 3});
  f.reader->cached = true;
  require(f.stage({4, 5, 1}).cachedRows == 2, "a stage miscounted the rows read through the file cache");
  require(f.stage({4, 5}).cachedRows == 0, "a stage of cached rows counted reads");
  f.stage({6}, SparseRowUse::Prefill);
  const SparseRowStats stats = f.store->stats();
  const SparseRowStats::Use &decode = stats.uses[1], &prefill = stats.uses[0];
  require(decode.stages == 3 && decode.readStages == 2 && decode.cachedStages == 1 && decode.cachedReadRows == 2 &&
              prefill.readStages == 1 && prefill.cachedStages == 1 && prefill.cachedReadRows == 1,
          "the stages and rows read through the file cache are miscounted");

  const auto path = directory / "kept.bin";
  splash::test::writeFile(path, randomBytes(4 * 16384, 41));
  const WeightSource uncached(path);
  const std::shared_ptr<const WeightSource> source = reopenWeightSource(uncached, WeightReads::Cached);
  require(source != nullptr, "the kept fixture was not opened again");
  CachedSpans spans({{source.get(), 16384, 2 * 16384}}, TableFileCache::On,
                    [] { return std::optional<FileCacheSample>{}; });
  f.reader->spans = &spans;
  const std::optional<CachedSpansStats> kept = f.store->stats().fileCache;
  require(kept && kept->bytes == 2 * 16384 && !kept->cached && !kept->samples && !kept->drops,
          "the spans a reader keeps in the file cache were not reported");
  f.reader->spans = nullptr;
}

// Stages, prefetches and statistics from several threads (also under TSan).
void concurrentUse() {
  Fixture f(200'000, 30'000, 6, 20'000);
  std::atomic<bool> stop{false};
  std::atomic<int> failures{0};
  std::thread prefetcher([&] {
    std::mt19937 random(11);
    while (!stop) {
      std::vector<uint32_t> ids(1 + random() % 2048);
      for (uint32_t &id : ids) id = random() % 200'000;
      f.store->prefetch(ids);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  std::thread observer([&] {
    while (!stop) {
      static_cast<void>(f.store->stats());
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  });
  std::vector<std::thread> stagers;
  for (uint32_t t = 0; t < 3; ++t)
    stagers.emplace_back([&, t] {
      std::mt19937 random(100 + t);
      try {
        for (int batch = 0; batch < 150; ++batch) {
          std::vector<uint32_t> ids(1 + random() % 1024);
          for (uint32_t &id : ids) id = random() % 200'000;
          f.stage(ids, batch % 2 ? SparseRowUse::Decode : SparseRowUse::Prefill);
        }
      } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        failures.fetch_add(1);
      }
    });
  for (std::thread &thread : stagers) thread.join();
  stop = true;
  prefetcher.join();
  observer.join();
  f.store->drainPrefetch();
  require(!failures.load() && !f.store->stats().poisoned, "concurrent stages failed");
}

// A write to the opened file is a change, a new file at its path is not.
void keepsTheSourceIdentity(const std::filesystem::path &directory) {
  const auto path = directory / "handoff.bin";
  splash::test::writeFile(path, randomBytes(kOffset + 8 * rowBytes, 31));
  const auto source = std::make_shared<WeightSource>(path);
  source->checkUnchanged();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const int writer = open(path.c_str(), O_WRONLY);
  const uint8_t changed = 7;
  require(writer >= 0 && pwrite(writer, &changed, 1, kOffset) == 1, "write after the source was opened");
  close(writer);
  rejects([&] { openRowReader(source)->checkUnchanged(); }, "written while",
          "a write after the source was opened was accepted");
  const auto original = directory / "handoff-original.bin";
  splash::test::writeFile(original, randomBytes(kOffset + 8 * rowBytes, 32));
  const auto unchanged = std::make_shared<WeightSource>(original);
  const auto replacement = directory / "handoff-replacement.bin";
  splash::test::writeFile(replacement, randomBytes(kOffset + 8 * rowBytes, 33));
  std::filesystem::rename(replacement, original);
  openRowReader(unchanged)->checkUnchanged();
}

// The production reader reads the file it was given open, uncached: a write
// to it poisons, a new file at its path changes nothing, a truncation fails.
void readsAnOpenFile(const std::filesystem::path &directory) {
  const auto path = directory / "table.bin";
  const uint64_t rows = 4096;
  const std::vector<uint8_t> bytes = randomBytes(kOffset + rows * rowBytes, 5);
  splash::test::writeFile(path, bytes);
  SparseRowStore store(tableOf(rows), openRowReader(std::make_shared<WeightSource>(path)),
                       optionsOf(bytesFor(1024, 64), 2, 64));
  const auto check = [&](const std::vector<uint32_t> &ids) {
    std::vector<uint8_t> staged(ids.size() * rowBytes);
    std::vector<uint32_t> slots(ids.size());
    store.stage(ids, staged, slots, SparseRowUse::Decode);
    for (size_t i = 0; i < ids.size(); ++i)
      require(std::memcmp(staged.data() + uint64_t{slots[i]} * rowBytes,
                          bytes.data() + kOffset + uint64_t{ids[i]} * rowBytes, rowBytes) == 0,
              "the file's row was staged wrong");
  };
  check({0, 4095, 17, 17, 2048});
  require(!store.stats().uses[1].cachedReadRows && !store.stats().fileCache,
          "an uncached file's rows were read through the file cache");
  const auto replacement = directory / "replacement.bin";
  splash::test::writeFile(replacement, randomBytes(bytes.size(), 6));
  std::filesystem::rename(replacement, path);
  check({1, 4094, 3000}); // still the file that was opened
  // The path names another file now, so the write needs a second fixture.
  const auto second = directory / "second.bin";
  splash::test::writeFile(second, bytes);
  SparseRowStore written(tableOf(rows), openRowReader(std::make_shared<WeightSource>(second)),
                         optionsOf(bytesFor(1024, 64), 2, 64));
  std::this_thread::sleep_for(std::chrono::milliseconds(10)); // a distinct modification time
  const int writer = open(second.c_str(), O_WRONLY);
  const uint8_t value = 1;
  require(writer >= 0 && pwrite(writer, &value, 1, 0) == 1, "write the table fixture");
  close(writer);
  std::vector<uint8_t> staged(rowBytes);
  std::vector<uint32_t> slots(1);
  const std::vector<uint32_t> one{3};
  rejects([&] { written.stage(one, staged, slots, SparseRowUse::Decode); }, "written while",
          "a written file was read");
  // A file cut short after it was opened.
  const auto third = directory / "third.bin";
  splash::test::writeFile(third, bytes);
  SparseRowStore truncated(tableOf(rows), openRowReader(std::make_shared<WeightSource>(third)),
                           optionsOf(bytesFor(1024, 64), 2, 64));
  require(truncate(third.c_str(), off_t(kOffset + 10 * rowBytes)) == 0, "truncate the table fixture");
  const std::vector<uint32_t> late{4000};
  rejects([&] { truncated.stage(late, staged, slots, SparseRowUse::Decode); }, "truncated weight file",
          "a row past a truncated file was read");
  require(truncated.stats().poisoned, "a truncated file did not poison its store");
}

// The host is sampled before and after, so that a change of its pressure meanwhile fails nothing.
void readsThroughTheFileCache(const std::filesystem::path &directory) {
  const auto path = directory / "cached.bin";
  const uint64_t rows = 3 * 4096 / 64 + 5;
  const std::vector<uint8_t> bytes = randomBytes(kOffset + rows * rowBytes, 13);
  splash::test::writeFile(path, bytes);
  for (const TableFileCache mode : {TableFileCache::On, TableFileCache::Auto}) {
    const std::unique_ptr<RowReader> reader =
        openRowReader(std::make_shared<WeightSource>(path), mode, tableOf(rows));
    require(reader->cachedSpans() && reader->cachedSpans()->bytes() == rows * rowBytes,
            "a reader of the file cache reported other bytes than its table's");
    const auto allows = [mode](const std::optional<FileCacheSample> &host) {
      return host && host->normalPressure && (mode == TableFileCache::On || fileCacheRoom(*host));
    };
    std::atomic<uint64_t> wrong{0}, cached{0};
    std::vector<std::thread> threads;
    const std::optional<FileCacheSample> before = sampleFileCache();
    for (uint32_t t = 0; t < 4; ++t)
      threads.emplace_back([&, t] {
        std::vector<uint8_t> row(rowBytes);
        for (uint64_t id = t; id < rows; id += 4) {
          if (reader->read(kOffset + id * rowBytes, row) == WeightReads::Cached) cached.fetch_add(1);
          if (std::memcmp(row.data(), bytes.data() + kOffset + id * rowBytes, rowBytes)) wrong.fetch_add(1);
        }
      });
    for (std::thread &thread : threads) thread.join();
    const std::optional<FileCacheSample> after = sampleFileCache();
    require(!wrong.load(), "a row read through the file cache differs from the file's");
    // Reads within one sampling interval follow its sample.
    const CachedSpansStats spans = reader->cachedSpans()->stats();
    require(spans.samples > 0, "a reader of the file cache never sampled the host");
    if (spans.samples == 1)
      require(spans.cached ? cached.load() > 0 : !cached.load(),
              "a reader of the file cache read other than its one sample of the host allowed");
    if (allows(before) && allows(after))
      require(cached.load() > 0, "a reader of the file cache read no row through it on a host with room");
    if (!before && !after)
      require(!cached.load(), "a reader of the file cache read through it on a host it cannot sample");
  }
}

// Rows that straddle block boundaries, and a short last block.
void readsRowsAcrossBlocks(const std::filesystem::path &directory) {
  const auto path = directory / "blocks.bin";
  const uint64_t rows = 3 * 4096 / 64 + 5; // past three 4 KiB blocks, ending inside a fourth
  const std::vector<uint8_t> bytes = randomBytes(kOffset + rows * rowBytes, 9);
  splash::test::writeFile(path, bytes);
  const std::unique_ptr<RowReader> reader = openRowReader(std::make_shared<WeightSource>(path));
  std::atomic<uint64_t> wrong{0};
  std::vector<std::thread> threads;
  for (uint32_t t = 0; t < 4; ++t)
    threads.emplace_back([&, t] {
      std::vector<uint8_t> row(rowBytes);
      for (uint64_t id = t; id < rows; id += 4) {
        if (reader->read(kOffset + id * rowBytes, row) != WeightReads::Uncached) wrong.fetch_add(1);
        if (std::memcmp(row.data(), bytes.data() + kOffset + id * rowBytes, rowBytes)) wrong.fetch_add(1);
      }
    });
  for (std::thread &thread : threads) thread.join();
  require(!wrong.load(), "a row read across aligned blocks differs from the file's");
}

void stagesMultiPlaneRowsInPlaneMajorOrder() {
  struct MultiPlaneReader final : RowReader {
    uint64_t rows = 64;
    uint32_t failPlane = 99;
    std::atomic<uint32_t> failures{0};
    std::mutex orderMutex;
    std::vector<std::pair<uint32_t, uint64_t>> order;

    WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
      const uint64_t id = offset / rowBytes;
      for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t((id * 17 + i) & 0xff);
      return WeightReads::Uncached;
    }
    uint32_t planesPerRow() const noexcept override { return 3; }
    WeightReads readPlane(uint64_t offset, uint32_t plane, std::span<uint8_t> rowScratch) override {
      const uint64_t id = offset / rowBytes;
      {
        const std::lock_guard lock(orderMutex);
        order.emplace_back(plane, id);
      }
      if (plane == failPlane) {
        failures.fetch_add(1, std::memory_order_relaxed);
        throw SparseRowError("injected plane read failure");
      }
      const size_t p0 = rowBytes / 2;
      const size_t p1 = rowBytes / 4;
      const size_t p2 = rowBytes - p0 - p1;
      const size_t start = plane == 0 ? 0 : (plane == 1 ? p0 : p0 + p1);
      const size_t len = plane == 0 ? p0 : (plane == 1 ? p1 : p2);
      for (size_t i = 0; i < len; ++i) rowScratch[start + i] = uint8_t((id * 17 + start + i) ^ (plane + 1));
      return WeightReads::Cached;
    }
    void assembleRow(uint64_t /*offset*/, std::span<uint8_t> rowScratch) const override {
      const size_t p0 = rowBytes / 2;
      const size_t p1 = rowBytes / 4;
      for (size_t i = 0; i < rowBytes; ++i) {
        const uint32_t plane = i < p0 ? 0 : (i < p0 + p1 ? 1 : 2);
        rowScratch[i] ^= uint8_t(plane + 1);
      }
    }
    void checkUnchanged() override {}
    uint64_t size() const override { return rows * rowBytes; }
  };

  // Single reader: verify strict plane-major order (all plane 0, then all plane 1, then all plane 2).
  {
    auto reader = std::make_unique<MultiPlaneReader>();
    auto *raw = reader.get();
    SparseRowStore store({.name = "ple-mp", .rows = 64, .rowBytes = rowBytes, .offset = 0}, std::move(reader),
                         {.cacheBytes = SparseRowStore::cacheBytesFor(16, rowBytes) + SparseRowStore::workingBytes(rowBytes, 4, 8),
                          .readers = std::make_shared<SsdReaders>(1),
                          .prefetchRows = 4,
                          .stageRows = 8});
    const std::array<uint32_t, 4> ids{7, 2, 11, 5};
    std::vector<uint8_t> staged(ids.size() * rowBytes);
    std::vector<uint32_t> slots(ids.size());
    const SparseRowStageResult result = store.stage(ids, staged, slots, SparseRowUse::Decode);
    require(result.readRows == 4 && result.cachedRows == 4, "multi-plane cached row count mismatch");
    require(store.stats().readBytes == 4 * rowBytes, "multi-plane readBytes should count each row once");
    require(raw->order.size() == 12, "expected 4 rows * 3 planes");
    for (size_t i = 0; i < 12; ++i)
      require(raw->order[i].first == i / 4, "multi-plane stage did not dispatch in plane-major order");
    for (size_t r = 0; r < ids.size(); ++r) {
      for (size_t i = 0; i < rowBytes; ++i)
        require(staged[slots[r] * rowBytes + i] == uint8_t((ids[r] * 17 + i) & 0xff),
                "multi-plane assembled row mismatch");
    }
  }

  // Concurrent readers + plane failure poisons cleanly.
  {
    auto reader = std::make_unique<MultiPlaneReader>();
    reader->failPlane = 2;
    SparseRowStore store({.name = "ple-mp-fail", .rows = 64, .rowBytes = rowBytes, .offset = 0}, std::move(reader),
                         {.cacheBytes = SparseRowStore::cacheBytesFor(16, rowBytes) + SparseRowStore::workingBytes(rowBytes, 4, 8),
                          .readers = std::make_shared<SsdReaders>(4),
                          .prefetchRows = 4,
                          .stageRows = 8});
    const std::array<uint32_t, 3> ids{1, 2, 3};
    std::vector<uint8_t> staged(ids.size() * rowBytes);
    std::vector<uint32_t> slots(ids.size());
    bool threw = false;
    try {
      static_cast<void>(store.stage(ids, staged, slots, SparseRowUse::Decode));
    } catch (const SparseRowError &) {
      threw = true;
    }
    require(threw, "multi-plane failure did not throw SparseRowError");
    require(store.stats().cachedRows == 0, "failed multi-plane stage cached partial rows");
  }
}

} // namespace

int main() {
  try {
    // Before any store freed memory the allocator could hand a later one
    // back already resident, which the footprint would not count again.
    rowBytes = 90;
    commitTakesTheCacheMemory();
    for (const uint32_t width : {90u, 170u}) {
      rowBytes = width;
      const splash::test::TemporaryDirectory directory("sparse-row-store");
      cacheBytesHoldTheirRows();
      stagesExactRowsOnce();
      evictsLeastRecentlyUsed();
      retriesOnceThenPoisons();
      aWrittenSourcePoisons();
      aWriteDuringReadsCachesNothing();
      rejectsBadCallsWithoutPoison();
      stagesWithoutReaders();
      stagesWhileReadersAreBlocked();
      findsRowsReadAheadBeforeTheirPrefetchEnds();
      boundsQueuedPrefetch();
      skipsRowsInFlight();
      tearsDownWithAPrefetchInFlight();
      dropsAFailedPrefetch();
      concurrentUse();
      countsReadsThroughTheFileCache(directory.path());
      readsAnOpenFile(directory.path());
      readsRowsAcrossBlocks(directory.path());
      readsThroughTheFileCache(directory.path());
      keepsTheSourceIdentity(directory.path());
      stagesMultiPlaneRowsInPlaneMajorOrder();
    }
  } catch (const std::exception &error) {
    std::cerr << "sparse row store test failed at " << rowBytes << "-byte rows: " << error.what() << '\n';
    return 1;
  }
  std::cout << "sparse row store tests passed (90- and 170-byte rows)\n";
  return 0;
}
