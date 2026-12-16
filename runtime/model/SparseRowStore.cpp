#include "model/SparseRowStore.hpp"
#include "model/WeightSource.hpp"
#include "AwakeClock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/qos.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace splash::model {

void SparseRowTable::validate() const {
  if (!rows || !rowBytes) throw std::invalid_argument("streamed table " + name + " has no rows");
  if (rowBytes > kSparseRowMaximumBytes)
    throw std::invalid_argument("streamed table " + name + " has rows wider than the store takes");
  // Row ids travel as 32-bit values (the GPU's index buffers and the
  // staging slots); a wider table needs a wider ABI.
  if (rows > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("streamed table " + name + " has more rows than 32-bit ids address");
  if (rows > (std::numeric_limits<uint64_t>::max() - offset) / rowBytes)
    throw std::invalid_argument("streamed table " + name + " ends past the largest file offset");
}

namespace {

// Latencies count the time the Mac is awake, as the runtime's every duration.
using Clock = AwakeClock;
constexpr uint32_t kNoSlot = std::numeric_limits<uint32_t>::max();
// A row reads as the aligned blocks it lies in, whatever its width.
static_assert(kSparseRowMaximumBytes <= kBlockReadBytes);

// Reads the source a table's metadata was parsed from, as it was opened
// (WeightSource): a new file at its path changes nothing, and a write to it
// is a change. An uncached row reads as the aligned blocks it lies in
// (SourceRead::Blocks): on a TB5 NVMe (M5 Max) a cold row's read takes about
// 0.3 ms so, against 0.6-0.8 ms at its own offset; a resident page is copied
// as before. The source reads uncached (its descriptor has F_NOCACHE), so a
// warm pass (SparseRowStoreOptions::warmBytes) reads the table into the file
// cache ahead of the rows where the host has room for it. With the file cache
// on or auto, a row also reads through it, on the source opened again, as
// its spans allow (CachedSpans).
class SourceRowReader final : public RowReader {
public:
  SourceRowReader(std::shared_ptr<const WeightSource> source, TableFileCache fileCache, const SparseRowTable &table)
      : source_(std::move(source)),
        cached_(fileCache == TableFileCache::Off ? nullptr : reopenWeightSource(*source_, WeightReads::Cached)) {
    if (cached_)
      spans_.emplace(std::vector{CachedSpans::Span{cached_.get(), table.offset, table.rows * table.rowBytes}},
                     fileCache);
  }
  ~SourceRowReader() override {
    if (map_) munmap(map_, source_->bytes());
    if (warmFile_ >= 0) close(warmFile_);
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
  // Reads through a descriptor of its own without F_NOCACHE, opened once by
  // the source's path and held to the file the source opened, and maps what
  // it read.
  bool warm(uint64_t offset, uint64_t bytes) override {
    if (!openWarm()) return false;
    while (bytes) {
      const ssize_t count = pread(warmFile_, warmBuffer_.get(), size_t(std::min(bytes, kWarmBufferBytes)),
                                  off_t(offset));
      if (count <= 0) return false;
      hold(offset, uint64_t(count));
      offset += uint64_t(count);
      bytes -= uint64_t(count);
    }
    return true;
  }
  [[nodiscard]] std::optional<bool> resident(uint64_t offset) override {
    if (!openWarm() || !map_) return std::nullopt;
    char state = 0;
    if (mincore(map_ + offset / page_ * page_, 1, &state)) return std::nullopt;
    return (state & MINCORE_INCORE) != 0;
  }
  uint64_t warmMissing(uint64_t offset, uint64_t bytes, const std::function<uint64_t()> &room) override {
    if (!openWarm() || !map_) return 0;
    // The states of a window's pages at a time, and of them each run of
    // missing pages, no longer than `room` gives it or a read of the pass.
    constexpr uint64_t kWindowPages = uint64_t{1} << 16;
    const std::unique_ptr<char[]> states = std::make_unique_for_overwrite<char[]>(kWindowPages);
    const uint64_t firstPage = offset / page_, endPage = (offset + bytes + page_ - 1) / page_;
    uint64_t read = 0;
    for (uint64_t window = firstPage; window < endPage; window += kWindowPages) {
      const uint64_t pages = std::min(kWindowPages, endPage - window);
      const uint64_t windowBytes = std::min(pages * page_, source_->bytes() - window * page_);
      if (mincore(map_ + window * page_, windowBytes, states.get())) return read;
      for (uint64_t page = 0; page < pages;) {
        if (states[page] & MINCORE_INCORE) {
          ++page;
          continue;
        }
        const uint64_t most = std::min(room(), kWarmBufferBytes);
        if (!most) return read;
        uint64_t end = page + 1;
        while (end < pages && !(states[end] & MINCORE_INCORE) && (end - page + 1) * page_ <= most) ++end;
        const uint64_t from = std::max(offset, (window + page) * page_);
        const uint64_t to = std::min(offset + bytes, (window + end) * page_);
        if (!warm(from, to - from)) return read;
        read += to - from;
        page = end;
      }
    }
    return read;
  }

private:
  static constexpr uint64_t kWarmBufferBytes = uint64_t{8} << 20;

  // The warming descriptor and a read-only mapping of the file, both made on
  // the first use: false where the file at the source's path is no longer the
  // one the source opened. Without the mapping (mmap failed) the pass still
  // reads the table into the file cache; the store then cannot tell which
  // pages left it.
  bool openWarm() {
    if (warmFailed_ || warmFile_ >= 0) return !warmFailed_;
    warmFile_ = open(source_->path().c_str(), O_RDONLY | O_CLOEXEC);
    struct stat state{};
    const std::array<int64_t, 5> identity = source_->identity();
    if (warmFile_ < 0 || fstat(warmFile_, &state) || int64_t(state.st_dev) != identity[0] ||
        int64_t(state.st_ino) != identity[1]) {
      if (warmFile_ >= 0) close(warmFile_);
      warmFile_ = -1;
      warmFailed_ = true;
      return false;
    }
    warmBuffer_ = std::make_unique_for_overwrite<uint8_t[]>(kWarmBufferBytes);
    void *const map = mmap(nullptr, source_->bytes(), PROT_READ, MAP_SHARED, warmFile_, 0);
    if (map != MAP_FAILED) map_ = static_cast<uint8_t *>(map);
    return true;
  }
  // Maps the pages that hold [offset, offset + bytes), which a read just
  // brought into the file cache, into the process, without reading through
  // the mapping: mlock enters them and munlock leaves them mapped and free to
  // be dropped. A page that cannot be read fails the mlock with an error; an
  // access of the mapping would end the process with SIGBUS instead. A failed
  // mlock (a lock limit) leaves the pages in the file cache as the read did.
  void hold(uint64_t offset, uint64_t bytes) {
    if (!map_) return;
    const uint64_t first = offset / page_ * page_;
    const uint64_t span = std::min(offset + bytes, source_->bytes()) - first;
    if (!mlock(map_ + first, span)) munlock(map_ + first, span);
  }

  std::shared_ptr<const WeightSource> source_, cached_;
  std::optional<CachedSpans> spans_;
  int warmFile_ = -1;
  bool warmFailed_ = false;
  std::unique_ptr<uint8_t[]> warmBuffer_;
  uint8_t *map_ = nullptr;
  const uint64_t page_ = uint64_t(sysconf(_SC_PAGESIZE));
};

uint64_t nanosecondsSince(Clock::time_point start) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

uint64_t indexBuckets(uint64_t rows) noexcept { return std::bit_ceil(std::max<uint64_t>(2 * rows, 2)); }

// Id's bucket of a table of 2^(64 - shift) buckets: the top bits of its
// product with 2^64 over the golden ratio (Fibonacci hashing).
uint64_t hashBucket(uint32_t id, uint32_t shift) noexcept { return (uint64_t{id} * 0x9E3779B97F4A7C15ull) >> shift; }

// The distinct ids of a stage or a prefetch, each with the order it came
// in: an open-addressed table of at least twice as many buckets as ids,
// whose entries carry the epoch they were written in, so begin() empties it
// without clearing it.
class DistinctIds final {
public:
  // Empties the set for up to `count` ids.
  void begin(size_t count) {
    const size_t buckets = std::bit_ceil(std::max<size_t>(2 * count, 2));
    if (ids_.size() < buckets) {
      ids_.assign(buckets, 0);
      orders_.assign(buckets, 0);
      epochs_.assign(buckets, 0);
      epoch_ = 0;
    }
    if (++epoch_ == 0) {
      std::fill(epochs_.begin(), epochs_.end(), 0);
      epoch_ = 1;
    }
    mask_ = buckets - 1;
    shift_ = 64 - uint32_t(std::countr_zero(buckets));
    size_ = 0;
  }
  // The order `id` was first added in, and whether this call added it.
  std::pair<uint32_t, bool> add(uint32_t id) {
    size_t b = size_t(hashBucket(id, shift_));
    while (epochs_[b] == epoch_ && ids_[b] != id) b = (b + 1) & mask_;
    if (epochs_[b] == epoch_) return {orders_[b], false};
    epochs_[b] = epoch_;
    ids_[b] = id;
    orders_[b] = size_++;
    return {orders_[b], true};
  }

private:
  std::vector<uint32_t> ids_, orders_, epochs_;
  uint32_t epoch_ = 0, size_ = 0, shift_ = 0;
  size_t mask_ = 0;
};

} // namespace

uint64_t SparseRowStore::cacheBytesFor(uint64_t rows, uint32_t rowBytes) noexcept {
  if (!rows) return 0;
  // Row bytes, its id, two recency links; buckets of 32-bit slot numbers.
  const uint64_t perRow = uint64_t{rowBytes} + 3 * sizeof(uint32_t);
  if (rows > std::numeric_limits<uint64_t>::max() / 4 / perRow) return std::numeric_limits<uint64_t>::max();
  return rows * perRow + indexBuckets(rows) * sizeof(uint32_t);
}

uint64_t SparseRowStore::workingBytes(uint32_t rowBytes, uint32_t prefetchRows, uint32_t stageRows) noexcept {
  // A prefetched row's bytes, id and destination; a stage's dedupe map (three
  // words in each of twice as many buckets), distinct and missing ids, and
  // its read job's id and destination per row; a reading thread's buffer for
  // a row's widest piece, the row.
  const uint64_t prefetch = uint64_t{prefetchRows} * (uint64_t{rowBytes} + sizeof(uint32_t) + sizeof(uint8_t *));
  const uint64_t stage = uint64_t{stageRows} * (6 * sizeof(uint32_t) + 2 * sizeof(uint32_t) +
                                                sizeof(uint32_t) + sizeof(uint8_t *));
  return prefetch + stage + uint64_t{kSparseRowReadingThreads} * blockReadBufferBytes(rowBytes);
}

uint64_t SparseRowStore::cacheRowsFor(uint64_t cacheBytes, uint32_t rowBytes) noexcept {
  if (!rowBytes) return 0;
  // Slot numbers are 32-bit, one of them reserved.
  uint64_t low = 0, high = std::min<uint64_t>(cacheBytes / rowBytes, std::numeric_limits<uint32_t>::max() - 1);
  while (low < high) {
    const uint64_t middle = low + (high - low + 1) / 2;
    if (cacheBytesFor(middle, rowBytes) <= cacheBytes) low = middle;
    else high = middle - 1;
  }
  return low;
}

struct SparseRowStore::Impl {
  // A prefetch: ids[i]'s row into its own rows, read on the readers
  // (`batch`); `ended` once its rows were cached.
  struct Prefetch final {
    std::vector<uint32_t> ids;
    std::vector<uint8_t> rows;
    std::shared_ptr<SsdReaders::Batch> batch;
    bool ended = false; // under prefetchMutex
  };

  SparseRowTable table;
  std::unique_ptr<RowReader> reader;
  SparseRowStoreOptions options;

  // The cache: slots of rows with their ids, a recency list (head most
  // recent) and an open-addressed index of slot + 1 (0 empty).
  mutable std::mutex cacheMutex;
  uint64_t capacity = 0;
  uint64_t used = 0;
  std::unique_ptr<uint8_t[]> rows;
  std::unique_ptr<uint32_t[]> ids, previous, next, buckets;
  uint64_t bucketMask = 0;
  uint32_t bucketShift = 0;
  uint32_t head = kNoSlot, tail = kNoSlot;
  uint64_t evictions = 0;

  // Stages, which are serialized, and prefetches: the distinct ids of the
  // last of each, and the prefetches not yet stopped or finished, whose rows
  // prefetchingRows count and prefetchingIds hold until they end.
  std::mutex stageMutex;
  DistinctIds distinct;
  std::vector<uint32_t> unique, missing;
  std::vector<uint8_t *> destinations;
  std::mutex prefetchMutex;
  DistinctIds prefetchDistinct;
  std::vector<std::shared_ptr<Prefetch>> prefetching;
  uint64_t prefetchingRows = 0;
  std::unordered_set<uint32_t> prefetchingIds;

  // Failure.
  std::atomic<bool> poisoned{false};
  mutable std::mutex failureMutex;
  std::string failure;

  // Statistics.
  struct UseCounters final {
    std::atomic<uint64_t> stages{0}, requested{0}, unique{0}, hits{0}, read{0};
    std::atomic<uint64_t> readStages{0}, cachedStages{0}, cachedRead{0};
    LatencyHistogram latency;
  };
  std::array<UseCounters, kSparseRowUses> uses;
  std::atomic<uint64_t> readBytes{0}, readRetries{0}, readErrors{0};
  std::atomic<uint64_t> prefetchRequested{0}, prefetchRead{0}, prefetchDropped{0};
  LatencyHistogram readLatency;

  // The warm pass and the checks after it (SparseRowStoreOptions::warmBytes):
  // their thread, which the store's end stops, the pass's progress, and what
  // the checks found and read again. warmMutex guards warmEnded and the
  // thread's waits.
  std::thread warmThread;
  std::atomic<bool> warmStop{false};
  // Set once commit() waited warmWait for the pass: its reads then keep
  // clear of the steps' stages, as the re-reads do (warmRoom).
  std::atomic<bool> warmYields{false};
  std::mutex warmMutex;
  std::condition_variable warmChanged;
  bool warmEnded = false;
  uint64_t warmBytes = 0;
  std::atomic<uint64_t> warmed{0}, warmNanoseconds{0};
  std::atomic<uint64_t> warmResident{0}, rewarms{0}, rewarmedBytes{0};
  // When the last stage began and how many ended, which the warming
  // thread's reads keep clear of (warmRoom), and the count at its last read
  // between stages.
  std::atomic<uint64_t> stageBegan{0}, stagesEnded{0};
  uint64_t warmPaced = 0;

  Impl(SparseRowTable table, std::unique_ptr<RowReader> reader, SparseRowStoreOptions options)
      : table(std::move(table)), reader(std::move(reader)), options(std::move(options)) {}

  [[nodiscard]] uint8_t *slotRow(uint32_t slot) const noexcept { return rows.get() + uint64_t{slot} * table.rowBytes; }
  [[nodiscard]] uint64_t bucketOf(uint32_t id) const noexcept { return hashBucket(id, bucketShift); }

  void allocate(uint64_t cacheBytes) {
    const uint64_t working = workingBytes(table.rowBytes, options.prefetchRows, options.stageRows);
    capacity = cacheBytes > working ? cacheRowsFor(cacheBytes - working, table.rowBytes) : 0;
    if (!capacity) throw std::invalid_argument("the row cache holds no row of " + table.name);
    const uint64_t bucketCount = indexBuckets(capacity);
    bucketMask = bucketCount - 1;
    bucketShift = 64 - uint32_t(std::countr_zero(bucketCount));
    rows = std::make_unique_for_overwrite<uint8_t[]>(capacity * table.rowBytes);
    ids = std::make_unique_for_overwrite<uint32_t[]>(capacity);
    previous = std::make_unique_for_overwrite<uint32_t[]>(capacity);
    next = std::make_unique_for_overwrite<uint32_t[]>(capacity);
    buckets = std::make_unique<uint32_t[]>(bucketCount);
  }

  // Reads the table once into the file cache on a thread of its own, in
  // chunks, until it ends, the reader cannot, or the store goes; commit()
  // waits for it. It runs at the QoS of a step's reads, at which it reads
  // about 1.7 GiB a second from a TB5 NVMe on an M5 Max: 6.5 s for Qwen4's
  // IQ4_NL table and 11.5 s for its Q8_0 one. At utility QoS the system
  // holds it to a few MiB a second whenever anything else reads. A request
  // served during the pass would decode at half its speed, its rows waiting
  // behind the pass's reads, which is why the engine is not ready before it
  // ended; on a drive so slow that commit() stopped waiting (warmWait), the
  // rest of the pass reads between the steps' stages (warmRoom). A table the
  // pass read whole is then kept (keepWarm).
  void startWarm() {
    const uint64_t bytes = table.rows * table.rowBytes;
    if (!options.warmBytes || bytes > options.warmBytes) return;
    warmBytes = bytes;
    warmThread = std::thread([this, bytes] {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
      const auto started = Clock::now();
      uint64_t at = 0;
      while (at < bytes && !warmStop.load(std::memory_order_relaxed)) {
        const uint64_t room = warmYields.load(std::memory_order_relaxed) ? warmRoom() : kWarmChunkBytes;
        const uint64_t count = std::min(room, bytes - at);
        if (!count || !reader->warm(table.offset + at, count)) break;
        at += count;
        warmed.fetch_add(count, std::memory_order_relaxed);
        warmNanoseconds.store(nanosecondsSince(started), std::memory_order_relaxed);
      }
      if (at >= bytes) warmResident.store(bytes, std::memory_order_relaxed);
      {
        const std::lock_guard lock(warmMutex);
        warmEnded = true;
      }
      warmChanged.notify_all();
      if (at >= bytes) keepWarm(bytes);
    });
  }

  // Waits on the warming thread; true once the store goes.
  [[nodiscard]] bool warmWait(std::chrono::milliseconds time) {
    std::unique_lock lock(warmMutex);
    return warmChanged.wait_until(lock, Clock::now() + time,
                                  [this] { return warmStop.load(std::memory_order_relaxed); });
  }

  // Keeps a warmed table in memory. The system drops file-cache pages when
  // another process needs memory, mapped ones last: on a 128 GB M5 Max with
  // other model servers starting, a table only the cache held was gone
  // within minutes of each start, a mapped one after some of them. So every
  // warmCheck the store asks whether kWarmSamples pages of the table, chosen
  // at random, are in memory, and reads the missing ones again once one is
  // not. A re-read keeps clear of the steps' stages (warmRoom) and waits
  // while the system reports critical pressure: under critical the Mac has no
  // room for the table's pages at all, and a re-read then only contends with
  // the engine's memory claims. Warning does not wait: under it the pages
  // would otherwise stay cold every check, and a cold Qwen4 PLE stage takes
  // 1.1-1.4 ms a decode cycle against 0.2 ms of resident ones, so the table
  // reads again at the re-read's own backoff. A table dropped again
  // soon after a re-read is one the Mac has no room for: each re-read then
  // waits twice as many checks as the last, up to kWarmRestChecks, and a
  // table that stayed in memory that long starts over.
  void keepWarm(uint64_t bytes) {
    constexpr uint32_t kWarmSamples = 512, kWarmRestChecks = 32;
    std::mt19937_64 random(table.rows);
    std::uniform_int_distribution<uint64_t> sampleAt(0, bytes - 1);
    uint32_t rest = 0, checks = 0; // checks a re-read waits after the last one, and checks since it
    while (!warmWait(options.warmCheck)) {
      uint32_t in = 0;
      for (uint32_t sample = 0; sample < kWarmSamples; ++sample) {
        const std::optional<bool> resident = reader->resident(table.offset + sampleAt(random));
        if (!resident) return;
        in += *resident;
      }
      checks = std::min(checks + 1, kWarmRestChecks + 1);
      if (in == kWarmSamples) {
        warmResident.store(bytes, std::memory_order_relaxed);
        if (checks > kWarmRestChecks) rest = 0;
        continue;
      }
      warmResident.store(bytes / kWarmSamples * in, std::memory_order_relaxed);
      if (checks <= rest || options.pressureLevel.value_or(systemPressureLevel()) >=
                                DISPATCH_MEMORYPRESSURE_CRITICAL)
        continue;
      const uint64_t read = reader->warmMissing(table.offset, bytes, [this] { return warmRoom(); });
      rewarms.fetch_add(1, std::memory_order_relaxed);
      rewarmedBytes.fetch_add(read, std::memory_order_relaxed);
      rest = std::clamp<uint32_t>(rest * 2, 1, kWarmRestChecks);
      checks = 0;
    }
  }
  // The bytes the warming thread may read next, once it may; 0 once the
  // store goes. A stage whose rows wait behind such a read takes several
  // times as long: on an M5 Max a Qwen4 decode stage of cold rows took
  // 1.2 ms alone and 1.9-3.3 ms beside a pass, however short its reads. So
  // with no step running (no stage in the last kWarmQuietNanoseconds) it
  // reads a chunk of the pass, and while steps run one short read after each
  // stage's end, when the next stage is a step's GPU time away: about
  // 140 MiB a second beside a decode stream.
  static constexpr uint64_t kWarmChunkBytes = uint64_t{8} << 20;
  static constexpr uint64_t kWarmPacedBytes = uint64_t{2} << 20;
  static constexpr uint64_t kWarmQuietNanoseconds = 250'000'000;
  [[nodiscard]] uint64_t warmRoom() {
    while (!warmStop.load(std::memory_order_relaxed)) {
      if (const std::unique_lock stage(stageMutex, std::try_to_lock); stage) {
        if (uint64_t(Clock::now().time_since_epoch().count()) - stageBegan.load(std::memory_order_relaxed) >=
            kWarmQuietNanoseconds)
          return kWarmChunkBytes;
        if (const uint64_t ended = stagesEnded.load(std::memory_order_relaxed); ended != warmPaced) {
          warmPaced = ended;
          return kWarmPacedBytes;
        }
      }
      if (warmWait(std::chrono::milliseconds(1))) break;
    }
    return 0;
  }
  // The system's memory pressure level (kern.memorystatus_vm_pressure_level):
  // DISPATCH_MEMORYPRESSURE_NORMAL (1), _WARN (2) or _CRITICAL (4); normal
  // where the kernel will not say. keepWarm waits its re-reads under critical
  // only (SparseRowStoreOptions::pressureLevel).
  [[nodiscard]] static uint32_t systemPressureLevel() {
    uint32_t level = DISPATCH_MEMORYPRESSURE_NORMAL;
    size_t size = sizeof level;
    if (!sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0)) return level;
    return DISPATCH_MEMORYPRESSURE_NORMAL;
  }

  // Cache operations, under cacheMutex.
  [[nodiscard]] uint32_t find(uint32_t id) const noexcept {
    for (uint64_t b = bucketOf(id);; b = (b + 1) & bucketMask) {
      const uint32_t entry = buckets[b];
      if (!entry) return kNoSlot;
      if (ids[entry - 1] == id) return entry - 1;
    }
  }
  void unlink(uint32_t slot) noexcept {
    const uint32_t before = previous[slot], after = next[slot];
    (before == kNoSlot ? head : next[before]) = after;
    (after == kNoSlot ? tail : previous[after]) = before;
  }
  void pushFront(uint32_t slot) noexcept {
    previous[slot] = kNoSlot;
    next[slot] = head;
    (head == kNoSlot ? tail : previous[head]) = slot;
    head = slot;
  }
  void touch(uint32_t slot) noexcept {
    if (head == slot) return;
    unlink(slot);
    pushFront(slot);
  }
  // Removes `id`'s bucket, shifting the probe run after it back.
  void erase(uint32_t id) noexcept {
    uint64_t hole = bucketOf(id);
    while (ids[buckets[hole] - 1] != id) hole = (hole + 1) & bucketMask;
    for (uint64_t probe = (hole + 1) & bucketMask;; probe = (probe + 1) & bucketMask) {
      const uint32_t entry = buckets[probe];
      if (!entry) break;
      const uint64_t home = bucketOf(ids[entry - 1]);
      // The entry may move to the hole when its home is not in (hole, probe].
      if (((probe - home) & bucketMask) >= ((probe - hole) & bucketMask)) {
        buckets[hole] = entry;
        hole = probe;
      }
    }
    buckets[hole] = 0;
  }
  void insert(uint32_t id, const uint8_t *bytes) noexcept {
    if (const uint32_t slot = find(id); slot != kNoSlot) {
      touch(slot);
      return;
    }
    uint32_t slot;
    if (used < capacity) {
      slot = uint32_t(used++);
    } else {
      slot = tail;
      unlink(slot);
      erase(ids[slot]);
      ++evictions;
    }
    ids[slot] = id;
    std::memcpy(slotRow(slot), bytes, table.rowBytes);
    uint64_t b = bucketOf(id);
    while (buckets[b]) b = (b + 1) & bucketMask;
    buckets[b] = slot + 1;
    pushFront(slot);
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

  // Runs on the thread that read a prefetch's last row: its rows enter the
  // cache once the source is unchanged since they were read, but a row that
  // could not be read, a hint, is dropped; a written source poisons the
  // store for the next stage.
  void endPrefetch(Prefetch &prefetch, const SsdReaders::Batch &batch) {
    count(batch.tally());
    try {
      reader->checkUnchanged();
    } catch (const std::exception &error) {
      poison(error.what());
    }
    uint64_t read = 0;
    if (!poisoned.load(std::memory_order_acquire)) {
      const std::lock_guard lock(cacheMutex);
      for (size_t index = 0; index < prefetch.ids.size(); ++index)
        if (!batch.failed(index)) {
          insert(prefetch.ids[index], prefetch.rows.data() + index * table.rowBytes);
          ++read;
        }
    }
    prefetchRead.fetch_add(read, std::memory_order_relaxed);
    prefetchDropped.fetch_add(prefetch.ids.size() - read, std::memory_order_relaxed);
    const std::lock_guard lock(prefetchMutex);
    prefetch.ended = true;
    prefetchingRows -= prefetch.ids.size();
    for (const uint32_t id : prefetch.ids) prefetchingIds.erase(id);
  }

  // The prefetches in flight; forgets those that ended, whose readers no
  // longer run them.
  std::vector<std::shared_ptr<Prefetch>> inFlight() {
    const std::lock_guard lock(prefetchMutex);
    std::erase_if(prefetching, [](const std::shared_ptr<Prefetch> &prefetch) { return prefetch->ended; });
    return prefetching;
  }

  // Finishes the prefetches in flight here and on the readers.
  void adoptPrefetches() {
    for (const std::shared_ptr<Prefetch> &prefetch : inFlight()) options.readers->finish(*prefetch->batch);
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
  impl_->startWarm();
}

SparseRowStore::~SparseRowStore() {
  {
    const std::lock_guard lock(impl_->warmMutex);
    impl_->warmStop.store(true, std::memory_order_relaxed);
  }
  impl_->warmChanged.notify_all();
  if (impl_->warmThread.joinable()) impl_->warmThread.join();
  // A prefetch's rows enter the cache, which goes with the store.
  for (const std::shared_ptr<Impl::Prefetch> &prefetch : impl_->inFlight())
    impl_->options.readers->stop(*prefetch->batch);
}

const SparseRowTable &SparseRowStore::table() const noexcept { return impl_->table; }

uint64_t SparseRowStore::committedBytes() const noexcept {
  return cacheBytesFor(impl_->capacity, impl_->table.rowBytes) +
         workingBytes(impl_->table.rowBytes, impl_->options.prefetchRows, impl_->options.stageRows);
}

void SparseRowStore::commit() {
  Impl &s = *impl_;
  {
    const std::lock_guard lock(s.cacheMutex);
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    // A byte of each page the array spans, read and written back: the write
    // gives a page that only a read mapped memory of its own.
    const auto touch = [page](void *array, uint64_t bytes) {
      auto *const values = static_cast<volatile uint8_t *>(array);
      for (uint64_t at = 0; at < bytes; at += page) values[at] = values[at];
      if (bytes) values[bytes - 1] = values[bytes - 1];
    };
    touch(s.rows.get(), s.capacity * s.table.rowBytes);
    for (uint32_t *array : {s.ids.get(), s.previous.get(), s.next.get()}) touch(array, s.capacity * sizeof(uint32_t));
    touch(s.buckets.get(), (s.bucketMask + 1) * sizeof(uint32_t));
  }
  // The warm pass, where there is one, ends first, unless it takes longer
  // than warmWait (Impl::startWarm).
  if (!s.warmThread.joinable()) return;
  std::unique_lock lock(s.warmMutex);
  if (!s.warmChanged.wait_until(lock, Clock::now() + s.options.warmWait, [&s] { return s.warmEnded; }))
    s.warmYields.store(true, std::memory_order_relaxed);
}

SparseRowStageResult SparseRowStore::stage(std::span<const uint32_t> ids, std::span<uint8_t> rows,
                                           std::span<uint32_t> slots, SparseRowUse use, bool adoptPrefetch) {
  Impl &s = *impl_;
  const std::lock_guard stageLock(s.stageMutex);
  const auto started = Clock::now();
  s.stageBegan.store(uint64_t(started.time_since_epoch().count()), std::memory_order_relaxed);
  const struct Ended final {
    std::atomic<uint64_t> &stages;
    ~Ended() { stages.fetch_add(1, std::memory_order_relaxed); }
  } ended{s.stagesEnded};
  const uint32_t rowBytes = s.table.rowBytes;
  if (slots.size() < ids.size() || rows.size() / rowBytes < ids.size())
    throw std::invalid_argument("staging of " + s.table.name + " is smaller than its rows");
  if (ids.size() > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("too many rows staged at once");
  if (s.poisoned.load(std::memory_order_acquire)) s.throwPoisoned();
  if (adoptPrefetch) s.adoptPrefetches();
  if (s.poisoned.load(std::memory_order_acquire)) s.throwPoisoned();
  try {
    s.reader->checkUnchanged();
  } catch (const std::exception &error) {
    s.poison(error.what());
    s.throwPoisoned();
  }

  // Distinct ids, in order of first use.
  s.distinct.begin(ids.size());
  s.unique.clear();
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint32_t id = ids[i];
    if (id >= s.table.rows)
      throw SparseRowError("row " + std::to_string(id) + " is past the end of " + s.table.name);
    const auto [order, added] = s.distinct.add(id);
    if (added) s.unique.push_back(id);
    slots[i] = order;
  }

  // Cached rows are copied out while the cache cannot evict them.
  s.missing.clear();
  {
    const std::lock_guard lock(s.cacheMutex);
    for (uint32_t u = 0; u < s.unique.size(); ++u) {
      const uint32_t slot = s.find(s.unique[u]);
      if (slot == kNoSlot) {
        s.missing.push_back(u);
        continue;
      }
      std::memcpy(rows.data() + uint64_t{u} * rowBytes, s.slotRow(slot), rowBytes);
      s.touch(slot);
    }
  }

  // Rows read through the file cache (RowReader::read).
  std::atomic<uint32_t> cachedRows{0};
  if (!s.missing.empty()) {
    s.destinations.clear();
    for (const uint32_t u : s.missing) s.destinations.push_back(rows.data() + uint64_t{u} * rowBytes);
    // No reader writes into `rows` once the reads returned.
    SsdReaders::Tally tally;
    try {
      s.options.readers->run(
          s.missing.size(),
          [&](size_t index) {
            if (s.readRow(s.unique[s.missing[index]], s.destinations[index]) == WeightReads::Cached)
              cachedRows.fetch_add(1, std::memory_order_relaxed);
          },
          &tally);
      s.count(tally);
      s.reader->checkUnchanged();
    } catch (const std::exception &error) {
      s.count(tally);
      s.poison(error.what());
      s.throwPoisoned();
    }
    const std::lock_guard lock(s.cacheMutex);
    for (size_t index = 0; index < s.missing.size(); ++index)
      s.insert(s.unique[s.missing[index]], s.destinations[index]);
  }

  SparseRowStageResult result;
  result.uniqueRows = uint32_t(s.unique.size());
  result.readRows = uint32_t(s.missing.size());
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

void SparseRowStore::prefetch(std::span<const uint32_t> ids) {
  Impl &s = *impl_;
  if (ids.empty() || s.poisoned.load(std::memory_order_acquire)) return;
  const std::lock_guard prefetchLock(s.prefetchMutex);
  s.prefetchRequested.fetch_add(ids.size(), std::memory_order_relaxed);
  // Distinct ids within the table, neither cached nor being read ahead, up
  // to the bound.
  s.prefetchDistinct.begin(ids.size());
  auto prefetch = std::make_shared<Impl::Prefetch>();
  {
    const std::lock_guard lock(s.cacheMutex);
    for (const uint32_t id : ids)
      if (id < s.table.rows && s.prefetchDistinct.add(id).second && s.find(id) == kNoSlot &&
          !s.prefetchingIds.contains(id))
        prefetch->ids.push_back(id);
  }
  std::erase_if(s.prefetching, [](const std::shared_ptr<Impl::Prefetch> &each) { return each->ended; });
  const uint64_t room = s.options.prefetchRows > s.prefetchingRows ? s.options.prefetchRows - s.prefetchingRows : 0;
  if (prefetch->ids.size() > room) {
    s.prefetchDropped.fetch_add(prefetch->ids.size() - room, std::memory_order_relaxed);
    prefetch->ids.resize(room);
  }
  if (prefetch->ids.empty()) return;
  prefetch->rows.resize(prefetch->ids.size() * s.table.rowBytes);
  s.prefetchingRows += prefetch->ids.size();
  s.prefetchingIds.insert(prefetch->ids.begin(), prefetch->ids.end());
  s.prefetching.push_back(prefetch);
  // The batch ends its prefetch, which the store holds until then.
  Impl::Prefetch *const reading = prefetch.get();
  prefetch->batch = s.options.readers->start(
      reading->ids.size(),
      [&s, reading](size_t index) {
        static_cast<void>(s.readRow(reading->ids[index], reading->rows.data() + index * s.table.rowBytes));
      },
      std::max(1u, s.options.readers->readers()),
      [&s, reading](const SsdReaders::Batch &batch) { s.endPrefetch(*reading, batch); });
}

void SparseRowStore::drainPrefetch() { impl_->adoptPrefetches(); }

SparseRowStats SparseRowStore::stats() const {
  const Impl &s = *impl_;
  SparseRowStats result;
  result.table = s.table.name;
  result.tableBytes = s.table.rows * s.table.rowBytes;
  result.cacheBytes = committedBytes();
  result.cacheCapacityRows = s.capacity;
  {
    const std::lock_guard lock(s.cacheMutex);
    result.cachedRows = s.used;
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
  result.warmBytes = s.warmBytes;
  result.warmedBytes = s.warmed.load(std::memory_order_relaxed);
  result.warmNanoseconds = s.warmNanoseconds.load(std::memory_order_relaxed);
  result.warmResidentBytes = s.warmResident.load(std::memory_order_relaxed);
  result.rewarms = s.rewarms.load(std::memory_order_relaxed);
  result.rewarmedBytes = s.rewarmedBytes.load(std::memory_order_relaxed);
  return result;
}

std::unique_ptr<RowReader> openRowReader(std::shared_ptr<const WeightSource> source, TableFileCache fileCache,
                                         const SparseRowTable &table) {
  return std::make_unique<SourceRowReader>(std::move(source), fileCache, table);
}

} // namespace splash::model
