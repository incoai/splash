#pragma once

#include "model/LatencyHistogram.hpp"
#include "model/SsdReaders.hpp"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace splash::model {

class SparseRowError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct SparseRowTable final {
  std::string name;
  uint64_t rows = 0;
  uint32_t rowBytes = 0;
  uint64_t offset = 0; // of row 0, from the start of the file
  // Throws std::invalid_argument for no rows, rows wider than kSparseRowMaximumBytes or ids past 32 bits.
  void validate() const;
};

inline constexpr uint32_t kSparseRowMaximumBytes = 64 << 10;
// The engine's readers and the thread that stages; each holds a read buffer.
inline constexpr uint32_t kSparseRowReadingThreads = kSsdReaders + 1;

// How a store reads its source; tests inject failures and delays.
class RowReader {
public:
  virtual ~RowReader() = default;
  // Called from several threads at once; throws on failure.
  virtual WeightReads read(uint64_t offset, std::span<uint8_t> bytes) = 0;
  // Throws SparseRowError once the file was written since it was opened.
  virtual void checkUnchanged() = 0;
  // When it was opened.
  [[nodiscard]] virtual uint64_t size() const = 0;
  // The spans it reads through the file cache; null when every read is uncached.
  [[nodiscard]] virtual CachedSpans *cachedSpans() noexcept { return nullptr; }
  // Independent file planes per row (> 1 fans out stage reads across SsdReaders in plane-major order).
  [[nodiscard]] virtual uint32_t planesPerRow() const noexcept { return 1; }
  // Reads one plane of the row at `offset` into its disjoint slice of `rowScratch`; called concurrently per plane.
  virtual WeightReads readPlane(uint64_t offset, uint32_t plane, std::span<uint8_t> rowScratch) {
    if (plane != 0) throw SparseRowError("invalid row plane");
    return read(offset, rowScratch);
  }
  // Assembles the planes read into `rowScratch` in place into the final row layout after all planes complete.
  virtual void assembleRow(uint64_t /*offset*/, std::span<uint8_t> /*rowScratch*/) const {}
};

// Holds the source as it was opened: a new file at its path changes nothing, a write to the open file is a change.
[[nodiscard]] std::unique_ptr<RowReader> openRowReader(std::shared_ptr<const WeightSource> source,
                                                       TableFileCache fileCache = TableFileCache::Off,
                                                       const SparseRowTable &table = {});

struct SparseRowStoreOptions final {
  // What the store reserves, working memory included; no bound on all of its host allocations.
  uint64_t cacheBytes = 0;
  // Shared with the other streamed weights and the KV reads.
  std::shared_ptr<SsdReaders> readers;
  // The most rows that prefetches may hold for stages to come; more are dropped.
  uint32_t prefetchRows = 0;
  // The ids whose scratch the working memory holds; a larger stage allocates more.
  uint32_t stageRows = 0;
  // For the table's reader; the store itself reads as its reader does.
  TableFileCache fileCache = TableFileCache::Off;
};

enum class SparseRowUse : uint8_t { Prefill, Decode };
inline constexpr uint32_t kSparseRowUses = 2;

struct SparseRowStageResult final {
  uint32_t uniqueRows = 0; // distinct ids
  uint32_t hitRows = 0;    // of them, from the cache
  uint32_t readRows = 0;   // of them, from the source
  uint32_t cachedRows = 0; // of those, through the file cache
  uint64_t nanoseconds = 0;
};

struct SparseRowStats final {
  std::string table;
  uint64_t tableBytes = 0;
  uint64_t cacheBytes = 0;    // the cache and its working memory
  uint64_t cacheCapacityRows = 0;
  uint64_t cachedRows = 0;
  // readStages are the stages that read rows, cachedStages those of them that read any through the file cache.
  struct Use final {
    uint64_t stages = 0;
    uint64_t requestedRows = 0;
    uint64_t uniqueRows = 0;
    uint64_t hitRows = 0;
    uint64_t readRows = 0;
    LatencyStats stage;
    uint64_t readStages = 0;
    uint64_t cachedStages = 0;
    uint64_t cachedReadRows = 0;
  };
  Use uses[kSparseRowUses];
  uint64_t readBytes = 0;
  uint64_t readRetries = 0;
  uint64_t readErrors = 0;
  uint64_t evictions = 0;
  uint64_t prefetchRequestedRows = 0;
  uint64_t prefetchReadRows = 0;
  uint64_t prefetchDroppedRows = 0;
  LatencyStats read; // one row's read, any thread
  std::optional<CachedSpansStats> fileCache;
  bool poisoned = false;
  std::string failure;
};

// A large table of fixed-size rows that stays in its file: a host cache of rows, and stages that copy the rows of one
// command into memory the GPU reads. A failed read in a stage, or a file written since it was opened, poisons it.
class SparseRowStore final {
public:
  // Counts a row's id, links and index too; 0 when not even one row fits.
  [[nodiscard]] static uint64_t cacheRowsFor(uint64_t cacheBytes, uint32_t rowBytes) noexcept;
  [[nodiscard]] static uint64_t cacheBytesFor(uint64_t rows, uint32_t rowBytes) noexcept;
  // The reservation beside the cache: prefetched ids, stage scratch and read buffers. Larger stages, queues and
  // allocator overhead are not counted.
  [[nodiscard]] static uint64_t workingBytes(uint32_t rowBytes, uint32_t prefetchRows, uint32_t stageRows) noexcept;

  // Allocates the cache now. Throws std::invalid_argument for an invalid table, one past the reader's file, no readers
  // or no room for a row.
  SparseRowStore(SparseRowTable table, std::unique_ptr<RowReader> reader, SparseRowStoreOptions options);
  // Stops the prefetches; a read in progress finishes first.
  ~SparseRowStore();
  SparseRowStore(const SparseRowStore &) = delete;
  SparseRowStore &operator=(const SparseRowStore &) = delete;

  [[nodiscard]] const SparseRowTable &table() const noexcept;
  // The reservation, not the store's measured peak.
  [[nodiscard]] uint64_t committedBytes() const noexcept;
  // Takes the cache's host memory now by touching each page. Otherwise a page counts only once a row is cached in it,
  // and checks of host memory would miss it. Call once, before serving.
  void commit();

  // Blocks until rows[u * rowBytes] holds the u-th distinct id's row and slots[i] = u for ids[i]. Throws SparseRowError
  // for a failed read or an id past the table. It waits for no prefetch: a row not yet in the cache is read here.
  SparseRowStageResult stage(std::span<const uint32_t> ids, std::span<uint8_t> rows, std::span<uint32_t> slots,
                             SparseRowUse use);

  // Returns at once; rows past the bound, failed reads and ids past the table are dropped. Stages go first, `idle` rows
  // after every other background read.
  void prefetch(std::span<const uint32_t> ids, bool idle = false);

  // What reading those of the rows not yet in memory takes, by the mean read so far.
  [[nodiscard]] double readMilliseconds(std::span<const uint32_t> ids);
  [[nodiscard]] uint64_t prefetchRows() const noexcept;

  // Finishes the prefetches, reading here too. For tests.
  void drainPrefetch();

  [[nodiscard]] SparseRowStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
