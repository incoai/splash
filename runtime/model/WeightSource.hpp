#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::model {

void readWeightBytes(int descriptor, uint64_t offset, std::span<uint8_t> bytes);

// Uncached: around the file cache, which would keep a second copy of the model. Cached: pages stay as clean file pages
// that macOS takes back; below the cache's floor it compresses other memory instead, so read through CachedSpans.
enum class WeightReads : uint8_t { Uncached, Cached };

// Blocks: as whole 4 KiB blocks into an aligned buffer, because an unaligned uncached read still goes through the file
// cache. Only for small reads of an Uncached source; all others read as Plain.
enum class SourceRead : uint8_t { Plain, Blocks };
// The widest span that is read as blocks.
inline constexpr uint64_t kBlockReadBytes = 64 << 10;
// The buffer that each thread reading such spans keeps until it ends.
[[nodiscard]] constexpr uint64_t blockReadBufferBytes(uint64_t bytes) noexcept {
  constexpr uint64_t block = 4096, page = 16384;
  return ((bytes + block - 1) / block * block + block + page - 1) / page * page;
}

// Headers: the installer copies only a model's headers, to check it before the download.
enum class SourceContents : uint8_t { Files, Headers };

// An open source file of a model's weights, from which its images can be written again. checkUnchanged throws once the
// file was written, so that no image mixes old and new bytes.
class WeightSource final {
public:
  explicit WeightSource(const std::filesystem::path &path, WeightReads reads = WeightReads::Uncached);
  ~WeightSource();
  WeightSource(const WeightSource &) = delete;
  WeightSource &operator=(const WeightSource &) = delete;
  [[nodiscard]] const std::filesystem::path &path() const noexcept;
  [[nodiscard]] int descriptor() const noexcept;
  // When the file was opened.
  [[nodiscard]] uint64_t bytes() const noexcept;
  // Device, inode, size, and modification time in seconds and nanoseconds, when the file was opened.
  [[nodiscard]] std::array<int64_t, 5> identity() const noexcept;
  void setDataOffset(uint64_t offset);
  [[nodiscard]] uint64_t dataOffset() const noexcept;
  // `offset` counts from the start of the tensor data.
  void readData(uint64_t offset, std::span<uint8_t> bytes, SourceRead read = SourceRead::Plain) const;
  // `offset` counts from the start of the file.
  void readFile(uint64_t offset, std::span<uint8_t> bytes, SourceRead read = SourceRead::Plain) const;
  void checkUnchanged() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Null once the file at the path is not the one `source` opened, unchanged; `source` then still reads its own.
[[nodiscard]] std::shared_ptr<const WeightSource> reopenWeightSource(const WeightSource &source, WeightReads reads);

// `floorBytes` is the file cache that macOS keeps: below it macOS compresses other memory before it takes a file page.
struct FileCacheSample final {
  bool normalPressure = false;
  uint64_t fileBackedBytes = 0;
  uint64_t floorBytes = 0;
  uint64_t freeBytes = 0; // excludes speculative pages, already counted as file-backed
};
// Nothing when macOS does not report every part of it.
[[nodiscard]] std::optional<FileCacheSample> sampleFileCache() noexcept;
// Whether macOS would take back file pages before it compresses any memory.
[[nodiscard]] bool fileCacheRoom(const FileCacheSample &sample) noexcept;

// On caches while memory pressure is normal, Auto only while fileCacheRoom also holds.
enum class TableFileCache : uint8_t { Off, On, Auto };
// Auto caches only a table built from an MLX checkpoint's planes, whose rows take three reads each, and only on a Mac
// with memory to spare.
[[nodiscard]] TableFileCache tableFileCacheOf(TableFileCache asked, bool planes, uint64_t physicalMemoryBytes) noexcept;

struct CachedSpansStats final {
  uint64_t bytes = 0;
  bool cached = false;
  uint64_t samples = 0;
  uint64_t drops = 0;
};

// Spans read through the file cache while `mode` and the last host sample allow it. Under memory pressure their pages
// are dropped from the cache, once each time it starts.
class CachedSpans final {
public:
  // From the start of the file.
  struct Span final {
    const WeightSource *file = nullptr;
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  using Sampler = std::function<std::optional<FileCacheSample>()>;
  static constexpr std::chrono::milliseconds kInterval{100};

  CachedSpans(std::vector<Span> spans, TableFileCache mode, Sampler sampler = sampleFileCache,
              std::chrono::nanoseconds interval = kInterval);
  // Thread-safe.
  [[nodiscard]] bool cached();
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] CachedSpansStats stats() const noexcept;

private:
  // False when a span could not be mapped or invalidated.
  [[nodiscard]] bool drop() const noexcept;

  std::vector<Span> spans_;
  TableFileCache mode_;
  Sampler sampler_;
  std::chrono::nanoseconds interval_;
  uint64_t bytes_ = 0;
  std::mutex sampling_;
  bool pressed_ = false; // under pressure as last sampled; with sampling_
  std::atomic<int64_t> nextSample_{std::numeric_limits<int64_t>::min()};
  std::atomic<bool> cached_{false};
  std::atomic<uint64_t> samples_{0}, drops_{0};
};

// Needs room above the cache's floor for a round of staging, and a second of normal samples after pressure.
[[nodiscard]] CachedSpans::Sampler expertCacheSampler(uint64_t stagingBytes,
                                                      CachedSpans::Sampler sample = sampleFileCache);

// `offset` counts from the start of the file's tensor data.
struct SourceTensor final {
  const WeightSource *file = nullptr;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  // A logical tensor may be a view of several records, such as an affine
  // matrix and its group parameters. Its byte range is still checked here.
  std::function<void(uint64_t, std::span<uint8_t>)> unpack{};
  void read(uint64_t at, std::span<uint8_t> destination, SourceRead read = SourceRead::Plain) const;
};

} // namespace splash::model
