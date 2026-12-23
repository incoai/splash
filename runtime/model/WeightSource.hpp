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

// Bytes [offset, offset + size) of the file open at descriptor.
void readWeightBytes(int descriptor, uint64_t offset, std::span<uint8_t> bytes);

// How a source's reads reach its file: around the file cache (Uncached,
// F_NOCACHE), as loading reads, which reads each tensor once into memory and
// through the cache would leave a second copy of the model there; or through
// it (Cached): the pages a read touches stay as clean file pages, outside the
// process's footprint and the engine's plan. macOS takes them back by age
// with the other file pages, without writing them, while the file cache is
// above its floor (vm.vm_page_filecache_min), and below it compresses other
// memory instead, so a reader keeps to CachedSpans.
enum class WeightReads : uint8_t { Uncached, Cached };

// How a source reads a span of its file: at its own offset and length
// (Plain), or as the 4 KiB-aligned blocks it lies in (Blocks), read into an
// aligned buffer of the reading thread and copied out. An unaligned uncached
// read goes through the file cache all the same: a resident page is copied,
// and a missing one is read from the drive as a whole 16 KiB page and not
// kept; a read of the aligned blocks is a true direct read of one or two. So
// the small reads a step waits for, a streamed table's rows
// (model/SparseRowStore.hpp), read as blocks; a span wider than
// kBlockReadBytes, or a Cached source's, reads as Plain.
enum class SourceRead : uint8_t { Plain, Blocks };
// The widest span a Blocks read takes as blocks, a streamed table's widest
// row (kSparseRowMaximumBytes).
inline constexpr uint64_t kBlockReadBytes = 64 << 10;
// The buffer a thread that read spans of at most `bytes` as Blocks holds
// until it ends: the blocks such a span lies in, in whole 16 KiB pages. It
// grows to the widest span the thread read; a streamed table counts its
// readers' (SparseRowStore::workingBytes).
[[nodiscard]] constexpr uint64_t blockReadBufferBytes(uint64_t bytes) noexcept {
  constexpr uint64_t block = 4096, page = 16384;
  return ((bytes + block - 1) / block * block + block + page - 1) / page * page;
}

// What a model's source files hold: whole files, whose tensor data must lie
// in them, or only their headers, as the installer copies a GGUF's or a
// safetensors checkpoint's before any download for the engine's model check,
// which plans the target from them (inspectSourceConfiguration).
enum class SourceContents : uint8_t { Files, Headers };

// A source file of a model's weights, open until the model is unloaded: its
// images are written from it again whenever their memory is restored
// (WeightImages). Its parser reads the metadata through descriptor() and
// sets where the tensor data starts; tensor offsets are relative to it.
// checkUnchanged throws once the open file was written since it was opened,
// so no image mixes its old and new bytes; replacing it at its path does not
// change the open file.
class WeightSource final {
public:
  explicit WeightSource(const std::filesystem::path &path, WeightReads reads = WeightReads::Uncached);
  // Bytes that are in no file: `read` writes those from an offset on, from any
  // thread, and `name` stands for a path in what is said of them. Their
  // descriptor is -1, and nothing changes them.
  using Read = std::function<void(uint64_t offset, std::span<uint8_t> bytes)>;
  WeightSource(std::string name, uint64_t bytes, Read read);
  ~WeightSource();
  WeightSource(const WeightSource &) = delete;
  WeightSource &operator=(const WeightSource &) = delete;
  [[nodiscard]] const std::filesystem::path &path() const noexcept;
  [[nodiscard]] int descriptor() const noexcept;
  // The file's size when it was opened.
  [[nodiscard]] uint64_t bytes() const noexcept;
  // The file as it was opened: its device, inode, size and modification time
  // (seconds, nanoseconds), which checkUnchanged holds it to; equal for every
  // source open on the same unchanged file.
  [[nodiscard]] std::array<int64_t, 5> identity() const noexcept;
  void setDataOffset(uint64_t offset);
  [[nodiscard]] uint64_t dataOffset() const noexcept;
  // How reads reach the file from here on, whichever threads make them.
  void setReads(WeightReads reads) const;
  // Bytes [offset, offset + size) of the tensor data.
  void readData(uint64_t offset, std::span<uint8_t> bytes, SourceRead read = SourceRead::Plain) const;
  // Bytes [offset, offset + size) of the file, from its start.
  void readFile(uint64_t offset, std::span<uint8_t> bytes, SourceRead read = SourceRead::Plain) const;
  void checkUnchanged() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The file `source` has open, opened again to read as `reads` says, with
// its data offset; none once the file at its path is no longer the one
// `source` opened, was written since or cannot be opened, so that a file
// replaced at its path changes nothing: `source` reads on from its own.
[[nodiscard]] std::shared_ptr<const WeightSource> reopenWeightSource(const WeightSource &source, WeightReads reads);

// The host's memory a cached read's pages are judged against, in bytes:
// whether macOS reports normal pressure, its file-backed pages
// (external_page_count) and the file cache it keeps however short memory is
// (vm.vm_page_filecache_min, which macOS moves with its memory), below which
// it compresses other memory, the engine's too, before it takes a file page.
struct FileCacheSample final {
  bool normalPressure = false;
  uint64_t fileBackedBytes = 0;
  uint64_t floorBytes = 0;
  uint64_t freeBytes = 0; // excludes speculative pages, already counted as file-backed
};
// The live sample; none when macOS does not report any part of it.
[[nodiscard]] std::optional<FileCacheSample> sampleFileCache() noexcept;
// Whether pages read through the file cache may come in as `sample` finds the
// host: at normal pressure, with its file-backed pages at or above the floor,
// so that macOS takes file pages, theirs among them, before it compresses any
// memory. A table's pages come in a row at a time, as the rows are read.
[[nodiscard]] bool fileCacheRoom(const FileCacheSample &sample) noexcept;
// Whether a file of `bytes` that is read whole, and again later, stays in the cache
// as `sample` finds the host: at normal pressure, where the free and the file pages
// are a quarter more than it has, as macOS keeps other files' pages that are in use.
// A file that does not stay pushes its own first pages out before they are read
// again (27 GB in 33, on a 48 GB Mac: none was found, and in 36 all were).
[[nodiscard]] bool fileCacheHolds(const FileCacheSample &sample, uint64_t bytes) noexcept;

// How a streamed table's rows reach its files (--ple-file-cache): uncached
// (Off), or through the file cache while macOS reports normal pressure (On)
// or while the host has room for their pages (Auto, fileCacheRoom).
enum class TableFileCache : uint8_t { Off, On, Auto };
// How a table reads as --ple-file-cache asks, its rows built from a quantized
// tensor's planes or not (`planes`), on a Mac of `physicalMemoryBytes`: auto
// reads through the file cache only a table whose every row is built from
// planes, an MLX checkpoint's, and only on a Mac of 48 GiB or more, else as
// off. An MLX row is three random reads, its codes, scales and biases; a
// GGUF's row, and a checkpoint's of 16-bit or E4M3 values, is one read of
// the SSD, which its cached pages did not make faster. On a 36 GB Mac, an MLX
// table's kept pages made macOS compress 7-10 times as many pages over a long
// session as uncached reads, however much room the file cache had.
[[nodiscard]] TableFileCache tableFileCacheOf(TableFileCache asked, bool planes, uint64_t physicalMemoryBytes) noexcept;

// What a CachedSpans found and did: its spans' bytes, whether they read
// through the file cache as last sampled, its samples of the host, and the
// times it dropped their pages under memory pressure, each span's mapped and
// invalidated.
struct CachedSpansStats final {
  uint64_t bytes = 0;
  bool cached = false;
  uint64_t samples = 0;
  uint64_t drops = 0;
};

// Spans of open files that read through the file cache as `mode` (On or
// Auto) allows the host as last sampled, at most once an interval by
// whichever reader asks first, and uncached otherwise. Their pages stay
// where macOS leaves them, warm for the next process to read the same file,
// as clean file pages it takes back without writing them; only once macOS
// reports memory pressure (warning or critical) are they dropped from the
// cache (msync MS_INVALIDATE), once as it starts, with those a previous
// process left.
class CachedSpans final {
public:
  // Bytes [offset, offset + bytes) of the file open in `file`, from its start.
  struct Span final {
    const WeightSource *file = nullptr;
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  using Sampler = std::function<std::optional<FileCacheSample>()>;
  static constexpr std::chrono::milliseconds kInterval{100};

  CachedSpans(std::vector<Span> spans, TableFileCache mode, Sampler sampler = sampleFileCache,
              std::chrono::nanoseconds interval = kInterval);
  // Whether the spans read through the file cache now, from threads at once.
  [[nodiscard]] bool cached();
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] CachedSpansStats stats() const noexcept;

private:
  // Drops the spans' pages from the file cache; false where a span's could
  // not be mapped or invalidated.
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

// An opt-in expert cache needs enough reclaimable or free memory above
// the file cache floor for a round of staging. After pressure or a failed
// sample it waits for a full second of normal samples before caching again.
[[nodiscard]] CachedSpans::Sampler expertCacheSampler(uint64_t stagingBytes,
                                                      CachedSpans::Sampler sample = sampleFileCache);

// A tensor of a source file: dtype and shape as the file names them, and
// where its bytes are in the file's tensor data.
struct SourceTensor final {
  const WeightSource *file = nullptr;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  void read(uint64_t at, std::span<uint8_t> destination, SourceRead read = SourceRead::Plain) const;
};

} // namespace splash::model
