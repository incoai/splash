// A weight source reads the file it opened for as long as the model is loaded:
// a write to that file fails the next image written from it, while a new
// file at its path changes nothing. Its failures name it.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/WeightSource.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;

namespace {

const std::vector<uint8_t> kBytes{1, 2, 3, 4, 5, 6, 7, 8};

void readsTensorDataAfterItsOffset(const std::filesystem::path &path) {
  WeightSource source(path);
  source.setDataOffset(2);
  std::array<uint8_t, 3> bytes{};
  source.readData(1, bytes);
  require(bytes == std::array<uint8_t, 3>{4, 5, 6}, "tensor data was not read after its offset");
  const SourceTensor tensor{&source, "U8", {4}, 2, 4};
  rejects([&] { tensor.read(2, bytes); }, "out of bounds", "a read past a tensor was accepted");
  rejects([&] { source.setDataOffset(kBytes.size() + 1); }, "starts past its end", "data past the file was accepted");
}

// One pread takes no more than INT_MAX bytes; a tensor may be wider.
void readsMoreThanIntMaxBytes(const std::filesystem::path &path) {
  constexpr uint64_t size = uint64_t{std::numeric_limits<int>::max()} + 4097;
  splash::test::writeFile(path, kBytes);
  std::filesystem::resize_file(path, size);
  std::fstream(path, std::ios::in | std::ios::out | std::ios::binary).seekp(size - 1).put(9);
  const auto bytes = std::make_unique_for_overwrite<uint8_t[]>(size);
  const int file = open(path.c_str(), O_RDONLY);
  readWeightBytes(file, 0, {bytes.get(), size});
  close(file);
  std::filesystem::remove(path);
  require(bytes[0] == kBytes[0] && bytes[size - 1] == 9, "a read wider than INT_MAX bytes lost its ends");
}

void aWriteToTheOpenFileIsRejected(const std::filesystem::path &path) {
  const WeightSource source(path);
  source.checkUnchanged();
  const int file = open(path.c_str(), O_WRONLY);
  const uint8_t value = 9;
  require(file >= 0 && pwrite(file, &value, 1, 0) == 1, "write the source fixture");
  close(file);
  rejects([&] { source.checkUnchanged(); }, "written while the model is loaded", "a written source was accepted");
}

void aNewFileAtThePathChangesNothing(const std::filesystem::path &path) {
  const WeightSource source(path);
  const auto replacement = path.parent_path() / "replacement";
  splash::test::writeFile(replacement, std::vector<uint8_t>(kBytes.size(), 0));
  std::filesystem::rename(replacement, path);
  source.checkUnchanged();
  std::array<uint8_t, 1> byte{};
  source.readData(1, byte);
  require(byte[0] == kBytes[1], "a source read the file that replaced it");
}

// A read as the aligned blocks it lies in (SourceRead::Blocks) is the bytes a
// plain read gives: within a block, across two, ending in the file's short
// last block, past the widest span it takes as blocks, through a tensor, and
// from threads at once, each with its own buffer.
void readsBlocksAsPlain(const std::filesystem::path &path) {
  std::vector<uint8_t> bytes(kBlockReadBytes + 3 * 4096 + 100);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 131 + i / 251);
  splash::test::writeFile(path, bytes);
  const WeightSource source(path);
  const std::vector<std::pair<uint64_t, uint64_t>> spans{
      {5, 64}, {4096 - 30, 72}, {bytes.size() - 72, 72}, {bytes.size() - 1, 1}, {1, kBlockReadBytes + 2 * 4096}};
  std::vector<std::thread> threads;
  std::atomic<bool> wrong = false;
  for (uint32_t thread = 0; thread < 3; ++thread)
    threads.emplace_back([&] {
      for (const auto &[offset, size] : spans) {
        std::vector<uint8_t> plain(size), blocks(size);
        source.readFile(offset, plain);
        source.readFile(offset, blocks, SourceRead::Blocks);
        if (plain != blocks || !std::equal(blocks.begin(), blocks.end(), bytes.begin() + offset)) wrong = true;
      }
    });
  for (std::thread &thread : threads) thread.join();
  require(!wrong, "a read as blocks differs from the file's bytes");
  const SourceTensor tensor{&source, "U8", {4096}, 4000, 4096};
  std::array<uint8_t, 8> read{};
  tensor.read(90, read, SourceRead::Blocks);
  require(std::equal(read.begin(), read.end(), bytes.begin() + 4090), "a tensor's read as blocks is not its bytes");
}

// Whether each 16 KiB page of the file at `path` is in the file cache, after
// its pages were dropped when `drop`.
std::vector<bool> cachedPages(const std::filesystem::path &path, bool drop) {
  constexpr size_t kPage = 16384;
  const int file = open(path.c_str(), O_RDONLY);
  require(file >= 0, "open the cache fixture");
  const size_t bytes = std::filesystem::file_size(path);
  void *mapped = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, file, 0);
  close(file);
  require(mapped != MAP_FAILED, "map the cache fixture");
  if (drop) require(!msync(mapped, bytes, MS_INVALIDATE), "drop the cache fixture's pages");
  std::vector<char> resident((bytes + kPage - 1) / kPage);
  const bool queried = !mincore(mapped, bytes, resident.data());
  munmap(mapped, bytes);
  require(queried, "query the cache fixture's pages");
  std::vector<bool> result;
  for (const char page : resident) result.push_back(page & MINCORE_INCORE);
  return result;
}

// A source opened again to read through the file cache (WeightReads::Cached)
// reads the same bytes, Plain for Blocks, from threads at once, at its data
// offset, and keeps the pages it read in the cache, where an uncached
// source's reads, at their own offset or as blocks, keep none. A file
// written, replaced or removed since the source opened is not opened again,
// and a short one is named.
void readsThroughTheFileCache(const std::filesystem::path &path) {
  std::vector<uint8_t> bytes(8 * 16384);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 151 + i / 509);
  splash::test::writeFile(path, bytes);
  {
    const int file = open(path.c_str(), O_RDONLY);
    require(file >= 0 && !fsync(file), "sync the cache fixture");
    close(file);
  }
  WeightSource uncached(path);
  uncached.setDataOffset(100);
  const std::shared_ptr<const WeightSource> cached = reopenWeightSource(uncached, WeightReads::Cached);
  require(cached->dataOffset() == 100 && cached->identity() == uncached.identity(),
          "a source opened again is another file or offset");

  require(std::ranges::none_of(cachedPages(path, true), std::identity{}), "the fixture's pages were not dropped");
  std::array<uint8_t, 4> piece{};
  uncached.readFile(16384 + 4, piece);
  uncached.readFile(2 * 16384 + 4, piece, SourceRead::Blocks);
  cached->readFile(5 * 16384 + 4, piece);
  cached->readFile(6 * 16384 + 4, piece, SourceRead::Blocks);
  const std::vector<bool> pages = cachedPages(path, false);
  require(!pages[1] && !pages[2], "an uncached read kept its page in the file cache");
  require(pages[5] && pages[6], "a cached read did not keep its page in the file cache");

  const std::vector<std::pair<uint64_t, uint64_t>> spans{{0, 4}, {4096 - 2, 4}, {16384 - 30, 72}, {bytes.size() - 104, 4}};
  std::vector<std::thread> threads;
  std::atomic<bool> wrong = false;
  for (uint32_t thread = 0; thread < 4; ++thread)
    threads.emplace_back([&] {
      for (uint32_t round = 0; round < 64; ++round)
        for (const auto &[offset, size] : spans) {
          std::vector<uint8_t> plain(size), blocks(size), direct(size);
          cached->readData(offset, plain);
          cached->readData(offset, blocks, SourceRead::Blocks);
          uncached.readData(offset, direct, SourceRead::Blocks);
          if (plain != blocks || plain != direct || !std::equal(plain.begin(), plain.end(), bytes.begin() + 100 + offset))
            wrong = true;
        }
    });
  for (std::thread &thread : threads) thread.join();
  require(!wrong, "a cached read differs from the file's bytes");

  const auto replacement = path.parent_path() / "cached-replacement";
  splash::test::writeFile(replacement, bytes);
  std::filesystem::rename(replacement, path);
  require(!reopenWeightSource(uncached, WeightReads::Cached), "a source was opened again on the file that replaced it");
  uncached.checkUnchanged();
  const WeightSource replaced(path);
  const int file = open(path.c_str(), O_WRONLY);
  const uint8_t value = 9;
  require(file >= 0 && pwrite(file, &value, 1, 0) == 1, "write the cache fixture");
  close(file);
  require(!reopenWeightSource(replaced, WeightReads::Cached), "a source was opened again on a file written since");
  {
    const auto moved = path.parent_path() / "cached-moved";
    const WeightSource removed(path);
    std::filesystem::rename(path, moved);
    require(!reopenWeightSource(removed, WeightReads::Cached), "a source was opened again on a file removed since");
    std::filesystem::create_directory(path);
    require(!reopenWeightSource(removed, WeightReads::Cached), "a directory replaced the open weight source");
    removed.readData(0, piece);
    require(piece[0] == value, "a directory at the source path changed the open file");
    std::filesystem::remove(path);
    std::filesystem::rename(moved, path);
  }
  const std::shared_ptr<const WeightSource> shortened = reopenWeightSource(WeightSource(path), WeightReads::Cached);
  std::filesystem::resize_file(path, 2);
  rejects([&] { shortened->readData(0, piece); }, "truncated weight file: " + path.string(),
          "a cached read of a short file was reported without its path");
  rejects([&] { shortened->readData(0, piece, SourceRead::Blocks); }, "truncated weight file: " + path.string(),
          "a cached read as blocks of a short file was reported without its path");
}

// The host's room for cached pages: normal pressure, and the file-backed
// pages at or above the floor.
void judgesTheFileCacheRoom() {
  constexpr uint64_t kGiB = 1ull << 30;
  require(fileCacheRoom({true, 4 * kGiB, 4 * kGiB}), "a file cache at its floor had no room");
  require(!fileCacheRoom({true, 4 * kGiB - 1, 4 * kGiB}), "a file cache under its floor had room");
  require(!fileCacheRoom({false, 64 * kGiB, 4 * kGiB}), "pages had room under pressure");
  // A Mac reports its pressure and its file cache's floor; a virtual machine,
  // such as a hosted CI runner, may report no floor, and then spans read
  // uncached (readsAsTheHostAllows).
  const std::optional<FileCacheSample> live = sampleFileCache();
  if (live && live->floorBytes > 0)
    require(live->fileBackedBytes > 0, "a host with a file cache floor reported no file pages");
}

// Another program can take gigabytes a second: a sample sees what was written since the last one.
void samplesTheHostLive() {
  constexpr size_t kWrites = 48, kPages = 256, kPageBytes = 16384;
  const auto memory = std::make_unique_for_overwrite<char[]>(kWrites * kPages * kPageBytes);
  volatile char *pages = memory.get();
  std::set<uint64_t> readings;
  for (size_t write = 0; write < kWrites; ++write) {
    for (size_t page = 0; page < kPages; ++page) pages[(write * kPages + page) * kPageBytes] = 1;
    if (const std::optional<FileCacheSample> host = sampleFileCache()) readings.insert(host->freeBytes);
  }
  require(readings.empty() || readings.size() > kWrites / 2, "the host was sampled from an old copy");
}

// --ple-file-cache auto reads through the file cache only a table whose rows
// are built from planes, an MLX checkpoint's, and only on a Mac of 48 GiB or
// more; a table of rows read as stored, a GGUF's or a checkpoint's 16-bit or
// E4M3 one, and any table on a smaller Mac, reads as off. On and off read as
// asked. The Mac's memory is given, not read: a hosted CI runner has 7-14 GB.
void autoReadsOnlyAnMlxTableOnALargeMac() {
  constexpr uint64_t kGiB = 1ull << 30;
  using enum TableFileCache;
  for (const uint64_t memory : {48 * kGiB, 64 * kGiB, 128 * kGiB})
    require(tableFileCacheOf(Auto, true, memory) == Auto,
            "auto read an MLX table uncached on a Mac of 48 GiB or more");
  for (const uint64_t memory : {48 * kGiB - 16384, 36 * kGiB, 24 * kGiB, 7 * kGiB})
    require(tableFileCacheOf(Auto, true, memory) == Off, "auto read an MLX table cached on a Mac under 48 GiB");
  for (const uint64_t memory : {7 * kGiB, 48 * kGiB, 128 * kGiB})
    require(tableFileCacheOf(Auto, false, memory) == Off, "auto read a table of rows as stored cached");
  for (const bool planes : {false, true})
    for (const uint64_t memory : {7 * kGiB, 128 * kGiB})
      require(tableFileCacheOf(On, planes, memory) == On && tableFileCacheOf(Off, planes, memory) == Off,
              "on or off read other than asked");
}

// Spans read through the file cache while macOS reports normal pressure (on)
// and the file cache is at or above its floor (auto), uncached otherwise;
// their kept pages stay until pressure starts, which drops them once, and no
// other page; the samples and the drops that left none of the spans' pages
// are counted; the host is sampled once an interval, by one reader at a time.
void readsAsTheHostAllows(const std::filesystem::path &path) {
  constexpr uint64_t kPage = 16384;
  std::vector<uint8_t> bytes(8 * kPage);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 37 + i / 1021);
  splash::test::writeFile(path, bytes);
  const WeightSource uncached(path);
  const std::shared_ptr<const WeightSource> cached = reopenWeightSource(uncached, WeightReads::Cached);
  require(cached != nullptr, "the fixture was not opened again");

  FileCacheSample host{.normalPressure = true, .fileBackedBytes = 4 * kPage - 1, .floorBytes = 4 * kPage};
  std::atomic<uint32_t> samples = 0, sampling = 0;
  std::atomic<bool> overlapped = false;
  const CachedSpans::Sampler sampler = [&]() -> std::optional<FileCacheSample> {
    if (sampling.fetch_add(1)) overlapped = true;
    ++samples;
    const FileCacheSample sample = host;
    sampling.fetch_sub(1);
    return sample;
  };
  const std::vector<CachedSpans::Span> kept{{cached.get(), 4 * kPage + 100, 2 * kPage}};
  CachedSpans spans(kept, TableFileCache::Auto, sampler, std::chrono::nanoseconds(0));
  CachedSpans on(kept, TableFileCache::On, sampler, std::chrono::nanoseconds(0));
  require(spans.bytes() == 2 * kPage, "the spans' bytes were not counted");

  require(!spans.cached(), "auto spans read cached under the file cache's floor");
  require(on.cached(), "spans on read uncached at normal pressure");
  host.fileBackedBytes = 4 * kPage;
  require(spans.cached(), "auto spans at the file cache's floor read uncached");
  require(std::ranges::none_of(cachedPages(path, true), std::identity{}), "the fixture's pages were not dropped");
  std::array<uint8_t, 4> piece{};
  for (const uint64_t page : {1, 4, 5, 6}) cached->readFile(page * kPage + 8, piece);
  host.fileBackedBytes = 4 * kPage - 1;
  require(!spans.cached(), "auto spans under the file cache's floor read cached");
  std::vector<bool> pages = cachedPages(path, false);
  require(pages[4] && pages[5] && pages[6], "the spans' pages were dropped at normal pressure");

  host.normalPressure = false;
  require(!spans.cached() && !on.cached(), "spans read cached under pressure");
  pages = cachedPages(path, false);
  require(!pages[4] && !pages[5] && !pages[6], "the spans' pages stayed in the file cache under pressure");
  require(pages[1], "a page outside the spans was dropped");
  cached->readFile(5 * kPage + 8, piece);
  require(!spans.cached(), "spans read cached under pressure");
  require(cachedPages(path, false)[5], "the spans' pages were dropped again under the same pressure");
  host = {.normalPressure = true, .fileBackedBytes = 8 * kPage, .floorBytes = 4 * kPage};
  require(spans.cached(), "auto spans with room again read uncached");
  host.normalPressure = false;
  require(!spans.cached() && !cachedPages(path, false)[5], "the spans' pages stayed as pressure started again");
  const CachedSpansStats stats = spans.stats();
  require(stats.bytes == 2 * kPage && !stats.cached && stats.samples == 7 && stats.drops == 2,
          "the spans' samples and drops are miscounted");
  host.normalPressure = true;
  CachedSpans unsampled({{cached.get(), 0, kPage}}, TableFileCache::On,
                        [] { return std::optional<FileCacheSample>{}; }, std::chrono::nanoseconds(0));
  require(!unsampled.cached() && !unsampled.stats().drops, "spans read cached on a host that could not be sampled");
  // A drop that left a span's pages, its file not mapped, is not counted.
  CachedSpans unmapped({{cached.get(), 0, uint64_t{1} << 62}}, TableFileCache::On,
                       [] { return std::optional<FileCacheSample>{FileCacheSample{}}; }, std::chrono::nanoseconds(0));
  require(!unmapped.cached() && unmapped.stats().samples == 1 && !unmapped.stats().drops,
          "a drop that could not map its span was counted");

  const uint32_t before = samples;
  CachedSpans paced({{cached.get(), 0, kPage}}, TableFileCache::Auto,
                    [&] { return std::optional<FileCacheSample>{host}; }, std::chrono::hours(1));
  std::vector<std::thread> threads;
  std::atomic<uint32_t> readCached = 0;
  for (uint32_t thread = 0; thread < 8; ++thread)
    threads.emplace_back([&] {
      for (uint32_t round = 0; round < 1000; ++round) readCached += spans.cached() + paced.cached();
    });
  for (std::thread &thread : threads) thread.join();
  require(!overlapped, "the host was sampled by two readers at once");
  require(samples > before, "spans of no interval were not sampled again");
  require(readCached >= 8 * 1000, "spans with room read uncached under readers at once");
}

void aFailingSourceIsNamed(const std::filesystem::path &path) {
  const auto missing = path.parent_path() / "missing.gguf";
  rejects([&] { static_cast<void>(WeightSource(missing)); }, "unable to open " + missing.string(),
          "a missing source was reported without its path");
  rejects([&] { static_cast<void>(WeightSource(path.parent_path())); }, "not a regular file",
          "a directory was opened as a source");
  const WeightSource source(path);
  std::filesystem::resize_file(path, 2);
  std::array<uint8_t, 4> bytes{};
  rejects([&] { source.readData(0, bytes); }, "truncated weight file: " + path.string(),
          "a failed read was reported without its path");
  rejects([&] { source.readData(0, bytes, SourceRead::Blocks); }, "truncated weight file: " + path.string(),
          "a failed read as blocks was reported without its path");
}

void expertPagesBackOff(const std::filesystem::path &path) {
  constexpr uint64_t page = 16384;
  splash::test::writeFile(path, std::vector<uint8_t>(4 * page));
  WeightSource file(path, WeightReads::Cached);
  const FileCacheSample room{true, 2 * page, 3 * page, 2 * page};
  std::optional<FileCacheSample> sample = room;
  CachedSpans spans({{&file, 0, file.bytes()}}, TableFileCache::On,
                    expertCacheSampler(page, [&] { return sample; }), std::chrono::nanoseconds(0));
  require(spans.cached(), "free memory and reclaimable pages together suffice");
  uint64_t drops = 0;
  for (const std::optional<FileCacheSample> &bad : std::array<std::optional<FileCacheSample>, 3>{
           FileCacheSample{false, 5 * page, 3 * page}, FileCacheSample{true, 3 * page, 3 * page}, std::nullopt}) {
    sample = bad;
    require(!spans.cached() && spans.stats().drops == ++drops, "stop and release expert pages");
    sample = room;
    require(!spans.cached(), "one good sample does not restart the cache");
    sample = bad;
    require(!spans.cached() && spans.stats().drops == drops, "no repeated release");
    sample = room;
    for (int n = 1; n < std::chrono::seconds(1) / CachedSpans::kInterval; ++n)
      require(!spans.cached(), "expert cache resumed too early");
    require(spans.cached(), "healthy samples restore the expert cache");
  }
}


void alignedBlockFastPathAndOverflowGuards(const std::filesystem::path &path) {
  constexpr size_t kSize = 64 * 1024;
  std::vector<uint8_t> bytes(kSize);
  for (size_t i = 0; i < kSize; ++i) bytes[i] = static_cast<uint8_t>((i * 73 + (i >> 8)) & 0xff);
  splash::test::writeFile(path, bytes);
  {
    const int fd = open(path.c_str(), O_RDONLY);
    require(fd >= 0 && !fsync(fd), "sync aligned block fixture");
    close(fd);
  }
  require(std::ranges::none_of(cachedPages(path, true), std::identity{}), "aligned fixture pages were not dropped");

  const WeightSource uncached(path, WeightReads::Uncached);
  void *raw = nullptr;
  require(posix_memalign(&raw, 4096, 32768) == 0 && raw != nullptr, "allocate 4K-aligned buffer");
  std::unique_ptr<uint8_t, decltype(&std::free)> aligned(static_cast<uint8_t *>(raw), &std::free);
  for (const auto &[off, len] : std::array<std::pair<uint64_t, size_t>, 3>{{{0, 4096}, {16384, 16384}, {32768, 32768}}}) {
    std::memset(aligned.get(), 0, len);
    uncached.readFile(off, {aligned.get(), len}, SourceRead::Blocks);
    require(std::memcmp(aligned.get(), bytes.data() + off, len) == 0, "aligned Blocks fast-path bytes mismatch");
  }
  require(std::ranges::none_of(cachedPages(path, false), std::identity{}),
          "aligned uncached Blocks read polluted page cache");

  // Offset near UINT64_MAX must fail cleanly without uint64 block-alignment wrap-around.
  std::array<uint8_t, 8> tiny{};
  rejects([&] { uncached.readFile(std::numeric_limits<uint64_t>::max() - 16, tiny, SourceRead::Blocks); },
          "weight read offset overflow", "accepted wrapping offset in readBlocks");

  // An empty span reads nothing, and its offset is checked alike plain or as blocks, of either source: one at the
  // file's end is read, one that wraps refused.
  const WeightSource cached(path, WeightReads::Cached);
  for (const WeightSource *source : {&uncached, &cached})
    for (const SourceRead read : {SourceRead::Plain, SourceRead::Blocks}) {
      source->readFile(kSize, {}, read);
      rejects([&] { source->readFile(std::numeric_limits<uint64_t>::max(), {}, read); },
              "weight read offset overflow", "accepted an empty read at a wrapping offset");
    }

  // CachedSpans drop & constructor overflow guards.
  const uint64_t big = std::numeric_limits<uint64_t>::max() - 1024;
  CachedSpans overflowing({{&cached, big, 4096}, {&cached, 0, 4096}}, TableFileCache::On,
                          [] { return std::optional<FileCacheSample>{FileCacheSample{}}; },
                          std::chrono::nanoseconds(0));
  require(overflowing.bytes() == 8192, "CachedSpans byte sum mismatch");
  require(!overflowing.cached() && overflowing.stats().drops == 0, "overflowing span drop should fail cleanly");

  CachedSpans saturated({{&cached, 0, std::numeric_limits<uint64_t>::max() - 10}, {&cached, 0, 100}},
                        TableFileCache::Off, [] { return std::optional<FileCacheSample>{}; },
                        std::chrono::nanoseconds(0));
  require(saturated.bytes() == std::numeric_limits<uint64_t>::max(), "CachedSpans byte sum wrapped");

  // expertCacheSampler stagingBytes overflow guard.
  const FileCacheSample room{true, 65536, 16384, 65536};
  CachedSpans overflowStaging({{&cached, 0, 16384}}, TableFileCache::On,
                              expertCacheSampler(std::numeric_limits<uint64_t>::max() - 1024,
                                                 [&] { return std::optional<FileCacheSample>{room}; }),
                              std::chrono::nanoseconds(0));
  require(!overflowStaging.cached(), "expertCacheSampler wrapped on huge stagingBytes");

  // SourceTensor null file & offset+at overflow guards.
  SourceTensor nullTensor{.file = nullptr, .bytes = 16};
  rejects([&] { nullTensor.read(0, tiny); }, "source tensor has no file", "accepted null SourceTensor file");
  SourceTensor wrapTensor{.file = &uncached, .offset = std::numeric_limits<uint64_t>::max() - 4, .bytes = 16};
  rejects([&] { wrapTensor.read(8, std::span(tiny).first(4)); }, "source tensor offset overflow",
          "accepted wrapping SourceTensor offset");
}
} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-weight-source");
    const auto path = directory.path() / "source.bin";
    splash::test::writeFile(path, kBytes);
    readsTensorDataAfterItsOffset(path);
    readsMoreThanIntMaxBytes(directory.path() / "wide.bin");
    aWriteToTheOpenFileIsRejected(path);
    splash::test::writeFile(path, kBytes);
    aNewFileAtThePathChangesNothing(path);
    readsBlocksAsPlain(directory.path() / "blocks.bin");
    readsThroughTheFileCache(directory.path() / "cached.bin");
    judgesTheFileCacheRoom();
    samplesTheHostLive();
    autoReadsOnlyAnMlxTableOnALargeMac();
    readsAsTheHostAllows(directory.path() / "spans.bin");
    expertPagesBackOff(directory.path() / "experts.bin");
    aFailingSourceIsNamed(path);
    alignedBlockFastPathAndOverflowGuards(directory.path() / "aligned-guards.bin");
    std::cout << "weight source: reads, reads as blocks, reads through the file cache as the host allows and "
                 "auto as the table and the Mac allow, writes to the open file, replacement and naming PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
