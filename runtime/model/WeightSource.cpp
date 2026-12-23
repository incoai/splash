#include "model/WeightSource.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "HostMemory.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>

namespace splash::model {
namespace {

// A source is a model's own file, so its failures name it.
[[noreturn]] void fail(const char *operation, const std::filesystem::path &path) {
  throw std::system_error(errno, std::generic_category(), std::string(operation) + " " + path.string());
}

// The block a Blocks read takes (SourceRead).
constexpr uint64_t kBlockBytes = 4096;

// Bytes [offset, offset + size) of the file open at `fd`, of `fileBytes`
// bytes, as the aligned blocks they lie in, into the reading thread's buffer
// (grown to blockReadBufferBytes of the span when it is smaller), copied out;
// false when the span is wider than kBlockReadBytes or ends past the file.
bool readBlocks(int fd, uint64_t fileBytes, uint64_t offset, std::span<uint8_t> bytes) {
  const uint64_t first = offset / kBlockBytes * kBlockBytes;
  const uint64_t end = std::min((offset + bytes.size() + kBlockBytes - 1) / kBlockBytes * kBlockBytes, fileBytes);
  if (bytes.size() > kBlockReadBytes || end < offset + bytes.size()) return false;
  struct Buffer final {
    std::unique_ptr<uint8_t, decltype(&std::free)> memory{nullptr, &std::free};
    uint64_t bytes = 0;
  };
  thread_local Buffer buffer;
  if (buffer.bytes < end - first) {
    const uint64_t grown = blockReadBufferBytes(bytes.size());
    void *memory = nullptr;
    if (posix_memalign(&memory, 16384, grown)) throw std::bad_alloc();
    buffer.memory.reset(static_cast<uint8_t *>(memory));
    buffer.bytes = grown;
  }
  readWeightBytes(fd, first, {buffer.memory.get(), end - first});
  std::memcpy(bytes.data(), buffer.memory.get() + (offset - first), bytes.size());
  return true;
}

} // namespace

void readWeightBytes(int fd, uint64_t offset, std::span<uint8_t> bytes) {
  if (bytes.size() > uint64_t(std::numeric_limits<off_t>::max()) ||
      offset > uint64_t(std::numeric_limits<off_t>::max()) - bytes.size())
    throw std::overflow_error("weight read offset overflow");
  while (!bytes.empty()) {
    const ssize_t count = pread(fd, bytes.data(), bytes.size(), static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) throw std::system_error(errno, std::generic_category(), "read weight bytes");
    if (!count) throw std::runtime_error("truncated weight file");
    offset += count;
    bytes = bytes.subspan(count);
  }
}

struct WeightSource::Impl {
  std::filesystem::path path;
  int file = -1;
  struct stat state{};
  uint64_t dataOffset = 0;
  std::atomic<WeightReads> reads{WeightReads::Cached};
  Read read;  // of bytes that are in no file
  Impl(std::string name, uint64_t bytes, Read read) : path(std::move(name)), read(std::move(read)) {
    state.st_size = static_cast<off_t>(bytes);
  }
  Impl(const std::filesystem::path &path, WeightReads reads) : path(path), reads(reads) {
    file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) fail("unable to open", path);
    if (fstat(file, &state) || (reads == WeightReads::Uncached && fcntl(file, F_NOCACHE, 1))) {
      const int error = errno;
      close(file);
      errno = error;
      fail("unable to open", path);
    }
    if (!S_ISREG(state.st_mode)) {
      close(file);
      throw std::runtime_error("weight source is not a regular file: " + path.string());
    }
  }
  ~Impl() {
    if (file >= 0) close(file);
  }
};

WeightSource::WeightSource(const std::filesystem::path &path, WeightReads reads)
    : impl_(std::make_unique<Impl>(path, reads)) {}
WeightSource::WeightSource(std::string name, uint64_t bytes, Read read)
    : impl_(std::make_unique<Impl>(std::move(name), bytes, std::move(read))) {}
WeightSource::~WeightSource() = default;
const std::filesystem::path &WeightSource::path() const noexcept { return impl_->path; }
int WeightSource::descriptor() const noexcept { return impl_->file; }
uint64_t WeightSource::bytes() const noexcept { return uint64_t(impl_->state.st_size); }
std::array<int64_t, 5> WeightSource::identity() const noexcept {
  const struct stat &opened = impl_->state;
  return {int64_t(opened.st_dev), int64_t(opened.st_ino), int64_t(opened.st_size), opened.st_mtimespec.tv_sec,
          opened.st_mtimespec.tv_nsec};
}
void WeightSource::setDataOffset(uint64_t offset) {
  if (offset > bytes()) throw std::runtime_error("weight source data starts past its end: " + impl_->path.string());
  impl_->dataOffset = offset;
}
uint64_t WeightSource::dataOffset() const noexcept { return impl_->dataOffset; }
void WeightSource::setReads(WeightReads reads) const {
  if (impl_->read || impl_->reads.exchange(reads) == reads) return;
  if (fcntl(impl_->file, F_NOCACHE, reads == WeightReads::Uncached)) fail("unable to set how to read", impl_->path);
}
void WeightSource::readData(uint64_t offset, std::span<uint8_t> bytes, SourceRead read) const {
  if (offset > std::numeric_limits<uint64_t>::max() - impl_->dataOffset)
    throw std::overflow_error("weight read offset overflow");
  readFile(impl_->dataOffset + offset, bytes, read);
}
void WeightSource::readFile(uint64_t offset, std::span<uint8_t> bytes, SourceRead read) const {
  if (impl_->read) return impl_->read(offset, bytes);
  try {
    if (read == SourceRead::Blocks && impl_->reads == WeightReads::Uncached &&
        offset <= std::numeric_limits<uint64_t>::max() - bytes.size() &&
        readBlocks(impl_->file, this->bytes(), offset, bytes))
      return;
    readWeightBytes(impl_->file, offset, bytes);
  } catch (const std::exception &error) {
    throw std::runtime_error(std::string(error.what()) + ": " + impl_->path.string());
  }
}
void WeightSource::checkUnchanged() const {
  if (impl_->read) return;
  struct stat current{};
  if (fstat(impl_->file, &current)) fail("unable to stat", impl_->path);
  const struct stat &opened = impl_->state;
  if (current.st_size != opened.st_size || current.st_mtimespec.tv_sec != opened.st_mtimespec.tv_sec ||
      current.st_mtimespec.tv_nsec != opened.st_mtimespec.tv_nsec)
    throw std::runtime_error("weight source was written while the model is loaded: " + impl_->path.string());
}

std::shared_ptr<const WeightSource> reopenWeightSource(const WeightSource &source, WeightReads reads) {
  std::shared_ptr<WeightSource> reopened;
  try {
    reopened = std::make_shared<WeightSource>(source.path(), reads);
  } catch (const std::runtime_error &) {
    // The path can now name a directory. Keep reading the original file.
    return nullptr;
  }
  if (reopened->identity() != source.identity()) return nullptr;
  reopened->setDataOffset(source.dataOffset());
  return reopened;
}

std::optional<FileCacheSample> sampleFileCache() noexcept {
  uint32_t level = 0;
  size_t levelSize = sizeof(level);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &levelSize, nullptr, 0) || levelSize != sizeof(level))
    return std::nullopt;
  const std::optional<HostPageCounts> pages = sampleHostPages();
  const std::optional<uint64_t> floor = fileCacheFloorPages();
  if (!pages || !floor) return std::nullopt;
  const auto &[counts, pageSize] = *pages;
  return FileCacheSample{.normalPressure = level == 1, // DISPATCH_MEMORYPRESSURE_NORMAL
                         .fileBackedBytes = counts.external_page_count * pageSize,
                         .floorBytes = *floor * pageSize,
                         .freeBytes = saturatingSubtract(counts.free_count, counts.speculative_count) * pageSize};
}

bool fileCacheRoom(const FileCacheSample &sample) noexcept {
  return sample.normalPressure && sample.fileBackedBytes >= sample.floorBytes;
}

bool fileCacheHolds(const FileCacheSample &sample, uint64_t bytes) noexcept {
  return sample.normalPressure &&
         sample.fileBackedBytes + sample.freeBytes >= std::max(sample.floorBytes, bytes + bytes / 4);
}

TableFileCache tableFileCacheOf(TableFileCache asked, bool planes, uint64_t physicalMemoryBytes) noexcept {
  return asked == TableFileCache::Auto && (!planes || physicalMemoryBytes < (uint64_t{48} << 30)) ? TableFileCache::Off
                                                                                                   : asked;
}

CachedSpans::CachedSpans(std::vector<Span> spans, TableFileCache mode, Sampler sampler,
                         std::chrono::nanoseconds interval)
    : spans_(std::move(spans)), mode_(mode), sampler_(std::move(sampler)), interval_(interval) {
  for (const Span &span : spans_) bytes_ += span.bytes;
}

CachedSpans::Sampler expertCacheSampler(uint64_t stagingBytes, CachedSpans::Sampler sample) {
  // CachedSpans serializes its sampler. Report pressure only on leaving
  // the cache, so an inactive store never invalidates other readers' pages.
  return [stagingBytes, sample = std::move(sample), active = false, wait = 0]() mutable
             -> std::optional<FileCacheSample> {
    auto host = sample();
    if (!host || !host->normalPressure ||
        host->fileBackedBytes + host->freeBytes < host->floorBytes + stagingBytes) {
      wait = std::chrono::seconds(1) / CachedSpans::kInterval;
      if (!active) return std::nullopt;
      active = false;
      return FileCacheSample{};
    }
    if (wait && --wait) return std::nullopt;
    active = true;
    return host;
  };
}

bool CachedSpans::cached() {
  const int64_t now = AwakeClock::now().time_since_epoch().count();
  if (now >= nextSample_.load(std::memory_order_relaxed)) {
    std::unique_lock lock(sampling_, std::try_to_lock);
    if (lock && now >= nextSample_.load(std::memory_order_relaxed)) {
      const std::optional<FileCacheSample> sample = sampler_();
      cached_.store(sample && sample->normalPressure && (mode_ == TableFileCache::On || fileCacheRoom(*sample)),
                    std::memory_order_relaxed);
      samples_.fetch_add(1, std::memory_order_relaxed);
      if (sample) {
        if (!sample->normalPressure && !pressed_ && drop()) drops_.fetch_add(1, std::memory_order_relaxed);
        pressed_ = !sample->normalPressure;
      }
      nextSample_.store((AwakeClock::now() + interval_).time_since_epoch().count(), std::memory_order_relaxed);
    }
  }
  return cached_.load(std::memory_order_relaxed);
}

CachedSpansStats CachedSpans::stats() const noexcept {
  return {bytes_, cached_.load(std::memory_order_relaxed), samples_.load(std::memory_order_relaxed),
          drops_.load(std::memory_order_relaxed)};
}

bool CachedSpans::drop() const noexcept {
  const uint64_t page = static_cast<uint64_t>(getpagesize());
  bool dropped = true;
  for (const Span &span : spans_) {
    if (!span.file || !span.bytes) continue;
    const uint64_t first = span.offset / page * page;
    const uint64_t length = span.offset + span.bytes - first;
    void *mapped = mmap(nullptr, length, PROT_READ, MAP_SHARED, span.file->descriptor(), static_cast<off_t>(first));
    if (mapped == MAP_FAILED) {
      dropped = false;
      continue;
    }
    dropped = msync(mapped, length, MS_INVALIDATE) == 0 && dropped;
    munmap(mapped, length);
  }
  return dropped;
}

void SourceTensor::read(uint64_t at, std::span<uint8_t> destination, SourceRead read) const {
  if (at > bytes || destination.size() > bytes - at) throw std::out_of_range("source tensor read is out of bounds");
  file->readData(offset + at, destination, read);
}

} // namespace splash::model
