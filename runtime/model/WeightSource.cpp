#include "model/WeightSource.hpp"

#include <sys/stat.h>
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
  explicit Impl(const std::filesystem::path &path) : path(path) {
    file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) fail("unable to open", path);
    // Loading reads each tensor once into memory: through the page cache it
    // would leave another copy of the model there.
    if (fstat(file, &state) || fcntl(file, F_NOCACHE, 1)) {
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
  ~Impl() { close(file); }
};

WeightSource::WeightSource(const std::filesystem::path &path) : impl_(std::make_unique<Impl>(path)) {}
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
void WeightSource::readData(uint64_t offset, std::span<uint8_t> bytes, SourceRead read) const {
  if (offset > std::numeric_limits<uint64_t>::max() - impl_->dataOffset)
    throw std::overflow_error("weight read offset overflow");
  readFile(impl_->dataOffset + offset, bytes, read);
}
void WeightSource::readFile(uint64_t offset, std::span<uint8_t> bytes, SourceRead read) const {
  try {
    if (read == SourceRead::Blocks && offset <= std::numeric_limits<uint64_t>::max() - bytes.size() &&
        readBlocks(impl_->file, this->bytes(), offset, bytes))
      return;
    readWeightBytes(impl_->file, offset, bytes);
  } catch (const std::exception &error) {
    throw std::runtime_error(std::string(error.what()) + ": " + impl_->path.string());
  }
}
void WeightSource::checkUnchanged() const {
  struct stat current{};
  if (fstat(impl_->file, &current)) fail("unable to stat", impl_->path);
  const struct stat &opened = impl_->state;
  if (current.st_size != opened.st_size || current.st_mtimespec.tv_sec != opened.st_mtimespec.tv_sec ||
      current.st_mtimespec.tv_nsec != opened.st_mtimespec.tv_nsec)
    throw std::runtime_error("weight source was written while the model is loaded: " + impl_->path.string());
}

void SourceTensor::read(uint64_t at, std::span<uint8_t> destination, SourceRead read) const {
  if (at > bytes || destination.size() > bytes - at) throw std::out_of_range("source tensor read is out of bounds");
  file->readData(offset + at, destination, read);
}

} // namespace splash::model
