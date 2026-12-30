#include "model/WeightImages.hpp"

#include "StderrLine.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

namespace splash::model {
namespace {

// One read or write copies 8 MiB; eight parallel copies use the Mac SSD's full rate.
constexpr uint64_t kCopyPart = 8 << 20;
// Copy offsets are page-aligned for uncached reads into Metal buffers.
constexpr uint64_t kCopyPage = 16384;
// keepCopies() leaves 4 GiB free on the volume.
constexpr uint64_t kCopySpare = 4ULL << 30;

struct CopyPart final {
  uint8_t *memory;
  uint64_t offset, bytes;
};

// A copied image region at memory, with length bytes and file offset offset.
void addParts(std::vector<CopyPart> &parts, std::span<uint8_t> memory, uint64_t offset) {
  for (uint64_t at = 0; at < memory.size(); at += kCopyPart)
    parts.push_back({memory.data() + at, offset + at, std::min<uint64_t>(kCopyPart, memory.size() - at)});
}

// Move each part completely with move; retry EINTR and throw on other errors or a short read/write.
template <class Move> void moveParts(const std::vector<CopyPart> &parts, int file, Move move) {
  parallelFor(parts.size(), [&](size_t index, unsigned) {
    CopyPart part = parts[index];
    while (part.bytes) {
      const ssize_t moved = move(file, part.memory, part.bytes, static_cast<off_t>(part.offset));
      if (moved < 0 && errno == EINTR) continue;
      if (moved <= 0) throw std::system_error(moved ? errno : EIO, std::generic_category(), "a weight image's copy");
      part.memory += moved;
      part.offset += static_cast<uint64_t>(moved);
      part.bytes -= static_cast<uint64_t>(moved);
    }
  });
}

} // namespace

WeightFile WeightImages::load(ImagePlan image, bool deferred) {
  // A restore's writer holds its image in place (restore()).
  if (lent_ || restoring_) throw std::logic_error("weights load while a restore is under way");
  if (deferral_ != Deferral::None) throw std::logic_error("weights load after the deferred image");
  const bool reserve = released_ || deferred;
  metal::MetalBuffer buffer =
      reserve ? backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component)
              : backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
  if (!reserve) image.write(contentsOf(buffer), buffer);
  WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                  image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                  std::move(image.planned), std::move(image.formats));
  images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), !reserve, !reserve});
  if (deferred) deferral_ = Deferral::Waits;
  return file;
}

metal::AllocationResult WeightImages::loadDeferred(const metal::AllocationAdmission &admit) {
  if (deferral_ != Deferral::Waits || released_) throw std::logic_error("no deferred weights to load");
  Image &image = images_.back();
  const metal::AllocationResult admitted =
      admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
  if (!admitted) return admitted;
  try {
    image.write(contentsOf(image.buffer), image.buffer);
  } catch (...) {
    backend_->releaseMemory(image.buffer);
    throw;
  }
  image.held = image.written = true;
  deferral_ = Deferral::Held;
  return {};
}

WeightImages::~WeightImages() {
  static_cast<void>(endWrite());
  if (copies_ >= 0) ::close(copies_);
}

bool WeightImages::keepCopies(size_t first, size_t last, const std::filesystem::path &folder) {
  if (first >= last || last > images_.size()) throw std::out_of_range("copied weight images are out of range");
  if (released_ || lent_ || restoring_ || copies_ >= 0)
    throw std::logic_error("weights copied while they are not all in memory, or again");
  std::vector<CopyPart> parts;
  std::vector<uint64_t> offsets;
  uint64_t bytes = 0;
  for (size_t index = first; index < last; ++index) {
    offsets.push_back(bytes);
    const std::span<uint8_t> memory = contentsOf(images_[index].buffer);
    addParts(parts, memory, bytes);
    bytes += (memory.size() + kCopyPage - 1) / kCopyPage * kCopyPage;
  }
  std::error_code unknown;
  const std::filesystem::space_info space = std::filesystem::space(folder, unknown);
  if (unknown || space.available < bytes + kCopySpare) return false;
  std::string name = (folder / ".weight-copies-XXXXXX").string();
  const int file = ::mkstemp(name.data());
  if (file < 0) return false;
  ::unlink(name.c_str());
  try {
    if (::fcntl(file, F_SETFD, FD_CLOEXEC) || ::fcntl(file, F_NOCACHE, 1) || ::ftruncate(file, static_cast<off_t>(bytes)))
      throw std::system_error(errno, std::generic_category(), "a weight image's copy");
    moveParts(parts, file, ::pwrite);
  } catch (const std::system_error &) {
    ::close(file);
    return false;
  }
  copies_ = file;
  for (size_t index = first; index < last; ++index) images_[index].copy = offsets[index - first];
  return true;
}

bool WeightImages::readFailed() const noexcept {
  return writing_ && !writing_->copied.empty() && writing_->ended.load(std::memory_order_acquire) && writing_->failure;
}

void WeightImages::giveUpCopies() {
  logLine("The copies of the draft's weights could not be read back; they are written from their sources from now on.");
  ::close(copies_);
  copies_ = -1;
  for (Image &image : images_) image.copy.reset();
}

std::exception_ptr WeightImages::endWrite() {
  if (!writing_) return nullptr;
  writing_->thread.join();
  const std::exception_ptr failure = writing_->failure;
  writing_.reset();
  return failure;
}

void WeightImages::release() {
  // Release fails while a borrower still has bindings to the lent memory.
  if (lent_) throw std::logic_error("weights released while lent");
  // The next restore writes the image again, so this write's failure does not matter.
  static_cast<void>(endWrite());
  for (Image &image : images_) {
    if (!image.held) continue;
    backend_->releaseMemory(image.buffer);
    image.held = image.written = false;
  }
  if (deferral_ == Deferral::Held) deferral_ = Deferral::Waits;
  released_ = true;
  restoring_ = false;
}

void WeightImages::lend(size_t first, size_t last) {
  if (first >= last || last > images_.size()) throw std::out_of_range("lent weight images are out of range");
  if (released_) throw std::logic_error("weights lent while released");
  for (size_t index = 0; index < images_.size(); ++index)
    if (!images_[index].written && (index < first || index >= last))
      throw std::logic_error("other weights lent while some are");
  // On restore, image data is read from its source if reading the copies failed.
  const bool read = writing_ && !writing_->copied.empty();
  if (endWrite() && read) giveUpCopies();
  restoring_ = false;
  lent_ = true;
  for (size_t index = first; index < last; ++index) images_[index].written = false;
}

std::vector<metal::MetalBuffer> WeightImages::buffers(size_t first, size_t last) const {
  if (first > last || last > images_.size()) throw std::out_of_range("weight images are out of range");
  std::vector<metal::MetalBuffer> buffers;
  for (size_t index = first; index < last; ++index) buffers.push_back(images_[index].buffer);
  return buffers;
}

bool WeightImages::writing() const noexcept {
  return writing_ && writing_->copied.empty() && !writing_->ended.load(std::memory_order_acquire);
}

bool WeightImages::reading() const noexcept {
  return writing_ && !writing_->copied.empty() && !writing_->ended.load(std::memory_order_acquire);
}

bool WeightImages::restore(const metal::AllocationAdmission &admit) {
  if (!released_ && !lent_) throw std::logic_error("weights are not released");
  if (writing()) throw std::logic_error("weights restored while an image is being written");
  if (reading()) return false;
  const size_t last = writing_ ? writing_->image : 0;
  const std::vector<size_t> copied = writing_ ? writing_->copied : std::vector<size_t>{};
  if (const std::exception_ptr failure = endWrite(); failure && !copied.empty()) {
    giveUpCopies();
    for (const size_t index : copied) images_[index].written = false;
  } else if (failure) {
    try {
      std::rethrow_exception(failure);
    } catch (const metal::MetalAllocationError &) {
      // A writer refused memory of its own leaves the image released too.
      backend_->releaseMemory(images_[last].buffer);
      images_[last].held = images_[last].written = false;
      throw;
    }
  }
  const std::span<Image> due = std::span(images_).first(undeferred());
  if (const auto next = std::ranges::find(due, false, &Image::written); next != due.end()) {
    Image &image = *next;
    if (image.held && image.copy) {
      auto reading = std::make_unique<Writing>();
      std::vector<CopyPart> parts;
      for (size_t index = 0; index < images_.size(); ++index) {
        Image &lent = images_[index];
        if (lent.written || !lent.held || !lent.copy) continue;
        addParts(parts, contentsOf(lent.buffer), *lent.copy);
        reading->copied.push_back(index);
        lent.written = restoring_ = true;
      }
      reading->thread = std::thread([parts = std::move(parts), file = copies_, &state = *reading, written = written_] {
        try {
          moveParts(parts, file, ::pread);
        } catch (...) {
          state.failure = std::current_exception();
        }
        state.ended.store(true, std::memory_order_release);
        if (written) written();
      });
      writing_ = std::move(reading);
      return false;
    }
    const metal::AllocationResult admitted =
        image.held ? metal::AllocationResult{}
                   : admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
    if (!admitted)
      throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    image.held = image.written = restoring_ = true;
    // The image stays in place: load() refuses a restore under way.
    auto writing = std::make_unique<Writing>();
    writing->image = static_cast<size_t>(next - due.begin());
    writing->thread = std::thread([&image, &state = *writing, written = written_] {
      try {
        image.write(contentsOf(image.buffer), image.buffer);
      } catch (...) {
        state.failure = std::current_exception();
      }
      // Ended before the loop wakes: the restore() it wakes for must find the write over.
      state.ended.store(true, std::memory_order_release);
      if (written) written();
    });
    writing_ = std::move(writing);
  }
  if (writing_) return false;
  released_ = lent_ = restoring_ = false;
  return true;
}

std::vector<WeightImages::Contents> WeightImages::contents() const {
  std::vector<Contents> result;
  for (const Image &image : images_) {
    const auto *bytes = static_cast<const uint8_t *>(image.buffer.contents());
    result.push_back({image.component, {bytes, bytes ? image.buffer.sizeBytes() : 0}});
  }
  return result;
}

unsigned loadThreads() noexcept { return std::max(1u, std::thread::hardware_concurrency()); }

void parallelFor(size_t count, const std::function<void(size_t index, unsigned thread)> &task) {
  struct Work {
    Work(const std::function<void(size_t, unsigned)> &task, size_t count) : task(task), count(count) {}
    const std::function<void(size_t, unsigned)> &task;
    const size_t count;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex failureMutex;
    std::exception_ptr failure;
  } work(task, count);
  dispatch_apply_f(std::min<size_t>(count, loadThreads()), DISPATCH_APPLY_AUTO, &work, [](void *context, size_t thread) {
    auto &work = *static_cast<Work *>(context);
    for (size_t index; !work.failed.load(std::memory_order_relaxed) && (index = work.next++) < work.count;) {
      try {
        work.task(index, static_cast<unsigned>(thread));
      } catch (...) {
        std::lock_guard lock(work.failureMutex);
        if (!work.failure) work.failure = std::current_exception();
        work.failed = true;
      }
    }
  });
  if (work.failure) std::rethrow_exception(work.failure);
}

void zeroUnwritten(std::span<uint8_t> image, std::vector<std::pair<uint64_t, uint64_t>> extents) {
  std::sort(extents.begin(), extents.end());
  uint64_t written = 0;
  for (const auto &[offset, bytes] : extents) {
    if (offset > image.size() || bytes > image.size() - offset)
      throw std::out_of_range("weight image extent is out of bounds");
    if (offset > written) std::memset(image.data() + written, 0, offset - written);
    written = std::max(written, offset + bytes);
  }
  std::memset(image.data() + written, 0, image.size() - written);
}

} // namespace splash::model
