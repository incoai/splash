#include "model/WeightImages.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace splash::model {
namespace {

// Empty while released or deferred.
std::span<const uint8_t> heldMemory(const metal::MetalBuffer &buffer) noexcept {
  const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
  return {bytes, bytes ? buffer.sizeBytes() : 0};
}

} // namespace

WeightFile WeightImages::load(ImagePlan image, bool deferred) {
  // A restore's writer holds its image in place (restore()).
  if (released_ && restored_) throw std::logic_error("weights load while a restore is under way");
  if (deferral_ != Deferral::None) throw std::logic_error("weights load after the deferred image");
  const bool reserve = released_ || deferred;
  metal::MetalBuffer buffer =
      reserve ? backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component)
              : backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
  if (!reserve) image.write(contentsOf(buffer), buffer);
  WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                  image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                  std::move(image.planned), std::move(image.formats));
  images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write)});
  if (deferred) deferral_ = Deferral::Waits;
  return file;
}

metal::AllocationResult WeightImages::loadDeferred(const metal::AllocationAdmission &admit) {
  if (deferral_ != Deferral::Waits || released_) throw std::logic_error("no deferred weights to load");
  const Image &image = images_.back();
  const metal::AllocationResult admitted =
      admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
  if (!admitted) return admitted;
  try {
    image.write(contentsOf(image.buffer), image.buffer);
  } catch (...) {
    backend_->releaseMemory(image.buffer);
    throw;
  }
  deferral_ = Deferral::Held;
  return {};
}

WeightImages::~WeightImages() { static_cast<void>(endWrite()); }

std::exception_ptr WeightImages::endWrite() {
  if (!writing_) return nullptr;
  writing_->thread.join();
  const std::exception_ptr failure = writing_->failure;
  writing_.reset();
  return failure;
}

void WeightImages::release() {
  // The next restore writes the image again, so this write's failure does not matter.
  static_cast<void>(endWrite());
  // During a restore, only the images it took back hold memory.
  const size_t held = released_ ? restored_ : undeferred();
  for (size_t index = 0; index < held; ++index) backend_->releaseMemory(images_[index].buffer);
  if (deferral_ == Deferral::Held) {
    backend_->releaseMemory(images_.back().buffer);
    deferral_ = Deferral::Waits;
  }
  released_ = true;
  restored_ = 0;
}

bool WeightImages::writing() const noexcept {
  return writing_ && !writing_->ended.load(std::memory_order_acquire);
}

bool WeightImages::restore(const metal::AllocationAdmission &admit) {
  if (!released_) throw std::logic_error("weights are not released");
  if (writing()) throw std::logic_error("weights restored while an image is being written");
  if (const std::exception_ptr failure = endWrite()) {
    try {
      std::rethrow_exception(failure);
    } catch (const metal::MetalAllocationError &) {
      // A writer refused memory of its own leaves the image released too.
      backend_->releaseMemory(images_[--restored_].buffer);
      throw;
    }
  }
  if (restored_ < undeferred()) {
    Image &image = images_[restored_];
    const metal::AllocationResult admitted =
        admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
    if (!admitted)
      throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    ++restored_;
    // The image stays in place: load() refuses a restore under way.
    auto writing = std::make_unique<Writing>();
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
  released_ = restored_ < undeferred() || writing_ != nullptr;
  return !released_;
}

std::vector<WeightImages::Contents> WeightImages::contents() const {
  std::vector<Contents> result;
  for (const Image &image : images_) result.push_back({image.component, heldMemory(image.buffer)});
  return result;
}

metal::PageResidency WeightImages::residency() const noexcept {
  uint64_t heldBytes = 0;
  for (const Image &image : images_) heldBytes += heldMemory(image.buffer).size();
  metal::PageResidency held;
  for (const Image &image : images_) {
    const metal::PageResidency sample = metal::sampleResidency(heldMemory(image.buffer), heldBytes);
    held.bytes += sample.bytes;
    held.residentBytes += sample.residentBytes;
  }
  return held;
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
