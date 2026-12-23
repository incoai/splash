#include "model/WeightImages.hpp"

#include "Bfloat16.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace splash::model {

WeightFile WeightImages::load(ImagePlan image) {
  // A restore's writer holds its image in place (restore()).
  if (released_ && restored_) throw std::logic_error("weights load while a restore is under way");
  metal::MetalBuffer buffer =
      released_ ? backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component)
                : backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
  if (!released_) image.write(contentsOf(buffer), buffer);
  WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                  image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                  std::move(image.planned), std::move(image.formats));
  images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write)});
  return file;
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
  // The next restore writes the image again, so its write's failure, if
  // any, no longer matters.
  static_cast<void>(endWrite());
  // During a restore, only the images it took back hold memory.
  const size_t held = released_ ? restored_ : images_.size();
  for (size_t index = 0; index < held; ++index) backend_->releaseMemory(images_[index].buffer);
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
  if (restored_ < images_.size()) {
    Image &image = images_[restored_];
    const metal::AllocationResult admitted =
        admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
    if (!admitted)
      throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    ++restored_;
    // The image stays in place: load(), the only call that adds one, refuses
    // a restore under way.
    auto writing = std::make_unique<Writing>();
    writing->thread = std::thread([&image, &state = *writing, written = written_] {
      try {
        image.write(contentsOf(image.buffer), image.buffer);
      } catch (...) {
        state.failure = std::current_exception();
      }
      // Ended before the loop wakes, so that the restore() it wakes for finds
      // the write over.
      state.ended.store(true, std::memory_order_release);
      if (written) written();
    });
    writing_ = std::move(writing);
  }
  released_ = restored_ < images_.size() || writing_ != nullptr;
  return !released_;
}

std::vector<WeightImages::Contents> WeightImages::contents() const {
  std::vector<Contents> result;
  for (const Image &image : images_) {
    const auto *bytes = static_cast<const uint8_t *>(image.buffer.contents());
    result.push_back({image.component, {bytes, bytes ? image.buffer.sizeBytes() : 0}});
  }
  return result;
}

void writeGdnDecay(const uint8_t *values, uint64_t count, bool bfloat16, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    float logarithm;
    if (bfloat16) {
      uint16_t bits;
      std::memcpy(&bits, values + 2 * i, 2);
      logarithm = widenBfloat16(bits);
    } else {
      std::memcpy(&logarithm, values + 4 * i, 4);
    }
    const auto decay = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
    if (!std::isfinite(decay)) throw std::runtime_error("non-finite GDN decay");
    std::memcpy(to + 4 * i, &decay, 4);
  }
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
