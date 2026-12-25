#pragma once

#include "metal/MetalBackend.hpp"
#include "model/WeightMemory.hpp"
#include "model/WeightStore.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace splash::model {

// The most source bytes a load task reads or stages, but for a transposed copy, which is one task.
inline constexpr uint64_t kLoadStepBytes = 4 << 20;

// Writes every byte of an image. A writer that uses only the CPU ignores buffer.
using ImageWriter = std::function<void(std::span<uint8_t> bytes, const metal::MetalBuffer &buffer)>;

[[nodiscard]] inline std::span<uint8_t> contentsOf(const metal::MetalBuffer &image) {
  return {static_cast<uint8_t *>(image.contents()), image.sizeBytes()};
}

// `component` names the image, as target/layer-0.bin, and `magic` its header. `declaredBytes` is its record's size
// where not `bytes`, and `planned` the bytes readers parse while the image holds no memory.
struct ImagePlan final {
  std::string component;
  std::string magic;
  uint32_t layer = 0;
  uint32_t type = 0;
  uint64_t bytes = 0;
  ImageWriter write;
  uint64_t declaredBytes = 0;
  std::shared_ptr<const std::vector<gguf::Fill>> planned = {};
  std::string formats = {};
};

// A model's weights, each image in a buffer of its own. Memory can be released and restored while every view stays the
// same handle. A restore writes on its own thread, during which the engine leaves memory and the backend alone.
class WeightImages final : public WeightMemory {
public:
  WeightImages(metal::MetalBackend &backend, std::string contentIdentity) noexcept
      : backend_(&backend), contentIdentity_(std::move(contentIdentity)) {}
  WeightImages(const WeightImages &) = delete;
  WeightImages &operator=(const WeightImages &) = delete;
  ~WeightImages() override;

  // A tensor bound directly, without a WeightFile header or sections.
  [[nodiscard]] metal::MetalBuffer loadBuffer(std::string name, uint64_t bytes, ImageWriter write);
  // While the weights are released, only reserves the image, which the next restore writes. Refused during a restore.
  // A `deferred` image, the last, is reserved until loadDeferred() writes it, and again from the next release() on.
  [[nodiscard]] WeightFile load(ImagePlan image, bool deferred = false);
  [[nodiscard]] uint64_t deferredBytes() const noexcept {
    return deferral_ == Deferral::Waits ? images_.back().buffer.sizeBytes() : 0;
  }
  // Leaves the image waiting, without memory, when its write throws.
  [[nodiscard]] metal::AllocationResult loadDeferred(const metal::AllocationAdmission &admit);
  [[nodiscard]] const std::string &contentIdentity() const noexcept { return contentIdentity_; }
  [[nodiscard]] bool released() const noexcept override { return released_; }
  // Waits for an image being written.
  void release() override;
  // Ends the last image's write, then takes back the next and starts writing it.
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override;
  [[nodiscard]] bool writing() const noexcept override;
  // `notifier` runs on the writing thread as each write ends.
  void setCompletionNotifier(std::function<void()> notifier) override { written_ = std::move(notifier); }

  struct Contents final {
    std::string_view component;
    std::span<const uint8_t> bytes;
  };
  // In load order, valid until the next load(); an image's bytes are empty while released.
  [[nodiscard]] std::vector<Contents> contents() const;

private:
  metal::MetalBuffer allocate(const std::string &name, uint64_t bytes, const ImageWriter &write,
                              bool deferred = false);
  struct Image final {
    std::string component;
    metal::MetalBuffer buffer;
    ImageWriter write;
  };
  struct Writing final {
    std::thread thread;
    std::atomic<bool> ended{false};
    std::exception_ptr failure;
  };
  std::exception_ptr endWrite();
  [[nodiscard]] size_t undeferred() const noexcept { return images_.size() - (deferral_ != Deferral::None); }

  metal::MetalBackend *backend_;
  std::string contentIdentity_;
  std::vector<Image> images_;
  enum class Deferral : uint8_t { None, Waits, Held } deferral_ = Deferral::None;
  bool released_ = false;
  // The images taken back since release().
  size_t restored_ = 0;
  std::unique_ptr<Writing> writing_;
  std::function<void()> written_;
};

[[nodiscard]] unsigned loadThreads() noexcept;

// Runs task(index, thread) for every index below count, thread below loadThreads(). Rethrows the first exception once
// every worker has stopped.
void parallelFor(size_t count, const std::function<void(size_t index, unsigned thread)> &task);

// Zeroes the image's bytes outside the extents, [offset, offset + bytes).
void zeroUnwritten(std::span<uint8_t> image, std::vector<std::pair<uint64_t, uint64_t>> extents);

} // namespace splash::model
