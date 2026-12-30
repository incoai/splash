#pragma once

#include "metal/MetalBackend.hpp"
#include "model/WeightMemory.hpp"
#include "model/WeightStore.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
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
  // Waits for an image write to finish. Throws std::logic_error while images are lent.
  void release() override;
  // The number of images loaded.
  [[nodiscard]] size_t count() const noexcept { return images_.size(); }
  // Lends buffers in [first, last) for the caller to write. No command may be in flight, and commands may not bind
  // these images until restore() writes them. The first restore() ends the loan; a later lend() can take only images
  // written since then.
  void lend(size_t first, size_t last);
  [[nodiscard]] bool lent() const noexcept { return lent_; }
  // Copies images in [first, last) to an unnamed file in folder. After a lend(), restore() reads the copies together on
  // the CPU while commands bind none of them; Muse draft took .1 s to read copies versus .44 s to repack sources on an
  // M5 Pro. Returns false without changes if folder cannot hold them. A failed read discards the copies and restores
  // from sources.
  bool keepCopies(size_t first, size_t last, const std::filesystem::path &folder);
  // Returns false after a copy read fails; the restore() that detects failure still waits before writing from sources.
  [[nodiscard]] bool keepsCopies() const noexcept { return copies_ >= 0 && !readFailed(); }
  // Whether a restore is reading lent images from their copies.
  [[nodiscard]] bool reading() const noexcept;
  // Returns buffers for images in [first, last).
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers(size_t first, size_t last) const;
  // Ends the current image write, then takes back the next released or lent image and starts its write.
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
  struct Image final {
    std::string component;
    metal::MetalBuffer buffer;
    ImageWriter write;
    // Whether the buffer holds memory; false after release until restore() takes the image back.
    bool held = true;
    // Whether the buffer holds the image's data; false after release or lending until restore() writes it.
    bool written = true;
    // Offset of this image's copy in the keepCopies file.
    std::optional<uint64_t> copy = {};
  };
  struct Writing final {
    size_t image = 0;
    // Images restored together from copies; empty when this write uses source data.
    std::vector<size_t> copied = {};
    std::thread thread;
    std::atomic<bool> ended{false};
    std::exception_ptr failure;
  };
  // Whether the latest copy read failed and no restore() or lend() has handled it.
  [[nodiscard]] bool readFailed() const noexcept;
  // Closes the copy file, releasing its disk space, and clears copy offsets.
  void giveUpCopies();
  std::exception_ptr endWrite();
  [[nodiscard]] size_t undeferred() const noexcept { return images_.size() - (deferral_ != Deferral::None); }

  metal::MetalBackend *backend_;
  std::string contentIdentity_;
  std::vector<Image> images_;
  enum class Deferral : uint8_t { None, Waits, Held } deferral_ = Deferral::None;
  bool released_ = false, lent_ = false;
  // Whether restore() has taken an image back since the last release() or lend().
  bool restoring_ = false;
  // Write of the last image taken back by restore(); ends at the next restore() or release().
  std::unique_ptr<Writing> writing_;
  std::function<void()> written_;
  // Copy file handle from keepCopies(); -1 means no file.
  int copies_ = -1;
};

[[nodiscard]] unsigned loadThreads() noexcept;

// Runs task(index, thread) for every index below count, thread below loadThreads(). Rethrows the first exception once
// every worker has stopped.
void parallelFor(size_t count, const std::function<void(size_t index, unsigned thread)> &task);

// Zeroes the image's bytes outside the extents, [offset, offset + bytes).
void zeroUnwritten(std::span<uint8_t> image, std::vector<std::pair<uint64_t, uint64_t>> extents);

} // namespace splash::model
