#pragma once

#include "model/SlotFile.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splash::engine {

// The volume a disk tier's files live on, as fstatfs says.
struct DiskVolume final {
  std::string mountPoint;
  // What can be written now, without the space macOS would first have to purge.
  uint64_t availableBytes = 0;
  uint64_t sizeBytes = 0;
  // A volume of this Mac's own (MNT_LOCAL). The tier follows the free space of no other.
  bool local = false;
};

// `path` need not exist: the nearest directory above it that does counts. Empty when the volume cannot be measured.
[[nodiscard]] std::optional<DiskVolume> volumeOf(const std::filesystem::path &path);

// The most --max-cache-disk auto lets the tier hold.
inline constexpr uint64_t kAutomaticCacheDiskBytes = uint64_t{32} << 30;

// What a disk tier leaves free on its volume: 10 GiB, or 5% of a volume smaller than 200 GiB.
[[nodiscard]] uint64_t diskFloorBytes(uint64_t volumeBytes) noexcept;

// What the volume could give a tier whose files hold `heldBytes`: all beyond the floor.
[[nodiscard]] uint64_t diskRoomBytes(const DiskVolume &volume, uint64_t heldBytes) noexcept;

// The most such a tier may take: the quota, and on a local volume no more than its room. An automatic quota takes a
// quarter of the room, so that several tiers settle above the floor; active K/V may take all of it.
[[nodiscard]] uint64_t volumeLimitBytes(uint64_t quotaBytes, const std::optional<DiskVolume> &volume,
                                        uint64_t heldBytes, bool automatic = false) noexcept;

// Why the automatic quota leaves the tier off on this volume; empty when the tier turns on.
[[nodiscard]] std::optional<std::string>
automaticDiskRefusal(const std::optional<DiskVolume> &volume, uint64_t heldBytes,
                     uint64_t minimumBytes);

// "12.3 GiB".
[[nodiscard]] std::string gibibytes(uint64_t bytes);

// Readings run on the SSD readers, so a hanging volume never holds the engine thread; only the first is awaited.
class DiskSpace final {
public:
  // `automatic`: a quota the user did not give. `cacheRoot`: empty for temporary files. Waits for the first reading.
  DiskSpace(std::shared_ptr<model::DiskBudget> budget, bool automatic,
            std::vector<std::shared_ptr<model::SlotFile>> files,
            std::function<std::optional<DiskVolume>()> readVolume,
            std::shared_ptr<model::SsdReaders> readers, std::filesystem::path cacheRoot = {});
  // Stops the reading under way, waiting for it once a reader took it.
  ~DiskSpace();
  DiskSpace(const DiskSpace &) = delete;
  DiskSpace &operator=(const DiskSpace &) = delete;

  // Sets the limits from the reading that landed since the last call, if any, and asks for the next. Engine thread.
  void measure();
  // Whether measuring now would take a write's report of a full volume. Engine thread.
  [[nodiscard]] bool fullReportWaits() const noexcept {
    return (fullAsked_ || budget_->fullReported()) && (!reading_ || reading_->ended(0));
  }
  // Finishes the reading the last measure asked for, on this thread too, and sets the limits from it. Engine thread.
  void finishReading();
  // As of the last measure. heldBytes(): the tier's files and the root's other namespaces, othersBytes() the latter.
  [[nodiscard]] const std::optional<DiskVolume> &volume() const noexcept { return volume_; }
  [[nodiscard]] uint64_t heldBytes() const noexcept { return heldBytes_; }
  [[nodiscard]] uint64_t othersBytes() const noexcept { return othersBytes_; }
  // The volume's free space sets the limit.
  [[nodiscard]] bool followed() const noexcept { return volume_ && volume_->local; }
  // The quota is the automatic one, not a size.
  [[nodiscard]] bool automatic() const noexcept { return automatic_; }

private:
  // The limits here are the ones before heldCapBytes_ caps them.
  struct Reading final {
    std::optional<DiskVolume> volume;
    uint64_t heldBytes = 0, othersBytes = 0;
    uint64_t limitBytes = 0, activeLimitBytes = 0;
  };
  // On a reader. While the root holds more than its limit it also removes other namespaces nobody holds, oldest first.
  [[nodiscard]] Reading read() const;
  // Sets the limits from the reading that landed; rethrows its failure.
  void apply();

  std::shared_ptr<model::DiskBudget> budget_;
  bool automatic_;
  std::vector<std::shared_ptr<model::SlotFile>> files_;
  std::function<std::optional<DiskVolume>()> readVolume_;
  std::shared_ptr<model::SsdReaders> readers_;
  std::filesystem::path cacheRoot_;
  uint64_t othersBytes_ = 0;
  std::optional<DiskVolume> volume_;
  uint64_t heldBytes_ = 0;
  // None once applied; landed_ is its reader's until it landed. fullAsked_: asked for as a write found the volume full.
  std::shared_ptr<model::SsdReaders::Batch> reading_;
  Reading landed_;
  bool fullAsked_ = false;
  // A write found the volume full while the measure showed room. A second one means a limit no measure can see.
  bool fullWithRoom_ = false;
  // What the tier held when it met such a limit, which bounds both limits from then on; none until it did.
  static constexpr uint64_t kNoCap = std::numeric_limits<uint64_t>::max();
  uint64_t heldCapBytes_ = kNoCap;
};

} // namespace splash::engine
