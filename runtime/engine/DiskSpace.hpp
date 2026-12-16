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
  // Where it is mounted.
  std::string mountPoint;
  // What can be written now (f_bavail x f_bsize). Space macOS would first
  // have to purge, which the Finder counts as available, is not.
  uint64_t availableBytes = 0;
  uint64_t sizeBytes = 0;
  // A volume of this Mac's own (MNT_LOCAL), whose free space the tier
  // follows.
  bool local = false;
};

// The volume the directory at `path`, or the nearest one above it that
// exists, lives on; empty when it cannot be measured.
[[nodiscard]] std::optional<DiskVolume> volumeOf(const std::filesystem::path &path);

// The most --max-cache-disk auto lets the tier hold.
inline constexpr uint64_t kAutomaticCacheDiskBytes = uint64_t{32} << 30;

// What a disk tier leaves free on its volume: 10 GiB, or 5% of a volume
// smaller than 200 GiB.
[[nodiscard]] uint64_t diskFloorBytes(uint64_t volumeBytes) noexcept;

// What a volume could give a disk tier beyond the floor, counting the blocks
// the tier's own files hold (`heldBytes`) as its:
//   max(0, available + held - floor).
[[nodiscard]] uint64_t diskRoomBytes(uint64_t availableBytes, uint64_t heldBytes,
                                     uint64_t floorBytes) noexcept;

// The most a disk tier with the automatic quota may hold on a local volume:
// a quarter of its room there (diskRoomBytes), and at most the quota:
//   min(quota, max(0, available + held - floor) / 4).
// The tier's own writes and punches move bytes between available and held,
// so they leave the limit where it is; space anything else takes or frees
// moves it by a quarter. Several such tiers on one volume each settle at
// (available - floor) / (tiers + 3) of what was available before them, so
// free space stays above the floor, and blocks a snapshot keeps when the tier
// frees them cost it at most a third more than it freed.
[[nodiscard]] uint64_t diskLimitBytes(uint64_t quotaBytes, uint64_t availableBytes,
                                      uint64_t heldBytes, uint64_t floorBytes) noexcept;
// The most active KV may take there (model::DiskBudget::activeLimitBytes),
// and a tier whose quota is a size: all of its room, and at most the quota:
//   min(quota, max(0, available + held - floor)).
// The tier's own writes and punches leave it where it is; space anything
// else takes or frees moves it byte for byte, so tiers with sizes on one
// volume take its room in turn, down to the floor, with no margin above it.
// While a local snapshot keeps the blocks such a tier frees, each copy it
// writes in place of another takes free space and the copy it gives up
// frees nothing, so free space can fall below the floor, as far as a full
// volume, until the tier holds no copy or the snapshot goes.
[[nodiscard]] uint64_t diskActiveLimitBytes(uint64_t quotaBytes, uint64_t availableBytes,
                                            uint64_t heldBytes, uint64_t floorBytes) noexcept;
// That limit on `volume`, where the tier's files hold `heldBytes`; the quota
// on a volume the tier does not follow, one not local or not measured.
[[nodiscard]] uint64_t volumeActiveLimitBytes(uint64_t quotaBytes, const std::optional<DiskVolume> &volume,
                                              uint64_t heldBytes) noexcept;

// Why the automatic quota leaves the tier off on this volume, where the
// tier's files would already hold `heldBytes`: it cannot be measured, it is
// not local, or its limit (diskLimitBytes) would not hold `minimumBytes`.
// Empty when the tier turns on.
[[nodiscard]] std::optional<std::string>
automaticDiskRefusal(const std::optional<DiskVolume> &volume, uint64_t heldBytes,
                     uint64_t minimumBytes);

// "12.3 GiB".
[[nodiscard]] std::string gibibytes(uint64_t bytes);

// Keeps a disk tier within what its volume leaves it. A reading of the
// volume its files live on adds the blocks the tier's files hold and gives
// the budget's active limit (diskActiveLimitBytes) and limit, the active one
// for a size and a quarter of the room for the automatic quota
// (diskLimitBytes); off a local volume the quota is both. Each measure, at
// every control pass and for a write that found the volume full, sets them
// from the reading that landed since the last one, if any, and asks for the
// next unless one is under way. Readings run in the background on the engine's
// SSD readers while no step waits for reads (model::SsdReaders::start), so a
// volume that holds its calls never holds the engine thread; the tier waits
// only for the first. In a persistent cache's root one limit bounds every
// namespace together, and the tier may use all of it: the others nobody
// holds as it reads count among what the tier holds, and while the root
// holds more than its limit the reading removes them, oldest first, before
// the tier gives up a copy of its own. One another process holds is that
// process's to count, so tiers on one root at once each keep their own
// limit. A write that found the volume full while the volume shows room
// above the floor, or on a volume whose free space the tier does not follow,
// met a limit the measure cannot see (a volume quota, a disk image whose
// host is full) or a volume that filled and freed again before the measure.
// A second such write says it was a limit: for the rest of the process both
// limits stay within what the tier holds then, its live slots, and it goes
// on serving and replacing its copies within that; a later such write
// lowers them again.
class DiskSpace final {
public:
  // The budget's quota is the automatic one (--max-cache-disk auto) or, not
  // `automatic`, a size. The files live on one volume, which `readVolume`
  // reads on `readers`, empty when it cannot be measured. A persistent
  // tier's are in a namespace it holds under `cacheRoot`, whose other
  // namespaces nobody holds (CacheDirectory::idle) each reading counts;
  // temporary files are under none (empty). Measures the volume, waiting for
  // it: the tier takes nothing before its limit is set.
  DiskSpace(std::shared_ptr<model::DiskBudget> budget, bool automatic,
            std::vector<std::shared_ptr<model::SlotFile>> files,
            std::function<std::optional<DiskVolume>()> readVolume,
            std::shared_ptr<model::SsdReaders> readers, std::filesystem::path cacheRoot = {});
  // Stops the reading under way, waiting for it once a reader took it.
  ~DiskSpace();
  DiskSpace(const DiskSpace &) = delete;
  DiskSpace &operator=(const DiskSpace &) = delete;

  // Sets the limits from the reading that landed since the last measure, if
  // one did, and asks for the next unless one is under way. Engine thread.
  void measure();
  // A write's report of a full volume waits for a measure: no reading is
  // under way, or the one asked for after the report landed. Engine thread.
  [[nodiscard]] bool fullReportWaits() const noexcept {
    return (fullAsked_ || budget_->fullReported()) && (!reading_ || reading_->ended(0));
  }
  // Finishes the reading the last measure asked for, reading here too, and
  // sets the limits from it: the constructor waits for its reading so, and
  // tests wait for theirs. Engine thread.
  void finishReading();
  // As of the last measure: the volume, empty when it could not be measured;
  // what the tier's files and the other namespaces held then; and what the
  // other namespaces held.
  [[nodiscard]] const std::optional<DiskVolume> &volume() const noexcept { return volume_; }
  [[nodiscard]] uint64_t heldBytes() const noexcept { return heldBytes_; }
  [[nodiscard]] uint64_t othersBytes() const noexcept { return othersBytes_; }
  // The volume's free space sets the limit: it is measured and local.
  [[nodiscard]] bool followed() const noexcept { return volume_ && volume_->local; }
  // The quota is the automatic one, not a size.
  [[nodiscard]] bool automatic() const noexcept { return automatic_; }

private:
  // What a reading found: the volume, what the tier's files and the other
  // namespaces held, what those it left held, and the limits they give
  // before a limit the measure cannot see caps them.
  struct Reading final {
    std::optional<DiskVolume> volume;
    uint64_t heldBytes = 0, othersBytes = 0;
    uint64_t limitBytes = 0, activeLimitBytes = 0;
  };
  // Reads the volume, the blocks the tier's files hold and the root's other
  // namespaces, and removes those its limit no longer holds. On a reader.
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
  // The reading under way, none once applied; what it found, its readers'
  // until it landed; and whether a write had found the volume full when it
  // was asked for.
  std::shared_ptr<model::SsdReaders::Batch> reading_;
  Reading landed_;
  bool fullAsked_ = false;
  // A write found the volume full while the measure showed room.
  bool fullWithRoom_ = false;
  // What the tier held when a write met a limit the measure cannot see;
  // none until one did.
  static constexpr uint64_t kNoCap = std::numeric_limits<uint64_t>::max();
  uint64_t heldCapBytes_ = kNoCap;
};

} // namespace splash::engine
