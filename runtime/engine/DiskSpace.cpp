#include "engine/DiskSpace.hpp"

#include "StderrLine.hpp"
#include "engine/CacheDirectory.hpp"

#include <fcntl.h>
#include <sys/mount.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace splash::engine {
namespace {

constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kFloorBytes = 10 * kGiB;

DiskVolume volumeFrom(const struct statfs &status) {
  const uint64_t block = status.f_bsize;
  return {status.f_mntonname, uint64_t{status.f_bavail} * block,
          uint64_t{status.f_blocks} * block, (status.f_flags & MNT_LOCAL) != 0};
}

} // namespace

std::optional<DiskVolume> volumeOf(const std::filesystem::path &path) {
  std::filesystem::path directory = path;
  for (;;) {
    const int descriptor = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (descriptor >= 0) {
      struct statfs status {};
      const bool measured = ::fstatfs(descriptor, &status) == 0;
      ::close(descriptor);
      return measured ? std::optional(volumeFrom(status)) : std::nullopt;
    }
    if (!directory.has_relative_path())
      return std::nullopt;
    directory = directory.parent_path();
  }
}

uint64_t diskFloorBytes(uint64_t volumeBytes) noexcept {
  return std::min(kFloorBytes, volumeBytes / 20);
}

uint64_t diskRoomBytes(const DiskVolume &volume, uint64_t heldBytes) noexcept {
  const uint64_t room = volume.availableBytes + heldBytes;
  return room - std::min(room, diskFloorBytes(volume.sizeBytes));
}

uint64_t volumeLimitBytes(uint64_t quotaBytes, const std::optional<DiskVolume> &volume, uint64_t heldBytes,
                          bool automatic) noexcept {
  if (!volume || !volume->local)
    return quotaBytes;
  return std::min(quotaBytes, diskRoomBytes(*volume, heldBytes) / (automatic ? 4 : 1));
}

std::optional<std::string> automaticDiskRefusal(const std::optional<DiskVolume> &volume,
                                                uint64_t heldBytes, uint64_t minimumBytes) {
  if (!volume)
    return "its volume cannot be measured";
  if (!volume->local)
    return volume->mountPoint + " is not a local volume";
  if (volumeLimitBytes(kAutomaticCacheDiskBytes, volume, heldBytes, true) < minimumBytes)
    return gibibytes(volume->availableBytes) + " available on " + volume->mountPoint +
           " is too little beyond the " + gibibytes(diskFloorBytes(volume->sizeBytes)) + " it keeps free";
  return std::nullopt;
}

std::string gibibytes(uint64_t bytes) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.1f GiB", static_cast<double>(bytes) / kGiB);
  return text;
}

DiskSpace::DiskSpace(std::shared_ptr<model::DiskBudget> budget, bool automatic,
                     std::vector<std::shared_ptr<model::SlotFile>> files,
                     std::function<std::optional<DiskVolume>()> readVolume,
                     std::shared_ptr<model::SsdReaders> readers, std::filesystem::path cacheRoot)
    : budget_(std::move(budget)), automatic_(automatic), files_(std::move(files)),
      readVolume_(std::move(readVolume)), readers_(std::move(readers)), cacheRoot_(std::move(cacheRoot)) {
  if (!budget_ || files_.empty() || !readVolume_)
    throw std::invalid_argument("a disk tier's space needs its budget, a file and its volume's reader");
  measure();
  finishReading();
}

DiskSpace::~DiskSpace() {
  if (reading_)
    readers_->stop(*reading_);
}

DiskSpace::Reading DiskSpace::read() const {
  Reading reading{.volume = readVolume_()};
  uint64_t own = 0;
  for (const std::shared_ptr<model::SlotFile> &file : files_)
    own += file->allocatedBytes();
  // Listed at each reading, because other servers leave, take and remove caches meanwhile.
  const std::vector<CacheDirectory::Idle> others =
      cacheRoot_.empty() ? std::vector<CacheDirectory::Idle>{} : CacheDirectory::idle(cacheRoot_);
  for (const CacheDirectory::Idle &cache : others)
    reading.othersBytes += cache.bytes;
  reading.heldBytes = own + reading.othersBytes;
  const uint64_t quota = budget_->capacityBytes();
  reading.activeLimitBytes = volumeLimitBytes(quota, reading.volume, reading.heldBytes);
  reading.limitBytes = volumeLimitBytes(quota, reading.volume, reading.heldBytes, automatic_);
  // The oldest cache nobody holds goes before a copy of this one's, unless used since it was listed.
  for (auto oldest = others.begin();
       oldest != others.end() && own + reading.othersBytes > reading.limitBytes; ++oldest) {
    reading.othersBytes -= oldest->bytes;
    if (CacheDirectory::remove(*oldest))
      logLine("Persistent cache: removed ", oldest->path.string(), " (", gibibytes(oldest->bytes),
              "), the oldest cache nobody holds, to keep the cache root within ",
              gibibytes(reading.limitBytes), ".");
  }
  return reading;
}

void DiskSpace::measure() {
  if (reading_) {
    if (!reading_->ended(0))
      return;
    apply();
  }
  // A write's report of a full volume goes with the reading asked for after it.
  fullAsked_ = budget_->takeFullReport();
  reading_ = readers_->start(1, [this](size_t) { landed_ = read(); }, 1);
}

void DiskSpace::finishReading() {
  readers_->finish(*reading_);
  apply();
}

void DiskSpace::apply() {
  if (const std::exception_ptr failure = std::exchange(reading_, nullptr)->failure())
    std::rethrow_exception(failure);
  volume_ = landed_.volume;
  heldBytes_ = landed_.heldBytes;
  othersBytes_ = landed_.othersBytes;
  if (volume_)
    budget_->setVolumeAvailableBytes(volume_->availableBytes);
  const uint64_t floor = volume_ ? diskFloorBytes(volume_->sizeBytes) : 0;
  // The first may have met a volume that has freed since; from the second on, a limit this measure cannot see.
  if (std::exchange(fullAsked_, false) && (!followed() || volume_->availableBytes > floor) &&
      std::exchange(fullWithRoom_, true) && budget_->usedBytes() < heldCapBytes_) {
    const bool first = heldCapBytes_ == kNoCap;
    heldCapBytes_ = budget_->usedBytes();
    const std::string seen =
        !volume_          ? "its volume full, which cannot be measured"
        : !volume_->local ? volume_->mountPoint + " full, a volume whose free space it does not follow"
                          : volume_->mountPoint + " full while it shows " +
                                gibibytes(volume_->availableBytes) + " available";
    if (first)
      logLine("SSD cache: a second write found ", seen, "; the cache keeps within the ",
              gibibytes(heldCapBytes_), " it holds while this server runs.");
  }
  // The tier may use the whole root: the other caches go as it grows, before active KV takes room beyond the limit.
  budget_->setLimitBytes(std::min(landed_.limitBytes, heldCapBytes_));
  budget_->setActiveLimitBytes(std::min(landed_.activeLimitBytes, heldCapBytes_));
}

} // namespace splash::engine
