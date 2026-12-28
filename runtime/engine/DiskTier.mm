#include "engine/DiskTier.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/DiskLabels.hpp"
#include "engine/RuntimeResources.hpp"
#include "ops/KvSlotFormat.hpp"

#include <CommonCrypto/CommonHMAC.h>
#import <Foundation/Foundation.h>

#include <array>
#include <chrono>
#include <fstream>
#include <numeric>
#include <sstream>

namespace splash::engine {
namespace {

// Long enough for a process that is closing to finish its flush or be stopped.
constexpr std::chrono::seconds kCacheLockWait{20};
static_assert(kCacheLockWait > supervision::kStop);
// Every start, even one that keeps no cache itself, removes the caches left unused for this long or in plain text.
constexpr std::chrono::hours kStaleCache{24 * 14};

// The cache changes with every write, so Time Machine would copy it again each time.
void excludeFromBackups(const std::filesystem::path &root) {
  NSURL *url = [NSURL fileURLWithPath:@(root.c_str()) isDirectory:YES];
  NSError *error = nil;
  if (![url setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:&error])
    logLine("Persistent cache root ", root.string(), " stays in Time Machine backups (",
            error.localizedDescription.UTF8String, ").");
}

// The slot files' own key, made from the one in the server's key file.
model::SlotKey cacheKey(const std::filesystem::path &path) {
  constexpr std::streamsize kFileBytes = 44;
  std::array<char, kFileBytes + 1> text;
  std::ifstream file(path, std::ios::binary);
  file.read(text.data(), text.size());
  if (file.gcount() != kFileBytes)
    throw std::runtime_error("no usable key in " + path.string());
  constexpr std::string_view use = "splash slot files";
  model::SlotKey key;
  static_assert(sizeof(key) == CC_SHA256_DIGEST_LENGTH);
  CCHmac(kCCHmacAlgSHA256, text.data(), kFileBytes, use.data(), use.size(), key.data());
  return key;
}

struct KvFile final {
  uint64_t slotBytes = 0;
  model::SlotFile::Options options;
};

uint64_t heldBytes(const std::vector<CacheDirectory::Idle> &caches) {
  uint64_t bytes = 0;
  for (const CacheDirectory::Idle &cache : caches)
    bytes += cache.bytes;
  return bytes;
}

// Empty when another process holds the directory or it cannot be used: the tier then keeps temporary files.
PersistentCacheFiles openPersistentCache(const std::filesystem::path &root, const std::filesystem::path &keyFile,
                                         const std::string &cacheNamespace,
                                         const std::vector<KvFile> &kvFiles,
                                         uint64_t stateSlotBytes, const model::SlotFile::Options &stateOptions,
                                         const std::shared_ptr<model::DiskBudget> &budget,
                                         const std::function<bool()> &cancelled) {
  try {
    if (root.empty())
      throw std::runtime_error("no home directory to keep it in");
    const model::SlotKey key = cacheKey(keyFile);
    std::error_code ignored;
    const bool made = !std::filesystem::exists(root, ignored);
    PersistentCacheFiles files;
    files.directory = CacheDirectory::open(root, cacheNamespace, kCacheLockWait, cancelled);
    if (made && std::filesystem::exists(root, ignored))
      excludeFromBackups(root);
    if (!files.directory) {
      if (!cancelled || !cancelled())
        logLine("Persistent cache ", (root / cacheNamespace).string(),
                " is in use by another process; this one keeps a temporary cache.");
      return {};
    }
    const std::vector<std::byte> tag(reinterpret_cast<const std::byte *>(cacheNamespace.data()),
                                     reinterpret_cast<const std::byte *>(cacheNamespace.data()) +
                                         cacheNamespace.size());
    for (size_t part = 0; part < kvFiles.size(); ++part)
      files.kv.push_back(std::make_shared<model::SlotFile>(
          kvFiles[part].slotBytes, budget,
          model::SlotFile::Persistence{part ? files.directory->kvWindowSlots() : files.directory->kvSlots(),
                                       part ? files.directory->kvWindowRecords() : files.directory->kvRecords(),
                                       key, tag, kvSlotLabelBytes(kvFiles.size() > 1)},
          kvFiles[part].options));
    files.states = std::make_shared<model::SlotFile>(
        stateSlotBytes, budget,
        model::SlotFile::Persistence{files.directory->stateSlots(),
                                     files.directory->stateRecords(), key, tag, sizeof(StateLabel)},
        stateOptions);
    return files;
  } catch (const std::exception &error) {
    logLine("Persistent cache disabled (", error.what(), "); this process keeps a temporary cache.");
    return {};
  }
}

void reportDiskTier(const DiskSpace &space, const model::DiskBudget &budget, uint64_t writesPerDay,
                    std::string_view files, uint64_t kvSlotBytes, uint64_t stateBytes) {
  std::ostringstream line;
  line << "SSD cache: up to " << gibibytes(budget.limitBytes()) << " of " << files;
  if (space.othersBytes())
    line << " beside " << gibibytes(space.othersBytes()) << " of other caches there";
  const std::optional<DiskVolume> &volume = space.volume();
  line << " (";
  if (!space.followed()) {
    line << "its quota, on a volume whose free space it does not follow";
  } else {
    if (budget.limitBytes() < budget.capacityBytes())
      line << (space.automatic() ? "a quarter of the " : "the ")
           << gibibytes(diskRoomBytes(*volume, space.heldBytes()))
           << " its volume has";
    else
      line << (space.automatic() ? "its automatic quota" : "its quota") << ", while its volume has room";
    line << " beyond the " << gibibytes(diskFloorBytes(volume->sizeBytes)) << " it keeps free";
  }
  line << ")";
  if (writesPerDay)
    line << "; a write budget of " << gibibytes(writesPerDay)
         << " a day, starting with a quarter of a day's; while it is spent the cache writes nothing and "
            "keeps to memory until it refills";
  line << "; ";
  if (kvSlotBytes)
    line << "KV pages of " << kvSlotBytes / 1024 << " KiB and ";
  line << "states of " << stateBytes / kMiB << " MiB, a state's write staging through "
       << stateBytes / kMiB << " MiB of the memory plan"
       << (writesPerDay ? ", given back while the write budget is spent" : "") << "; --max-cache-disk 0 turns it off.";
  logLine(line.str());
}

} // namespace

uint64_t activeRoomBytes(const RuntimeResourcesConfig &config, uint64_t quotaBytes) {
  std::error_code ignored;
  const bool root = !config.persistentCacheKey.empty() && !config.cacheRoot.empty();
  return volumeLimitBytes(quotaBytes,
                          config.diskVolume(root ? config.cacheRoot : std::filesystem::temp_directory_path(ignored)),
                          root ? heldBytes(CacheDirectory::idle(config.cacheRoot)) : 0);
}

DiskTier openDiskTier(const RuntimeResourcesConfig &config, const std::string &cacheNamespace,
                      uint64_t quotaBytes, const kv::Layout &kvLayout, uint64_t stateBytes,
                      bool relaunchSpills, const std::shared_ptr<model::SsdReaders> &readers) {
  DiskTier tier;
  const bool persistent = !config.persistentCacheKey.empty();
  const kv::SlotFormat kvFormat(kvLayout);
  std::vector<KvFile> kvFiles;
  for (const kv::Component part : kv::kAllComponents)
    if (kvLayout.components() & kv::componentBit(part))
      kvFiles.push_back({model::SlotFile::slotBytesFor(kvFormat.payloadBytes(part)),
                         {.segments = kvFormat.segments(part), .deferWrites = readers->criticalBusyProbe()}});
  const model::SlotFile::Options stateOptions{.deferWrites = readers->criticalBusyProbe()};
  const uint64_t stateSlotBytes = model::SlotFile::slotBytesFor(stateBytes);
  if (quotaBytes) {
    tier.budget = std::make_shared<model::DiskBudget>(quotaBytes);
    if (config.cacheDiskWritesPerDay)
      tier.budget->setWriteBudget(config.cacheDiskWritesPerDay);
    std::optional<std::string> rootRefusal, temporaryRefusal;
    if (config.cacheDisk.automatic) {
      const uint64_t minimumBytes = 2 * stateSlotBytes + (uint64_t{1} << 30);
      std::error_code ignored;
      temporaryRefusal = automaticDiskRefusal(
          config.diskVolume(std::filesystem::temp_directory_path(ignored)), 0, relaunchSpills ? 0 : minimumBytes);
      // Idle caches make room for the tier, its own among them, which this start does not hold yet.
      if (persistent && !config.cacheRoot.empty())
        rootRefusal = automaticDiskRefusal(config.diskVolume(config.cacheRoot),
                                           heldBytes(CacheDirectory::idle(config.cacheRoot)), minimumBytes);
    }
    if (persistent && !rootRefusal) {
      tier.persistent = openPersistentCache(config.cacheRoot, config.persistentCacheKey, cacheNamespace, kvFiles,
                                            stateSlotBytes, stateOptions, tier.budget, config.cancelled);
      tier.states = tier.persistent.states;
    }
    if (!tier.states && temporaryRefusal) {
      if (rootRefusal)
        tier.offReason = "for its root, " + *rootRefusal + "; for temporary files, " + *temporaryRefusal;
      else
        tier.offReason = persistent ? "for temporary files, " + *temporaryRefusal : *temporaryRefusal;
    } else if (!tier.states) {
      if (rootRefusal)
        logLine("Persistent cache off: ", *rootRefusal, "; the SSD cache keeps temporary files.");
      try {
        tier.states = std::make_shared<model::SlotFile>(stateSlotBytes, tier.budget, stateOptions);
      } catch (const std::exception &error) {
        tier.offReason = error.what();
      }
    }
    if (!tier.offReason.empty()) {
      logLine("SSD cache off: ", tier.offReason, "; the state staging the plan set aside stays unused.");
      tier.budget.reset();
    }
  }
  // After the open: this start's own cache is held by now, and a held one stays.
  for (const std::filesystem::path &root : {config.cacheRoot, config.defaultCacheRoot})
    tier.plainDeletedBytes += CacheDirectory::removeStale(CacheDirectory::idle(root), kStaleCache);
  if (tier.plainDeletedBytes)
    logLine("Deleted ", gibibytes(tier.plainDeletedBytes),
            " of SSD cache that Splash 1.9.2 or older kept unencrypted.");
  if (!tier.budget)
    return tier;
  tier.kv = tier.persistent.kv;
  try {
    for (size_t part = tier.kv.size(); part < kvFiles.size(); ++part)
      tier.kv.push_back(std::make_shared<model::SlotFile>(kvFiles[part].slotBytes, tier.budget, kvFiles[part].options));
  } catch (const std::exception &error) {
    tier.kv.clear();
    logLine("SSD cache KV storage disabled; state storage remains enabled (", error.what(), ").");
  }
  // Links are resolved now, so that a measure after the folder went still reads the volume of the open files.
  std::vector<std::shared_ptr<model::SlotFile>> files{tier.states};
  files.insert(files.end(), tier.kv.begin(), tier.kv.end());
  const std::filesystem::path directory =
      tier.persistent.directory ? config.cacheRoot : std::filesystem::temp_directory_path();
  std::error_code unresolved;
  std::filesystem::path resolved = std::filesystem::canonical(directory, unresolved);
  if (unresolved)
    resolved = directory;
  tier.space = std::make_unique<DiskSpace>(
      tier.budget, config.cacheDisk.automatic, std::move(files),
      [diskVolume = config.diskVolume, resolved] { return diskVolume(resolved); }, readers,
      tier.persistent.directory ? resolved : std::filesystem::path{});
  reportDiskTier(*tier.space, *tier.budget, config.cacheDiskWritesPerDay,
                 tier.persistent.directory
                     ? "persistent files in " + tier.persistent.directory->path().string()
                     : "temporary files in " + directory.string(),
                 tier.kv.empty() ? 0 : std::accumulate(kvFiles.begin(), kvFiles.end(), uint64_t{0},
                                                       [](uint64_t bytes, const KvFile &file) {
                                                         return bytes + file.slotBytes;
                                                       }),
                 stateBytes);
  return tier;
}

} // namespace splash::engine
