#include "engine/RuntimeResources.hpp"
#include "engine/StreamedMemoryPlan.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/DiskLabels.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "model/ExpertStore.hpp"
#include "model/Gemma4.hpp"
#include "model/ModelSizing.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfnMeasurement.hpp"
#include "ops/KvSlotFormat.hpp"

#import <Foundation/Foundation.h>

#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <utility>
#include <variant>

namespace splash::engine {
namespace {

uint8_t hexNibble(char value) {
  if (value >= '0' && value <= '9') {
    return static_cast<uint8_t>(value - '0');
  }
  if (value >= 'a' && value <= 'f') {
    return static_cast<uint8_t>(value - 'a' + 10);
  }
  if (value >= 'A' && value <= 'F') {
    return static_cast<uint8_t>(value - 'A' + 10);
  }
  throw std::invalid_argument("manifest SHA-256 is not hexadecimal");
}

uint64_t mebibytes(uint64_t bytes) noexcept { return bytes / kMiB; }

// The startup admission rule. Deliberately independent of the model size:
// it is checked here again at every Metal operation, each image's
// allocation included, as loading and warmup build the residency up.
void requireStartupHeadroom(const MemoryGovernor::HostMemoryProvider &hostMemory, uint64_t reserveBytes,
                            MemoryPressure pressure) {
  const std::optional<HostMemory> host = hostMemory();
  if (host && host->available > reserveBytes && pressure != MemoryPressure::Critical)
    return;
  std::ostringstream why;
  if (host)
    why << mebibytes(host->available) << " MiB reclaimable, " << mebibytes(reserveBytes)
        << " MiB protected for macOS, system pressure " << memoryPressureName(pressure);
  else
    why << "reclaimable host memory cannot be measured";
  throw metal::MetalAllocationError(startMemoryRefusal(why.str()), metal::AllocationFailure::HostPressure);
}

// The format of a persistent cache's files and of what its copies hold. A
// change to either, such as a fix to a kernel that writes KV or state or a
// change to the block identities its labels record (blockIdentity), bumps
// it, so that no start takes back copies of the old one. 3: every key went
// through the reference implementation's RoPE frequencies
// (model::rotaryInverseFrequencies), where format 2's went through others up
// to an ulp apart.
constexpr uint32_t kPersistentCacheFormat = 3;
// How long a start waits for the cache directory another process holds: one
// that is closing has finished its flush, or been stopped by the server, by
// then (supervision::kStop).
constexpr std::chrono::seconds kCacheLockWait{20};
static_assert(kCacheLockWait > supervision::kStop);
// A cache nobody opened or wrote for this long is removed at the next start,
// whether or not that start keeps a cache itself.
constexpr std::chrono::hours kStaleCache{24 * 14};
// How long a start serves on probation (supervision::kProbation).
constexpr auto kProbation = supervision::kProbation;

// A cache root the engine made stays out of Time Machine backups, as
// ~/Library/Caches and $TMPDIR do: its files change with every write.
void excludeFromBackups(const std::filesystem::path &root) {
  NSURL *url = [NSURL fileURLWithPath:@(root.c_str()) isDirectory:YES];
  NSError *error = nil;
  if (![url setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:&error])
    logLine("Persistent cache root ", root.string(), " stays in Time Machine backups (",
            error.localizedDescription.UTF8String, ").");
}

// A KV file of the tier, one for each component of a block's copy
// (kv::SlotFormat), base first: its slots' size and options.
struct KvFile final {
  uint64_t slotBytes = 0;
  model::SlotFile::Options options;
};

// A persistent tier's directory under root and its files, each with its
// slots' size and options, empty when another process holds the directory or
// it cannot be used: the tier then keeps temporary files, as without one. A
// root it makes is excluded from backups. The KV files' records keep labels
// of kvLabelBytes.
PersistentCacheFiles openPersistentCache(const std::filesystem::path &root,
                                         const std::string &cacheNamespace,
                                         const std::vector<KvFile> &kvFiles, uint32_t kvLabelBytes,
                                         uint64_t stateSlotBytes, const model::SlotFile::Options &stateOptions,
                                         const std::shared_ptr<model::DiskBudget> &budget,
                                         const std::function<bool()> &cancelled) {
  try {
    if (root.empty())
      throw std::runtime_error("no home directory to keep it in");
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
                                       tag, kvLabelBytes},
          kvFiles[part].options));
    files.states = std::make_shared<model::SlotFile>(
        stateSlotBytes, budget,
        model::SlotFile::Persistence{files.directory->stateSlots(),
                                     files.directory->stateRecords(), tag, sizeof(StateLabel)},
        stateOptions);
    return files;
  } catch (const std::exception &error) {
    logLine("Persistent cache disabled (", error.what(), "); this process keeps a temporary cache.");
    return {};
  }
}

// The disk tier's startup line: where its files are, its limit and why, its
// write budget and what it caps when one is set, what it holds and stages
// through, and how to turn it off.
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
    const uint64_t floor = diskFloorBytes(volume->sizeBytes);
    if (budget.limitBytes() < budget.capacityBytes())
      line << (space.automatic() ? "a quarter of the " : "the ")
           << gibibytes(diskRoomBytes(volume->availableBytes, space.heldBytes(), floor))
           << " its volume has";
    else
      line << (space.automatic() ? "its automatic quota" : "its quota") << ", while its volume has room";
    line << " beyond the " << gibibytes(floor) << " it keeps free";
  }
  line << ")";
  if (writesPerDay)
    line << "; a write budget of " << gibibytes(writesPerDay)
         << " a day, starting with a quarter of a day's; while it is spent the cache writes nothing and "
            "keeps to memory until it refills";
  line << "; ";
  if (kvSlotBytes)
    line << "KV pages of " << kvSlotBytes / 1024 << " KiB and ";
  const std::string state =
      stateBytes < kMiB ? std::to_string(stateBytes / 1024) + " KiB" : std::to_string(mebibytes(stateBytes)) + " MiB";
  line << "states of " << state << ", a state's write staging through " << state
       << " of the memory plan, held while the cache takes writes; --max-cache-disk 0 "
       << "turns it off.";
  logLine(line.str());
}

// The SSD cache tier as a start opens its files (openDiskTier): its budget,
// its state and KV files, a persistent tier's directory, and its volume's
// measure; none of them when it is off, and no KV file when that alone
// could not be made.
struct DiskTier final {
  std::shared_ptr<model::DiskBudget> budget;
  std::shared_ptr<model::SlotFile> states;
  std::vector<std::shared_ptr<model::SlotFile>> kv;
  PersistentCacheFiles persistent;
  std::unique_ptr<DiskSpace> space;
  // Why it is off though it had a quota (its "SSD cache off" line).
  std::string offReason;
};

// Opens the tier's files where the disk takes them, with `quotaBytes` (none
// leaves it off), each with its slots' size and options: a persistent tier
// keeps its files in a cache directory of its own; when another process
// holds it or it cannot be used, the tier keeps temporary files, as without
// one. The automatic tier opens files only on a volume where its limit would
// hold two states and 1 GiB of KV: a persistent tier's root, whose caches
// nobody holds count as the tier's, else the temporary files'. A relaunch
// whose plan spills (`relaunchSpills`) opens temporary files whatever room
// their volume has: the first engine's context it keeps may rest on the
// tier's KV, and the room bounds each request's commitment instead
// (Engine::admitSpill). Every start removes the root's stale caches.
DiskTier openDiskTier(const RuntimeResourcesConfig &config, const std::string &cacheNamespace,
                      uint64_t quotaBytes, const std::vector<KvFile> &kvFiles, uint32_t kvLabelBytes,
                      uint64_t stateBytes, const model::SlotFile::Options &stateOptions, bool relaunchSpills,
                      const std::shared_ptr<model::SsdReaders> &readers) {
  DiskTier tier;
  // The cache root's caches nobody holds as this start begins, its own
  // included: they are room an automatic persistent tier may take, and the
  // stale ones go once this start holds its own.
  const std::vector<CacheDirectory::Idle> rootCaches =
      config.cacheRoot.empty() ? std::vector<CacheDirectory::Idle>{} : CacheDirectory::idle(config.cacheRoot);
  const uint64_t stateSlotBytes = model::SlotFile::slotBytesFor(stateBytes);
  if (quotaBytes) {
    // A write budget, when one is set, refills on the awake clock the
    // engine schedules its wake-ups on (awakeMilliseconds), so a write it
    // holds back is taken up again when the budget admits it. Without one
    // every write passes.
    tier.budget = std::make_shared<model::DiskBudget>(quotaBytes);
    if (config.cacheDiskWritesPerDay)
      tier.budget->setWriteBudget(config.cacheDiskWritesPerDay);
    std::optional<std::string> rootRefusal, temporaryRefusal;
    if (config.cacheDisk.automatic) {
      const uint64_t minimumBytes = 2 * stateSlotBytes + (uint64_t{1} << 30);
      std::error_code ignored;
      temporaryRefusal = automaticDiskRefusal(
          config.diskVolume(std::filesystem::temp_directory_path(ignored)), 0, relaunchSpills ? 0 : minimumBytes);
      if (config.persistentCache && !config.cacheRoot.empty()) {
        uint64_t heldBytes = 0;
        for (const CacheDirectory::Idle &cache : rootCaches)
          heldBytes += cache.bytes;
        rootRefusal = automaticDiskRefusal(config.diskVolume(config.cacheRoot), heldBytes, minimumBytes);
      }
    }
    if (config.persistentCache && !rootRefusal) {
      tier.persistent = openPersistentCache(config.cacheRoot, cacheNamespace, kvFiles, kvLabelBytes,
                                            stateSlotBytes, stateOptions, tier.budget,
                                            config.cancelled);
      tier.states = tier.persistent.states;
    }
    if (!tier.states && temporaryRefusal) {
      if (rootRefusal)
        tier.offReason = "for its root, " + *rootRefusal + "; for temporary files, " + *temporaryRefusal;
      else
        tier.offReason = config.persistentCache ? "for temporary files, " + *temporaryRefusal : *temporaryRefusal;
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
  // The stale ones go after the open, which holds this start's own cache: a
  // held one stays.
  CacheDirectory::removeStale(rootCaches, kStaleCache);
  if (!tier.budget)
    return tier;
  tier.kv = tier.persistent.kv;
  try {
    for (size_t part = tier.kv.size(); part < kvFiles.size(); ++part)
      tier.kv.push_back(std::make_shared<model::SlotFile>(kvFiles[part].slotBytes, tier.budget, kvFiles[part].options));
  } catch (const std::exception &error) {
    // The persistent files are open by now; without the tier nothing would
    // keep or replace their copies.
    if (tier.persistent.directory)
      throw;
    tier.kv.clear();
    logLine("SSD cache KV storage disabled; state storage remains enabled (", error.what(), ").");
  }
  // The volume sizes the tier before it takes anything back, read through
  // diskVolume, the probe the automatic quota reads it with before the files
  // open, for the folder they opened in: a persistent tier's root, whose
  // other caches nobody holds each measure counts too, else the temporary
  // files' directory. Its links are resolved now, so that a measure after the
  // folder went still reads the volume that holds the open files.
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

// A setting the planner refuses, or a plan the budget cannot hold, refused
// with what its floors take of those the model has: the stores of parts
// that stream, and the floors of a block-sparse target's KV on the SSD
// cache.
RuntimeResourcesError planRefusal(const StreamedMemoryResult &result, uint64_t configuredLimitBytes,
                                  uint64_t hardBudgetBytes, const model::StreamableWeights &streamable,
                                  const model::ModelDescriptor &model, uint32_t lanes) {
  if (!result.requiredBytes)
    return RuntimeResourcesError(RuntimeResourceStage::Configuration, result.error);
  std::string floors = "model weights and their arenas" +
                       (lanes > model::ExecutionLimits::defaultLanes
                            ? " of " + std::to_string(lanes) + " lanes (--max-concurrent-requests; fewer take less)"
                            : std::string()) +
                       " with the runtime reserves, one lane's state, the KV runway";
  if (streamable.expertBytes || streamable.tableBytes)
    floors += ", the streamed stores at their smallest or at the size --expert-memory or --ple-memory sets";
  if (model.capabilities.sparseKv)
    floors += ", the floors of KV on the SSD cache";
  return RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                               floors + " and any SSD cache state staging require " +
                                   std::to_string(result.requiredBytes) + " bytes but the Metal memory budget is " +
                                   std::to_string(hardBudgetBytes) + " bytes",
                               {}, RuntimeResourceFailure::EngineCapacity,
                               protocol::StartShortfall{.bound = memoryBound(configuredLimitBytes, hardBudgetBytes),
                                                        .requiredBytes = result.requiredBytes,
                                                        .budgetBytes = hardBudgetBytes});
}

// An explicit size of `option` that changes nothing: the model has no `what`
// to stream, or the size holds all of it, which then loads.
void reportIgnoredSetting(std::string_view option, const StreamedSetting &setting, uint64_t allBytes,
                          std::string_view modelName, std::string_view what, std::string_view loads) {
  if (setting.mode != StreamedSetting::Mode::Size)
    return;
  if (!allBytes)
    logLine(option, " ignored: ", modelName, " has no ", what, " to stream");
  else if (setting.bytes >= allBytes)
    logLine(option, " ignored: its ", setting.bytes / kMiB, " MiB hold all of the ", what, " (",
            allBytes / kMiB, " MiB), which ", loads);
}

// What `plan` streams that `other` loads whole, the routed experts before
// the PLE table, and that it does; empty for neither.
std::string_view streamedOnlyIn(const StreamedMemoryPlan &plan, const StreamedMemoryPlan &other) {
  if (plan.expertBytes && !other.expertBytes)
    return "routed experts, which load whole without it";
  if (plan.tableBytes && !other.tableBytes)
    return "PLE table, which loads whole without it";
  return {};
}

// Whether the routed experts' store of a model loaded with `loaded` keeps the
// floor a share of `share` of its slots gives: a store no size sets keeps a
// share of its slots as its floor (model::ExpertStoreOptions::floorShare),
// which matters only above its smallest size (`expertMinimumBytes`), where
// every slot is its floor at any share; a model without one keeps any.
bool keepsFloor(const model::ModelLoadOptions &loaded, double share, const model::StreamableWeights &streamable) {
  return loaded.expertFloorBytes || loaded.expertMemoryBytes <= streamable.expertMinimumBytes ||
         loaded.expertFloorShare == share;
}

// What streams of the loaded model, and how an automatic part's store was
// sized; for the routed experts' store, its cap and the floor it starts at
// and gives memory back down to, the model plan's `floorShare` of its slots:
// all of them in a store --expert-memory sizes.
void reportStreamedStores(const model::LoadedModel &loaded, const model::StreamableWeights &streamable,
                          const StreamedSetting &experts, const StreamedSetting &table, double floorShare) {
  const auto automatic = [](const StreamedSetting &setting, std::string_view option, std::string_view beside) {
    return setting.mode == StreamedSetting::Mode::Auto
               ? std::string(", all that ") + std::string(option) + " auto leaves it beside " + std::string(beside)
               : std::string();
  };
  if (const model::SparseRowStore *store = loaded.streamedTable()) {
    const model::SparseRowStats stats = store->stats();
    logLine("Table ", stats.table, " streams from its file: ", stats.tableBytes / kMiB,
            " MiB stay on the SSD; row cache of ", stats.cacheCapacityRows, " rows in ",
            store->committedBytes() / kMiB, " MiB",
            table.mode == StreamedSetting::Mode::Auto && store->committedBytes() == streamable.tableShareBytes
                ? ", the most --ple-memory auto takes: the rows of every id a 128K-token prompt stages"
                : automatic(table, "--ple-memory", "the floors and the KV kept resident"),
            "; ", model::kSsdReaders, " readers.");
  } else if (streamable.tableBytes && table.mode == StreamedSetting::Mode::Auto) {
    logLine("The PLE table loads with the weights: memory holds its ", streamable.tableBytes / kMiB,
            " MiB (--ple-memory auto).");
  }
  if (const model::ExpertStore *store = loaded.expertStore()) {
    const model::ExpertStoreStats stats = store->stats();
    const bool sized = experts.mode == StreamedSetting::Mode::Size;
    // A store --expert-memory sizes is that size in whole slots and chunks,
    // all of it its floor.
    const std::string size =
        sized ? ", the " + std::to_string(experts.bytes / kMiB) + " MiB --expert-memory sets" +
                    (stats.capBytes / kMiB != experts.bytes / kMiB ? " in whole slots and chunks" : "")
              : automatic(experts, "--expert-memory", "the floors and the KV kept resident");
    const std::string floor = std::to_string(stats.floorBytes / kMiB) + " MiB, " +
                              std::to_string(static_cast<int>(std::lround(floorShare * 100))) + "% of its slots";
    const std::string shrinks =
        stats.floorBytes < stats.capBytes
            ? "; it starts at its floor and grows toward its cap as memory allows; while memory is short it gives "
                  "chunks back down to its floor, " + floor
            : "; it gives none back, its floor, " + floor + ", being all of it";
    logLine("Routed experts stream from their files: ", stats.slots, " slots for ", stats.experts, " experts (",
            stats.slots * 100 / std::max<uint64_t>(stats.experts, 1), "%) in ", stats.arenaBytes / kMiB,
            " MiB, a store of ", stats.capBytes / kMiB, " MiB in ", stats.capChunks, " chunks", size, shrinks, ".");
  } else if (streamable.expertBytes && experts.mode == StreamedSetting::Mode::Auto) {
    logLine("Routed experts load with their layers: memory holds their ", streamable.expertBytes / kMiB,
            " MiB (--expert-memory auto).");
  }
}

// The rows the target's decode cycles verify (--verify-rows), and why: those
// its cycles' cost line's floor passes where its experts stream
// (model::CostLine).
void reportVerifyRows(model::VerifyRows rows, bool streamed) {
  if (rows == model::VerifyRows::All)
    logLine("Decode cycles verify every row of the draft's block (--verify-rows all).");
  else
    logLine("Decode cycles verify the rows ",
            streamed ? "their cost line's floor passes" : "of the step their measured costs choose",
            " (--verify-rows auto): greedy and seeded outputs can differ from run to run.");
}

// Where the budget runs fewer requests at once than the lanes: how many at
// typical contexts up to the one served, each by its own tokens as admission
// places it, and beside one of the whole context served, with what would
// hold one more there in the knob that moves the state and KV budget:
// --max-memory where it was set and the Mac allows more, a smaller
// --expert-memory where the routed experts stream (their store takes the
// rest of the memory), or a smaller --max-context; and the knobs that leave
// states and KV more of the memory at every context: a lane's recurrent state
// in bf16 where it is fp32 (`states`, the start's), and no vision tower.
void reportConcurrentRequests(const EngineMemoryBreakdown &budget, uint32_t served, const model::ExpertStore *store,
                              const model::CompositeStateLayout &states) {
  const uint32_t lanes = budget.maximumBatchWidth, requests = budget.concurrentRequests;
  std::string typical, lighter;
  bool typicalFewer = false;
  for (size_t i = 0; i < kTypicalContextTokens.size(); ++i)
    if (const uint32_t fit = budget.typicalRequests[i]) {
      typical += (typical.empty() ? "" : ", ") + std::to_string(fit) + " at " +
                 std::to_string(kTypicalContextTokens[i] / 1024) + "K";
      typicalFewer |= fit < lanes;
    }
  if (requests >= lanes && !typicalFewer)
    return;
  if (!typical.empty())
    logLine("Memory runs requests at once by their context: ", typical, " tokens, of the ", lanes,
            " lanes (--max-concurrent-requests)", typicalFewer ? "; further requests wait for a lane's memory." : ".");
  if (states.target.layers && states.target.format == ops::GdnStateFormat::Float32) {
    model::CompositeStateLayout bf16 = states;
    bf16.target.format = ops::GdnStateFormat::BFloat16;
    lighter = "--state-format bf16 (a lane's state " + std::to_string(mebibytes(bf16.laneBytes())) + " MiB, not " +
              std::to_string(mebibytes(states.laneBytes())) + ")";
  }
  if (budget.visionWeightsBytes)
    lighter += (lighter.empty() ? "" : ", or ") + std::string("--language-only (the vision tower's ") +
               std::to_string(mebibytes(budget.visionWeightsBytes)) + " MiB)";
  if (!lighter.empty())
    logLine("States and KV take more of the memory with ", lighter, ".");
  if (requests >= lanes)
    return;
  std::vector<std::string> remedies;
  if (store) {
    const uint64_t cap = store->stats().capBytes;
    if (cap > budget.moreRequestsBytes)
      remedies.push_back("--expert-memory " + std::to_string((cap - budget.moreRequestsBytes) / kMiB) +
                         "M or less (its store holds " + std::to_string(cap / kMiB) + " MiB)");
  } else if (budget.configuredMemoryLimitBytes) {
    const uint64_t asked = budget.hardBudgetBytes + budget.moreRequestsBytes;
    if (EngineMemoryPolicy::hardBudgetBytes(budget.recommendedWorkingSetBytes, asked, budget.physicalMemoryBytes) ==
        asked)
      remedies.push_back("--max-memory " + std::to_string((asked + kMiB - 1) / kMiB) + "M or more");
  }
  if (budget.moreRequestsContextTokens)
    remedies.push_back("--max-context " + std::to_string(budget.moreRequestsContextTokens) + " or less");
  std::string more;
  for (size_t index = 0; index < remedies.size(); ++index)
    more += (index ? ", or " : "") + remedies[index];
  logLine("Beside one request of the whole ", served, "-token context, memory runs ", requests,
          requests == 1 ? " request at a time" : " requests at once", ": the plan's ",
          mebibytes(budget.dynamicBudgetBytes), " MiB for states and KV hold its KV and ", requests,
          requests == 1 ? " lane's state" : " lanes' states", " of ", mebibytes(budget.laneStateBytes),
          " MiB, and further requests wait for a lane's memory", more.empty() ? "" : "; " + std::to_string(requests + 1),
          more.empty() ? "" : " at once take " + more, ".");
}

// Why a target's long requests keep their KV in memory, empty when they
// spill.
std::string spillOffReason(const model::ModelDescriptor &model, const kv::Layout &layout,
                           const KvSpillPlan &spill, bool tierWritable) {
  if (spill.enabled)
    return {};
  if (!model.capabilities.sparseKv)
    return "its attention is dense";
  if (!layout.spillable())
    return "its KV layout cannot keep a page's index alone";
  if (!tierWritable)
    return "the SSD cache is off";
  return "the floors of KV on the SSD cache do not fit beside the model";
}

// A block-sparse target's startup line: where long requests' KV lives, the
// context and what bounds it, and the readers' memory.
void reportSpill(const model::ModelDescriptor &model, const EngineMemoryBreakdown &budget,
                 std::string_view offReason, uint64_t activeLimitBytes) {
  if (!model.capabilities.sparseKv)
    return;
  const ContextBounds &bounds = budget.contextBounds;
  const KvSpillPlan &spill = budget.kvSpill;
  if (!spill.enabled) {
    logLine("Long requests keep their KV in memory, ", offReason, ": ", bounds.maximum(), " tokens of context.");
    return;
  }
  logLine("Long requests keep their KV on the SSD cache: ", bounds.maximum(), " tokens of context (bound: ",
          bounds.bound(), "; window ", bounds.window, ", resident ", bounds.resident, ", spilled ", bounds.spilled,
          ", disk ", bounds.disk, "); hot block cache ", spill.hotTargetBytes / kMiB, " MiB (floor ",
          spill.hotFloorBytes / kMiB, " MiB); history staging in ", spill.stagingBuffers,
          " buffers; SSD room for active KV ", gibibytes(activeLimitBytes), ".");
}

// A start the model's files refused, as sizing or loading read them, names
// the model, as the error names the part: a part that is not installed
// fails the same way at every start, so it is never retried.
std::string weightRefusal(const model::ModelDescriptor &model, const model::WeightStoreError &error) {
  return model.name + " cannot load: " + error.what();
}

std::array<uint8_t, 32> parseSha256(std::string_view value) {
  if (value.size() != 64) {
    throw std::invalid_argument(
        "manifest SHA-256 must contain exactly 64 hex characters");
  }
  std::array<uint8_t, 32> result{};
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<uint8_t>((hexNibble(value[index * 2]) << 4) |
                                         hexNibble(value[index * 2 + 1]));
  }
  return result;
}

} // namespace

std::string startMemoryRefusal(std::string_view why) {
  return "not enough free memory to start (" + std::string(why) +
         "): close other applications for the best performance, or pass --max-memory to limit Splash's memory";
}

void requireLoadedModel(const model::LoadedModel &loaded) {
  if (!loaded.targetActualAllocatedBytes() ||
      (!loaded.draft.actualAllocatedBytes && !loaded.draft.layout.absent()) ||
      (loaded.descriptor.hasVision() && !loaded.vision.actualAllocatedBytes) ||
      loaded.manifestFingerprintSha256.empty() ||
      loaded.targetManifestFingerprint().empty()) {
    throw std::invalid_argument(
        "loaded model has incomplete allocation accounting");
  }
}

std::string_view runtimeResourceStageName(RuntimeResourceStage stage) {
  switch (stage) {
  case RuntimeResourceStage::Configuration:
    return "configuration";
  case RuntimeResourceStage::BackendCreation:
    return "backend_creation";
  case RuntimeResourceStage::CapabilityValidation:
    return "capability_validation";
  case RuntimeResourceStage::ModelLoading:
    return "model_loading";
  case RuntimeResourceStage::MemoryPlanning:
    return "memory_planning";
  case RuntimeResourceStage::StorageAllocation:
    return "storage_allocation";
  }
  return "unknown";
}

RuntimeCacheIdentity makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                                              std::string_view targetManifestSha256, std::string_view buildId,
                                              kv::Layout targetKvLayout, model::RopeScaling ropeScaling) {
  if (buildId.empty()) {
    throw std::invalid_argument("runtime build id is required");
  }
  if (!targetKvLayout.valid()) {
    throw std::invalid_argument("runtime target KV layout is invalid");
  }
  // Parsing rejects a malformed manifest digest before the KV pool and the
  // cache are built.
  RuntimeCacheIdentity result;
  result.modelLayoutSha256 = model::digestHex(parseSha256(combinedManifestSha256));
  result.buildId = buildId;
  result.kvLayout = targetKvLayout;
  result.ropeScaling = ropeScaling;
  result.targetModelSha256 = model::digestHex(parseSha256(targetManifestSha256));
  return result;
}

std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                     const model::CompositeStateLayout &states) {
  const kv::Layout &kv = identity.kvLayout;
  const model::GdnStateLayout &gdn = states.target;
  const model::DraftStateLayout &draft = states.draft;
  std::ostringstream canonical;
  canonical << "splash-persistent-cache-v" << kPersistentCacheFormat << '\n'
            << identity.modelLayoutSha256 << '\n'
            << "kv " << kv::kPageTokens << ' ' << kv.attentionLayers << ' ' << kv.kvHeads << ' '
            << kv.headDimension << ' ' << kv::formatName(kv.format)
            // Dimension-major values add nothing, so dense layouts keep the
            // caches they wrote.
            << (kv.valuesTokenMajor ? " values-token-major" : "");
  // A block index's pooled keys (kv::Layout::indexDimension), bf16, one a
  // block of SPLASH_ATTENTION_BLOCK_TOKENS tokens. A change to how a block's
  // key is pooled, normalized or rotated changes this line.
  if (kv.indexDimension)
    canonical << " index " << kv.indexDimension << " bf16 block " << SPLASH_ATTENTION_BLOCK_TOKENS;
  // A sliding window (kv::Layout::windowTokens), which also orders a page's
  // regions in its slot (kv::Layout::region) and labels a slot with its
  // page's form (KvSlotLabel). A layout without one keeps the line it had.
  if (kv.windowedLayers)
    canonical << " window " << kv.windowTokens << " layers 0x" << std::hex << kv.windowedLayers << std::dec;
  // A base view's arrangement in its slots (kv::Layout::baseKvHeads); a layout without one keeps its line.
  if (kv.hasBaseView()) canonical << " base-view " << kv.baseKvHeads << ' ' << kv.baseHeadDimension << " v1";
  // Packed base layers (kv::Layout::packedBase): other slots and pages, never read as unpacked ones.
  if (kv.packedBase) canonical << " packed-base places " << kv.basePlaces();
  // How a slot holds a page; nothing for the spans' order, so the caches
  // written before slots had another order stay valid.
  canonical << KvPageTier::slotFormatToken(kv) << '\n'
            << "gdn " << gdn.layers << ' ' << gdn.convolutionHistory << ' '
            << gdn.convolutionChannels << ' ' << gdn.recurrentGroups << ' ' << gdn.recurrentRows
            << ' ' << gdn.recurrentColumns
            // A cached state stores its recurrent layers as the codes of
            // ops::StateCodec, whatever the running format, or as that
            // format holds them (--cached-states exact), named apart from
            // 1.6.x's line for it; without GDN layers there are none.
            << (!gdn.layers        ? ""
                : gdn.cachedCodes ? " codes int8 block " + std::to_string(SPLASH_STATE_CODEC_BLOCK) + " bf16"
                                  : " exact " + std::string(ops::formatName(gdn.format)));
  // A family's state after the GDN layers' (Qwen3.8-Flash-Next's PLE history
  // and QSA pending keys, model::QwenHybridLayout::gdnStateLayout).
  if (gdn.auxiliaryBytes) canonical << " auxiliary " << gdn.auxiliaryBytes;
  canonical << '\n'
            << "draft " << draft.layers << ' ' << draft.kvHeads << ' ' << draft.headDimension << ' '
            << SPLASH_DRAFT_SLIDING_WINDOW << '\n'
            << "context " << draft.contextWidth << " q4 " << SPLASH_DRAFT_CONTEXT_GROUP << '\n';
  // Without YaRN the line is left out, so the caches written before it
  // existed stay valid. The factor takes the digits that read back as the
  // same double, so no two factors share a namespace.
  if (const model::RopeScaling &rope = identity.ropeScaling; rope.yarn())
    canonical << "rope yarn " << std::setprecision(std::numeric_limits<double>::max_digits10) << rope.factor
              << ' ' << rope.originalContextTokens << '\n';
  // So is auto's activations line: bf16 activations, asked for or a model's default, compute other pages and states.
  if (identity.activations == ops::Int8Activations::Off) canonical << "activations bf16\n";
  // 128 bits name it.
  return model::weightDigest(canonical.str()).substr(0, CacheDirectory::kNamespaceDigits);
}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage,
                                             std::string message,
                                             std::string budgetDescription,
                                             RuntimeResourceFailure failure,
                                             std::optional<protocol::StartShortfall> shortfall)
    : std::runtime_error(std::move(message)), stage_(stage), failure_(failure),
      budgetDescription_(std::move(budgetDescription)),
      shortfall_(std::move(shortfall)) {}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage,
                                             const metal::MetalBackendError &error,
                                             std::string budgetDescription)
    : RuntimeResourcesError(stage, error.what(), std::move(budgetDescription)) {
  commandFailed_ = true;
  commandOutOfMemory_ = error.outOfMemory();
}

RuntimeResources::RuntimeResources(
    PersistentCacheFiles persistentCache,
    std::unique_ptr<metal::MetalBackend> backend, std::shared_ptr<model::SsdReaders> readers,
    model::LoadedModel model, ops::ExecutionPlans operators, EngineMemoryPlan memoryPlan,
    RuntimeCacheIdentity cacheIdentity,
    std::unique_ptr<MemoryGovernor> memoryGovernor, ClaimId startClaim,
    std::unique_ptr<MemoryGovernor::Scope> startScope,
    std::unique_ptr<kv::PageStorage> kvPages,
    std::unique_ptr<model::QwenStateStorage> stateStorage,
    std::unique_ptr<KvPageTier> kvTier, std::unique_ptr<DiskSpace> diskSpace,
    std::unique_ptr<KvPool> kvPool, std::unique_ptr<engine::Cache> cache,
    AneFfnStart aneFfn, kv::Format kvFormat, std::string buildId, std::function<bool()> cancelled,
    std::unique_ptr<model::KvBlockCache> blockCache,
    std::unique_ptr<model::KvHistoryStream> historyStream, bool spillAlways,
    model::VerifyRows verifyRows)
    : persistentCache_(std::move(persistentCache)),
      backend_(std::move(backend)), readers_(std::move(readers)), model_(std::move(model)),
      operators_(std::move(operators)),
      memoryPlan_(std::move(memoryPlan)),
      cacheIdentity_(std::move(cacheIdentity)),
      memoryGovernor_(std::move(memoryGovernor)), startClaim_(startClaim), startScope_(std::move(startScope)),
      kvPages_(std::move(kvPages)),
      stateStorage_(std::move(stateStorage)), kvTier_(std::move(kvTier)),
      diskSpace_(std::move(diskSpace)), kvPool_(std::move(kvPool)),
      cache_(std::move(cache)), aneFfn_(std::move(aneFfn.split)),
      blockCache_(std::move(blockCache)), historyStream_(std::move(historyStream)),
      // The split serves from the start or once set up (finishAneFfn), until
      // the engine ends.
      releasableMemory_(model_.images.get(), model_.expertStore(),
                        ReleasableMemory::Split{[this] { return aneFfn_ && aneFfn_->release(); },
                                                [this] {
                                                  if (aneFfn_) aneFfn_->restore();
                                                }}),
      aneFfnOutcome_(aneFfn.outcome), kvFormat_(kvFormat), buildId_(std::move(buildId)),
      cancelled_(std::move(cancelled)), spillAlways_(spillAlways), verifyRows_(verifyRows) {
  if (aneFfn.outcome.kind == AneFfnOutcome::Kind::Pending) aneFfnPending_ = std::move(aneFfn);
}

void RuntimeResources::finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime) {
  if (!aneFfnPending_) throw std::logic_error("the Neural Engine split was not left to set up");
  AneFfnTiming timing;
  timing.cancelled = cancelled_;
  timing.buffers = [&runtime](const AneFfnTiming::Use &use) { runtime.withPrefillFfn(use); };
  AneFfnFinished finished =
      engine::finishAneFfn(aneFfnModel(*backend_, model_, operators_, kvFormat_, buildId_, std::move(timing)),
                           *aneFfnPending_, prefillMilliseconds, cancelled_);
  aneFfnPending_.reset();
  aneFfn_ = std::move(finished.split);
  aneFfnOutcome_ = std::move(finished.outcome);
  runtime.setAneFfn(aneFfn_.get());
}

std::unique_ptr<RuntimeResources>
RuntimeResources::create(const RuntimeResourcesConfig &config,
                         uint32_t requestedContextTokens) {
  if (config.metallibPath.empty() || config.modelRoot.empty() ||
      !kv::validFormat(config.kvFormat) || !ops::validFormat(config.stateFormat) ||
      !config.model.valid() || !config.hostMemory || !config.diskVolume ||
      config.buildId.empty() || !config.maximumImagePatches ||
      config.maximumImagePatches % 4 ||
      config.maximumImagePatches > ops::kMaximumImagePatches) {
    throw RuntimeResourcesError(
        RuntimeResourceStage::Configuration,
        "metallib path, model root, a valid model layout, KV and state format, "
        "host memory and volume probes, build id and a merge-aligned image "
        "patch limit no larger than the protocol's are required");
  }
  // A KV format the model's family does not take stops the start before
  // anything is planned of it.
  if (const std::optional<std::string> refusal = model::kvFormatRefusal(config.model, config.kvFormat))
    throw RuntimeResourcesError(RuntimeResourceStage::Configuration, *refusal);
  std::unique_ptr<metal::MetalBackend> backend;
  try {
    backend = std::make_unique<metal::MetalBackend>(config.metallibPath.string(),
                                                    config.idleReleaseSeconds);
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation,
                                error.what(), {},
                                resourceAllocationFailure(error.failure()));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation,
                                error.what());
  }

  const DeviceCapabilities &device = backend->capabilities();
  if (auto error = device.validationError()) {
    throw RuntimeResourcesError(RuntimeResourceStage::CapabilityValidation,
                                *error);
  }

  const uint64_t hostReserveBytes =
      EngineMemoryPolicy::hostAvailableReserveBytes(device.physicalMemoryBytes);
  // Startup work stops on cancellation and keeps its reserve of host memory.
  const auto throwIfCancelled = [cancelled = config.cancelled] {
    if (cancelled && cancelled())
      throw metal::MetalBackendError("startup cancelled");
  };
  const auto currentPressure = [pressure = config.memoryPressure] {
    return pressure ? pressure() : MemoryPressure::Normal;
  };
  const auto admitMetalOperation = [throwIfCancelled, currentPressure,
                                    hostMemory = config.hostMemory, hostReserveBytes] {
    throwIfCancelled();
    requireStartupHeadroom(hostMemory, hostReserveBytes, currentPressure());
  };
  backend->setOperationGuard(admitMetalOperation);
  // A synchronous command wait gives up when the process shuts down, also
  // after startup.
  backend->setWaitInterrupt(config.cancelled);
  // One disk quota serves KV pages and states. Without room for a state,
  // disk KV cannot preserve a restorable prefix, so the tier stays off, and
  // no state's write needs the staging buffer the plan would set aside. The
  // plan of a target whose KV cannot spill never depends on the disk, so
  // that every start of the model serves the same context: an explicit quota
  // that holds a state sets the staging aside, and the automatic one where
  // the plan holds the model, its parts as they load without it and the
  // requested context beside it and the Neural Engine split does not need
  // its memory (below). The disk decides only whether the tier's files open,
  // once the weights have loaded: where they do not, the tier is off and the
  // staging stays unused. The volume sizes the tier once its files are open
  // (DiskSpace); a target whose KV spills plans its stores and context
  // (ContextBounds::disk) with the room it leaves active KV, before the
  // weights load and again once the files open.
  model::CompositeStateLayout stateLayout = config.model.stateLayout;
  stateLayout.target.format = config.stateFormat;
  stateLayout.target.cachedCodes = !config.exactCachedStates;
  // A state's slot: a page for a state of no bytes, which the tier keeps as a
  // resume point beside its KV as any other.
  const uint64_t stateBytes = stateLayout.slotPayloadBytes();
  const bool automaticDisk = config.cacheDisk.automatic;
  const uint64_t cacheDiskBytes = automaticDisk ? kAutomaticCacheDiskBytes : config.cacheDisk.bytes;
  // A state's write to the disk tier stages through one buffer of a state's
  // size. It is the backend's like every other, so the governor charges it
  // beside the weights and the plan sets it aside before it sizes KV.
  uint64_t stateStagingBytes = 0;
  // The tier turns off before the engine's plan is made with it, saying why.
  std::string diskOffReason;
  const auto diskOff = [&](std::string_view reason) {
    logLine("SSD cache off: ", reason, "; no state staging is set aside.");
    diskOffReason = reason;
    stateStagingBytes = 0;
  };
  if (cacheDiskBytes >= model::SlotFile::slotBytesFor(stateBytes))
    stateStagingBytes = stateBytes;
  else if (cacheDiskBytes)
    diskOff("its quota holds no state of " + std::to_string(mebibytes(stateBytes)) + " MiB");
  // The one pool of SSD readers, which the model's streamed weights, the
  // reads of the KV the tier holds and the readings of the tier's volume
  // share. It goes after the model and the tier, which read on it.
  auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);

  // One plan (planStreamedMemory) sizes the parts of the weights that may
  // stream from the SSD, a MoE target's routed experts and a GGUF's PLE
  // table: a part set to a size or off loads as set, and the plan sizes an
  // automatic one. It rests on the weights' sizes and on the arenas, which
  // rest on the weights' formats and grow with what streams
  // (model::StreamedParts): their files give both before they load
  // (model::plannedTargetGeometry), so the weights load once, with the
  // stores the plan gives. It rests too on the SSD cache's room for active KV
  // and whether its KV file opened.
  kv::Layout kvLayout = config.model.targetKvLayout;
  kvLayout.format = config.kvFormat;
  // How the KV tier lays a block out in its slots, a file for each of its
  // components, and so the slots' size, the parts' together a block's.
  const kv::SlotFormat kvFormat(kvLayout);
  uint64_t kvSlotBytes = 0;
  for (const kv::Component part : kv::kAllComponents)
    if (kvLayout.components() & kv::componentBit(part))
      kvSlotBytes += model::SlotFile::slotBytesFor(kvFormat.payloadBytes(part));
  const uint64_t hardBudgetBytes = EngineMemoryPolicy::hardBudgetBytes(
      device.recommendedMaxWorkingSetBytes, config.maximumMemoryBytes, device.physicalMemoryBytes);
  if (config.maximumMemoryBytes > hardBudgetBytes)
    logLine("--max-memory capped: its ", gibibytes(config.maximumMemoryBytes), " exceed the most it can set on this Mac, ",
            gibibytes(hardBudgetBytes), ", Metal's recommended working set less its margin.");
  model::StreamableWeights streamable;
  // The arenas of the model by what streams of it, and those of a runtime
  // whose K/V spills, which only a block-sparse target with a spillable
  // layout may have.
  const bool kvMaySpill = config.model.capabilities.sparseKv && kvLayout.spillable();
  std::array<std::array<uint64_t, 2>, 2> arenaBytes{}, spillArenaBytes{};
  // The arenas' lanes, the start's (the default's where a start compares what
  // its lanes cost, below), and the target's geometry that plans them.
  uint32_t lanes = config.lanes;
  model::QwenTargetGeometry plannedTarget;
  // The room for active KV, which only a target whose KV may spill plans
  // with: until the tier's files open, what the volume they will take
  // leaves now, a persistent tier's root, whose caches nobody holds count as
  // the tier's, else the temporary files'; the room the open measures then
  // bounds it, so that the floors the stores were sized beside only shrink.
  uint64_t activeLimitBytes = cacheDiskBytes;
  if (kvMaySpill) {
    std::error_code ignored;
    const bool root = config.persistentCache && !config.cacheRoot.empty();
    uint64_t heldBytes = 0;
    if (root)
      for (const CacheDirectory::Idle &cache : CacheDirectory::idle(config.cacheRoot))
        heldBytes += cache.bytes;
    activeLimitBytes = volumeActiveLimitBytes(
        cacheDiskBytes,
        config.diskVolume(root ? config.cacheRoot : std::filesystem::temp_directory_path(ignored)), heldBytes);
  }
  bool kvFileOpen = true;
  // The expert store's chunks above its floor, which it starts without and
  // the ledger grows into: the engine's plan holds them all the same
  // (ModelMemoryFootprint::hostHeldBackBytes).
  uint64_t hostHeldBackBytes = 0;
  // The pages of a prefill group's rows (model::kPrefillGroupChunks chunks).
  constexpr uint32_t groupPages =
      model::kPrefillGroupChunks * model::ExecutionLimits::prefillTokenBudget / kv::kPageTokens;
  // The plan with the parts set as `experts` and `table`, `stagingBytes` set
  // aside for the disk tier's state staging and `aneFfnBytes` for the
  // prefill FFN's Neural Engine split.
  const auto streamedPlan = [&](const StreamedSetting &experts, const StreamedSetting &table,
                                uint64_t stagingBytes, uint64_t aneFfnBytes) {
    return planStreamedMemory(
        {.hardBudgetBytes = hardBudgetBytes,
         .fixedBytes = streamable.loadedBytes + model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes +
                       stagingBytes + aneFfnBytes,
         .arenaBytes = arenaBytes,
         .spillArenaBytes = spillArenaBytes,
         .laneStateBytes = stateLayout.laneBytes(),
         .kvLayout = kvLayout,
         .windowTokens = config.model.capabilities.maximumContextTokens,
         .requestedContextTokens = requestedContextTokens,
         .relaunchContextTokens = config.relaunchContext,
         .experts = {streamable.expertBytes, streamable.expertMinimumBytes, experts},
         .table = {streamable.tableBytes, streamable.tableMinimumBytes, table},
         .tableShareBytes = streamable.tableShareBytes,
         .hotCacheBytes = config.sparseKvMemory,
         .sparseKv = config.model.capabilities.sparseKv,
         .tierWritable = stagingBytes && kvFileOpen,
         .kvSlotBytes = kvSlotBytes,
         .stateSlotBytes = model::SlotFile::slotBytesFor(stateBytes),
         .activeLimitBytes = activeLimitBytes,
         .cachedStateBytes = stateLayout.cachedBytes(),
         .groupPages = groupPages,
         .lanes = lanes});
  };
  // The plan of the parts as configured, which sizes their stores.
  const auto sizingPlan = [&](uint64_t stagingBytes) {
    return streamedPlan(config.expertMemory, config.pleMemory, stagingBytes, 0);
  };
  // The sizing plan with the staging the tier keeps. The automatic tier gives
  // it up where the plan cannot hold the model beside it, and, unless the
  // plan spills, which the tier makes possible, where the staging would
  // stream a part that loads whole without it: a tier that only caches costs
  // the weights nothing, as it costs the context nothing (below).
  const auto storesPlan = [&] {
    StreamedMemoryResult planned = sizingPlan(stateStagingBytes);
    if (!stateStagingBytes || !automaticDisk || (planned.plan && planned.plan->spill.enabled))
      return planned;
    StreamedMemoryResult without = sizingPlan(0);
    if (!without.plan)
      return planned;
    std::string reason;
    if (!planned.plan && planned.requiredBytes)
      reason = "the memory budget has no room for its " + std::to_string(mebibytes(stateBytes)) +
               " MiB of state staging beside the model";
    else if (planned.plan)
      if (const std::string_view part = streamedOnlyIn(*planned.plan, *without.plan); !part.empty())
        reason = "its " + std::to_string(mebibytes(stateBytes)) + " MiB of state staging would stream the " +
                 std::string(part);
    if (reason.empty())
      return planned;
    diskOff(reason);
    return without;
  };
  // One plan owner is used both before allocation and during encoding. The
  // engine lends it to model execution without inspecting its plans.
  ops::ExecutionPlans operators(device, config.int8Activations.value_or(config.model.activations()));
  // The arenas by what streams of the model, from the geometry its target's
  // files give: whatever streams, its projections are those of its formats.
  const bool sharded = model::ModelMemoryPlan::plannedWithShardedSelection(requestedContextTokens);
  const auto planArenas = [&](const model::QwenTargetGeometry &target) {
    try {
      const auto arenas = [&](model::StreamedParts parts) {
        const model::ModelMemoryPlan streamed = model::plannedRuntimeMemory(
            config.model, target, operators, config.kvFormat, config.stateFormat, parts, lanes, sharded);
        return streamed.sharedPrefillPlannedAllocatedBytes + streamed.sharedDecodePlannedAllocatedBytes;
      };
      for (const bool table : {false, true}) {
        const uint64_t tableRowBytes = table ? streamable.tableRowBytes : 0;
        for (const bool experts : {false, true}) {
          model::StreamedParts parts{.experts = experts && streamable.expertBytes, .tableRowBytes = tableRowBytes};
          arenaBytes[experts][table] = arenas(parts);
          parts.kv = true;
          if (kvMaySpill) spillArenaBytes[experts][table] = arenas(parts);
        }
      }
    } catch (const std::exception &error) {
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning,
          std::string("model allocated-size plan is invalid: ") + error.what());
    }
  };
  // The stores the plan gives the parts: the routed experts' store at its
  // cap, which starts at its floor.
  const auto storesOf = [&](const StreamedMemoryPlan &plan) {
    return model::ModelLoadOptions{.streamedTableBytes = plan.tableBytes,
                                   .tableFileCache = config.pleFileCache,
                                   .expertMemoryBytes = plan.expertBytes,
                                   .expertFileCache = config.expertFileCache,
                                   .expertFloorBytes = plan.expertFloorBytes,
                                   .expertFloorShare = plan.expertFloorShare,
                                   .readers = readers,
                                   .weights = config.weights,
                                   .mtpDepth = config.mtpDepth,
                                   .mtpBfloat16 = config.mtpBfloat16,
                                   .mtpKeepList = config.mtpKeepList, .outputKeepList = config.outputKeepList,
                                   .organs = config.organs, .observedOrgans = config.observedOrgans};
  };
  model::ModelLoadOptions loadOptions;
  // The room the stores' plan leaves cached states beside the K/V.
  uint64_t cachedStatesBytes = 0;
  try {
    // A table set off is among the images that load: its streaming is never
    // planned.
    streamable = model::streamableWeights(config.modelRoot, config.model,
                                          {.streamExperts = true,
                                           .streamTable = config.pleMemory.mode != StreamedSetting::Mode::Off,
                                           .weights = config.weights});
    if (!streamable.tableRefusal.empty()) {
      if (config.pleMemory.mode == StreamedSetting::Mode::Size)
        throw RuntimeResourcesError(RuntimeResourceStage::Configuration,
                                    "--ple-memory cannot stream the PLE table: " + streamable.tableRefusal);
      logLine("The PLE table loads with the weights: ", streamable.tableRefusal, " (--ple-memory auto).");
    }
    reportIgnoredSetting("--ple-memory", config.pleMemory, streamable.tableBytes, config.model.name, "PLE table",
                         "loads with the weights");
    reportIgnoredSetting("--expert-memory", config.expertMemory, streamable.expertBytes, config.model.name,
                         "routed experts", "load with their layers");
    // A table that may stream streams through its smallest row cache while
    // the target's files give its geometry.
    plannedTarget = model::plannedTargetGeometry(*backend, config.modelRoot, config.model,
                                                 streamable.tableBytes ? streamable.tableMinimumBytes : 0, readers,
                                                 config.weights);
    planArenas(plannedTarget);
    // Refuse a model that cannot fit before loading its weights: beside them
    // the plan needs at least their arenas, the runtime reserves, one lane's
    // state, the KV runway, the streamed stores at their smallest or at the
    // size --expert-memory or --ple-memory sets, the floors of KV on the SSD
    // cache and any SSD cache state staging.
    const StreamedMemoryResult planned = storesPlan();
    if (!planned.plan)
      throw planRefusal(planned, config.maximumMemoryBytes, hardBudgetBytes, streamable, config.model, lanes);
    loadOptions = storesOf(*planned.plan);
    cachedStatesBytes = planned.plan->cachedStatesBytes;
    // Fail before loading the model when the machine has no headroom at
    // all; the guard installed above keeps checking as residency grows.
    admitMetalOperation();
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), {},
                                resourceAllocationFailure(error.failure()));
  } catch (const model::WeightStoreError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, weightRefusal(config.model, error));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what());
  }

  model::LoadedModel loaded;
  // The runtime's lane state and arenas as the model loaded, with its K/V in
  // memory and where it spills.
  model::ModelMemoryPlan modelMemoryPlan, spillModelMemoryPlan;
  const auto planRuntime = [&] {
    modelMemoryPlan = model::plannedRuntimeMemory(loaded, operators, config.kvFormat, config.stateFormat,
                                                  model::StreamedParts::loaded(loaded), lanes, sharded);
    if (kvMaySpill)
      spillModelMemoryPlan = model::plannedRuntimeMemory(loaded, operators, config.kvFormat, config.stateFormat,
                                                         model::StreamedParts::loaded(loaded, true), lanes, sharded);
  };
  // Loads the model as loadOptions says, `again` where a store the plan sized
  // is laid out again (below), and plans its runtime memory as it loaded.
  const auto load = [&](bool again) {
    try {
      const auto started = AwakeClock::now();
      // The images of the last load go before the next allocates its own,
      // and the backend's peaks start again: the memory audit holds the load
      // that serves to its plan.
      loaded = {};
      backend->restartPeaks();
      loaded = model::loadModel(*backend, config.modelRoot, config.model, loadOptions);
      requireLoadedModel(loaded);
      const std::chrono::duration<double> loading = AwakeClock::now() - started;
      logLine("Weights loaded ", again ? "again " : "", "in ", std::fixed, std::setprecision(2), loading.count(),
              " s.");
    } catch (const metal::MetalAllocationError &error) {
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                  error.what(), {},
                                  resourceAllocationFailure(error.failure()));
    } catch (const metal::MetalBackendError &error) {
      // A command of the load, the expert store's fill.
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error);
    } catch (const model::WeightStoreError &error) {
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, weightRefusal(config.model, error));
    } catch (const std::exception &error) {
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                  error.what());
    }
    try {
      planRuntime();
    } catch (const std::exception &error) {
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning,
          std::string("model allocated-size plan is invalid: ") + error.what());
    }
    // The stores were sized beside the arenas the model's files planned
    // (planArenas), and the engine's plan holds those of the model as it
    // loaded: one quantity from two sources, which a start requires equal,
    // for the K/V in memory and where it spills, rather than serve stores
    // sized for another model's arenas.
    const auto requirePlanned = [&](uint64_t planned, const model::ModelMemoryPlan &as, const char *runtime) {
      const uint64_t loadedBytes = as.sharedPrefillPlannedAllocatedBytes + as.sharedDecodePlannedAllocatedBytes;
      if (planned != loadedBytes)
        throw RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                                    std::string("the arenas of ") + runtime + " that the model's files planned, " +
                                        std::to_string(planned) + " bytes, are not those of the model as it loaded, " +
                                        std::to_string(loadedBytes) + " bytes");
    };
    const bool expertsStream = loaded.expertStore() != nullptr, tableStreams = loaded.streamedTable() != nullptr;
    requirePlanned(arenaBytes[expertsStream][tableStreams], modelMemoryPlan, "a runtime whose K/V is in memory");
    if (kvMaySpill)
      requirePlanned(spillArenaBytes[expertsStream][tableStreams], spillModelMemoryPlan,
                     "a runtime whose K/V spills");
  };
  load(false);

  // The engine's memory plan, with `stagingBytes` set aside for the disk
  // tier's state staging and `aneFfnBytes` for the prefill FFN's Neural Engine
  // split, each part as it loaded, whole or through its store, and the spill
  // plan beside them, with the arenas of a runtime whose K/V spills where it
  // spills. Floors that the spill plan refuses refuse it with the engine
  // plan's breakdown.
  const uint32_t asked = config.relaunchContext ? config.relaunchContext : requestedContextTokens;
  // The CPU's share of the prefill (--cpu-prefill) of the model as it loaded, and what it holds.
  const auto cpuPrefillOf = [&]() -> std::pair<double, uint64_t> {
    std::vector<const ops::Projection *> layers;
    if (const auto *gemma = std::get_if<model::Gemma4Weights>(&loaded.target))
      for (const model::Gemma4LayerWeights &layer : gemma->layers) layers.push_back(&layer.mixer.inputProjection);
    const double share = ops::CpuPrefill::shareFor(config.cpuPrefillShare, layers, device);
    return {share, ops::CpuPrefill::plannedBytes(layers, share)};
  };
  // Whether the Neural Engine shares its long prompts' attention (--ane-attention).
  const auto sharesAttention = [&] {
    return ops::AneAttention::enabled(config.aneAttention, loaded.targetKvLayout(config.kvFormat), device);
  };
  const auto planWith = [&](uint64_t stagingBytes, uint64_t aneFfnBytes) -> EngineMemoryPlanResult {
    const uint64_t cpuPrefillBytes = cpuPrefillOf().second;
    const uint64_t aneAttentionBytes = sharesAttention() ? ops::AneAttention::plannedBytes() : 0;
    // The routed experts' store counts at its cap, as it loaded, and the PLE
    // row cache at the share the limit gives it: the context and the KV the
    // plan holds beside them never rest on what the store gives back, which
    // only adds room.
    const auto asLoaded = [](uint64_t storeBytes) {
      return storeBytes ? StreamedSetting{StreamedSetting::Mode::Loaded, storeBytes}
                        : StreamedSetting{StreamedSetting::Mode::Off, 0};
    };
    const StreamedMemoryResult streamed = streamedPlan(
        asLoaded(loadOptions.expertMemoryBytes), asLoaded(loadOptions.streamedTableBytes),
        stagingBytes, aneFfnBytes + cpuPrefillBytes + aneAttentionBytes);
    ModelMemoryFootprint footprint{
        loaded.targetActualAllocatedBytes(),
        loaded.draft.actualAllocatedBytes,
        loaded.vision.actualAllocatedBytes,
        streamed.plan && streamed.plan->spill.enabled ? spillModelMemoryPlan : modelMemoryPlan,
        stagingBytes,
        aneFfnBytes,
        loaded.streamedTable() ? loaded.streamedTable()->committedBytes() : 0,
        hostHeldBackBytes,
        cachedStatesBytes,
        stateBytes,
        cpuPrefillBytes,
        aneAttentionBytes,
    };
    // A lane's prefill command writes a group of chunks where the routed
    // experts stream (model::RuntimeGeometry::prefillChunks). The plan holds
    // at most --max-context (ContextBounds::asked), not a relaunch's context:
    // the default lanes' plan a relaunch compares with is a first start's.
    const uint32_t commandPages = loadOptions.expertMemoryBytes ? groupPages : 0;
    ModelMemoryProfile modelProfile{
        loaded.name(), loaded.maximumContextTokens(), loaded.targetKvLayout(config.kvFormat), footprint,
        config.stateFormat, streamed.plan ? streamed.plan->spill : KvSpillPlan{}, commandPages, requestedContextTokens};
    EngineMemoryPlanResult result = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
    while (result.plan && modelProfile.footprint.runtime.holdShardedSelection(asked, result.plan->maximumContextTokens()))
      result = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
    if (streamed.plan || !result.plan)
      return result;
    BudgetValidationStatus &status = result.status;
    status.valid = false;
    status.code = BudgetErrorCode::KvPoolDoesNotFit;
    status.message = streamed.error;
    if (streamed.requiredBytes) {
      status.breakdown.minimumRequiredBytes = streamed.requiredBytes;
      status.breakdown.deficitBytes = streamed.requiredBytes - status.breakdown.hardBudgetBytes;
    }
    return {std::nullopt, std::move(status)};
  };
  // The plan with the staging the tier keeps.
  const auto planMemory = [&](uint64_t aneFfnBytes) { return planWith(stateStagingBytes, aneFfnBytes); };

  // The model's side of the split (startAneFfn).
  AneFfnModel splitModel;
  // Readies the model as it loaded: the expert store's bytes above the floor
  // it starts at are held back, as the engine's plan charges the store at its
  // cap and the weights' allocations count its floor alone; the PLE row cache
  // takes all of its host memory now, before the checks of the host that the
  // start and the expert store's growth make, which see it whole from here
  // on rather than as rows fill it; and the split's side is that model's.
  const auto ready = [&] {
    if (const model::ExpertStore *store = loaded.expertStore()) {
      const model::ExpertStoreStats stats = store->stats();
      hostHeldBackBytes = stats.capBytes - stats.liveBytes;
    }
    if (model::SparseRowStore *table = loaded.streamedTable())
      table->commit();
    splitModel = aneFfnModel(*backend, loaded, operators, config.kvFormat, config.buildId, {config.cancelled, {}},
                             config.aneFfn.wholeRows != 0, config.aneFfn.wholeFp16);
  };

  ready();
  reportVerifyRows(config.verifyRows, loaded.expertStore() != nullptr);

  // The automatic tier keeps its staging only where the plan holds the model
  // and the requested context beside it, the parts as they load, or where
  // turning it off would not help: a spilling plan's context is the tier's
  // (its spilled KV and SSD quota), so without the tier it holds less. The
  // split wins over it: where the plan refuses the split beside the staging
  // but not without it, the tier turns off before the split is decided. A
  // relaunch decides it as its first engine did, so that it keeps the
  // staging that engine kept; only its split leaves that engine's context
  // (below).
  if (stateStagingBytes && automaticDisk) {
    const auto withoutStaging = [&](uint64_t aneFfnBytes) { return planWith(0, aneFfnBytes); };
    const auto holdsContext = [&](const EngineMemoryPlanResult &result) {
      return result.plan && result.plan->maximumContextTokens() >= std::max<uint32_t>(1, requestedContextTokens);
    };
    const EngineMemoryPlanResult planResult = planMemory(0);
    if (!planResult.plan)
      diskOff("the memory plan cannot hold the model beside its state staging");
    else if (!holdsContext(planResult) &&
             (!planResult.plan->breakdown().kvSpill.enabled || holdsContext(withoutStaging(0))))
      diskOff(requestedContextTokens
                  ? "the memory plan cannot hold a " + std::to_string(requestedContextTokens) +
                        "-token context beside its state staging"
                  : std::string("the memory plan cannot hold the model beside its state staging"));
    else if (aneFfnRefused(splitModel, config.aneFfn, requestedContextTokens, planMemory) &&
             !aneFfnRefused(splitModel, config.aneFfn, requestedContextTokens, withoutStaging))
      diskOff(requestedContextTokens
                  ? "the memory plan cannot hold the Neural Engine FFN split and a " +
                        std::to_string(requestedContextTokens) +
                        "-token context beside its state staging"
                  : std::string("the memory plan cannot hold the Neural Engine FFN split and any "
                                "context beside its state staging"));
  }

  // The engine's plan with the staging the tier keeps; one that cannot hold
  // the model stops the start with its breakdown, before the tier's files
  // open, and one the budget cannot hold with what its floors require.
  const auto requirePlan = [&] {
    EngineMemoryPlanResult planResult = planMemory(0);
    if (!planResult.plan) {
      const EngineMemoryBreakdown &breakdown = planResult.status.breakdown;
      if (planResult.status.code != BudgetErrorCode::KvPoolDoesNotFit)
        throw RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                                    planResult.status.message,
                                    planResult.status.describe());
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning, planResult.status.message,
          planResult.status.describe(), RuntimeResourceFailure::EngineCapacity,
          protocol::StartShortfall{
              .bound = memoryBound(breakdown.configuredMemoryLimitBytes, breakdown.hardBudgetBytes),
              .requiredBytes = breakdown.minimumRequiredBytes,
              .budgetBytes = breakdown.hardBudgetBytes});
    }
    return std::move(*planResult.plan);
  };
  EngineMemoryPlan memoryPlan = requirePlan();

  RuntimeCacheIdentity cacheIdentity;
  const model::CompositeStateLayout states = loaded.stateLayout(config.stateFormat, !config.exactCachedStates);
  try {
    cacheIdentity = makeRuntimeCacheIdentity(loaded.cacheFingerprintSha256, loaded.targetManifestFingerprint(),
                                             config.buildId, loaded.targetKvLayout(config.kvFormat),
                                             loaded.descriptor.ropeScaling);
    cacheIdentity.cachedStates = !states.target.layers ? "none" : states.target.cachedCodes ? "int8" : "exact";
    cacheIdentity.activations = operators.linear().int8Activations();
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error.what(), memoryPlan.breakdown().describe());
  }

  try {
    // The tier's files open now, where the disk takes them (openDiskTier):
    // the plan set the staging aside without asking it, and where they do
    // not open the staging stays unused. A plan that spills takes the room
    // the tier's volume leaves active KV, and spills only where its KV file
    // opened: its floors can only shrink. A relaunch whose plan spills opens
    // them whatever room the volume has, as the first engine's context it
    // keeps may rest on them.
    const std::string cacheNamespace = persistentCacheNamespace(cacheIdentity, states);
    // The KV files' slots hold a block's parts as the tier lays them out,
    // checksummed by segment when persistent, and the writes of every file
    // hold back while a step waits for reads.
    std::vector<KvFile> kvFiles;
    for (const kv::Component part : kv::kAllComponents)
      if (kvLayout.components() & kv::componentBit(part))
        kvFiles.push_back({model::SlotFile::slotBytesFor(kvFormat.payloadBytes(part)),
                           {.segments = kvFormat.segments(part), .deferWrites = readers->criticalBusyProbe()}});
    const model::SlotFile::Options stateFileOptions{.deferWrites = readers->criticalBusyProbe()};
    DiskTier disk = openDiskTier(config, cacheNamespace, stateStagingBytes ? cacheDiskBytes : 0, kvFiles,
                                 kvSlotLabelBytes(kvFiles.size() > 1), stateBytes,
                                 stateFileOptions, config.relaunchContext && memoryPlan.breakdown().kvSpill.enabled,
                                 readers);
    if (memoryPlan.breakdown().kvSpill.enabled) {
      kvFileOpen = !disk.kv.empty();
      if (disk.budget)
        activeLimitBytes = std::min(activeLimitBytes, disk.budget->activeLimitBytes());
      memoryPlan = requirePlan();
    }
    // Whether the run spills is settled now, after the stores were sized: an
    // automatic expert store laid out beside a spill the plan no longer
    // makes (the tier turned off or its KV file did not open) loads again
    // with the floor the plan's spill gives (expertFloorShare) where that
    // floor is another (keepsFloor). The plan holds the store at its cap
    // whatever its floor, and is made again with it. The stores are final
    // now, and the start reports them.
    const double servedShare = expertFloorShare(memoryPlan.breakdown().kvSpill.enabled);
    if (!keepsFloor(loadOptions, servedShare, streamable)) {
      loadOptions.expertFloorShare = servedShare;
      load(true);
      ready();
      memoryPlan = requirePlan();
    }
    reportStreamedStores(loaded, streamable, config.expertMemory, config.pleMemory, loadOptions.expertFloorShare);

    // The governor holds the complete Metal footprint to the hard budget. The
    // plan budgets pipelines and driver allocations inside the pipeline and
    // allocator reserves, so memory outside the backend's buffers is charged
    // only beyond them, and elastic state and KV never grow into them. The
    // split only moves bytes from KV to fixed runtime memory, so the governor
    // is the same with it or without.
    auto memoryGovernor = std::make_unique<MemoryGovernor>(*backend, memoryPlan.breakdown(), config.hostMemory);
    if (config.memoryPressure)
      memoryGovernor->setPressure(config.memoryPressure());
    // What the start allocates, the KV runway, the arenas and the warmup, is
    // the start's one Floor claim until serving begins (beginServing): like
    // loading, it needs only the reserve macOS keeps short of critical
    // pressure, which every Metal operation checks. The host's margin and
    // macOS's warning hold back only what serving adds.
    const ClaimId startClaim = memoryGovernor->ledger().open({.cls = ClaimClass::Floor});
    auto startScope = std::make_unique<MemoryGovernor::Scope>(*memoryGovernor, startClaim);
    if (const model::RopeScaling &rope = config.model.ropeScaling; rope.yarn())
      logLine("YaRN is on: the target's RoPE is scaled by ", rope.factor, " for ",
              config.model.capabilities.maximumContextTokens, " tokens of context, past the native window of ",
              rope.originalContextTokens, ". Static YaRN changes answers at every length, so pass a --max-context "
              "above ", rope.originalContextTokens, " only when a request needs it.");
    // The split leaves the context asked for, else a relaunch's.
    const RequestedContext splitContext =
        requestedContextTokens ? RequestedContext{.tokens = requestedContextTokens}
                               : RequestedContext{.tokens = config.relaunchContext,
                                                  .relaunch = config.relaunchContext != 0};
    AneFfnStart aneFfn = startAneFfn(splitModel, config.aneFfn, splitContext, planMemory, config.cancelled);
    if (aneFfn.plan)
      memoryPlan = std::move(*aneFfn.plan);
    // What this start serves (Bootstrap): a relaunch's or the asked
    // context where the plan holds it, else the automatic context.
    const uint32_t served = asked ? std::min(asked, memoryPlan.maximumContextTokens()) : aneFfn.outcome.context;
    // What lanes past the default's cost against a start of the default's
    // lanes with the same staging and split: the stores the parts stream
    // through where those differ, else the context this start serves and the
    // one a first start of four would, capped by --max-context.
    if (lanes > model::ExecutionLimits::defaultLanes) {
      const uint64_t staging = memoryPlan.breakdown().stateStagingBytes;
      // The split the context served rests on: the one that runs where a
      // context is asked for, else the automatic context's.
      const uint64_t split =
          requestedContextTokens ? memoryPlan.breakdown().aneFfnBytes : aneFfn.outcome.contextSplitBytes;
      const auto planLanes = [&](uint32_t count) {
        lanes = count;
        planArenas(plannedTarget);
        planRuntime();
        return std::pair(sizingPlan(staging).plan, planWith(staging, split).plan);
      };
      const auto [fewerStores, fewer] = planLanes(model::ExecutionLimits::defaultLanes);
      const std::optional<StreamedMemoryPlan> stores = planLanes(config.lanes).first;
      const auto storeCosts = [&](const char *part, uint64_t StreamedMemoryPlan::*bytes) {
        const uint64_t these = (*stores).*bytes, fewerBytes = (*fewerStores).*bytes;
        if (these != fewerBytes)
          logLine("A concurrency limit of ", config.lanes, " (--max-concurrent-requests) streams the ", part, " through ",
                  gibibytes(these), "; ", model::ExecutionLimits::defaultLanes, " would ",
                  fewerBytes ? "stream it through " + gibibytes(fewerBytes) : std::string("load it whole"), ".");
        return these != fewerBytes;
      };
      const bool expertsCost = stores && fewerStores && storeCosts("routed experts", &StreamedMemoryPlan::expertBytes);
      const bool tableCosts = stores && fewerStores && storeCosts("PLE table", &StreamedMemoryPlan::tableBytes);
      if (!expertsCost && !tableCosts && fewer)
        if (const uint32_t more = memoryPlan.compareDefaultLanes(*fewer, served))
          logLine("A concurrency limit of ", config.lanes, " (--max-concurrent-requests) leaves ", served,
                  " tokens of context; ", model::ExecutionLimits::defaultLanes, " would leave ", more, ".");
    }
    memoryPlan.noteConcurrentRequests(served);
    reportConcurrentRequests(memoryPlan.breakdown(), served, loaded.expertStore(), states);
    const EngineMemoryBreakdown &budget = memoryPlan.breakdown();
    const KvSpillPlan &spill = budget.kvSpill;
    const std::string spillOff = spillOffReason(config.model, kvLayout, spill, stateStagingBytes && kvFileOpen);
    reportSpill(config.model, budget, spillOff, activeLimitBytes);
    if (!spill.enabled) {
      if (config.kvSpillAlways)
        logLine("--kv-spill always ignored: ", config.model.name, " keeps its KV in memory, ", spillOff, ".");
      if (config.sparseKvMemory)
        logLine("--sparse-kv-memory ignored: ", config.model.name, " keeps its KV in memory, ", spillOff, ".");
    }

    // Page ids for every extent the hard budget could hold, of the smallest
    // pages the pool takes: Index pages where spilled pages hold only their
    // index. The governor, never the id range, limits the pool.
    const uint64_t idExtentBytes =
        spill.enabled ? uint64_t{budget.kvExtentPages} * budget.kvIndexPageBytes : budget.kvExtentBytes;
    const uint64_t poolExtents = std::min<uint64_t>(
        (budget.hardBudgetBytes + idExtentBytes - 1) / idExtentBytes,
        std::numeric_limits<uint32_t>::max() / budget.kvExtentPages);
    auto kvPages = std::make_unique<kv::PageStorage>(
        *backend, memoryGovernor->allocationAdmission(), kvLayout,
        static_cast<uint32_t>(poolExtents * budget.kvExtentPages), budget.kvExtentPages);
    auto kvPool = std::make_unique<KvPool>(
        *kvPages,
        model::ExecutionLimits::runwayPages(budget.kvExtentPages, budget.maximumBatchWidth, kvLayout.blockPages()));
    auto stateStorage = std::make_unique<model::QwenStateStorage>(
        *backend, memoryGovernor->allocationAdmission(),
        loaded.stateLayout(config.stateFormat, !config.exactCachedStates), disk.states);
    std::unique_ptr<KvPageTier> kvTier;
    if (!disk.kv.empty())
      kvTier = std::make_unique<KvPageTier>(*kvPages, kvFormat, disk.kv, readers);
    std::optional<CacheSpillPolicy> spillPolicy;
    if (spill.enabled)
      spillPolicy = CacheSpillPolicy{
          .densePages = spill.densePages, .windowPages = spill.windowPages, .always = config.kvSpillAlways};
    // A windowed layout's cache counts its states' tails, and its blocks
    // hold window units.
    std::optional<CacheWindowPolicy> windowPolicy;
    if (kvLayout.windowedLayers)
      windowPolicy = CacheWindowPolicy{.windowPages = kvLayout.windowPages(), .unitPages = kvLayout.windowUnitPages()};
    auto cache = std::make_unique<engine::Cache>(*kvPool, kvTier.get(), disk.budget, spillPolicy, windowPolicy);
    cache->sparseHistory(config.cacheHistorySpacingTokens);
    cache->liveConversations(config.lanes);
    if (DiskSpace *space = disk.space.get())
      cache->setDiskMeasure([space] { space->measure(); }, [space] { return space->fullReportWaits(); });
    if (!disk.budget && cacheDiskBytes)
      cache->setDiskOff(disk.offReason.empty() ? diskOffReason : disk.offReason);
    // A target that can spill holds one empty Index extent from the start
    // (the plan's indexRunwayBytes, one extent): a lane's first conversion
    // lands its pages there at the memory wall, where no allocation is
    // granted. It stays through an idle release of the weights, and no claim
    // takes it, under critical pressure either (TakeRights::Reserves).
    if (spill.enabled)
      if (const metal::AllocationResult runway = kvPool->fillRunway(kv::PageForm::Index); !runway)
        throw metal::MetalAllocationError("the KV pool's Index runway was refused", runway.failure);
    // The ledger's accounts of the KV pages and the lane states, which it
    // reads from their storage. The engine registers the cache and its own
    // victims as it is built, and the model's pools follow
    // (ServingRuntime::start).
    MemoryLedger &ledger = memoryGovernor->ledger();
    ledger.addAccount("kv", [pages = kvPages.get()] { return pages->actualAllocatedBytes(); });
    ledger.addAccount("states", [states = stateStorage.get()] { return states->actualAllocatedBytes(); });
    // A target whose KV spills reads it back through one hot block cache and
    // one history stream, which take KV memory from the governor.
    std::unique_ptr<model::KvBlockCache> blockCache;
    std::unique_ptr<model::KvHistoryStream> historyStream;
    if (spill.enabled) {
      blockCache = std::make_unique<model::KvBlockCache>(
          *backend, memoryGovernor->allocationAdmission(), kvLayout, budget.kvExtentPages,
          model::KvBlockCacheOptions{.shape = *config.model.capabilities.sparseKv,
                                     .targetBytes = spill.hotTargetBytes,
                                     .readers = readers,
                                     .format = kvFormat,
                                     .lanes = budget.maximumBatchWidth});
      historyStream = std::make_unique<model::KvHistoryStream>(
          *backend, memoryGovernor->allocationAdmission(), kvLayout, budget.kvExtentPages, readers, kvFormat,
          spill.stagingBuffers);
    }

    if (stateStorage->actualAllocatedBytes() != 0) {
      throw std::runtime_error("lane state was allocated eagerly");
    }
    metal::MetalMemoryStats memory = backend->memoryStats();
    if (!backend->healthy()) {
      throw std::runtime_error(
          "Metal backend became unhealthy during resource allocation: " +
          backend->unhealthyReason());
    }
    if (memory.allocatedBytes > budget.hardBudgetBytes ||
        memory.deviceCurrentAllocatedBytes > budget.hardBudgetBytes) {
      throw std::runtime_error(
          "base Metal allocation exceeds immutable hard budget");
    }

    const double cpuPrefillShare = cpuPrefillOf().first;
    const bool aneAttention = sharesAttention();
    auto result = std::unique_ptr<RuntimeResources>(new RuntimeResources(
        std::move(disk.persistent), std::move(backend), std::move(readers), std::move(loaded),
        std::move(operators), std::move(memoryPlan), std::move(cacheIdentity),
        std::move(memoryGovernor), startClaim, std::move(startScope), std::move(kvPages), std::move(stateStorage),
        std::move(kvTier), std::move(disk.space), std::move(kvPool), std::move(cache),
        std::move(aneFfn), config.kvFormat, config.buildId, config.cancelled, std::move(blockCache),
        std::move(historyStream), config.kvSpillAlways, config.verifyRows));
    result->cpuPrefillShare_ = cpuPrefillShare;
    result->aneAttention_ = aneAttention;
    result->adoptPersistentCache();
    return result;
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation,
                                error.what(),
                                memoryPlan.breakdown().describe(),
                                resourceAllocationFailure(error.failure()));
  } catch (const metal::MetalBackendError &error) {
    // A command before any warmup: the Neural Engine split's setup and
    // calibration.
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation, error,
                                memoryPlan.breakdown().describe());
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation,
                                error.what(),
                                memoryPlan.breakdown().describe());
  }
}

RuntimeResources::~RuntimeResources() {
  stopProbation();
  if (persistentCache_.directory) {
    for (const auto &file : persistentCache_.kv)
      file->seal();
    persistentCache_.states->seal();
  }
}

void RuntimeResources::adoptPersistentCache() {
  if (!persistentCache_.directory)
    return;
  CacheDirectory &directory = *persistentCache_.directory;
  if (!directory.coldReason().empty())
    logLine("Persistent cache emptied: ", directory.coldReason(), ".");
  std::vector<PersistedKv> blocks;
  for (size_t index = 0; index < persistentCache_.kv.size(); ++index) {
    const kv::Component part = kv::kAllComponents[index];
    for (const model::SlotRecord &record : persistentCache_.kv[index]->records())
      blocks.push_back({record.label,
                        [this, record, part](std::shared_ptr<KvDiskSlot> into) {
                          return kvTier_->adopt(record, part, std::move(into));
                        },
                        part});
  }
  // The restore points the state file's records describe, those past the
  // end of a file cut short included, as it opened: finishAdoption() lets
  // go of its records.
  const std::optional<model::SlotFile::CutShort> &statesCut = persistentCache_.states->cutShort();
  const size_t points = persistentCache_.states->records().size() + (statesCut ? statesCut->cut : 0);
  std::vector<PersistedState> states;
  for (const model::SlotRecord &record : persistentCache_.states->records())
    states.push_back({record.label, [this, record](uint32_t tokens) {
                        return stateStorage_->adopt(record, tokens);
                      }});
  const CacheAdoption adoption = cache_->adopt(std::move(blocks), std::move(states));
  for (const auto &file : persistentCache_.kv)
    file->finishAdoption();
  persistentCache_.states->finishAdoption();
  logLine("Persistent cache ", directory.path().string(), ": took back ", adoption.states,
          " restore points over ", adoption.blocks, " KV blocks (", adoption.bytes / kMiB,
          " MiB); left ", adoption.dropped, " copies behind.",
          directory.uncleanExit() ? " The last process did not stop cleanly." : "");
  // A file cut short, one line each: what was wrong, and what the start
  // took back of the restore points the state file's records describe.
  std::vector<const model::SlotFile *> files{persistentCache_.states.get()};
  for (const auto &file : persistentCache_.kv)
    files.push_back(file.get());
  for (const model::SlotFile *file : files)
    if (const std::optional<model::SlotFile::CutShort> &cut = file->cutShort())
      logLine("Persistent cache file ", cut->path, " is cut short: it ends at ", cut->fileBytes / kMiB,
              " MiB, and its records reach ", cut->reachBytes / kMiB, " MiB; ", cut->cut, " of its ", cut->records,
              " copies lay past its end and were left behind. The start took back ", adoption.states, " of the ",
              points, " restore points the records describe; requests recompute what the others held.");
}

void RuntimeResources::beginServing() {
  startScope_.reset();
  memoryGovernor_->ledger().close(startClaim_);
  CacheDirectory *directory = persistentCache_.directory.get();
  if (!directory)
    return;
  try {
    directory->beginServing();
  } catch (const std::exception &error) {
    logLine("Persistent cache cannot mark this process serving (", error.what(),
            "); the next start will not know how it ended.");
    return;
  }
  probation_ = std::thread([this, directory] {
    std::unique_lock lock(probationMutex_);
    if (probationWake_.wait_until(lock, AwakeClock::now() + kProbation,
                                  [this] { return probationStopped_; }))
      return;
    try {
      directory->endProbation();
    } catch (const std::exception &error) {
      logLine("Persistent cache probation did not end (", error.what(), ").");
    }
  });
}

void RuntimeResources::engineFailed() noexcept {
  CacheDirectory *directory = persistentCache_.directory.get();
  if (!directory)
    return;
  // A probation that has not ended yet ends failed.
  stopProbation();
  try {
    directory->engineFailed();
  } catch (const std::exception &error) {
    logLine("Persistent cache cannot record the engine's failure (", error.what(), ").");
  }
}

void RuntimeResources::stopProbation() noexcept {
  {
    std::lock_guard lock(probationMutex_);
    probationStopped_ = true;
  }
  probationWake_.notify_all();
  if (probation_.joinable())
    probation_.join();
}

bool RuntimeResources::closePersistentCache() {
  if (!persistentCache_.directory)
    return true;
  stopProbation();
  // Each file runs its operations in order, a freed slot's punch, which clears
  // its record, first; no copy goes, and no punch starts, past kDrain.
  const auto drainEnd = AwakeClock::now() + supervision::kDrain;
  cache_->closePersistentTier(drainEnd);
  std::vector<std::shared_ptr<model::SlotFile::Operation>> kv;
  for (const auto &file : persistentCache_.kv) {
    file->seal(drainEnd);
    kv.push_back(file->synchronize({}));
  }
  const auto states = persistentCache_.states->synchronize({});
  bool kvSynchronized = true;
  for (const auto &operation : kv)
    kvSynchronized = operation->wait() && kvSynchronized;
  if (!states->wait() || !kvSynchronized)
    return false;
  try {
    persistentCache_.directory->close();
  } catch (const std::exception &) {
    return false;
  }
  return true;
}

model::RuntimeContext RuntimeResources::modelContext() {
  // A start's measured step costs stay beside the split's calibrations.
  const std::string key =
      model::stepCostsKey(model_, *kvPages_, *stateStorage_, operators_, *backend_, cacheIdentity_.buildId);
  return {*backend_, model_, *kvPages_, *stateStorage_, operators_, aneFfn_.get(), blockCache_.get(),
          historyStream_.get(), verifyRows_, [key](uint32_t lanes) { return ane::recall(key + std::to_string(lanes)); },
          [key](uint32_t lanes, std::string_view line) { ane::remember(key + std::to_string(lanes), line); },
          [key](uint32_t lanes) { ane::forget(key + std::to_string(lanes)); },
          memoryPlan_.breakdown().maximumBatchWidth, memoryPlan_.model().footprint.runtime.shardedSelection,
          cacheIdentity_.buildId, cpuPrefillShare_, aneAttention_};
}

EngineSpillConfig RuntimeResources::spillConfig() const noexcept {
  const KvSpillPlan &spill = memoryPlan_.breakdown().kvSpill;
  return {.capable = spill.enabled,
          .always = spillAlways_,
          .denseTokens = spill.densePages * kv::kPageTokens,
          .geometry = memoryPlan_.spillGeometry()};
}

std::optional<KvSpillSnapshot> RuntimeResources::kvSpillSnapshot() const {
  if (!memoryPlan_.breakdown().kvSpill.enabled)
    return std::nullopt;
  return cache_->spillSnapshot();
}

std::optional<model::KvBlockCacheStats> RuntimeResources::kvBlockCacheStats() const {
  if (blockCache_) return blockCache_->stats();
  return std::nullopt;
}

std::optional<model::KvHistoryStreamStats> RuntimeResources::kvHistoryStreamStats() const {
  if (historyStream_) return historyStream_->stats();
  return std::nullopt;
}

std::optional<model::SparseRowStats> RuntimeResources::streamedTableStats() const {
  if (const model::SparseRowStore *table = model_.streamedTable()) return table->stats();
  return std::nullopt;
}

std::optional<model::ExpertStoreStats> RuntimeResources::streamedExpertStats() const {
  if (const model::ExpertStore *experts = model_.expertStore()) return experts->stats();
  return std::nullopt;
}

AneFfnSnapshot RuntimeResources::aneFfnSnapshot() const {
  if (!aneFfn_)
    return {.reason = aneFfnOutcome_.reason};
  const bool stopped = aneFfn_->retired();
  const ops::AneFfn::Served &served = aneFfn_->served();
  return {stopped ? AneFfnSnapshot::State::Stopped : AneFfnSnapshot::State::Split,
          stopped ? aneFfn_->reason() : aneFfnOutcome_.reason,
          aneFfnShare(),
          aneFfn_->minimumRows(),
          served.commands,
          served.evaluations,
          served.milliseconds};
}

ActualMemoryReport RuntimeResources::actualMemoryReport(
    const model::ModelMemoryActual &modelMemory) const {
  ActualMemoryReport report;
  report.targetWeightsBytes = model_.targetActualAllocatedBytes();
  report.draftWeightsBytes = model_.draft.actualAllocatedBytes;
  report.visionWeightsBytes = model_.vision.actualAllocatedBytes;
  report.stateAllocatedBytes = modelMemory.stateActualAllocatedBytes;
  report.sharedPrefillBytes = modelMemory.sharedPrefillActualAllocatedBytes;
  report.sharedDecodeBytes = modelMemory.sharedDecodeActualAllocatedBytes;
  if (kvPool_->allocatedBytes() != kvPages_->actualAllocatedBytes()) {
    throw std::logic_error("the KV pool and its storage disagree on allocated extents");
  }
  report.kvAllocatedBytes = kvPool_->allocatedBytes();
  if (blockCache_) {
    const model::KvBlockCacheStats hot = blockCache_->stats();
    report.spilledKvHotBytes = hot.bytes;
    report.spilledKvTableBytes += hot.tableBytes;
  }
  if (historyStream_) {
    const model::KvHistoryStreamStats staging = historyStream_->stats();
    report.spilledKvStagingBytes = staging.stagingBytes;
    report.spilledKvTableBytes += staging.tableBytes;
  }
  report.stateStagingBytes = modelMemory.stateStagingBytes;
  report.aneFfnBytes = aneFfn_ ? aneFfn_->allocatedBytes() : 0;
  if (const auto table = streamedTableStats()) report.streamedTableBytes = table->cacheBytes;
  // Optional warmup may end with a rolled-back allocation and no subsequent
  // command. Refresh the current counts after that rollback; peaks stay intact.
  metal::MetalMemoryStats memory = backend_->refreshMemoryStats();
  report.backendAllocatedBytes = memory.allocatedBytes;
  report.deviceCurrentAllocatedBytes = memory.deviceCurrentAllocatedBytes;
  report.devicePeakAllocatedBytes = memory.devicePeakAllocatedBytes;
  // A capacity-limited warmup can roll back a partial allocation before it
  // returns a result; the backend's own high-water mark keeps it.
  report.backendPeakAllocatedBytes = memory.peakAllocatedBytes;
  return report;
}

AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                        const ops::ExecutionPlans &operators, kv::Format format, std::string_view buildId,
                        AneFfnTiming timing, bool whole, bool fp16) {
  auto layers = std::make_shared<const std::vector<ops::SwiGluProjections>>(model::aneFfnLayers(loaded));
  AneFfnModel model;
  model.dense = !layers->empty();
  if (!model.dense) return model;
  const bool geluBeside = std::visit([](const auto &layout) { return layout.geluFfn && layout.parallelDenseFfn; },
                                     loaded.descriptor.target);
  if (const char *reason = whole != geluBeside ? (whole ? "--ane-dense-ffn runs a GELU dense FFN beside experts alone"
                                                        : "a split's GPU part runs SiLU FFNs alone (--ane-dense-ffn "
                                                          "runs this one whole)")
                                               : ops::AneFfn::unsupported(*layers, whole)) {
    model.unsupported = reason;
    return model;
  }
  model.unavailable = [] { return ane::unavailable(); };
  model.units = whole ? ops::AneFfn::wholeUnits(*layers) : ops::AneFfn::units(*layers);
  model.layers = static_cast<uint32_t>(layers->size());
  // How its FFNs end, as its layout says (QwenTargetDimensions::ffnEndsOnResidual).
  const ops::AneFfn::End end =
      std::visit([](const auto &layout) { return layout.ffnEndsOnResidual; }, loaded.descriptor.target)
          ? ops::AneFfn::End::Residual
          : ops::AneFfn::End::PostNorm;
  model.plannedBytes = [layers, whole, fp16 = whole && fp16, end](uint32_t aneUnits) {
    return ops::AneFfn::plannedBytes(*layers, {aneUnits, whole ? 0 : aneUnits, whole, fp16}, end);
  };
  const auto on = [&backend, &loaded, &operators, format, buffers = timing.buffers](const AneFfnTiming::Use &use) {
    if (buffers)
      buffers(use);
    else
      model::withPrefillArena(backend, loaded, operators, format, use);
  };
  const ops::Linear &linear = operators.linear();
  const std::function<bool()> cancelled = timing.cancelled;
  // A measurement of the split on the buffers `on` hands it.
  const auto measured = [&backend, &linear, layers, cancelled, on](const auto &measure) {
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      ops::ane_ffn::Measurement measurement(backend, linear, *layers, ffn, hidden, cancelled);
      measure(measurement);
    });
  };
  model.time = [measured] {
    ops::ane_ffn::Timings timings;
    measured([&](ops::ane_ffn::Measurement &measurement) { timings = measurement.time(); });
    return timings;
  };
  model.timeAt = [measured](uint32_t aneUnits) {
    ops::ane_ffn::Timing timing;
    measured([&](ops::ane_ffn::Measurement &measurement) { timing = measurement.time(aneUnits); });
    return timing;
  };
  model.prepare = [&backend, &linear, layers, cancelled, on, end](ops::AneFfn::Shares shares, ops::AneFfn::Rows rows,
                                                                  bool timeChunks) {
    AneFfnPrepared prepared;
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      // The chunks are timed on a split of their own, of the same program,
      // before this one is made, so that no two splits are held at once.
      if (timeChunks)
        prepared.chunks =
            ops::ane_ffn::Measurement(backend, linear, *layers, ffn, hidden, cancelled).chunks(shares);
      prepared.split =
          std::make_unique<ops::AneFfn>(backend, linear, *layers, shares, rows, cancelled, std::nullopt, end);
      prepared.error = prepared.split->verify(*layers, ffn, hidden);
    });
    return prepared;
  };
  model.healthy = [&backend] { return backend.healthy(); };
  // A whole split is not calibrated: nothing recalled or remembered (and
  // calibrationKey takes a split by units alone).
  if (whole) return model;
  const std::string key = ops::AneFfn::calibrationKey(*layers, linear) + " device " +
                          backend.capabilities().deviceName + " macos " +
                          [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String + " build " +
                          std::string(buildId) + " most ";
  model.recall = [key](uint32_t maxAneUnits) -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key + std::to_string(maxAneUnits));
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key + std::to_string(maxAneUnits), calibration.text());
  };
  return model;
}

} // namespace splash::engine
