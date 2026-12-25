#pragma once

#include "ops/Vision.hpp"
#include "engine/AneFfnStartup.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/Cache.hpp"
#include "engine/CacheDirectory.hpp"
#include "engine/DiskSpace.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/KvPageTier.hpp"
#include "ops/PageStorage.hpp"
#include "model/KvBlockCache.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "engine/MemoryAudit.hpp"
#include "engine/Protocol.hpp"
#include "engine/ReleasableMemory.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/ExecutionPlans.hpp"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace splash::engine {

enum class RuntimeResourceStage {
  Configuration,
  BackendCreation,
  CapabilityValidation,
  ModelLoading,
  MemoryPlanning,
  StorageAllocation,
};

[[nodiscard]] std::string_view
runtimeResourceStageName(RuntimeResourceStage stage);

// What /status reports of the loaded model, the build and the KV pages.
// Both digests are SHA-256 in lowercase hex.
struct RuntimeCacheIdentity {
  // The combined manifest of every model the runtime loaded.
  std::string modelLayoutSha256;
  std::string buildId;
  kv::Layout kvLayout;
  // The target's RoPE scaling, which every key the KV pages hold went
  // through.
  model::RopeScaling ropeScaling;
  // The target model's manifest.
  std::string targetModelSha256;
  // --cached-states (none without GDN layers) and --activations, which
  // every cached page and state was computed at.
  std::string_view cachedStates = "int8";
  ops::Int8Activations activations = ops::Int8Activations::On;
};

[[nodiscard]] RuntimeCacheIdentity makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                                                            std::string_view targetManifestSha256,
                                                            std::string_view buildId, kv::Layout targetKvLayout,
                                                            model::RopeScaling ropeScaling);

// The format of a persistent cache's files and of what its copies hold. A
// change to either, such as a fix to a kernel that writes KV or state or a
// change to the block identities its labels record (blockIdentity), bumps
// it, so that no start takes back copies of the old one. 3: every key went
// through the reference implementation's RoPE frequencies
// (model::rotaryInverseFrequencies), where format 2's went through others up
// to an ulp apart.
inline constexpr uint32_t kPersistentCacheFormat = 3;

// The name of the directory a persistent cache tier keeps its files in:
// what its copies hold, from the models that computed them, the KV and
// state layouts, the target's RoPE scaling, bf16 activations and the format
// of the cache's files. The build is not part of it; a change to what a copy holds bumps
// the cache's format instead.
[[nodiscard]] std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                                   const model::CompositeStateLayout &states);

// A persistent cache tier's directory, and the files of its KV copies, one
// for each component of a block (kv::Component), base first, and of its
// states there.
struct PersistentCacheFiles final {
  std::unique_ptr<CacheDirectory> directory;
  std::vector<std::shared_ptr<model::SlotFile>> kv;
  std::shared_ptr<model::SlotFile> states;
};

// A persistent tier from its files' opening to its end: what a start takes
// back, the marks a serving process leaves in its directory, and the close
// that keeps its copies for the next one. Without a directory every call does
// nothing.
class PersistentTier final {
public:
  using AdoptKv = std::function<std::shared_ptr<KvDiskSlot>(const model::SlotRecord &record, kv::Component part,
                                                            std::shared_ptr<KvDiskSlot> into)>;
  using AdoptState =
      std::function<std::shared_ptr<const CompositeState>(const model::SlotRecord &record, uint32_t tokens)>;

  explicit PersistentTier(PersistentCacheFiles files) noexcept : files_(std::move(files)) {}
  ~PersistentTier() { seal(); }
  PersistentTier(const PersistentTier &) = delete;
  PersistentTier &operator=(const PersistentTier &) = delete;

  // Takes back the restore points the last process left (Cache::adopt) and
  // opens the files for this one.
  void adopt(Cache &cache, const AdoptKv &adoptKv, const AdoptState &adoptState);
  // The process serves, on probation for its first minute; its engine
  // failed; and its clean stop (RuntimeResources's calls of these names).
  void beginServing();
  void engineFailed() noexcept;
  [[nodiscard]] bool close(Cache &cache);
  // However the process ends, before its cache goes: the copies the cache
  // lets go of stay for the next process.
  void seal() noexcept;

private:
  void stopProbation() noexcept;

  PersistentCacheFiles files_;
  // Ends a probation once it has lasted, unless the process stops first.
  std::thread probation_;
  std::mutex probationMutex_;
  std::condition_variable probationWake_;
  bool probationStopped_ = false;
};

// A start refused for want of memory, by the host's reserve or a command out of
// GPU memory (RuntimeBootstrapReport::commandOutOfMemory): why, and what to do.
[[nodiscard]] std::string startMemoryRefusal(std::string_view why);

// The memory plan counts each weight category from the loaded model, so
// every category the model has must report its allocation and identity.
void requireLoadedModel(const model::LoadedModel &loaded);

// The disk quota cached KV pages and states share (--max-cache-disk):
// automatic, the tier sized by its volume up to kAutomaticCacheDiskBytes,
// its staging set aside only where the memory plan has room for it and its
// files opened only where their volume has, or `bytes`, zero for no tier.
struct CacheDiskQuota final {
  bool automatic = false;
  uint64_t bytes = 0;
};

struct RuntimeResourcesConfig {
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  // Cached states keep stateFormat rather than codes (--cached-states exact).
  bool exactCachedStates = false;
  std::filesystem::path metallibPath;
  std::filesystem::path modelRoot;
  model::ModelDescriptor model;
  std::string buildId;
  uint64_t maximumMemoryBytes = 0;
  // No tier unless set.
  CacheDiskQuota cacheDisk;
  // The tier's write budget, the most it writes a day on average
  // (--max-cache-disk-writes, model::DiskBudget::setWriteBudget); zero for
  // none, when every write passes.
  uint64_t cacheDiskWritesPerDay = 0;
  // How far apart sparse history writes a conversation's earlier turns
  // (--cache-history-spacing, Cache::sparseHistory).
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  // Where persistent caches live, one directory per persistentCacheNamespace():
  // every start removes those nobody used for two weeks. Empty for none.
  std::filesystem::path cacheRoot;
  // The tier keeps its files under cacheRoot for the next process to take
  // back (--persistent-cache), instead of temporary files that go with the
  // process.
  bool persistentCache = false;
  // The volume a directory lives on (volumeOf), which the automatic quota
  // reads for each place the tier may keep its files before it opens them,
  // and the tier at each reading for the place they opened in (DiskSpace).
  std::function<std::optional<DiskVolume>(const std::filesystem::path &directory)> diskVolume =
      volumeOf;
  // Patches per image, from --max-image-patches: the engine admits images up
  // to it when the model loaded vision and none otherwise. The wire parser
  // keeps the protocol ceiling.
  uint32_t maximumImagePatches = ops::kMaximumImagePatches;
  // The RGB bytes of the largest video a request carries, from
  // --max-video-bytes, which the engine stages beside its images where the
  // model's tower takes video (engine::pixelStagingFor).
  uint64_t maximumVideoBytes = 0;
  // How long the engine keeps its memory without work (--idle-release): every
  // buffer stays wired that long after the last command (the backend's
  // residency keep-alive), and the weights' memory is freed once that long
  // passes without a request (NativeRuntime::releaseIdleWeights). Infinite
  // keeps both while the engine runs.
  double idleReleaseSeconds = metal::kResidencyKeepAliveSeconds;
  // Reclaimable host memory, sampled at every Metal operation during startup
  // and by the governor afterwards.
  MemoryGovernor::HostMemoryProvider hostMemory = queryHostMemory;
  // --ple-memory: a target's PLE n-gram table, which its GGUF holds, streams
  // from the file through a row cache of a size, or loads (off); auto leaves
  // it to the memory plan (planStreamedMemory). Ignored, with a warning, for
  // a target without one, and a size that holds the whole table loads it.
  StreamedSetting pleMemory;
  // --ple-file-cache on|auto, the default: a streamed table reads its rows
  // through the file cache as the host allows (model::tableFileCacheOf,
  // model::SparseRowStoreOptions::fileCache); off, uncached.
  model::TableFileCache pleFileCache = model::TableFileCache::Auto;
  // --expert-memory: a MoE target's routed experts stream from their files
  // through a store of exactly a size (its slots, staging and tables), all
  // of it its floor, so it neither grows nor gives memory back; or load with
  // their layers (off); auto leaves them to the memory plan, the floor to the
  // store. A size that holds every expert loads them with their layers and
  // says it is ignored, and so does a dense target.
  StreamedSetting expertMemory;
  // --experts-per-token: the routed experts a token of the resident target
  // takes; 0, the model's own count.
  uint32_t expertsPerToken = 0;
  // --output-keep-list: the tokens the resident target's head holds rows of
  // (model::readNemoKeepList); empty, every token.
  std::filesystem::path outputKeepList;
  // --mtp-keep-list: the draft head's base tokens (model::readNemoDraftList);
  // empty, the head's first rows.
  std::filesystem::path mtpKeepList;
  // --ane-delta: the resident target's delta input projections of a prompt on
  // the Neural Engine (ops/AneDelta.hpp).
  bool aneDelta = false;
  // --row-bits: the bits the resident target's Q5_K rows of the output head and
  // of the delta Q and V inputs are loaded with; 0 as stored.
  uint32_t rowBits = 0;
  // --head-screen: the resident target's tokens from a two-bit screen of its
  // output head (NemoChonk).
  bool headScreen = false;
  // --expert-file-cache: allow cached reads of streamed experts on decode.
  bool expertFileCache = false;
  // --sparse-kv-memory: the target of a spill-capable target's hot block
  // cache, at least its floor; none (auto) keeps its floor.
  std::optional<uint64_t> sparseKvMemory;
  // --kv-spill always: every request of a spill-capable target spills, for
  // validation (EngineSpillConfig::always).
  bool kvSpillAlways = false;
  // --verify-rows: the rows a decode cycle verifies (reportVerifyRows); a
  // benchmark round verifies every row of a draft's block a lane (all) so
  // that rounds repeat one another.
  model::VerifyRows verifyRows = model::VerifyRows::Auto;
  // --max-concurrent-requests: the lanes the runtime runs and plans for.
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  // --activations: whether the plans may round activations to int8 where
  // an int8-activation path takes them (ops::Int8Activations), for the
  // engine's life; none, not given, is ModelDescriptor::activations.
  std::optional<ops::Int8Activations> int8Activations;
  // --weights: whether the target's 16-bit projections load as Q8_0 or as
  // their files store them (model::gguf::float16Planes), which the sizing,
  // the planned geometry and the load all take, and so the weights' manifest
  // and the persistent cache's namespace.
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
  // The prefill FFN's Neural Engine split (startAneFfn): off with
  // --disable-ane, and a benchmark round runs the split of the first so that
  // rounds repeat one another.
  AneFfnSetting aneFfn;
  // A relaunch's context (--relaunch-context): the context the server's
  // first engine served, which the server passes to its relaunches. The
  // relaunch decides the rest as that engine did, for --max-context or as
  // an automatic start, the SSD cache's staging among it, but the room the
  // SSD cache's volume has left bounds its plan only above this context, and
  // where its plan spills its SSD cache opens whatever room the volume has
  // (RuntimeResources::create); without --max-context its split takes at
  // most the units whose plan holds this context, the GPU alone where none
  // does (startAneFfn); and it serves this context where its plan holds it
  // (ServingRuntime::start). Zero for none.
  uint32_t relaunchContext = 0;
  // The process's existing pressure observer runs before resource assembly;
  // it only publishes a level. Bootstrap checks it at Metal operation
  // boundaries; after Ready the transport control handler keeps it current.
  std::function<MemoryPressure()> memoryPressure;
  std::function<bool()> cancelled;
};

// A KV file of the tier, one for each component of a block's copy
// (kv::SlotFormat), base first: its slots' size and options.
struct KvFile final {
  uint64_t slotBytes = 0;
  model::SlotFile::Options options;
};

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
[[nodiscard]] DiskTier openDiskTier(const RuntimeResourcesConfig &config, const std::string &cacheNamespace,
                                    uint64_t quotaBytes, const std::vector<KvFile> &kvFiles, uint32_t kvLabelBytes,
                                    uint64_t stateBytes, const model::SlotFile::Options &stateOptions,
                                    bool relaunchSpills, const std::shared_ptr<model::SsdReaders> &readers);

enum class RuntimeResourceFailure {
  Other,
  HostCapacity,
  EngineCapacity,
  DriverAllocation,
};

[[nodiscard]] constexpr RuntimeResourceFailure resourceAllocationFailure(
    metal::AllocationFailure failure) noexcept {
  switch (failure) {
  case metal::AllocationFailure::HostPressure:
    return RuntimeResourceFailure::HostCapacity;
  case metal::AllocationFailure::EngineBudget:
    return RuntimeResourceFailure::EngineCapacity;
  case metal::AllocationFailure::DriverRejected:
    return RuntimeResourceFailure::DriverAllocation;
  default:
    return RuntimeResourceFailure::Other;
  }
}

// A step of resource assembly that failed, with what() its message. Startup
// reports it with its step (RuntimeBootstrapReport::describe).
class RuntimeResourcesError final : public std::runtime_error {
public:
  RuntimeResourcesError(RuntimeResourceStage stage, std::string message,
                        std::string budgetDescription = {},
                        RuntimeResourceFailure failure =
                            RuntimeResourceFailure::Other,
                        std::optional<protocol::StartShortfall> shortfall =
                            std::nullopt);
  // A step whose Metal command failed, with whether for want of GPU memory.
  RuntimeResourcesError(RuntimeResourceStage stage, const metal::MetalBackendError &error,
                        std::string budgetDescription = {});

  [[nodiscard]] RuntimeResourceStage stage() const noexcept { return stage_; }
  [[nodiscard]] RuntimeResourceFailure failure() const noexcept {
    return failure_;
  }
  [[nodiscard]] const std::string &budgetDescription() const noexcept {
    return budgetDescription_;
  }
  // What the plan's floors require against the budget, for a plan the budget
  // cannot hold (stage MemoryPlanning, failure EngineCapacity).
  [[nodiscard]] const std::optional<protocol::StartShortfall> &
  shortfall() const noexcept {
    return shortfall_;
  }
  // A Metal command of the step failed, as before any warmup the Neural
  // Engine split's setup and calibration or the expert store's fill may: the
  // start fails as Internal, whatever the step, or as CommandMemory, which it
  // never retries, where the command failed for want of GPU memory
  // (metal::MetalBackendError::outOfMemory).
  [[nodiscard]] bool commandFailed() const noexcept { return commandFailed_; }
  [[nodiscard]] bool commandOutOfMemory() const noexcept { return commandOutOfMemory_; }

private:
  RuntimeResourceStage stage_;
  RuntimeResourceFailure failure_;
  std::string budgetDescription_;
  std::optional<protocol::StartShortfall> shortfall_;
  bool commandFailed_ = false;
  bool commandOutOfMemory_ = false;
};

// The bound of a Metal memory budget: --max-memory where it set the budget,
// else this Mac's own.
[[nodiscard]] constexpr protocol::ShortfallBound
memoryBound(uint64_t configuredLimitBytes, uint64_t hardBudgetBytes) noexcept {
  return configuredLimitBytes && hardBudgetBytes == configuredLimitBytes
             ? protocol::ShortfallBound::MaxMemory
             : protocol::ShortfallBound::DeviceMemory;
}

// Owns every process-wide native resource exactly once. Members go in
// reverse declaration order: what the engine gives back while idle -> the
// readers of spilled KV (history stream, hot block cache) -> Neural Engine
// split -> Cache -> KV pool -> the disk tier's space -> KV disk tier -> state
// storage -> KV page storage -> governor -> loaded model -> SSD readers ->
// Metal backend -> a persistent tier's directory, whose lock goes last.
// The readers of spilled KV drain their reads before the cache and the tier
// whose copies they read go, and those drain theirs before the SSD readers
// stop. The tier's files, whose writes hold back for the readers' urgent
// reads, only watch them (SsdReaders::criticalBusyProbe), so they and their
// slots may outlive them. The KV disk tier must go before the KV page
// storage: its IO worker reads and writes pages in place in the extents, and
// its destructor waits for every transfer in flight. A persistent tier's
// files are sealed first, however the process ends, so that the copies the
// cache lets go of stay for the next process.
class RuntimeResources final {
public:
  // `requestedContextTokens` is the context the engine is asked to hold
  // (--max-context), zero for the automatic context (AneFfnOutcome::context),
  // which the Neural Engine split must leave, as it must a relaunch's
  // (RuntimeResourcesConfig::relaunchContext). A persistent tier takes back
  // what the last process left before create() returns.
  [[nodiscard]] static std::unique_ptr<RuntimeResources>
  create(const RuntimeResourcesConfig &config, uint32_t requestedContextTokens);

  RuntimeResources(const RuntimeResources &) = delete;
  RuntimeResources &operator=(const RuntimeResources &) = delete;
  ~RuntimeResources();

  // The engine is Ready: what the start allocated under its Floor claim is
  // in place, so the claim's scope ends and the claim closes, and a
  // persistent tier's directory marks this process serving, on probation for
  // its first minute (CacheDirectory::beginServing).
  void beginServing();
  // The engine reported its own failure: within probation, the next start
  // finds a persistent tier emptied (CacheDirectory::engineFailed).
  void engineFailed() noexcept;
  // At a clean stop, after the engine's flush (Engine::flushRestorePoints):
  // the cache closes its tier (Cache::closePersistentTier), both files reach
  // the drive and the directory records a clean end. False when they did
  // not; true at once without a persistent tier.
  [[nodiscard]] bool closePersistentCache();

  [[nodiscard]] metal::MetalBackend &backend() noexcept { return *backend_; }
  [[nodiscard]] const EngineMemoryPlan &memoryPlan() const noexcept {
    return memoryPlan_;
  }
  [[nodiscard]] MemoryGovernor &memoryGovernor() noexcept {
    return *memoryGovernor_;
  }
  [[nodiscard]] engine::Cache &cache() noexcept {
    return *cache_;
  }
  // Startup warmup holds its runway (KvPool::RunwayHold).
  [[nodiscard]] KvPool &kvPool() noexcept { return *kvPool_; }
  [[nodiscard]] const RuntimeCacheIdentity &cacheIdentity() const noexcept {
    return cacheIdentity_;
  }
  // The larger share the prefill FFN's Neural Engine split runs at, of one
  // step or two, and the least rows of a command it takes; 0 for none.
  [[nodiscard]] double aneFfnShare() const noexcept {
    using Steps = ops::AneFfn::Steps;
    return aneFfn_ ? std::max(aneFfn_->share(Steps::One), aneFfn_->share(Steps::Two)) : 0.0;
  }
  [[nodiscard]] uint32_t aneFfnMinimumRows() const noexcept { return aneFfn_ ? aneFfn_->minimumRows() : 0; }
  // How the start's split came out, and the automatic context.
  [[nodiscard]] const AneFfnOutcome &aneFfnOutcome() const noexcept { return aneFfnOutcome_; }
  // Whether the start left the split to set up once `runtime`, the engine's,
  // has prefilled a full chunk on the GPU alone; and setting it up then, on
  // `runtime`'s prefill buffers, with that prefill's `prefillMilliseconds`
  // of GPU time (engine::finishAneFfn), which `runtime` takes from its next
  // command on (model::RuntimeModel::setAneFfn).
  [[nodiscard]] bool aneFfnPending() const noexcept { return aneFfnPending_.has_value(); }
  void finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime);
  // The split as it stands now, for /status.
  [[nodiscard]] AneFfnSnapshot aneFfnSnapshot() const;
  // The streamed PLE table's store (--ple-memory), if the model has one.
  [[nodiscard]] std::optional<model::SparseRowStats> streamedTableStats() const;
  // The streamed routed experts' store (--expert-memory), if the model has one.
  [[nodiscard]] std::optional<model::ExpertStoreStats> streamedExpertStats() const;
  // Which requests keep their KV on the SSD cache (EngineConfig::spill).
  [[nodiscard]] EngineSpillConfig spillConfig() const noexcept;
  // What the SSD cache holds and did of spilled KV (Cache::spillSnapshot), for
  // /status, none for a target that keeps its KV in memory; engine thread.
  [[nodiscard]] std::optional<KvSpillSnapshot> kvSpillSnapshot() const;
  // The readers of spilled KV, which only a target whose KV spills has: the
  // hot block cache and the history stream.
  [[nodiscard]] std::optional<model::KvBlockCacheStats> kvBlockCacheStats() const;
  [[nodiscard]] std::optional<model::KvHistoryStreamStats> kvHistoryStreamStats() const;

  [[nodiscard]] model::RuntimeContext modelContext();
  // What the engine gives back while idle (NativeLoopConfig::weights): the
  // weight images, the runtime's step scratch once the bootstrap adds it, any
  // expert store, and the Neural Engine split's program if it runs one.
  [[nodiscard]] ReleasableMemory &releasableMemory() noexcept { return releasableMemory_; }
  [[nodiscard]] ActualMemoryReport
  actualMemoryReport(const model::ModelMemoryActual &modelMemory) const;

private:

  RuntimeResources(PersistentCacheFiles persistentCache,
                   std::unique_ptr<metal::MetalBackend> backend,
                   std::shared_ptr<model::SsdReaders> readers,
                   model::LoadedModel model, ops::ExecutionPlans operators,
                   EngineMemoryPlan memoryPlan,
                   RuntimeCacheIdentity cacheIdentity,
                   std::unique_ptr<MemoryGovernor> memoryGovernor, ClaimId startClaim,
                   std::unique_ptr<MemoryGovernor::Scope> startScope,
                   std::unique_ptr<kv::PageStorage> kvPages,
                   std::unique_ptr<model::QwenStateStorage> stateStorage,
                   std::unique_ptr<KvPageTier> kvTier,
                   std::unique_ptr<DiskSpace> diskSpace,
                   std::unique_ptr<KvPool> kvPool,
                   std::unique_ptr<engine::Cache> cache,
                   AneFfnStart aneFfn, kv::Format kvFormat, std::string buildId, std::function<bool()> cancelled,
                   std::unique_ptr<model::KvBlockCache> blockCache,
                   std::unique_ptr<model::KvHistoryStream> historyStream, bool spillAlways,
                   model::VerifyRows verifyRows);

  PersistentTier persistentCache_;
  std::unique_ptr<metal::MetalBackend> backend_;
  // The engine's one pool of SSD readers: the model's streamed weights, the
  // KV tier, the readers of spilled KV and the disk tier's readings of its
  // volume (DiskSpace) read on it.
  std::shared_ptr<model::SsdReaders> readers_;
  model::LoadedModel model_;
  ops::ExecutionPlans operators_;
  EngineMemoryPlan memoryPlan_;
  RuntimeCacheIdentity cacheIdentity_;
  std::unique_ptr<MemoryGovernor> memoryGovernor_;
  // The start's Floor claim and its scope, from the governor's construction
  // until serving begins; the scope goes before the governor.
  ClaimId startClaim_;
  std::unique_ptr<MemoryGovernor::Scope> startScope_;
  std::unique_ptr<kv::PageStorage> kvPages_;
  std::unique_ptr<model::QwenStateStorage> stateStorage_;
  std::unique_ptr<KvPageTier> kvTier_;
  // What the cache measures the disk tier's volume with (Cache::keepDiskLimit).
  std::unique_ptr<DiskSpace> diskSpace_;
  std::unique_ptr<KvPool> kvPool_;
  std::unique_ptr<engine::Cache> cache_;
  std::unique_ptr<ops::AneFfn> aneFfn_;
  // A spill-capable target's readers of its spilled KV; none for another.
  std::unique_ptr<model::KvBlockCache> blockCache_;
  std::unique_ptr<model::KvHistoryStream> historyStream_;
  // Over model_'s images, the runtime's step scratch, model_'s expert store if
  // it has one, and aneFfn_.
  ReleasableMemory releasableMemory_;
  AneFfnOutcome aneFfnOutcome_;
  // The start's split left to set up (aneFfnPending), and what its model
  // needs then: the KV format, the build and the start's cancellation.
  std::optional<AneFfnStart> aneFfnPending_;
  kv::Format kvFormat_;
  std::string buildId_;
  std::function<bool()> cancelled_;
  // --kv-spill always.
  bool spillAlways_ = false;
  // --verify-rows, which modelContext() passes on.
  model::VerifyRows verifyRows_ = model::VerifyRows::Auto;
};

// Where the model's side of the split (aneFfnModel) times and prepares it:
// with `buffers`, on the prefill buffers of a dense FFN and the hidden rows
// its layers alternate between that `buffers` hands its use, the engine's
// own; without, on a prefill arena allocated for each call. Its programs wait
// for the ANE's service until `cancelled` returns true.
struct AneFfnTiming final {
  using Use = std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  std::function<bool()> cancelled;
  std::function<void(const Use &)> buffers;
};

// The model's side of the split of `loaded`'s target on `backend`, valid
// while `backend`, `loaded` and `operators` are: it times and prepares the
// split as `timing` says, and its calibrations are remembered beside the
// programs (ane::recall) under its layers' shapes and formats and the
// Int8Activations its GPU part plans with (ops::AneFfn::calibrationKey), the
// device, the macOS version, the engine's `buildId` and the most units the
// plan holds.
[[nodiscard]] AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                                      const ops::ExecutionPlans &operators, kv::Format format,
                                      std::string_view buildId, AneFfnTiming timing);

} // namespace splash::engine
