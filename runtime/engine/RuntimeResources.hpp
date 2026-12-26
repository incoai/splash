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
#include "model/ModelSizing.hpp"
#include "model/NemoChonk.hpp"
#include "model/QwenState.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "engine/MemoryAudit.hpp"
#include "engine/Protocol.hpp"
#include "engine/ReleasableMemory.hpp"
#include "engine/StreamedMemoryPlan.hpp"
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

// What /status reports of the loaded model, the build and the KV pages; digests are SHA-256 in lowercase hex.
struct RuntimeCacheIdentity {
  // Covers every model the runtime loaded.
  std::string modelLayoutSha256;
  std::string buildId;
  kv::Layout kvLayout;
  // The target's; every cached key was rotated with it.
  model::RopeScaling ropeScaling;
  std::string targetModelSha256;
  // How every cached page and state was computed.
  std::string_view cachedStates = "int8";
  ops::Int8Activations activations = ops::Int8Activations::On;
};

[[nodiscard]] RuntimeCacheIdentity makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                                                            std::string_view targetManifestSha256,
                                                            std::string_view buildId, kv::Layout targetKvLayout,
                                                            model::RopeScaling ropeScaling);

// Bump on a change to the files, copies, labels or block identities, or a kernel fix of wrong values, not of rounding.
inline constexpr uint32_t kPersistentCacheFormat = 4;

// By all that its copies depend on, but not the build: a change to what a copy holds must bump the cache's format.
[[nodiscard]] std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                                   const model::CompositeStateLayout &states);

// `kv` holds one file per kv::Component, base first.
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
  // Where the server keeps its replies' tokens; empty without a directory.
  [[nodiscard]] std::string repliesFile() const {
    return files_.directory ? files_.directory->replies().string() : std::string();
  }
  // The process serves, on probation for its first minute, and its clean
  // stop (RuntimeResources's calls of these names).
  void beginServing();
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

[[nodiscard]] std::string startMemoryRefusal(std::string_view why);

// Throws unless every weight category the model has reports its allocation and identity, which the memory plan needs.
void requireLoadedModel(const model::LoadedModel &loaded);

// The disk quota of the cache: sized automatically by its volume, or `bytes`, zero for no tier.
struct CacheDiskQuota final {
  bool automatic = false;
  uint64_t bytes = 0;
};

struct RuntimeResourcesConfig {
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  bool exactCachedStates = false;
  std::filesystem::path metallibPath;
  std::filesystem::path modelRoot;
  model::ModelDescriptor model;
  std::string buildId;
  uint64_t maximumMemoryBytes = 0;
  CacheDiskQuota cacheDisk;
  // Zero for no write budget.
  uint64_t cacheDiskWritesPerDay = 0;
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  // Holds the persistent caches; every start removes those unused for two weeks. Empty for none.
  std::filesystem::path cacheRoot;
  bool persistentCache = false;
  // Called for each place the tier may keep its files, and again at every reading of the volume.
  std::function<std::optional<DiskVolume>(const std::filesystem::path &directory)> diskVolume =
      volumeOf;
  uint32_t maximumImagePatches = ops::kMaximumImagePatches;
  // RGB bytes of the largest video a request may carry.
  uint64_t maximumVideoBytes = 0;
  // Without work for this long, buffers are unwired and the weights' memory is freed; infinite keeps both.
  double idleReleaseSeconds = metal::kResidencyKeepAliveSeconds;
  // Sampled at every Metal operation during startup, then by the governor.
  MemoryGovernor::HostMemoryProvider hostMemory = queryHostMemory;
  // Streams the PLE table through a row cache, or loads it; ignored for a target without one.
  StreamedSetting pleMemory;
  // Whether a streamed table's rows are read through the file cache.
  model::TableFileCache pleFileCache = model::TableFileCache::Auto;
  // Streams the routed experts through a store of a fixed size, or loads them; ignored for a dense target.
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
  // --sparse-kv-format: what the resident target and its predictor keep their
  // keys and values as.
  model::NemoKv sparseKv;
  // Allows cached reads of streamed experts during decode.
  bool expertFileCache = false;
  // The target size of the hot block cache for spilled KV; none keeps its floor.
  std::optional<uint64_t> sparseKvMemory;
  // For validation: every request spills if the target can.
  bool kvSpillAlways = false;
  // Benchmarks verify all rows, so that rounds repeat one another.
  model::VerifyRows verifyRows = model::VerifyRows::Auto;
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  // Fixed for the engine's life; none takes the model's own setting.
  std::optional<ops::Int8Activations> int8Activations;
  // Whether 16-bit projections load as Q8_0. It changes the weights' manifest, and so the persistent cache's directory.
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
  // A benchmark reuses the first round's split, so that rounds repeat one another.
  AneFfnSetting aneFfn;
  // The context the server's first engine served, which a relaunched engine should serve again; zero for a first start.
  uint32_t relaunchContext = 0;
  // Reads the current pressure level; Normal without it.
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

// The model of a start as its files give it, before any weight loads.
struct ModelFiles final {
  // Its loadedBytes with the norms of a split head.
  model::StreamableWeights weights;
  model::QwenTargetGeometry geometry;
  model::LoadedModel target;
};
[[nodiscard]] ModelFiles readModelFiles(metal::MetalBackend &backend, const RuntimeResourcesConfig &config,
                                        const std::shared_ptr<model::SsdReaders> &readers);
// What a start of `lanes` lanes plans its stores from, as if no SSD cache took writes.
[[nodiscard]] StreamedMemoryInputs streamedMemoryInputs(const RuntimeResourcesConfig &config, const ModelFiles &files,
                                                        const DeviceCapabilities &device,
                                                        const ops::ExecutionPlans &operators,
                                                        uint32_t requestedContextTokens, uint32_t lanes);

// A refused allocation by its reason, a command that ran out of GPU memory, or an internal failure.
[[nodiscard]] protocol::StartFailureKind startFailureKind(const std::exception &error) noexcept;

class RuntimeResourcesError final : public std::runtime_error {
public:
  // Of the kind the stage fails with.
  RuntimeResourcesError(RuntimeResourceStage stage, std::string message, std::string budgetDescription = {},
                        std::optional<protocol::StartShortfall> shortfall = std::nullopt);
  // Of the error's startFailureKind if it is Metal's, else of the stage's.
  RuntimeResourcesError(RuntimeResourceStage stage, const std::exception &error, std::string budgetDescription = {});

  [[nodiscard]] RuntimeResourceStage stage() const noexcept { return stage_; }
  [[nodiscard]] protocol::StartFailureKind kind() const noexcept { return kind_; }
  [[nodiscard]] const std::string &budgetDescription() const noexcept {
    return budgetDescription_;
  }
  // Set only when the budget cannot hold the plan's minimum.
  [[nodiscard]] const std::optional<protocol::StartShortfall> &
  shortfall() const noexcept {
    return shortfall_;
  }

private:
  RuntimeResourceStage stage_;
  protocol::StartFailureKind kind_;
  std::string budgetDescription_;
  std::optional<protocol::StartShortfall> shortfall_;
};

// Whether --max-memory or this Mac set the budget.
[[nodiscard]] constexpr protocol::ShortfallBound
memoryBound(uint64_t configuredLimitBytes, uint64_t hardBudgetBytes) noexcept {
  return configuredLimitBytes && hardBudgetBytes == configuredLimitBytes
             ? protocol::ShortfallBound::MaxMemory
             : protocol::ShortfallBound::DeviceMemory;
}

// Destroyed in reverse: readers of spilled KV before cache and tier, the tier before its pages, the lock last.
class RuntimeResources final {
public:
  // requestedContextTokens: zero for the automatic context. Returns only after a persistent tier has been read back.
  [[nodiscard]] static std::unique_ptr<RuntimeResources>
  create(const RuntimeResourcesConfig &config, uint32_t requestedContextTokens);

  RuntimeResources(const RuntimeResources &) = delete;
  RuntimeResources &operator=(const RuntimeResources &) = delete;
  ~RuntimeResources();

  // Call when the engine is ready: ends the start's memory claim and marks a persistent tier in use.
  void beginServing();
  // Call at a clean stop, after the engine flushed its restore points. False if the files did not reach the drive.
  [[nodiscard]] bool closePersistentCache();
  // Empty without a persistent tier.
  [[nodiscard]] std::string repliesFile() const {
    return persistentCache_.repliesFile();
  }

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
  [[nodiscard]] KvPool &kvPool() noexcept { return *kvPool_; }
  [[nodiscard]] const RuntimeCacheIdentity &cacheIdentity() const noexcept {
    return cacheIdentity_;
  }
  // The Neural Engine's larger share of the prefill FFN, and the fewest rows a command needs to use it; 0 for none.
  [[nodiscard]] double aneFfnShare() const noexcept {
    using Steps = ops::AneFfn::Steps;
    return aneFfn_ ? std::max(aneFfn_->share(Steps::One), aneFfn_->share(Steps::Two)) : 0.0;
  }
  [[nodiscard]] uint32_t aneFfnMinimumRows() const noexcept { return aneFfn_ ? aneFfn_->minimumRows() : 0; }
  [[nodiscard]] const AneFfnOutcome &aneFfnOutcome() const noexcept { return aneFfnOutcome_; }
  // True until a full chunk ran on the GPU alone, whose GPU time finishAneFfn takes; the split then serves.
  [[nodiscard]] bool aneFfnPending() const noexcept { return aneFfnPending_.has_value(); }
  void finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime);
  [[nodiscard]] AneFfnSnapshot aneFfnSnapshot() const;
  [[nodiscard]] std::optional<model::SparseRowStats> streamedTableStats() const;
  [[nodiscard]] std::optional<model::ExpertStoreStats> streamedExpertStats() const;
  [[nodiscard]] EngineSpillConfig spillConfig() const noexcept;
  // Engine thread only. None for a target that keeps its KV in memory.
  [[nodiscard]] std::optional<KvSpillSnapshot> kvSpillSnapshot() const;
  [[nodiscard]] std::optional<model::KvBlockCacheStats> kvBlockCacheStats() const;
  [[nodiscard]] std::optional<model::KvHistoryStreamStats> kvHistoryStreamStats() const;

  [[nodiscard]] model::RuntimeContext modelContext();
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
  // The only pool of SSD readers; everything that reads from disk shares it.
  std::shared_ptr<model::SsdReaders> readers_;
  model::LoadedModel model_;
  ops::ExecutionPlans operators_;
  EngineMemoryPlan memoryPlan_;
  RuntimeCacheIdentity cacheIdentity_;
  std::unique_ptr<MemoryGovernor> memoryGovernor_;
  // Held until serving begins; the scope must go before the governor.
  ClaimId startClaim_;
  std::unique_ptr<MemoryGovernor::Scope> startScope_;
  std::unique_ptr<kv::PageStorage> kvPages_;
  std::unique_ptr<model::QwenStateStorage> stateStorage_;
  std::unique_ptr<KvPageTier> kvTier_;
  std::unique_ptr<DiskSpace> diskSpace_;
  std::unique_ptr<KvPool> kvPool_;
  std::unique_ptr<engine::Cache> cache_;
  std::unique_ptr<ops::AneFfn> aneFfn_;
  std::unique_ptr<model::KvBlockCache> blockCache_;
  std::unique_ptr<model::KvHistoryStream> historyStream_;
  ReleasableMemory releasableMemory_;
  AneFfnOutcome aneFfnOutcome_;
  std::optional<AneFfnStart> aneFfnPending_;
  kv::Format kvFormat_;
  std::string buildId_;
  std::function<bool()> cancelled_;
  bool spillAlways_ = false;
  model::VerifyRows verifyRows_ = model::VerifyRows::Auto;
};

// In the engine's own prefill buffers, lent by `buffers`, else in an arena a call. `cancelled` ends the wait.
struct AneFfnTiming final {
  using Use = std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  std::function<bool()> cancelled;
  std::function<void(const Use &)> buffers;
};

// Valid while `backend`, `loaded` and `operators` are. Calibrations are cached by shape, device, macOS and `buildId`.
[[nodiscard]] AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                                      const ops::ExecutionPlans &operators, kv::Format format,
                                      std::string_view buildId, AneFfnTiming timing);

} // namespace splash::engine
