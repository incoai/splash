#include "model/Runtime.hpp"
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
#include "model/RuntimeInstrumentation.hpp"
#endif
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "model/DSparkDraft.hpp"
#include "model/ExpertStore.hpp"
#include "model/KvBlockCache.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/LookupProposals.hpp"
#include "model/ModelPools.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTarget.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SpilledKvReads.hpp"
#include "model/StepAhead.hpp"
#include "model/StepCosts.hpp"
#include "model/StepScratch.hpp"
#include "model/Thinking.hpp"
#include "model/VerifyBudget.hpp"

#include "metal/CommandGraph.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"
#include "ops/Sampling.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iterator>
#include <limits>
#include <list>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using metal::BufferStorage;
using metal::CommandGraph;
using metal::CommandTicket;
using metal::CommandTiming;
using metal::MetalBackend;
using metal::MetalBuffer;

// A lane's initial selection reads its logits from, and writes its token to, row `lane` of the decode arena.
std::vector<uint32_t> laneRowsOf(uint32_t lanes) {
  std::vector<uint32_t> rows(lanes);
  std::iota(rows.begin(), rows.end(), 0U);
  return rows;
}

// A command's work for its sample. Commands never overlap, so what the store read between submission and
// completion is this command's.
class WorkCount final {
public:
  WorkCount(CommandWork work, const ExpertStore *store, std::shared_ptr<const SpilledKvReads> reads = {})
      : work_(work), store_(store), reads_(std::move(reads)), weightReadBytes_(store ? store->readBytes() : 0) {}

  // Call once the command completed; lets go of its reads.
  [[nodiscard]] CommandWork realize() {
    CommandWork work = work_;
    work.weightReadBytes = store_ ? store_->readBytes() - weightReadBytes_ : 0;
    if (reads_) work.spilledKvReadBytes = std::exchange(reads_, {})->readBytes();
    return work;
  }

private:
  CommandWork work_;
  const ExpertStore *store_ = nullptr;
  std::shared_ptr<const SpilledKvReads> reads_;
  uint64_t weightReadBytes_ = 0;
};

class DeferredMetalTicket final : public ModelBatchTicket {
public:
  // Runs once the command has completed, and may add work of its own to the timing.
  using Completion = std::function<std::vector<ModelStepResult>(CommandTiming &)>;

  // `count` must be made before the submission.
  DeferredMetalTicket(CommandTicket ticket, Completion completion, WorkCount count)
      : count_(std::move(count)), completion_(std::move(completion)), ticket_(std::move(ticket)) {}

  // Lets the work behind the command's Hold go.
  void proceed() noexcept { ticket_.proceed(); }

  bool ready() const noexcept override { return ticket_.ready(); }

  // Lets go of the command's page sources before the engine applies the results, which may give up their tier copies.
  std::vector<ModelStepResult> wait() override {
    if (!completion_) {
      throw std::logic_error("Metal ticket was already consumed");
    }
    CommandTiming timing = ticket_.wait();
    const double commandSeconds = timing.wallSeconds;
    Completion completion = std::move(completion_);
    std::vector<ModelStepResult> results = completion(timing);
    wallMilliseconds_ = timing.wallSeconds * 1000.0;
    work_ = count_.realize();
    // Time the completion added is no sample of the command's rows.
    if (timing.wallSeconds != commandSeconds)
      representativePrefillTiming_ = false;
    return results;
  }

  CommandSample sample() const noexcept override {
    return {.work = work_,
            .wallMilliseconds = wallMilliseconds_,
            .representative = representativePrefillTiming_};
  }

private:
  WorkCount count_;
  CommandWork work_;
  // Declared before the ticket, so destroyed after it: the command may still write what the completion holds.
  Completion completion_;
  CommandTicket ticket_;
  double wallMilliseconds_ = 0.0;
  bool representativePrefillTiming_ = true;
};

using kv::ChunkedPrefillParams;

bool isStopToken(const RuntimeGeometry &geometry, uint32_t token) noexcept {
  return geometry.target.stopTokens.contains(token);
}

void requireShared(const MetalBuffer &buffer, std::string_view label) {
  if (!buffer || buffer.storage() != BufferStorage::Shared ||
      !buffer.contents()) {
    throw std::logic_error(std::string(label) + " is not CPU-visible");
  }
}

template <class T>
T *contents(const MetalBuffer &buffer, std::string_view label) {
  requireShared(buffer, label);
  return static_cast<T *>(buffer.contents());
}

void validatePlan(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                  WorkKind expected) {
  if (plan.kind != expected || plan.empty() || items.size() != plan.items.size()) {
    throw std::invalid_argument("model runtime received an invalid batch plan");
  }
  for (size_t index = 0; index < items.size(); ++index) {
    if (items[index].requestId != plan.items[index].requestId ||
        (expected == WorkKind::Prefill &&
         (!plan.items[index].tokenCount ||
          plan.items[index].tokenCount != items[index].tokenCount ||
          items[index].inputTokens.size() != items[index].tokenCount)) ||
        (expected == WorkKind::Decode &&
         (plan.items[index].tokenCount || items[index].tokenCount ||
          !items[index].inputTokens.empty()))) {
      throw std::invalid_argument("batch items do not match explicit plan");
    }
  }
}

StateAdmission laneAdmission(uint32_t lane, const metal::AllocationResult &result) {
  if (result)
    return {lane, StateFailure::None};
  return {{}, StateFailure::MemoryPressure, result.failure};
}

// Any unassigned lane will do: its buffers come from a shared pool.
template <class Activate>
StateAdmission admitIdleLane(const QwenStateStorage &states, uint32_t lanes,
                             Activate activate) {
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (!states.metadata(lane).assigned())
      return activate(lane);
  }
  return {{}, StateFailure::ConcurrencyLimit};
}

ops::Projection withoutLora(const ops::Projection &head) {
  ops::Projection result = head;
  result.lora = {};
  return result;
}

DFlashPrefillBuffers draftPrefillBuffers(const PrefillArena &arena, uint32_t chunk) {
  return {arena.get(PrefillTensor::Captured, chunk), prefillLinearScratch(arena),
          arena.get(PrefillTensor::ContextProjected), arena.get(PrefillTensor::ContextHidden),
          arena.get(PrefillTensor::ContextKv), arena.get(PrefillTensor::DraftRopeCos, chunk),
          arena.get(PrefillTensor::DraftRopeSin, chunk)};
}

} // namespace

struct Runtime::Impl {
  // An image by content.
  struct ImageKey final {
    uint64_t digestLo = 0;
    uint64_t digestHi = 0;
    uint32_t gridHeight = 0;
    uint32_t gridWidth = 0;
    uint32_t contentHeight = 0;
    uint32_t contentWidth = 0;
    // A video group's frames and pool.
    uint32_t frames = 1;
    uint32_t pool = 1;

    bool operator==(const ImageKey &) const = default;
  };
  struct ImageKeyHash final {
    // The digest is already a content hash.
    size_t operator()(const ImageKey &key) const noexcept {
      return static_cast<size_t>(key.digestLo ^ key.digestHi);
    }
  };

  // One image's encoded rows, shared by its placements and the embedding cache. The first placement reached
  // encodes it; the pixels go once a prefill has read the rows.
  struct ImageRows final {
    ImageKey key;
    MetalBuffer pixels;
    MetalBuffer embeddings;
    bool encoded = false;
    // Its entry in the embedding cache while the cache holds it.
    std::optional<std::list<std::shared_ptr<ImageRows>>::iterator> cached;
  };

  // `rows` goes once its last row is injected; `span` stays, because later rotary positions depend on its grid.
  struct ImageState final {
    ImageSpan span;
    std::shared_ptr<ImageRows> rows;
  };

  struct Request final {
    uint64_t id = 0;
    uint32_t stateLane = 0;
    bool resident = false;
    bool promptComplete = false;
    // Rebuilds state from emitted tokens: samples no anchor, sends the caller nothing.
    bool replayingGeneration = false;
    // The spilled blocks its command could not read; those of a prefill's earlier passes fail its last.
    std::vector<uint64_t> unreadableBlocks;
    uint32_t promptTokens = 0;
    uint32_t maxNewTokens = 0;
    uint32_t generatedTokens = 0;
    SamplingParameters sampling;
    ConstraintMode constraint = ConstraintMode::None;
    // RequestFlag bits.
    uint32_t flags = 0;
    std::optional<uint32_t> pendingToken;
    // Its thinking under a budget; none once it ended or without one.
    std::optional<Thinking> thinking;
    // A constrained request's last prompt row, in the residual stream's element, held until its first token is
    // selected. Cache state never stores it: a cache hit replays one input token to regenerate it.
    std::vector<uint8_t> finalTargetHidden;
    // Nonempty selects score-only mode: the final chunk returns raw logits at these ids and selects no anchor.
    std::vector<uint32_t> scoreTokens;
    std::vector<uint32_t> maskWords;
    // Pairs of a mask row and a token the grammar forces after that row's path.
    std::vector<uint32_t> forcedTokens;
    // The forced tokens past the last selection, starting with it: the next cycle's host chain.
    std::vector<uint32_t> grammarChain;
    // Mask rows the ticket in flight asked for: one at its anchor, one after each simulated verify row; 0 if none.
    uint32_t verifyMaskRows = 0;
    DecodeStage decodeStage = DecodeStage::Regular;
    std::optional<DraftContextPlan> draftContextPlan;
    // The draft's ring positions [begin, begin + rows) that a restore left to the next prefill chunk to compute.
    struct DraftRebuild final {
      uint32_t begin = 0;
      uint32_t rows = 0;
    };
    std::optional<DraftRebuild> draftRebuild;
    std::vector<ImageState> images;
    // Tokens taken from a cached state; images that end within them have a span in `images` but no rows.
    uint32_t restoredTokens = 0;
    // A step found a row that is not finite: its lane's draft rings may hold such rows and must be returned cleared.
    bool resultInvalid = false;
    // Every token before the pending one: the prompt, with any replayed generation, and the emitted output.
    std::vector<uint32_t> tokens;
    // Grows while prompt chunks run and as tokens commit, so that no decode cycle waits for a long prompt's index.
    LookupIndex lookup;
    // The lookup chain its current cycle verifies beside the draft's tree, and its match's length; empty without one.
    uint32_t lookupLength = 0;
    std::vector<uint32_t> lookupChain;
    // Chances of the anchor's children in its latest draft tree, best first. `joined` are those on the lookup
    // chain's path; they count only in a cycle without a host chain.
    struct Chances final {
      std::vector<float> draft;
      std::vector<float> joined;
    };
    std::optional<Chances> chances;
  };

  // What a lane proposes beside its draft: a chain, by the chances of its tokens. A forced chain holds tokens the
  // target selects whatever its logits, so no draft tree grows beside it. A chain that is `alone` is the whole tree:
  // a lookup chain without a draft, or one in place of DSpark's (chooseDSparkChain).
  struct LaneProposals final {
    bool forced = false;
    std::vector<float> chances;
    bool alone = false;
    [[nodiscard]] uint32_t chain() const noexcept { return static_cast<uint32_t>(chances.size()); }
  };

  // Two disjoint views in idle prefill workspace alternate: a rejected
  // speculative path must never touch the last committed page.
  struct ReplyDraft final : StateReservation {
    uint64_t requestId = 0;
    uint32_t slot = 0;
    GdnParityBuffers cell;
    MetalBuffer window;
    QwenLogicalLengths lengths;
  };
  std::shared_ptr<ReplyDraft> replyDraft;

  struct DecodeLaneResult final {
    Request *request = nullptr;
    uint32_t retained = 0;
    uint32_t accepted = 0;
    uint32_t currentAnchor = 0;
    uint32_t maximumRetained = 0;
    // Its verified rows as the selector laid them out, and the mask of those it retained.
    ops::LaneRows rows{};
    uint32_t retainedRows = 0;
    // Draft proposals the end of thinking replaced; the speculation counts leave them out.
    uint32_t endDrafts = 0;
    // With a forced host chain, the draft's rows beside the chain are dead.
    bool forcedChain = false;
    // Without the draft's step, its candidates are an earlier cycle's.
    bool drafted = true;
    // Leading rows of its path whose selections are the target's own; a thinking cutoff selects the rest.
    uint32_t ownSelections = ExecutionLimits::targetVerifyRows;
    // The state its item captures, sealed when the lane retains the rows before its boundary.
    QwenStateReservation *capture = nullptr;
    std::shared_ptr<ReplyDraft> draft;
    QwenLogicalLengths captureLengths;
    // Why the lane's selection is unusable; found before any lane commits.
    std::string failure;
  };

  // What a lane's GPU tables were last written from. The entries stay valid while the revision does, because a
  // page that a request holds never loses its extent.
  struct PageTableBinding final {
    uint64_t requestId = 0;
    uint64_t revision = 0;
  };

  // `pages` holds one table per page of a block, the base pages' first, then each window unit page's. `index` is
  // empty for a layout without a block index.
  struct LaneTables final {
    std::span<const MetalBuffer> pages;
    MetalBuffer index;
  };

  MetalBackend &backend;
  const LoadedModel &model;
  // Image rows take their tokens' positions instead of M-RoPE's.
  const bool sequentialImagePositions =
      std::visit([](const auto &layout) { return layout.sequentialImagePositions; }, model.descriptor.target);
  const RuntimeGeometry geometry;
  const ops::ExecutionPlans &operators;
  kv::PageStorage &kvPages;
  QwenStateStorage &states;
  std::unique_ptr<PrefillArena> prefillArena;
  std::unique_ptr<DecodeArena> decodeArena;
  // The arenas and the target's scratch, given back with the weights while the engine holds no request.
  std::optional<StepScratch> scratch;
  // Each lane's page tables, as views of its PageTable tensor.
  std::vector<std::vector<MetalBuffer>> laneTableViews;
  // Every state lane's penalty words, bound whole: a request's state lane need not be its batch lane.
  MetalBuffer penaltyTable;
  std::unordered_map<uint64_t, Request> requests;
  // Sized for the largest image staged when it was built; reclaimable once no image waits and no start holds it.
  std::shared_ptr<ops::ImageEncoder> vision;
  // The image whose first blocks an image unit ran, and the encoder whose arena holds its rows since.
  struct PartEncoded final {
    std::weak_ptr<ImageRows> rows;
    std::weak_ptr<ops::ImageEncoder> encoder;
    uint32_t blocks = 0;
  };
  PartEncoded partEncoded;
  // Null where none is, or a larger encoder took its encoder's place.
  std::shared_ptr<ImageRows> partEncodedRows() const {
    return vision && partEncoded.encoder.lock() == vision ? partEncoded.rows.lock() : nullptr;
  }
  // The last image unit's GPU milliseconds a product (ops::blockProducts); 0 before the first.
  double encodeRate = 0.0;
  // Rows that anything holds, so placements of one image share them. The next start with images drops dead entries.
  std::unordered_map<ImageKey, std::weak_ptr<ImageRows>, ImageKeyHash> imageRows;
  // Encoded rows kept for reuse, most recently used first. The byte limit covers the rows `stateHolds` keeps too.
  static constexpr uint64_t kEmbeddingCacheBytes = 512ULL * 1024 * 1024;
  std::list<std::shared_ptr<ImageRows>> embeddingCache;
  uint64_t embeddingCacheBytes = 0;
  // A state in RAM that resumes inside an image, with the image rows a restore there still injects. The pointer
  // the state cache keeps owns both, so the rows go with the state's RAM copy.
  struct HeldState final {
    std::shared_ptr<const CompositeState> state;
    std::shared_ptr<ImageRows> rows;
  };
  std::vector<std::weak_ptr<const HeldState>> stateHolds;
  std::vector<PageTableBinding> pageTableBindings;
  ModelTelemetry counters;
  // Each place that builds a step's command graph; graphs from one site share a shape.
  enum class GraphSite : uint8_t { Prefill, DecodeDraft, DecodeTarget, DecodeAhead, Count };
  // The dispatch count of each site's last graph, reserved for its next: regrowing the dispatch list would move
  // every dispatch's inline bindings.
  std::array<uint32_t, static_cast<size_t>(GraphSite::Count)> graphSizes{};
  [[nodiscard]] CommandGraph newGraph(GraphSite site) const {
    return CommandGraph{graphSizes[static_cast<size_t>(site)]};
  }
  void recordGraph(GraphSite site, const CommandGraph &graph) {
    graphSizes[static_cast<size_t>(site)] = static_cast<uint32_t>(graph.dispatches().size());
  }
  ops::Sampling sampling;
  std::unique_ptr<QwenTarget> targetModel;
  // The DFlash2 draft, which proposes each decode cycle's trees, or DeepSeek-V4.1's DSpark in its place, whose
  // context the target's captures feed alike and whose proposals are a chain a lane. A DeepSeek-V4.1 installed
  // without a draft has neither, and its cycles verify each lane's anchor and host chain alone.
  std::optional<DFlashDraft> draftModel;
  std::unique_ptr<DSparkDraft> dsparkModel;
  // They size a cycle's step under --verify-rows auto, `costLine` for a target whose experts stream. Under
  // --verify-rows all there are none: a step verifies eight rows a lane, so that its outputs repeat. Without a draft
  // there are no step costs, as a cycle verifies each chain whole.
  std::optional<VerifyBudget> verifyBudget;
  std::optional<StepCosts> stepCosts;
  std::optional<CostLine> costLine;
  // Keeps the step costs this start measured in place of an earlier start's.
  std::function<void(std::string_view line)> rememberStepCosts;
  // The first decode warmup checks the level of the kept step costs; a table this start measured replaces them.
  bool warmedUp = false, measuredSteps = false;
  bool preparedVision = false;
  // The fewest rows of each kernel class of a decode step, up to `mostStepRows`; no lane count changes them.
  std::vector<uint32_t> stepClasses;
  // The widths whose step costs the start measures.
  std::vector<uint32_t> measuredLanes;
  // The fewest rows of each kernel class of a prefill chunk.
  std::vector<uint32_t> prefillClasses;
  // The most rows of a step serving chooses; the start creates the pipelines of every step within it.
  uint32_t mostStepRows = 0;
  // How often lookup chains are accepted, taught by every unconstrained request under --verify-rows auto.
  LookupAcceptance lookupAcceptance;
  ops::AneFfn *aneFfn;
  // The readers of spilled K/V; null when the target's K/V does not spill.
  KvBlockCache *blockCache;
  KvHistoryStream *historyStream;
  // Resident requests whose spilled history streams through the staging. A command in passes reserves it once,
  // so a reservation for another prompt between its passes must leave it the command's too.
  std::vector<uint64_t> stagingRequests;
  // What one prefill command may hold; the ANE split changes it.
  CommandLimits limits;

  // The history's staging as an elastic pool: it goes whole once no prompt holds it.
  class StagingPool final : public ElasticPool {
  public:
    explicit StagingPool(Impl &runtime) noexcept : runtime_(runtime) {}
    [[nodiscard]] PoolState state() const override {
      const uint64_t bytes = runtime_.historyStream->stats().stagingBytes;
      const bool held = runtime_.stagingHeld();
      return {.name = "kv_staging",
              .floorBytes = held ? bytes : 0,
              .currentBytes = bytes,
              .capBytes = bytes,
              .releaseUnitBytes = held ? 0 : bytes,
              .rebuildOnly = true};
    }
    uint64_t release(uint64_t bytes) override {
      if (!bytes || runtime_.stagingHeld()) return 0;
      return runtime_.releaseStaging();
    }
    metal::AllocationResult grow(const metal::AllocationAdmission &) override { return {}; }

  private:
    Impl &runtime_;
  };

  // The vision arena as an elastic pool: it goes whole once idle, and the next start that needs one builds it.
  class VisionArenaPool final : public ElasticPool {
  public:
    explicit VisionArenaPool(Impl &runtime) noexcept : runtime_(runtime) {}
    [[nodiscard]] PoolState state() const override {
      const uint64_t bytes = runtime_.vision ? runtime_.vision->arenaBytes() : 0;
      const bool idle = releasable();
      return {.name = "vision_arena",
              .floorBytes = idle ? 0 : bytes,
              .currentBytes = bytes,
              .capBytes = bytes,
              .releaseUnitBytes = idle ? bytes : 0,
              .rebuildOnly = true};
    }
    uint64_t release(uint64_t bytes) override {
      if (!bytes || !releasable()) return 0;
      const uint64_t arena = runtime_.vision->arenaBytes();
      runtime_.vision.reset();
      return arena;
    }
    metal::AllocationResult grow(const metal::AllocationAdmission &) override { return {}; }

  private:
    [[nodiscard]] bool releasable() const {
      return runtime_.vision && runtime_.vision.use_count() == 1 && runtime_.visionIdle();
    }

    Impl &runtime_;
  };

  // The embedding cache as an elastic pool: entries that something else holds are its floor.
  class EmbeddingsPool final : public ElasticPool {
  public:
    explicit EmbeddingsPool(Impl &runtime) noexcept : runtime_(runtime) {}
    [[nodiscard]] PoolState state() const override {
      uint64_t held = 0, unit = 0;
      for (const std::shared_ptr<ImageRows> &entry : runtime_.embeddingCache) {
        const uint64_t bytes = entry->embeddings.allocatedBytes();
        if (entry.use_count() > 1) held += bytes;
        else unit = bytes;
      }
      return {.name = "embeddings",
              .floorBytes = held,
              .currentBytes = runtime_.embeddingCacheBytes,
              .capBytes = runtime_.embeddingCacheBytes,
              .releaseUnitBytes = unit,
              .rebuildOnly = true};
    }
    uint64_t release(uint64_t bytes) override {
      uint64_t released = 0;
      for (auto entry = runtime_.embeddingCache.end();
           released < bytes && entry != runtime_.embeddingCache.begin();) {
        if ((--entry)->use_count() == 1) released += runtime_.uncache(entry++);
      }
      return released;
    }
    metal::AllocationResult grow(const metal::AllocationAdmission &) override { return {}; }

  private:
    Impl &runtime_;
  };

  // The model's elastic memories; `pools` lists those this model uses.
  StateStagingPool stateStagingPool{states};
  std::optional<ExpertStorePool> expertPool;
  std::optional<HotBlocksPool> hotBlocksPool;
  StagingPool stagingPool{*this};
  VisionArenaPool visionPool{*this};
  EmbeddingsPool embeddingsPool{*this};
  std::vector<ElasticPool *> pools;
  metal::AllocationAdmission admitDeferred;
  // A step that every decode cycle takes in place of its own choice: a warmup's, a measurement's or a test's.
  // Such cycles teach the budget nothing. Without `laneCap` the cap is the one its rows need.
  struct ForcedStep final {
    uint32_t rows = 0;
    std::optional<uint32_t> laneCap;
    float floor = 0.0F;
  };
  std::optional<ForcedStep> forcedStep;
  // The draft step a decode cycle's tail, after submission `follows`, runs for its lanes' next cycle. Each lane's
  // position and anchor are derived once the cycle's results are in.
  struct DraftAhead final {
    struct Lane final {
      uint64_t request = 0;
      uint32_t stateLane = 0;
      uint64_t position = 0;
      uint32_t anchor = 0;
    };
    uint64_t follows = 0;
    std::vector<Lane> lanes;
    bool derived = false;
  };
  std::optional<DraftAhead> draftAhead;
  // The decode cycle the last one foresaw (StepAhead), whose opening layers its tail runs (encodeOpeningAhead), until
  // the next one takes it up.
  std::optional<StepAhead> stepAhead;
  // RanAhead: the last cycle's tail already ran the draft layers and wrote their inputs.
  enum class DraftLayers : uint8_t { Run, RanAhead };
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  // Captured rows of positions 0 .. replacedCaptureRows - 1 that every draft prefill reads in place of the target's.
  std::optional<MetalBuffer> replacedCaptures;
  uint32_t replacedCaptureRows = 0;
  // Whether commands copy the target's logits before their policy, and the last copies, one per batch lane.
  bool capturingTargetLogits = false;
  std::vector<std::vector<float>> capturedTargetLogits;
  // The choices of the cycles the budget sized.
  std::vector<RuntimeInstrumentation::StepChoice> stepChoices;
  // The remembered cost of the level check's step over its median now; none without a check.
  std::optional<double> levelRatio;
  // (row, token) pairs that replace tokens of a constrained request's next tree, by request.
  std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> treeTokens;
#endif
  explicit Impl(RuntimeContext value)
      : backend(value.backend),
        model(value.model),
        geometry(RuntimeGeometry::from(value.model, value.kvPages.layout().format, value.stateStorage.layout().target,
                                       StreamedParts::loaded(value.model, value.blockCache != nullptr), value.lanes,
                                       value.shardedSelection, value.operators.hyperStreamElement(),
                                       value.joinsExperts)),
        operators(value.operators),
        kvPages(value.kvPages),
        states(value.stateStorage),
        sampling(geometry.target.vocabularySize),
        targetModel(std::visit(
                        [&](const auto &weights) {
                          return makeQwenTarget(weights, geometry.target, value.backend, operators,
                                                geometry.prefillChunks);
                        },
                        value.model.target)),
        aneFfn(value.aneFfn), blockCache(value.blockCache), historyStream(value.historyStream),
        limits(limitsWith(aneFfn)) {
    if (states.layout() != model.stateLayout(states.layout().target.format, states.layout().target.cachedCodes) ||
        kvPages.layout() != model.targetKvLayout(kvPages.layout().format) || !blockCache != !historyStream) {
      throw std::invalid_argument(
          "model runtime resources do not match the loaded model");
    }
    // The draft runs without the adapter, and reads a split head by its leading bits.
    if (value.model.draft.layout.dflash())
      draftModel.emplace(value.model.draft, geometry.draft.longestBlock, value.backend, operators,
                         withoutLora(targetModel->vocabularyProjection()).leadingBits(),
                         geometry.target.draftVocabulary, geometry.target.draftLogitFinish(), geometry.target.stopTokens,
                         geometry.target.narrowDraftVocabulary);
    if (value.model.dspark)
      dsparkModel = std::make_unique<DSparkDraft>(*value.model.dspark, targetModel->vocabularyProjection(),
                                                  value.backend, operators, geometry.target.lanes);
    prefillArena = std::make_unique<PrefillArena>(backend, geometry, operators);
    decodeArena = std::make_unique<DecodeArena>(backend, geometry, operators);
    std::vector<MetalBuffer> scratchBuffers = targetModel->scratchBuffers();
    std::ranges::copy(decodeArena->buffers(), std::back_inserter(scratchBuffers));
    scratchBuffers.push_back(prefillArena->buffer());
    if (dsparkModel)
      std::ranges::copy(dsparkModel->scratchBuffers(), std::back_inserter(scratchBuffers));
    scratch.emplace(backend, std::move(scratchBuffers), [this] {
      prefillArena->writeConstants(geometry);
      decodeArena->writeConstants();
      targetModel->writeScratchConstants();
      if (dsparkModel)
        dsparkModel->writeScratchConstants();
    });
    constexpr uint64_t tableBytes = uint64_t{kMaximumPageTableEntries} * sizeof(SplashKvPage);
    for (uint32_t lane = 0; lane < geometry.target.lanes; ++lane) {
      const MetalBuffer tables = decodeArena->get(lane, DecodeTensor::PageTable);
      std::vector<MetalBuffer> &views = laneTableViews.emplace_back();
      for (uint32_t page = 0; page < kvPages.layout().blockPages(); ++page)
        views.push_back(backend.view(tables, page * tableBytes, tableBytes));
    }
    pageTableBindings.resize(geometry.target.lanes);
    penaltyTable =
        decodeArena->all(DecodeTensor::PenaltyState);
    std::optional<std::pair<ops::MoeShape, uint32_t>> moe;
    if (geometry.target.ffnKind == QwenFfnKind::SparseMoe)
      moe.emplace(geometry.target.moeShape(), geometry.target.moeRouterFormat);
    mostStepRows = geometry.target.stepRows();
    if (value.verifyRows == VerifyRows::All) {
      mostStepRows = geometry.target.lanes * kDraftRows;
    } else if (model.expertStore()) {
      // Rows past a streamed expert store's whole rounds would take another round, so a step ends at one.
      const uint32_t round = ExpertStore::cycleRows();
      mostStepRows = std::min(mostStepRows, (geometry.target.lanes + kDraftRows + round - 1) / round * round);
    }
    const bool decodeInt8 = std::ranges::any_of(
        geometry.target.decodeProjections,
        [](const ops::ProjectionShape &shape) { return ops::unitFormats(shape).decodeInt8Takes(); });
    const ops::DecodeRowKernels rowKernels = std::visit([&](const auto &layout) {
      return ops::DecodeRowKernels{.messageGates = layout.messageGates(),
                                   .hyperNorms = layout.hyperConnected(),
                                   .decodeInt8 = decodeInt8};
    }, geometry.layout);
    stepClasses = operators.decodeRowClasses(mostStepRows, moe, rowKernels);
    // oQh projections grow by more rows at a time, so they price steps by classes of their own.
    const bool trellis = std::ranges::any_of(geometry.target.decodeProjections, &ops::ProjectionShape::trellis);
    ops::DecodeRowKernels pricedKernels = rowKernels;
    pricedKernels.trellis = trellis;
    const std::vector<uint32_t> pricedClasses = operators.decodeRowClasses(mostStepRows, moe, pricedKernels);
    measuredLanes = ExecutionLimits::measuredLanes(geometry.target.lanes);
    prefillClasses = operators.prefillRowClasses(moe, geometry.target.hyperConnected());
    if (geometry.target.joinsExperts()) prefillClasses.push_back(geometry.target.expertRows);
    if (value.verifyRows == VerifyRows::Auto) {
      // DSpark's confidences are its own: its lanes' models start from its
      // prior.
      verifyBudget.emplace(model.draft.layout.dspark() ? VerifyBudget::kDSparkPrior : VerifyBudget::kPrior);
      if (model.expertStore()) {
        costLine.emplace(geometry.target.lanes, pricedClasses);
      } else if (drafts()) {
        stepCosts.emplace(geometry.target.lanes, pricedClasses, mostStepRows,
                          geometry.target.ffnKind == QwenFfnKind::SparseMoe, operators.betweenRowClasses(trellis));
        // Each measured width's measurement and level check must fit the pages of the startup runway.
        stepCosts->requireRunway(ExecutionLimits::decodeWarmupBlock,
                                 ExecutionLimits::runwayPages(value.kvPages.extentPages(), geometry.target.lanes,
                                                              value.kvPages.layout().blockPages()) /
                                     value.kvPages.layout().blockPages());
        stepCosts->recall(value.recalledStepCosts);
        for (const uint32_t lanes : measuredLanes)
          if (stepCosts->measured(lanes))
            logLine("Decode step costs of ", lanes, lanes == 1 ? " lane" : " lanes",
                    " as an earlier start measured them: ", stepCosts->text(lanes));
      }
    }
    admitDeferred = value.admitDeferred ? std::move(value.admitDeferred) : states.admission();
    rememberStepCosts = std::move(value.rememberStepCosts);
    if (states.stagingState().currentBytes)
      pools.push_back(&stateStagingPool);
    if (ExpertStore *store = model.expertStore())
      pools.push_back(&expertPool.emplace(*store));
    if (blockCache) {
      pools.push_back(&hotBlocksPool.emplace(*blockCache));
      pools.push_back(&stagingPool);
    }
    if (model.descriptor.hasVision()) {
      pools.push_back(&visionPool);
      pools.push_back(&embeddingsPool);
    }
    preparePolicyPipelines();
  }

  // Warmup selects greedily; compile the kernels of every other policy now, or the first such request stalls the
  // engine for them. The policy below reaches every selection kernel.
  void preparePolicyPipelines() const {
    const std::array<uint32_t, 1> end{};
    const ops::SamplingPolicy sampled{
        .topK = 0,
        .temperature = 1.0F,
        .topP = 0.95F,
        .constrained = true,
        .penalties = {1.1F, 0.5F, 0.5F},
        .minP = 0.05F,
        .thinkingCutoff = ops::ThinkingCutoff{.end = end},
        .excludedToken = 0};
    const std::array<uint32_t, 1> stateLane{};
    CommandGraph graph;
    sampling.addInitial(graph, {&sampled, 1}, samplingBuffers(1), laneRowsOf(1), geometry.target.stopTokens,
                        {penaltyTable, stateLane});
    backend.preparePipelines(graph.dispatches());
  }

  // Whether the model decodes with a draft, a DFlash2 draft or DSpark.
  [[nodiscard]] bool drafts() const noexcept { return draftModel || dsparkModel; }
  // The tokens DSpark proposes after a lane's anchor.
  [[nodiscard]] uint32_t dsparkBlock() const noexcept { return model.dspark->layout.blockSize; }

  Request &request(uint64_t id) {
    auto found = requests.find(id);
    if (found == requests.end())
      throw std::out_of_range("unknown request");
    return found->second;
  }

  static bool samplingEnabled(const Request &entry) noexcept {
    return samplingPolicy(entry).samples();
  }

  // Qwen3.5 M-RoPE: text advances one counter for all three axes. An image's rows spread over (t, h, w) from the
  // counter at its start, which then advances by max(merged height, merged width).
  std::array<uint32_t, 3> ropePosition(const Request &entry, uint64_t logical) const {
    if (sequentialImagePositions) {
      const auto position = static_cast<uint32_t>(logical);
      return {position, position, position};
    }
    int64_t delta = 0;
    for (const ImageState &image : entry.images) {
      const ImageSpan &span = image.span;
      if (logical < span.offset)
        break;
      const uint32_t mergedHeight = span.gridHeight / (2 * span.pool);
      const uint32_t mergedWidth = span.gridWidth / (2 * span.pool);
      const uint32_t start =
          static_cast<uint32_t>(static_cast<int64_t>(span.offset) + delta);
      if (logical < span.end()) {
        const uint32_t local = static_cast<uint32_t>(logical - span.offset);
        return {start, start + local / mergedWidth,
                start + local % mergedWidth};
      }
      delta += static_cast<int64_t>(std::max(mergedHeight, mergedWidth)) -
               static_cast<int64_t>(span.tokens);
    }
    const uint32_t position =
        static_cast<uint32_t>(static_cast<int64_t>(logical) + delta);
    return {position, position, position};
  }

  uint64_t embeddingBytes(const ImageSpan &span) const {
    return uint64_t{span.grid().mergedTokens()} *
           geometry.target.hiddenSize * sizeof(uint16_t);
  }

  uint64_t pixelBytes(const ImageSpan &span) const { return span.pixelBytes(model.descriptor.vision.patchSize); }

  static ImageKey imageKey(const ImageSpan &span) noexcept {
    return {span.digestLo, span.digestHi,     span.gridHeight, span.gridWidth,
            span.contentHeight, span.contentWidth, span.frames, span.pool};
  }

  // The rows of an identical image that something still holds, or null. A cached entry becomes the most recent.
  std::shared_ptr<ImageRows> findRows(const ImageSpan &span) {
    const auto found = imageRows.find(imageKey(span));
    std::shared_ptr<ImageRows> rows = found == imageRows.end() ? nullptr : found->second.lock();
    if (rows && rows->cached)
      embeddingCache.splice(embeddingCache.begin(), embeddingCache, *rows->cached);
    return rows;
  }

  // Keeps encoded rows as the cache's most recent and evicts the least recent past its limit. Rows count as Metal
  // allocates them, in whole pages, because that is what a reclaim frees.
  void retain(const std::shared_ptr<ImageRows> &rows) {
    if (rows->cached) {
      embeddingCache.splice(embeddingCache.begin(), embeddingCache, *rows->cached);
      return;
    }
    const uint64_t bytes = rows->embeddings.allocatedBytes();
    embeddingCache.push_front(rows);
    rows->cached = embeddingCache.begin();
    embeddingCacheBytes += bytes;
    while (!embeddingCache.empty() &&
           embeddingCacheBytes + heldRowsBytes(true) > kEmbeddingCacheBytes)
      static_cast<void>(uncache(std::prev(embeddingCache.end())));
  }

  // The bytes of the distinct rows that states in RAM hold.
  [[nodiscard]] uint64_t heldRowsBytes(bool uncachedOnly) const noexcept {
    uint64_t bytes = 0;
    for (auto hold = stateHolds.begin(); hold != stateHolds.end(); ++hold) {
      const std::shared_ptr<const HeldState> held = hold->lock();
      if (!held || (uncachedOnly && held->rows->cached))
        continue;
      const bool counted = std::any_of(
          stateHolds.begin(), hold, [&](const std::weak_ptr<const HeldState> &earlier) {
            const std::shared_ptr<const HeldState> other = earlier.lock();
            return other && other->rows == held->rows;
          });
      if (!counted)
        bytes += held->rows->embeddings.allocatedBytes();
    }
    return bytes;
  }

  // Makes a state whose boundary lies less than a page before an image's end own that image's rows, unless they
  // would exceed the cache's limit.
  std::shared_ptr<const CompositeState>
  holdStraddledRows(const Request &entry, uint64_t boundary,
                    std::shared_ptr<const CompositeState> state) {
    std::erase_if(stateHolds, [](const std::weak_ptr<const HeldState> &hold) {
      return hold.expired();
    });
    for (const ImageState &image : entry.images) {
      // The rows are still here: a command's states are held before it releases the images it finished.
      if (image.span.offset >= boundary || image.span.end() <= boundary)
        continue;
      if (image.span.end() - boundary >= kv::kPageTokens)
        break;
      const bool kept =
          image.rows->cached ||
          std::ranges::any_of(stateHolds, [&](const std::weak_ptr<const HeldState> &hold) {
            const std::shared_ptr<const HeldState> held = hold.lock();
            return held && held->rows == image.rows;
          });
      const uint64_t added = kept ? 0 : image.rows->embeddings.allocatedBytes();
      if (embeddingCacheBytes + heldRowsBytes(true) + added > kEmbeddingCacheBytes)
        break;
      auto held = std::make_shared<const HeldState>(HeldState{std::move(state), image.rows});
      stateHolds.push_back(held);
      return {held, held->state.get()};
    }
    return state;
  }

  // Returns the bytes the entry held.
  uint64_t uncache(std::list<std::shared_ptr<ImageRows>>::iterator entry) noexcept {
    const uint64_t bytes = (*entry)->embeddings.allocatedBytes();
    (*entry)->cached.reset();
    embeddingCache.erase(entry);
    embeddingCacheBytes -= bytes;
    ++counters.imageEmbeddingEvictions;
    return bytes;
  }

  void releaseLane(Request &entry) {
    if (replyDraft && replyDraft->requestId == entry.id)
      replyDraft.reset();
    if (entry.resultInvalid)
      states.clearDraftRings(entry.stateLane);
    settleStepAhead();
    states.releaseLane(entry.stateLane, entry.id);
    pageTableBindings[entry.stateLane] = {};
    if (blockCache)
      blockCache->releaseLane(entry.stateLane);
  }

  // The encoded images stay in the cache.
  void releaseImages(Request &entry) {
    for (const ImageState &image : entry.images) {
      if (image.rows && image.rows->encoded)
        retain(image.rows);
    }
    entry.images.clear();
  }

  [[nodiscard]] bool residentRequest(uint64_t id) const noexcept {
    const auto found = requests.find(id);
    return found != requests.end() && found->second.resident;
  }

  // Whether a resident prompt still uses the history's staging. Releasing it then would take pages that a command
  // between its passes streams into.
  [[nodiscard]] bool stagingHeld() const noexcept {
    return std::ranges::any_of(stagingRequests, [this](uint64_t id) {
      const auto holder = requests.find(id);
      return holder != requests.end() && holder->second.resident && !holder->second.promptComplete;
    });
  }

  // The other resident requests it was reserved for keep the staging too.
  [[nodiscard]] ModelMemoryAdmission reserveStaging(uint64_t requestId, uint32_t pages) {
    std::erase_if(stagingRequests, [this](uint64_t id) { return !residentRequest(id); });
    if (std::ranges::find(stagingRequests, requestId) == stagingRequests.end())
      stagingRequests.push_back(requestId);
    return historyStream->reserve(pages);
  }

  uint64_t releaseStaging() {
    stagingRequests.clear();
    return historyStream->releaseIdle();
  }

  // Gives the staging back once every request it was reserved for left. Releasing its extents needs a moment with
  // no command in flight.
  void releaseLeftStaging() {
    if (!historyStream || backend.commandInFlight())
      return;
    if (std::ranges::none_of(stagingRequests, [this](uint64_t id) { return residentRequest(id); }))
      static_cast<void>(releaseStaging());
  }

  // Puts the replaced encoder back when a step after the admission throws.
  struct VisionRollback final {
    Impl &runtime;
    std::shared_ptr<ops::ImageEncoder> previous;
    bool committed = false;
    ~VisionRollback() {
      if (!committed)
        runtime.vision = std::move(previous);
    }
  };

  // What a refused start matched, held so that the reclaim before its retry spares it.
  struct Matched final {
    std::vector<std::shared_ptr<ImageRows>> rows;
    std::shared_ptr<ops::ImageEncoder> encoder;
  };

  // A tower that cannot be read fails the start alone and is tried again at the next.
  StateAdmission loadVision(uint32_t stateLane) {
    const uint64_t bytes = model.images ? model.images->deferredBytes() : 0;
    if (!bytes)
      return laneAdmission(stateLane, {});
    const AwakeClock::time_point started = AwakeClock::now();
    if (!model.expertStore()->returnLoan(states.admission()))
      return laneAdmission(stateLane, metal::AllocationFailure::EngineBudget);
    metal::AllocationResult loaded;
    try {
      loaded = model.images->loadDeferred(admitDeferred);
    } catch (const metal::MetalBackendError &) {
      throw;
    } catch (const std::runtime_error &error) {
      logLine("Vision tower not loaded, its request fails: ", error.what());
      return {{}, StateFailure::VisionUnreadable};
    }
    if (loaded)
      logLine("Vision tower loaded for the first image, ", bytes >> 20, " MiB in ",
              std::chrono::duration_cast<std::chrono::milliseconds>(AwakeClock::now() - started).count(), " ms.");
    return laneAdmission(stateLane, loaded);
  }

  // Allocates a request's lane, its unshared image buffers and any larger encoder in one admission, so a denial
  // builds nothing. A new encoder covers more patches than the one it replaces, so waiting images still fit.
  StateAdmission activate(const ModelRequest &request, uint32_t stateLane,
                          std::vector<ImageState> &images) {
    if (request.images.empty())
      return laneAdmission(stateLane, states.tryActivateLane(stateLane, request.id));
    // The engine rejects image requests at submission when there is no vision.
    if (!model.descriptor.hasVision())
      throw std::logic_error("image request reached a model without vision");
    std::erase_if(imageRows, [](const auto &entry) { return entry.second.expired(); });
    std::vector<ImageState> staged;
    staged.reserve(request.images.size());
    std::vector<std::shared_ptr<ImageRows>> shared;
    uint64_t bytes = 0;
    // The patches of the largest staged image that still needs its encode.
    uint32_t encodePatches = 0;
    for (const ImageSpan &span : request.images) {
      if (span.end() <= request.restoredTokens) {
        staged.push_back({span, nullptr});
        continue;
      }
      // The engine refuses such a request before it starts.
      if (span.pixelsOmitted)
        throw std::logic_error("an image without its pixels lies past the restored prefix");
      // Registered now so that a repeated placement shares them; the admission allocates their buffers.
      std::shared_ptr<ImageRows> rows = findRows(span);
      if (!rows) {
        rows = std::make_shared<ImageRows>();
        rows->key = imageKey(span);
        imageRows.insert_or_assign(rows->key, rows);
        // In whole pages, as Metal allocates them and the image cache counts them.
        bytes += alignUp(pixelBytes(span)) + alignUp(embeddingBytes(span));
      } else if (rows->embeddings && std::ranges::find(shared, rows) == shared.end()) {
        shared.push_back(rows);
      }
      if (!rows->encoded)
        encodePatches = std::max(encodePatches, span.gridHeight * span.gridWidth);
      staged.push_back({span, std::move(rows)});
    }
    if (encodePatches)
      if (const StateAdmission loaded = loadVision(stateLane); !loaded.granted())
        return loaded;
    const uint64_t encoderBytes =
        encodePatches && !(vision && vision->maximumPatches() >= encodePatches)
            ? ops::ImageEncoder::scratchBytes(model.vision.tensors.layout, encodePatches)
            : 0;
    std::shared_ptr<ops::ImageEncoder> encoder;
    const uint8_t *pixels = request.imagePixels.data();
    const auto allocate = [&] {
      if (encoderBytes) {
        encoder = ops::ImageEncoder::make(backend, model.vision.tensors, encodePatches);
      }
      for (ImageState &image : staged) {
        const ImageSpan &span = image.span;
        if (image.rows && !image.rows->embeddings) {
          ImageRows &rows = *image.rows;
          rows.pixels = backend.allocateBuffer(
              pixelBytes(span), BufferStorage::Shared, "image pixels");
          std::memcpy(contents<uint8_t>(rows.pixels, "image pixels"), pixels,
                      static_cast<size_t>(pixelBytes(span)));
          rows.embeddings = backend.allocateBuffer(
              embeddingBytes(span), BufferStorage::Private, "image embeddings");
        }
        pixels += span.carriedPixelBytes(model.descriptor.vision.patchSize);
      }
    };
    StateAdmission admission = laneAdmission(
        stateLane, states.tryActivateLane(stateLane, request.id, encoderBytes + bytes, allocate));
    if (!admission.granted()) {
      admission.held = std::make_shared<const Matched>(
          Matched{std::move(shared), encodePatches && !encoderBytes ? vision : nullptr});
      return admission;
    }
    if (encoder)
      vision = std::move(encoder);
    counters.imageEmbeddingReuses += shared.size();
    images = std::move(staged);
    return admission;
  }

  // Prices a start's images with none held or encoded, a repeated image once.
  uint64_t imageStartBytes(const ModelRequest &request) const {
    std::vector<ImageKey> seen;
    uint64_t bytes = 0;
    uint32_t encodePatches = 0;
    for (const ImageSpan &span : request.images) {
      if (span.end() <= request.restoredTokens || std::ranges::find(seen, imageKey(span)) != seen.end())
        continue;
      seen.push_back(imageKey(span));
      bytes += alignUp(pixelBytes(span)) + alignUp(embeddingBytes(span));
      encodePatches = std::max(encodePatches, span.gridHeight * span.gridWidth);
    }
    return encodePatches ? bytes + ops::ImageEncoder::scratchBytes(model.vision.tensors.layout, encodePatches)
                         : bytes;
  }

  // Whether the vision arena can go: no image waits for its encode.
  [[nodiscard]] bool visionIdle() const noexcept {
    return std::ranges::none_of(imageRows, [](const auto &entry) {
      const std::shared_ptr<ImageRows> rows = entry.second.lock();
      return rows && !rows->encoded;
    });
  }

  // Whether the item's rows reach the image, which is not encoded.
  static bool awaits(const BatchItem &item, const ImageState &image) noexcept {
    return image.rows && !image.rows->encoded && image.span.offset < item.promptOffset + item.tokenCount &&
           image.span.end() > item.promptOffset;
  }

  // Writes the encoded image rows over the chunk's placeholders. Returns those runs, which a target that norms its
  // embedding rows must leave alone.
  std::vector<QwenTargetImageRows> addImageRows(CommandGraph &graph, const Request &entry, const ModelBatchItem &item,
                                                const MetalBuffer &hidden, uint32_t rowBegin) const {
    std::vector<QwenTargetImageRows> written;
    const uint64_t chunkBegin = item.logicalPosition;
    const ops::VisionLayout &layout = model.vision.tensors.layout;
    const uint32_t width = layout.outputHiddenSize;
    for (const ImageState &image : entry.images)
      for (const ImageRun &run : imageRuns(image.span, layout.rowBreaks, chunkBegin, chunkBegin + item.tokenCount)) {
        if (!image.rows)
          throw std::logic_error("prefill reached an image its activation left out");
        if (!image.rows->encoded)
          throw std::logic_error("prefill reached an image that is not encoded");
        written.push_back({rowBegin + static_cast<uint32_t>(run.token - chunkBegin), run.rows});
        ops::RowCopy::add(graph, image.rows->embeddings, {run.row, width, 0}, hidden,
                          {written.back().begin, width, 0, geometry.target.residualElement()}, run.rows, width);
      }
    return written;
  }

  [[nodiscard]] LaneTables laneTables(uint32_t stateLane) const {
    return {laneTableViews.at(stateLane), decodeArena->get(stateLane, DecodeTensor::IndexTable)};
  }

  [[nodiscard]] LaneTables synchronizedTables(Request &entry,
                                              const ModelBatchItem &item) {
    if (entry.stateLane >= pageTableBindings.size())
      throw std::out_of_range("request state lane is outside page tables");
    if (item.pageTable.empty() ||
        item.pageTable.size() > kMaximumPageTableEntries) {
      throw std::invalid_argument("request page table has invalid length");
    }
    if (!item.pageTableRevision)
      throw std::invalid_argument("request page table has no revision");
    if (item.windowTables.size() + 1 != kvPages.layout().blockPages() ||
        std::ranges::any_of(item.windowTables,
                            [&](const std::vector<uint32_t> &table) { return table.size() != item.pageTable.size(); }))
      throw std::invalid_argument("request window tables do not match its blocks' window units");
    PageTableBinding &binding = pageTableBindings[entry.stateLane];
    const LaneTables tables = laneTables(entry.stateLane);
    // Rewrite every entry unless the tables hold this revision of this request or the one before it.
    const auto size = static_cast<uint32_t>(item.pageTable.size());
    uint32_t first = 0;
    if (binding.requestId == entry.id) {
      if (binding.revision == item.pageTableRevision)
        first = size;
      else if (binding.revision + 1 == item.pageTableRevision)
        first = std::min(item.pageTableFirstChanged, size);
    }
    if (first < size) {
      kvPages.writeEntries(item.pageTable, first, tables.pages.front());
      for (uint32_t table = 0; table < item.windowTables.size(); ++table)
        kvPages.writeEntries(item.windowTables[table], first, tables.pages[1 + table]);
      if (tables.index)
        kvPages.writeIndexEntries(item.pageTable, first, tables.index);
    }
    binding = {entry.id, item.pageTableRevision};
    return tables;
  }

  // Whether some page of the item holds only its index, so its K/V must be read back.
  static bool readsSpilledKv(const ModelBatchItem &item) noexcept {
    return item.pageSources && item.pageSources->indexPages();
  }

  template <class Reader> static Reader &spilledReader(Reader *reader) {
    if (!reader) throw std::logic_error("a command reads spilled K/V on a runtime without its readers");
    return *reader;
  }

  // Null reads unless a lane's pages hold only their index.
  [[nodiscard]] std::shared_ptr<SpilledKvReads> decodeReads(std::span<const ModelBatchItem> items) const {
    if (std::ranges::none_of(items, readsSpilledKv))
      return std::make_shared<SpilledKvReads>();
    std::vector<std::shared_ptr<const KvPageSources>> lanes;
    for (const ModelBatchItem &item : items)
      lanes.push_back(item.pageSources);
    return std::make_shared<SpilledKvReads>(spilledReader(blockCache), std::move(lanes),
                                            decodeArena->batchSlice(DecodeTensor::Locations,
                                                                    static_cast<uint32_t>(items.size())));
  }

  // Null reads unless a lane's history holds pages of only an index; one lane of a command at most may have them.
  [[nodiscard]] std::shared_ptr<SpilledKvReads> prefillReads(std::span<const ModelBatchItem> items,
                                                             QwenPrefillLayers layers) {
    const auto streamed = std::ranges::find_if(items, readsSpilledKv);
    if (streamed == items.end())
      return std::make_shared<SpilledKvReads>();
    const uint64_t end = streamed->logicalPosition + streamed->tokenCount;
    return std::make_shared<SpilledKvReads>(
        spilledReader(historyStream), static_cast<uint32_t>(streamed - items.begin()), streamed->pageSources,
        static_cast<uint32_t>(kv::pagesOf(end)),
        laneTables(request(streamed->requestId).stateLane).pages.front(), kvPages.layers(),
        AttentionLayers{geometry.target.attentionLayersBefore(layers.first),
                        geometry.target.attentionLayersBefore(layers.end)});
  }

  // Must run before anything of the command is encoded or written.
  void requireCommand(const BatchPlan &plan, std::span<const ModelBatchItem> items) const {
    if (const std::optional<std::string_view> broken = commandViolation(limits, plan, items))
      throw std::invalid_argument(std::string(*broken));
  }

  [[nodiscard]] CommandLimits limitsWith(const ops::AneFfn *split) const noexcept {
    CommandLimits result = splash::model::commandLimits(geometry, split ? split->minimumRows() : 0);
    if (const ExpertStore *store = model.expertStore()) result.expertLoads = store->commandLoads();
    return result;
  }
  // The layers this pass of a prefill command runs: an even share of what is left.
  [[nodiscard]] QwenPrefillLayers passLayers(const BatchPlan &plan) const noexcept {
    const LayerRange layers = splash::model::passLayers(plan.layer, plan.passes - plan.pass, limits.layers);
    return {layers.first, layers.end, plan.lead};
  }

  // The RoPE tables of a command's target rows and its draft's. A model
  // without a draft has no draft tables, whose buffers have no bytes, which
  // no dispatch binds: the kernel writes none, binding the target's in their
  // place.
  void addRopeTables(CommandGraph &graph, MetalBuffer targetPositions,
                     uint32_t targetRows, MetalBuffer draftPositions,
                     uint32_t draftRows, MetalBuffer targetCos,
                     MetalBuffer targetSin, MetalBuffer draftCos,
                     MetalBuffer draftSin) const {
    // A target without RoPE builds no target tables, its draft's alone. A model without a DFlash2 draft has no draft
    // tables, whose buffers have no bytes: the kernel writes none, binding the target's in their place.
    const uint32_t rotatedRows = geometry.target.rotaryPairs ? targetRows : 0;
    MetalBuffer targetFrequencies = prefillArena->get(PrefillTensor::TargetInverseFrequencies);
    MetalBuffer draftFrequencies = prefillArena->get(PrefillTensor::DraftInverseFrequencies);
    if (!draftModel) {
      draftFrequencies = targetFrequencies;
      draftCos = targetCos;
      draftSin = targetSin;
      draftRows = 0;
    }
    if (!rotatedRows && !draftRows) return;
    ops::RoPE::addTables(
        graph, std::move(targetPositions), std::move(draftPositions),
        std::move(targetFrequencies), std::move(draftFrequencies),
        std::move(targetCos), std::move(targetSin), std::move(draftCos),
        std::move(draftSin),
        {.target_rows = rotatedRows,
         .draft_rows = draftRows,
         .target_scale = geometry.target.ropeScaling.attentionFactor()},
        kPrefillRows, geometry.target.rotaryPairs);
  }

  // A constrained lane keeps its final prompt row, at its lane's row of Hidden0, until its first mask arrives.
  void captureFinalHidden(Request &entry, uint32_t lane) const {
    const uint8_t *source =
        contents<uint8_t>(decodeArena->rows(TargetTensor::Hidden0, {lane, 1}), "target final hidden source");
    entry.finalTargetHidden.assign(source, source + streamRowBytes());
  }

  [[nodiscard]] uint64_t streamRowBytes() const noexcept {
    return uint64_t{geometry.target.hiddenSize} * ops::elementBytes(geometry.target.residualElement());
  }

  static std::vector<DispatchDraftCaptureSpan>
  activeDraftCaptures(const Request &entry, const ModelBatchItem &item) {
    if (!entry.draftContextPlan) {
      throw std::logic_error("prefill request has no draft context plan");
    }
    const uint64_t next = item.logicalPosition + item.tokenCount;
    return draftCaptureSpansForDispatch(
        *entry.draftContextPlan, static_cast<uint32_t>(item.logicalPosition),
        static_cast<uint32_t>(next));
  }

  static uint32_t captureRows(const std::vector<DispatchDraftCaptureSpan> &captures) {
    uint32_t rows = 0;
    for (const DispatchDraftCaptureSpan &capture : captures)
      rows += capture.absoluteEnd - capture.absoluteBegin;
    return rows;
  }

  // The lengths once the draft ring takes rows [begin, end), which must continue it unless `reset`. The context
  // window stays current only if it was and these rows are kept in it (`windowed`).
  static QwenLogicalLengths
  advanceDraftContext(const QwenLogicalLengths &previous, uint64_t targetTokens,
                      uint64_t begin, uint64_t end, bool reset, bool windowed) {
    if (!reset && (!previous.draftLength || previous.draftEnd() != begin))
      throw std::logic_error("draft capture does not continue the draft ring");
    const uint64_t combined = (reset ? 0 : previous.draftLength) + (end - begin);
    QwenLogicalLengths next = previous;
    next.targetTokens = targetTokens;
    next.draftLength =
        static_cast<uint32_t>(std::min<uint64_t>(combined, kDraftCacheStride));
    next.draftBase = end - next.draftLength;
    if (windowed && (reset || previous.hasCurrentContextWindow()))
      next.windowEnd = end;
    return next;
  }

  // Only a constrained lane's selections read its mask rows.
  std::span<uint32_t> constraintMasks(uint32_t lane) const {
    const MetalBuffer masks =
        decodeArena->get(lane, DecodeTensor::ConstraintMasks);
    return {contents<uint32_t>(masks, "constraint masks"),
            masks.sizeBytes() / sizeof(uint32_t)};
  }

  void uploadConstraintMasks(uint32_t lane,
                             std::span<const uint32_t> masks) const {
    const std::span<uint32_t> rows = constraintMasks(lane);
    if (masks.size() > rows.size())
      throw std::invalid_argument("constraint mask exceeds decode arena");
    std::ranges::copy(masks, rows.begin());
  }

  // A constrained lane whose mask was abandoned admits every token.
  void admitEveryToken(uint32_t lane) const {
    std::ranges::fill(constraintMasks(lane),
                      std::numeric_limits<uint32_t>::max());
  }

  static ops::SamplingPenalties samplingPenalties(const Request &entry) noexcept {
    return {entry.sampling.repetitionPenalty, entry.sampling.presencePenalty,
            entry.sampling.frequencyPenalty};
  }

  // The position in its text of the token a request's next cycle selects, by which its noise is drawn.
  static uint64_t selectedPosition(const Request &entry) noexcept {
    return entry.tokens.size() + entry.pendingToken.has_value();
  }

  // The policy of a request's next cycle, or of the one that selects the token at `selects`, encoded before the cycles
  // ahead of it ended (encodeRestAhead).
  static ops::SamplingPolicy samplingPolicy(const Request &entry, std::optional<uint64_t> selects = {}) noexcept {
    ops::SamplingPolicy policy{entry.sampling.topK,
                               entry.sampling.temperature,
                               entry.sampling.topP,
                               entry.constraint == ConstraintMode::TokenMask,
                               (entry.flags & RequestIgnoreEndOfSequence) != 0 ||
                                   thinksStrictly(entry.thinking, entry.flags),
                               samplingPenalties(entry),
                               entry.sampling.minP};
    thinkingPolicy(policy, entry.thinking, entry.flags, entry.constraint, entry.tokens, entry.pendingToken);
    policy.noise = ops::samplingNoise(entry.sampling.seed, selects.value_or(selectedPosition(entry)));
    return policy;
  }

  // Empty where the head reads `rows` whole or one of the lanes' selections reads every logit.
  ops::HeadRanks headRanks(std::span<Request *const> entries, uint32_t rows) const {
    std::array<ops::SamplingPolicy, kLaneCount> policies{};
    for (size_t lane = 0; lane < entries.size(); ++lane) policies[lane] = samplingPolicy(*entries[lane]);
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (capturingTargetLogits) return {};
#endif
    const uint32_t most = ops::Sampling::ranks(std::span(policies).first(entries.size()));
    if (!most || !targetModel->vocabularyProjection().ranks(rows)) return {};
    return {decodeArena->all(DecodeTensor::HeadRanks), most, geometry.target.tokens()};
  }
  ops::SamplingBuffers samplingBuffers(uint32_t lanes) const {
    auto d = [&](DecodeTensor tensor) {
      return decodeArena->batchSlice(tensor, lanes);
    };
    return {d(DecodeTensor::Logits),
            d(DecodeTensor::TargetPartialMasses),
            d(DecodeTensor::TargetVocabularyRows),
            d(DecodeTensor::ConstraintMasks),
            d(DecodeTensor::OutputTokens),
            d(DecodeTensor::ArgmaxValues),
            d(DecodeTensor::ArgmaxIndices),
            d(DecodeTensor::InputTokens),
            d(DecodeTensor::TreeRows),
            d(DecodeTensor::LaneLayout),
            d(DecodeTensor::CutoffTokens)};
  }

  // A completed cycle's retained tokens of the lane, from its first row.
  const uint32_t *retainedTokens(const DecodeLaneResult &lane) const {
    return contents<uint32_t>(decodeArena->all(DecodeTensor::OutputTokens),
                              "target output tokens") +
           lane.rows.first;
  }

  // The lane's rows of the last command that selected.
  ops::LaneRows laneRows(uint32_t lane) const {
    const ops::LaneRows rows = *contents<ops::LaneRows>(decodeArena->get(lane, DecodeTensor::LaneLayout), "lane rows");
    if (!rows.rows || rows.rows > ExecutionLimits::targetVerifyRows ||
        uint64_t{rows.first} + rows.rows > geometry.target.stepRows())
      throw std::runtime_error("draft selector produced invalid lane rows");
    return rows;
  }

  std::span<uint32_t> penaltyWords(uint32_t stateLane) const {
    return {contents<uint32_t>(
                decodeArena->get(stateLane, DecodeTensor::PenaltyState),
                "penalty words"),
            geometry.target.vocabularySize};
  }

  // Rebuilds the penalty words when a request takes a state lane, before any command reads them.
  void bindPenalties(const Request &entry,
                     std::span<const uint32_t> history) const {
    const ops::SamplingPenalties penalties = samplingPenalties(entry);
    if (!penalties.active())
      return;
    ops::Sampling::rebuildPenaltyWords(penaltyWords(entry.stateLane), history,
                                       entry.generatedTokens,
                                       entry.pendingToken,
                                       penalties.repetition != 1.0F);
  }

  // The one place a selected token becomes the pending anchor. `tokens` are one step's selections in order, the
  // new anchor last. Call between the command that selected them and the next that reads the lane's words.
  void commitSelected(Request &entry, std::span<const uint32_t> tokens) {
    if (tokens.empty())
      throw std::logic_error("no selected token to commit");
    if (samplingPenalties(entry).active())
      ops::Sampling::countPenaltyTokens(penaltyWords(entry.stateLane), tokens);
    commitThinking(entry.thinking, entry.flags, entry.constraint, entry.tokens, entry.pendingToken, tokens);
    // The index already holds the previous anchor.
    if (entry.pendingToken) entry.tokens.push_back(*entry.pendingToken);
    entry.tokens.insert(entry.tokens.end(), tokens.begin(), tokens.end() - 1);
    entry.pendingToken = tokens.back();
    entry.lookup.append(tokens);
  }

  // Indexes the request's tokens through `end` while the GPU runs that chunk; a chunk run again adds nothing.
  // Requests that never reach a decode cycle are not indexed.
  static void followPrompt(Request &entry, uint64_t end) {
    if (!entry.scoreTokens.empty() || entry.maxNewTokens < 2)
      return;
    LookupIndex &index = entry.lookup;
    const size_t held = index.tokens().size();
    if (held < end)
      index.append(std::span(entry.tokens).subspan(held, end - held));
    if (end == entry.tokens.size() && entry.pendingToken && index.tokens().size() == end)
      index.append({&*entry.pendingToken, 1});
  }

  // A token outside the vocabulary is the kernels' sentinel for a row with no selectable logit; it fails the lane,
  // not the batch. The k-th set bit of `path`, from logits row `first`, is the row that selected token k.
  [[nodiscard]] std::string invalidSelection(std::span<const uint32_t> tokens, uint32_t first,
                                             uint32_t path) const {
    const auto found = std::ranges::find_if(tokens, [&](uint32_t token) {
      return token >= geometry.target.vocabularySize;
    });
    if (found == tokens.end())
      return {};
    for (auto earlier = found - tokens.begin(); earlier > 0; --earlier)
      path &= path - 1;
    const uint32_t vocabulary = geometry.target.vocabularySize;
    const std::span<const float> row(
        contents<float>(decodeArena->all(DecodeTensor::Logits), "unselectable logits") +
            (uint64_t{first} + std::countr_zero(path)) * vocabulary,
        vocabulary);
    uint32_t nan = 0, positive = 0, negative = 0;
    for (const float logit : row) {
      nan += std::isnan(logit);
      positive += logit == std::numeric_limits<float>::infinity();
      negative += logit == -std::numeric_limits<float>::infinity();
    }
    return "target logits had no selectable token: " + std::to_string(nan) +
           " NaN, " + std::to_string(positive) + " +inf and " +
           std::to_string(negative) + " -inf of " + std::to_string(vocabulary);
  }

  // Its final prompt row is at its lane's row of Hidden0. A score lane needs only the logits.
  struct InitialSelection final {
    Request *entry = nullptr;
    uint32_t lane = 0;
    bool select = false;
  };

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  // While capturing, copies the logits the forward left for each batch lane, before the policy changes them.
  void encodeTargetLogitsCapture(CommandGraph &graph, uint32_t lanes, bool verify) {
    if (!capturingTargetLogits)
      return;
    graph.host([this, lanes, verify] {
      const uint64_t vocabulary = geometry.target.vocabularySize;
      const float *logits = contents<float>(decodeArena->all(DecodeTensor::Logits), "logits");
      capturedTargetLogits.resize(lanes);
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        const ops::LaneRows rows = verify ? laneRows(lane) : ops::LaneRows{lane, 1};
        const float *first = logits + rows.first * vocabulary;
        capturedTargetLogits[lane].assign(first, first + rows.rows * vocabulary);
      }
    });
  }
#endif

  // Runs the LM head over row `lane` of every lane and selects the first token of each selecting lane. Upload
  // constrained lanes' masks first.
  void encodeInitialSelections(CommandGraph &graph,
                               std::span<const InitialSelection> lanes,
                               uint32_t width) {
    targetModel->addHeadBatch(graph, decodeArena->lanesRows(TargetTensor::Hidden0, decodeArena->lanes()),
                             decodeArena->all(DecodeTensor::FinalHidden),
                             decodeArena->all(DecodeTensor::Logits), width,
                             decodeArena->linearScratch());
    if (std::ranges::none_of(lanes, &InitialSelection::select))
      return;
    std::array<ops::SamplingPolicy, kLaneCount> policies{};
    std::array<uint32_t, kLaneCount> stateLanes{};
    for (const InitialSelection &lane : lanes) {
      if (!lane.select)
        continue;
      policies[lane.lane] = samplingPolicy(*lane.entry);
      stateLanes[lane.lane] = lane.entry->stateLane;
    }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    encodeTargetLogitsCapture(graph, width, false);
#endif
    sampling.addInitial(graph, std::span(policies).first(width),
                        samplingBuffers(width), laneRowsOf(width),
                        geometry.target.stopTokens,
                        {penaltyTable, std::span(stateLanes).first(width)});
  }

  uint32_t initialToken(uint32_t lane) const {
    return *contents<uint32_t>(decodeArena->rows(DecodeTensor::OutputTokens, {lane, 1}), "initial tokens");
  }

  // Selects constrained lanes' first tokens from their held final prompt rows, under the masks they were given.
  std::unique_ptr<ModelBatchTicket>
  submitInitialSelection(std::span<const ModelBatchItem> items,
                         std::function<void()> completion) {
    const uint32_t width = static_cast<uint32_t>(items.size());
    std::array<InitialSelection, kLaneCount> selections{};
    for (uint32_t lane = 0; lane < width; ++lane) {
      Request &entry = request(items[lane].requestId);
      if (entry.decodeStage != DecodeStage::ApplyInitialMask ||
          entry.pendingToken ||
          entry.maskWords.size() != geometry.maskWords() ||
          entry.finalTargetHidden.size() != streamRowBytes()) {
        throw std::logic_error("initial selection state is invalid");
      }
      std::ranges::copy(entry.finalTargetHidden,
                        contents<uint8_t>(decodeArena->rows(TargetTensor::Hidden0, {lane, 1}),
                                          "final prompt hidden"));
      uploadConstraintMasks(lane, entry.maskWords);
      selections[lane] = {&entry, lane, true};
    }
    CommandGraph graph;
    encodeInitialSelections(graph, std::span(selections).first(width), width);
    CommandTicket command =
        backend.submitCommandAsync(graph.command(), std::move(completion));
    auto finish = [this, selections, width](CommandTiming) {
      std::vector<ModelStepResult> results;
      results.reserve(width);
      for (const InitialSelection &selection :
           std::span(selections).first(width)) {
        Request &entry = *selection.entry;
        ModelStepResult &result = results.emplace_back();
        result.requestId = entry.id;
        const uint32_t token = initialToken(selection.lane);
        // A failed selection leaves no anchor: the engine ends the request before any output.
        result.failure = invalidSelection({&token, 1}, selection.lane, 1);
        if (!result.failure.empty()) {
          entry.resultInvalid = true;
          continue;
        }
        commitSelected(entry, {&token, 1});
        keepGrammarChain(entry, 0, token);
        entry.maskWords.clear();
        entry.finalTargetHidden.clear();
        entry.decodeStage = DecodeStage::Regular;
        emitTerminalAnchor(entry, result);
      }
      return results;
    };
    // It runs no layer.
    return std::make_unique<DeferredMetalTicket>(std::move(command), std::move(finish), WorkCount({}, nullptr));
  }

  ChunkedPrefillParams chunkParams(uint64_t logicalPosition, uint32_t rows, std::span<const uint32_t> pages) const {
    return ops::PagedAttention::chunkParams(logicalPosition, rows, static_cast<uint32_t>(pages.size()));
  }

  // A state a lane's prefill command captures, after `row` rows of its chunk. For one `atEnd` the command writes only
  // the codes; the completion copies the rest from the lane.
  struct PrefillStateCapture final {
    QwenStateReservation *reservation = nullptr;
    uint32_t row = 0;
    bool atEnd = false;
    QwenLogicalLengths lengths;
  };

  // A lane's rows in one chunk of a prefill command. `rowBegin` and `captureBegin` place its rows and its draft
  // context rows among the chunk's.
  struct PrefillSequence final {
    Request *entry = nullptr;
    ModelBatchItem part;
    uint32_t lane = 0;
    uint32_t rowBegin = 0;
    uint32_t captureBegin = 0;
    ChunkedPrefillParams chunk;
    LaneTables tables;
    std::vector<DispatchDraftCaptureSpan> captures;
    std::vector<PrefillStateCapture> stateCaptures;
  };

  // At most kPrefillRows rows, its lanes' in lane order, in the prefill arena's place of its index.
  struct PrefillChunk final {
    std::vector<PrefillSequence> sequences;
    uint32_t rows = 0;
    uint32_t capturedRows = 0;
  };

  MetalBuffer prefillOutputRow(const MetalBuffer &tensor, uint32_t row) const {
    const uint64_t bytes = streamRowBytes();
    return backend.view(tensor, row * bytes, bytes);
  }

  // The states a part of a lane's command captures, each with the lengths a command ending there would commit; the
  // lane's last part ends at `commandEnd`. Throws, before anything is submitted, unless each is page-aligned with the
  // whole draft window.
  std::vector<PrefillStateCapture>
  stateCaptures(const ModelBatchItem &item, const std::vector<DispatchDraftCaptureSpan> &draftCaptures,
                const QwenLogicalLengths &lengths, uint64_t commandEnd) const {
    std::vector<PrefillStateCapture> result;
    result.reserve(item.stateCaptures.size());
    const uint64_t end = item.logicalPosition + item.tokenCount;
    uint64_t previous = item.logicalPosition;
    for (const StateCapture &capture : item.stateCaptures) {
      auto *reservation = dynamic_cast<QwenStateReservation *>(capture.reservation.get());
      if (!reservation || capture.tokens <= previous || capture.tokens > end)
        throw std::invalid_argument("invalid prefill state capture");
      QwenLogicalLengths captured = lengths;
      captured.targetTokens = capture.tokens;
      for (const DispatchDraftCaptureSpan &span : draftCaptures)
        if (span.absoluteBegin < capture.tokens)
          captured = advanceDraftContext(captured, capture.tokens, span.absoluteBegin,
                                         std::min(span.absoluteEnd, capture.tokens),
                                         span.resetDraftState, true);
      states.validateLengths(captured, true);
      result.push_back({reservation, static_cast<uint32_t>(capture.tokens - item.logicalPosition),
                        capture.tokens == commandEnd, captured});
      previous = capture.tokens;
    }
    return result;
  }

  // Seals the states a lane's completed command captured. Call before the command releases the images it
  // finished: a state may hold their rows.
  std::vector<std::shared_ptr<const CompositeState>>
  sealStates(const Request &entry, std::span<const PrefillStateCapture> captures) {
    std::vector<std::shared_ptr<const CompositeState>> sealed;
    sealed.reserve(captures.size());
    for (const PrefillStateCapture &capture : captures) {
      if (capture.atEnd)
        states.copyBeside(entry.stateLane, *capture.reservation);
      sealed.push_back(holdStraddledRows(entry, capture.lengths.targetTokens,
                                         states.seal(*capture.reservation, capture.lengths)));
    }
    return sealed;
  }

  // Checks that the lane's state ends exactly where the item starts.
  Request &prefillLane(const ModelBatchItem &item) {
    Request &entry = request(item.requestId);
    if (item.logicalPosition > entry.promptTokens || item.tokenCount > entry.promptTokens - item.logicalPosition ||
        !entry.resident)
      throw std::invalid_argument("invalid Qwen prefill item");
    const QwenLaneMetadata &metadata = states.metadata(entry.stateLane);
    if (metadata.requestId != entry.id || metadata.lengths.targetTokens != item.logicalPosition)
      throw std::logic_error("prefill state length is not exact");
    if (metadata.pendingPath) throw std::logic_error("prefill lane has decoded rows pending");
    // The target may read the item's tokens from the request's history.
    if (entry.tokens.size() < entry.promptTokens ||
        !std::ranges::equal(item.inputTokens, std::span(entry.tokens).subspan(item.logicalPosition, item.tokenCount)))
      throw std::logic_error("prefill tokens are not the request's history");
    return entry;
  }

  void writePromptRows(const Request &entry, const ModelBatchItem &item, uint32_t row, uint32_t chunk = 0) {
    auto *tokens = contents<uint32_t>(prefillArena->get(PrefillTensor::InputTokens, chunk), "prefill input tokens");
    auto *positions =
        contents<uint32_t>(prefillArena->get(PrefillTensor::TargetPositions, chunk), "target RoPE positions");
    for (uint32_t index = 0; index < item.tokenCount; ++index) {
      const uint32_t token = item.inputTokens[index];
      if (token >= geometry.target.vocabularySize) throw std::invalid_argument("prompt token is out of vocabulary");
      tokens[row + index] = token;
      const std::array<uint32_t, 3> rotary = ropePosition(entry, item.logicalPosition + index);
      std::copy(rotary.begin(), rotary.end(), positions + (uint64_t{row} + index) * 3);
    }
  }

  // What the target may read of a request beyond a step's rows.
  QwenTargetRequest targetRequest(const Request &entry) const {
    return {entry.tokens, [this, &entry](uint64_t logical) { return ropePosition(entry, logical); }};
  }

  // The states captured before a sequence's last row; one at its end takes the state the sequence writes.
  static std::vector<QwenTargetStateCapture> insideStateCaptures(std::span<const PrefillStateCapture> captures,
                                                                 uint32_t rows) {
    std::vector<QwenTargetStateCapture> inside;
    for (const PrefillStateCapture &capture : captures) {
      if (capture.row == rows) continue;
      const GdnParityBuffers &cell = capture.reservation->buffers().gdn->buffers();
      inside.push_back({capture.row, cell.convolutionLayers, cell.recurrentLayers, cell.auxiliary});
    }
    return inside;
  }

  // Splits a prefill command's items into chunks, each from the first chunk with room on, and writes the chunks'
  // tokens and positions into their arena slots.
  std::vector<PrefillChunk> preparePrefill(std::span<const ModelBatchItem> items, std::span<Request *> entries,
                                           bool begins) {
    std::vector<PrefillChunk> chunks(1);
    // A chunk may end only after whole attention tiles of a lane that runs past it. Under the ANE split the first
    // chunk instead ends at the split's first step, wherever that cuts a lane.
    uint32_t rows = 0;
    for (const ModelBatchItem &item : items) rows += item.tokenCount;
    uint32_t room = aneFfn ? aneFfn->firstStepRows(rows) : kPrefillRows;
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const ModelBatchItem &item = items[lane];
      Request &entry = prefillLane(item);
      // No pass writes the lane's current cell, so the first one's clear holds for all.
      if (begins && item.logicalPosition == 0) states.clearForColdStart(entry.stateLane);
      entries[lane] = &entry;
      const LaneTables tables = synchronizedTables(entry, item);
      const uint64_t end = item.logicalPosition + item.tokenCount;
      QwenLogicalLengths lengths = states.metadata(entry.stateLane).lengths;
      size_t nextCapture = 0;
      for (uint32_t offset = 0; offset < item.tokenCount;) {
        if (!room) {
          chunks.emplace_back();
          room = kPrefillRows;
        }
        const uint32_t left = item.tokenCount - offset;
        const uint32_t partRows = aneFfn ? std::min(room, left) : chunkPartRows(room, left);
        room = partRows < left ? 0 : room - partRows;
        if (!partRows) continue;
        PrefillChunk &chunk = chunks.back();
        PrefillSequence &sequence = chunk.sequences.emplace_back();
        ModelBatchItem &part = sequence.part;
        part = item;
        part.logicalPosition = item.logicalPosition + offset;
        part.tokenCount = partRows;
        part.inputTokens = item.inputTokens.subspan(offset, part.tokenCount);
        part.stateCaptures.clear();
        const uint64_t partEnd = part.logicalPosition + part.tokenCount;
        while (nextCapture < item.stateCaptures.size() && item.stateCaptures[nextCapture].tokens <= partEnd)
          part.stateCaptures.push_back(item.stateCaptures[nextCapture++]);
        sequence.entry = &entry;
        sequence.lane = lane;
        sequence.rowBegin = chunk.rows;
        sequence.captureBegin = chunk.capturedRows;
        sequence.chunk = chunkParams(part.logicalPosition, part.tokenCount, item.pageTable);
        sequence.tables = tables;
        sequence.captures = activeDraftCaptures(entry, part);
        sequence.stateCaptures = stateCaptures(part, sequence.captures, lengths, end);
        chunk.rows += part.tokenCount;
        chunk.capturedRows += captureRows(sequence.captures);
        offset += part.tokenCount;
        // The next part starts from the lengths a commit of this one would leave; the completion folds the last.
        if (offset < item.tokenCount) {
          if (begins) part.clearSplitTail(kvPages, end);
          lengths.targetTokens = partEnd;
          for (const DispatchDraftCaptureSpan &span : sequence.captures)
            lengths = advanceDraftContext(lengths, partEnd, span.absoluteBegin, span.absoluteEnd, span.resetDraftState,
                                          true);
        }
      }
      if (nextCapture != item.stateCaptures.size())
        throw std::logic_error("a prefill command left a state capture behind");
    }
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      PrefillChunk &chunk = chunks[c];
      auto *layout = contents<SplashLaneRows>(prefillArena->get(PrefillTensor::LaneLayout, c), "prompt lane rows");
      for (size_t s = 0; s < chunk.sequences.size(); ++s)
        layout[s] = {chunk.sequences[s].rowBegin, chunk.sequences[s].part.tokenCount};
      for (PrefillSequence &sequence : chunk.sequences)
        writePromptRows(*sequence.entry, sequence.part, sequence.rowBegin, c);
      auto *draftPositions =
          contents<uint32_t>(prefillArena->get(PrefillTensor::DraftPositions, c), "draft RoPE positions");
      for (const PrefillSequence &sequence : chunk.sequences)
        for (const DispatchDraftCaptureSpan &capture : sequence.captures)
          for (uint32_t row = capture.absoluteBegin; row < capture.absoluteEnd; ++row)
            draftPositions[sequence.captureBegin + capture.compactDestinationRow + row - capture.absoluteBegin] = row;
    }
    return chunks;
  }

  // Computes a restored lane's draft rings from its context window; a model without a draft has none.
  void addDraftRebuild(CommandGraph &graph, uint32_t lane, const Request::DraftRebuild &rebuild) const {
    if (dsparkModel)
      return dsparkModel->addContextRebuild(graph, draftPrefillBuffers(*prefillArena, 0), states.window(lane),
                                            states.draft(lane), rebuild.rows, rebuild.begin, lane);
    if (!draftModel)
      return;
    auto p = [&](PrefillTensor tensor) { return prefillArena->get(tensor, 0); };
    ops::RoPE::addDraftRangeTables(graph, prefillArena->get(PrefillTensor::DraftInverseFrequencies),
                                   p(PrefillTensor::DraftRopeCos), p(PrefillTensor::DraftRopeSin),
                                   rebuild.rows, rebuild.begin, kPrefillRows);
    draftModel->addContextRebuild(graph, draftPrefillBuffers(*prefillArena, 0), states.window(lane),
                                  states.draft(lane), rebuild.rows, rebuild.begin);
  }

  // Creates the pipelines without running them; none where no draft is bound.
  void prepareDraftRebuild(uint32_t lane, uint32_t rows) const {
    // The ops add their plans' alternates too.
    CommandGraph graph;
    graph.prepareAlternates();
    addDraftRebuild(graph, lane, {0, rows});
    if (!graph.dispatches().empty()) backend.preparePipelines(graph.dispatches());
  }

  // Creates, without running them, the pipelines of a state captured inside a chunk and of every state's codec.
  void prepareInsideCapture(uint32_t lane) const {
    CommandGraph graph;
    targetModel->addInsideCapture(graph, states.current(lane).auxiliary, states.next(lane).auxiliary);
    states.addCodecPreparation(graph, lane);
    if (!graph.dispatches().empty()) backend.preparePipelines(graph.dispatches());
  }

  // Creates the pipelines of a prompt's first chunk without running it, its FFN on the GPU as prepareLongestPrefill's.
  void prepareFirstPrefill(const ModelBatchItem &item) {
    ops::AneFfn *const split = std::exchange(aneFfn, nullptr);
    Request *entry = nullptr;
    CommandGraph graph;
    SpilledKvReads reads;
    static_cast<void>(encodePrefillGraph(graph, std::span(&item, 1), std::span(&entry, 1), reads,
                                         {0, geometry.target.layers}));
    aneFfn = split;
    backend.preparePipelines(graph.dispatches());
  }

  // Creates the pipelines of a chunk after the longest history, without running it. It overwrites the chunk's
  // inputs, which every prompt writes anew. The FFN is planned on the GPU, where it runs once the ANE split stops.
  void prepareLongestPrefill(const Request &entry, uint32_t rows) {
    const uint32_t context = geometry.target.contextTokens(), history = context - rows;
    const std::vector<uint32_t> tokens(context);
    const std::vector<uint32_t> pages(kv::pagesOf(context));
    const LaneTables tables = laneTables(entry.stateLane);
    const GdnParityBuffers &in = states.current(entry.stateLane), &out = states.next(entry.stateLane);
    QwenTargetRequest request = targetRequest(entry);
    request.tokens = tokens;
    const QwenTargetPrefillSequence sequence{.rows = rows,
                                             .request = std::move(request),
                                             .chunk = chunkParams(history, rows, pages),
                                             .pageTables = tables.pages,
                                             .indexTable = tables.index,
                                             .convolutionIn = in.convolutionLayers,
                                             .convolutionOut = out.convolutionLayers,
                                             .recurrentIn = in.recurrentLayers,
                                             .recurrentOut = out.recurrentLayers,
                                             .auxiliaryIn = in.auxiliary,
                                             .auxiliaryOut = out.auxiliary};
    const QwenTargetPrefillChunk chunk{prefillBuffers(*prefillArena, 0), std::span(&sequence, 1), rows, nullptr};
    // The ops add their plans' alternates too.
    CommandGraph graph;
    graph.prepareAlternates();
    SpilledKvReads reads;
    static_cast<void>(targetModel->addPrefill(graph, std::span(&chunk, 1), kvPages, reads,
                                              {0, geometry.target.layers}, nullptr));
    backend.preparePipelines(graph.dispatches());
  }

  // Creates the pipelines of every prepared decode step after the longest history, without running them. It
  // overwrites the lanes' inputs, which every decode writes anew.
  void prepareLongestVerify(std::span<Request *const> entries) {
    const uint32_t history = geometry.target.contextTokens() - kDecodeRows;
    const std::vector<uint32_t> tokens(history);
    const std::vector<uint32_t> pages(kv::pagesOf(history + kDecodeRows));
    std::vector<ModelBatchItem> items(entries.size());
    for (uint32_t lane = 0; lane < entries.size(); ++lane) {
      QwenTargetRequest request = targetRequest(*entries[lane]);
      request.tokens = tokens;
      targetModel->prepareVerifyLane(lane, history, request, {});
      items[lane] = {.requestId = entries[lane]->id, .logicalPosition = history, .pageTable = pages};
    }
    for (const ops::StepRows &step : preparedSteps(static_cast<uint32_t>(entries.size()))) {
      SpilledKvReads reads;
      // The ops add their plans' alternates too.
      CommandGraph graph;
      graph.prepareAlternates();
      encodeTargetDecodeForward(graph, entries, items, step, reads);
      backend.preparePipelines(graph.dispatches());
    }
  }

  // Steps that together reach every kernel a step within `mostStepRows` runs, so that serving creates none.
  [[nodiscard]] std::vector<ops::StepRows> preparedSteps(uint32_t lanes) const {
    const uint32_t most = std::min(mostStepRows, lanes * kDecodeRows);
    std::vector<ops::StepRows> steps;
    for (uint32_t rows = lanes; rows <= most; ++rows)
      if (rows == most || rows == lanes * kDraftRows || (rows == 1 && targetModel->hasOneRowKernels()) ||
          std::ranges::binary_search(stepClasses, rows + 1))
        for (const uint32_t cap : {kDraftRows, kDecodeRows})
          if (rows <= lanes * cap)
            steps.push_back({lanes, rows, cap});
    return steps;
  }

  // Creates the pipelines of every decode cycle these lanes may run, without running one. It overwrites the lanes'
  // inputs, which every decode writes anew.
  void prepareDecodeSteps(std::span<Request *const> entries, std::span<const ModelBatchItem> items) {
    // A tail may read the inputs written below.
    dropDraftAhead();
    const auto width = static_cast<uint32_t>(entries.size());
    std::array<uint64_t, kLaneCount> positions{};
    std::array<uint32_t, kLaneCount> depths{}, retained{};
    std::vector<LaneProposals> proposals(width);
    for (uint32_t lane = 0; lane < width; ++lane) {
      Request &entry = *entries[lane];
      prepareDecodeLane(entry, items[lane], lane, width, {}, DraftLayers::Run);
      depths[lane] = kDecodeRows - 1;
      proposals[lane] = proposeChain(entry, lane, samplingPolicy(entry), depths[lane]);
      positions[lane] = items[lane].logicalPosition;
    }
    if (draftModel && !targetModel->stagesDraftTokens()) {
      CommandGraph tail;
      tail.prepareAlternates();
      encodeDraftAhead(tail, entries, std::span(positions).first(width));
      backend.preparePipelines(tail.dispatches());
    }
    for (const ops::StepRows &step : preparedSteps(width)) {
      // The ops add their plans' alternates too.
      CommandGraph draft, target;
      draft.prepareAlternates();
      target.prepareAlternates();
      encodeDraftBatchGraph(draft, entries, std::span(positions).first(width), std::span(depths).first(width),
                            proposals, step, 0.0F, DraftLayers::Run, true);
      backend.preparePipelines(draft.dispatches());
      for (uint32_t lane = 0; lane < width; ++lane)
        retained[lane] = std::min({entries[lane]->maxNewTokens - entries[lane]->generatedTokens, step.laneCap,
                                   step.rows - (width - 1)});
      SpilledKvReads reads;
      encodeBatchVerifyInput(target, step, anchorPositions(entries, items));
      encodeTargetDecodeForward(target, entries, items, step, reads);
      encodeVerifyCommit(target, entries, items, std::span(retained).first(width), step);
      backend.preparePipelines(target.dispatches());
    }
  }

  // Creates the pipelines of decode cycles of `width` lanes with one request. Every lane binds that request's
  // cells, which only a graph that never runs may do.
  void prepareDecodeWidth(Request &entry, const ModelBatchItem &item, uint32_t width) {
    const std::vector<Request *> entries(width, &entry);
    const std::vector<ModelBatchItem> items(width, item);
    prepareDecodeSteps(entries, items);
    prepareLongestVerify(entries);
  }

  // Creates, without running them, the pipelines of a decode cycle's state capture, which few cycles reach.
  void prepareCapturePipelines(uint32_t lane, uint32_t stateLane) const {
    if (!capturesInDecode())
      return;
    CommandGraph graph;
    encodeCapture(graph, lane, stateLane, states.current(stateLane), states.window(stateLane), 1, 0,
                  {1, kDraftRows, ops::verifyLaneCap(kDraftRows, 1)});
    backend.preparePipelines(graph.dispatches());
  }

  // Adds the draft's context of one chunk. A state captured inside the command also takes the rows below its
  // boundary into its own window, because the lane's window goes on to overwrite them.
  void addDraftContext(CommandGraph &graph, std::span<const PrefillChunk> chunks, uint32_t index) {
    const PrefillChunk &chunk = chunks[index];
    if (!chunk.capturedRows || !drafts()) return;
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (replacedCaptures) {
      const uint32_t width = geometry.target.capturedHiddenSize();
      for (const PrefillSequence &sequence : chunk.sequences)
        for (const DispatchDraftCaptureSpan &capture : sequence.captures) {
          if (capture.absoluteEnd > replacedCaptureRows)
            throw std::invalid_argument("the replaced captured rows end before a prompt's");
          ops::RowCopy::add(graph, *replacedCaptures, {capture.absoluteBegin, width, 0},
                            prefillArena->get(PrefillTensor::Captured, index),
                            {sequence.captureBegin + capture.compactDestinationRow, width, 0},
                            capture.absoluteEnd - capture.absoluteBegin, width);
        }
    }
#endif
    std::vector<DFlashPrefillSpan> spans;
    std::vector<DFlashWindowCapture> windowCaptures;
    for (const PrefillSequence &sequence : chunk.sequences) {
      for (const DispatchDraftCaptureSpan &capture : sequence.captures) {
        DFlashPrefillSpan &span = spans.emplace_back();
        span.compactRow = sequence.captureBegin + capture.compactDestinationRow;
        span.rows = capture.absoluteEnd - capture.absoluteBegin;
        span.startPosition = capture.absoluteBegin;
        span.ring = states.draft(sequence.entry->stateLane);
        span.window = states.window(sequence.entry->stateLane);
      }
      for (const PrefillChunk &other : chunks)
        for (const PrefillSequence &part : other.sequences) {
          if (part.lane != sequence.lane) continue;
          for (const PrefillStateCapture &state : part.stateCaptures) {
            if (state.atEnd) continue;
            const uint64_t boundary = state.lengths.targetTokens;
            for (const DispatchDraftCaptureSpan &draft : sequence.captures)
              if (draft.absoluteBegin < boundary)
                windowCaptures.push_back(
                    {sequence.captureBegin + draft.compactDestinationRow,
                     static_cast<uint32_t>(std::min<uint64_t>(draft.absoluteEnd, boundary) - draft.absoluteBegin),
                     draft.absoluteBegin, state.reservation->buffers().window->buffer()});
          }
        }
    }
    if (dsparkModel)
      dsparkModel->addContextPrefill(graph, draftPrefillBuffers(*prefillArena, index),
                                     prefillArena->get(PrefillTensor::DraftPositions, index), chunk.capturedRows, spans,
                                     windowCaptures);
    else
      draftModel->addContextPrefill(graph, draftPrefillBuffers(*prefillArena, index), chunk.capturedRows, spans,
                                    windowCaptures);
  }

  // What a prefill command leaves its completion of a lane. No later work in the command writes `lastRow`.
  struct PrefillOutput final {
    std::vector<DispatchDraftCaptureSpan> captures;
    std::vector<PrefillStateCapture> stateCaptures;
    MetalBuffer lastRow;
  };

  // A bf16's bits are the top 16 of an fp32's, so one test serves both elements.
  bool finiteRow(const MetalBuffer &row) const {
    const uint16_t *bits = contents<uint16_t>(row, "final prefill row");
    const uint64_t words = row.sizeBytes() / sizeof(uint16_t),
                   step = ops::elementBytes(geometry.target.residualElement()) / sizeof(uint16_t);
    for (uint64_t top = step - 1; top < words; top += step)
      if ((bits[top] & 0x7F80) == 0x7F80) return false;
    return true;
  }

  // Copies a finished prompt's last row to the lane's row of Hidden0. Returns the selection or scoring to encode;
  // a constrained lane has none before its first mask.
  std::optional<InitialSelection> finishPrompt(CommandGraph &graph, Request &entry, const ModelBatchItem &item,
                                               const MetalBuffer &lastRow, uint32_t lane) {
    if (entry.replayingGeneration || item.logicalPosition + item.tokenCount != entry.promptTokens)
      return std::nullopt;
    const uint32_t hidden = geometry.target.hiddenSize;
    const ops::FloatOutput element = geometry.target.residualElement();
    ops::RowCopy::add(graph, lastRow, {0, hidden, 0, element}, decodeArena->rows(TargetTensor::Hidden0, {lane, 1}),
                      {0, hidden, 0, element}, 1, hidden);
    if (entry.constraint != ConstraintMode::None) return std::nullopt;
    return InitialSelection{&entry, lane, entry.scoreTokens.empty()};
  }

  // Encodes a prefill command, or the pass of it that runs `layers`. No part writes the lane's current cell, or the
  // convolution or auxiliary state it reads; with one scratch cell, at most one lane's rows may run past a chunk.
  std::vector<PrefillOutput> encodePrefillGraph(CommandGraph &graph, std::span<const ModelBatchItem> items,
                                                std::span<Request *> entries, SpilledKvReads &reads,
                                                QwenPrefillLayers layers) {
    const bool begins = !layers.first, ends = layers.end == geometry.target.layers;
    const std::vector<PrefillChunk> chunks = preparePrefill(items, entries, begins);
    const uint32_t lanes = static_cast<uint32_t>(items.size());
    // Each lane's (chunk, sequence) parts in order.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> parts(lanes);
    for (uint32_t c = 0; c < chunks.size(); ++c)
      for (uint32_t s = 0; s < chunks[c].sequences.size(); ++s) parts[chunks[c].sequences[s].lane].push_back({c, s});
    // The cell where each part leaves its convolution and auxiliary states: a state captured at its end, else by turns,
    // from the lane's last part back, the lane's next cell and the group's.
    std::vector<std::vector<const GdnParityBuffers *>> written(chunks.size());
    for (uint32_t c = 0; c < chunks.size(); ++c) written[c].resize(chunks[c].sequences.size());
    for (uint32_t lane = 0; lane < lanes; ++lane)
      for (size_t index = 0; index < parts[lane].size(); ++index) {
        const auto [c, s] = parts[lane][index];
        const PrefillSequence &sequence = chunks[c].sequences[s];
        const GdnParityBuffers *cell =
            (parts[lane].size() - index) % 2 ? &states.next(entries[lane]->stateLane) : prefillArena->groupCell();
        if (!cell) throw std::logic_error("a prefill group has no scratch cell");
        for (const PrefillStateCapture &capture : sequence.stateCaptures)
          if (!capture.atEnd && capture.row == sequence.part.tokenCount)
            cell = &capture.reservation->buffers().gdn->buffers();
        written[c][s] = cell;
      }

    // The rebuild goes first: it uses the context buffers and draft RoPE tables, and the command's rows may
    // overwrite the oldest window slots it reads.
    for (uint32_t lane = 0; begins && lane < lanes; ++lane)
      if (const auto &rebuild = entries[lane]->draftRebuild)
        addDraftRebuild(graph, entries[lane]->stateLane, *rebuild);

    // The cells of each lane's states so far: `scanned` holds the recurrent ones, whose scans go on in place in the
    // lane's next cell, `from` the others.
    std::array<const GdnParityBuffers *, kLaneCount> from{}, scanned{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      from[lane] = scanned[lane] = &states.current(entries[lane]->stateLane);
    std::vector<std::vector<QwenTargetPrefillSequence>> sequences(chunks.size());
    // The states each part captures inside its rows.
    std::vector<std::vector<QwenTargetStateCapture>> inside;
    inside.reserve(uint64_t{chunks.size()} * lanes);
    // Each part's image rows; empty unless this pass begins the layers.
    std::vector<std::vector<QwenTargetImageRows>> imageRuns;
    imageRuns.reserve(uint64_t{chunks.size()} * lanes);
    std::vector<QwenTargetPrefillChunk> modelChunks;
    modelChunks.reserve(chunks.size());
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      const PrefillChunk &chunk = chunks[c];
      const auto p = [&](PrefillTensor tensor) { return prefillArena->get(tensor, c); };
      QwenTargetPrefillChunk &model = modelChunks.emplace_back();
      model.buffers = prefillBuffers(*prefillArena, c);
      model.rows = chunk.rows;
      if (begins) {
        addRopeTables(graph, p(PrefillTensor::TargetPositions), chunk.rows, p(PrefillTensor::DraftPositions),
                      chunk.capturedRows, model.buffers.ropeCos, model.buffers.ropeSin,
                      p(PrefillTensor::DraftRopeCos), p(PrefillTensor::DraftRopeSin));
        targetModel->addEmbedding(graph, p(PrefillTensor::InputTokens), model.buffers.hidden[0], chunk.rows,
                                  ops::StepKind::Prefill);
      }
      for (uint32_t s = 0; s < chunk.sequences.size(); ++s) {
        const PrefillSequence &sequence = chunk.sequences[s];
        const ModelBatchItem &part = sequence.part;
        std::vector<QwenTargetImageRows> &imageRows = imageRuns.emplace_back();
        if (begins)
          imageRows = addImageRows(graph, *sequence.entry, part, model.buffers.hidden[0], sequence.rowBegin);
        const GdnParityBuffers &next = states.next(entries[sequence.lane]->stateLane), &out = *written[c][s];
        const GdnParityBuffers &in = *std::exchange(from[sequence.lane], &out);
        QwenTargetPrefillSequence &destination = sequences[c].emplace_back();
        destination.lane = sequence.lane;
        destination.rowBegin = sequence.rowBegin;
        destination.rows = part.tokenCount;
        destination.request = targetRequest(*sequence.entry);
        destination.chunk = sequence.chunk;
        destination.pageTables = sequence.tables.pages;
        destination.indexTable = sequence.tables.index;
        destination.convolutionIn = in.convolutionLayers;
        destination.convolutionOut = out.convolutionLayers;
        destination.recurrentIn = std::exchange(scanned[sequence.lane], &next)->recurrentLayers;
        destination.recurrentOut = next.recurrentLayers;
        destination.auxiliaryIn = in.auxiliary;
        destination.auxiliaryOut = out.auxiliary;
        destination.imageRows = imageRows;
        // A state at the part's end takes the codes here, and the rest from the cell the part writes.
        destination.stateCaptures = inside.emplace_back(insideStateCaptures(sequence.stateCaptures, part.tokenCount));
        for (const PrefillStateCapture &capture : sequence.stateCaptures)
          if (capture.row == part.tokenCount)
            destination.endCodes = capture.reservation->buffers().gdn->buffers().recurrentLayers;
        for (const DispatchDraftCaptureSpan &capture : sequence.captures)
          destination.captures.push_back(
              {sequence.rowBegin + static_cast<uint32_t>(capture.absoluteBegin - part.logicalPosition),
               sequence.captureBegin + capture.compactDestinationRow, capture.absoluteEnd - capture.absoluteBegin});
      }
      model.sequences = sequences[c];
    }
    const std::vector<MetalBuffer> finalHidden =
        targetModel->addPrefill(graph, modelChunks, kvPages, reads, layers, aneFfn);
    for (uint32_t c = 0; ends && c < chunks.size(); ++c) addDraftContext(graph, chunks, c);

    std::vector<PrefillOutput> outputs(lanes);
    std::array<InitialSelection, kLaneCount> selections{};
    uint32_t selectionCount = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      if (ends) {
        const auto [c, s] = parts[lane].back();
        const PrefillSequence &last = chunks[c].sequences[s];
        const MetalBuffer lastRow = prefillOutputRow(finalHidden[c], last.rowBegin + last.part.tokenCount - 1);
        if (const auto selection = finishPrompt(graph, *entries[lane], items[lane], lastRow, lane))
          selections[selectionCount++] = *selection;
        outputs[lane].lastRow = lastRow;
      }
      for (const auto [partChunk, partSequence] : parts[lane]) {
        const PrefillSequence &part = chunks[partChunk].sequences[partSequence];
        PrefillOutput &output = outputs[lane];
        output.captures.insert(output.captures.end(), part.captures.begin(), part.captures.end());
        output.stateCaptures.insert(output.stateCaptures.end(), part.stateCaptures.begin(), part.stateCaptures.end());
      }
    }
    if (selectionCount) encodeInitialSelections(graph, std::span(selections).first(selectionCount), lanes);
    return outputs;
  }

  // Writes the lane inputs the CPU makes. `path` holds the tokens of its verify path that the CPU knows, its anchor
  // first; a warmup's is empty.
  void prepareDecodeLane(Request &entry, const ModelBatchItem &item,
                         uint32_t lane, uint32_t lanes, std::span<const uint32_t> path, DraftLayers layers) {
    if (!entry.resident || !entry.promptComplete || !entry.pendingToken) {
      throw std::logic_error("decode request is not ready");
    }
    const QwenLaneMetadata &metadata = states.metadata(entry.stateLane);
    if (metadata.lengths.targetTokens != item.logicalPosition ||
        !metadata.lengths.hasCompleteDraftWindow(kDraftCacheStride)) {
      throw std::logic_error("decode state length is not exact");
    }
    // The target reads the history from the request's tokens.
    if (entry.tokens.size() != item.logicalPosition)
      throw std::logic_error("decode token history is not exact");
    static_cast<void>(synchronizedTables(entry, item));
    targetModel->prepareVerifyLane(lane, item.logicalPosition, targetRequest(entry), path);
    // The last cycle's tail wrote the draft's inputs and may still read them.
    if (layers == DraftLayers::RanAhead || !drafts())
      return;
    const uint32_t block = draftModel ? draftModel->blockRows(lanes) : kDraftRows;
    auto *draftInput = contents<uint32_t>(decodeArena->all(DecodeTensor::DraftInputTokens), "draft input tokens") +
                       uint64_t{lane} * block;
    draftInput[0] = *entry.pendingToken;
    std::fill(draftInput + 1, draftInput + block, geometry.target.maskToken);

    // The draft is a text model over logical positions.
    auto *draftPositions =
        contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftPositions),
                           "decode draft RoPE positions");
    for (uint32_t row = 0; row < kDecodeRows; ++row)
      draftPositions[row] = static_cast<uint32_t>(item.logicalPosition + row);
  }

  // The target rotates a lane's verify rows from its anchor's position. The anchor is a text row, whose three
  // axes are equal.
  std::array<uint32_t, kLaneCount> anchorPositions(std::span<Request *const> entries,
                                                  std::span<const ModelBatchItem> items) const {
    std::array<uint32_t, kLaneCount> anchors{};
    for (size_t lane = 0; lane < entries.size(); ++lane)
      anchors[lane] = ropePosition(*entries[lane], items[lane].logicalPosition)[0];
    return anchors;
  }

  // Whether the target can capture its state at a boundary inside a verify's retained rows.
  bool capturesInDecode() const noexcept { return targetModel->foldsState(); }

  // Prepares the state a decode item captures, at most one. The engine reserves it without knowing the rows this
  // cycle gives the lane; a boundary past them is not captured, and the engine reserves it again.
  void prepareDecodeCapture(const Request &entry, const ModelBatchItem &item,
                            DecodeLaneResult &laneResult) const {
    if (item.stateCaptures.empty())
      return;
    const StateCapture &capture = item.stateCaptures.front();
    auto *reservation = dynamic_cast<QwenStateReservation *>(capture.reservation.get());
    auto draft = std::dynamic_pointer_cast<ReplyDraft>(capture.reservation);
    if (item.stateCaptures.size() > 1 || (!reservation && (!draft || draft->requestId != entry.id)) ||
        !capturesInDecode() ||
        capture.tokens <= item.logicalPosition ||
        capture.tokens > item.logicalPosition + std::min(ExecutionLimits::targetVerifyRows,
                                                         entry.maxNewTokens - entry.generatedTokens))
      throw std::invalid_argument("invalid decode state capture");
    if (capture.tokens > item.logicalPosition + laneResult.maximumRetained)
      return;
    laneResult.captureLengths =
        advanceDraftContext(states.metadata(entry.stateLane).lengths, capture.tokens,
                            item.logicalPosition, capture.tokens, false, true);
    states.validateLengths(laneResult.captureLengths, true);
    if (draft) {
      const auto &source = states.window(entry.stateLane);
      std::memcpy(contents<uint8_t>(draft->window, "reply window"), contents<uint8_t>(source, "draft window"),
                  source.sizeBytes());
      laneResult.draft = std::move(draft);
    } else {
      states.copyWindow(entry.stateLane, *reservation);
      laneResult.capture = reservation;
    }
  }

  static Request &laneEntry(std::span<Request *const> entries, uint32_t lane) {
    Request *entry = entries[lane];
    if (!entry)
      throw std::invalid_argument("empty decode batch lane");
    return *entry;
  }

  // Each draft layer's table of the lanes' key and value rings.
  std::vector<ops::LaneTable> draftRings(std::span<Request *const> entries) const {
    std::vector<ops::LaneTable> rings;
    rings.reserve(geometry.draft.layers);
    std::vector<MetalBuffer> keys(entries.size()), values(entries.size());
    for (uint32_t layer = 0; layer < geometry.draft.layers; ++layer) {
      for (uint32_t lane = 0; lane < entries.size(); ++lane) {
        const DFlashDraftRingLayer &ring = states.draft(laneEntry(entries, lane).stateLane)[layer];
        keys[lane] = ring.keys;
        values[lane] = ring.values;
      }
      rings.push_back(ops::laneTable({keys, values}));
    }
    return rings;
  }

  MetalBuffer draftRows(DecodeTensor tensor, uint32_t lanes) const {
    return decodeArena->batchSlice(tensor, draftStepLanes(geometry, operators, lanes));
  }

  DFlashDecodeBuffers draftDecodeBuffers(std::span<Request *const> entries) const {
    const auto lanes = static_cast<uint32_t>(entries.size());
    const uint32_t storage = draftStepLanes(geometry, operators, lanes);
    auto d = [&](DecodeTensor tensor) {
      return decodeArena->batchSlice(tensor, decodeTensorArenaLanes(tensor, lanes, storage));
    };
    DFlashDecodeBuffers buffers;
    buffers.linearScratch = decodeArena->linearScratch();
    for (uint32_t hidden = 0; hidden < buffers.hidden.size(); ++hidden) {
      buffers.hidden[hidden] = d(static_cast<DecodeTensor>(
          static_cast<uint32_t>(DecodeTensor::DraftHidden0) + hidden));
    }
    buffers.normalized = d(DecodeTensor::DraftNormalized);
    buffers.dynamic = d(DecodeTensor::DraftDynamic);
    buffers.convolved = d(DecodeTensor::DraftConvolved);
    buffers.proposalQkv = d(DecodeTensor::DraftProposalQkv);
    buffers.attention = d(DecodeTensor::DraftAttention);
    buffers.projected = d(DecodeTensor::DraftProjected);
    buffers.residual = d(DecodeTensor::DraftResidual);
    buffers.intermediate = d(DecodeTensor::DraftIntermediate);
    buffers.finalHidden = d(DecodeTensor::DraftFinalHidden);
    buffers.logits = d(DecodeTensor::Logits);
    buffers.selectorHidden = d(DecodeTensor::SelectorHidden);
    buffers.queryKeys = d(DecodeTensor::DraftQueryKeys);
    buffers.queryValues = d(DecodeTensor::DraftQueryValues);
    buffers.ropeCos = d(DecodeTensor::DraftRopeCos);
    buffers.ropeSin = d(DecodeTensor::DraftRopeSin);
    buffers.gateScratch = decodeArena->gateScratch();
    buffers.rings = draftRings(entries);
    return buffers;
  }

  // Needed even by a step without neural proposals: the target's commit to the draft ring reads them too.
  void encodeDraftPositions(CommandGraph &graph, uint32_t lanes) const {
    if (!draftModel)
      return;
    addRopeTables(graph, {}, 0, decodeArena->batchSlice(DecodeTensor::DraftPositions, lanes), lanes * kDecodeRows, {},
                  {}, decodeArena->batchSlice(DecodeTensor::DraftRopeCos, lanes),
                  decodeArena->batchSlice(DecodeTensor::DraftRopeSin, lanes));
  }

  // Reads the input rows that the host or the last cycle's tail wrote.
  void encodeDraftInputs(CommandGraph &graph, uint32_t lanes) const {
    encodeDraftPositions(graph, lanes);
    const MetalBuffer rows = draftRows(DecodeTensor::DraftHidden0, lanes);
    targetModel->addDraftEmbedding(graph, decodeArena->batchSlice(DecodeTensor::DraftInputTokens, lanes), rows,
                                   lanes * draftModel->blockRows(lanes));
    draftModel->addMaskRows(graph, rows, lanes);
  }

  // As the draft's selector grows a chain alone, which takes no row of a stop token.
  void writeChainTree(uint32_t lane, const ops::DraftTreeLane &plan, std::span<const float> chances) {
    auto d = [&](DecodeTensor tensor) { return decodeArena->get(lane, tensor); };
    const auto *chain = contents<uint32_t>(d(DecodeTensor::ChainTokens), "host chain");
    auto *tokens = contents<uint32_t>(d(DecodeTensor::DraftTreeTokens), "tree tokens");
    auto *tree = contents<ops::TreeRow>(d(DecodeTensor::DraftTrees), "tree");
    auto *scores = contents<float>(d(DecodeTensor::DraftTreeScores), "tree scores");
    uint32_t size = 0;
    for (uint32_t i = 0; i <= plan.chain; ++i) {
      const uint32_t token = i ? chain[i - 1] : plan.anchor;
      if (i && isStopToken(geometry, token))
        break;
      tokens[i] = token;
      tree[i] = {(2u << i) - 1u, static_cast<uint16_t>(i ? i - 1 : SPLASH_TREE_ROOT), static_cast<uint16_t>(i)};
      scores[2 * i] = i ? -1.0F : 1.0F;
      scores[2 * i + 1] = i ? chances[i - 1] : 1.0F;
      ++size;
    }
    *contents<uint32_t>(d(DecodeTensor::DraftTreeSizes), "tree size") = size;
    std::fill_n(contents<float>(d(DecodeTensor::DraftTreeCaps), "caps"), size, 1.0F);
  }

  // The decode tensors a cycle's selector works in, of `lanes` lanes' rows.
  ops::DraftSelectorBuffers selectorBuffers(uint32_t lanes) const {
    auto d = [&](DecodeTensor tensor) { return decodeArena->batchSlice(tensor, lanes); };
    return {d(DecodeTensor::Logits),          d(DecodeTensor::TopPartialIds),   d(DecodeTensor::TopPartialValues),
            d(DecodeTensor::Candidates),      d(DecodeTensor::Unary),
            draftRows(DecodeTensor::SelectorHidden, lanes),
            d(DecodeTensor::ChainTokens),     d(DecodeTensor::ChainRates),      d(DecodeTensor::DraftTreeTokens),
            d(DecodeTensor::DraftTrees),      d(DecodeTensor::DraftTreeScores), d(DecodeTensor::DraftTreeSizes),
            d(DecodeTensor::DraftTreeCaps),   d(DecodeTensor::InputTokens),     d(DecodeTensor::TreeRows),
            d(DecodeTensor::LaneLayout)};
  }

  // Encodes a cycle's draft step, without the layers when the last cycle's tail ran them, or the host chains alone
  // where not `drafted`. Besides the anchors no row with a chance below `floor` is verified.
  void encodeDraftBatchGraph(CommandGraph &graph,
                             std::span<Request *const> entries,
                             std::span<const uint64_t> logicalPositions,
                             std::span<const uint32_t> depths,
                             std::span<const LaneProposals> proposals,
                             const ops::StepRows &step, float floor, DraftLayers layers, bool drafted) {
    if (entries.empty() || entries.size() > kLaneCount ||
        entries.size() != logicalPositions.size() ||
        entries.size() != depths.size() || entries.size() != proposals.size()) {
      throw std::invalid_argument("invalid draft decode batch");
    }
    const uint32_t lanes = static_cast<uint32_t>(entries.size());
    std::array<uint32_t, kLaneCount> cacheLengths{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      cacheLengths[lane] = static_cast<uint32_t>(logicalPositions[lane]);
    std::array<ops::DraftTreeLane, kLaneCount> trees{};
    std::array<std::span<const uint32_t>, kLaneCount> tokens{};
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      Request &entry = laneEntry(entries, lane);
      if (!entry.pendingToken)
        throw std::invalid_argument("draft batch lane has no anchor");
      ops::DraftTreeLane &tree = trees[lane];
      tree.anchor = *entry.pendingToken;
      tokens[lane] = entry.tokens;
      tree.depth = depths[lane];
      // Beside a forced chain, or one that is its whole tree, the draft's rows would be dead.
      tree.children = proposals[lane].forced || proposals[lane].alone ? 0 : SPLASH_TREE_CHILDREN;
      tree.chain = proposals[lane].chain();
      // A sampled lane's rows weigh their children in its target's noise, and its acceptance is learned apart.
      const ops::SamplingPolicy policy = samplingPolicy(entry);
      const VerifyBudget::Acceptance &acceptance =
          verifyBudget ? verifyBudget->acceptance(policy.samples()) : VerifyBudget::kPrior;
      tree.calibration = {acceptance.slope, acceptance.intercepts};
      if (policy.samples()) {
        tree.temperature = policy.temperature;
        tree.noise = policy.noise;
      }
    }
    const ops::DraftSelectorBuffers selection = selectorBuffers(lanes);
    // A model without a draft has its chains alone.
    if (!drafted || !drafts()) {
      if (layers == DraftLayers::Run)
        encodeDraftPositions(graph, lanes);
      for (uint32_t lane = 0; lane < lanes; ++lane)
        writeChainTree(lane, trees[lane], proposals[lane].chances);
    } else if (dsparkModel) {
      encodeDSparkDraft(graph, entries, std::span(cacheLengths).first(lanes), std::span(trees).first(lanes), selection,
                        step);
    } else {
      const DFlashDecodeBuffers buffers = draftDecodeBuffers(entries);
      const DFlashDraftStep draft = draftModel->step(std::span(tokens).first(lanes), std::span(trees).first(lanes));
      if (layers == DraftLayers::Run) {
        encodeDraftInputs(graph, lanes);
        const MetalBuffer lengths = decodeArena->get(0, DecodeTensor::DraftAttentionLengths);
        ops::DraftAttention::writeLengths(lengths, std::span(cacheLengths).first(lanes), draftAttention(lanes));
        draftModel->addLayers(graph, buffers, lanes, lengths);
      }
      draftModel->addHead(graph, buffers, draft);
      draftModel->addSelection(graph, selection, draft);
    }
    ops::DraftSelector::addVerifyRows(graph, selection, step, floor);
  }

  // Each lane's ring keys of each of DSpark's layers.
  std::vector<std::array<MetalBuffer, kLaneCount>> dsparkRings(std::span<Request *const> entries) const {
    std::vector<std::array<MetalBuffer, kLaneCount>> keys(geometry.draft.layers);
    for (uint32_t layer = 0; layer < geometry.draft.layers; ++layer)
      for (uint32_t lane = 0; lane < entries.size(); ++lane)
        keys[layer][lane] = states.draft(laneEntry(entries, lane).stateLane)[layer].keys;
    return keys;
  }

  // DSpark's trees, a chain a lane (DSparkDraft): its layers over each lane's block, the embeddings of its anchor and
  // noise tokens, and the chain of its proposals or of the lane's host chain. It rotates its latents itself.
  void encodeDSparkDraft(CommandGraph &graph, std::span<Request *const> entries,
                         std::span<const uint32_t> cacheLengths, std::span<const ops::DraftTreeLane> trees,
                         const ops::DraftSelectorBuffers &selection, const ops::StepRows &step) {
    const auto lanes = static_cast<uint32_t>(entries.size());
    const MetalBuffer rows = decodeArena->batchSlice(DecodeTensor::DraftHidden0, lanes);
    targetModel->addEmbedding(graph, decodeArena->batchSlice(DecodeTensor::DraftInputTokens, lanes), rows,
                              lanes * kDraftRows, ops::StepKind::Decode);
    dsparkModel->addDecode(graph, {.input = rows, .logits = selection.logits, .rings = dsparkRings(entries)},
                           cacheLengths, step);
    dsparkModel->addSelection(graph, selection, trees);
  }

  [[nodiscard]] ops::DraftAttentionPlan draftAttention(uint32_t lanes) const {
    return operators.draftAttention(geometry.draft.attentionShape(draftModel->blockRows(lanes)), lanes);
  }

  // Encodes a decode cycle's tail: the draft layers of the lanes' next cycle, which the GPU runs while the host
  // takes this cycle's results. Its inputs come from what this cycle's verify leaves.
  void encodeDraftAhead(CommandGraph &graph, std::span<Request *const> entries,
                        std::span<const uint64_t> positions) {
    const auto lanes = static_cast<uint32_t>(entries.size());
    std::array<uint32_t, kLaneCount> starts{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      starts[lane] = static_cast<uint32_t>(positions[lane]);
    const MetalBuffer lengths = decodeArena->get(0, DecodeTensor::DraftAttentionLengths);
    ops::DraftAttention::addAhead(
        graph, decodeArena->batchSlice(DecodeTensor::RetainedCount, lanes),
        decodeArena->batchSlice(DecodeTensor::LaneLayout, lanes), decodeArena->all(DecodeTensor::OutputTokens),
        decodeArena->batchSlice(DecodeTensor::DraftInputTokens, lanes),
        decodeArena->batchSlice(DecodeTensor::DraftPositions, lanes), lengths, std::span(starts).first(lanes),
        geometry.target.maskToken, draftAttention(lanes));
    encodeDraftInputs(graph, lanes);
    draftModel->addLayers(graph, draftDecodeBuffers(entries), lanes, lengths);
  }

  // Derives each lane's next position and anchor as the tail does. Call before the host acts on the results.
  void deriveDraftAhead(std::span<const DecodeLaneResult> lanes, std::span<const ModelBatchItem> items) {
    if (!draftAhead || draftAhead->derived)
      return;
    if (draftAhead->lanes.size() != items.size()) {
      draftAhead.reset();
      return;
    }
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const DecodeLaneResult &result = lanes[lane];
      DraftAhead::Lane &ahead = draftAhead->lanes[lane];
      if (ahead.request != items[lane].requestId || !result.retained || result.retained > kDecodeRows) {
        draftAhead.reset();
        return;
      }
      ahead.position = items[lane].logicalPosition + result.retained;
      ahead.anchor = retainedTokens(result)[result.retained - 1];
    }
    draftAhead->derived = true;
  }

  // Whether this cycle can use the last cycle's tail: the same lanes at the position and anchor it assumed, and no
  // command since. The tail is consumed either way.
  bool continuesDraftAhead(std::span<const ModelBatchItem> items) {
    const std::optional<DraftAhead> ahead = std::exchange(draftAhead, std::nullopt);
    if (!ahead || !ahead->derived || ahead->lanes.size() != items.size() || backend.tailFollows() != ahead->follows)
      return false;
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const auto found = requests.find(items[lane].requestId);
      if (found == requests.end())
        return false;
      const Request &entry = found->second;
      const DraftAhead::Lane &derived = ahead->lanes[lane];
      if (derived.request != entry.id || derived.stateLane != entry.stateLane || !entry.resident ||
          items[lane].logicalPosition != derived.position || !entry.pendingToken ||
          *entry.pendingToken != derived.anchor || entry.draftRebuild)
        return false;
    }
    return true;
  }

  // Call before the host writes anything the last cycle's tail may still read.
  void dropDraftAhead() {
    draftAhead.reset();
    stepAhead.reset();
    backend.settleTail();
  }

  // A decode cycle of `step` as a step ahead compares it (StepAhead): its first lane, whose host chain is `chain`
  // tokens long, and whether its commands hang on nothing else a cycle changes.
  PlannedCycle plannedCycle(std::span<Request *const> entries, std::span<const ModelBatchItem> items, uint32_t chain,
                            const ops::StepRows &step, float floor) const {
    const Request &entry = laneEntry(entries, 0);
    const ModelBatchItem &item = items.front();
    bool plain = !drafts() && !chain && !entry.thinking && entry.constraint != ConstraintMode::TokenMask &&
                 item.stateCaptures.empty() && !readsSpilledKv(item) && !forcedStep;
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    plain = plain && !capturingTargetLogits && treeTokens.empty();
#endif
    return {.lanes = static_cast<uint32_t>(entries.size()),
            .request = entry.id,
            .stateLane = entry.stateLane,
            .position = item.logicalPosition,
            .anchor = *entry.pendingToken,
            .selects = selectedPosition(entry),
            .step = step,
            .floor = floor,
            .remaining = entry.maxNewTokens - entry.generatedTokens,
            .plain = plain};
  }

  // The cycle `cycle`, of `item`, foresees (StepAhead::foresee), where the pages of its request hold that cycle's rows
  // too: one in a page's 32 comes before the engine added the page they reach.
  static std::optional<PlannedCycle> foreseen(const PlannedCycle &cycle, const ModelBatchItem &item) noexcept {
    const std::optional<PlannedCycle> next = StepAhead::foresee(cycle);
    if (!next || next->position + next->step.laneCap > uint64_t{item.pageTable.size()} * kv::kPageTokens)
      return std::nullopt;
    return next;
  }

  // The tail of a decode cycle that foresees the next one, at `item`'s
  // position (StepAhead): that cycle's `opening` layers
  // (encodeVerifyOpening), from the token the cycle selects and the state
  // its commit writes. They write the step's scratch alone, so the host may
  // throw them away. The lane's rows are the last step's, one row, which the
  // next step's selector lays out alike before the layers after these.
  void encodeOpeningAhead(CommandGraph &graph, std::span<Request *const> entries, const ModelBatchItem &item,
                          const ops::StepRows &step, uint32_t opening) {
    if (targetModel->openVerifyAhead(step, item.logicalPosition) != opening)
      throw std::logic_error("a step ahead opens with other layers than its cycle");
    SpilledKvReads none;
    states.aheadOfSwap(laneEntry(entries, 0).stateLane, [&] {
      encodeVerifyOpening(graph, entries, std::span(&item, 1), step, none, opening, DecodeTensor::OutputTokens);
    });
  }

  // The rest of that cycle's command, which the backend keeps until the host knows its token and planned it
  // (MetalBackend::submitKeptAsync): what the parts of the cycle `next` hold beside those layers, over the buffers the
  // host writes before it submits a cycle.
  void encodeRestAhead(CommandGraph &graph, std::span<Request *const> entries, const ModelBatchItem &item,
                       const PlannedCycle &next, uint32_t opening) {
    const ops::StepRows &step = next.step;
    ops::DraftSelector::addVerifyRows(graph, selectorBuffers(1), step, next.floor);
    SpilledKvReads none;
    const std::span<const ModelBatchItem> items(&item, 1);
    const uint32_t retained = 1;
    states.aheadOfSwap(laneEntry(entries, 0).stateLane, [&] {
      encodeTargetDecodeForward(graph, entries, items, step, none,
                                QwenPrefillLayers{opening, geometry.target.layers});
      encodeVerifyCommit(graph, entries, items, std::span(&retained, 1), step, next.selects);
    });
  }

  // The token the last command's first row selected.
  [[nodiscard]] uint32_t selectedToken() const {
    return *contents<uint32_t>(decodeArena->all(DecodeTensor::OutputTokens), "target output tokens");
  }

  // Submits a decode cycle's command of the parts `first` and `rest`, with its tail and the rest kept behind it, that
  // continues the last one's tail where `continues`. Where the backend kept this cycle's own rest (encodeRestAhead),
  // that goes in place of both parts, once the host's work for the target's layers past the opening ended.
  CommandTicket submitCycle(const CommandGraph &first, const std::function<metal::Command()> &rest,
                            metal::CommandCompletion completion, const std::function<metal::Command()> &tail,
                            bool continues, std::function<void(bool, double)> firstEnded,
                            const std::function<metal::Command()> &kept = {}) {
    if (!continues || !backend.keepsRest())
      return backend.submitCommandPartsAsync(first.command(), rest, std::move(completion), tail, continues,
                                             std::move(firstEnded), kept);
    targetModel->finishVerifyReads();
    return backend.submitKeptAsync(std::move(completion), tail, kept);
  }

  // The tail of a request's last cycle may be the opening of one that never comes, which reads the lane's cells: it
  // ends before the lane returns them. A tail that failed left the backend unhealthy, which the next command reports.
  void settleStepAhead() noexcept {
    stepAhead.reset();
    if (drafts())
      return;
    try {
      backend.settleTail();
    } catch (const std::exception &) {
    }
  }

  // A thinking cutoff's tokens come first, then the tokens the grammar forces, then a lookup chain.
  LaneProposals proposeChain(Request &entry, uint32_t lane, const ops::SamplingPolicy &policy, uint32_t depth) {
    entry.lookupChain.clear();
    if (const uint32_t forced = policy.thinkingCutoff ? policy.thinkingCutoff->replacedProposals() : 0)
      return proposeForcedChain(lane, policy.thinkingCutoff->end.first(forced), depth);
    if (!entry.grammarChain.empty())
      return proposeForcedChain(lane, entry.grammarChain, depth);
    LaneProposals proposals = proposeLookup(entry, lane, depth);
    // Without a draft the lookup chain is the lane's tree.
    proposals.alone = !drafts();
    if (dsparkModel)
      chooseDSparkChain(entry, proposals, depth);
    return proposals;
  }

  // A DSpark lane's tree is a chain, its proposals' or a lookup chain's (dspark_tree): the lookup chain's where the
  // sum of its chances, the tokens it expects accepted, exceeds that of DSpark's last tree's rows to the lane's depth,
  // each 1 before its first tree; else DSpark's, and no lookup chain is proposed.
  void chooseDSparkChain(Request &entry, LaneProposals &proposals, uint32_t depth) const {
    if (!proposals.chain())
      return;
    const auto expected = [&](std::span<const float> chances) {
      const auto held = chances.first(std::min<size_t>(chances.size(), depth));
      return std::accumulate(held.begin(), held.end(), 0.0F);
    };
    const std::vector<float> block(dsparkBlock(), 1.0F);
    if (expected(proposals.chances) > expected(entry.chances ? entry.chances->draft : block)) {
      proposals.alone = true;
      return;
    }
    entry.lookupChain.clear();
    proposals = {};
  }

  // The target selects every token of a forced chain once the path before it is accepted, so each has chance 1.
  LaneProposals proposeForcedChain(uint32_t lane, std::span<const uint32_t> tokens, uint32_t depth) {
    const auto chain = static_cast<uint32_t>(std::min<size_t>({tokens.size(), depth, SPLASH_TREE_CHAIN_TOKENS}));
    std::copy_n(tokens.begin(), chain,
                contents<uint32_t>(decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens"));
    std::fill_n(contents<float>(decodeArena->get(lane, DecodeTensor::ChainRates), "chain rates"),
                chain * SPLASH_TREE_AGREEMENTS, 1.0F);
    return {.forced = true, .chances = std::vector<float>(chain, 1.0F)};
  }

  // Keeps the tokens the grammar forces after mask row `row` and `selection` as the next cycle's host chain: this
  // cycle's draft was already encoded when the server found them.
  static void keepGrammarChain(Request &entry, uint32_t row, uint32_t selection) {
    entry.grammarChain = forcedAfter(entry.forcedTokens, row, selection);
    entry.forcedTokens.clear();
  }

  // The chances of the tokens of `copy`, after a match of `length` tokens: 0 from a stop token on that the lane
  // never selects.
  std::vector<float> copyChances(const Request &entry, std::span<const uint32_t> copy, uint32_t length) const {
    const ops::SamplingPolicy policy = samplingPolicy(entry);
    const auto end = std::ranges::find_if(
        copy, [&](uint32_t token) { return policy.excludesStopTokens && isStopToken(geometry, token); });
    std::vector<float> chances =
        lookupAcceptance.chances(policy.samples(), length, static_cast<uint32_t>(end - copy.begin()));
    chances.resize(copy.size());
    return chances;
  }

  // Proposes the tokens that followed the latest earlier occurrence of the lane's last tokens. The host's chances
  // cannot know whether the draft agrees; the selector reads the rate of each agreement.
  LaneProposals proposeLookup(Request &entry, uint32_t lane, uint32_t depth) {
    const LookupIndex &index = entry.lookup;
    if (index.tokens().size() != entry.tokens.size() + 1 || index.tokens().back() != *entry.pendingToken)
      throw std::logic_error("a lookup index does not hold its request's tokens");
    const std::span<const uint32_t> chain = index.proposals(std::min(depth, SPLASH_TREE_CHAIN_TOKENS));
    if (chain.empty())
      return {};
    const uint32_t length = index.match().length;
    const bool samples = samplingEnabled(entry);
    auto *tokens = contents<uint32_t>(decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens");
    auto *rates = contents<float>(decodeArena->get(lane, DecodeTensor::ChainRates), "chain rates");
    for (uint32_t at = 0; at < chain.size(); ++at) {
      tokens[at] = chain[at];
      for (uint32_t agreement = 0; agreement < SPLASH_TREE_AGREEMENTS; ++agreement)
        rates[at * SPLASH_TREE_AGREEMENTS + agreement] =
            lookupAcceptance.rate(samples, length, at, static_cast<LookupAgreement>(agreement));
    }
    entry.lookupLength = length;
    // A copy: its index grows when the cycle's selections commit.
    entry.lookupChain.assign(chain.begin(), chain.end());
    return {.chances = copyChances(entry, chain, length)};
  }

  // The chances of the copy the lane goes on with once it retained `rows` rows.
  std::vector<float> nextCopyChances(const Request &entry, uint32_t rows) const {
    const std::span<const uint32_t> copy = entry.lookup.proposals(rows + kDecodeRows - 1);
    return copyChances(entry, copy.subspan(std::min<size_t>(rows, copy.size())), entry.lookup.match().length + rows);
  }

  // A lane's tree as its last cycle grew it: the scores are pairs of draft probability and estimate.
  struct DraftTree final {
    std::span<const uint32_t> tokens;
    std::span<const ops::TreeRow> rows;
    std::span<const float> scores, caps;
  };
  DraftTree draftTree(uint32_t lane) const {
    const auto d = [&](DecodeTensor tensor) { return decodeArena->get(lane, tensor); };
    const uint32_t size = std::min(*contents<uint32_t>(d(DecodeTensor::DraftTreeSizes), "draft tree size"),
                                   ExecutionLimits::targetVerifyRows);
    return {{contents<uint32_t>(d(DecodeTensor::DraftTreeTokens), "draft tree tokens"), size},
            {contents<ops::TreeRow>(d(DecodeTensor::DraftTrees), "draft trees"), size},
            {contents<float>(d(DecodeTensor::DraftTreeScores), "draft tree scores"), 2 * size},
            {contents<float>(d(DecodeTensor::DraftTreeCaps), "draft tree caps"), size}};
  }

  // Keeps the tree's chances for the lane's next cycle. A tree in which the draft made no child of the anchor
  // says nothing of them, so the earlier ones stay.
  void keepChances(Request &entry, uint32_t lane, bool forced) const {
    if (forced)
      return;
    const auto [tokens, tree, scores, caps] = draftTree(lane);
    const auto size = static_cast<uint32_t>(tree.size());
    const auto drafted = [&](uint32_t row) { return scores[2 * row] >= 0.0F && scores[2 * row] <= 1.0F; };
    bool anchorDrafted = false;
    for (uint32_t row = 1; row < size; ++row)
      anchorDrafted = anchorDrafted || (tree[row].parent == 0 && drafted(row));
    if (!anchorDrafted)
      return;
    uint32_t chained = 0;
    for (uint32_t depth = 0, parent = 0; depth < entry.lookupChain.size(); ++depth) {
      uint32_t row = parent + 1;
      while (row < size && !(tree[row].parent == parent && tokens[row] == entry.lookupChain[depth]))
        ++row;
      if (row == size)
        break;
      chained |= 1U << row;
      parent = row;
    }
    Request::Chances &kept = entry.chances.emplace();
    for (uint32_t row = 1; row < size; ++row)
      if (drafted(row))
        (chained >> row & 1U ? kept.joined : kept.draft).push_back(scores[2 * row + 1]);
    std::ranges::sort(kept.draft, std::greater<>());
    std::ranges::sort(kept.joined, std::greater<>());
  }

  // A lane's chances for a cycle's rows, at most `depth`. Before its first tree every draft row counts as 1; without
  // a host chain the draft is taken to propose the last chain's path again.
  std::vector<float> laneCurve(const Request &entry, const LaneProposals &proposals, uint32_t depth) const {
    static const std::vector<float> unknown(kDraftRows - 1, 1.0F);
    std::span<const float> draft, chain = proposals.chances;
    if (!proposals.forced && !proposals.alone) {
      // DSpark's block proposes fewer rows than a DFlash2 draft's.
      const std::span<const float> first = std::span(unknown).first(
          dsparkModel ? std::min<size_t>(dsparkBlock(), unknown.size()) : unknown.size());
      draft = entry.chances ? std::span<const float>(entry.chances->draft) : first;
      if (chain.empty() && entry.chances)
        chain = entry.chances->joined;
    }
    return VerifyBudget::laneChances(draft, chain, depth);
  }

  // A cycle's step: the forced one, eight rows a lane under --verify-rows all, or the one the costs choose,
  // which stays within `mostStepRows`. `holds` is the most rows each lane can take.
  StepCosts::Choice chooseStep(std::span<const std::vector<float>> curves, std::span<const uint32_t> holds,
                               std::span<const uint64_t> contexts, bool constrained,
                               double cycleBoundMilliseconds) const {
    if (forcedStep)
      return {.step = StepCosts::forced(static_cast<uint32_t>(curves.size()), forcedStep->rows, forcedStep->laneCap),
              .floor = forcedStep->floor};
    if (stepCosts)
      return stepCosts->choose(curves, contexts, cycleBoundMilliseconds);
    if (!costLine)
      return {.step = StepCosts::block(holds)};
    StepCosts::Choice choice = costLine->choose(curves, holds, constrained);
    choice.step.rows = std::min(choice.step.rows, mostStepRows);
    return choice;
  }

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  void writeReplacedTreeTokens(uint32_t lane, uint64_t requestId) {
    const auto replaced = treeTokens.extract(requestId);
    if (!replaced)
      return;
    const ops::LaneRows block = laneRows(lane);
    auto *tokens = contents<uint32_t>(decodeArena->all(DecodeTensor::InputTokens), "verify rows") + block.first;
    for (const auto &[row, token] : replaced.mapped()) {
      if (!row || row >= block.rows)
        throw std::logic_error("a replaced tree token's row is not a row of its lane past the anchor");
      tokens[row] = token;
    }
  }
#endif

  // The target runs a decode step as a prefill chunk whose lane rows the selector placed on the GPU.
  void encodeTargetDecodeForward(CommandGraph &graph, std::span<Request *const> entries,
                                 std::span<const ModelBatchItem> items, const ops::StepRows &step,
                                 SpilledKvReads &reads, std::optional<QwenPrefillLayers> part = {}) {
    if (entries.empty() || entries.size() > kLaneCount || entries.size() != items.size() ||
        step.lanes != entries.size())
      throw std::invalid_argument("invalid target decode step");
    const uint32_t lanes = step.lanes;
    const TargetArena &target = decodeArena->target();
    QwenTargetPrefillBuffers buffers = targetBuffers(target, 0);
    buffers.linearScratch = decodeArena->linearScratch();
    buffers.denseGateScratch = decodeArena->gateScratch();
    buffers.ropeInverseFrequencies = prefillArena->get(PrefillTensor::TargetInverseFrequencies);
    buffers.laneRows = decodeArena->batchSlice(DecodeTensor::LaneLayout, lanes);
    std::vector<MetalBuffer> current(lanes), next(lanes), currentTapes(lanes), nextTapes(lanes);
    std::array<uint32_t, kLaneCount> paths{};
    std::vector<QwenTargetPrefillSequence> sequences(lanes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      Request &entry = laneEntry(entries, lane);
      const LaneTables tables = laneTables(entry.stateLane);
      current[lane] = states.current(entry.stateLane).stateBase;
      next[lane] = states.next(entry.stateLane).stateBase;
      currentTapes[lane] = states.current(entry.stateLane).tape;
      nextTapes[lane] = states.next(entry.stateLane).tape;
      paths[lane] = states.metadata(entry.stateLane).pendingPath;
      sequences[lane] = {.lane = lane,
                         .chunk = chunkParams(items[lane].logicalPosition, step.laneCap, items[lane].pageTable),
                         .pageTables = tables.pages,
                         .indexTable = tables.index,
                         .auxiliaryIn = states.current(entry.stateLane).auxiliary};
    }
    QwenTargetDecodeBuffers decode;
    decode.step = step;
    decode.gdnStates = ops::laneTable({current, next, currentTapes, nextTapes});
    decode.gdnPendingPaths = std::span(paths).first(lanes);
    decode.tree = decodeArena->batchSlice(DecodeTensor::TreeRows, lanes);
    decode.capturedTargetHidden = decodeArena->all(DecodeTensor::CapturedTargetHidden);
    decode.finalHidden = decodeArena->all(DecodeTensor::FinalHidden);
    decode.logits = decodeArena->all(DecodeTensor::Logits);
    decode.ranks = headRanks(entries, step.rows);
    const QwenTargetPrefillChunk chunk{buffers, sequences, step.rows, &decode};
    static_cast<void>(
        targetModel->addPrefill(graph, std::span(&chunk, 1), kvPages, reads,
                                part.value_or(QwenPrefillLayers{0, geometry.target.layers}), nullptr));
  }

  // The part of an opened cycle's forward (QwenTarget::openVerify) that runs before the host's work for it ended: the
  // target's own inputs of the verify rows the draft's selector wrote, and its layers before `opening`. Such a target
  // embeds its rows and rotates them itself, so the inputs the runtime makes for the others (encodeBatchVerifyInput's
  // RoPE tables and embedded rows) are left out. The rows' tokens are in `tokens`: a step ahead's one row takes the
  // token the step before it selected (encodeOpeningAhead).
  void encodeVerifyOpening(CommandGraph &graph, std::span<Request *const> entries,
                           std::span<const ModelBatchItem> items, const ops::StepRows &step, SpilledKvReads &reads,
                           uint32_t opening, DecodeTensor tokens = DecodeTensor::InputTokens) {
    targetModel->addVerifyInput(graph, {decodeArena->batchSlice(tokens, step.lanes),
                                        decodeArena->batchSlice(DecodeTensor::TreeRows, step.lanes),
                                        decodeArena->batchSlice(DecodeTensor::LaneLayout, step.lanes), step});
    encodeTargetDecodeForward(graph, entries, items, step, reads, QwenPrefillLayers{0, opening});
  }

  // `selects` is the position a single lane's cycle selects where it is not its request's next one (samplingPolicy).
  void encodeTargetVerifyBatchPolicy(CommandGraph &graph, std::span<Request *const> entries,
                                     const ops::StepRows &step, std::optional<uint64_t> selects) {
    if (entries.empty() || entries.size() > kLaneCount || (selects && entries.size() != 1))
      throw std::invalid_argument("invalid target policy batch");
    const uint32_t lanes = static_cast<uint32_t>(entries.size());
    std::array<ops::SamplingPolicy, kLaneCount> policies{};
    std::array<uint32_t, kLaneCount> stateLanes{};
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      if (!entries[lane])
        throw std::invalid_argument("empty target policy lane");
      policies[lane] = samplingPolicy(*entries[lane], selects);
      stateLanes[lane] = entries[lane]->stateLane;
    }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    encodeTargetLogitsCapture(graph, lanes, true);
#endif
    ops::SamplingBuffers buffers = samplingBuffers(lanes);
    buffers.ranks = headRanks(entries, step.rows).rows;
    sampling.addVerify(graph, std::span(policies).first(lanes), std::move(buffers), step,
                       geometry.target.stopTokens, {penaltyTable, std::span(stateLanes).first(lanes)});
  }

  void encodeDraftStateCommitBatch(CommandGraph &graph,
                                   std::span<Request *const> entries,
                                   std::span<const ModelBatchItem> items, const ops::StepRows &step) {
    if (entries.empty() || entries.size() > kLaneCount ||
        entries.size() != items.size()) {
      throw std::invalid_argument("invalid draft state commit batch");
    }
    const uint32_t lanes = static_cast<uint32_t>(entries.size());
    auto d = [&](DecodeTensor tensor) {
      return decodeArena->batchSlice(tensor, lanes);
    };

    std::array<uint32_t, kLaneCount> startPositions{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      startPositions[lane] = static_cast<uint32_t>(items[lane].logicalPosition);
    if (dsparkModel) {
      dsparkModel->addContextCommit(graph,
                                    {.captured = d(DecodeTensor::CapturedTargetHidden),
                                     .projected = d(DecodeTensor::ContextProjected),
                                     .hidden = d(DecodeTensor::ContextHidden),
                                     .retainedRows = d(DecodeTensor::RetainedRows),
                                     .rings = dsparkRings(entries)},
                                    std::span(startPositions).first(lanes), step);
      return;
    }
    // Where decode captures states, each lane's window must take the retained rows too.
    DFlashContextBuffers buffers;
    for (uint32_t lane = 0; capturesInDecode() && lane < lanes; ++lane)
      buffers.windows.push_back(states.window(entries[lane]->stateLane));
    buffers.linearScratch = decodeArena->linearScratch();
    buffers.capturedTargetHidden = d(DecodeTensor::CapturedTargetHidden);
    buffers.projected = d(DecodeTensor::ContextProjected);
    buffers.hidden = d(DecodeTensor::ContextHidden);
    buffers.contextKv = d(DecodeTensor::ContextKv);
    buffers.ropeCos = d(DecodeTensor::DraftRopeCos);
    buffers.ropeSin = d(DecodeTensor::DraftRopeSin);
    buffers.retainedRows = d(DecodeTensor::RetainedRows);
    buffers.laneRows = d(DecodeTensor::LaneLayout);
    buffers.rings = draftRings(entries);
    draftModel->addContextCommit(graph, std::move(buffers), std::span(startPositions).first(lanes), step);
  }

  void encodeBatchAcceptance(CommandGraph &graph,
                             std::span<Request *const> lanes,
                             std::span<const uint32_t> maximumRetained, const ops::StepRows &step) {
    // The acceptance checks `maximumRetained` against the step's lane cap itself.
    if (lanes.empty() || lanes.size() > kLaneCount ||
        lanes.size() != maximumRetained.size() || std::ranges::find(lanes, nullptr) != lanes.end()) {
      throw std::invalid_argument("invalid DFlash acceptance batch");
    }
    const uint32_t width = static_cast<uint32_t>(lanes.size());
    std::array<ops::ThinkingEnds, kLaneCount> ends{};
    for (uint32_t lane = 0; lane < width; ++lane)
      ends[lane] = thinkingEnds(lanes[lane]->thinking, lanes[lane]->flags);
    sampling.addAcceptance(
        graph,
        {decodeArena->batchSlice(DecodeTensor::InputTokens, width),
         decodeArena->batchSlice(DecodeTensor::TreeRows, width),
         decodeArena->batchSlice(DecodeTensor::OutputTokens, width),
         decodeArena->batchSlice(DecodeTensor::RetainedCount, width),
         decodeArena->batchSlice(DecodeTensor::AcceptedCount, width),
         decodeArena->batchSlice(DecodeTensor::RetainedRows, width),
         decodeArena->batchSlice(DecodeTensor::LaneLayout, width)},
        step, maximumRetained, geometry.target.stopTokens, std::span(ends).first(width));
  }

  // Moves the accepted path's K/V to the slots of its depths; the verify stored it at the slots of its rows.
  void encodeKvPathCommit(CommandGraph &graph, std::span<Request *const> entries,
                          std::span<const ModelBatchItem> items, const ops::StepRows &step) {
    std::array<uint32_t, kLaneCount> committed{};
    for (uint32_t lane = 0; lane < entries.size(); ++lane)
      committed[lane] = static_cast<uint32_t>(items[lane].logicalPosition);
    const auto lanes = static_cast<uint32_t>(entries.size());
    // One commit for each page of a block, through that page's tables.
    std::vector<MetalBuffer> tables(lanes);
    const kv::Layout layout = kvPages.layout();
    for (uint32_t page = 0; page < layout.blockPages(); ++page) {
      for (uint32_t lane = 0; lane < lanes; ++lane)
        tables[lane] = laneTables(entries[lane]->stateLane).pages[page];
      targetModel->addKvPathCommit(graph, layout.forPage(page), layout.usedSlots(page),
                                   kvPages.layerExtentPages(),
                                   ops::laneTable({tables}), std::span(committed).first(lanes), step.laneCap,
                                   decodeArena->batchSlice(DecodeTensor::RetainedRows, lanes));
    }
  }

  // Commits each lane's auxiliary state. The GDN state folds the retained rows in the lane's next step instead.
  void encodeTargetStateCommit(CommandGraph &graph, std::span<Request *const> lanes,
                               std::span<const ModelBatchItem> items, const ops::StepRows &step) {
    if (lanes.empty() || lanes.size() > kLaneCount)
      throw std::invalid_argument("invalid target state commit batch");
    const uint32_t width = static_cast<uint32_t>(lanes.size());
    QwenTargetCommitBuffers buffers;
    buffers.retainedRows = decodeArena->batchSlice(DecodeTensor::RetainedRows, width);
    buffers.laneRows = decodeArena->batchSlice(DecodeTensor::LaneLayout, width);
    buffers.indexLayerBytes = kvPages.indexLayerBytes();
    for (uint32_t lane = 0; lane < width; ++lane) {
      Request &entry = laneEntry(lanes, lane);
      buffers.auxiliaryIn.push_back(states.current(entry.stateLane).auxiliary);
      buffers.auxiliaryOut.push_back(states.next(entry.stateLane).auxiliary);
      buffers.indexTables.push_back(laneTables(entry.stateLane).index);
      buffers.positions.push_back(static_cast<uint32_t>(items[lane].logicalPosition));
      buffers.behindRows[lane] = static_cast<uint32_t>(std::popcount(states.metadata(entry.stateLane).pendingPath));
    }
    targetModel->addStateCommit(graph, std::move(buffers), step);
  }

  // Captures the state at the boundary of each lane's item, folding only the retained rows before it. The
  // completion seals it only if the lane retained them all.
  void encodeDecodeCaptures(CommandGraph &graph, std::span<Request *const> entries,
                            std::span<const ModelBatchItem> items, std::span<const uint32_t> maximumRetained,
                            const ops::StepRows &step) {
    for (uint32_t lane = 0; lane < entries.size(); ++lane) {
      for (const StateCapture &capture : items[lane].stateCaptures) {
        const uint32_t rows = static_cast<uint32_t>(capture.tokens - items[lane].logicalPosition);
        if (rows > maximumRetained[lane])
          continue;
        const auto *draft = dynamic_cast<const ReplyDraft *>(capture.reservation.get());
        const auto *state = draft ? nullptr : &static_cast<QwenStateReservation &>(*capture.reservation).buffers();
        encodeCapture(graph, lane, entries[lane]->stateLane, draft ? draft->cell : state->gdn->buffers(),
                      draft ? draft->window : state->window->buffer(), rows,
                      static_cast<uint32_t>(items[lane].logicalPosition), step);
      }
    }
  }

  // Folds the first `rows` rows of the lane's retained path into `fold` and stores their context rows, from
  // `position`, in `window`.
  void encodeCapture(CommandGraph &graph, uint32_t lane, uint32_t stateLane, const GdnParityBuffers &fold,
                     const MetalBuffer &window, uint32_t rows, uint32_t position, const ops::StepRows &step) const {
    targetModel->addStateFold(graph,
                              {.retainedRows = decodeArena->get(lane, DecodeTensor::RetainedRows),
                               .laneRows = decodeArena->get(lane, DecodeTensor::LaneLayout),
                               .state = states.next(stateLane).stateBase,
                               .gdnTape = states.next(stateLane).tape,
                               .auxiliaryIn = states.current(stateLane).auxiliary,
                               .position = position,
                               .fold = fold.stateBase,
                               .foldAuxiliary = fold.auxiliary},
                              rows, step);
    // A model without a DFlash2 draft keeps no window here.
    if (!draftModel)
      return;
    ops::DraftAttention::addWindowCommit(graph, decodeArena->all(DecodeTensor::ContextHidden),
                                         window, decodeArena->get(lane, DecodeTensor::RetainedRows),
                                         decodeArena->get(lane, DecodeTensor::LaneLayout), step.rows, rows, position,
                                         geometry.draft.hiddenSize);
  }

  // The end of a decode cycle's command.
  void encodeVerifyCommit(CommandGraph &graph, std::span<Request *const> entries,
                          std::span<const ModelBatchItem> items,
                          std::span<const uint32_t> maximumRetained, const ops::StepRows &step,
                          std::optional<uint64_t> selects = {}) {
    encodeTargetVerifyBatchPolicy(graph, entries, step, selects);
    encodeBatchAcceptance(graph, entries, maximumRetained, step);
    encodeKvPathCommit(graph, entries, items, step);
    encodeTargetStateCommit(graph, entries, items, step);
    if (drafts())
      encodeDraftStateCommitBatch(graph, entries, items, step);
    encodeDecodeCaptures(graph, entries, items, maximumRetained, step);
  }

  // The target's inputs of the rows the selector wrote, their embeddings among them; `anchors` are the lanes' anchor
  // positions.
  void encodeBatchVerifyInput(CommandGraph &graph, const ops::StepRows &step, std::span<const uint32_t> anchors) {
    const MetalBuffer tree = decodeArena->batchSlice(DecodeTensor::TreeRows, step.lanes);
    const MetalBuffer layout = decodeArena->batchSlice(DecodeTensor::LaneLayout, step.lanes);
    const MetalBuffer tokens = decodeArena->batchSlice(DecodeTensor::InputTokens, step.lanes);
    targetModel->addVerifyInput(graph, {tokens, tree, layout, step});
    // A target without RoPE builds no target tables.
    if (geometry.target.rotaryPairs)
      ops::RoPE::addTreeTables(graph, layout, tree, anchors.first(step.lanes),
                               prefillArena->get(PrefillTensor::TargetInverseFrequencies),
                               decodeArena->lanesRows(TargetTensor::RopeCos, step.lanes),
                               decodeArena->lanesRows(TargetTensor::RopeSin, step.lanes), step,
                               geometry.target.ropeScaling.attentionFactor(), geometry.target.rotaryPairs);
    targetModel->addEmbedding(graph, tokens, decodeArena->lanesRows(TargetTensor::Hidden0, step.lanes), step.rows,
                              ops::StepKind::Decode);
  }

  // Emits a stop token or the last budgeted token at once, saving a cycle that would only echo it. The engine is
  // told that it has no K/V row.
  bool emitTerminalAnchor(Request &entry, ModelStepResult &result) const {
    const bool stop = isStopToken(geometry, *entry.pendingToken);
    if (!stop && entry.maxNewTokens - entry.generatedTokens != 1)
      return false;
    result.outputTokens.push_back(*entry.pendingToken);
    result.outputTokensWithoutKv = 1;
    result.finished = stop;
    ++entry.generatedTokens;
    return true;
  }

  // Teaches the draft's and the copies' acceptance from a cycle's lanes. A constrained lane's masks reject lookup
  // tokens whatever the target would choose.
  void learnAcceptance(std::span<const DecodeLaneResult> lanes) {
    // Only a DFlash2 draft writes candidates.
    const uint64_t cells =
        draftModel ? uint64_t{draftModel->blockRows(static_cast<uint32_t>(lanes.size())) - 1} * SPLASH_DRAFT_CANDIDATES
                   : 0;
    const uint32_t *candidates = contents<uint32_t>(decodeArena->all(DecodeTensor::Candidates), "draft candidates");
    std::vector<VerifyBudget::Lane> observed(lanes.size());
    for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
      const DecodeLaneResult &laneResult = lanes[lane];
      const Request &entry = *laneResult.request;
      const DraftTree tree = draftTree(lane);
      const std::span<const uint32_t> retained(retainedTokens(laneResult), laneResult.retained);
      const auto own = retained.first(std::min(laneResult.retained, laneResult.ownSelections));
      observed[lane] = {samplingEnabled(entry),
                        VerifyBudget::treeLabels(tree.tokens, tree.rows, tree.scores, tree.caps, own)};
      if (entry.lookupChain.empty() || entry.constraint == ConstraintMode::TokenMask)
        continue;
      const LookupOutcome outcome =
          lookupOutcome(entry.lookupChain, tree.tokens, tree.rows,
                        std::min<uint32_t>(laneResult.rows.rows, tree.rows.size()), retained,
                        {candidates + lane * cells, laneResult.drafted ? cells : 0});
      if (!outcome.verified.empty())
        lookupAcceptance.observe(samplingEnabled(entry), entry.lookupLength, outcome.verified, outcome.accepted);
    }
    verifyBudget->observe(observed);
  }

  // A cycle's results once its command completed. `planned` is its plan's start where its time is a sample of the
  // step costs; the time its own learning takes is left out.
  std::vector<ModelStepResult> finalizeDecode(
      std::span<DecodeLaneResult> lanes, std::span<const ModelBatchItem> items,
      CommandTiming timing, SpilledKvReads &reads, const ops::StepRows &step,
      std::optional<AwakeClock::time_point> planned, bool constrained) {
    reads.end();
    for (const KvReadFailure &failure : reads.failures())
      lanes[failure.lane].request->unreadableBlocks.push_back(failure.block);
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      DecodeLaneResult &laneResult = lanes[lane];
      auto d = [&](DecodeTensor tensor) {
        return decodeArena->get(lane, tensor);
      };
      laneResult.retained = *contents<uint32_t>(d(DecodeTensor::RetainedCount),
                                                "GPU retained token count");
      laneResult.accepted = *contents<uint32_t>(d(DecodeTensor::AcceptedCount),
                                                "GPU accepted draft count");
      laneResult.retainedRows = *contents<uint32_t>(d(DecodeTensor::RetainedRows), "GPU retained rows");
      laneResult.rows = laneRows(lane);
      const uint32_t rows = laneResult.rows.rows;
      if (rows > step.laneCap || uint64_t{laneResult.rows.first} + rows > step.rows)
        throw std::runtime_error("draft selector produced invalid lane rows");
      if (!laneResult.retained || laneResult.retained > std::min(rows, laneResult.maximumRetained) ||
          std::popcount(laneResult.retainedRows) != static_cast<int>(laneResult.retained) ||
          !(laneResult.retainedRows & 1) || laneResult.retainedRows >> (rows - 1) > 1)
        throw std::runtime_error("target policy produced invalid retention");
      if (laneResult.accepted >= rows || laneResult.accepted > laneResult.retained)
        throw std::runtime_error(
            "target accepted more than the draft proposed");
      // Check every retained token: a non-finite row can also accept a sentinel in the middle of the path.
      laneResult.failure = invalidSelection({retainedTokens(laneResult), laneResult.retained}, laneResult.rows.first,
                                            laneResult.retainedRows);
    }
    deriveDraftAhead(lanes.first(items.size()), items);
    // Only a cycle whose every lane commits teaches, and nothing learns under --verify-rows all, so that cycles repeat.
    bool commits = true;
    for (uint32_t lane = 0; lane < items.size(); ++lane)
      commits = commits && lanes[lane].failure.empty() && lanes[lane].request->unreadableBlocks.empty();
    const auto learning = AwakeClock::now();
    if (verifyBudget && commits && !forcedStep)
      learnAcceptance(lanes.first(items.size()));
    const AwakeClock::duration learned = AwakeClock::now() - learning;

    std::vector<ModelStepResult> results;
    results.reserve(items.size());
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      DecodeLaneResult &laneResult = lanes[lane];
      Request &entry = *laneResult.request;
      if (!entry.unreadableBlocks.empty()) {
        // Nothing of the cycle is committed; the engine ends the request, which may run again.
        entry.maskWords.clear();
        entry.verifyMaskRows = 0;
        results.push_back({.requestId = entry.id, .unreadableKvBlocks = std::exchange(entry.unreadableBlocks, {})});
        continue;
      }
      if (!laneResult.failure.empty()) {
        // Nothing of the cycle is committed; the engine ends the request.
        entry.resultInvalid = true;
        entry.maskWords.clear();
        entry.verifyMaskRows = 0;
        results.push_back({.requestId = entry.id,
                           .failure = std::move(laneResult.failure)});
        continue;
      }
      const uint32_t *targetTokens = retainedTokens(laneResult);
      std::vector<uint32_t> output;
      output.reserve(laneResult.retained);
      output.push_back(laneResult.currentAnchor);
      output.insert(output.end(), targetTokens,
                    targetTokens + (laneResult.retained - 1));

      // The lane's next step folds the retained rows.
      states.swapDecodeParity(entry.stateLane, laneResult.retainedRows);
      const uint64_t nextLength =
          items[lane].logicalPosition + laneResult.retained;
      states.updateLengths(
          entry.stateLane,
          advanceDraftContext(states.metadata(entry.stateLane).lengths,
                              nextLength, items[lane].logicalPosition,
                              nextLength, false, capturesInDecode()));
      entry.generatedTokens += laneResult.retained;
      commitSelected(entry, {targetTokens, laneResult.retained});
      keepGrammarChain(entry, static_cast<uint32_t>(std::bit_width(laneResult.retainedRows)),
                       targetTokens[laneResult.retained - 1]);
      entry.maskWords.clear();
      entry.verifyMaskRows = 0;
      keepChances(entry, lane, laneResult.forcedChain);
      // The speculation counts leave out rows the lane could not retain, proposals the end of thinking replaced,
      // and the last retained token, which is the next anchor.
      const uint32_t accepted =
          std::min(laneResult.accepted, laneResult.retained - 1);
      const uint32_t verified = std::min(laneResult.rows.rows, laneResult.maximumRetained) - 1;
      results.push_back({entry.id,
                         0,
                         std::move(output),
                         false,
                         DecodeStage::Regular,
                         verified - std::min(verified, laneResult.endDrafts),
                         accepted - std::min(accepted, laneResult.endDrafts)});
      ModelStepResult &result = results.back();
      if (entry.generatedTokens < entry.maxNewTokens)
        emitTerminalAnchor(entry, result);
      if (laneResult.captureLengths.targetTokens <= nextLength) {
        if (laneResult.capture) {
          result.capturedStates.push_back(states.seal(*laneResult.capture, laneResult.captureLengths));
          if (replyDraft && replyDraft->requestId == entry.id)
            replyDraft.reset();
        } else if (laneResult.draft) {
          replyDraft = laneResult.draft;
          replyDraft->lengths = laneResult.captureLengths;
        }
      }
    }

    counters.lastDecodeGpuSeconds = timing.gpuSeconds;
    counters.totalDecodeGpuSeconds += timing.gpuSeconds;
    counters.lastDecodeWallSeconds = timing.wallSeconds;
    counters.totalDecodeWallSeconds += timing.wallSeconds;
    uint32_t laid = 0, retained = 0;
    for (const DecodeLaneResult &lane : lanes.first(items.size())) {
      laid += lane.rows.rows;
      retained += lane.retained;
    }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (!stepChoices.empty() && !stepChoices.back().wallMilliseconds) {
      RuntimeInstrumentation::StepChoice &choice = stepChoices.back();
      choice.wallMilliseconds = timing.wallSeconds * 1000.0;
      choice.gpuMilliseconds = timing.gpuSeconds * 1000.0;
      choice.verified = laid;
      choice.retained = retained;
    }
#endif
    const auto sampled = [&] {
      return std::chrono::duration<double, std::milli>(AwakeClock::now() - *planned - learned).count();
    };
    if (costLine && planned && commits) {
      const double sample = sampled();
      costLine->observe(step.lanes, constrained, laid, retained, sample);
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
      stepChoices.back().sampleMilliseconds = sample;
#endif
    } else if (stepCosts && planned && commits && laid == step.rows) {
      std::array<uint32_t, kLaneCount> laneRows{};
      std::array<uint64_t, kLaneCount> contexts{};
      for (uint32_t lane = 0; lane < items.size(); ++lane) {
        laneRows[lane] = lanes[lane].rows.rows;
        contexts[lane] = items[lane].logicalPosition;
      }
      stepCosts->observeContext(step, std::span(laneRows).first(items.size()),
                                std::span(contexts).first(items.size()), sampled());
    }
    return results;
  }

  // What a constrained cycle's command tells its ticket. Metal's threads write each once, `drafted` after draftEnd and
  // `hold` before the command counts as ended.
  struct MaskExchange final {
    std::atomic<bool> drafted{false};
    bool draftFailed = false;
    double draftEnd = 0.0;
    metal::HostStepTiming hold;
  };

  // A cycle with constrained lanes, whose masks depend on the draft's tokens: the server computes them while the GPU
  // runs the target's forward, and the command holds its selection back until they came. The engine thread's alone.
  class ConstrainedDecodeTicket final : public ModelBatchTicket {
  public:
    ConstrainedDecodeTicket(Impl &impl, std::span<Request *const> lanes, std::shared_ptr<const MaskExchange> exchange,
                            DeferredMetalTicket command)
        : impl_(impl), lanes_(lanes.begin(), lanes.end()), exchange_(std::move(exchange)),
          command_(std::move(command)) {}

    void advance() override {
      if (stage_ == Stage::Draft && exchange_->drafted.load(std::memory_order_acquire)) {
        // A failed draft left nothing to ask for: wait() throws why.
        if (exchange_->draftFailed)
          abandoned_.fill(true);
        for (uint32_t lane = 0; lane < lanes_.size(); ++lane)
          if (constrained(lane) && !abandoned_[lane])
            askForMask(lane);
        stage_ = Stage::Masks;
      }
      if (stage_ != Stage::Masks)
        return;
      for (uint32_t lane = 0; lane < lanes_.size(); ++lane)
        if (constrained(lane) && !abandoned_[lane] && lanes_[lane]->maskWords.empty())
          return;
      for (uint32_t lane = 0; lane < lanes_.size(); ++lane) {
        if (!constrained(lane))
          continue;
        if (abandoned_[lane])
          impl_.admitEveryToken(lane);
        else
          impl_.uploadConstraintMasks(lane, lanes_[lane]->maskWords);
      }
      command_.proceed();
      stage_ = Stage::Selection;
    }

    std::vector<ModelMaskRequest> takeMaskRequests() override { return std::exchange(requests_, {}); }

    bool ownsMaskWait(uint64_t requestId) const noexcept override {
      const auto lane = std::ranges::find(lanes_, requestId, &Request::id);
      return stage_ != Stage::Draft && lane != lanes_.end() && (*lane)->constraint == ConstraintMode::TokenMask;
    }

    void abandonMask(uint64_t requestId) noexcept override {
      const auto lane = std::ranges::find(lanes_, requestId, &Request::id);
      if (lane == lanes_.end())
        return;
      abandoned_[static_cast<size_t>(lane - lanes_.begin())] = true;
      (*lane)->maskWords.clear();
    }

    bool ready() const noexcept override { return stage_ == Stage::Selection && command_.ready(); }

    std::vector<ModelStepResult> wait() override {
      if (!ready())
        throw std::logic_error("constrained decode ticket is not complete");
      std::vector<ModelStepResult> results = command_.wait();
      const metal::HostStepTiming &hold = exchange_->hold;
      ModelTelemetry &counters = impl_.counters;
      ++counters.constrainedMaskOverlapBatches;
      for (uint32_t lane = 0; lane < lanes_.size(); ++lane)
        counters.constrainedMaskOverlapRequests += constrained(lane);
      counters.lastConstrainedTargetForwardGpuSeconds = hold.reachedSeconds - exchange_->draftEnd;
      counters.totalConstrainedTargetForwardGpuSeconds += counters.lastConstrainedTargetForwardGpuSeconds;
      counters.lastConstrainedMaskWaitSeconds = hold.pickupSeconds;
      counters.totalConstrainedMaskWaitSeconds += hold.pickupSeconds;
      return results;
    }

    CommandSample sample() const noexcept override { return command_.sample(); }

  private:
    enum class Stage : uint8_t { Draft, Masks, Selection };

    bool constrained(uint32_t lane) const noexcept { return lanes_[lane]->constraint == ConstraintMode::TokenMask; }

    // The grammar finds each row's mask along the row's path from the anchor.
    void askForMask(uint32_t lane) {
      Request &entry = *lanes_[lane];
      const ops::LaneRows block = impl_.laneRows(lane);
      entry.maskWords.clear();
      entry.verifyMaskRows = block.rows + 1;
      const DecodeArena &arena = *impl_.decodeArena;
      const uint32_t *tokens = contents<uint32_t>(arena.all(DecodeTensor::InputTokens), "verify rows") + block.first;
      const auto *tree = contents<ops::TreeRow>(arena.all(DecodeTensor::TreeRows), "verify tree") + block.first;
      ModelMaskRequest &asked = requests_.emplace_back(entry.id, std::vector(tokens, tokens + block.rows));
      for (uint32_t row = 0; row < block.rows; ++row)
        asked.parents.push_back(row ? tree[row].parent : kNoMaskParent);
    }

    Impl &impl_;
    std::vector<Request *> lanes_;
    std::shared_ptr<const MaskExchange> exchange_;
    DeferredMetalTicket command_;
    Stage stage_ = Stage::Draft;
    // Waiting for takeMaskRequests().
    std::vector<ModelMaskRequest> requests_;
    std::array<bool, kLaneCount> abandoned_{};
  };
};

Runtime::Runtime(RuntimeContext context)
    : impl_(std::make_unique<Impl>(context)) {}

Runtime::~Runtime() = default;

void Runtime::checkHealth() { impl_->backend.checkHealth(); }

void Runtime::beginColdRequest(const ModelRequest &request,
                               uint32_t stateLane) {
  if (const StateAdmission admission = beginAt(request, stateLane); !admission.granted()) {
    throw metal::MetalAllocationError(
        std::string("unable to allocate a lane's state: ") +
            metal::allocationFailureName(admission.allocationFailure),
        admission.allocationFailure);
  }
  try {
    setDraftContextPlan(
        request.id,
        planDraftContext(0, static_cast<uint32_t>(request.prompt.size()), {}));
  } catch (...) {
    end(request.id);
    throw;
  }
}

StateAdmission Runtime::begin(const ModelRequest &request) {
  Impl::VisionRollback rollback{*impl_, impl_->vision};
  StateAdmission admission = admitIdleLane(
      impl_->states, impl_->geometry.target.lanes, [&](uint32_t lane) { return beginAt(request, lane); });
  rollback.committed = admission.granted();
  return admission;
}

void Runtime::suspend(uint64_t requestId) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident || entry.verifyMaskRows) {
    throw std::logic_error("Qwen request cannot be suspended");
  }
  impl_->releaseLane(entry);
  impl_->releaseImages(entry);
  entry.draftContextPlan.reset();
  entry.draftRebuild.reset();
  // The index is large; a resume's replay builds it again.
  entry.lookup = LookupIndex();
  entry.replayingGeneration |= entry.promptComplete;
  entry.promptComplete = false;
  entry.resident = false;
  impl_->releaseLeftStaging();
}

StateAdmission Runtime::resume(const ModelRequest &request) {
  Impl::Request &entry = impl_->request(request.id);
  if (entry.resident) {
    throw std::logic_error("Qwen request is not suspended");
  }
  if (request.prompt.size() < entry.promptTokens) {
    throw std::invalid_argument("recomputed history cannot shorten the prompt");
  }
  if (request.maxNewTokens < entry.generatedTokens) {
    throw std::invalid_argument("a resumed request's output limit is below its output");
  }
  Impl::VisionRollback rollback{*impl_, impl_->vision};
  std::vector<Impl::ImageState> images;
  StateAdmission admission = admitIdleLane(impl_->states, impl_->geometry.target.lanes, [&](uint32_t lane) {
    return impl_->activate(request, lane, images);
  });
  if (admission.granted()) {
    entry.stateLane = *admission.lane;
    entry.resident = true;
    entry.promptTokens = static_cast<uint32_t>(request.prompt.size());
    entry.tokens.assign(request.prompt.begin(), request.prompt.end());
    entry.maxNewTokens = request.maxNewTokens;
    entry.images = std::move(images);
    entry.restoredTokens = request.restoredTokens;
    impl_->bindPenalties(entry, request.prompt);
  }
  rollback.committed = admission.granted();
  return admission;
}

StateAdmission Runtime::beginAt(const ModelRequest &request, uint32_t stateLane) {
  if (!request.id || stateLane >= impl_->geometry.target.lanes || request.prompt.empty()) {
    throw std::invalid_argument("invalid executor request activation");
  }
  if (impl_->requests.contains(request.id)) {
    throw std::logic_error("request is already active");
  }
  Impl::Request entry;
  entry.id = request.id;
  entry.promptTokens = static_cast<uint32_t>(request.prompt.size());
  entry.tokens.assign(request.prompt.begin(), request.prompt.end());
  entry.maxNewTokens = request.maxNewTokens;
  entry.sampling = request.sampling;
  entry.constraint = request.constraint;
  entry.flags = request.flags;
  entry.thinking = startThinking(request.thinkingBudget, request.flags, request.prompt);
  entry.scoreTokens.assign(request.scoreTokens.begin(),
                           request.scoreTokens.end());
  std::vector<Impl::ImageState> images;
  const StateAdmission admission = impl_->activate(request, stateLane, images);
  if (!admission.granted())
    return admission;
  entry.stateLane = stateLane;
  entry.resident = true;
  entry.images = std::move(images);
  entry.restoredTokens = request.restoredTokens;
  impl_->bindPenalties(entry, request.prompt);
  auto [_, inserted] = impl_->requests.emplace(request.id, std::move(entry));
  if (!inserted) {
    throw std::logic_error("request insertion lost uniqueness");
  }
  return admission;
}

std::unique_ptr<StateRestore> Runtime::beginRestore(
    uint64_t requestId, uint32_t boundary,
    std::shared_ptr<const CompositeState> state, bool restoreDraft,
    std::function<void()> completion) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident || !state || boundary >= entry.promptTokens)
    throw std::invalid_argument("invalid state restore");
  return impl_->states.beginRestore(entry.stateLane, *state, restoreDraft,
      std::move(completion), [this, requestId, boundary, restoreDraft] {
        finishRestore(requestId, boundary, restoreDraft);
      });
}

void Runtime::finishRestore(uint64_t requestId, uint32_t restoredPrefixLength,
                            bool restoreDraftState) {
  Impl::Request &entry = impl_->request(requestId);
  // A shorter restore would replay rows of images that were never staged.
  if (restoredPrefixLength < entry.restoredTokens)
    throw std::invalid_argument("restore stops before images its activation left out");
  if (!restoreDraftState)
    ++impl_->counters.draftStateRestoreSkipped;
  const QwenLogicalLengths &lengths =
      impl_->states.metadata(entry.stateLane).lengths;
  if (lengths.targetTokens != restoredPrefixLength ||
      (restoreDraftState &&
       !lengths.hasCompleteDraftWindow(kDraftCacheStride)) ||
      (!restoreDraftState && lengths.draftLength != 0)) {
    throw std::invalid_argument("prefix logical length does not match state");
  }
  // Release images the restore covers beyond those activation left out. Their spans stay: later rotary positions
  // depend on their grids.
  for (Impl::ImageState &image : entry.images) {
    if (image.span.end() <= restoredPrefixLength) {
      image.rows.reset();
    }
  }
  entry.promptComplete = false;
  if (!entry.replayingGeneration) {
    entry.finalTargetHidden.clear();
    entry.pendingToken.reset();
  }
  entry.draftContextPlan.reset();
  entry.draftRebuild.reset();
  if (restoreDraftState)
    entry.draftRebuild = Impl::Request::DraftRebuild{
        static_cast<uint32_t>(lengths.draftBase), lengths.draftLength};
}

void Runtime::setDraftContextPlan(uint64_t requestId, DraftContextPlan plan) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident || plan.replayEnd != entry.promptTokens) {
    throw std::invalid_argument("draft context plan does not match request");
  }
  const uint64_t current =
      impl_->states.metadata(entry.stateLane).lengths.targetTokens;
  if (plan.replayBegin != current)
    throw std::invalid_argument("draft context plan restore boundary is stale");
  entry.draftContextPlan = std::move(plan);
}

PromptReads *Runtime::promptReads() const noexcept { return impl_->targetModel->promptReads(); }

std::vector<ModelStepResult>
Runtime::prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items) {
  return prefillAsync(plan, items, {})->wait();
}

bool Runtime::awaitsImages(const BatchItem &item) const {
  return std::ranges::any_of(impl_->request(item.requestId).images,
                             [&](const Impl::ImageState &image) { return Impl::awaits(item, image); });
}

bool Runtime::encodesImage(uint64_t requestId) const {
  const std::shared_ptr<Impl::ImageRows> partly = impl_->partEncodedRows();
  return partly && std::ranges::any_of(impl_->request(requestId).images,
                                       [&](const Impl::ImageState &image) { return image.rows == partly; });
}

std::unique_ptr<ModelBatchTicket> Runtime::encodeImages(std::span<const BatchItem> items, double milliseconds,
                                                        std::function<void()> completion) {
  struct Image final {
    std::shared_ptr<Impl::ImageRows> rows;
    ops::ImageGrid grid;
    uint32_t blocks = 0; // that ran
  };
  Impl *const impl = impl_.get();
  const std::shared_ptr<Impl::ImageRows> partly = impl->partEncodedRows();
  std::vector<Image> images;
  for (const BatchItem &item : items)
    for (const Impl::ImageState &image : impl->request(item.requestId).images)
      if (Impl::awaits(item, image) && std::ranges::find(images, image.rows, &Image::rows) == images.end())
        images.push_back({image.rows, image.span.grid(), image.rows == partly ? impl->partEncoded.blocks : 0});
  if (images.empty())
    return nullptr;
  if (!impl->vision)
    throw std::logic_error("image request has no vision encoder");
  // An image in parts goes on first, as another one's rows would replace its own in the arena.
  std::ranges::stable_partition(images, [&](const Image &image) { return image.rows == partly; });
  const ops::VisionLayout &layout = impl->model.vision.tensors.layout;
  CommandGraph graph;
  double products = 0.0;
  size_t count = 0;
  for (bool whole = true; whole && count < images.size(); ++count) {
    Image &image = images[count];
    const double block = ops::blockProducts(layout, image.grid);
    const double fits = impl->encodeRate > 0.0 ? (milliseconds / impl->encodeRate - products) / block : 0.0;
    // One block at least, whatever its time.
    const auto blocks = static_cast<uint32_t>(std::clamp(fits, count ? 0.0 : 1.0, double(layout.depth - image.blocks)));
    if (!blocks)
      break;
    impl->counters.imageEncodes += !image.blocks;
    impl->vision->encode(graph, image.grid, image.rows->pixels, image.rows->embeddings,
                         {image.blocks, image.blocks + blocks});
    image.blocks += blocks;
    products += blocks * block;
    whole = image.blocks == layout.depth;
  }
  images.resize(count);
  auto finish = [impl, encoder = impl->vision, depth = layout.depth, products, images = std::move(images),
                 items = std::vector(items.begin(), items.end())](CommandTiming &timing) {
    for (const Image &image : images)
      image.rows->encoded = image.blocks == depth;
    const Image &last = images.back();
    impl->partEncoded = last.rows->encoded ? Impl::PartEncoded{} : Impl::PartEncoded{last.rows, encoder, last.blocks};
    impl->encodeRate = timing.gpuSeconds * 1e3 / products;
    impl->counters.totalPrefillWallSeconds += timing.wallSeconds;
    impl->counters.totalPrefillGpuSeconds += timing.gpuSeconds;
    std::vector<ModelStepResult> results(items.size());
    for (size_t index = 0; index < items.size(); ++index) results[index].requestId = items[index].requestId;
    return results;
  };
  return std::make_unique<DeferredMetalTicket>(impl->backend.submitCommandAsync(graph.command(), std::move(completion)),
                                               std::move(finish), WorkCount({}, nullptr));
}

std::unique_ptr<ModelBatchTicket>
Runtime::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                std::function<void()> completion) {
  // Requests may have left while another command ran.
  impl_->releaseLeftStaging();
  switch (plan.kind) {
  case WorkKind::Prefill:
    return prefillAsync(plan, items, std::move(completion));
  case WorkKind::Decode:
    return decodeAsync(plan, items, std::move(completion));
  }
  throw std::logic_error("unknown model work kind");
}

std::unique_ptr<ModelBatchTicket>
Runtime::prefillAsync(const BatchPlan &plan,
                      std::span<const ModelBatchItem> items,
                      std::function<void()> completion) {
  impl_->requireCommand(plan, items);
  validatePlan(plan, items, WorkKind::Prefill);
  impl_->replyDraft.reset();
  if (plan.decodeStage != DecodeStage::Regular) {
    throw std::invalid_argument("Qwen prefill cannot resume a mask plan");
  }
  const QwenPrefillLayers layers = impl_->passLayers(plan);
  const bool begins = !layers.first, ends = layers.end == impl_->geometry.target.layers;

  std::vector<Impl::Request *> entries(items.size());
  // An abandoned command's passes may have left blocks here.
  for (uint32_t lane = 0; begins && lane < items.size(); ++lane)
    impl_->request(items[lane].requestId).unreadableBlocks.clear();
  CommandGraph graph = impl_->newGraph(Impl::GraphSite::Prefill);
  if (impl_->aneFfn) {
    uint32_t rows = 0;
    for (const ModelBatchItem &item : items) rows += item.tokenCount;
    impl_->aneFfn->begin(impl_->aneFfn->steps(rows));
  }
  const std::shared_ptr<SpilledKvReads> reads = impl_->prefillReads(items, layers);
  auto outputs = impl_->encodePrefillGraph(graph, items, entries, *reads, layers);
  impl_->recordGraph(Impl::GraphSite::Prefill, graph);
  // A captured state starts from the lane's window as it is now. Copy it before the first pass runs: the command
  // overwrites the window, and a rerun would find it overwritten.
  for (uint32_t lane = 0; begins && lane < items.size(); ++lane)
    for (const Impl::PrefillStateCapture &capture : outputs[lane].stateCaptures)
      if (!capture.atEnd)
        impl_->states.copyWindow(entries[lane]->stateLane, *capture.reservation);
  // The completion's items hold the states' reservations through every run of the command.
  std::vector<ModelBatchItem> copiedItems(items.begin(), items.end());
  Impl *impl = impl_.get();
  auto finish = [impl, entries, outputs, reads, layers, ends,
                 items = std::move(copiedItems)](CommandTiming &timing) mutable {
    // The GPU runs a chunk whose Neural Engine work failed again, alone. That is safe only because nothing of the
    // chunk is committed above: the rerun must find state, lengths and image rows as the first run did.
    if (impl->aneFfn && !impl->aneFfn->finish(timing)) {
      reads->end();
      CommandGraph again;
      // The rerun may split the rows differently, so its row and capture spans replace the first run's.
      outputs = impl->encodePrefillGraph(again, items, entries, *reads, layers);
      const CommandTiming rerun = impl->backend.submitCommandAsync(again.command()).wait();
      timing.gpuSeconds += rerun.gpuSeconds;
      timing.wallSeconds += rerun.wallSeconds;
      ++impl->counters.aneFfnReruns;
    }
    reads->end();
    for (const KvReadFailure &failure : reads->failures())
      entries.at(failure.lane)->unreadableBlocks.push_back(failure.block);
    // A pass before the last commits nothing.
    if (!ends) {
      impl->counters.totalPrefillWallSeconds += timing.wallSeconds;
      impl->counters.totalPrefillGpuSeconds += timing.gpuSeconds;
      std::vector<ModelStepResult> results(items.size());
      for (uint32_t lane = 0; lane < items.size(); ++lane) results[lane].requestId = entries[lane]->id;
      return results;
    }
    // A row that is not finite reaches the lane's last row through the recurrent state or attention, unless this GPU's
    // attention ignores it for every reader, so that row is the only one to check. Such a lane commits nothing.
    std::array<bool, kLaneCount> finite{};
    for (uint32_t lane = 0; lane < items.size(); ++lane)
      finite[lane] = impl->finiteRow(outputs[lane].lastRow);

    std::vector<ModelStepResult> results;
    results.reserve(items.size());
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      Impl::Request &entry = *entries[lane];
      const ModelBatchItem &item = items[lane];
      const uint64_t nextLength = item.logicalPosition + item.tokenCount;
      if (!entry.unreadableBlocks.empty()) {
        // Nothing of the chunk is committed; the engine ends the request, which may run again.
        results.push_back({.requestId = entry.id,
                           .consumedPromptTokens = item.tokenCount,
                           .unreadableKvBlocks = std::exchange(entry.unreadableBlocks, {})});
        continue;
      }
      if (!finite[lane]) {
        // Nothing of the chunk is committed; the engine ends the request.
        entry.resultInvalid = true;
        results.push_back({.requestId = entry.id,
                           .consumedPromptTokens = item.tokenCount,
                           .failure = "target prefill row is not finite"});
        continue;
      }
      std::optional<uint32_t> selected;
      if (nextLength == entry.promptTokens && !entry.replayingGeneration &&
          entry.scoreTokens.empty() && entry.constraint == ConstraintMode::None) {
        selected = impl->initialToken(lane);
        if (std::string failure = impl->invalidSelection({&*selected, 1}, lane, 1);
            !failure.empty()) {
          // Nothing of the chunk is committed; the engine ends the request.
          entry.resultInvalid = true;
          results.push_back({.requestId = entry.id,
                             .consumedPromptTokens = item.tokenCount,
                             .failure = std::move(failure)});
          continue;
        }
      }
      impl->states.swapParity(entry.stateLane);
      entry.draftRebuild.reset();
      QwenLogicalLengths lengths = impl->states.metadata(entry.stateLane).lengths;
      lengths.targetTokens = nextLength;
      for (const DispatchDraftCaptureSpan &capture : outputs[lane].captures) {
        lengths = Impl::advanceDraftContext(lengths, nextLength,
                                            capture.absoluteBegin,
                                            capture.absoluteEnd,
                                            capture.resetDraftState, true);
        impl->counters.draftContextRowsActive += capture.activeRows;
        impl->counters.draftContextRowsMaterialization +=
            capture.materializationRows;
        if (capture.resetDraftState)
          ++impl->counters.draftStateResets;
      }
      impl->counters.targetPrefillRows += item.tokenCount;
      impl->counters.draftContextRowsAvoided +=
          item.tokenCount - Impl::captureRows(outputs[lane].captures);
      impl->states.updateLengths(entry.stateLane, lengths);
      entry.promptComplete = nextLength == entry.promptTokens;
      ModelStepResult result{entry.id, item.tokenCount, {}, false,
                             DecodeStage::Regular, 0, 0};
      if (entry.promptComplete && !entry.replayingGeneration) {
        entry.pendingToken.reset();
        if (!entry.scoreTokens.empty()) {
          // Raw fp32 logits at the final prompt position, in requested order.
          const float *row =
              contents<float>(impl->decodeArena->rows(DecodeTensor::Logits, {lane, 1}), "score logits");
          result.scoreLogits.reserve(entry.scoreTokens.size());
          for (uint32_t token : entry.scoreTokens) {
            const float logit = row[token];
            if (!std::isfinite(logit)) {
              // A numerical outcome of this request alone: failing its lane lets the batch survive.
              result.scoreLogits.clear();
              result.failure = "score logit is not finite";
              entry.resultInvalid = true;
              break;
            }
            result.scoreLogits.push_back(logit);
          }
          result.finished = true;
        } else if (selected) {
          impl->commitSelected(entry, {&*selected, 1});
          // The client gets the first token now, before the decode cycle that would echo it.
          if (!impl->emitTerminalAnchor(entry, result))
            result.firstToken = entry.pendingToken;
        } else {
          // The first token waits for the request's first mask.
          impl->captureFinalHidden(entry, lane);
          entry.decodeStage = DecodeStage::ApplyInitialMask;
          result.nextDecodeStage = DecodeStage::ApplyInitialMask;
        }
      }
      if (entry.promptComplete)
        entry.replayingGeneration = false;
      if (result.failure.empty())
        result.capturedStates = impl->sealStates(entry, outputs[lane].stateCaptures);
      results.push_back(std::move(result));
    }

    // After the states above took the image rows they hold.
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      if (!finite[lane])
        continue;
      const uint64_t chunkEnd = items[lane].logicalPosition + items[lane].tokenCount;
      for (Impl::ImageState &image : entries[lane]->images) {
        if (!image.rows)
          continue;
        if (image.span.offset < chunkEnd)
          image.rows->pixels = MetalBuffer{};
        // The cache owns the rows from here on, so a reclaim can free them while the request decodes.
        if (image.span.end() <= chunkEnd) {
          impl->retain(image.rows);
          image.rows.reset();
        }
      }
    }
    // Images read only by lanes that failed are encoded again by their next use.
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      if (finite[lane])
        continue;
      for (Impl::ImageState &image : entries[lane]->images)
        if (image.rows && image.rows->pixels)
          image.rows->encoded = false;
    }
    impl->counters.lastPrefillWallSeconds = timing.wallSeconds;
    impl->counters.totalPrefillWallSeconds += timing.wallSeconds;
    impl->counters.lastPrefillGpuSeconds = timing.gpuSeconds;
    impl->counters.totalPrefillGpuSeconds += timing.gpuSeconds;
    return results;
  };
  std::array<PrefillLane, kLaneCount> lanes{};
  for (uint32_t lane = 0; lane < items.size(); ++lane)
    lanes[lane] = {static_cast<uint32_t>(items[lane].logicalPosition), items[lane].tokenCount};
  WorkCount count(prefillCommandWork(impl_->geometry.target, std::span(lanes).first(items.size()), plan.layer,
                                     plan.passes - plan.pass),
                  impl_->model.expertStore(), reads);
  auto ticket = std::make_unique<DeferredMetalTicket>(
      impl->aneFfn ? impl->aneFfn->commit(graph, completion)
                   : impl->backend.submitCommandAsync(graph.command(), completion),
      std::move(finish), std::move(count));
  for (uint32_t lane = 0; lane < items.size(); ++lane)
    Impl::followPrompt(*entries[lane], items[lane].logicalPosition + items[lane].tokenCount);
  return ticket;
}

std::vector<ModelStepResult>
Runtime::decode(const BatchPlan &plan, std::span<const ModelBatchItem> items) {
  return decodeAsync(plan, items, {})->wait();
}

std::unique_ptr<ModelBatchTicket>
Runtime::decodeAsync(const BatchPlan &plan,
                     std::span<const ModelBatchItem> items,
                     std::function<void()> completion) {
  const auto planned = AwakeClock::now();
  impl_->requireCommand(plan, items);
  validatePlan(plan, items, WorkKind::Decode);
  if (plan.decodeStage != DecodeStage::Regular) {
    impl_->dropDraftAhead();
    return impl_->submitInitialSelection(items, std::move(completion));
  }
  // Wait for a tail this cycle does not continue before writing what it reads. A tail that opens the cycle the last one
  // foresaw (StepAhead) waits for this one's rows to be known, before which the host writes nothing it reads.
  const Impl::DraftLayers layers =
      impl_->continuesDraftAhead(items) ? Impl::DraftLayers::RanAhead : Impl::DraftLayers::Run;
  const std::optional<StepAhead> foreseenStep = std::exchange(impl_->stepAhead, std::nullopt);
  if (layers == Impl::DraftLayers::Run && !foreseenStep)
    impl_->backend.settleTail();

  const uint32_t width = static_cast<uint32_t>(items.size());
  std::vector<Impl::DecodeLaneResult> lanes(width);
  std::array<Impl::Request *, kLaneCount> requests{};
  std::array<uint64_t, kLaneCount> logicalPositions{};
  std::array<uint32_t, kLaneCount> maximumRetained{}, depths{}, holds{};
  std::vector<Impl::LaneProposals> proposals(width);
  std::vector<std::vector<float>> curves(width);
  bool constrained = false;
  for (uint32_t lane = 0; lane < width; ++lane) {
    const ModelBatchItem &item = items[lane];
    Impl::Request &entry = impl_->request(item.requestId);
    constrained = constrained || entry.constraint == ConstraintMode::TokenMask;
    if (entry.decodeStage != DecodeStage::Regular) {
      throw std::logic_error("request decode stage does not match decode plan");
    }
    if (!entry.pendingToken)
      throw std::logic_error("decode request has no current anchor");
    if (entry.draftRebuild)
      throw std::logic_error("a restored lane computes its draft rings in a prefill chunk");
    const uint32_t remaining = entry.maxNewTokens - entry.generatedTokens;
    if (!remaining)
      throw std::logic_error("completed request was decoded");
    if (isStopToken(impl_->geometry, *entry.pendingToken) || remaining == 1) {
      throw std::logic_error("terminal anchor was not emitted on selection");
    }

    if (!entry.maskWords.empty())
      throw std::logic_error("constrained request has stale mask state");
    // As deep as the lane could retain, and no deeper than the thinking left before a cutoff. Under --verify-rows
    // all the output left must not matter, so that an answer does not change with its output limit.
    const ops::SamplingPolicy policy = Impl::samplingPolicy(entry);
    const std::optional<ops::ThinkingCutoff> &cutoff = policy.thinkingCutoff;
    const uint32_t left = impl_->verifyBudget ? remaining : kDecodeRows;
    depths[lane] = std::min({left, kDecodeRows, cutoff && cutoff->row ? cutoff->row + 1 : kDecodeRows}) - 1;
    proposals[lane] = impl_->proposeChain(entry, lane, policy, depths[lane]);
    curves[lane] = impl_->laneCurve(entry, proposals[lane], depths[lane]);
    // A forced chain, and one that is its whole tree, grow no tree beside them; DSpark's tree is no deeper than
    // its block.
    holds[lane] = 1 + (proposals[lane].forced || proposals[lane].alone ? proposals[lane].chain()
                       : impl_->dsparkModel ? std::min(impl_->dsparkBlock(), depths[lane])
                                            : depths[lane]);
    requests[lane] = &entry;
    logicalPositions[lane] = item.logicalPosition;
  }
  // Every part of the cycle must lay out these rows alike.
  const StepCosts::Choice choice = impl_->chooseStep(curves, std::span(holds).first(width),
                                                     std::span(logicalPositions).first(width), constrained,
                                                     plan.cycleBoundMilliseconds);
  const ops::StepRows step = choice.step;
  // The cycle the last one foresaw finds its opening layers run, on the token that one selected.
  const PlannedCycle cycle = impl_->plannedCycle(std::span<Impl::Request *const>(requests.data(), width), items,
                                                 proposals.front().chain(), step, choice.floor);
  const bool opened = foreseenStep && foreseenStep->is(cycle, impl_->backend.tailFollows(), impl_->selectedToken());
  if (foreseenStep && !opened)
    impl_->backend.settleTail();
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  if ((impl_->stepCosts || impl_->costLine) && !impl_->forcedStep) {
    uint32_t chances = 0;
    for (const std::vector<float> &curve : curves)
      chances += static_cast<uint32_t>(curve.size());
    impl_->stepChoices.push_back({.lanes = width,
                                  .rows = step.rows,
                                  .laneCap = step.laneCap,
                                  .chances = chances,
                                  .expected = choice.expected,
                                  .cost = choice.milliseconds,
                                  .contextCost = impl_->stepCosts ? impl_->stepCosts->contextCost() : 0.0,
                                  .floor = choice.floor,
                                  .continuesTail = layers == Impl::DraftLayers::RanAhead});
  }
#endif
  // Whether the cycle runs its draft, and whether its tail runs the next one's. Only a whole batch may skip either; a
  // mixed one needs the draft's chances. A forced step is timed with both.
  const bool forced = impl_->forcedStep.has_value();
  // DSpark runs every cycle, as it places the latents its commit writes (DSparkDraft::addDecode).
  bool drafted = impl_->dsparkModel || (forced && impl_->draftModel), ahead = forced && impl_->draftModel;
  for (uint32_t lane = 0; lane < width; ++lane) {
    const ModelBatchItem &item = items[lane];
    Impl::Request &entry = *requests[lane];
    const uint32_t remaining = entry.maxNewTokens - entry.generatedTokens;
    Impl::DecodeLaneResult &laneResult = lanes[lane];
    laneResult.request = &entry;
    laneResult.currentAnchor = *entry.pendingToken;
    // The step gives every other lane at least one row.
    const uint32_t most = std::min(step.laneCap, step.rows - (width - 1));
    laneResult.maximumRetained = std::min(remaining, most);
    laneResult.forcedChain = proposals[lane].forced;
    drafted = drafted || (impl_->draftModel &&
                          LookupAcceptance::needsDraft(proposals[lane].chances, std::min(most, holds[lane])));
    // The next step is not chosen yet and may give the lane a whole block.
    const std::vector<float> next = impl_->nextCopyChances(entry, laneResult.maximumRetained);
    ahead = ahead || (impl_->draftModel && LookupAcceptance::needsDraft(next, kDecodeRows));
    if (const auto cutoff = Impl::samplingPolicy(entry).thinkingCutoff) {
      laneResult.endDrafts = cutoff->replacedProposals();
      laneResult.ownSelections = std::min(cutoff->row, ExecutionLimits::targetVerifyRows);
    }

    // The CPU knows the start of the verify path: the anchor, then the host chain as far as the step may reach.
    std::array<uint32_t, kDecodeRows> path{*entry.pendingToken};
    const uint32_t chain = std::min(proposals[lane].chain(), step.laneCap - 1);
    std::copy_n(contents<uint32_t>(impl_->decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens"), chain,
                path.begin() + 1);
    impl_->prepareDecodeLane(entry, item, lane, width, std::span(path).first(1 + chain), layers);
    impl_->prepareDecodeCapture(entry, item, laneResult);
    maximumRetained[lane] = laneResult.maximumRetained;
  }
  for (Impl::DecodeLaneResult &lane : lanes)
    lane.drafted = drafted;
  // The GPU derives the next draft's tokens, and a streamed token table's rows wait for the host.
  ahead = ahead && !impl_->targetModel->stagesDraftTokens();

  const std::span<Impl::Request *const> entries(requests.data(), width);
  CommandGraph draft = impl_->newGraph(Impl::GraphSite::DecodeDraft);
  impl_->encodeDraftBatchGraph(draft, entries, {logicalPositions.data(), width}, {depths.data(), width},
                               proposals, step, choice.floor, layers, drafted);
  impl_->recordGraph(Impl::GraphSite::DecodeDraft, draft);
  std::shared_ptr<SpilledKvReads> reads = impl_->decodeReads(items);
  WorkCount count({}, impl_->model.expertStore(), reads);
  // A target may open the cycle (QwenTarget::openVerify): the draft's part then also holds its verify input and its
  // first layers, so that the GPU works while the host reads what the layers after them read and builds those. The
  // opening layers write the step's scratch alone.
  uint32_t opening = 0;
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  if (impl_->treeTokens.empty())
#endif
    opening = impl_->targetModel->openVerify(step);
  if (opened && !opening)
    throw std::logic_error("a step ahead opened a cycle its target does not open");
  if (opening && !opened) {
    impl_->encodeVerifyOpening(draft, entries, items, step, *reads, opening);
    impl_->recordGraph(Impl::GraphSite::DecodeDraft, draft);
  }
  // The GPU runs the draft's part while the host builds the target's, so nothing below may write a buffer the draft
  // reads. If the target's part cannot be built, the draft has changed nothing a lane keeps.
  CommandGraph target = impl_->newGraph(Impl::GraphSite::DecodeTarget);
  std::shared_ptr<Impl::MaskExchange> exchange;
  std::function<void(bool, double)> draftEnded;
  if (constrained) {
    exchange = std::make_shared<Impl::MaskExchange>();
    draftEnded = [exchange, completion](bool succeeded, double ended) {
      exchange->draftFailed = !succeeded;
      exchange->draftEnd = ended;
      exchange->drafted.store(true, std::memory_order_release);
      if (completion)
        completion();
    };
  }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  // The host replaces them before the target's forward, and the masks are asked for after that.
  if (constrained && !impl_->treeTokens.empty())
    target.host([impl = impl_.get(), requests, width, ended = std::exchange(draftEnded, {})] {
      for (uint32_t lane = 0; lane < width; ++lane)
        impl->writeReplacedTreeTokens(lane, requests[lane]->id);
      ended(true, 0.0);
    });
#endif
  const auto targetPart = [&] {
    impl_->targetModel->startVerifyReads();
    if (!opening)
      impl_->encodeBatchVerifyInput(target, step, impl_->anchorPositions(entries, items));
    impl_->encodeTargetDecodeForward(target, entries, items, step, *reads,
                                     QwenPrefillLayers{opening, impl_->geometry.target.layers});
    if (constrained)
      target.hold([exchange](const metal::HostStepTiming &timing) { exchange->hold = timing; });
    impl_->encodeVerifyCommit(target, entries, items, {maximumRetained.data(), width}, step);
    impl_->recordGraph(Impl::GraphSite::DecodeTarget, target);
    metal::Command command = target.command();
    // The host's reads end behind the part's encoding (finishVerifyReads), before the GPU may gather their rows.
    if (opening)
      command.ready = [&] { impl_->targetModel->finishVerifyReads(); };
    return command;
  };

  std::vector<ModelBatchItem> copiedItems(items.begin(), items.end());
  Impl *impl = impl_.get();
  // Measured step costs take samples from unconstrained cycles only; a cost line takes both. Both price the draft.
  const bool priced = drafted || !impl_->drafts();
  const bool samples = !impl_->forcedStep && priced && (impl_->costLine || (impl_->stepCosts && !constrained));
  auto finish = [impl, lanes = std::move(lanes), reads, items = std::move(copiedItems), step,
                 planned = samples ? std::optional(planned) : std::nullopt,
                 constrained](CommandTiming timing) mutable {
    return impl->finalizeDecode(lanes, items, timing, *reads, step, planned, constrained);
  };
  // The tail runs the next cycle's draft layers, so the GPU does not idle while the host takes these results.
  CommandGraph tail = impl_->newGraph(Impl::GraphSite::DecodeAhead);
  const std::function<metal::Command()> tailPart = [&] {
    impl_->encodeDraftAhead(tail, entries, std::span(logicalPositions).first(width));
    impl_->recordGraph(Impl::GraphSite::DecodeAhead, tail);
    return tail.command();
  };
  // A target that opens its cycles may open the next one in the tail: a cycle of one row without a draft foresees it
  // but for its token, which the GPU has as this cycle ends (StepAhead). The host meanwhile builds the rest of that
  // cycle's command, and once it saw the token and planned that very cycle, submits it.
  if (opening)
    if (const std::optional<PlannedCycle> next = Impl::foreseen(cycle, items.front())) {
      ModelBatchItem following = items.front();
      following.logicalPosition = next->position;
      const auto openingPart = [&] {
        impl_->encodeOpeningAhead(tail, entries, following, step, opening);
        impl_->recordGraph(Impl::GraphSite::DecodeAhead, tail);
        return tail.command();
      };
      CommandGraph kept = impl_->newGraph(Impl::GraphSite::DecodeTarget);
      const auto keptPart = [&] {
        impl_->encodeRestAhead(kept, entries, following, *next, opening);
        impl_->recordGraph(Impl::GraphSite::DecodeTarget, kept);
        return kept.command();
      };
      CommandTicket command = impl_->submitCycle(draft, targetPart, std::move(completion), openingPart, opened,
                                                 std::move(draftEnded), keptPart);
      if (const uint64_t follows = impl_->backend.tailFollows())
        impl_->stepAhead = StepAhead{follows, *next};
      return std::make_unique<DeferredMetalTicket>(std::move(command), std::move(finish), std::move(count));
    }
  CommandTicket command = impl_->submitCycle(draft, targetPart, std::move(completion),
                                             ahead ? tailPart : nullptr,
                                             layers == Impl::DraftLayers::RanAhead || opened, std::move(draftEnded));
  if (const uint64_t follows = impl_->backend.tailFollows()) {
    Impl::DraftAhead next{.follows = follows};
    for (const Impl::Request *entry : entries)
      next.lanes.push_back({.request = entry->id, .stateLane = entry->stateLane});
    impl_->draftAhead = std::move(next);
  }
  DeferredMetalTicket ticket(std::move(command), std::move(finish), std::move(count));
  if (constrained)
    return std::make_unique<Impl::ConstrainedDecodeTicket>(*impl_, entries, std::move(exchange), std::move(ticket));
  return std::make_unique<DeferredMetalTicket>(std::move(ticket));
}

uint32_t Runtime::residentLane(uint64_t requestId) const {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident)
    throw std::logic_error("request is not resident");
  return entry.stateLane;
}

std::shared_ptr<StateReservation> Runtime::reserveState(uint64_t requestId, uint32_t tokens,
                                                        metal::AllocationFailure &refusal) {
  static_cast<void>(residentLane(requestId));
  if (!tokens || tokens % kv::kPageTokens)
    throw std::invalid_argument("a state boundary is page-aligned");
  return impl_->states.reserve(refusal);
}

bool Runtime::capturesInDecode() const noexcept { return impl_->capturesInDecode(); }

std::shared_ptr<StateReservation> Runtime::borrowReply(uint64_t requestId) {
  const auto layout = impl_->states.layout();
  const uint64_t cell = layout.target.cachedCellBytes();
  if (!cell)
    return {};
  const uint32_t slot = impl_->replyDraft ? impl_->replyDraft->slot ^ 1 : 0;
  auto &backend = impl_->backend;
  const auto space = impl_->prefillArena->borrowTarget(backend, alignUp(layout.cachedBytes()), slot);
  if (!space)
    return {};
  auto draft = std::make_shared<Impl::ReplyDraft>();
  draft->requestId = requestId;
  draft->slot = slot;
  draft->cell = cachedCellBuffers(backend, backend.view(space, 0, cell), layout.target);
  draft->window = backend.view(space, cell, layout.draft.windowBytes());
  return draft;
}

uint32_t Runtime::stagedReply(uint64_t requestId) const noexcept {
  const auto &draft = impl_->replyDraft;
  return draft && draft->requestId == requestId ? static_cast<uint32_t>(draft->lengths.targetTokens) : 0;
}

std::shared_ptr<const CompositeState>
Runtime::finishReply(uint64_t requestId) {
  if (!stagedReply(requestId))
    return {};
  // The decode ticket has drained, but a speculative next draft may still read the departing lane's rings.
  impl_->dropDraftAhead();
  auto draft = std::exchange(impl_->replyDraft, {});
  auto &entry = impl_->request(requestId);
  impl_->releaseLane(entry);
  entry.resident = false;
  return impl_->states.saveReply(draft->cell.stateBase, draft->window, draft->lengths);
}

std::shared_ptr<const CompositeState> Runtime::snapshot(uint64_t requestId) {
  const uint32_t lane = residentLane(requestId);
  std::shared_ptr<const CompositeState> state = impl_->states.snapshot(lane);
  if (!state)
    return state;
  return impl_->holdStraddledRows(impl_->request(requestId),
                                  impl_->states.metadata(lane).lengths.targetTokens,
                                  std::move(state));
}

bool Runtime::canSnapshotToDisk() const noexcept {
  return impl_->states.canSnapshotToDisk();
}

std::unique_ptr<StateOffload>
Runtime::snapshotToDisk(uint64_t requestId, std::function<void()> completion) {
  return impl_->states.snapshotToDisk(residentLane(requestId), std::move(completion));
}

CommandLimits Runtime::commandLimits() const noexcept {
  CommandLimits limits = impl_->limits;
  if (impl_->aneFfn && !impl_->aneFfn->splits(limits.minimumUnitRows)) limits.minimumUnitRows = 1;
  // --verify-rows all promises a request alone the same rows each time, whatever the store holds and the SSD takes.
  if (!impl_->verifyBudget)
    limits.tableLayer = 0;
  else if (const ExpertStore *store = impl_->model.expertStore())
    limits.streamsWeights = !store->whole();
  return limits;
}

bool Runtime::readIdle() {
  ExpertStore *store = impl_->model.expertStore();
  return store && store->fillFree();
}

CommandWork Runtime::prefillWork(std::span<const PrefillLane> lanes) const {
  return prefillCommandWork(impl_->geometry.target, lanes, 0, 1);
}

std::span<ElasticPool *const> Runtime::pools() noexcept { return impl_->pools; }

WeightMemory *Runtime::stepScratch() noexcept { return &*impl_->scratch; }

std::optional<uint32_t> Runtime::statesToActivate() const noexcept {
  return impl_->states.statesToActivate();
}

uint64_t Runtime::idleBufferBytes(uint32_t evictedStates, bool afterStart, bool keepLane) const noexcept {
  return impl_->states.idleBytes(evictedStates, afterStart, keepLane);
}

uint64_t Runtime::startStateBytes() const noexcept { return impl_->states.startBytes(); }

uint64_t Runtime::imageStartBytes(const ModelRequest &request) const {
  return impl_->imageStartBytes(request);
}

// The staging is shared, so the request may be one the runtime has not begun.
uint64_t Runtime::stagingShortfall(uint64_t, uint32_t pages) const {
  return impl_->historyStream ? impl_->historyStream->shortfallBytes(pages) : 0;
}

uint64_t Runtime::hotFloorBytes(uint32_t lanes) const {
  return impl_->blockCache ? impl_->blockCache->floorBytes(lanes) : 0;
}

// The engine places a fresh start before it begins it, so an unknown request waits for its floor too.
uint64_t Runtime::hotFloorShortfall(std::span<const uint64_t> requestIds) const {
  if (!impl_->blockCache) return 0;
  uint32_t waiting = 0;
  for (const uint64_t id : requestIds) {
    const auto found = impl_->requests.find(id);
    waiting += found == impl_->requests.end() || !found->second.resident ||
               !impl_->blockCache->holdsLane(found->second.stateLane);
  }
  return impl_->blockCache->lanesShortfallBytes(waiting);
}

// A prompt reads spilled history through the staging, a decode through the hot block cache. A lane must never hold
// both: the memory plan counts only the larger. A refused staging still counts as held, so a reclaim spares it.
ModelMemoryAdmission Runtime::reserveSpilledReads(uint64_t requestId, SpilledReadNeed need) {
  const uint32_t lane = residentLane(requestId);
  if (need.kind == WorkKind::Prefill)
    return impl_->historyStream ? impl_->reserveStaging(requestId, need.pages) : ModelMemoryAdmission{};
  if (!impl_->blockCache) return {};
  if (impl_->historyStream && !impl_->stagingHeld()) static_cast<void>(impl_->releaseStaging());
  return impl_->blockCache->reserveLane(lane);
}

uint64_t Runtime::releaseIdleBuffer(bool keepLane) noexcept {
  return impl_->states.releaseOneIdle(keepLane);
}

std::optional<std::string>
Runtime::provideMask(uint64_t requestId, std::span<const uint32_t> words, std::span<const uint32_t> forced) {
  Impl::Request &entry = impl_->request(requestId);
  const bool acceptsMask =
      waitsForMask(entry.decodeStage) || entry.verifyMaskRows;
  // An initial mask can arrive after its request lost its lane; it belongs to the request, not to the lane's state.
  if (entry.constraint != ConstraintMode::TokenMask || !acceptsMask ||
      !entry.maskWords.empty()) {
    throw std::logic_error("request is not waiting for a token mask");
  }
  const uint32_t maskWords = impl_->geometry.maskWords();
  // An initial mask has one row.
  const uint64_t expected = uint64_t{std::max(entry.verifyMaskRows, 1U)} * maskWords;
  if (words.size() != expected) {
    throw std::logic_error("token mask has the wrong word count");
  }
  const uint32_t rows = static_cast<uint32_t>(words.size() / maskWords);
  for (uint32_t row = 0; row < rows; ++row) {
    auto begin = words.begin() + uint64_t{row} * maskWords;
    if (std::none_of(begin, begin + maskWords,
                     [](uint32_t word) { return word != 0; })) {
      return "token mask row permits no vocabulary token";
    }
  }
  if (entry.verifyMaskRows) {
    if (!entry.pendingToken || (words[*entry.pendingToken / 32] &
                                (1U << (*entry.pendingToken % 32))) == 0) {
      return "verify mask is not synchronized to the pending anchor";
    }
  }
  // (mask row, token) pairs, the rows ascending.
  for (size_t at = 0; at < forced.size(); at += 2)
    if (at + 1 == forced.size() || forced[at] >= rows || (at && forced[at] < forced[at - 2]) ||
        forced[at + 1] >= impl_->geometry.target.vocabularySize)
      return "forced tokens are not a mask row's tokens of the vocabulary in row order";
  entry.maskWords.assign(words.begin(), words.end());
  entry.forcedTokens.assign(forced.begin(), forced.end());
  return std::nullopt;
}

void Runtime::end(uint64_t requestId) {
  auto found = impl_->requests.find(requestId);
  if (found == impl_->requests.end())
    return;
  impl_->releaseImages(found->second);
  if (found->second.resident)
    impl_->releaseLane(found->second);
  impl_->requests.erase(found);
  impl_->releaseLeftStaging();
}

namespace {

// The warmups' request ids start here, far above the server's, which numbers its requests from 1. Each warmup ends its
// lanes, so all share the ids.
constexpr uint64_t kWarmupId = std::numeric_limits<uint64_t>::max() - ExecutionLimits::maximumBatchWidth;

void requireLanesSucceeded(std::span<const ModelStepResult> results) {
  for (const ModelStepResult &result : results)
    if (!result.failure.empty())
      throw std::runtime_error(result.failure);
}

// Block b takes runway pages from b * blockPages on: its base page, then its window unit's.
struct WarmupPages final {
  std::vector<uint32_t> pages;
  std::vector<std::vector<uint32_t>> windows;
  void add(uint32_t block, uint32_t blockPages) {
    windows.resize(blockPages - 1);
    pages.push_back(block * blockPages);
    for (uint32_t table = 0; table < windows.size(); ++table)
      windows[table].push_back(block * blockPages + 1 + table);
  }
};

// The pages of lane `lane`: its `laneBlocks` blocks, counted from the decode warmup block.
WarmupPages decodeLanePages(uint32_t lane, uint32_t laneBlocks, uint32_t blockPages) {
  WarmupPages pages;
  for (uint32_t block = 0; block < laneBlocks; ++block)
    pages.add(ExecutionLimits::decodeWarmupBlock + lane * laneBlocks + block, blockPages);
  return pages;
}

// Warmup never allocates K/V: it runs on the startup runway, whose pages the caller holds meanwhile.
void requireRunwayPages(const kv::PageStorage &storage, const WarmupPages &pages, uint32_t lanes) {
  const uint32_t runway = ExecutionLimits::runwayPages(storage.extentPages(), lanes, storage.layout().blockPages());
  const auto require = [&](uint32_t page) {
    if (page >= runway || !storage.isAllocated(page))
      throw std::logic_error("warmup KV page " + std::to_string(page) + " is outside the startup runway");
  };
  for (uint32_t page : pages.pages)
    require(page);
  for (const std::vector<uint32_t> &table : pages.windows)
    for (uint32_t page : table)
      require(page);
}

// Each warmup request keeps one page list, so its revision stays 1.
ModelBatchItem warmupItem(uint64_t id, uint64_t position, uint32_t tokens, const WarmupPages &pages) {
  return {.requestId = id,
          .logicalPosition = position,
          .tokenCount = tokens,
          .pageTable = pages.pages,
          .pageTableRevision = 1,
          .windowTables = pages.windows};
}

} // namespace

void Runtime::prepareWarmupDecode(uint64_t requestId, uint32_t anchor) {
  // Force a valid input: a stop token selected by the synthetic prefill would keep the decode graph from running.
  while (anchor < impl_->geometry.target.vocabularySize &&
         isStopToken(impl_->geometry, anchor))
    ++anchor;
  if (anchor >= impl_->geometry.target.vocabularySize)
    throw std::logic_error("decode warmup has no non-terminal input token");
  auto &entry = impl_->request(requestId);
  entry.pendingToken = anchor;
  entry.generatedTokens = 0;
  // The lookup index must hold the forced anchor in place of the selected one.
  entry.lookup = LookupIndex();
  entry.lookup.append(entry.tokens);
  entry.lookup.append({&anchor, 1});
}

void Runtime::beginWarmupLanes(ModelRequest request, std::span<const ModelBatchItem> items) {
  const auto width = static_cast<uint32_t>(items.size());
  // `prompts` reads `tokens`, so both must live through the prefill.
  std::vector<uint32_t> tokens(width);
  std::iota(tokens.begin(), tokens.end(), 0U);
  std::vector<ModelBatchItem> prompts(items.begin(), items.end());
  BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
  for (uint32_t lane = 0; lane < width; ++lane) {
    request.id = prompts[lane].requestId;
    request.prompt = std::span(tokens).subspan(lane, 1);
    beginColdRequest(request, impl_->geometry.target.lanes - 1 - lane);
    plan.items.push_back({request.id, 1});
    prompts[lane].inputTokens = request.prompt;
  }
  requireLanesSucceeded(prefill(plan, prompts));
  for (uint32_t lane = 0; lane < width; ++lane) prepareWarmupDecode(prompts[lane].requestId, tokens[lane]);
}

std::vector<uint32_t> Runtime::prefillRowClasses() const { return impl_->prefillClasses; }
std::string Runtime::activationsDescription(uint32_t contextTokens) const {
  // Relative attention variants, or without any each attention layer's paged one; attention over single tokens takes no
  // INT8 queries.
  const std::vector<ops::RelativeAttentionVariant> relative = std::visit(
      [](const auto &layout) {
        const auto variants = layout.relativeAttention();
        return std::vector<ops::RelativeAttentionVariant>(variants.begin(), variants.end());
      },
      impl_->geometry.layout);
  std::vector<ops::AttentionVariant> paged;
  const QwenTargetGeometry &target = impl_->geometry.target;
  // DeepSeek-V4.1's latent attention reads no pages (QwenTargetGeometry::pagedAttention).
  const bool pages = relative.empty() && target.pagedAttention() && target.kvLayout.reads != kv::Reads::SelectedTokens;
  for (uint32_t layer = 0; pages && layer < target.kvLayout.attentionLayers; ++layer)
    if (std::find(paged.begin(), paged.end(), target.attentionVariant(layer)) == paged.end())
      paged.push_back(target.attentionVariant(layer));
  const std::string description = impl_->operators.activationsDescription(
      target.kvLayout, target.attentionQueryHeads, contextTokens, paged, relative);
  if (!target.hyperConnected()) return description;
  return description + ", residual streams in " +
         (target.hyperStreamElement == ops::FloatOutput::BFloat16 ? "bf16" : "fp32");
}

WarmupStepResult Runtime::warmupPrefill(uint32_t rows, PrefillWarmup warmup) {
  if (!rows || rows > (warmup == PrefillWarmup::PipelinesOnly ? impl_->geometry.target.expertRows : kPrefillRows))
    throw std::invalid_argument("invalid prefill warmup row count");
  // Create the vision tower's pipelines without an image, so that the first image does not stall serving. Do it
  // before the warmup's lane allocates its state, so that the buffers this needs are free again by then.
  if (!impl_->preparedVision && impl_->model.descriptor.hasVision()) {
    ops::ImageEncoder::preparePipelines(impl_->backend, impl_->model.vision.tensors);
    impl_->preparedVision = true;
  }
  constexpr uint64_t id = kWarmupId;
  double wallSeconds = 0.0;
  std::vector<WarmupLaneResult> lanes;
  // Distinct tokens route to as many experts as a prompt's, so the first request finds a store that holds some.
  std::vector<uint32_t> warmupPrompt(rows);
  for (uint32_t row = 0; row < rows; ++row) warmupPrompt[row] = row % impl_->geometry.target.vocabularySize;
  ModelRequest request;
  request.id = id;
  request.prompt = warmupPrompt;
  request.maxNewTokens = 16;
  beginColdRequest(request, 0);
  try {
    WarmupPages pages;
    for (uint32_t block = 0; block < kv::pagesOf(rows); ++block)
      pages.add(block % ExecutionLimits::warmupKvPages, impl_->kvPages.layout().blockPages());
    requireRunwayPages(impl_->kvPages, pages, impl_->geometry.target.lanes);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{id, rows}},
                   .decodeStage = DecodeStage::Regular};
    // The Neural Engine needs all layers in one pass, even during warmup.
    if (warmup == PrefillWarmup::RunFirstLayers &&
        !(impl_->aneFfn && impl_->aneFfn->splits(rows)))
      plan.passes = std::min(impl_->limits.layers, impl_->geometry.target.kvLayout.attentionLayers);
    ModelBatchItem item = warmupItem(id, 0, rows, pages);
    item.inputTokens = request.prompt;
    const auto phaseStart = AwakeClock::now();
    if (warmup != PrefillWarmup::Run)
      impl_->prepareFirstPrefill(item);
    if (warmup != PrefillWarmup::PipelinesOnly) {
      auto result = prefill(plan, std::span<const ModelBatchItem>(&item, 1));
      requireLanesSucceeded(result);
      // A pass before the last consumes nothing.
      if (result.size() != 1 || result[0].consumedPromptTokens != (plan.passes == 1 ? rows : 0)) {
        throw std::runtime_error("prefill warmup result mismatch");
      }
      lanes.push_back({std::move(result[0]), impl_->request(id).pendingToken});
    }
    wallSeconds = std::chrono::duration<double>(AwakeClock::now() - phaseStart).count();
    // A restore's draft rebuild runs in no other command, and memory may rule out the restore warmup.
    impl_->prepareDraftRebuild(0, std::min(rows, ExecutionLimits::draftContextTokens));
    // No warmup captures a state inside its chunk or runs the state codec.
    impl_->prepareInsideCapture(0);
    // Kernels also change with a chunk's history, and this chunk has none.
    impl_->prepareLongestPrefill(impl_->request(id), std::min(rows, kPrefillRows));
    end(id);
  } catch (...) {
    end(id);
    throw;
  }
  constexpr std::string_view ran[] = {"real ", "first layers of a ", "pipelines of a "};
  return {std::string(ran[static_cast<size_t>(warmup)]) + std::to_string(rows) + "-row KV target+draft prefill [M32]",
          wallSeconds, std::move(lanes)};
}

// Times each point's decode cycle from plan to results, as serving pays it; a point costs the median of its replays.
// Each pass starts at another point, so that no point always runs first and coldest.
void Runtime::measureDecodeSteps(uint32_t width) {
  constexpr uint64_t firstId = kWarmupId;
  const std::vector<ops::StepRows> steps = impl_->stepCosts->steps(width);
  const auto answer = static_cast<uint32_t>(steps.size()) * ExecutionLimits::targetVerifyRows;
  const uint32_t laneBlocks = StepCosts::laneBlocks(steps);
  const std::optional<Impl::ForcedStep> forced = impl_->forcedStep;
  std::vector<WarmupPages> pages(width);
  for (uint32_t lane = 0; lane < width; ++lane) {
    pages[lane] = decodeLanePages(lane, laneBlocks, impl_->kvPages.layout().blockPages());
    requireRunwayPages(impl_->kvPages, pages[lane], impl_->geometry.target.lanes);
  }
  std::vector<std::vector<double>> replays(StepCosts::kReplays, std::vector<double>(steps.size()));
  const auto ending = [&] {
    for (uint32_t lane = 0; lane < width; ++lane) end(firstId + lane);
  };
  try {
    for (size_t pass = 0; pass < replays.size(); ++pass) {
      std::vector<ModelBatchItem> prompts;
      for (uint32_t lane = 0; lane < width; ++lane) prompts.push_back(warmupItem(firstId + lane, 0, 1, pages[lane]));
      beginWarmupLanes({.maxNewTokens = answer, .flags = RequestIgnoreEndOfSequence}, prompts);
      std::vector<uint64_t> positions(width, 1);
      for (size_t index = 0; index < steps.size(); ++index) {
        const size_t step = (index + pass * steps.size() / replays.size()) % steps.size();
        BatchPlan plan{.kind = WorkKind::Decode};
        std::vector<ModelBatchItem> items;
        for (uint32_t lane = 0; lane < width; ++lane) {
          plan.items.push_back({firstId + lane, 0});
          items.push_back(warmupItem(firstId + lane, positions[lane], 0, pages[lane]));
        }
        impl_->forcedStep = Impl::ForcedStep{steps[step].rows, steps[step].laneCap};
        const auto started = AwakeClock::now();
        const std::vector<ModelStepResult> decoded = decode(plan, items);
        replays[pass][step] = std::chrono::duration<double, std::milli>(AwakeClock::now() - started).count();
        requireLanesSucceeded(decoded);
        for (uint32_t lane = 0; lane < width; ++lane)
          positions[lane] += decoded[lane].outputTokens.size() - decoded[lane].outputTokensWithoutKv;
      }
      ending();
    }
  } catch (...) {
    impl_->forcedStep = forced;
    ending();
    throw;
  }
  impl_->forcedStep = forced;
  impl_->stepCosts->measure(width, replays);
}

bool Runtime::runsDecodeWarmup(uint32_t width) const {
  return width == 1 || (impl_->stepCosts && std::ranges::binary_search(impl_->measuredLanes, width) &&
                        !impl_->stepCosts->measured(width));
}

WarmupStepResult Runtime::warmupDecodeBatch(uint32_t width) {
  if (!std::ranges::binary_search(impl_->measuredLanes, width))
    throw std::invalid_argument("invalid decode warmup width");
  constexpr uint64_t firstId = kWarmupId;
  // Plan lane k deliberately runs on state lane lanes - 1 - k, so that nothing can take plan order for state order.
  const auto stateLane = [&](uint32_t lane) { return impl_->geometry.target.lanes - 1 - lane; };
  // The first decode warmup checks the kept step costs. Its lanes ignore stop tokens, so that every replay decodes
  // live lanes.
  const bool first = !std::exchange(impl_->warmedUp, true);
  const bool checking = first && impl_->stepCosts && impl_->stepCosts->measured(width);
  const std::vector<ops::StepRows> checkSteps =
      checking ? impl_->stepCosts->levelSteps(width) : std::vector<ops::StepRows>{};
  const uint32_t laneBlocks = checking ? StepCosts::laneBlocks(checkSteps) : 1;
  double wallSeconds = 0.0;
  std::vector<WarmupLaneResult> lanes;
  std::vector<WarmupPages> pages(width);
  bool stale = false;
  try {
    std::vector<ModelBatchItem> prompts;
    for (uint32_t lane = 0; lane < width; ++lane) {
      pages[lane] = decodeLanePages(lane, laneBlocks, impl_->kvPages.layout().blockPages());
      requireRunwayPages(impl_->kvPages, pages[lane], impl_->geometry.target.lanes);
      prompts.push_back(warmupItem(firstId + lane, 0, 1, pages[lane]));
    }
    // Room for the warmup's cycle and the check's replays.
    beginWarmupLanes({.maxNewTokens = checking ? (2 + StepCosts::kReplays) * ExecutionLimits::targetVerifyRows : 16,
                      .flags = checking ? RequestIgnoreEndOfSequence : 0U},
                     prompts);
    BatchPlan plan;
    plan.kind = WorkKind::Decode;
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < width; ++lane) {
      plan.items.push_back({firstId + lane, 0});
      items.push_back(warmupItem(firstId + lane, 1, 0, pages[lane]));
    }
    // A forced step teaches nothing; this cycle creates the kernels, and its time would distort the costs.
    struct Forcing final {
      std::optional<Impl::ForcedStep> &step;
      std::optional<Impl::ForcedStep> before;
      ~Forcing() { step = before; }
    } forcing{impl_->forcedStep,
              std::exchange(impl_->forcedStep,
                            Impl::ForcedStep{std::min(width * kDraftRows, impl_->mostStepRows), std::nullopt})};
    const auto phaseStart = AwakeClock::now();
    auto decoded = decode(plan, items);
    wallSeconds = std::chrono::duration<double>(AwakeClock::now() - phaseStart).count();
    requireLanesSucceeded(decoded);
    bool committedEveryLane = decoded.size() == width;
    for (uint32_t lane = 0; committedEveryLane && lane < width; ++lane) {
      const auto &lengths = impl_->states.metadata(stateLane(lane)).lengths;
      committedEveryLane = !decoded[lane].outputTokens.empty() &&
                           lengths.targetTokens > 1 &&
                           lengths.targetTokens ==
                               1 + decoded[lane].outputTokens.size() -
                                   decoded[lane].outputTokensWithoutKv &&
                           lengths.hasCompleteDraftWindow(kDraftCacheStride);
    }
    if (!committedEveryLane) {
      throw std::runtime_error(
          "decode warmup B" + std::to_string(width) +
          " mismatch [results=" + std::to_string(decoded.size()) + "]");
    }
    // Kernels also change with a lane's history, and these lanes' is short.
    std::vector<Impl::Request *> entries;
    for (uint32_t lane = 0; lane < width; ++lane) entries.push_back(&impl_->request(firstId + lane));
    impl_->prepareLongestVerify(entries);
    // No prompt and no warmup cycle captures a state in decode.
    impl_->prepareCapturePipelines(0, stateLane(0));
    std::vector<uint64_t> positions(width);
    for (uint32_t lane = 0; lane < width; ++lane) {
      positions[lane] = 1 + decoded[lane].outputTokens.size() - decoded[lane].outputTokensWithoutKv;
      lanes.push_back({std::move(decoded[lane]), impl_->request(firstId + lane).pendingToken});
    }
    // Every other step of this width after a short history.
    {
      std::vector<ModelBatchItem> after;
      for (uint32_t lane = 0; lane < width; ++lane) after.push_back(warmupItem(firstId + lane, positions[lane], 0, pages[lane]));
      impl_->prepareDecodeSteps(entries, after);
    }
    if (checking) {
      const ops::StepRows step = checkSteps.front();
      impl_->forcedStep = Impl::ForcedStep{step.rows, step.laneCap};
      std::vector<double> replays;
      for (size_t replay = 0; replay < checkSteps.size(); ++replay) {
        for (uint32_t lane = 0; lane < width; ++lane) items[lane] = warmupItem(firstId + lane, positions[lane], 0, pages[lane]);
        const auto started = AwakeClock::now();
        const std::vector<ModelStepResult> checked = decode(plan, items);
        replays.push_back(std::chrono::duration<double, std::milli>(AwakeClock::now() - started).count());
        requireLanesSucceeded(checked);
        for (uint32_t lane = 0; lane < width; ++lane)
          positions[lane] += checked[lane].outputTokens.size() - checked[lane].outputTokensWithoutKv;
      }
      const double level = impl_->stepCosts->level(width, replays);
      stale = StepCosts::stale(level);
      const double table = impl_->stepCosts->points(width).back().milliseconds;
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
      impl_->levelRatio = level;
#endif
      std::ostringstream times;
      times << std::fixed << std::setprecision(2);
      for (const double ms : replays) times << (times.tellp() > 0 ? " " : "") << ms;
      logLine("Decode step costs as an earlier start measured them, checked: a step of ", step.rows, " rows over ",
              width, width == 1 ? " lane" : " lanes", " takes ", times.str(), " ms, the table's ", std::fixed,
              std::setprecision(2), table, " ms",
              stale ? ", more than a fifth above its median: measuring them again" : "");
    }
    for (uint32_t lane = 0; lane < width; ++lane) end(firstId + lane);
  } catch (...) {
    for (uint32_t lane = 0; lane < width; ++lane)
      end(firstId + lane);
    throw;
  }
  // The kept costs are one set: the first width measured replaces it all, and the widths warmed before it are
  // measured too.
  if (impl_->stepCosts && (stale || !impl_->stepCosts->measured(width))) {
    if (!std::exchange(impl_->measuredSteps, true))
      impl_->stepCosts->forget();
    for (const uint32_t lanes : impl_->measuredLanes) {
      if (lanes > width || impl_->stepCosts->measured(lanes))
        continue;
      measureDecodeSteps(lanes);
      logLine("Decode step costs of ", lanes, lanes == 1 ? " lane" : " lanes", " measured: ",
              impl_->stepCosts->text(lanes));
      if (impl_->rememberStepCosts)
        impl_->rememberStepCosts(impl_->stepCosts->text());
    }
  }
  return {"real B" + std::to_string(width) + " draft/verify/commit decode",
          wallSeconds, std::move(lanes)};
}

// Every lane of a width binds one request's buffers, so this takes one lane's memory and runs no step.
void Runtime::prepareDecodeBatches(std::span<const uint32_t> widths, const std::function<void(uint32_t)> &prepared) {
  if (std::ranges::any_of(widths, [&](uint32_t width) { return !width || width > impl_->geometry.target.lanes; }))
    throw std::invalid_argument("invalid decode preparation width");
  constexpr uint64_t id = kWarmupId;
  const std::vector<uint32_t> prompt{0};
  ModelRequest request;
  request.id = id;
  request.prompt = prompt;
  request.maxNewTokens = 16;
  beginColdRequest(request, impl_->geometry.target.lanes - 1);
  try {
    const WarmupPages pages = decodeLanePages(0, 1, impl_->kvPages.layout().blockPages());
    requireRunwayPages(impl_->kvPages, pages, impl_->geometry.target.lanes);
    BatchPlan prefillPlan{.kind = WorkKind::Prefill, .items = {{id, 1}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = warmupItem(id, 0, 1, pages);
    item.inputTokens = request.prompt;
    requireLanesSucceeded(prefill(prefillPlan, std::span<const ModelBatchItem>(&item, 1)));
    prepareWarmupDecode(id, prompt.back());
    impl_->prepareCapturePipelines(0, impl_->geometry.target.lanes - 1);
    for (const uint32_t width : widths) {
      impl_->prepareDecodeWidth(impl_->request(id), warmupItem(id, 1, 0, pages), width);
      prepared(width);
    }
    end(id);
  } catch (...) {
    end(id);
    throw;
  }
}

WarmupStepResult Runtime::warmupCompositeStateRestore() {
  constexpr uint64_t id = kWarmupId;
  constexpr uint32_t prefixTokens = 2 * kv::kPageTokens;
  constexpr uint32_t suffixTokens = kDecodeRows;
  constexpr uint32_t promptTokens = prefixTokens + suffixTokens;
  std::vector<uint32_t> warmupPrompt(promptTokens, 2);
  ModelRequest request;
  request.id = id;
  request.prompt = warmupPrompt;
  request.maxNewTokens = 8;
  std::shared_ptr<const CompositeState> cachedState;
  const uint32_t restoredLane = std::min<uint32_t>(1, impl_->geometry.target.lanes - 1);
  double wallSeconds = 0.0;
  beginColdRequest(request, 0);
  try {
    // Non-contiguous physical ids exercise the page-table lookup.
    WarmupPages pages;
    for (const uint32_t block : {12u, 10u, 11u})
      pages.add(block, impl_->kvPages.layout().blockPages());
    requireRunwayPages(impl_->kvPages, pages, impl_->geometry.target.lanes);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{id, prefixTokens}},
                   .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = warmupItem(id, 0, prefixTokens, pages);
    item.inputTokens =
        std::span<const uint32_t>(request.prompt).first(prefixTokens);
    static_cast<void>(prefill(plan, std::span<const ModelBatchItem>(&item, 1)));
    wallSeconds = impl_->counters.lastPrefillWallSeconds;
    cachedState = snapshot(id);
    if (!cachedState)
      throw metal::MetalAllocationError("prefix warmup state allocation failed");
    end(id);
    beginColdRequest(request, restoredLane);
    if (beginRestore(id, prefixTokens, cachedState, true, {}))
      throw std::logic_error("a resident state restore returned a read");
    setDraftContextPlan(id, planDraftContext(prefixTokens, promptTokens, {}));
    const auto &restored = impl_->states.metadata(restoredLane).lengths;
    if (restored.targetTokens != prefixTokens ||
        !restored.hasCompleteDraftWindow(kDraftCacheStride)) {
      throw std::runtime_error("prefix restore length mismatch");
    }

    // Continue from committed K/V: force the suffix, then run a real speculative cycle after it.
    BatchPlan suffixPlan{.kind = WorkKind::Prefill,
                         .items = {{id, suffixTokens}},
                         .decodeStage = DecodeStage::Regular};
    ModelBatchItem suffix = warmupItem(id, prefixTokens, suffixTokens, pages);
    suffix.inputTokens = std::span<const uint32_t>(request.prompt)
                             .subspan(prefixTokens, suffixTokens);
    requireLanesSucceeded(
        prefill(suffixPlan, std::span<const ModelBatchItem>(&suffix, 1)));
    prepareWarmupDecode(id, warmupPrompt.back());
    const double continuationWallSeconds =
        impl_->counters.lastPrefillWallSeconds;
    wallSeconds += continuationWallSeconds;
    BatchPlan decodePlan{.kind = WorkKind::Decode,
                         .items = {{id, 0}},
                         .decodeStage = DecodeStage::Regular};
    ModelBatchItem decodeItem = warmupItem(id, promptTokens, 0, pages);
    auto decoded =
        decode(decodePlan, std::span<const ModelBatchItem>(&decodeItem, 1));
    requireLanesSucceeded(decoded);
    const double historicalDecodeWallSeconds =
        impl_->counters.lastDecodeWallSeconds;
    wallSeconds += historicalDecodeWallSeconds;
    const auto &continued = impl_->states.metadata(restoredLane).lengths;
    if (decoded.size() != 1 || decoded[0].outputTokens.empty() ||
        !continued.hasCompleteDraftWindow(kDraftCacheStride) ||
        continued.targetTokens <= promptTokens ||
        continued.targetTokens !=
            promptTokens + decoded[0].outputTokens.size() -
                decoded[0].outputTokensWithoutKv) {
      throw std::runtime_error(
          "restored historical prefix did not continue exactly");
    }
    end(id);
  } catch (...) {
    end(id);
    throw;
  }
  return {std::string("real paged-KV state restore, arbitrary page table, ") + (restoredLane ? "lane move, " : "") +
              "bounded restore continuation, and decode",
          wallSeconds, {}};
}

ModelMemoryActual Runtime::actualRuntimeMemory() const {
  const QwenTargetScratchBytes target = impl_->targetModel->allocatedScratchBytes();
  const uint64_t draft = impl_->dsparkModel ? impl_->dsparkModel->allocatedScratchBytes() : 0;
  return {impl_->states.actualAllocatedBytes(), impl_->prefillArena->bytes() + target.prefill,
          impl_->decodeArena->bytes() + target.decode + draft, impl_->states.stagingBytes()};
}

void Runtime::setAneFfn(ops::AneFfn *split) {
  impl_->aneFfn = split;
  impl_->limits = impl_->limitsWith(split);
}

void Runtime::withPrefillFfn(const PrefillFfnUse &use) {
  const QwenTargetPrefillBuffers buffers = prefillBuffers(*impl_->prefillArena, 0);
  use(buffers.ffn(), buffers.hidden);
}

ModelTelemetry Runtime::telemetry() const noexcept {
  ModelTelemetry result = impl_->counters;
  result.stateAllocatedBytes = impl_->states.actualAllocatedBytes();
  result.idleGdnCells = impl_->states.idleCells();
  result.idleCachedCells = impl_->states.idleCachedCells();
  result.idleDraftRings = impl_->states.idleRings();
  result.idleContextWindows = impl_->states.idleWindows();
  result.visionArenaBytes = impl_->vision ? impl_->vision->arenaBytes() : 0;
  result.embeddingCacheBytes = impl_->embeddingCacheBytes;
  result.verifyBudget = impl_->verifyBudget.has_value();
  for (uint32_t lanes = 1; impl_->stepCosts && lanes <= impl_->geometry.target.lanes; ++lanes)
    result.stepResidualMilliseconds[lanes - 1] = impl_->stepCosts->residual(lanes);
  result.stateHeldImageBytes = impl_->heldRowsBytes(false);
  for (const auto &[_, held] : impl_->imageRows) {
    if (const std::shared_ptr<const Impl::ImageRows> rows = held.lock())
      result.imageRowsBytes += rows->pixels.allocatedBytes() + rows->embeddings.allocatedBytes();
  }
  return result;
}

std::vector<ops::SwiGluProjections> aneFfnLayers(const LoadedModel &model) {
  return std::visit(
      [](const auto &weights) {
        std::vector<ops::SwiGluProjections> layers;
        for (const auto &layer : weights.layers) {
          const std::optional<ops::SwiGluProjections> dense = denseFfn(layer);
          if (!dense) return std::vector<ops::SwiGluProjections>{};
          layers.push_back(*dense);
        }
        return layers;
      },
      model.target);
}

void withPrefillArena(
    MetalBackend &backend, const LoadedModel &model, const ops::ExecutionPlans &operators, kv::Format format,
    const std::function<void(const ops::PrefillFfnBuffers &, const std::array<MetalBuffer, 2> &)> &use) {
  // The arena holds no state cell, so either state format sizes it.
  const PrefillArena arena(backend, RuntimeGeometry::from(model, format, ops::GdnStateFormat::Float32),
                           operators);
  const QwenTargetPrefillBuffers buffers = prefillBuffers(arena, 0);
  use(buffers.ffn(), buffers.hidden);
}

namespace {

ModelMemoryPlan memoryPlanOf(const ModelDescriptor &descriptor, ops::GdnStateFormat stateFormat, bool sharded,
                             const ops::ExecutionPlans &operators, const auto &geometryOf) {
  CompositeStateLayout states = descriptor.stateLayout;
  states.target.format = stateFormat;
  const RuntimeGeometry geometry = geometryOf(sharded, false);
  const bool joins = operators.calibration().matmulLanes == ops::MatmulLanes::Quads;
  const uint64_t tables = decodePageTableBytes(geometry, 1);
  return {states.laneBytes(),
          plannedPrefillBytes(geometry, operators),
          plannedDecodeBytes(geometry, operators) +
              (geometry.target.draftScratchBytes.empty() ? 0
                                                         : geometry.target.draftScratchBytes[geometry.target.lanes - 1]),
          geometry.target.lanes,
          tables,
          decodePageTableBytes(geometry, geometry.target.kvLayout.blockPages()) - tables,
          geometry.target.shardedSelection,
          plannedDecodeBytes(geometryOf(true, false), operators) -
              plannedDecodeBytes(geometryOf(false, false), operators),
          std::numeric_limits<uint32_t>::max(),
          false,
          joins ? plannedPrefillBytes(geometryOf(sharded, true), operators) -
                      plannedPrefillBytes(geometry, operators)
                : 0,
          geometry.targetScratch.transient > 0 ? 8u : 32u};
}

} // namespace

ModelMemoryPlan plannedRuntimeMemory(const LoadedModel &model,
                                     const ops::ExecutionPlans &operators,
                                     kv::Format kvFormat,
                                     ops::GdnStateFormat stateFormat, StreamedParts parts, uint32_t lanes,
                                     bool shardedSelection) {
  const auto geometry = [&](bool sharded, bool joinsExperts) {
    return RuntimeGeometry::from(model, kvFormat, stateFormat, parts, lanes, sharded, operators.hyperStreamElement(),
                                 joinsExperts);
  };
  ModelMemoryPlan plan = memoryPlanOf(model.descriptor, stateFormat, shardedSelection, operators, geometry);
  // DSpark's scratch is its own (DSparkDraft::scratchBytes), which its weights size, as a plan before they load reads
  // them (QwenTargetGeometry::draftScratchBytes).
  if (const auto *deepseek = std::get_if<DeepSeek41Weights>(&model.target); model.dspark && deepseek)
    plan.sharedDecodePlannedAllocatedBytes +=
        DSparkDraft::scratchBytes(*model.dspark, deepseek->logitsProjection, operators, lanes);
  return plan;
}

ModelMemoryPlan plannedRuntimeMemory(const ModelDescriptor &descriptor, const QwenTargetGeometry &target,
                                     const ops::ExecutionPlans &operators, kv::Format kvFormat,
                                     ops::GdnStateFormat stateFormat, StreamedParts parts, uint32_t lanes,
                                     bool shardedSelection) {
  const auto geometry = [&](bool sharded, bool joinsExperts) {
    return RuntimeGeometry::from(descriptor, descriptor.draft, target, kvFormat, stateFormat, parts, lanes, sharded,
                                 operators.hyperStreamElement(), joinsExperts);
  };
  return memoryPlanOf(descriptor, stateFormat, shardedSelection, operators, geometry);
}

bool ModelMemoryPlan::holdShardedSelection(uint32_t askedTokens, uint32_t heldTokens) {
  const bool reaches =
      ops::BlockIndexer::shardsSelection(askedTokens ? std::min(askedTokens, heldTokens) : heldTokens);
  if (!shardedSelectionBytes || reaches == shardedSelection)
    return false;
  shardedSelection = reaches;
  if (reaches) {
    sharedDecodePlannedAllocatedBytes += shardedSelectionBytes;
    contextCapTokens = std::numeric_limits<uint32_t>::max();
  } else {
    sharedDecodePlannedAllocatedBytes -= shardedSelectionBytes;
    contextCapTokens = ops::BlockIndexer::kShardedSelectBlocks * BLOCK_INDEXER_BLOCK;
  }
  return true;
}

bool ModelMemoryPlan::joinExperts(uint64_t kvBytes) {
  if (!joinedExpertBytes || joinedExpertBytes > kvBytes / joinedPart) return false;
  joinsExperts = true;
  sharedPrefillPlannedAllocatedBytes += joinedExpertBytes;
  return true;
}

bool ModelMemoryPlan::plannedWithShardedSelection(uint32_t requestedTokens) {
  return ops::BlockIndexer::shardsSelection(requestedTokens);
}

std::unique_ptr<RuntimeModel> createRuntime(RuntimeContext context) {
  return std::make_unique<Runtime>(std::move(context));
}

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
std::vector<uint32_t> RuntimeInstrumentation::lastTableRows(const Runtime &runtime, uint32_t lane) {
  return runtime.impl_->targetModel->verifyTableRows(runtime.impl_->laneRows(lane));
}

std::span<const float> RuntimeInstrumentation::lastLogits(const Runtime &runtime, uint32_t lane) {
  const Runtime::Impl &impl = *runtime.impl_;
  const ops::LaneRows rows = impl.laneRows(lane);
  const uint64_t vocabulary = impl.geometry.target.vocabularySize;
  return {contents<float>(impl.decodeArena->all(DecodeTensor::Logits), "logits") +
              rows.first * vocabulary,
          rows.rows * vocabulary};
}

std::span<const uint16_t> RuntimeInstrumentation::lastCapturedRows(const Runtime &runtime) {
  const Runtime::Impl &impl = *runtime.impl_;
  const MetalBuffer captured = impl.prefillArena->get(PrefillTensor::Captured, 0);
  return {contents<uint16_t>(captured, "captured target rows"), captured.sizeBytes() / sizeof(uint16_t)};
}

bool RuntimeInstrumentation::leads(const Runtime &runtime) { return runtime.impl_->limits.tableLayer != 0; }

bool RuntimeInstrumentation::joinsExperts(const Runtime &runtime) {
  return runtime.impl_->geometry.target.joinsExperts();
}

std::span<const uint32_t> RuntimeInstrumentation::lastTargetPositions(const Runtime &runtime) {
  const Runtime::Impl &impl = *runtime.impl_;
  const MetalBuffer positions = impl.prefillArena->get(PrefillTensor::TargetPositions, 0);
  return {contents<uint32_t>(positions, "target RoPE positions"), positions.sizeBytes() / sizeof(uint32_t)};
}

// The offsets follow the layout in which the draft's selector kernels write these buffers.
RuntimeInstrumentation::DraftLattice RuntimeInstrumentation::lastDraftLattice(const Runtime &runtime, uint32_t lane,
                                                                              uint32_t lanes) {
  if (!runtime.impl_->draftModel) throw std::logic_error("only a DFlash2 draft has a lattice");
  const uint64_t positions = runtime.impl_->draftModel->blockRows(lanes) - 1, candidates = SPLASH_DRAFT_CANDIDATES;
  if (!lanes || lane >= lanes || lanes > kLaneCount) throw std::invalid_argument("invalid draft lattice lane");
  const DecodeArena &arena = *runtime.impl_->decodeArena;
  const uint64_t cells = positions * candidates, table = cells * candidates;
  const auto *ids = contents<uint32_t>(arena.all(DecodeTensor::Candidates), "draft candidates") + lane * cells;
  const auto *unary = contents<float>(arena.all(DecodeTensor::Unary), "draft unary scores") + lane * cells;
  const auto *edges = contents<float>(arena.all(DecodeTensor::TopPartialValues), "draft edges") +
                      lanes * positions * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * candidates + lane * table;
  const Runtime::Impl::DraftTree tree = runtime.impl_->draftTree(lane);
  DraftLattice lattice{{ids, ids + cells}, {unary, unary + cells}, {edges, edges + table}, std::vector<float>(candidates)};
  for (size_t row = 1; row < tree.rows.size(); ++row)
    for (uint64_t i = 0; i < candidates; ++i)
      if (tree.rows[row].depth == 1 && tree.tokens[row] == ids[i]) lattice.first[i] = tree.scores[2 * row];
  return lattice;
}

uint32_t RuntimeInstrumentation::lastVerifyRows(const Runtime &runtime, uint32_t lane) {
  return runtime.impl_->laneRows(lane).rows;
}

uint32_t RuntimeInstrumentation::lastRetainedRows(const Runtime &runtime, uint32_t lane) {
  return *contents<uint32_t>(runtime.impl_->decodeArena->get(lane, DecodeTensor::RetainedRows), "retained rows");
}

uint32_t RuntimeInstrumentation::mostStepRows(const Runtime &runtime) { return runtime.impl_->mostStepRows; }

void RuntimeInstrumentation::forceStepRows(Runtime &runtime, std::optional<uint32_t> rows, float floor) {
  if (rows && *rows > runtime.impl_->geometry.target.stepRows())
    throw std::invalid_argument("a forced step holds at most a step's rows");
  runtime.impl_->forcedStep.reset();
  if (rows)
    runtime.impl_->forcedStep = Runtime::Impl::ForcedStep{.rows = *rows, .laneCap = std::nullopt, .floor = floor};
}

void RuntimeInstrumentation::replaceTreeTokens(Runtime &runtime, uint64_t requestId,
                                               std::vector<std::pair<uint32_t, uint32_t>> tokens) {
  runtime.impl_->treeTokens[requestId] = std::move(tokens);
}

void RuntimeInstrumentation::replaceCapturedRows(Runtime &runtime, std::span<const uint16_t> rows) {
  Runtime::Impl &impl = *runtime.impl_;
  const uint32_t width = impl.geometry.target.capturedHiddenSize();
  if (rows.size() % width) throw std::invalid_argument("replaced captured rows are not whole rows");
  impl.replacedCaptures.reset();
  impl.replacedCaptureRows = static_cast<uint32_t>(rows.size() / width);
  if (rows.empty()) return;
  MetalBuffer buffer = impl.backend.allocateBuffer(rows.size_bytes(), BufferStorage::Shared, "replaced captured rows");
  std::memcpy(contents<uint16_t>(buffer, "replaced captured rows"), rows.data(), rows.size_bytes());
  impl.replacedCaptures = std::move(buffer);
}

std::vector<RuntimeInstrumentation::StepChoice> RuntimeInstrumentation::takeStepChoices(Runtime &runtime) {
  return std::exchange(runtime.impl_->stepChoices, {});
}

std::vector<StepCosts::Point> RuntimeInstrumentation::stepPoints(const Runtime &runtime, uint32_t lanes) {
  if (!runtime.impl_->stepCosts)
    return {};
  const std::span<const StepCosts::Point> points = runtime.impl_->stepCosts->points(lanes);
  return {points.begin(), points.end()};
}

std::optional<double> RuntimeInstrumentation::levelRatio(const Runtime &runtime) {
  return runtime.impl_->levelRatio;
}

void RuntimeInstrumentation::captureTargetLogits(Runtime &runtime, bool enabled) {
  runtime.impl_->capturingTargetLogits = enabled;
}

std::vector<std::vector<float>> RuntimeInstrumentation::takeTargetLogits(Runtime &runtime) {
  return std::exchange(runtime.impl_->capturedTargetLogits, {});
}

std::optional<uint32_t> RuntimeInstrumentation::pendingToken(const Runtime &runtime, uint64_t requestId) {
  return runtime.impl_->requests.at(requestId).pendingToken;
}

std::span<const uint32_t> RuntimeInstrumentation::lookupTokens(const Runtime &runtime, uint64_t requestId) {
  return runtime.impl_->requests.at(requestId).lookup.tokens();
}

std::span<const uint32_t> RuntimeInstrumentation::lookupChain(const Runtime &runtime, uint64_t requestId) {
  return runtime.impl_->requests.at(requestId).lookupChain;
}

RuntimeInstrumentation::LaneTables RuntimeInstrumentation::laneTables(const Runtime &runtime, uint64_t requestId) {
  const Runtime::Impl &impl = *runtime.impl_;
  const Runtime::Impl::LaneTables tables = impl.laneTables(impl.requests.at(requestId).stateLane);
  const auto entries = [](const MetalBuffer &table) {
    return table ? std::span<const SplashKvPage>(contents<SplashKvPage>(table, "lane table"), kMaximumPageTableEntries)
                 : std::span<const SplashKvPage>();
  };
  return {entries(tables.pages.front()), entries(tables.index)};
}

size_t RuntimeInstrumentation::imageEntries(const Runtime &runtime) {
  return runtime.impl_->imageRows.size();
}
#endif

} // namespace splash::model
