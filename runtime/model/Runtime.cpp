#include "model/Runtime.hpp"
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
#include "metal/abi/GDN.h"
#include "model/RuntimeInstrumentation.hpp"
#endif
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "model/ExpertStore.hpp"
#include "model/KvBlockCache.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/LookupProposals.hpp"
#include "model/ModelPools.hpp"
#include "model/MtpDump.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTarget.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SpilledKvReads.hpp"
#include "model/StepCosts.hpp"
#include "model/StepScratch.hpp"
#include "model/Thinking.hpp"
#include "model/VerifyBudget.hpp"
#include "model/WorkFormulas.hpp"

#include "metal/CommandGraph.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneAttention.hpp"
#include "ops/CpuPrefill.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Linear.hpp"
#include "ops/Organ.hpp"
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
#include <deque>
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

// A decode step of `rows` rows over `lanes` lanes (ops::StepRows), whose
// selector lays them out over the lanes' trees (ops::DraftSelector::
// addVerifyRows): a forced step's or --verify-rows all's, its cap the one
// its rows need.
constexpr ops::StepRows stepOf(uint32_t lanes, uint32_t rows) noexcept {
  return {lanes, rows, ops::verifyLaneCap(rows, lanes)};
}
// A lane selects its first token after a prompt from its row of the decode
// arena, row `lane`: the target's LM head runs over a row of each of the
// command's lanes (encodeInitialSelections). The prompt's final row of the
// hidden goes there, and the selection reads its logits and writes its token
// there. Each of `lanes` lanes' row, for Sampling::addInitial.
std::vector<uint32_t> laneRowsOf(uint32_t lanes) {
  std::vector<uint32_t> rows(lanes);
  std::iota(rows.begin(), rows.end(), 0U);
  return rows;
}

// What a command's sample reports of its work (ModelBatchTicket::sample):
// the work it encodes, with the weights it read on demand as the store's
// reads moved from before its submission to its completion
// (ExpertStore::readBytes), as commands never overlap, and the spilled K/V
// its reads brought (SpilledKvReads::readBytes). It holds the command's
// reads, which its completion ends, until it realizes the work.
class WorkCount final {
public:
  WorkCount(CommandWork work, const ExpertStore *store, std::shared_ptr<const SpilledKvReads> reads = {})
      : work_(work), store_(store), reads_(std::move(reads)), weightReadBytes_(store ? store->readBytes() : 0) {}

  // Once the command completed; lets go of its reads.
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
  // Runs once the command has completed, and may add work of its own to its
  // timing, as a rerun of the command does.
  using Completion = std::function<std::vector<ModelStepResult>(CommandTiming &)>;
  // Submits the command once the image encodes ahead of it took `encodes`.
  using Submission = std::function<CommandTicket(const CommandTiming &encodes)>;

  // `count` counts its work from before its submission.
  DeferredMetalTicket(CommandTicket ticket, Completion completion, WorkCount count)
      : count_(std::move(count)), completion_(std::move(completion)), ticket_(std::move(ticket)) {}

  // A command submitted once `encodes`, the command of the image encodes
  // ahead of it, has completed (Runtime::prefillAsync).
  DeferredMetalTicket(CommandTicket encodes, Submission submit, Completion completion, WorkCount count)
      : count_(std::move(count)), completion_(std::move(completion)), submit_(std::move(submit)),
        ticket_(std::move(encodes)) {}

  void advance() override {
    if (submit_ && ticket_.ready())
      submitAfterEncodes();
  }

  bool ready() const noexcept override { return !submit_ && ticket_.ready(); }

  // What the command holds goes with the completion and the reads once it
  // ran, before the engine applies the results: the page sources of its
  // items and reads, whose tier copies the engine may then give up.
  std::vector<ModelStepResult> wait() override {
    if (!completion_) {
      throw std::logic_error("Metal ticket was already consumed");
    }
    if (submit_)
      submitAfterEncodes();
    CommandTiming timing = ticket_.wait();
    // The command's time counts its encodes', which it also reports apart.
    timing.gpuSeconds += encodes_.gpuSeconds;
    timing.encodeGpuSeconds = encodes_.gpuSeconds;
    timing.wallSeconds += encodes_.wallSeconds;
    imageEncodeMilliseconds_ = encodes_.wallSeconds * 1000.0;
    const double commandSeconds = timing.wallSeconds;
    Completion completion = std::move(completion_);
    std::vector<ModelStepResult> results = completion(timing);
    wallMilliseconds_ = timing.wallSeconds * 1000.0;
    work_ = count_.realize();
    // Work the completion added takes wall time, but is no sample of the
    // command's rows.
    if (timing.wallSeconds != commandSeconds)
      representativePrefillTiming_ = false;
    return results;
  }

  CommandSample sample() const noexcept override {
    return {.work = work_,
            .wallMilliseconds = wallMilliseconds_,
            .imageEncodeMilliseconds = imageEncodeMilliseconds_,
            .representative = representativePrefillTiming_};
  }

private:
  // Waits for the encodes, which lets the backend take the next command, and
  // submits the command.
  void submitAfterEncodes() {
    encodes_ = ticket_.wait();
    ticket_ = submit_(encodes_);
    submit_ = {};
  }

  WorkCount count_;
  CommandWork work_;
  // Before the ticket, which goes first: a ticket dropped unconsumed waits for
  // its command before the completion lets go of what the command writes,
  // such as the state reservations of its items and the staging its reads
  // of spilled K/V fill.
  Completion completion_;
  // The command's submission, while the ticket is its encodes'.
  Submission submit_;
  CommandTicket ticket_;
  CommandTiming encodes_;
  double wallMilliseconds_ = 0.0;
  double imageEncodeMilliseconds_ = 0.0;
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

// The lane a start's admission gave it, or the cause of its refusal.
StateAdmission laneAdmission(uint32_t lane, const metal::AllocationResult &result) {
  if (result)
    return {lane, StateFailure::None};
  return {{}, StateFailure::MemoryPressure, result.failure};
}

// Any unassigned lane works: its buffers come from the storage's pool, and
// the governor is asked only for what the pool lacks.
template <class Activate>
StateAdmission admitIdleLane(const QwenStateStorage &states, uint32_t lanes,
                             Activate activate) {
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (!states.metadata(lane).assigned())
      return activate(lane);
  }
  return {{}, StateFailure::ConcurrencyLimit};
}

// `head` without its LoRA update (Impl::draftHead).
ops::Projection withoutLora(const ops::Projection &head) {
  ops::Projection result = head;
  result.lora = {};
  return result;
}

// A prefill arena's linear scratch. Prefill plans read plain bf16 rows; the
// int8 prefill tile quantizes them into the table and sums.
ops::LinearScratch prefillScratch(const PrefillArena &arena) {
  return {.input = arena.get(PrefillTensor::LinearTable),
          .sums = arena.get(PrefillTensor::LinearSums),
          .partials = arena.get(PrefillTensor::LinearPartials),
          .counters = arena.get(PrefillTensor::LinearCounters),
          .rotated = arena.get(PrefillTensor::LinearRotated),
          .loraDown = arena.get(PrefillTensor::LinearLoraDown),
          .loraRows = arena.get(PrefillTensor::LinearLoraRows)};
}

// A prefill arena's tensors as the draft's context prefill of chunk `chunk`
// reads them (prefillGroupTensor).
DFlashPrefillBuffers draftPrefillBuffers(const PrefillArena &arena, uint32_t chunk) {
  return {arena.get(PrefillTensor::Captured, chunk), prefillScratch(arena),
          arena.get(PrefillTensor::ContextProjected), arena.get(PrefillTensor::ContextHidden),
          arena.get(PrefillTensor::ContextKv), arena.get(PrefillTensor::DraftRopeCos, chunk),
          arena.get(PrefillTensor::DraftRopeSin, chunk)};
}

// The target step tensors of `target`'s chunk `chunk` as the target reads
// them, and the scratch the arena that holds them gives.
QwenTargetPrefillBuffers targetBuffers(const TargetArena &target, uint32_t chunk) {
  QwenTargetPrefillBuffers buffers;
  const auto t = [&](TargetTensor tensor) { return target.get(tensor, chunk); };
  buffers.hidden = {t(TargetTensor::Hidden0), t(TargetTensor::Hidden1)};
  buffers.normalized = t(TargetTensor::Normalized);
  buffers.gdnPacked = t(TargetTensor::GdnPacked);
  buffers.gdnKeyRows = t(TargetTensor::GdnKeyRows);
  buffers.gdnValues = t(TargetTensor::GdnValues);
  buffers.gdnDecay = t(TargetTensor::GdnDecay);
  buffers.gdnBeta = t(TargetTensor::GdnBeta);
  buffers.recurrent = t(TargetTensor::Recurrent);
  buffers.gdnHidden = t(TargetTensor::GdnHidden);
  buffers.gdnOutput = t(TargetTensor::GdnOutput);
  buffers.denseIntermediate = t(TargetTensor::Intermediate);
  buffers.fullPacked = t(TargetTensor::FullPacked);
  buffers.fullQueries = t(TargetTensor::FullQueries);
  buffers.attentionPartials = t(TargetTensor::AttentionPartials);
  buffers.attentionStatistics = t(TargetTensor::AttentionStatistics);
  buffers.attentionSplits = t(TargetTensor::AttentionSplits);
  buffers.windowedAttentionSplits = t(TargetTensor::WindowedAttentionSplits);
  buffers.attentionHidden = t(TargetTensor::AttentionHidden);
  buffers.attentionOutput = t(TargetTensor::AttentionOutput);
  buffers.ropeCos = t(TargetTensor::RopeCos);
  buffers.ropeSin = t(TargetTensor::RopeSin);
  buffers.fullRopeCos = t(TargetTensor::FullRopeCos);
  buffers.fullRopeSin = t(TargetTensor::FullRopeSin);
  buffers.moe = target.moeScratch(chunk);
  return buffers;
}

// The buffers of a prefill group's chunk `chunk`: its rows of the group's
// tensors (targetGroupTensor, prefillGroupTensor), and the arena's others.
QwenTargetPrefillBuffers prefillBuffers(const PrefillArena &arena, uint32_t chunk) {
  QwenTargetPrefillBuffers buffers = targetBuffers(arena.target(), chunk);
  buffers.linearScratch = prefillScratch(arena);
  buffers.captured = arena.get(PrefillTensor::Captured, chunk);
  buffers.denseGateScratch = arena.get(PrefillTensor::GateIntermediate);
  buffers.ropeInverseFrequencies = arena.get(PrefillTensor::TargetInverseFrequencies);
  buffers.laneRows = arena.get(PrefillTensor::LaneLayout, chunk);
  return buffers;
}

int64_t unixMilliseconds() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// The latest ended requests the status lists (OrganTelemetry::recent).
constexpr size_t kRecentOrganRequests = 32;

} // namespace

struct Runtime::Impl {
  // An image by content: the fields a placement's span identifies it by.
  struct ImageKey final {
    uint64_t digestLo = 0;
    uint64_t digestHi = 0;
    uint32_t gridHeight = 0;
    uint32_t gridWidth = 0;
    uint32_t contentHeight = 0;
    uint32_t contentWidth = 0;
    // A video's group's frames and pool (ImageSpan::frames).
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

  // One image's encoded rows, shared by every placement that still has rows
  // to inject (repeated placements and concurrent requests alike) and by
  // the embedding cache. Whichever placement's chunk reaches the image
  // first encodes it and the others inject after it; the pixels go once
  // the encode has completed.
  struct ImageRows final {
    ImageKey key;
    MetalBuffer pixels;
    MetalBuffer embeddings;
    bool encoding = false;
    bool encoded = false;
    // Its entry in the embedding cache while the cache holds it.
    std::optional<std::list<std::shared_ptr<ImageRows>>::iterator> cached;
  };

  // A placement keeps its rows until its last row is injected; its span
  // stays, because rotary positions after it depend on its grid.
  struct ImageState final {
    ImageSpan span;
    std::shared_ptr<ImageRows> rows;
  };

  struct Request final {
    uint64_t id = 0;
    uint32_t stateLane = 0;
    bool resident = false;
    bool promptComplete = false;
    // Rebuild state from already-emitted tokens without sampling an initial
    // anchor, consuming RNG, or replaying output to the caller.
    bool replayingGeneration = false;
    // The blocks the reads of spilled history of its prefill command's
    // passes before the last could not read, which fail the command at its
    // last pass (BatchPlan::passes).
    std::vector<uint64_t> unreadableBlocks;
    // Its images' token units in patches (the tower's spatialMerge), and
    // whether their rows advance the RoPE counter one each (Gemma 4's 1D
    // positions) rather than spreading over M-RoPE's axes (ropePosition).
    uint32_t imageMerge = 2;
    bool imageRowsAdvance = false;
    uint32_t promptTokens = 0;
    uint32_t maxNewTokens = 0;
    uint32_t generatedTokens = 0;
    SamplingParameters sampling;
    ConstraintMode constraint = ConstraintMode::None;
    // RequestFlag bits.
    uint32_t flags = 0;
    std::optional<uint32_t> pendingToken;
    // Its thinking under its budget (ModelRequest::thinkingBudget), none
    // once thinking ended or without a budget.
    std::optional<Thinking> thinking;
    // A constrained request's final prompt row, held from its prompt's end
    // until its first token is selected under its first mask, suspensions
    // included, as its bytes in the residual stream's element, bf16 or fp32
    // (streamRowBytes). Composite cache state never stores it; every cache
    // hit replays one input token and regenerates this value.
    std::vector<uint8_t> finalTargetHidden;
    std::array<float, kSamplingUniformCount> cycleUniforms{};
    // A decode cycle's noise, with which a sampled lane's draft draws the
    // children of its tree's rows (ops::DraftTreeLane).
    uint64_t cycleNoise = 0;
    // Nonempty selects score-only mode: the final prefill chunk computes raw
    // logits at these token ids instead of selecting an anchor.
    std::vector<uint32_t> scoreTokens;
    std::vector<uint32_t> maskWords;
    // The tokens its grammar forces after each mask row's path, as pairs of
    // the row and a token (Model::provideMask), and of those after the path
    // its last selection retained, the ones past that selection, which
    // begins them: its next cycle's host chain (encodeDraftBatchGraph).
    std::vector<uint32_t> forcedTokens;
    std::vector<uint32_t> grammarChain;
    // The mask rows the current scheduler-owned ticket asked for while it
    // overlaps grammar-mask computation with target verification: one at its
    // anchor and one after each verify row's token its request simulates; 0
    // while none is in flight. This is model runtime state, not a scheduler
    // decode stage.
    uint32_t verifyMaskRows = 0;
    uint64_t rngCounter = 0;
    DecodeStage decodeStage = DecodeStage::Regular;
    std::optional<DraftContextPlan> draftContextPlan;
    // The draft rings a restore left to compute from its context window:
    // positions [begin, begin + rows), in the request's next prefill chunk,
    // whose commit clears it.
    struct DraftRebuild final {
      uint32_t begin = 0;
      uint32_t rows = 0;
    };
    std::optional<DraftRebuild> draftRebuild;
    std::vector<ImageState> images;
    // What its activation took from a cached state: the images that end
    // there were left out (ModelRequest::restoredTokens).
    uint32_t restoredTokens = 0;
    // A step of it found a row that is not finite (ModelStepResult::failure):
    // its lane's draft rings may hold such rows, so the lane returns them
    // cleared (QwenStateStorage::clearDraftRings).
    bool resultInvalid = false;
    // Every token the model has read or will read before the pending one:
    // the prompt (with any replayed generation) and the emitted output, which
    // the target may read (QwenTargetRequest).
    std::vector<uint32_t> tokens;
    // Its tokens and its pending one as a lookup index: its prompt's chunks
    // add theirs while the GPU runs them (followPrompt), its selections
    // theirs as they commit (commitSelected), so that no decode cycle indexes
    // (LookupIndex gives the milliseconds a long prompt takes to index, which
    // its first cycle's encode would spend while every lane waits). A
    // suspension drops it with the lane, and a resume's replay builds it again.
    LookupIndex lookup;
    // The lookup chain its current cycle verifies beside its draft's tree:
    // the match's length and the chain's tokens, none without.
    uint32_t lookupLength = 0;
    std::vector<uint32_t> lookupChain;
    // The target's final-normed hidden row its pending token was selected
    // from, which a target's proposal head drafts from (encodeHeadChains);
    // none until a selection leaves one.
    std::vector<uint16_t> headHidden;
    // An ec_dump request's shard (model/MtpDump.hpp), which its prompt's
    // prefill writes (encodeMtpDumps); none for any other request. Shared
    // with the host steps that write it.
    std::shared_ptr<MtpDumpShard> mtpDump;
    // Whether its current cycle verifies a proposal head's chain (Gemma 4's
    // MTP head, or RuntimeInstrumentation::proposeHead's in tests), which it
    // does where no lookup chain matches (proposeChain), and its head's
    // counts, which its end reports.
    enum class HeadUse : uint8_t { None, Verified } headUse = HeadUse::None;
    HeadDraftCounts headCounts;
    // The organs' counts when it began (ops::OrganSet::counts), the begin's number, and whether another request
    // ran then; none without organs.
    std::vector<uint64_t> organStart;
    uint64_t organBegin = 0;
    bool organOverlapped = false;
    // A start's warmup request (prepareWarmupDecode), whose end reports none.
    bool warmup = false;
    // The estimates of the rows draft steps made or joined past its anchor
    // of its latest tree in which the draft made a child of the anchor, best
    // first (keepChances), for the choice of a cycle's rows (laneCurve):
    // those off its lookup chain's path, and apart those on it, which a
    // cycle that proposes no host chain takes in its chain's place; none
    // before its first.
    struct Chances final {
      std::vector<float> draft;
      std::vector<float> joined;
    };
    std::optional<Chances> chances;
  };

  // A lane's proposals of a cycle beside its draft's (proposeChain): its
  // host chain's tokens, whether they are forced, tokens the target selects
  // whatever its logits, which grows no tree of its draft's beside them, and
  // their chances (VerifyBudget::laneChances).
  // A target's proposal head drafts its host chain's tokens on the GPU in
  // the cycle's draft part (`head`, encodeHeadChains), which writes them
  // into the rows they take, of a chain the host knows the length alone of.
  struct LaneProposals final {
    uint32_t chain = 0;
    bool forced = false;
    std::vector<float> chances;
    bool head = false;
    // Of a head chain: whether its first token is drafted (judgeLookup), in
    // the lane's chain rows, and whether over the narrow head. Of either
    // chain: how long the cycle's plan waited for the head's judgement.
    bool judged = false, narrow = false;
    AwakeClock::duration waited{};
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
    // The lane's rows of the cycle as its selector laid them out, each of
    // which it verified, and the mask of those it retained (acceptance's,
    // metal/abi/VerifyTree.h).
    ops::LaneRows rows{};
    uint32_t retainedRows = 0;
    // The draft proposals the lane's thinking end replaced, which its
    // speculation counts leave out.
    uint32_t endDrafts = 0;
    // Whether its host chain was forced (LaneProposals::forced): the draft's
    // rows beside the chain's tokens are dead, as no other is selected there.
    bool forcedChain = false;
    // The rows of its path, from its anchor's, whose selections are its
    // target's own: every one, or those before a thinking cutoff's row, from
    // which the cutoff selects the end of thinking.
    uint32_t ownSelections = ExecutionLimits::targetVerifyRows;
    // The state its item captures (prepareDecodeCapture), sealed with these
    // lengths when the lane retains the rows before its boundary.
    QwenStateReservation *capture = nullptr;
    std::shared_ptr<ReplyDraft> draft;
    QwenLogicalLengths captureLengths;
    // Why the lane's selection is unusable (invalidSelection), found before
    // any lane commits.
    std::string failure;
  };

  // What a lane's GPU tables were last written from. Their entries stay
  // valid while the revision does: KvPool never releases the extent of a
  // page a request holds (PageStorage::releaseExtent), and the tables name
  // the extents of their pages, which commands binding them make resident
  // (PageStorage::writeEntries).
  struct PageTableBinding final {
    uint64_t requestId = 0;
    uint64_t revision = 0;
  };

  // A lane's GPU tables: its page tables, one per page of a block
  // (kv::Layout::blockPages), the base pages' first and then each window
  // unit page's, of which a layer's dispatch binds the one of the page that
  // holds it (kv::Layout::blockPage); and, for a layout with a block index,
  // its index table (ops::BlockIndex::tables), whose entries reach every
  // page's index whatever its form.
  struct LaneTables final {
    std::span<const MetalBuffer> pages;
    MetalBuffer index;
  };

  MetalBackend &backend;
  const LoadedModel &model;
  // Whether the target's image rows take their tokens' positions
  // (QwenHybridLayout::sequentialImagePositions), not M-RoPE's.
  const bool sequentialImagePositions =
      std::visit([](const auto &layout) { return layout.sequentialImagePositions; }, model.descriptor.target);
  const RuntimeGeometry geometry;
  const ops::ExecutionPlans &operators;
  kv::PageStorage &kvPages;
  QwenStateStorage &states;
  std::unique_ptr<PrefillArena> prefillArena;
  std::unique_ptr<DecodeArena> decodeArena;
  // The arenas' buffers and the target's own scratch, which the engine gives
  // back with the weights while it holds no request (StepScratch).
  std::optional<StepScratch> scratch;
  // Each lane's page tables (LaneTables::pages), views of its PageTable.
  std::vector<std::vector<MetalBuffer>> laneTableViews;
  // Every state lane's penalty words, bound whole: a batch lane reads the row
  // of its request's state lane, which need not be its own.
  MetalBuffer penaltyTable;
  // The engine build (RuntimeContext::buildId), which an ec_dump shard names.
  std::string buildId;
  // An ec_dump's own head rows (encodeMtpDumps): the final-normed rows and the
  // logits of up to kMtpDumpRows rows, in buffers of their plans' storage
  // rows, which the first ec_dump request allocates.
  // ponytail: 64 MiB of logits outside the memory plan, held once allocated;
  // plan them with the arenas if ec_dump runs beside a tight budget.
  static constexpr uint32_t kMtpDumpRows = 32;
  static constexpr uint32_t kMtpDumpStorageRows = 64;
  MetalBuffer mtpDumpHidden, mtpDumpLogits;
  std::unordered_map<uint64_t, Request> requests;
  // Allocated for images that need an encode, sized for the largest one the
  // start that built it staged, and reclaimable once no image waits for one
  // and no refused start holds it. Injecting already encoded rows needs no
  // vision arena.
  std::shared_ptr<ops::ImageEncoder> vision;
  // Every image's rows while anything holds them, so that a placement of
  // the same image anywhere shares them. The entries of rows nothing holds
  // any more go when the next start with images adds its own (activate).
  std::unordered_map<ImageKey, std::weak_ptr<ImageRows>, ImageKeyHash> imageRows;
  // Encoded rows kept for reuse once no placement has rows of them left to
  // inject, including prefix hits that land inside an image and still need
  // its remaining rows. Most recently used first, bounded by bytes; the
  // memory reclaimer drops the least recently used entry nothing else holds.
  static constexpr uint64_t kEmbeddingCacheBytes = 512ULL * 1024 * 1024;
  std::list<std::shared_ptr<ImageRows>> embeddingCache;
  uint64_t embeddingCacheBytes = 0;
  // A state in RAM that resumes inside an image, with the rows it needs: its
  // boundary lies less than a page before the image's end, so a restore
  // there injects the image's last rows. The pointer the cache keeps owns
  // both, so the rows go with the state's RAM copy, which the cache drops
  // when it evicts the state or writes it to disk. Held rows and the
  // embedding cache together keep at most kEmbeddingCacheBytes of rows.
  struct HeldState final {
    std::shared_ptr<const CompositeState> state;
    std::shared_ptr<ImageRows> rows;
  };
  std::vector<std::weak_ptr<const HeldState>> stateHolds;
  std::vector<PageTableBinding> pageTableBindings;
  ModelTelemetry counters;
  // Each place that builds a step's command graph; graphs from one site
  // share a shape.
  enum class GraphSite : uint8_t { Prefill, DecodeDraft, DecodeTarget, DecodeAhead, VerifyForward, VerifyCommit, Count };
  // The dispatch count of the last graph each site built. The next graph at
  // a site reserves that many, so a steady shape never regrows its dispatch
  // list, which would move every dispatch's inline bindings.
  std::array<std::atomic<uint32_t>, static_cast<size_t>(GraphSite::Count)> graphSizes{};
  [[nodiscard]] CommandGraph newGraph(GraphSite site) const {
    return CommandGraph{graphSizes[static_cast<size_t>(site)].load(std::memory_order_relaxed)};
  }
  void recordGraph(GraphSite site, const CommandGraph &graph) {
    graphSizes[static_cast<size_t>(site)].store(static_cast<uint32_t>(graph.dispatches().size()),
                                                std::memory_order_relaxed);
  }
  ops::Sampling sampling;
  std::unique_ptr<QwenTarget> targetModel;
  // The vocabulary head the draft runs where the target's has a LoRA update:
  // the target's without it, as the draft runs without the adapter (its
  // layers have no modules an adapter names). Unused without an update,
  // where the draft runs the target's head itself.
  ops::Projection draftHead;
  DFlashDraft draftModel;
  // The acceptance model and costs a decode cycle's rows follow
  // (--verify-rows auto): its step's rows, by the costs the start measures
  // (StepCosts), each of which a lane holds it verifies, or for a target
  // whose experts stream those at least the floor of its cycles' online cost
  // line (CostLine). None under --verify-rows all: a cycle's step then
  // verifies a draft's block a lane, no more than each lane holds, so that
  // its outputs repeat.
  std::optional<VerifyBudget> verifyBudget;
  std::optional<StepCosts> stepCosts;
  std::optional<CostLine> costLine;
  // Keeping the step costs this start measures on this Mac, beside those
  // earlier starts did (RuntimeContext::recallStepCosts).
  std::function<void(uint32_t lanes, std::string_view line)> rememberStepCosts;
  std::function<void(uint32_t lanes)> forgetStepCosts;
  // Whether a decode warmup ran, the first of which checks the level of the
  // tables an earlier start measured (StepCosts::kStale), and whether this
  // start measured a table, whose set replaces the kept one.
  bool warmedUp = false, measuredSteps = false;
  bool preparedVision = false;
  // The fewest rows of each class of a decode step's kernels, up to the most
  // rows a step runs in one pass (ops::ExecutionPlans::decodeRowClasses),
  // which no lane count changes.
  std::vector<uint32_t> stepClasses;
  // The widths the start warms and whose decode steps it measures
  // (ExecutionLimits::measuredLanes); it prepares the others
  // (Runtime::prepareDecodeBatch).
  std::vector<uint32_t> measuredLanes;
  // The fewest rows of each class of a prefill chunk's kernels
  // (ops::ExecutionPlans::prefillRowClasses).
  std::vector<uint32_t> prefillClasses;
  // The most rows a step runs in one pass: a step's most (stepRows), and no
  // more than a streamed expert store's fewest whole rounds that hold an
  // anchor a lane and a draft's block. Every step --verify-rows auto chooses
  // and every decode warmup's forced step stays within it (chooseStep).
  uint32_t mostStepRows = 0;
  // The lookup chains' acceptance, which every unconstrained request's
  // cycles teach under --verify-rows auto, greedy and sampled lanes apart.
  LookupAcceptance lookupAcceptance;
  // A proposal head's chains' acceptance, which they teach alike.
  HeadAcceptance headAcceptance;
  // The shortest match whose lookup chain takes a cycle the head could draft (kHeadLookupMatch, or
  // SPLASH_MTP_LOOKUP_FROM; LookupIndex::kMinimumMatch for every match).
  const uint32_t headLookupMatch = headLookupMatchRequested();
  // The longest match whose lookup chain the head judges (judgeLookup), or 0.
  const uint32_t headJudgeMatch = headJudgeMatchRequested();
  ops::AneFfn *aneFfn;
  // The readers of spilled K/V, when the target's K/V spills.
  KvBlockCache *blockCache;
  KvHistoryStream *historyStream;
  // The resident requests the history's staging was reserved for
  // (reserveSpilledReads) since it was last given back, whose prefill
  // commands stream into it. A command in passes reserves it once, before
  // its first pass, so a reservation for another prompt between its passes
  // leaves it the command's too.
  std::vector<uint64_t> stagingRequests;
  // What one prefill command may hold (Runtime::commandLimits), which the
  // split sets (Runtime::setAneFfn).
  CommandLimits limits;

  // The history's staging (KvHistoryStream) as an elastic pool: a streaming
  // prompt's reservation allocates it, and it goes whole once no prompt
  // holds it (stagingHeld).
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

  // The vision arena as an elastic pool: the encoder goes whole once no
  // image waits for its encode and nothing else holds it, and the next start
  // that needs one builds it.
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

  // The embedding cache as an elastic pool: an entry nothing else holds is a
  // unit, the least recently used first, and the entries something else
  // holds are its floor.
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

  // The model's elastic memories (Runtime::pools): the SSD cache's state
  // staging with a tier, the store's when its experts stream, the readers'
  // hot blocks and staging when K/V spills, and the vision arena and
  // embeddings when the model serves vision.
  StateStagingPool stateStagingPool{states};
  std::optional<ExpertStorePool> expertPool;
  std::optional<HotBlocksPool> hotBlocksPool;
  StagingPool stagingPool{*this};
  VisionArenaPool visionPool{*this};
  EmbeddingsPool embeddingsPool{*this};
  std::vector<ElasticPool *> pools;
  // The step every decode cycle takes in place of the cycles' choice, each
  // of its rows verified, which such cycles do not teach: the start's decode
  // warmups' and measured steps' (Runtime::warmupDecodeBatch), or those a
  // test forces (RuntimeInstrumentation::forceStepRows). Its rows, at least
  // a row and within a step's rows (stepRows), at `laneCap` where given,
  // else at the cap its rows need, and the floor a test gives it.
  struct ForcedStep final {
    uint32_t rows = 0;
    std::optional<uint32_t> laneCap;
    float floor = 0.0F;
  };
  std::optional<ForcedStep> forcedStep;
  // The draft step a decode cycle's tail runs for the next cycle of its lanes
  // (Runtime::decodeAsync): the backend submission the tail follows, its
  // lanes' requests and state lanes, and, once the cycle's results are in
  // (deriveDraftAhead), each lane's next position and anchor as the tail
  // derives them from what the verify left.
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
  // Whether a decode cycle runs its draft layers and writes their inputs
  // itself, or continues the last cycle's tail, which ran them and wrote
  // what they read (continuesDraftAhead).
  enum class DraftLayers : uint8_t { Run, RanAhead };
  // A plain step's rows a lane, while decode cycles are plain steps: under
  // RuntimeInstrumentation::skipDraft, and always for a family loaded
  // without a draft (DFlashDraftLayout::absent, ModelDescriptor::
  // draftOptional), whose steps hold the rows their cycles choose instead.
  std::optional<uint32_t> plainRows;
  // Whether the model was loaded without a draft: its decode cycles are plain
  // steps, each lane's rows its anchor and its host chain (layOutPlainRows).
  bool noDraft = false;
  // The proposal head's counts of the requests that ended, which its
  // destruction reports.
  HeadDraftCounts headTotals;
  // The target's organs (--organs), none without; the ended requests' counts of them, and the requests begun.
  const ops::OrganSet *organs = nullptr;
  // Each lane's final prompt token where an organ has a token gate; none else.
  MetalBuffer organPromptTokens;
  OrganTelemetry organTotals;
  uint64_t organBegins = 0;
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  // Whether a streamed-expert target's cycles plan a draft's block a lane
  // (RuntimeInstrumentation::planBlocks).
  bool blockPlans = false;
  // The captured rows of positions 0 .. replacedCaptureRows - 1 that every
  // prefill command's draft reads in place of those its target captured
  // (RuntimeInstrumentation::replaceCapturedRows).
  std::optional<MetalBuffer> replacedCaptures;
  uint32_t replacedCaptureRows = 0;
  // Whether commands copy the target's logits before their policy
  // (RuntimeInstrumentation::captureTargetLogits), and the copies, one per
  // batch lane of the last command that made them.
  bool capturingTargetLogits = false;
  std::vector<std::vector<float>> capturedTargetLogits;
  // The choices of the cycles the budget sized (RuntimeInstrumentation::
  // takeStepChoices).
  std::vector<RuntimeInstrumentation::StepChoice> stepChoices;
  // The level check's remembered cost of its step over its median now
  // (RuntimeInstrumentation::levelRatio; none without a check).
  std::optional<double> levelRatio;
  // The tokens a constrained request's next cycle gives rows of its tree,
  // by request (RuntimeInstrumentation::replaceTreeTokens).
  std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> treeTokens;
  // The temperature and noise a request's next cycle draws its tree at, by
  // request (RuntimeInstrumentation::redrawTree).
  std::unordered_map<uint64_t, std::pair<float, uint64_t>> treeDraws;
  // The proposal head that stands in for a model's own, which sets each
  // lane's head chain from its tokens and pending token as its cycle
  // proposes (RuntimeInstrumentation::proposeHead).
  std::function<std::vector<uint32_t>(std::span<const uint32_t>, uint32_t)> syntheticHead;
#endif
  explicit Impl(RuntimeContext value)
      : backend(value.backend),
        model(value.model),
        geometry(RuntimeGeometry::from(value.model, value.kvPages.layout().format, value.stateStorage.layout().target,
                                       StreamedParts::loaded(value.model, value.blockCache != nullptr), value.lanes,
                                       value.shardedSelection)),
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
        draftHead(withoutLora(targetModel->vocabularyProjection())),
        draftModel(value.model.draft, value.backend, operators,
                   targetModel->vocabularyProjection().lora ? draftHead : targetModel->vocabularyProjection(),
                   geometry.target.draftVocabulary, geometry.target.draftLogitFinish(), geometry.target.stopTokens,
                   geometry.target.narrowDraftVocabulary, targetModel->headColumnTokens()),
        aneFfn(value.aneFfn), blockCache(value.blockCache), historyStream(value.historyStream),
        limits(splash::model::commandLimits(geometry, aneFfn ? aneFfn->minimumRows() : 0)) {
    if (states.layout() != model.stateLayout(states.layout().target.format, states.layout().target.cachedCodes) ||
        kvPages.layout() != model.targetKvLayout(kvPages.layout().format) || !blockCache != !historyStream) {
      throw std::invalid_argument(
          "model runtime resources do not match the loaded model");
    }
    buildId = value.buildId;
    if (value.cpuPrefillShare) {
      targetModel->takeCpuPrefill(value.cpuPrefillShare);
      logLine("CPU prefill split: the performance cores take ", std::fixed, std::setprecision(2), value.cpuPrefillShare,
              " of the attention input projections in chunks of ", ops::CpuPrefill::kMinimumRows, " rows or more; ",
              targetModel->cpuPrefill()->bytes() / 1'000'000, " MB of weights and rows of its own (--cpu-prefill off turns it off).");
    }
    if (value.aneAttention) {
      const kv::Layout &layout = geometry.target.kvLayout;
      if (!layout.hasBaseView() || !ops::AneAttention::supports(layout.baseView()))
        throw std::invalid_argument("--ane-attention shares a Gemma 4 26B-A4B target's full layers over INT8 K/V alone");
      try {
        auto split = std::make_shared<ops::AneAttention>(backend);
        logLine("Neural Engine attention split: pieces of ", ANE_ATTENTION_PIECE_TOKENS, " history tokens, ",
                std::fixed, std::setprecision(1), split->pieceMilliseconds(ops::AneAttention::kMaximumRows),
                " ms each for a chunk of ", ops::AneAttention::kMaximumRows, " rows; ", split->bytes() / 1'000'000,
                " MB of surfaces (--ane-attention off turns it off).");
        targetModel->takeAneAttention(std::move(split));
      } catch (const std::runtime_error &error) {
        logWarning("Neural Engine attention split not started (", error.what(),
                   "); the GPU runs the prefill attention alone.");
      }
    }
    prefillArena =std::make_unique<PrefillArena>(backend, geometry, operators);
    decodeArena = std::make_unique<DecodeArena>(backend, geometry, operators);
    if ((organs = targetModel->organs())) {
      organTotals.sinceUnixMs = unixMilliseconds();
      for (const ops::OrganSet::Info &organ : organs->info())
        organTotals.organs.push_back({.path = organ.path,
                                      .run = organ.run,
                                      .rank = organ.rank,
                                      .parameters = organ.parameters,
                                      .standardized = organ.standardized,
                                      .observe = organ.observe,
                                      .tokenGate = organ.tokenGate});
      // The input token of each lane's final prompt row, which a token gate reads at its first selection
      // (finishPrompt, encodeInitialSelections).
      if (organs->tokenGated())
        organPromptTokens = backend.allocateBuffer(bytesFor<uint32_t>(kLaneCount), metal::BufferStorage::Shared,
                                                   "organ prompt tokens");
    }
    std::vector<MetalBuffer> scratchBuffers = targetModel->scratchBuffers();
    std::ranges::copy(decodeArena->buffers(), std::back_inserter(scratchBuffers));
    scratchBuffers.push_back(prefillArena->buffer());
    scratch.emplace(backend, std::move(scratchBuffers), [this] {
      prefillArena->writeConstants(geometry);
      decodeArena->writeConstants();
      targetModel->writeScratchConstants();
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
    // A family loaded without a draft (ModelDescriptor::draftOptional) runs
    // every decode cycle as a plain step.
    if (model.descriptor.draft.absent()) {
      noDraft = true;
      plainRows = 1;
      if (const uint32_t depth = targetModel->headDraftDepth())
        logLine("MTP drafter loaded: a cycle verifies chains of up to ", depth, " drafted tokens.");
    }
    // A decode step's classes, up to the rows a step runs in one pass: a
    // streamed expert store's fewest whole rounds that hold an anchor a lane
    // and a draft's block (a 48-row step on a 32-row store takes a second
    // round, +30% a step), else a step's most (stepRows). Under --verify-rows
    // auto the start measures them (Runtime::warmupDecodeBatch) unless an
    // earlier start of this model and build on this Mac did; a target whose
    // experts stream measures none, its cycles' cost line pricing its rows
    // (CostLine), whose steps end at the classes' last rows.
    std::optional<std::pair<ops::MoeShape, uint32_t>> moe;
    if (geometry.target.ffnKind == QwenFfnKind::SparseMoe)
      moe.emplace(geometry.target.moeShape(), geometry.target.moeRouterFormat);
    mostStepRows = geometry.target.stepRows();
    if (model.expertStore()) {
      const uint32_t round = ExpertStore::cycleRows();
      mostStepRows = std::min(mostStepRows, (geometry.target.lanes + kDraftRows + round - 1) / round * round);
    }
    const bool decodeInt8 = std::ranges::any_of(
        geometry.target.decodeProjections,
        [](const ops::ProjectionShape &shape) { return ops::unitFormats(shape).decodeInt8Takes; });
    const ops::DecodeRowKernels rowKernels = std::visit([&](const auto &layout) {
      return ops::DecodeRowKernels{.messageGates = layout.messageGates(),
                                   .hyperNorms = layout.hyperConnected(),
                                   .decodeInt8 = decodeInt8};
    }, geometry.layout);
    stepClasses = operators.decodeRowClasses(mostStepRows, moe, rowKernels);
    // A target of oQh projections prices its steps by theirs, whose rows grow
    // by more than its others', while the start creates every class's kernels.
    const bool trellis = std::ranges::any_of(geometry.target.decodeProjections, &ops::ProjectionShape::trellis);
    ops::DecodeRowKernels pricedKernels = rowKernels;
    pricedKernels.trellis = trellis;
    const std::vector<uint32_t> pricedClasses = operators.decodeRowClasses(mostStepRows, moe, pricedKernels);
    measuredLanes = ExecutionLimits::measuredLanes(geometry.target.lanes);
    prefillClasses = operators.prefillRowClasses(moe, geometry.target.hyperConnected());
    if (value.verifyRows == VerifyRows::Auto) {
      verifyBudget.emplace();
      if (model.expertStore()) {
        costLine.emplace(geometry.target.lanes, pricedClasses);
      } else {
        stepCosts.emplace(geometry.target.lanes, pricedClasses, mostStepRows,
                          geometry.target.ffnKind == QwenFfnKind::SparseMoe, operators.betweenRowClasses(trellis));
        // Whole-history layers of a geometry of their own run a tile's rows
        // in that geometry's parts, each a pass over the history.
        if (geometry.target.twoAttentionGeometries())
          stepCosts->setPassRows(kv::attentionPassRows(
              geometry.target.fullAttentionQueryHeads / geometry.target.fullAttentionKvHeads,
              geometry.target.fullAttentionHeadDimension));
        // Each measured width's measurement and level check fit the startup
        // runway's blocks from the decode warmup block
        // (Runtime::measureDecodeSteps, warmupDecodeBatch,
        // ExecutionLimits::runwayPages).
        stepCosts->requireRunway(ExecutionLimits::decodeWarmupBlock,
                                 ExecutionLimits::runwayPages(value.kvPages.extentPages(), geometry.target.lanes,
                                                              value.kvPages.layout().blockPages()) /
                                     value.kvPages.layout().blockPages());
        for (const uint32_t lanes : measuredLanes) {
          const std::optional<std::string> line = value.recallStepCosts ? value.recallStepCosts(lanes) : std::nullopt;
          if (!line)
            continue;
          stepCosts->recall(lanes, *line);
          if (stepCosts->measured(lanes))
            logLine("Decode step costs of ", lanes, lanes == 1 ? " lane" : " lanes",
                    " as an earlier start measured them: ", *line);
        }
      }
    }
    rememberStepCosts = std::move(value.rememberStepCosts);
    forgetStepCosts = std::move(value.forgetStepCosts);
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

  // Warmup selects greedily, so the first sampled, penalized or constrained
  // request would compile the policy's kernels inside its TTFT and stall the
  // engine meanwhile; compile them now. A sampled, penalized and constrained
  // lane whose thinking budget ran out and that excludes a token, and a
  // greedy one, reach every kernel the first-token and verify selections and
  // the drafts they verify dispatch, and a greedy lane that excludes a
  // header's recipient after the header's start, beside a greedy one, the
  // exclusion such a lane dispatches instead (RequestThinkingHeader).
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
    const ops::SamplingPolicy header{.excludedToken = 0, .excludedAfter = end, .excludedAfterRead = 1};
    const std::array<ops::SamplingPolicy, 4> policies{sampled, {}, header, {}};
    const std::array<uint32_t, 2> stateLanes{0, 1};
    // Two policies in one command of two lanes, or one after the other on a
    // runtime of one.
    const uint32_t lanes = std::min<uint32_t>(2, geometry.target.lanes);
    CommandGraph graph;
    for (uint32_t first = 0; first < policies.size(); first += lanes) {
      const auto policy = std::span(policies).subspan(first, lanes);
      const ops::PenaltyTable penalties{penaltyTable, std::span(stateLanes).first(lanes)};
      sampling.addInitial(graph, policy, samplingBuffers(lanes), laneRowsOf(lanes), geometry.target.stopTokens,
                          penalties);
      sampling.addVerify(graph, policy, samplingBuffers(lanes), stepOf(lanes, lanes * kDraftRows),
                         geometry.target.stopTokens, penalties);
    }
    backend.preparePipelines(graph.dispatches());
  }

  Request &request(uint64_t id) {
    auto found = requests.find(id);
    if (found == requests.end())
      throw std::out_of_range("unknown request");
    return found->second;
  }

  static bool samplingEnabled(const Request &entry) noexcept {
    return samplingPolicy(entry).samples();
  }

  // Qwen3.5 M-RoPE: text rows advance one counter shared by all three axes;
  // an image's rows spread over (t, h, w) from the counter at the image start
  // and the counter then advances by max(merged height, merged width). A
  // target whose image rows take their tokens' positions
  // (sequentialImagePositions) rotates every row at its index on all three,
  // as does a model whose image rows advance it one each
  // (Request::imageRowsAdvance).
  std::array<uint32_t, 3> ropePosition(const Request &entry, uint64_t logical) const {
    if (sequentialImagePositions) {
      const auto position = static_cast<uint32_t>(logical);
      return {position, position, position};
    }
    int64_t delta = 0;
    for (const ImageState &image : entry.images) {
      const ImageSpan &span = image.span;
      if (entry.imageRowsAdvance || logical < span.offset)
        break;
      const uint32_t mergedHeight = span.gridHeight / (entry.imageMerge * span.pool);
      const uint32_t mergedWidth = span.gridWidth / (entry.imageMerge * span.pool);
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
    return uint64_t{span.grid().mergedTokens(model.descriptor.vision.spatialMerge)} *
           geometry.target.hiddenSize * sizeof(uint16_t);
  }

  // The bytes of an image's pixels in the tower's patches.
  uint64_t pixelBytes(const ImageSpan &span) const { return span.pixelBytes(model.descriptor.vision.patchSize); }

  static ImageKey imageKey(const ImageSpan &span) noexcept {
    return {span.digestLo, span.digestHi,     span.gridHeight, span.gridWidth,
            span.contentHeight, span.contentWidth, span.frames, span.pool};
  }

  // The rows of an identical image that something still holds, moved to the
  // front of the embedding cache when it is there; null otherwise.
  std::shared_ptr<ImageRows> findRows(const ImageSpan &span) {
    const auto found = imageRows.find(imageKey(span));
    std::shared_ptr<ImageRows> rows = found == imageRows.end() ? nullptr : found->second.lock();
    if (rows && rows->cached)
      embeddingCache.splice(embeddingCache.begin(), embeddingCache, *rows->cached);
    return rows;
  }

  // Keeps encoded rows for reuse as the most recently used, dropping the
  // least recently used while the rows kept for reuse exceed the cache's
  // bytes. Rows count as Metal allocates them (MetalBuffer::allocatedBytes),
  // as the memory a reclaim frees: an image's rows are whole pages only at
  // some token counts (every 32 tokens of Inkling-2-Mini's 2304 values), and
  // take more than their values at the others.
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

  // The bytes of the distinct rows states in RAM hold: all of them, or only
  // those the embedding cache does not hold as well.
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

  // A state in RAM whose boundary lies inside an image, less than a page
  // before its end, holds the image's encoded rows, unless that would take
  // the rows kept for reuse past the cache's bytes: the state returned owns
  // them. Boundaries deeper inside an image keep only the embedding cache.
  std::shared_ptr<const CompositeState>
  holdStraddledRows(const Request &entry, uint64_t boundary,
                    std::shared_ptr<const CompositeState> state) {
    std::erase_if(stateHolds, [](const std::weak_ptr<const HeldState> &hold) {
      return hold.expired();
    });
    for (const ImageState &image : entry.images) {
      // The command that reached the boundary encoded the image, and a
      // command's states are held before it releases the rows of the images
      // it finished.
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

  // Drops one entry of the embedding cache and returns the bytes it held.
  uint64_t uncache(std::list<std::shared_ptr<ImageRows>>::iterator entry) noexcept {
    const uint64_t bytes = (*entry)->embeddings.allocatedBytes();
    (*entry)->cached.reset();
    embeddingCache.erase(entry);
    embeddingCacheBytes -= bytes;
    ++counters.imageEmbeddingEvictions;
    return bytes;
  }

  // A resident request returns its lane's buffers to the pool, and its
  // floor of the hot block cache.
  void releaseLane(Request &entry) {
    if (replyDraft && replyDraft->requestId == entry.id)
      replyDraft.reset();
    if (entry.resultInvalid)
      states.clearDraftRings(entry.stateLane);
    states.releaseLane(entry.stateLane, entry.id);
    pageTableBindings[entry.stateLane] = {};
    if (blockCache)
      blockCache->releaseLane(entry.stateLane);
  }

  // A request lets go of its images; the encoded ones stay in the cache.
  void releaseImages(Request &entry) {
    for (const ImageState &image : entry.images) {
      if (image.rows && image.rows->encoded)
        retain(image.rows);
    }
    entry.images.clear();
  }

  // Whether the request has begun and holds its lane.
  [[nodiscard]] bool residentRequest(uint64_t id) const noexcept {
    const auto found = requests.find(id);
    return found != requests.end() && found->second.resident;
  }

  // Whether the history's staging is still a prompt's: that of a request it
  // was reserved for, while the request is resident and its prompt goes on.
  // Releasing it would only make the request's next command allocate it
  // again, could never fund its own growth, and would take the pages a
  // command between its passes streams. Once it is not, a decoding lane's
  // floor replaces it (reserveSpilledReads), it goes once its requests left
  // (releaseLeftStaging), or an idle reclaim gives it back.
  [[nodiscard]] bool stagingHeld() const noexcept {
    return std::ranges::any_of(stagingRequests, [this](uint64_t id) {
      const auto holder = requests.find(id);
      return holder != requests.end() && holder->second.resident && !holder->second.promptComplete;
    });
  }

  // The history's staging for a request's prompt, granted or refused; it
  // stays the staging of the other resident requests it was reserved for.
  [[nodiscard]] ModelMemoryAdmission reserveStaging(uint64_t requestId, uint32_t pages) {
    std::erase_if(stagingRequests, [this](uint64_t id) { return !residentRequest(id); });
    if (std::ranges::find(stagingRequests, requestId) == stagingRequests.end())
      stagingRequests.push_back(requestId);
    return historyStream->reserve(pages);
  }

  // Gives the history's staging back, which then is no request's.
  uint64_t releaseStaging() {
    stagingRequests.clear();
    return historyStream->releaseIdle();
  }

  // Gives the history's staging back once every request it was reserved
  // for left, ended or suspended (cancelled, scored, stopped at its first
  // token, timed out), at the first point no command runs, which releasing
  // its extents needs: as the last request leaves, or else before the next
  // command (Runtime::submit, which the engine calls with none in flight).
  // While one of them holds its lane, the staging waits for its decoding
  // floor or an idle reclaim instead.
  void releaseLeftStaging() {
    if (!historyStream || backend.commandInFlight())
      return;
    if (std::ranges::none_of(stagingRequests, [this](uint64_t id) { return residentRequest(id); }))
      static_cast<void>(releaseStaging());
  }

  // Puts back the encoder a start replaced, or drops the one it built,
  // unless the start completes: an admission granted it, but a later step of
  // the start threw.
  struct VisionRollback final {
    Impl &runtime;
    std::shared_ptr<ops::ImageEncoder> previous;
    bool committed = false;
    ~VisionRollback() {
      if (!committed)
        runtime.vision = std::move(previous);
    }
  };

  // What a refused start matched (StateAdmission::held): the rows it would
  // share and, when an image still needs its encode and the live encoder
  // covers it, that encoder.
  struct Matched final {
    std::vector<std::shared_ptr<ImageRows>> rows;
    std::shared_ptr<ops::ImageEncoder> encoder;
  };

  // A request's lane with everything else its start allocates, in one
  // admission: the pixel and embedding buffers of the images nothing holds
  // yet and, when an image still needs an encode that the live encoder does
  // not cover, a vision scratch sized for the largest such image. That
  // encoder replaces the live one, which covers fewer patches, so every
  // image waiting on the old one fits the new; a command in flight keeps the
  // old arena until it completes. Rows something holds are shared, encoded
  // or not. Images the restored prefix covers are left out: only their
  // spans are kept. At the budget the engine retries a denied start after
  // each reclaim step, and a denial builds nothing, so no encoder arena,
  // image buffer or lane state is built and dropped every time. The refusal
  // keeps its cause and holds what it matched, so the reclaim before the
  // retry spares it; a grant hands the request's images to `images` and
  // counts the rows it shares as reuses, each once.
  StateAdmission activate(const ModelRequest &request, uint32_t stateLane,
                          std::vector<ImageState> &images) {
    if (request.images.empty())
      return laneAdmission(stateLane, states.tryActivateLane(stateLane, request.id));
    // The engine rejects image requests at submission when there is no vision.
    if (!model.descriptor.hasVision())
      throw std::logic_error("image request reached a model without vision");
    // The entries of rows nothing holds any more go before this start adds
    // its own.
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
      // The engine refuses such a request before it starts (Engine::admit).
      if (span.pixelsOmitted)
        throw std::logic_error("an image without its pixels lies past the restored prefix");
      // New rows enter the registry now, so a repeated placement shares
      // them; they have no buffers until the admission allocates them.
      std::shared_ptr<ImageRows> rows = findRows(span);
      if (!rows) {
        rows = std::make_shared<ImageRows>();
        rows->key = imageKey(span);
        imageRows.insert_or_assign(rows->key, rows);
        // As Metal allocates them, whole pages, as the image cache counts them.
        bytes += alignUp(pixelBytes(span)) + alignUp(embeddingBytes(span));
      } else if (rows->embeddings && std::ranges::find(shared, rows) == shared.end()) {
        shared.push_back(rows);
      }
      if (!rows->encoded)
        encodePatches = std::max(encodePatches, span.gridHeight * span.gridWidth);
      staged.push_back({span, std::move(rows)});
    }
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

  // Model::imageStartBytes: as activate() prices a start's images, with
  // none held or encoded, an image that repeats counted once.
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

  // No image waits for its encode, so the vision arena can go.
  [[nodiscard]] bool visionIdle() const noexcept {
    return std::ranges::none_of(imageRows, [](const auto &entry) {
      const std::shared_ptr<ImageRows> rows = entry.second.lock();
      return rows && !rows->encoded;
    });
  }

  // Encodes in `encodes` every image whose rows first appear in this chunk
  // and overwrites the chunk's placeholder embedding rows, the item's from
  // row `rowBegin` of `hidden` on, with the image rows. Text-only requests
  // add no dispatches. Returns the runs of the chunk's rows it wrote, which a
  // target whose embedding rows are normed leaves as they are
  // (QwenTargetPrefillSequence::imageRows).
  std::vector<QwenTargetImageRows> addImageRows(CommandGraph &graph, CommandGraph &encodes, Request &entry,
                                                const ModelBatchItem &item, const MetalBuffer &hidden,
                                                uint32_t rowBegin) {
    std::vector<QwenTargetImageRows> runs;
    const uint64_t chunkBegin = item.logicalPosition;
    const uint64_t chunkEnd = chunkBegin + item.tokenCount;
    for (ImageState &image : entry.images) {
      const uint64_t begin = std::max<uint64_t>(chunkBegin, image.span.offset);
      const uint64_t end = std::min<uint64_t>(chunkEnd, image.span.end());
      if (begin >= end)
        continue;
      if (!image.rows)
        throw std::logic_error("prefill reached an image its activation left out");
      ImageRows &rows = *image.rows;
      if (!rows.encoded && !rows.encoding) {
        if (!vision)
          throw std::logic_error("image request has no vision encoder");
        vision->encode(encodes, image.span.grid(), rows.pixels, rows.embeddings);
        rows.encoding = true;
        ++counters.imageEncodes;
      }
      const uint32_t width = model.vision.tensors.layout.outputHiddenSize;
      const QwenTargetImageRows run{rowBegin + static_cast<uint32_t>(begin - chunkBegin),
                                    static_cast<uint32_t>(end - begin)};
      ops::RowCopy::add(graph, rows.embeddings, {static_cast<uint32_t>(begin - image.span.offset), width, 0}, hidden,
                        {run.begin, width, 0, geometry.target.residualElement()}, run.rows, width);
      runs.push_back(run);
    }
    return runs;
  }

  // The request's next 64 random bits: splitmix64 of its seed and counter.
  static uint64_t nextBits(Request &entry) noexcept {
    uint64_t value =
        entry.sampling.seed + (++entry.rngCounter) * 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
  }

  static float nextUniform(Request &entry) noexcept { return float(nextBits(entry) >> 40) * 0x1p-24F; }

  // A decode cycle's uniforms, one for each row of the lane's verify block
  // (metal/abi/Sampling.h), and its draft's noise.
  static void stageSamplingCycle(Request &entry) noexcept {
    for (float &uniform : entry.cycleUniforms)
      uniform = nextUniform(entry);
    entry.cycleNoise = nextBits(entry);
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
    // Rewrite only what changed since the tables were written: nothing at
    // the same revision, the entries from the first changed page on at the
    // next one, and everything after two changes or for another request.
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

  // Whether some page of a command's item holds only its index, its K/V
  // read through the command's SpilledKvReads.
  static bool readsSpilledKv(const ModelBatchItem &item) noexcept {
    return item.pageSources && item.pageSources->indexPages();
  }

  // A reader of spilled K/V, which a runtime whose K/V stays in memory
  // lacks: none of its pages holds only its index.
  template <class Reader> static Reader &spilledReader(Reader *reader) {
    if (!reader) throw std::logic_error("a command reads spilled K/V on a runtime without its readers");
    return *reader;
  }

  // A decode command's reads of spilled K/V: the null one unless a lane's
  // pages hold only their index.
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

  // A prefill command's: the null one unless a lane's history holds Index
  // pages, which one lane of a command streams (CommandLimits::
  // indexPageLanes), over the attention layers of the command's `layers`.
  [[nodiscard]] std::shared_ptr<SpilledKvReads> prefillReads(std::span<const ModelBatchItem> items,
                                                             QwenPrefillLayers layers) {
    const auto streamed = std::ranges::find_if(items, readsSpilledKv);
    if (streamed == items.end())
      return std::make_shared<SpilledKvReads>();
    const uint64_t end = streamed->logicalPosition + streamed->tokenCount;
    return std::make_shared<SpilledKvReads>(
        spilledReader(historyStream), static_cast<uint32_t>(streamed - items.begin()), streamed->pageSources,
        static_cast<uint32_t>((end + kv::kPageTokens - 1) / kv::kPageTokens),
        laneTables(request(streamed->requestId).stateLane).pages.front(), kvPages.layers(),
        AttentionLayers{attentionLayersBefore(geometry.target, layers.first),
                        attentionLayersBefore(geometry.target, layers.end)});
  }

  // A command keeps every rule of the commands the runtime runs
  // (commandViolation), checked before anything of it is encoded or
  // written: std::invalid_argument names the first it breaks.
  void requireCommand(const BatchPlan &plan, std::span<const ModelBatchItem> items) const {
    if (const std::optional<std::string_view> broken = commandViolation(limits, plan, items))
      throw std::invalid_argument(std::string(*broken));
  }

  // The layers a prefill command's pass runs (BatchPlan::passes): from
  // BatchPlan::layer, an even share of the layers left over the passes left
  // (model::passLayers), all of them for a command that runs whole.
  [[nodiscard]] QwenPrefillLayers passLayers(const BatchPlan &plan) const noexcept {
    const LayerRange layers = splash::model::passLayers(plan.layer, plan.passes - plan.pass, limits.layers);
    return {layers.first, layers.end};
  }

  // Runtime::prefillWork: what the pass computes (prefillCommandWork).
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t first,
                                        uint32_t passesLeft) const {
    return prefillCommandWork(geometry.target, lanes, first, passesLeft);
  }

  // The blocks each of a command's `lanes` lanes could not read
  // (ModelStepResult::unreadableKvBlocks), each once.
  static std::vector<std::vector<uint64_t>> unreadableBlocks(const SpilledKvReads &reads, size_t lanes) {
    std::vector<std::vector<uint64_t>> blocks(lanes);
    for (const KvReadFailure &failure : reads.failures())
      blocks.at(failure.lane).push_back(failure.block);
    for (std::vector<uint64_t> &lane : blocks) {
      std::ranges::sort(lane);
      lane.erase(std::ranges::unique(lane).begin(), lane.end());
    }
    return blocks;
  }

  // A second geometry's table (Gemma 4's full layers: fullCos and
  // fullSin, QwenTargetPrefillBuffers::fullRopeCos) of the same target rows,
  // where its rows rotate pairs of their own.
  void addRopeTables(CommandGraph &graph, MetalBuffer targetPositions,
                     uint32_t targetRows, MetalBuffer draftPositions,
                     uint32_t draftRows, MetalBuffer targetCos,
                     MetalBuffer targetSin, MetalBuffer draftCos,
                     MetalBuffer draftSin, MetalBuffer fullCos = {}, MetalBuffer fullSin = {}) const {
    // A family loaded without a draft (ModelDescriptor::draftOptional) has
    // no draft rows to rotate, whatever rows its plan captured.
    if (geometry.draft.absent())
      draftRows = 0;
    // A target without RoPE builds no target tables, its draft's alone.
    const uint32_t rotatedRows = geometry.target.rotaryPairs ? targetRows : 0;
    if (!rotatedRows && !draftRows) return;
    if (const uint32_t fullPairs = geometry.target.fullAttentionRotatedPairs; fullPairs && targetRows) {
      // Target rows alone: its own buffers stand in for the draft's, which
      // the kernel does not read without draft rows.
      const MetalBuffer frequencies = prefillArena->get(PrefillTensor::FullTargetInverseFrequencies);
      ops::RoPE::addTables(graph, targetPositions, targetPositions, frequencies, frequencies, fullCos, fullSin,
                           fullCos, fullSin,
                           {.target_rows = targetRows,
                            .draft_rows = 0,
                            .target_scale = geometry.target.ropeScaling.attentionFactor()},
                           kPrefillRows, fullPairs);
    }
    // Without a draft its arena holds no draft tables: the target's buffers
    // stand in for them, which the kernel does not read without draft rows.
    const bool draftless = geometry.draft.absent();
    const MetalBuffer targetFrequencies = prefillArena->get(PrefillTensor::TargetInverseFrequencies);
    if (draftless) {
      draftPositions = targetPositions;
      draftCos = targetCos;
      draftSin = targetSin;
    }
    ops::RoPE::addTables(
        graph, std::move(targetPositions), std::move(draftPositions), targetFrequencies,
        draftless ? targetFrequencies : prefillArena->get(PrefillTensor::DraftInverseFrequencies),
        std::move(targetCos), std::move(targetSin), std::move(draftCos),
        std::move(draftSin),
        {.target_rows = rotatedRows,
         .draft_rows = draftRows,
         .target_scale = geometry.target.ropeScaling.attentionFactor()},
        kPrefillRows, geometry.target.rotaryPairs);
  }

  // A constrained lane keeps its final prompt row, which prefill leaves at
  // its lane's row of Hidden0, until its first mask arrives.
  void captureFinalHidden(Request &entry, uint32_t lane) const {
    const uint8_t *source =
        contents<uint8_t>(decodeArena->rows(TargetTensor::Hidden0, {lane, 1}), "target final hidden source");
    entry.finalTargetHidden.assign(source, source + streamRowBytes());
  }

  // The bytes of a row of the target's residual stream, of its element: what
  // a constrained lane holds of its final prompt row.
  [[nodiscard]] uint64_t streamRowBytes() const noexcept {
    return uint64_t{geometry.target.hiddenSize} * ops::elementBytes(geometry.target.residualElement());
  }

  // A request's organ counts, the rows computed while it ran, into the totals and the log.
  void endOrganRequest(uint64_t id, const Request &entry) {
    const std::vector<uint64_t> now = organs->counts();
    const auto delta = [&](size_t at) { return now[at] - entry.organStart[at]; };
    const bool overlapped = entry.organOverlapped || organBegins != entry.organBegin;
    OrganTelemetry &totals = organTotals;
    ++totals.requests;
    totals.requestsWithFire += delta(1) != 0;
    totals.requestsOverlapped += overlapped;
    totals.requestPositions += delta(0);
    totals.requestFired += delta(1);
    std::string each;
    for (size_t at = 0; at < totals.organs.size(); ++at) {
      totals.organs[at].requestsWithFire += delta(2 + at) != 0;
      each += (at ? ", " : "") + totals.organs[at].run + (totals.organs[at].observe ? " observe " : " apply ") +
              std::to_string(delta(2 + at));
    }
    if (totals.recent.size() == kRecentOrganRequests) totals.recent.erase(totals.recent.begin());
    totals.recent.push_back({id, unixMilliseconds(), delta(0), delta(1), overlapped});
    logLine("Organs · request ", id, " · positions ", delta(0), " · fired ", delta(1), " (", each, ")",
            overlapped ? " · overlapped" : "");
  }

  // The status's organs: the totals of the ended requests and the counts since the load.
  [[nodiscard]] std::shared_ptr<const OrganTelemetry> organTelemetry() const {
    auto result = std::make_shared<OrganTelemetry>(organTotals);
    const std::vector<uint64_t> now = organs->counts();
    result->positionsSeen = now[0];
    result->positionsFired = now[1];
    for (size_t at = 0; at < result->organs.size(); ++at) result->organs[at].positionsFired = now[2 + at];
    return result;
  }

  // The final-normed hidden row `row` of the last head (DecodeTensor::FinalHidden), which selected the lane's
  // pending token, for its proposal head's next chain.
  void captureHeadHidden(Request &entry, uint32_t row) const {
    if (!noDraft || !targetModel->headDraftDepth()) return;
    const uint16_t *source =
        contents<uint16_t>(decodeArena->all(DecodeTensor::FinalHidden), "final hidden") + uint64_t{row} *
                                                                                            geometry.target.hiddenSize;
    entry.headHidden.assign(source, source + geometry.target.hiddenSize);
  }

  // An ec_dump request's shard (ModelRequest::mtpDumpPath, model/MtpDump.hpp) for a target whose proposal head
  // reads the K/V of its last sliding and its last full attention layer (Gemma 4's MTP drafter): the KV layout's
  // last windowed layer and its last other one. A shard that cannot be made leaves the request without one, logged;
  // the request runs on as any other.
  void openMtpDump(Request &entry, const ModelRequest &request) const {
    if (!(request.flags & RequestMtpDump) || request.mtpDumpPath.empty())
      return;
    const kv::Layout &layout = kvPages.layout();
    const MtpDumpIdentity identity{.model = model.name() + " sha256:" + model.manifestFingerprintSha256,
                                   .engine = buildId,
                                   .kvFormat = std::string(kv::formatName(layout.format))};
    // Listed positions: their final-normed hidden rows alone, of any target whose head reads a final RMS norm.
    if (!request.mtpDumpPositions.empty()) {
      if (!targetModel->finalNorm()) {
        logLine("ec_dump · request ", request.id, " · no shard: the target's head reads no final RMS norm");
        return;
      }
      try {
        entry.mtpDump = std::make_shared<MtpDumpShard>(
            std::filesystem::path(std::string(request.mtpDumpPath)),
            MtpDumpShape{.hidden = geometry.target.hiddenSize, .hiddenOnly = true}, request.prompt, identity,
            request.mtpDumpPositions);
      } catch (const std::exception &error) {
        logLine("ec_dump · request ", request.id, " · no shard: ", error.what());
      }
      return;
    }
    uint32_t sliding = ~0u, full = ~0u;
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
      (layout.windowed(layer) ? sliding : full) = layer;
    if (!targetModel->headDraftDepth() || sliding == ~0u || full == ~0u) {
      logLine("ec_dump · request ", request.id, " · no shard: the target has no MTP drafter over sliding and full layers");
      return;
    }
    const kv::Layout s = layout.layerLayout(sliding), f = layout.layerLayout(full);
    try {
      entry.mtpDump = std::make_shared<MtpDumpShard>(
          std::filesystem::path(std::string(request.mtpDumpPath)),
          MtpDumpShape{.hidden = geometry.target.hiddenSize,
                       .slidingLayer = sliding,
                       .slidingHeads = s.kvHeads,
                       .slidingDimension = s.headDimension,
                       .fullLayer = full,
                       .fullHeads = f.kvHeads,
                       .fullDimension = f.headDimension},
          request.prompt, identity);
    } catch (const std::exception &error) {
      logLine("ec_dump · request ", request.id, " · no shard: ", error.what());
    }
  }

  // An ec_dump request's records of the command's chunks (Request::mtpDump): of each batch of up to kMtpDumpRows
  // of its rows, the target's head over the chunk's last-layer rows (every row of its chunks: everyRow) into the
  // dump's own buffers, then a host step that writes each row's record from them and from the K/V pages the
  // command's layers wrote. A record of a position past the prompt (a resumed lane's replay) is not written.
  // ponytail: the host steps hold the command, and with it any lane prefilling beside the dump, for the top-32
  // selection and the file writes (about 18 KB a row); a writer thread off the command if that share shows.
  struct PrefillChunk;
  void encodeMtpDumps(CommandGraph &graph, std::span<const PrefillChunk> chunks,
                      std::span<const MetalBuffer> finalHidden) {
    const uint32_t hidden = geometry.target.hiddenSize, vocabulary = geometry.target.vocabularySize;
    for (uint32_t c = 0; c < chunks.size(); ++c)
      for (const PrefillSequence &sequence : chunks[c].sequences) {
        const std::shared_ptr<MtpDumpShard> shard = sequence.entry->mtpDump;
        if (!shard || shard->finished())
          continue;
        if (!mtpDumpHidden)
          mtpDumpHidden = backend.allocateBuffer(bytesFor<uint16_t>(uint64_t{kMtpDumpStorageRows} * hidden),
                                                 metal::BufferStorage::Shared, "ec_dump final hidden");
        const ModelBatchItem &part = sequence.part;
        const uint64_t requestId = sequence.entry->id;
        const auto finishWhenWhole = [shard, requestId] {
          if (shard->written() == shard->records()) {
            shard->finish();
            logLine("ec_dump · request ", requestId, " · ", shard->records(), " positions written");
          }
        };
        const auto stopAt = [shard, requestId](uint32_t position, const std::exception &error) {
          logLine("ec_dump · request ", requestId, " · stopped at position ", position, ": ", error.what());
          try {
            shard->finish();
          } catch (const std::exception &) {
          }
        };
        // Hidden only: the final norm alone (no head, no organ) over the batches that hold a listed position, a
        // storage buffer's rows at a time, and a host step that writes the listed rows.
        if (shard->shape().hiddenOnly) {
          for (uint32_t first = 0; first < part.tokenCount; first += kMtpDumpStorageRows) {
            const uint32_t rows = std::min(kMtpDumpStorageRows, part.tokenCount - first);
            const auto position = static_cast<uint32_t>(part.logicalPosition + first);
            if (!shard->wants(position, rows))
              continue;
            ops::Normalization::addRms(graph, prefillOutputRows(finalHidden[c], sequence.rowBegin + first, rows),
                                       *targetModel->finalNorm(), mtpDumpHidden, hidden, rows);
            graph.host([this, shard, rows, position, finishWhenWhole, stopAt] {
              if (shard->finished())
                return;
              try {
                writeMtpDumpHidden(*shard, position, rows, contents<uint16_t>(mtpDumpHidden, "ec_dump final hidden"));
                finishWhenWhole();
              } catch (const std::exception &error) {
                stopAt(position, error);
              }
            });
          }
          continue;
        }
        if (!mtpDumpLogits)
          mtpDumpLogits = backend.allocateBuffer(bytesFor<float>(uint64_t{kMtpDumpStorageRows} * vocabulary),
                                                 metal::BufferStorage::Shared, "ec_dump logits");
        const kv::Layout &layout = kvPages.layout();
        const auto table = [&](uint32_t layer) {
          const uint32_t page = layout.blockPage(layer);
          const std::span<const uint32_t> pages = page ? std::span<const uint32_t>(part.windowTables[page - 1])
                                                       : part.pageTable;
          return std::vector<uint32_t>(pages.begin(), pages.end());
        };
        const auto tables = std::make_shared<const MtpDumpPages>(
            MtpDumpPages{.sliding = table(shard->shape().slidingLayer), .full = table(shard->shape().fullLayer)});
        for (uint32_t first = 0; first < part.tokenCount; first += kMtpDumpRows) {
          const uint32_t rows = std::min(kMtpDumpRows, part.tokenCount - first);
          if (part.logicalPosition + first >= shard->positions())
            break;
          targetModel->addHeadBatch(graph, prefillOutputRows(finalHidden[c], sequence.rowBegin + first, rows),
                                    mtpDumpHidden, mtpDumpLogits, rows, decodeArena->linearScratch(),
                                    backend.view(prefillArena->get(PrefillTensor::InputTokens, c),
                                                 bytesFor<uint32_t>(sequence.rowBegin + first),
                                                 bytesFor<uint32_t>(rows)));
          graph.host([this, shard, tables, rows, vocabulary, finishWhenWhole, stopAt,
                      position = static_cast<uint32_t>(part.logicalPosition + first)] {
            if (shard->finished())
              return;
            try {
              writeMtpDumpRows(*shard, kvPages, kvPages.layout(), *tables, position, rows,
                               contents<uint16_t>(mtpDumpHidden, "ec_dump final hidden"),
                               contents<float>(mtpDumpLogits, "ec_dump logits"), vocabulary);
              finishWhenWhole();
            } catch (const std::exception &error) {
              stopAt(position, error);
            }
          });
        }
      }
  }

  // Whether the target's proposal head may draft a lane's chain this cycle: from the hidden row that selected its
  // pending token, over its pages' K/V. A lane without that row, of a grammar's forced chain, or whose pages hold only
  // their index (readsSpilledKv) drafts none.
  bool headDrafts(const Request &entry, const ModelBatchItem &item) const {
    return noDraft && targetModel->headDraftDepth() && !entry.headHidden.empty() && entry.grammarChain.empty() &&
           !readsSpilledKv(item) && item.logicalPosition;
  }

  // Counts a cycle in which the target's proposal head drafts no chain of a lane's: by the cause headDrafts names,
  // else `cause`.
  void skipHead(Request &entry, const ModelBatchItem &item, HeadDraftCounts::Skip cause) const {
    if (!noDraft || !targetModel->headDraftDepth())
      return;
    ++entry.headCounts.skipped[headDrafts(entry, item)                          ? cause
                               : !entry.headHidden.empty()                      ? HeadDraftCounts::Other
                               : entry.constraint == ConstraintMode::TokenMask ? HeadDraftCounts::ConstrainedPrefill
                                                                               : HeadDraftCounts::FirstCycle];
  }

  // The cycle's draft part where a model loaded without a draft has a proposal head: each head lane's chain
  // (LaneProposals::head) from its pending token and the hidden row that selected it, as deep as the rows the step
  // laid for it (layOutPlainRows), its tokens into those rows of the verify's input, one lane after another in one
  // command that the target's part follows on the GPU, as a draft's part. A lane the step laid no chain row for
  // drafts none.
  // ponytail: no draft-ahead (encodeDraftAhead): a chain starts at the cycle's selection, its RoPE and attention at
  // the position the host learns from the verify; a tail would need both on the GPU.
  void encodeHeadChains(CommandGraph &graph, std::span<Request *const> entries, std::span<const ModelBatchItem> items,
                        std::span<const LaneProposals> proposals) {
    for (uint32_t lane = 0; lane < entries.size(); ++lane) {
      Request &entry = *entries[lane];
      if (!proposals[lane].head)
        continue;
      // A forced step's rows past its chain hold its anchor, which rows a chain may take as well.
      const ops::LaneRows rows = laneRows(lane);
      const uint32_t steps = std::min(rows.rows - 1, proposals[lane].chain);
      if (!steps) {
        ++entry.headCounts.skipped[HeadDraftCounts::NoRows];
        entry.headUse = Request::HeadUse::None;
        continue;
      }
      // A chain of its judge's token alone has no step left to run.
      const uint32_t ran = proposals[lane].judged ? 1 : 0;
      entry.headCounts.narrow += ran < steps
                                     ? addHeadChain(graph, entry, items[lane], lane, rows.first + 1, steps, ran)
                                     : proposals[lane].narrow;
      ++entry.headCounts.drafted;
    }
  }

  // The head's chain of `steps` tokens for a lane, its first `ran` run already, into the verify's input tokens from
  // row `row` on; whether over its narrow head (Gemma4MtpChain::narrow).
  bool addHeadChain(CommandGraph &graph, Request &entry, const ModelBatchItem &item, uint32_t lane, uint32_t row,
                    uint32_t steps, uint32_t ran) {
    return targetModel->addHeadDraft(
        graph, kvPages,
        {.token = *entry.pendingToken,
         .hidden = entry.headHidden,
         .chunk = chunkParams(item.logicalPosition - 1, 1, item.pageTable),
         .pageTables = synchronizedTables(entry, item).pages,
         .slot = lane,
         .tokens = backend.view(decodeArena->all(DecodeTensor::InputTokens), uint64_t{row} * sizeof(uint32_t),
                                steps * sizeof(uint32_t)),
         .steps = steps,
         .recent = entry.tokens,
         .ran = ran});
  }

  // One step of the head beside a lone lane's `lookup` chain, in a command of its own that the host waits for: the
  // cycle's rows follow from which chain takes it. The lookup chain does where the step's token is its first, else
  // the head's own, which goes on from that step (QwenHeadDraftLane::ran).
  // ponytail: a waited command a judged cycle; the step as the last cycle's tail would spare the wait.
  LaneProposals judgeLookup(Request &entry, const ModelBatchItem &item, uint32_t lane, uint32_t depth,
                            LaneProposals lookup) {
    const auto start = AwakeClock::now();
    CommandGraph graph;
    // The first row past the anchor, which layOutPlainRows writes after this.
    const bool narrow = addHeadChain(graph, entry, item, lane, 1, 1, 0);
    const CommandTiming timing = backend.submitCommandAsync(graph.command()).wait();
    counters.totalDecodeGpuSeconds += timing.gpuSeconds;
    counters.totalDecodeWallSeconds += timing.wallSeconds;
    const uint32_t token = contents<uint32_t>(decodeArena->all(DecodeTensor::InputTokens), "verify input tokens")[1];
    ++entry.headCounts.judged;
    if (token != entry.lookupChain.front()) {
      ++entry.headCounts.overruled;
      entry.lookupChain.clear();
      entry.headUse = Request::HeadUse::Verified;
      lookup = proposeHead(lane, {}, depth, samplingEnabled(entry));
      *contents<uint32_t>(decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens") = token;
      lookup.judged = true;
      lookup.narrow = narrow;
    }
    lookup.waited = AwakeClock::now() - start;
    return lookup;
  }

  static DispatchDraftCapturePlan
  activeDraftCaptures(const Request &entry, const ModelBatchItem &item) {
    if (!entry.draftContextPlan) {
      throw std::logic_error("prefill request has no draft context plan");
    }
    const uint64_t next = item.logicalPosition + item.tokenCount;
    return draftCaptureSpansForDispatch(
        *entry.draftContextPlan, static_cast<uint32_t>(item.logicalPosition),
        static_cast<uint32_t>(next));
  }

  // The rows of a dispatch's draft capture spans (a DispatchDraftCapturePlan,
  // or a prefill group's, which runs several dispatches' worth).
  template <class Spans> static uint32_t captureRows(const Spans &captures) {
    uint32_t rows = 0;
    for (const auto &capture : captures)
      rows += capture.absoluteEnd - capture.absoluteBegin;
    return rows;
  }

  // The lengths after the draft ring takes rows [begin, end) at target
  // length targetTokens. Unless `reset` starts a new window there, the rows
  // continue the ring, which must hold rows ending at `begin`. A prefill
  // capture also keeps the rows' context in the window (`windowed`), which
  // stays current if it was, and so does a decode commit where decode
  // captures states (capturesInDecode); other decode commits leave it behind.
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

  // Only a sampled lane's draws read its cycle's uniforms.
  void uploadSamplingUniforms(const Request &entry, uint32_t lane) const {
    std::copy(entry.cycleUniforms.begin(), entry.cycleUniforms.end(),
              contents<float>(
                  decodeArena->get(lane, DecodeTensor::SamplingUniforms),
                  "sampling uniforms"));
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

  // Its request's selection, its thinking budget's cutoff and excluded token
  // among it (thinkingPolicy).
  static ops::SamplingPolicy samplingPolicy(const Request &entry) noexcept {
    ops::SamplingPolicy policy{entry.sampling.topK,
                               entry.sampling.temperature,
                               entry.sampling.topP,
                               entry.constraint == ConstraintMode::TokenMask,
                               (entry.flags & RequestIgnoreEndOfSequence) != 0 ||
                                   thinksStrictly(entry.thinking, entry.flags),
                               samplingPenalties(entry),
                               entry.sampling.minP};
    thinkingPolicy(policy, entry.thinking, entry.flags, entry.constraint, entry.tokens, entry.pendingToken);
    return policy;
  }

  ops::SamplingBuffers samplingBuffers(uint32_t lanes) const {
    auto d = [&](DecodeTensor tensor) {
      return decodeArena->batchSlice(tensor, lanes);
    };
    return {d(DecodeTensor::Logits),
            d(DecodeTensor::TargetPartialMasses),
            d(DecodeTensor::TargetVocabularyRows),
            d(DecodeTensor::SamplingUniforms),
            d(DecodeTensor::ConstraintMasks),
            d(DecodeTensor::OutputTokens),
            d(DecodeTensor::ArgmaxValues),
            d(DecodeTensor::ArgmaxIndices),
            d(DecodeTensor::InputTokens),
            d(DecodeTensor::TreeRows),
            d(DecodeTensor::TargetVocabularyRanges),
            d(DecodeTensor::TargetVocabularyArrivals),
            d(DecodeTensor::LaneLayout),
            d(DecodeTensor::VerifySources),
            d(DecodeTensor::Candidates),
            d(DecodeTensor::DraftTreeDraws),
            d(DecodeTensor::DraftTreeNext),
            d(DecodeTensor::CutoffTokens)};
  }

  // A completed cycle's lane's retained tokens, from its first row.
  const uint32_t *retainedTokens(const DecodeLaneResult &lane) const {
    return contents<uint32_t>(decodeArena->all(DecodeTensor::OutputTokens),
                              "target output tokens") +
           lane.rows.first;
  }

  // Batch lane `lane`'s rows of the last command that selected (a decode
  // step's, as its selector laid them out, or a first token's row), checked
  // against the decode arena's rows.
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

  // Rebuilds a penalized request's penalty words when it takes a state lane,
  // at activation and at resume, from the history the lane's prefill
  // consumes. No command reads the lane's words yet.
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

  // The one place a token the target selected becomes the pending anchor:
  // tokens are one step's selections in order, the new anchor last, each of
  // which the request's thinking takes (commitThinking). The command that
  // selected them has completed, and the next one that reads the lane's
  // words is encoded after this.
  void commitSelected(Request &entry, std::span<const uint32_t> tokens) {
    if (tokens.empty())
      throw std::logic_error("no selected token to commit");
    if (samplingPenalties(entry).active())
      ops::Sampling::countPenaltyTokens(penaltyWords(entry.stateLane), tokens);
    commitThinking(entry.thinking, entry.flags, entry.constraint, entry.tokens, entry.pendingToken, tokens);
    // The previous anchor and every selection before the new one are now
    // read (Request::tokens); its lookup index, which holds the previous
    // anchor, takes every selection.
    if (entry.pendingToken) entry.tokens.push_back(*entry.pendingToken);
    entry.tokens.insert(entry.tokens.end(), tokens.begin(), tokens.end() - 1);
    entry.pendingToken = tokens.back();
    entry.lookup.append(tokens);
  }

  // While the GPU runs a prompt chunk that ends at `end`, its request's
  // lookup index takes the request's tokens through it, those of a state it
  // restored before its first chunk included, and once the chunk ends the
  // prompt, the anchor a replayed request kept (Request::lookup). A chunk
  // run again, or another pass of it, adds nothing. A request no decode
  // cycle reads it of, one that scores or whose prompt selects its one
  // token, indexes no prompt: up to kLookupIndexTokenBytes a token, 23 MB at
  // 262K tokens.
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

  // A selection outside the vocabulary is the sampling kernels' sentinel for a
  // logit row with no selectable token, its admitted logits all NaN or -inf: a
  // numerical outcome of this request, which it reports as its lane failure
  // (ModelStepResult::failure) so the batch survives. The message counts the
  // row's non-finite logits, which the lane's completed command left in its
  // logits rows: the rows of `path`, a row mask from logits row `first`
  // (metal/abi/VerifyTree.h), whose k-th selected token k.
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

  // A lane of an initial selection, whose final prompt row is at its lane's
  // row of Hidden0: one that selects its first token, or a score lane, which
  // needs only the logits.
  struct InitialSelection final {
    Request *entry = nullptr;
    uint32_t lane = 0;
    bool select = false;
  };

  // A sampled lane draws its first token with the first uniform of a fresh
  // cycle.
  void uploadInitialUniform(Request &entry, uint32_t lane) const {
    entry.cycleUniforms.fill(0.0F);
    entry.cycleUniforms[0] = nextUniform(entry);
    uploadSamplingUniforms(entry, lane);
  }

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  // While capturing, a host step before the policy that copies the logits
  // the target's forward left in each of the command's `lanes` batch lanes:
  // its first token's row for a selection, its rows as the step's selector
  // laid them out for a verify.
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

  // One LM head over the batch's `width` lanes' rows, row `lane` each,
  // its tensors bound whole as a decode step's forward binds them, then one
  // selection of the first token of every selecting lane from its row's
  // logits, whose token initialToken() reads. The head computes, and nothing
  // reads, the rows of the lanes not listed; a lane that does not select
  // takes the argmax of its row. Sampled lanes' uniforms and constrained
  // lanes' masks are uploaded first.
  void encodeInitialSelections(CommandGraph &graph,
                               std::span<const InitialSelection> lanes,
                               uint32_t width) {
    targetModel->addHeadBatch(graph, decodeArena->lanesRows(TargetTensor::Hidden0, decodeArena->lanes()),
                             decodeArena->all(DecodeTensor::FinalHidden),
                             decodeArena->all(DecodeTensor::Logits), width,
                             decodeArena->linearScratch(), organPromptTokens);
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

  // The first token encodeInitialSelections() selected for a batch lane: a
  // selection writes a row's token at its row, the lane's.
  uint32_t initialToken(uint32_t lane) const {
    return *contents<uint32_t>(decodeArena->rows(DecodeTensor::OutputTokens, {lane, 1}), "initial tokens");
  }

  // Selects the first token of each constrained lane of the plan under the
  // mask it was given, from its final prompt row, in one command. The lanes
  // draft and verify from their next plan on.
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
      if (organPromptTokens)
        contents<uint32_t>(organPromptTokens, "organ prompt tokens")[lane] = entry.tokens[entry.promptTokens - 1];
      if (samplingEnabled(entry))
        uploadInitialUniform(entry, lane);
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
        // A failed selection leaves no anchor: the engine ends the request
        // before any output, and the other lanes go on.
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
    // It selects from rows the prompts left, through no layer.
    return std::make_unique<DeferredMetalTicket>(std::move(command), std::move(finish), WorkCount({}, nullptr));
  }

  // A sequence of `rows` rows after logicalPosition, staged in whole KV
  // blocks (kTileRows) per KV head, whose page table holds `pages`.
  ChunkedPrefillParams chunkParams(uint64_t logicalPosition, uint32_t rows, std::span<const uint32_t> pages) const {
    return ops::PagedAttention::chunkParams(logicalPosition, rows, (rows + kTileRows - 1) / kTileRows * kTileRows,
                                            static_cast<uint32_t>(pages.size()));
  }

  // A state a lane's prefill command captures
  // (ModelBatchItem::stateCaptures): the buffers it is written to, which the
  // command's items hold, its row among the lane's rows in its chunk, whether
  // it lies at the end of the lane's rows in the command, where the command
  // writes its codes alone and the completion copies the rest from the lane
  // (QwenStateStorage::copyBeside), and the lengths it is sealed with.
  struct PrefillStateCapture final {
    QwenStateReservation *reservation = nullptr;
    uint32_t row = 0;
    bool atEnd = false;
    QwenLogicalLengths lengths;
  };

  // A lane's rows in a chunk of a prefill command (PrefillChunk): `part`, the
  // rows of the lane's item the chunk runs, with the states they capture;
  // where they sit among the chunk's rows; the lane's tables; the draft
  // context rows they capture (from captureBegin on among the chunk's) and
  // their states.
  struct PrefillSequence final {
    Request *entry = nullptr;
    ModelBatchItem part;
    uint32_t lane = 0;
    uint32_t rowBegin = 0;
    uint32_t captureBegin = 0;
    ChunkedPrefillParams chunk;
    LaneTables tables;
    DispatchDraftCapturePlan captures;
    std::vector<PrefillStateCapture> stateCaptures;
  };

  // A chunk of a prefill command: at most kPrefillRows rows, its lanes' in
  // lane order, which a command of them alone would run. A command of more
  // rows runs its chunks as a prefill group (QwenTarget::addPrefill), each
  // in its own slot of the prefill arena.
  struct PrefillChunk final {
    std::vector<PrefillSequence> sequences;
    uint32_t rows = 0;
    uint32_t capturedRows = 0;
  };

  // Rows [begin, begin + rows) of a prefill's output rows (addPrefill), rows
  // of the residual stream's element.
  MetalBuffer prefillOutputRows(const MetalBuffer &tensor, uint32_t begin, uint32_t rows) const {
    const uint64_t row = streamRowBytes();
    return backend.view(tensor, begin * row, rows * row);
  }

  // The states a lane's command captures, ascending in (logicalPosition,
  // logicalPosition + tokenCount]. Each one's lengths fold the command's
  // draft captures below it into the lane's, as a command ending there would
  // commit them, and must be a cached state's: page-aligned with the whole
  // draft window, which a plan that does not give one fails here, before
  // anything is submitted.
  std::vector<PrefillStateCapture>
  stateCaptures(const ModelBatchItem &item, const DispatchDraftCapturePlan &draftCaptures,
                const QwenLogicalLengths &lengths) const {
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
                        capture.tokens == end, captured});
      previous = capture.tokens;
    }
    return result;
  }

  // The states a lane's committed command captured, in order: the command
  // wrote each one's codes, and the convolution rows and auxiliary state of
  // those inside its rows; one at the command's end takes them and the
  // window from the lane's new cell. Each holds its straddled image rows
  // before the command releases the rows of the images it finished.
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

  // The lane of a prefill command's item, as the command reads it: resident,
  // the item inside its prompt, and the lane's state exactly at the item's
  // start in its current cell, which a decode step leaves without the rows
  // it retained. A cold start clears the lane first.
  Request &prefillLane(const ModelBatchItem &item) {
    Request &entry = request(item.requestId);
    if (item.logicalPosition > entry.promptTokens || item.tokenCount > entry.promptTokens - item.logicalPosition ||
        !entry.resident)
      throw std::invalid_argument("invalid Qwen prefill item");
    const QwenLaneMetadata &metadata = states.metadata(entry.stateLane);
    if (metadata.requestId != entry.id || metadata.lengths.targetTokens != item.logicalPosition)
      throw std::logic_error("prefill state length is not exact");
    if (metadata.pendingPath) throw std::logic_error("prefill lane has decoded rows pending");
    // The item's tokens are the request's history from its start, which the
    // target may read (QwenTargetPrefillSequence::tokens).
    if (entry.tokens.size() < entry.promptTokens ||
        !std::ranges::equal(item.inputTokens, std::span(entry.tokens).subspan(item.logicalPosition, item.tokenCount)))
      throw std::logic_error("prefill tokens are not the request's history");
    if (item.logicalPosition == 0) states.clearForColdStart(entry.stateLane);
    return entry;
  }

  // An item's rows of the prefill arena's inputs from row `row` (of chunk
  // `chunk`'s rows, in a prefill group): its tokens and their RoPE positions.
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

  // A request as the target reads it beyond a step's rows: its tokens, a
  // prefill's its prompt, and their RoPE positions.
  QwenTargetRequest targetRequest(const Request &entry) const {
    return {entry.tokens, [this, &entry](uint64_t logical) { return ropePosition(entry, logical); }};
  }

  // The states a sequence of `rows` rows captures inside them, in their
  // reservations' cells; one at its end takes the codes of the state the
  // sequence writes (QwenTargetPrefillSequence::endCodes).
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

  // The chunks of a prefill command, in order: its items' rows fill them
  // from the first with room on, so that a lane's rows past a chunk's
  // continue in the next, up to the arena's chunks (a prefill group's). A
  // lane's part of a chunk captures the draft context rows and states inside
  // it as a command of the lane's rows before it would, with the lengths
  // that command's commit leaves; a state at the end of the lane's rows in
  // the command is `atEnd`. Each chunk's rows go into its slot of the arena:
  // their tokens and RoPE positions, and the draft positions of the rows the
  // DFlash2 draft captures.
  std::vector<PrefillChunk> preparePrefill(std::span<const ModelBatchItem> items, std::span<Request *> entries,
                                           bool begins) {
    std::vector<PrefillChunk> chunks(1);
    // A chunk holds kPrefillRows rows, and ends after the whole attention
    // tiles of a lane's rows that run past it (model::chunkPartRows, as
    // commandViolation counts them). A command the Neural Engine's split
    // takes ends its first at its first step's rows, which its pipelined
    // steps run (ops::AneFfn::firstStepRows), wherever they cut a lane: the
    // split's share of the FFN follows the command's rows too.
    uint32_t rows = 0;
    for (const ModelBatchItem &item : items) rows += item.tokenCount;
    const uint32_t firstRows = aneFfn ? aneFfn->firstStepRows(rows) : kPrefillRows;
    // The rows the last chunk has left.
    uint32_t room = firstRows;
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const ModelBatchItem &item = items[lane];
      Request &entry = prefillLane(item);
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
        sequence.stateCaptures = stateCaptures(part, sequence.captures, lengths);
        for (PrefillStateCapture &capture : sequence.stateCaptures) capture.atEnd = capture.lengths.targetTokens == end;
        chunk.rows += part.tokenCount;
        chunk.capturedRows += captureRows(sequence.captures);
        offset += part.tokenCount;
        // A next part starts from the lengths a commit of this part's rows
        // would leave; the completion folds the last part's (prefillAsync).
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
      // Each sequence's rows of the chunk, which its attention layers read.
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

  // Computes a restored lane's draft rings from its context window.
  void addDraftRebuild(CommandGraph &graph, uint32_t lane,
                       const Request::DraftRebuild &rebuild) const {
    // A family loaded without a draft has no rings to compute.
    if (geometry.draft.absent())
      return;
    auto p = [&](PrefillTensor tensor) { return prefillArena->get(tensor, 0); };
    ops::RoPE::addDraftRangeTables(graph, p(PrefillTensor::DraftInverseFrequencies),
                                   p(PrefillTensor::DraftRopeCos), p(PrefillTensor::DraftRopeSin),
                                   rebuild.rows, rebuild.begin, kPrefillRows);
    draftModel.addContextRebuild(graph, draftPrefillBuffers(*prefillArena, 0), states.window(lane),
                                 states.draft(lane), rebuild.rows, rebuild.begin);
  }

  // Creates the pipelines of a draft rebuild of `rows` on `lane` without
  // running it (Runtime::warmupPrefill).
  void prepareDraftRebuild(uint32_t lane, uint32_t rows) const {
    if (geometry.draft.absent())
      return;
    // Never run: its ops add their plans' alternates too.
    CommandGraph graph;
    graph.prepareAlternates();
    addDraftRebuild(graph, lane, {0, rows});
    backend.preparePipelines(graph.dispatches());
  }

  // Creates the pipelines only a state captured inside a prefill chunk runs,
  // and the codec's every capture and restore runs, on `lane`, without
  // running them (Runtime::warmupPrefill).
  void prepareInsideCapture(uint32_t lane) const {
    CommandGraph graph;
    targetModel->addInsideCapture(graph, states.current(lane).auxiliary, states.next(lane).auxiliary);
    states.addCodecPreparation(graph, lane);
    if (!graph.dispatches().empty()) backend.preparePipelines(graph.dispatches());
  }

  // Creates the pipelines of a prompt chunk of `rows` rows of `entry` after
  // the longest history the target serves before them, without running it
  // (Runtime::warmupPrefill), its FFN on the GPU, as every chunk's once the
  // Neural Engine's split stopped. The chunk's inputs are written for that
  // history; the next prompt writes its own.
  void prepareLongestPrefill(const Request &entry, uint32_t rows) {
    const uint32_t context = geometry.target.contextTokens(), history = context - rows;
    const std::vector<uint32_t> tokens(context);
    const std::vector<uint32_t> pages((context + kv::kPageTokens - 1) / kv::kPageTokens);
    const LaneTables tables = laneTables(entry.stateLane);
    const GdnParityBuffers &in = states.current(entry.stateLane), &out = states.next(entry.stateLane);
    QwenTargetRequest request = targetRequest(entry);
    request.tokens = tokens;
    const QwenTargetPrefillSequence sequence{.rows = rows,
                                             .tokens = std::span(tokens).subspan(history),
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
    // Never run: its ops add their plans' alternates too.
    CommandGraph graph;
    graph.prepareAlternates();
    SpilledKvReads reads;
    static_cast<void>(targetModel->addPrefill(graph, std::span(&chunk, 1), kvPages, reads,
                                              {0, geometry.target.layers}, nullptr));
    backend.preparePipelines(graph.dispatches());
  }

  // Creates the pipelines of the decode steps of `entries` of every class
  // and lane cap, each lane after the longest history the target serves
  // before a lane's most rows, without running them
  // (Runtime::warmupDecodeBatch). The lanes' inputs are prepared for that
  // history; the next decode prepares its own.
  void prepareLongestVerify(std::span<Request *const> entries) {
    const uint32_t history = geometry.target.contextTokens() - kDecodeRows;
    const std::vector<uint32_t> tokens(history);
    const std::vector<uint32_t> pages((history + kDecodeRows + kv::kPageTokens - 1) / kv::kPageTokens);
    std::vector<ModelBatchItem> items(entries.size());
    for (uint32_t lane = 0; lane < entries.size(); ++lane) {
      QwenTargetRequest request = targetRequest(*entries[lane]);
      request.tokens = tokens;
      targetModel->prepareVerifyLane(lane, history, request, {});
      items[lane] = {.requestId = entries[lane]->id, .logicalPosition = history, .pageTable = pages};
    }
    for (const ops::StepRows &step : preparedSteps(static_cast<uint32_t>(entries.size()))) {
      SpilledKvReads reads;
      // Never run: its ops add their plans' alternates too.
      CommandGraph graph;
      graph.prepareAlternates();
      encodeTargetDecodeForward(graph, entries, items, step, reads);
      backend.preparePipelines(graph.dispatches());
    }
  }

  // The steps of `lanes` lanes whose kernels the start creates: a step of
  // each class's last rows (ops::ExecutionPlans::decodeRowClasses, and a
  // draft's block a lane) up to mostStepRows at each lane cap that holds
  // them, every kernel a step of any rows and cap within mostStepRows runs,
  // so that no cycle --verify-rows auto chooses creates one while serving.
  [[nodiscard]] std::vector<ops::StepRows> preparedSteps(uint32_t lanes) const {
    const uint32_t most = std::min(mostStepRows, lanes * kDecodeRows);
    std::vector<ops::StepRows> steps;
    for (uint32_t rows = lanes; rows <= most; ++rows)
      if (rows == most || rows == lanes * kDraftRows || std::ranges::binary_search(stepClasses, rows + 1))
        for (const uint32_t cap : {kDraftRows, kDecodeRows})
          if (rows <= lanes * cap)
            steps.push_back({lanes, rows, cap});
    return steps;
  }

  // Creates the pipelines of every decode cycle of `entries`' lanes, the
  // draft's part and the target's, at each of preparedSteps(lanes) after
  // `items`' history, ready to decode, without running one: the steps a
  // warmup's one cycle does not run, whose kernels a step's rows and lane cap
  // pick, which would else be created while serving. The lanes' inputs are
  // written for them; the next decode writes its own.
  void prepareDecodeSteps(std::span<Request *const> entries, std::span<const ModelBatchItem> items) {
    // It writes the lanes' inputs, which a tail may read.
    dropDraftAhead();
    const auto width = static_cast<uint32_t>(entries.size());
    std::array<uint64_t, kLaneCount> positions{};
    std::array<uint32_t, kLaneCount> depths{}, retained{};
    std::vector<LaneProposals> proposals(width);
    for (uint32_t lane = 0; lane < width; ++lane) {
      Request &entry = *entries[lane];
      prepareDecodeLane(entry, items[lane], lane, {}, DraftLayers::Run);
      depths[lane] = kDecodeRows - 1;
      proposals[lane] = proposeChain(entry, items[lane], lane, samplingPolicy(entry), depths[lane]);
      positions[lane] = items[lane].logicalPosition;
    }
    if (!noDraft) {
      CommandGraph tail;
      tail.prepareAlternates();
      encodeDraftAhead(tail, entries, std::span(positions).first(width));
      backend.preparePipelines(tail.dispatches());
    }
    for (const ops::StepRows &step : preparedSteps(width)) {
      // Never run: their ops add their plans' alternates too.
      CommandGraph draft, target;
      draft.prepareAlternates();
      target.prepareAlternates();
      // A family loaded without a draft runs plain steps only, whose rows
      // the host lays out: there is no draft part to prepare.
      if (!noDraft) {
      encodeDraftBatchGraph(draft, entries, std::span(positions).first(width), std::span(depths).first(width),
                            proposals, step, 0.0F, DraftLayers::Run);
      backend.preparePipelines(draft.dispatches());
      }
      for (uint32_t lane = 0; lane < width; ++lane)
        retained[lane] = std::min({entries[lane]->maxNewTokens - entries[lane]->generatedTokens, step.laneCap,
                                   step.rows - (width - 1)});
      SpilledKvReads reads;
      encodeBatchVerifyInput(target, step, anchorPositions(entries, items));
      encodeBatchEmbedding(target, DecodeTensor::InputTokens, decodeArena->lanesRows(TargetTensor::Hidden0, width),
                           width, step.rows);
      encodeTargetDecodeForward(target, entries, items, step, reads);
      encodeVerifyCommit(target, entries, items, std::span(retained).first(width), step);
      backend.preparePipelines(target.dispatches());
    }
  }

  // Creates the pipelines of every decode cycle of `width` lanes after
  // `item`'s history and after the longest (prepareLongestVerify) without
  // running one and without the lanes' own state: every lane is `entry`
  // (Runtime::prepareDecodeBatch), whose cells and their tapes each lane
  // binds, as only a graph that never runs may.
  void prepareDecodeWidth(Request &entry, const ModelBatchItem &item, uint32_t width) {
    const std::vector<Request *> entries(width, &entry);
    const std::vector<ModelBatchItem> items(width, item);
    prepareDecodeSteps(entries, items);
    prepareLongestVerify(entries);
  }

  // Creates the pipelines of a decode cycle's state capture
  // (encodeDecodeCaptures) on decode lane `lane` and state lane `stateLane`,
  // without running them (Runtime::warmupDecodeBatch): the fold of the
  // verify's tape into the captured state and the commit of its context rows
  // to the state's window, which only a cycle whose retained rows reach the
  // page a reply's state is kept at runs.
  void prepareCapturePipelines(uint32_t lane, uint32_t stateLane) const {
    if (!capturesInDecode())
      return;
    CommandGraph graph;
    encodeCapture(graph, lane, stateLane, states.current(stateLane), states.window(stateLane), 1, 0,
                  {1, kDraftRows, ops::verifyLaneCap(kDraftRows, 1)});
    // A state of lengths alone (Gemma 4's) is captured by no kernel.
    if (!graph.dispatches().empty())
      backend.preparePipelines(graph.dispatches());
  }

  // The draft's context of chunk `index` of a command's chunks: the rows its
  // parts capture go into their lanes' rings and windows. A state captured
  // inside the command takes into its window the rows its lane's parts
  // capture below its boundary, in whichever chunk they are, over the lane's
  // older rows its window held (prefillAsync); the lane's window then goes
  // on to rows that overwrite them. A state at the end of the lane's rows
  // takes the lane's window.
  void addDraftContext(CommandGraph &graph, std::span<const PrefillChunk> chunks, uint32_t index) {
    const PrefillChunk &chunk = chunks[index];
    // A model without a draft keeps its capture metadata but has no rings.
    if (!chunk.capturedRows || noDraft) return;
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
    draftModel.addContextPrefill(graph, draftPrefillBuffers(*prefillArena, index), chunk.capturedRows, spans,
                                 windowCaptures);
  }

  // What a prefill command leaves its completion of a lane: its draft
  // captures, the states it captures, and the last row of the target's final
  // hidden it computed, which no later work in the command writes.
  struct PrefillOutput final {
    std::vector<DispatchDraftCaptureSpan> captures;
    std::vector<PrefillStateCapture> stateCaptures;
    MetalBuffer lastRow;
  };

  // Whether every value of a row of the residual stream's element is
  // finite: a bf16's bits are the top 16 of an fp32's.
  bool finiteRow(const MetalBuffer &row) const {
    const uint16_t *bits = contents<uint16_t>(row, "final prefill row");
    const uint64_t words = row.sizeBytes() / sizeof(uint16_t),
                   step = ops::elementBytes(geometry.target.residualElement()) / sizeof(uint16_t);
    for (uint64_t top = step - 1; top < words; top += step)
      if ((bits[top] & 0x7F80) == 0x7F80) return false;
    return true;
  }

  // A lane whose command finishes its prompt copies the prompt's row of the
  // final hidden, `lastRow`, to its lane's row of Hidden0.
  // A constrained lane's completion captures that row into finalTargetHidden
  // (captureFinalHidden), which holds it until the first mask. The others
  // share one head: a score lane reads raw logits at the final prompt
  // position, and a policy lane selects its first token; their selection is
  // returned.
  std::optional<InitialSelection> finishPrompt(CommandGraph &graph, Request &entry, const ModelBatchItem &item,
                                               const MetalBuffer &lastRow, uint32_t lane) {
    if (entry.replayingGeneration || item.logicalPosition + item.tokenCount != entry.promptTokens)
      return std::nullopt;
    const uint32_t hidden = geometry.target.hiddenSize;
    const ops::FloatOutput element = geometry.target.residualElement();
    ops::RowCopy::add(graph, lastRow, {0, hidden, 0, element}, decodeArena->rows(TargetTensor::Hidden0, {lane, 1}),
                      {0, hidden, 0, element}, 1, hidden);
    if (entry.constraint != ConstraintMode::None) return std::nullopt;
    const bool scoring = !entry.scoreTokens.empty();
    if (!scoring && samplingEnabled(entry)) uploadInitialUniform(entry, lane);
    return InitialSelection{&entry, lane, !scoring};
  }

  // Starts encoding a prefill command that the Neural Engine shares, and
  // submits it with its evaluations.
  void beginSplits(std::span<const ModelBatchItem> items) {
    if (aneFfn) {
      uint32_t rows = 0;
      for (const ModelBatchItem &item : items) rows += item.tokenCount;
      aneFfn->begin(aneFfn->steps(rows));
    }
    if (ops::AneAttention *attention = targetModel->aneAttention()) attention->begin();
  }
  metal::CommandTicket submitSplits(const CommandGraph &graph, metal::CommandCompletion completion) {
    metal::CommandTicket ticket = aneFfn ? aneFfn->commit(graph, std::move(completion))
                                         : backend.submitCommandAsync(graph.command(), std::move(completion));
    if (ops::AneAttention *attention = targetModel->aneAttention()) attention->commit();
    return ticket;
  }

  // A prefill command (preparePrefill), or the pass of it that runs
  // `layers` (BatchPlan::passes): with the first layer, a restored lane's
  // draft rings (DFlash2) first and each chunk's RoPE tables, embedding and
  // image rows in its own tensors, the images it begins encoded in
  // `encodes`; the target's layers over the chunks
  // (QwenTarget::addPrefill), which read spilled history through `reads`;
  // with the last layer, the draft's context of each chunk's captured rows,
  // the first token of each lane whose rows end its prompt, and each lane's
  // last row of the final hidden, which a pass before has none of. A
  // lane's GDN and auxiliary state pass from its current cell through its
  // parts to its next cell, which its last part writes; another part writes
  // the next cell or the arena's scratch cell, whichever the part after it
  // does not write, but for a part that ends at a state it captures, which
  // writes the state's convolution rows and auxiliary state into the
  // state's cached cell, where the part after reads them. So no part writes
  // the cell it reads, and none the lane's current cell; with one scratch
  // cell, at most one lane's rows run past a chunk
  // (CommandLimits::lanesPastChunk). Each part that ends at a state it
  // captures writes the codes of its recurrent state too.
  std::vector<PrefillOutput> encodePrefillGraph(CommandGraph &graph, CommandGraph &encodes,
                                                std::span<const ModelBatchItem> items, std::span<Request *> entries,
                                                SpilledKvReads &reads, QwenPrefillLayers layers) {
    const bool begins = !layers.first, ends = layers.end == geometry.target.layers;
    const std::vector<PrefillChunk> chunks = preparePrefill(items, entries, begins);
    const uint32_t lanes = static_cast<uint32_t>(items.size());
    // Each lane's parts, (chunk, sequence) in order.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> parts(lanes);
    for (uint32_t c = 0; c < chunks.size(); ++c)
      for (uint32_t s = 0; s < chunks[c].sequences.size(); ++s) parts[chunks[c].sequences[s].lane].push_back({c, s});
    std::vector<std::vector<const GdnParityBuffers *>> written(chunks.size());
    for (uint32_t c = 0; c < chunks.size(); ++c) written[c].resize(chunks[c].sequences.size());
    // The cells of the parts that end at a state they capture: the state's
    // convolution rows and auxiliary state, and the recurrent state of the
    // cell they write.
    std::deque<GdnParityBuffers> boundaryCells;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const GdnParityBuffers *const next = &states.next(entries[lane]->stateLane);
      // The cell the part after this one writes; none after the last part,
      // whose end is the lane's rows' (a state there is `atEnd`).
      const GdnParityBuffers *after = nullptr;
      for (size_t index = parts[lane].size(); index-- > 0;) {
        const auto [c, s] = parts[lane][index];
        const PrefillSequence &sequence = chunks[c].sequences[s];
        const PrefillStateCapture *boundary = nullptr;
        for (const PrefillStateCapture &capture : sequence.stateCaptures)
          if (!capture.atEnd && capture.row == sequence.part.tokenCount) boundary = &capture;
        const GdnParityBuffers *cell = after == next ? prefillArena->groupCell() : next;
        if (!cell) throw std::logic_error("a prefill group has no scratch cell");
        written[c][s] = after = cell;
        if (boundary) {
          const GdnParityBuffers &cached = boundary->reservation->buffers().gdn->buffers();
          GdnParityBuffers &out = boundaryCells.emplace_back(*cell);
          out.convolutionLayers = cached.convolutionLayers;
          out.auxiliary = cached.auxiliary;
          written[c][s] = &out;
        }
      }
    }

    // A restored lane's rings first: they pass through the context buffers
    // and the draft RoPE tables before the command's rows do. Once the window
    // is full, the rows' window store and ring writes reuse the slots of the
    // oldest restored positions, so the rebuild comes before them too.
    for (uint32_t lane = 0; begins && !noDraft && lane < lanes; ++lane)
      if (const auto &rebuild = entries[lane]->draftRebuild)
        addDraftRebuild(graph, entries[lane]->stateLane, *rebuild);

    std::array<const GdnParityBuffers *, kLaneCount> from{};
    for (uint32_t lane = 0; lane < lanes; ++lane) from[lane] = &states.current(entries[lane]->stateLane);
    std::vector<std::vector<QwenTargetPrefillSequence>> sequences(chunks.size());
    // Each part's states inside its rows, in their reservations' cells.
    std::vector<std::vector<QwenTargetStateCapture>> inside;
    inside.reserve(uint64_t{chunks.size()} * lanes);
    // Each part's rows of images, which a pass that begins the layers writes.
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
                      p(PrefillTensor::DraftRopeCos), p(PrefillTensor::DraftRopeSin), model.buffers.fullRopeCos,
                      model.buffers.fullRopeSin);
        targetModel->addEmbedding(graph, p(PrefillTensor::InputTokens), model.buffers.hidden[0], chunk.rows);
      }
      for (uint32_t s = 0; s < chunk.sequences.size(); ++s) {
        const PrefillSequence &sequence = chunk.sequences[s];
        const ModelBatchItem &part = sequence.part;
        std::vector<QwenTargetImageRows> &imageRows = imageRuns.emplace_back();
        if (begins)
          imageRows = addImageRows(graph, encodes, *sequence.entry, part, model.buffers.hidden[0], sequence.rowBegin);
        const GdnParityBuffers &in = *from[sequence.lane], &out = *written[c][s];
        from[sequence.lane] = &out;
        QwenTargetPrefillSequence &destination = sequences[c].emplace_back();
        destination.lane = sequence.lane;
        destination.rowBegin = sequence.rowBegin;
        destination.rows = part.tokenCount;
        destination.tokens = part.inputTokens;
        destination.request = targetRequest(*sequence.entry);
        destination.chunk = sequence.chunk;
        destination.pageTables = sequence.tables.pages;
        destination.indexTable = sequence.tables.index;
        destination.convolutionIn = in.convolutionLayers;
        destination.convolutionOut = out.convolutionLayers;
        destination.recurrentIn = in.recurrentLayers;
        destination.recurrentOut = out.recurrentLayers;
        destination.auxiliaryIn = in.auxiliary;
        destination.auxiliaryOut = out.auxiliary;
        destination.imageRows = imageRows;
        destination.everyRow = sequence.entry->mtpDump != nullptr;
        // A state at the part's end takes the codes of the state the part
        // writes, and the convolution rows and auxiliary state of the cell
        // it writes them to (above, or sealStates).
        destination.stateCaptures = inside.emplace_back(insideStateCaptures(sequence.stateCaptures, part.tokenCount));
        for (const PrefillStateCapture &capture : sequence.stateCaptures)
          if (capture.row == part.tokenCount)
            destination.endCodes = capture.reservation->buffers().gdn->buffers().recurrentLayers;
        // The rows the draft's context reads.
        destination.captureCount = static_cast<uint32_t>(sequence.captures.size());
        for (uint32_t index = 0; index < sequence.captures.size(); ++index) {
          const DispatchDraftCaptureSpan &capture = sequence.captures[index];
          destination.captures[index] = {
              sequence.rowBegin + static_cast<uint32_t>(capture.absoluteBegin - part.logicalPosition),
              sequence.captureBegin + capture.compactDestinationRow, capture.absoluteEnd - capture.absoluteBegin};
        }
      }
      model.sequences = sequences[c];
    }
    const std::vector<MetalBuffer> finalHidden =
        targetModel->addPrefill(graph, modelChunks, kvPages, reads, layers, aneFfn);
    for (uint32_t c = 0; ends && c < chunks.size(); ++c) addDraftContext(graph, chunks, c);
    if (ends)
      encodeMtpDumps(graph, chunks, finalHidden);

    std::vector<PrefillOutput> outputs(lanes);
    std::array<InitialSelection, kLaneCount> selections{};
    uint32_t selectionCount = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      // The lane's last part ends its rows, as a command of the part's rows
      // would.
      if (ends) {
        const auto [c, s] = parts[lane].back();
        const PrefillSequence &last = chunks[c].sequences[s];
        const MetalBuffer lastRow =
            prefillOutputRows(finalHidden[c], last.rowBegin + last.part.tokenCount - 1, 1);
        // Its last row's input token (uint32: two bf16 values), which a token-gated organ reads at the first
        // selection.
        if (organPromptTokens)
          ops::RowCopy::add(graph, prefillArena->get(PrefillTensor::InputTokens, c),
                            {last.rowBegin + last.part.tokenCount - 1, 2, 0}, organPromptTokens, {lane, 2, 0}, 1, 2);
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

  // Writes a lane's inputs that the CPU makes: the anchor at row 0 of the
  // lane's draft input rows (whose other rows the draft's block fills with
  // mask tokens), the draft's RoPE positions of its rows, and the target's
  // own inputs of its verify rows (QwenTarget::prepareVerifyLane), given
  // `path`, the tokens of its verify path the CPU knows (its anchor first; a
  // warmup's none). The verify's tokens, the anchor's among them, and its
  // RoPE rows follow the layout the cycle's selector writes
  // (encodeBatchVerifyInput).
  void prepareDecodeLane(Request &entry, const ModelBatchItem &item,
                         uint32_t lane, std::span<const uint32_t> path, DraftLayers layers) {
    if (!entry.resident || !entry.promptComplete || !entry.pendingToken) {
      throw std::logic_error("decode request is not ready");
    }
    const QwenLaneMetadata &metadata = states.metadata(entry.stateLane);
    if (metadata.lengths.targetTokens != item.logicalPosition ||
        !metadata.lengths.hasCompleteDraftWindow(kDraftCacheStride)) {
      throw std::logic_error("decode state length is not exact");
    }
    // The target reads the history before the pending token from the
    // request (QwenTargetRequest), which commitSelected keeps beside the
    // engine's.
    if (entry.tokens.size() != item.logicalPosition)
      throw std::logic_error("decode token history is not exact");
    static_cast<void>(synchronizedTables(entry, item));
    targetModel->prepareVerifyLane(lane, item.logicalPosition, targetRequest(entry), path);
    // A cycle whose draft layers ran ahead (Runtime::decodeAsync) has its
    // draft's inputs from that tail, which may still read them.
    if (layers == DraftLayers::RanAhead)
      return;
    auto *draftInput = contents<uint32_t>(
        decodeArena->get(lane, DecodeTensor::DraftInputTokens),
        "draft input tokens");
    draftInput[0] = *entry.pendingToken;
    std::fill(draftInput + 1, draftInput + kDraftRows,
              geometry.target.maskToken);

    // The draft's RoPE rows are its verify block's positions, kDecodeRows a
    // lane, the draft's rows the first: the draft is a text model over
    // logical positions.
    auto *draftPositions =
        contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftPositions),
                           "decode draft RoPE positions");
    for (uint32_t row = 0; row < kDecodeRows; ++row)
      draftPositions[row] = static_cast<uint32_t>(item.logicalPosition + row);
  }

  // Each lane's anchor's RoPE position, from which the target rotates its
  // verify rows by their depths in its tree (encodeBatchVerifyInput): its
  // pending token's, a text row after any image, whose three axes are one.
  std::array<uint32_t, kLaneCount> anchorPositions(std::span<Request *const> entries,
                                                  std::span<const ModelBatchItem> items) const {
    std::array<uint32_t, kLaneCount> anchors{};
    for (size_t lane = 0; lane < entries.size(); ++lane)
      anchors[lane] = ropePosition(*entries[lane], items[lane].logicalPosition)[0];
    return anchors;
  }

  // A target that folds its state at a boundary inside a verify's retained
  // rows (QwenTarget::foldsState) captures it there.
  bool capturesInDecode() const noexcept { return targetModel->foldsState(); }

  // The state a decode item captures, at most one: at the page boundary
  // past the lane's position that a verify block's rows may reach within the
  // lane's output limit. The engine reserves it without knowing the rows the
  // cycle gives the lane, which the runtime chooses for the cycle, so a
  // boundary past the rows the cycle may retain is one its acceptance falls
  // short of: the cycle neither folds nor seals it, and the engine reserves
  // it again for the next. Its window starts as a copy of the lane's as the
  // cycle finds it, whose older rows the capture's own overwrite
  // (encodeDecodeCaptures), and its lengths are those of the lane's with the
  // rows before the boundary, a cached state's.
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

  // The request of a batch's lane `lane`.
  static Request &laneEntry(std::span<Request *const> entries, uint32_t lane) {
    Request *entry = entries[lane];
    if (!entry)
      throw std::invalid_argument("empty decode batch lane");
    return *entry;
  }

  // Each draft layer's table of the key and value rings of `entries`' lanes
  // (DFlashDecodeBuffers::rings).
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

  // The cycle's step (`step`): each lane's tree of the draft's proposals and
  // its host chain (`proposals`), no deeper than depths[lane], and the rows
  // of the trees it verifies, the best by the acceptance model's estimates
  // that the step holds, none past an anchor estimated below `floor`.
  // A plain step's rows, which the host lays out in place of the draft's
  // selector (a model loaded without a draft, or RuntimeInstrumentation::
  // skipDraft), and how many they are: each lane's rows after the lane
  // before it's, a chain from its anchor laid out as draft_verify_rows lays
  // out a chain of the lane's tree (row d at depth d, its parent row d - 1,
  // the rows before it its path); and the lane's tree of as many rows with no
  // draw, which the verify's sampling and the lookup rates read
  // (finalizeDecode). A model loaded without a draft gives the step's rows
  // past the anchors to the lanes' host chains (`proposals`, proposeChain),
  // best chance first as the step's choice counted them (StepCosts::choose:
  // among equal chances the lane holding the fewest rows, then the earlier),
  // no token deeper than depths[lane] or estimated below `floor`: row d of a
  // lane holds its chain's token d - 1, which acceptance retains only where
  // it is the selection of the row before it, so the cycle's tokens are
  // those of cycles of the anchors alone; a proposal head's chain rows the
  // cycle's draft part writes on the GPU (encodeHeadChains), and their
  // tokens in the lane's tree are not its chain's. A forced step's rows left
  // over go to the lanes in order, up to its cap each, and hold the lane's
  // anchor, as every row does under skipDraft: rows to run, whatever they
  // propose.
  uint32_t layOutPlainRows(std::span<Request *const> entries, std::span<const LaneProposals> proposals,
                           std::span<const uint32_t> depths, const ops::StepRows &step, float floor) {
    const auto width = static_cast<uint32_t>(entries.size());
    std::array<uint32_t, kLaneCount> chains{}, rows{};
    uint32_t left = step.rows - width;
    const auto next = [&](uint32_t lane) { return proposals[lane].chances[chains[lane]]; };
    while (noDraft && left) {
      std::optional<uint32_t> taker;
      for (uint32_t lane = 0; lane < width; ++lane)
        if (chains[lane] < std::min({proposals[lane].chain, depths[lane], step.laneCap - 1}) && next(lane) >= floor &&
            (!taker || next(lane) > next(*taker) || (next(lane) == next(*taker) && chains[lane] < chains[*taker])))
          taker = lane;
      if (!taker)
        break;
      ++chains[*taker];
      --left;
    }
    for (uint32_t lane = 0; lane < width; ++lane) {
      const uint32_t more = forcedStep ? std::min(step.laneCap - 1 - chains[lane], left) : 0;
      rows[lane] = 1 + chains[lane] + more;
      left -= more;
    }
    auto *tokens = contents<uint32_t>(decodeArena->batchSlice(DecodeTensor::InputTokens, width), "verify input tokens");
    auto *tree = contents<SplashTreeRow>(decodeArena->batchSlice(DecodeTensor::TreeRows, width), "verify tree rows");
    auto *sources = contents<uint32_t>(decodeArena->batchSlice(DecodeTensor::VerifySources, width), "verify sources");
    uint32_t first = 0;
    for (uint32_t lane = 0; lane < width; ++lane) {
      const uint32_t *chain = contents<uint32_t>(decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens");
      auto *laneTokens = contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeTokens), "draft tree tokens");
      auto *laneTree = contents<ops::TreeRow>(decodeArena->get(lane, DecodeTensor::DraftTrees), "draft trees");
      for (uint32_t depth = 0; depth < rows[lane]; ++depth) {
        tokens[first + depth] = laneTokens[depth] =
            depth && depth <= chains[lane] ? chain[depth - 1] : *laneEntry(entries, lane).pendingToken;
        tree[first + depth] = laneTree[depth] = {(2u << depth) - 1u,
                                                 static_cast<uint16_t>(depth ? depth - 1 : SPLASH_TREE_ROOT),
                                                 static_cast<uint16_t>(depth)};
        sources[first + depth] = depth;
      }
      *contents<ops::LaneRows>(decodeArena->get(lane, DecodeTensor::LaneLayout), "lane rows") = {first, rows[lane]};
      *contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeSizes), "draft tree size") = rows[lane];
      std::fill_n(contents<uint8_t>(decodeArena->get(lane, DecodeTensor::DraftTreeDraws), "draft tree draws"),
                  rows[lane] * SPLASH_TREE_CHILDREN, uint8_t{0xff});
      first += rows[lane];
    }
    return first;
  }

  // The draft step's buffers of `lanes` lanes: the decode arena's batch slices
  // of that many, of the draft's row tensors those of its storage
  // (draftStepLanes, decodeTensorArenaLanes), and the lanes' rings.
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

  // The draft's positions serve both its layers and the target's commit
  // to the draft ring, even on a step without neural proposals.
  void encodeDraftPositions(CommandGraph &graph, uint32_t lanes) const {
    addRopeTables(graph, {}, 0, decodeArena->batchSlice(DecodeTensor::DraftPositions, lanes), lanes * kDecodeRows, {},
                  {}, decodeArena->batchSlice(DecodeTensor::DraftRopeCos, lanes),
                  decodeArena->batchSlice(DecodeTensor::DraftRopeSin, lanes));
  }

  // The draft's inputs of `lanes` lanes from the rows the host
  // (prepareDecodeLane) or a tail (ops::DraftAttention::addAhead) wrote: the
  // RoPE tables of its positions, the draft's rows alone (the target's follow
  // the layout the cycle's selector writes: encodeBatchVerifyInput), the
  // embedding of its input tokens and the mask rows its block fills.
  void encodeDraftInputs(CommandGraph &graph, uint32_t lanes) const {
    encodeDraftPositions(graph, lanes);
    targetModel->addDraftEmbedding(graph, decodeArena->batchSlice(DecodeTensor::DraftInputTokens, lanes),
                                   decodeArena->batchSlice(DecodeTensor::DraftHidden0, lanes), lanes * kDraftRows);
    draftModel.addMaskRows(graph, decodeArena->batchSlice(DecodeTensor::DraftHidden0, lanes), lanes);
  }

  // A forced chain grows no draft children. Its scores and caps are one,
  // its rows have no draft draws or probabilities. As in draft_select_tree,
  // a sampled lane keeps the stop row and a greedy lane stops before it.
  void writeForcedTree(uint32_t lane, const ops::DraftTreeLane &plan) {
    auto d = [&](DecodeTensor tensor) { return decodeArena->get(lane, tensor); };
    const auto *chain = contents<uint32_t>(d(DecodeTensor::ChainTokens), "forced chain");
    auto *tokens = contents<uint32_t>(d(DecodeTensor::DraftTreeTokens), "tree tokens");
    auto *tree = contents<ops::TreeRow>(d(DecodeTensor::DraftTrees), "tree");
    auto *scores = contents<float>(d(DecodeTensor::DraftTreeScores), "tree scores");
    uint32_t size = 0;
    for (uint32_t i = 0; i <= plan.chain; ++i) {
      const uint32_t token = i ? chain[i - 1] : plan.anchor;
      const bool stop = i && isStopToken(geometry, token);
      if (stop && !plan.temperature)
        break;
      tokens[i] = token;
      tree[i] = {(2u << i) - 1u, static_cast<uint16_t>(i ? i - 1 : SPLASH_TREE_ROOT), static_cast<uint16_t>(i)};
      scores[2 * i] = i ? -1.0F : 1.0F;
      scores[2 * i + 1] = 1.0F;
      ++size;
      if (stop)
        break;
    }
    *contents<uint32_t>(d(DecodeTensor::DraftTreeSizes), "tree size") = size;
    std::fill_n(contents<uint8_t>(d(DecodeTensor::DraftTreeDraws), "draws"), size * SPLASH_TREE_CHILDREN, uint8_t{0xff});
    std::fill_n(contents<float>(d(DecodeTensor::DraftTreeCaps), "caps"), size, 1.0F);
  }

  // The draft step of a decode cycle: its inputs and its layers, over the
  // cache lengths it writes for their attention, unless they ran ahead in
  // the last cycle's tail (encodeDraftAhead), then its head and its
  // proposals.
  void encodeDraftBatchGraph(CommandGraph &graph,
                             std::span<Request *const> entries,
                             std::span<const uint64_t> logicalPositions,
                             std::span<const uint32_t> depths,
                             std::span<const LaneProposals> proposals,
                             const ops::StepRows &step, float floor, DraftLayers layers) {
    if (entries.empty() || entries.size() > kLaneCount ||
        entries.size() != logicalPositions.size() ||
        entries.size() != depths.size() || entries.size() != proposals.size()) {
      throw std::invalid_argument("invalid draft decode batch");
    }
    const uint32_t lanes = static_cast<uint32_t>(entries.size());
    auto d = [&](DecodeTensor tensor) {
      return decodeArena->batchSlice(tensor, lanes);
    };
    std::array<uint32_t, kLaneCount> cacheLengths{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      cacheLengths[lane] = static_cast<uint32_t>(logicalPositions[lane]);
    bool grammarOnly = true;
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
      // A lane grows a tree beside its host chain, but beside a forced one,
      // whose tokens the target selects (proposeForcedChain); a constrained
      // lane's grammar finds each row's mask along the row's path
      // (ConstrainedDecodeTicket).
      tree.children = proposals[lane].forced ? 0 : SPLASH_TREE_CHILDREN;
      grammarOnly = grammarOnly && proposals[lane].forced && entry.constraint == ConstraintMode::TokenMask;
      tree.chain = std::min(proposals[lane].chain, tree.depth);
      entry.lookupChain.resize(std::min<size_t>(entry.lookupChain.size(), tree.chain));
      // Its draft steps' estimates are its policy's acceptance model's, a
      // sampled lane's learned from its verify rows' rejection sampling. A
      // sampled lane draws its rows' children from its draft at its
      // temperature.
      const ops::SamplingPolicy policy = samplingPolicy(entry);
      const VerifyBudget::Acceptance &acceptance =
          verifyBudget ? verifyBudget->acceptance(policy.samples()) : VerifyBudget::kPrior;
      tree.calibration = {acceptance.slope, acceptance.intercepts};
      if (policy.samples()) {
        tree.temperature = policy.temperature;
        tree.noise = entry.cycleNoise;
      }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
      if (const auto draws = treeDraws.find(entry.id); draws != treeDraws.end()) {
        tree.temperature = draws->second.first;
        tree.noise = draws->second.second;
        treeDraws.erase(draws);
      }
#endif
    }
    const ops::DraftSelectorBuffers selection{
        d(DecodeTensor::Logits),          d(DecodeTensor::TopPartialIds),   d(DecodeTensor::TopPartialValues),
        d(DecodeTensor::Candidates),      d(DecodeTensor::Unary),           d(DecodeTensor::SelectorHidden),
        d(DecodeTensor::ChainTokens),     d(DecodeTensor::ChainRates),      d(DecodeTensor::DraftTreeTokens),
        d(DecodeTensor::DraftTrees),      d(DecodeTensor::DraftTreeScores), d(DecodeTensor::DraftTreeSizes),
        d(DecodeTensor::DraftTreeDraws),  d(DecodeTensor::DraftTreeNext),   d(DecodeTensor::DraftTreeCaps),
        d(DecodeTensor::InputTokens),     d(DecodeTensor::TreeRows),        d(DecodeTensor::LaneLayout),
        d(DecodeTensor::VerifySources)};
    // Only skip a whole batch of forced grammar lanes. An ordinary or
    // mixed batch keeps its draft, including its probabilities and draws.
    if (grammarOnly) {
      if (layers == DraftLayers::Run)
        encodeDraftPositions(graph, lanes);
      for (uint32_t lane = 0; lane < lanes; ++lane)
        writeForcedTree(lane, trees[lane]);
    } else {
      const DFlashDecodeBuffers buffers = draftDecodeBuffers(entries);
      const DFlashDraftStep draft = draftModel.step(std::span(cacheLengths).first(lanes),
                                                    std::span(tokens).first(lanes), std::span(trees).first(lanes));
      if (layers == DraftLayers::Run) {
        encodeDraftInputs(graph, lanes);
        const MetalBuffer lengths = decodeArena->get(0, DecodeTensor::DraftAttentionLengths);
        ops::DraftAttention::writeLengths(lengths, draft.cacheLengths,
                                          operators.draftAttention(geometry.draft.attentionShape(), lanes));
        draftModel.addLayers(graph, buffers, lanes, lengths);
      }
      draftModel.addHead(graph, buffers, draft);
      draftModel.addSelection(graph, selection, draft);
    }
    ops::DraftSelector::addVerifyRows(graph, selection, step, floor);
  }

  // A decode cycle's tail (MetalBackend::submitCommandPartsAsync): the draft
  // layers of the next cycle of `entries`' lanes, which the GPU runs while
  // the host takes this cycle's results and plans the next. Its inputs come
  // from what this cycle's verify leaves (ops::DraftAttention::addAhead):
  // each lane's anchor, the last token it retains, and its next position,
  // `positions[lane]` plus the rows it retains, as the next cycle's own
  // inputs would be (prepareDecodeLane). The next cycle continues it only
  // where the results bear that out (continuesDraftAhead); the head and the
  // proposals, which read the lanes' tokens and plans, stay with that cycle.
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
        geometry.target.maskToken, operators.draftAttention(geometry.draft.attentionShape(), lanes));
    encodeDraftInputs(graph, lanes);
    draftModel.addLayers(graph, draftDecodeBuffers(entries), lanes, lengths);
  }

  // Each lane's next position and anchor as the tail of the cycle whose
  // results `lanes` hold derives them (encodeDraftAhead), from the counts and
  // tokens the verify left, before the host acts on them.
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

  // Whether a decode cycle of `items` continues the last cycle's tail: the
  // same lanes in the same state lanes, each at the position and anchor the
  // tail derived, of a request it drafts as it would (no constrained lane,
  // none rebuilding its rings), and no command since. Either way the tail is
  // the last's to continue.
  bool continuesDraftAhead(std::span<const ModelBatchItem> items) {
    const std::optional<DraftAhead> ahead = std::exchange(draftAhead, std::nullopt);
    if (plainRows)
      return false;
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
          *entry.pendingToken != derived.anchor || entry.constraint == ConstraintMode::TokenMask ||
          entry.draftRebuild)
        return false;
    }
    return true;
  }

  // Forgets the last cycle's tail and waits for it, before the host writes
  // what it reads.
  void dropDraftAhead() {
    draftAhead.reset();
    backend.settleTail();
  }

  // A lane's proposals of a cycle beside its draft's: its host chain of at
  // most `depth` tokens in the lane's chain rows (DecodeTensor::ChainTokens
  // and ChainRates) and its chances (VerifyBudget::laneChances). A thinking
  // end at the lane's first row is its proposals, a chain the verify selects
  // whatever its logits. Its host chain is otherwise the tokens its grammar
  // forces after its anchor, where it forces any, or its lookup chain, or,
  // for a model loaded without a draft, where no lookup chain matches, its
  // head chain (proposeHead). A lookup chain takes the cycle wherever it
  // matches kHeadLookupMatch tokens, so the head drafts none there: 52% of
  // the chains of a day of loop traffic drafted beside one were dropped, 6%
  // of its decode time. Where `judges`, a cycle of one lane about to run, a
  // step of the head first judges a chain of a match up to headJudgeMatch
  // (judgeLookup).
  LaneProposals proposeChain(Request &entry, const ModelBatchItem &item, uint32_t lane,
                             const ops::SamplingPolicy &policy, uint32_t depth, bool judges = false) {
    entry.lookupChain.clear();
    entry.headUse = Request::HeadUse::None;
    if (const uint32_t forced = policy.thinkingCutoff ? policy.thinkingCutoff->replacedProposals() : 0) {
      skipHead(entry, item, HeadDraftCounts::Other);
      return proposeForcedChain(lane, policy.thinkingCutoff->end.first(forced), depth);
    }
    if (!entry.grammarChain.empty()) {
      skipHead(entry, item, HeadDraftCounts::Other);
      return proposeForcedChain(lane, entry.grammarChain, depth);
    }
    LaneProposals lookup = proposeLookup(entry, lane, depth);
    if (lookup.chain && entry.lookupLength < headLookupMatch && headDrafts(entry, item)) {
      entry.lookupChain.clear();
      lookup = {};
    }
    if (judges && lookup.chain && entry.lookupLength <= headJudgeMatch &&
        entry.constraint != ConstraintMode::TokenMask && headDrafts(entry, item)) {
      lookup = judgeLookup(entry, item, lane, depth, std::move(lookup));
      if (lookup.head)
        return lookup;
    }
    if (lookup.chain || !noDraft) {
      skipHead(entry, item, HeadDraftCounts::Lookup);
      return lookup;
    }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (syntheticHead) {
      const std::vector<uint32_t> head = syntheticHead(entry.tokens, *entry.pendingToken);
      if (head.empty())
        return lookup;
      entry.headUse = Request::HeadUse::Verified;
      return proposeHead(lane, head, depth, samplingEnabled(entry));
    }
#endif
    if (!headDrafts(entry, item)) {
      skipHead(entry, item, HeadDraftCounts::Other);
      return lookup;
    }
    entry.headUse = Request::HeadUse::Verified;
    return proposeHead(lane, {}, depth, samplingEnabled(entry));
  }

  // A lane's head chain, at most `depth` tokens in its chain rows, each
  // estimated at the one before it times its depth's rate (HeadAcceptance):
  // `tokens`, or where none are given, the target's proposal head's chain,
  // which the cycle's draft part drafts (encodeHeadChains). The verify
  // accepts a token only where it is the target's own selection, as any
  // host chain's.
  LaneProposals proposeHead(uint32_t lane, std::span<const uint32_t> tokens, uint32_t depth, bool samples) {
    const bool drafts = tokens.empty();
    const auto chain = static_cast<uint32_t>(
        std::min<size_t>({drafts ? targetModel->headDraftDepth() : tokens.size(), depth, SPLASH_TREE_CHAIN_TOKENS}));
    std::copy_n(tokens.begin(), drafts ? 0 : chain,
                contents<uint32_t>(decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens"));
    LaneProposals proposals{chain, false, {}, drafts};
    float chance = 1.0F;
    for (uint32_t at = 0; at < chain; ++at)
      proposals.chances.push_back(chance *= headAcceptance.rate(samples, at));
    return proposals;
  }

  // A host chain whose every token the target selects once the path before
  // it is accepted, each estimated at 1 for every agreement with the draft:
  // a thinking end, which its cutoff selects, and the tokens a grammar
  // forces, which its masks admit alone (at each of the 847 forced positions
  // of 15 traced structured outputs of Qwen3.8-27B). Beside its tokens the
  // draft's rows are dead, so its lane grows no tree and its chances are its
  // tokens' alone (laneCurve).
  LaneProposals proposeForcedChain(uint32_t lane, std::span<const uint32_t> tokens, uint32_t depth) {
    const auto chain = static_cast<uint32_t>(std::min<size_t>({tokens.size(), depth, SPLASH_TREE_CHAIN_TOKENS}));
    std::copy_n(tokens.begin(), chain,
                contents<uint32_t>(decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens"));
    std::fill_n(contents<float>(decodeArena->get(lane, DecodeTensor::ChainRates), "chain rates"),
                chain * SPLASH_TREE_AGREEMENTS, 1.0F);
    return {chain, true, std::vector<float>(chain, 1.0F)};
  }

  // The tokens its grammar forced after mask row `row`'s path, which a
  // selection retained last, past that selection where it begins them: the
  // lane's next host chain (proposeForcedChain). The server finds them with
  // the masks, during the target forward: its grammar sees a cycle's anchor
  // only in that cycle's mask request, after the cycle's draft.
  static void keepGrammarChain(Request &entry, uint32_t row, uint32_t selection) {
    entry.grammarChain = forcedAfter(entry.forcedTokens, row, selection);
    entry.forcedTokens.clear();
  }

  // A lane's lookup chain beside its draft's tree: the tokens that followed
  // the latest earlier occurrence of its latest tokens (LookupIndex), at most
  // `depth`, each estimated at its depth and the match's length for each
  // agreement with the draft, by its policy's counts (LookupAcceptance), of
  // which the selector takes its own; its chances the host's, which knows no
  // agreement.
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
    LaneProposals proposals{static_cast<uint32_t>(chain.size()), false, {}};
    float chance = 1.0F;
    for (uint32_t at = 0; at < chain.size(); ++at) {
      tokens[at] = chain[at];
      for (uint32_t agreement = 0; agreement < SPLASH_TREE_AGREEMENTS; ++agreement)
        rates[at * SPLASH_TREE_AGREEMENTS + agreement] =
            lookupAcceptance.rate(samples, length, at, static_cast<LookupAgreement>(agreement));
      chance *= lookupAcceptance.rate(samples, length, at, LookupAgreement::Unknown);
      proposals.chances.push_back(chance);
    }
    entry.lookupLength = length;
    // A copy: its index grows when the cycle's selections commit.
    entry.lookupChain.assign(chain.begin(), chain.end());
    return proposals;
  }

  // A lane's chances for its next cycle's rows (laneCurve), from a tree in
  // which its draft made a child of its anchor, a draft step's row or a
  // lookup chain's one joined: the estimates of the rows draft steps made or
  // joined past its anchor, best first, those on its lookup chain's path
  // apart, which the next cycle's chain estimates anew where it proposes
  // one. A row's children have estimates that sum to at most its own, a host
  // chain's child at its rate beside those its draft drew (DraftTreeParams).
  // A tree of no such child (a host chain's that outranked each of the
  // draft's), a forced chain's, which grows none, and a model's loaded
  // without a draft leave the chances as they were.
  void keepChances(Request &entry, uint32_t lane, bool forced) const {
    if (forced || noDraft)
      return;
    const uint32_t size =
        std::min(*contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeSizes), "draft tree size"),
                 ExecutionLimits::targetVerifyRows);
    const uint32_t *tokens =
        contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeTokens), "draft tree tokens");
    const ops::TreeRow *tree = contents<ops::TreeRow>(decodeArena->get(lane, DecodeTensor::DraftTrees), "draft trees");
    const float *scores = contents<float>(decodeArena->get(lane, DecodeTensor::DraftTreeScores), "draft tree scores");
    const auto drafted = [&](uint32_t row) { return scores[2 * row] >= 0.0F && scores[2 * row] <= 1.0F; };
    bool anchorDrafted = false;
    for (uint32_t row = 1; row < size; ++row)
      anchorDrafted = anchorDrafted || (tree[row].parent == 0 && drafted(row));
    if (!anchorDrafted)
      return;
    // A chain token's row is its predecessor's child of its token.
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

  // A lane's chances of a cycle's rows (VerifyBudget::laneChances), at most
  // its tree's depth: a forced chain's tokens' alone; else its draft's from
  // its last tree (keepChances), before its first every row's 1 of a draft's
  // block, and its host chain's, or where it proposes none, those of its last
  // chain's path that draft steps joined, which its draft proposes again.
  // A model loaded without a draft has its host chain's alone.
  std::vector<float> laneCurve(const Request &entry, const LaneProposals &proposals, uint32_t depth) const {
    static const std::vector<float> unknown(kDraftRows - 1, 1.0F);
    std::span<const float> draft, chain = proposals.chances;
    if (!proposals.forced && !noDraft) {
      draft = entry.chances ? std::span<const float>(entry.chances->draft) : std::span<const float>(unknown);
      if (!proposals.chain && entry.chances)
        chain = entry.chances->joined;
    }
    return VerifyBudget::laneChances(draft, chain, depth);
  }

  // A cycle's step over curves.size() lanes, each holding at most `holds` rows
  // (its output left under --verify-rows auto, or a forced chain): a forced
  // step of the rows its forcer names (StepCosts::forced), within a step's
  // rows (stepRows; a decode warmup's within mostStepRows); without step costs
  // (--verify-rows all), a draft's block a lane, no more than each lane holds,
  // so that a cycle's shape and outputs repeat (StepCosts::block), past
  // mostStepRows once a draft's block a lane passes it, which loads a streamed
  // store's experts in more rounds; else the step its lane count's measured
  // costs choose within `cycleBoundMilliseconds` (StepCosts::choose), whose
  // tables end at mostStepRows, or a streamed-expert target's step and floor
  // by its cost line, constrained cycles' apart (CostLine::choose), cut to
  // mostStepRows. Every step --verify-rows auto chooses stays within
  // mostStepRows.
  StepCosts::Choice chooseStep(std::span<const std::vector<float>> curves, std::span<const uint32_t> holds,
                               std::span<const uint64_t> contexts, bool constrained,
                               double cycleBoundMilliseconds) const {
    const auto lanes = static_cast<uint32_t>(curves.size());
    if (forcedStep)
      return {.step = StepCosts::forced(lanes, forcedStep->rows, forcedStep->laneCap), .floor = forcedStep->floor};
    if (!stepCosts && !costLine)
      return {.step = StepCosts::block(holds)};
    std::array<std::span<const float>, kLaneCount> chances{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      chances[lane] = curves[lane];
    if (!costLine)
      return stepCosts->choose(std::span(chances).first(lanes), contexts, cycleBoundMilliseconds);
    StepCosts::Choice choice = costLine->choose(std::span(chances).first(lanes), holds, constrained);
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (blockPlans)
      choice.step = StepCosts::block(holds);
#endif
    choice.step.rows = std::min(choice.step.rows, mostStepRows);
    return choice;
  }

  // A decode step's target forward: the prompt forward over the step's rows
  // (QwenTarget::addPrefill with a decode chunk), each lane a sequence of the
  // step's lane cap of rows at most, which the selector's layout places, its
  // head over every row.
  void encodeTargetDecodeForward(CommandGraph &graph, std::span<Request *const> entries,
                                 std::span<const ModelBatchItem> items, const ops::StepRows &step,
                                 SpilledKvReads &reads) {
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
    // Each lane's cells before and after the step, their states and tapes.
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
    decode.inputTokens = decodeArena->batchSlice(DecodeTensor::InputTokens, lanes);
    const QwenTargetPrefillChunk chunk{buffers, sequences, step.rows, &decode};
    static_cast<void>(
        targetModel->addPrefill(graph, std::span(&chunk, 1), kvPages, reads, {0, geometry.target.layers}, nullptr));
  }

  void encodeTargetVerifyBatchPolicy(CommandGraph &graph,
                                     std::span<Request *const> entries, const ops::StepRows &step) {
    if (entries.empty() || entries.size() > kLaneCount)
      throw std::invalid_argument("invalid target policy batch");
    const uint32_t lanes = static_cast<uint32_t>(entries.size());
    std::array<ops::SamplingPolicy, kLaneCount> policies{};
    std::array<uint32_t, kLaneCount> stateLanes{};
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      if (!entries[lane])
        throw std::invalid_argument("empty target policy lane");
      policies[lane] = samplingPolicy(*entries[lane]);
      stateLanes[lane] = entries[lane]->stateLane;
    }
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    encodeTargetLogitsCapture(graph, lanes, true);
#endif
    sampling.addVerify(graph, std::span(policies).first(lanes), samplingBuffers(lanes), step,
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
    // Where decode captures states, each lane's window takes the rows it
    // retained as its rings do, so that it stays current for a capture.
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
    draftModel.addContextCommit(graph, std::move(buffers), std::span(startPositions).first(lanes), step);
  }

  void encodeBatchAcceptance(CommandGraph &graph,
                             std::span<Request *const> lanes,
                             std::span<const uint32_t> maximumRetained, const ops::StepRows &step) {
    // The acceptance checks each lane's retention against the step's lane cap
    // (ops::Sampling::addAcceptance).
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

  // Each lane's accepted path's K/V at the slots of their depths, through the
  // target (QwenTarget::addKvPathCommit): the verify stored its block's rows
  // at the slots of their rows, from the lane's position.
  void encodeKvPathCommit(CommandGraph &graph, std::span<Request *const> entries,
                          std::span<const ModelBatchItem> items, const ops::StepRows &step) {
    std::array<uint32_t, kLaneCount> committed{};
    for (uint32_t lane = 0; lane < entries.size(); ++lane)
      committed[lane] = static_cast<uint32_t>(items[lane].logicalPosition);
    const auto lanes = static_cast<uint32_t>(entries.size());
    // One commit a page of a block, each moving the rows of the slots it
    // holds through that page's tables.
    std::vector<MetalBuffer> tables(lanes);
    const kv::Layout layout = kvPages.layout();
    for (uint32_t page = 0; page < layout.blockPages(); ++page) {
      for (uint32_t lane = 0; lane < lanes; ++lane)
        tables[lane] = laneTables(entries[lane]->stateLane).pages[page];
      // The page's layout: a base view's for the base page.
      targetModel->addKvPathCommit(graph, layout.forPage(page).pageLayout(page), layout.usedSlots(page),
                                   kvPages.layerExtentPages(),
                                   ops::laneTable({tables}), std::span(committed).first(lanes), step.laneCap,
                                   decodeArena->batchSlice(DecodeTensor::RetainedRows, lanes));
    }
  }

  // The target's commit after acceptance (QwenTarget::addStateCommit): each
  // lane's auxiliary state after its retained rows. The GDN state folds the
  // retained rows into the lane's next step instead.
  void encodeTargetStateCommit(CommandGraph &graph, std::span<Request *const> lanes, const ops::StepRows &step) {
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
    }
    targetModel->addStateCommit(graph, std::move(buffers), step);
  }

  // The state each lane's cycle captures (ModelBatchItem::stateCaptures), at
  // the page boundary its retained rows reach: the lane's state after the
  // rows it retained this cycle before the boundary, which its next cycle
  // would hold had it retained exactly those. The rows a lane retains are
  // the path of its rows its acceptance wrote (DecodeTensor::
  // RetainedRows): the capture folds the path's first `rows` rows of the
  // verify's tape into the state the verify wrote and stores the result's
  // codes in the state's cell (QwenTarget::addStateFold), a folding family's
  // auxiliary state those rows' fold of what its commit reads
  // (Inkling2LoopTarget::addStateFold), and their context rows, which the
  // draft's commit normalized, in the state's window. The completion seals
  // the state only where the lane retained them (finalizeDecode). A
  // boundary past the rows the lane may retain this cycle
  // (`maximumRetained`) is none of its cycle's (prepareDecodeCapture).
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

  // A capture's commands on decode lane `lane` of state lane `stateLane`
  // (encodeDecodeCaptures), in a cycle of `step`: the fold of the first
  // `rows` rows of the lane's retained path into the cached cell `fold`, the
  // GDN state's from the cell the verify wrote and that cell's tape and the
  // auxiliary state's from the lane's before the step, and the commit of
  // their context rows, from `position`, to the state's `window`.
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
    // The window takes the first rows of the lane's retained path, which
    // its capture holds when the lane retained them; a model loaded without
    // a draft keeps none.
    if (noDraft)
      return;
    ops::DraftAttention::addWindowCommit(graph, decodeArena->all(DecodeTensor::ContextHidden),
                                         window, decodeArena->get(lane, DecodeTensor::RetainedRows),
                                         decodeArena->get(lane, DecodeTensor::LaneLayout), step.rows, rows, position,
                                         geometry.draft.hiddenSize);
  }

  // A verify's selection, acceptance and commits, which end its cycle's last
  // command: the K/V of the paths the lanes accepted, the target's state
  // commit and the DFlash2 draft's, whose rings take the rows the lanes
  // retained, and the states the lanes capture.
  void encodeVerifyCommit(CommandGraph &graph, std::span<Request *const> entries,
                          std::span<const ModelBatchItem> items,
                          std::span<const uint32_t> maximumRetained, const ops::StepRows &step) {
    encodeTargetVerifyBatchPolicy(graph, entries, step);
    encodeBatchAcceptance(graph, entries, maximumRetained, step);
    encodeKvPathCommit(graph, entries, items, step);
    encodeTargetStateCommit(graph, entries, step);
    // A plain step leaves the draft's context alone, and the captures but a
    // model's loaded without a draft, whose state its commit and their folds
    // hold whole.
    if (plainRows) {
      if (noDraft)
        encodeDecodeCaptures(graph, entries, items, maximumRetained, step);
      return;
    }
    encodeDraftStateCommitBatch(graph, entries, items, step);
    encodeDecodeCaptures(graph, entries, items, maximumRetained, step);
  }

  // The embedding of the lanes' first `rows` tokens into `output`'s rows, the
  // target's hidden rows of a step's rows (a draft's block rows are its own,
  // QwenTarget::addDraftEmbedding).
  void encodeBatchEmbedding(CommandGraph &graph, DecodeTensor tokens, const MetalBuffer &output, uint32_t lanes,
                            uint32_t rows) {
    if (!lanes || lanes > kLaneCount)
      throw std::invalid_argument("invalid embedding batch width");
    targetModel->addEmbedding(graph, decodeArena->batchSlice(tokens, lanes), output, rows);
  }

  // The target's own inputs of the verify rows the draft's selector wrote:
  // their tokens, and their RoPE rows, each at its lane's anchor's position
  // (`anchors`, anchorPositions) plus its depth in the lane's tree.
  void encodeBatchVerifyInput(CommandGraph &graph, const ops::StepRows &step, std::span<const uint32_t> anchors) {
    const MetalBuffer tree = decodeArena->batchSlice(DecodeTensor::TreeRows, step.lanes);
    const MetalBuffer layout = decodeArena->batchSlice(DecodeTensor::LaneLayout, step.lanes);
    targetModel->addVerifyInput(graph, {decodeArena->batchSlice(DecodeTensor::InputTokens, step.lanes), tree,
                                        layout, step});
    // A target without RoPE builds no target tables.
    if (geometry.target.rotaryPairs)
      ops::RoPE::addTreeTables(graph, layout, tree, anchors.first(step.lanes),
                               prefillArena->get(PrefillTensor::TargetInverseFrequencies),
                               decodeArena->lanesRows(TargetTensor::RopeCos, step.lanes),
                               decodeArena->lanesRows(TargetTensor::RopeSin, step.lanes), step,
                               geometry.target.ropeScaling.attentionFactor(), geometry.target.rotaryPairs);
    // A second geometry's rows (Gemma 4's full layers).
    if (const uint32_t fullPairs = geometry.target.fullAttentionRotatedPairs)
      ops::RoPE::addTreeTables(graph, layout, tree, anchors.first(step.lanes),
                               prefillArena->get(PrefillTensor::FullTargetInverseFrequencies),
                               decodeArena->lanesRows(TargetTensor::FullRopeCos, step.lanes),
                               decodeArena->lanesRows(TargetTensor::FullRopeSin, step.lanes), step,
                               geometry.target.ropeScaling.attentionFactor(), fullPairs);
  }

  // A stop token or the last budgeted token needs no target work of its own:
  // the next cycle would only echo it as output. Emitting it as soon as it is
  // selected saves that cycle; the engine is told it has no KV row.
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

  // A cycle's results once its command completed, which ends the command's
  // reads of spilled K/V; `step` the rows it laid out. Where it can
  // give a sample (no constrained lane, its step chosen by the
  // costs), from `planned`, its plan's start, the cost of passes over
  // history takes its time to its results, less what its learning
  // took, which the start's forced steps skip, with its lanes'
  // rows and histories, if every lane committed and its lanes' rows filled
  // the step (StepCosts::observeContext). A streamed-expert target's cycle
  // its line sized, constrained or not, is a sample of the line once every
  // lane committed: the rows its lanes verified and the tokens they
  // retained, at that time (CostLine::observe).
  std::vector<ModelStepResult> finalizeDecode(
      std::span<DecodeLaneResult> lanes, std::span<const ModelBatchItem> items,
      CommandTiming timing, SpilledKvReads &reads, const ops::StepRows &step,
      std::optional<AwakeClock::time_point> planned, bool constrained) {
    reads.end();
    std::vector<std::vector<uint64_t>> unreadable = unreadableBlocks(reads, items.size());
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
      // The step's rows hold its lanes', at most its cap each; the rows past
      // them are of no lane.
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
      // The retained target tokens, from the lane's first row, end with the
      // next anchor. A non-finite target row can also accept a sentinel draft
      // proposal as an interior token, so every retained token is checked.
      laneResult.failure = invalidSelection({retainedTokens(laneResult), laneResult.retained}, laneResult.rows.first,
                                            laneResult.retainedRows);
    }
    deriveDraftAhead(lanes.first(items.size()), items);
    // A cycle whose every lane commits teaches the verify budget its lanes'
    // labels and its cost, and the lookup and head rates what it verified of
    // its lanes' lookup and head chains, but a constrained lane's: its masks
    // reject the copied tokens its grammar forbids, whatever the target would
    // choose.
    // Under --verify-rows all nothing learns, so that a cycle's trees, and
    // its rows' results, repeat. A model loaded without a draft has no
    // candidates for a copied token to agree with and no draft's labels: its
    // lanes' trees are their chains (layOutPlainRows).
    bool commits = true;
    for (uint32_t lane = 0; lane < items.size(); ++lane)
      commits = commits && lanes[lane].failure.empty() && unreadable[lane].empty();
    const auto learning = AwakeClock::now();
    for (uint32_t lane = 0; lane < items.size() && commits && verifyBudget && !forcedStep; ++lane) {
      const DecodeLaneResult &laneResult = lanes[lane];
      Request &entry = *laneResult.request;
      if (entry.constraint == ConstraintMode::TokenMask)
        continue;
      // A head chain's rows are its lane's after its anchor (layOutPlainRows),
      // each a label up to its first rejection, none past the tokens the lane
      // retained.
      if (entry.headUse == Request::HeadUse::Verified) {
        const uint32_t *chain =
            contents<uint32_t>(decodeArena->all(DecodeTensor::InputTokens), "verify input tokens") +
            laneResult.rows.first + 1;
        const uint32_t *retained = retainedTokens(laneResult);
        const uint32_t labelled = std::min(laneResult.rows.rows - 1, laneResult.retained);
        uint32_t verified = 0, accepted = 0;
        while (verified < labelled) {
          const bool kept = chain[verified] == retained[verified];
          ++verified;
          if (!kept)
            break;
          ++accepted;
        }
        headAcceptance.observe(samplingEnabled(entry), verified, accepted);
        continue;
      }
      if (entry.lookupChain.empty())
        continue;
      const uint32_t size =
          std::min(*contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeSizes), "draft tree size"),
                   ExecutionLimits::targetVerifyRows);
      const std::span<const uint32_t> treeTokens(
          contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeTokens), "draft tree tokens"), size);
      const std::span<const ops::TreeRow> tree(
          contents<ops::TreeRow>(decodeArena->get(lane, DecodeTensor::DraftTrees), "draft trees"), size);
      const std::span<const uint32_t> candidates(
          contents<uint32_t>(decodeArena->get(lane, DecodeTensor::Candidates), "draft candidates"),
          noDraft ? 0 : uint64_t{kDraftProposalTokens} * SPLASH_DRAFT_CANDIDATES);
      const LookupOutcome outcome =
          lookupOutcome(entry.lookupChain, treeTokens, tree, std::min(laneResult.rows.rows, size),
                        {retainedTokens(laneResult), laneResult.retained}, candidates);
      if (!outcome.verified.empty())
        lookupAcceptance.observe(samplingEnabled(entry), entry.lookupLength, outcome.verified, outcome.accepted);
    }
    if (verifyBudget && commits && !forcedStep && !noDraft) {
      std::vector<VerifyBudget::Lane> observed(items.size());
      for (uint32_t lane = 0; lane < items.size(); ++lane) {
        const DecodeLaneResult &laneResult = lanes[lane];
        const uint32_t size = std::min(
            *contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeSizes), "draft tree size"),
            ExecutionLimits::targetVerifyRows);
        // The lane's retained tokens are its target's selections along its
        // path, which label each row of its tree under one of them.
        observed[lane].samples = samplingEnabled(*laneResult.request);
        observed[lane].labels = VerifyBudget::treeLabels(
            {contents<uint32_t>(decodeArena->get(lane, DecodeTensor::DraftTreeTokens), "draft tree tokens"), size},
            {contents<ops::TreeRow>(decodeArena->get(lane, DecodeTensor::DraftTrees), "draft trees"), size},
            {contents<float>(decodeArena->get(lane, DecodeTensor::DraftTreeScores), "draft tree scores"), 2 * size},
            {contents<float>(decodeArena->get(lane, DecodeTensor::DraftTreeCaps), "draft tree caps"), size},
            {retainedTokens(laneResult), std::min(laneResult.retained, laneResult.ownSelections)});
      }
      verifyBudget->observe(observed);
    }
    const AwakeClock::duration learned = AwakeClock::now() - learning;

    std::vector<ModelStepResult> results;
    results.reserve(items.size());
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      DecodeLaneResult &laneResult = lanes[lane];
      Request &entry = *laneResult.request;
      if (!unreadable[lane].empty()) {
        // The cycle attended blocks whose K/V could not be read: its state
        // and tokens are not committed, and the engine ends the request,
        // which may run again.
        entry.maskWords.clear();
        entry.verifyMaskRows = 0;
        results.push_back({.requestId = entry.id, .unreadableKvBlocks = std::move(unreadable[lane])});
        continue;
      }
      if (!laneResult.failure.empty()) {
        // The cycle's state and tokens are not committed; the engine ends
        // the request.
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

      // The lane's next step folds the path of rows acceptance retained.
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
      captureHeadHidden(entry, laneResult.rows.first + std::bit_width(laneResult.retainedRows) - 1);
      // The mask row after the path of its deepest retained row.
      keepGrammarChain(entry, static_cast<uint32_t>(std::bit_width(laneResult.retainedRows)),
                       targetTokens[laneResult.retained - 1]);
      entry.maskWords.clear();
      entry.verifyMaskRows = 0;
      keepChances(entry, lane, laneResult.forcedChain);
      // The end replaced the first proposals, which acceptance keeps as far
      // as the lane retains them; the draft proposed the others, and the
      // speculation counts the ones the lane verified that it could retain,
      // as 1.6.2's did (its rows past its output left, which --verify-rows
      // all runs as a lane with more left would, are no proposal it could
      // take), and the accepted ones before its last retained token, the
      // next anchor (an accepted proposal only where the output limit or a
      // stop token cut the path).
      const uint32_t accepted =
          std::min(laneResult.accepted, laneResult.retained - 1);
      const uint32_t verified = std::min(laneResult.rows.rows, laneResult.maximumRetained) - 1;
      if (entry.headUse == Request::HeadUse::Verified) {
        ++entry.headCounts.verified;
        for (uint32_t depth = 0; depth < std::min<size_t>(accepted, entry.headCounts.accepted.size()); ++depth)
          ++entry.headCounts.accepted[depth];
      }
      entry.headUse = Request::HeadUse::None;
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
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (!stepChoices.empty() && !stepChoices.back().wallMilliseconds) {
      RuntimeInstrumentation::StepChoice &choice = stepChoices.back();
      choice.wallMilliseconds = timing.wallSeconds * 1000.0;
      choice.gpuMilliseconds = timing.gpuSeconds * 1000.0;
      for (const DecodeLaneResult &lane : lanes.first(items.size())) {
        choice.verified += lane.rows.rows;
        choice.retained += lane.retained;
      }
    }
#endif
    counters.totalDecodeWallSeconds += timing.wallSeconds;
    uint32_t laid = 0, retained = 0;
    for (const DecodeLaneResult &lane : lanes.first(items.size())) {
      laid += lane.rows.rows;
      retained += lane.retained;
    }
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

  // A DFlash cycle with constrained lanes has one host dependency between
  // three Metal commands: a constrained lane's draft proposals define its
  // grammar simulation, while the target forward is independent of the
  // resulting masks. The batch's unconstrained lanes run the same commands
  // and ask for no mask, which their selections never read.  This ticket
  // keeps the scheduler batch (and therefore its DecodeArena lanes) owned
  // across that dependency, and the reads of spilled K/V of its target
  // forward.  All state transitions run on the engine thread; completion
  // handlers only wake it, so they capture the wake hook and never the
  // ticket.
  class ConstrainedDecodeTicket final : public ModelBatchTicket {
  public:
    // `count` counts its work from before its first command; `planned`, its
    // plan's start, where its time is a sample of its cost line
    // (finalizeDecode).
    ConstrainedDecodeTicket(Impl &impl, std::vector<DecodeLaneResult> lanes,
                            std::span<const ModelBatchItem> items,
                            std::shared_ptr<SpilledKvReads> reads,
                            const CommandGraph &draft, const ops::StepRows &step, WorkCount count,
                            std::optional<AwakeClock::time_point> planned, std::function<void()> completion)
        : impl_(impl), lanes_(std::move(lanes)),
          items_(items.begin(), items.end()), reads_(std::move(reads)), step_(step),
          drafted_(!draft.dispatches().empty()), count_(std::move(count)), planned_(planned),
          wake_(std::move(completion)) {
      // A plain step's rows are the host's (layOutPlainRows): no draft runs
      // but its head chains, whose tokens its lanes' masks read, and without
      // them its lanes' masks are asked for as its target forward starts.
      if (drafted_)
        submit(draft);
      impl_.targetModel->startVerifyReads();
      if (!drafted_)
        advance();
    }

    void advance() override {
      if (stage_ == Stage::Draft && (!drafted_ || command_.ready())) {
        if (drafted_)
          addTiming(command_.wait());
        std::array<Request *, kLaneCount> entries{};
        for (uint32_t lane = 0; lane < lanes_.size(); ++lane) {
          DecodeLaneResult &laneResult = lanes_[lane];
          Request &entry = *laneResult.request;
          entries[lane] = &entry;
          if (!constrained(lane))
            continue;
          // A constrained lane's grammar finds its rows' masks along each
          // row's path: the rows' tokens from its first row, its anchor's
          // first, each with its parent row.
          const ops::LaneRows block = impl_.laneRows(lane);
          uint32_t *rows =
              contents<uint32_t>(impl_.decodeArena->all(DecodeTensor::InputTokens),
                                 "constrained verify rows") +
              block.first;
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
          if (const auto replaced = impl_.treeTokens.extract(entry.id))
            for (const auto &[row, token] : replaced.mapped()) {
              if (!row || row >= block.rows)
                throw std::logic_error("a replaced tree token's row is not a row of its lane past the anchor");
              rows[row] = token;
            }
#endif
          const ops::TreeRow *tree =
              contents<ops::TreeRow>(impl_.decodeArena->all(DecodeTensor::TreeRows),
                                     "constrained verify tree") +
              block.first;
          entry.maskWords.clear();
          entry.verifyMaskRows = block.rows + 1;

          if (!abandoned_[lane]) {
            ModelMaskRequest request{entry.id, {rows, rows + block.rows}, {}};
            for (uint32_t row = 0; row < block.rows; ++row)
              request.parents.push_back(row ? tree[row].parent : kNoMaskParent);
            requests_.push_back(std::move(request));
          }
        }

        CommandGraph target = impl_.newGraph(GraphSite::VerifyForward);
        const uint32_t width = static_cast<uint32_t>(lanes_.size());
        impl_.encodeBatchVerifyInput(target, step_,
                                     impl_.anchorPositions(std::span(entries).first(lanes_.size()), items_));
        impl_.encodeBatchEmbedding(target, DecodeTensor::InputTokens,
                                   impl_.decodeArena->lanesRows(TargetTensor::Hidden0, width), width, step_.rows);
        impl_.encodeTargetDecodeForward(target, {entries.data(), lanes_.size()}, items_, step_, *reads_);
        impl_.recordGraph(GraphSite::VerifyForward, target);
        submit(target);
        stage_ = Stage::TargetForward;
      }

      if (stage_ == Stage::TargetForward && command_.ready()) {
        const CommandTiming forward = command_.wait();
        addTiming(forward);
        targetForwardGpuSeconds_ += forward.gpuSeconds;
        maskWaitStarted_ = AwakeClock::now();
        stage_ = Stage::WaitingMask;
      }

      if (stage_ == Stage::WaitingMask) {
        bool masksReady = true;
        for (uint32_t lane = 0; lane < lanes_.size(); ++lane) {
          masksReady = masksReady && (!constrained(lane) || abandoned_[lane] ||
                                      !lanes_[lane].request->maskWords.empty());
        }
        if (masksReady) {
          maskWaitSeconds_ +=
              std::chrono::duration<double>(AwakeClock::now() - *maskWaitStarted_)
                  .count();
          maskWaitStarted_.reset();
          std::array<Request *, kLaneCount> entries{};
          std::array<uint32_t, kLaneCount> maximumRetained{};
          for (uint32_t lane = 0; lane < lanes_.size(); ++lane) {
            DecodeLaneResult &laneResult = lanes_[lane];
            Request &entry = *laneResult.request;
            entries[lane] = &entry;
            maximumRetained[lane] = laneResult.maximumRetained;
            if (!constrained(lane))
              continue;
            if (abandoned_[lane])
              impl_.admitEveryToken(lane);
            else
              impl_.uploadConstraintMasks(lane, entry.maskWords);
          }

          CommandGraph commit = impl_.newGraph(GraphSite::VerifyCommit);
          impl_.encodeVerifyCommit(commit, {entries.data(), lanes_.size()}, items_,
                                   {maximumRetained.data(), lanes_.size()}, step_);
          impl_.recordGraph(GraphSite::VerifyCommit, commit);
          submit(commit);
          stage_ = Stage::Commit;
        }
      }
    }

    std::vector<ModelMaskRequest> takeMaskRequests() override { return std::exchange(requests_, {}); }

    bool ownsMaskWait(uint64_t requestId) const noexcept override {
      if (stage_ == Stage::Draft || stage_ == Stage::Done)
        return false;
      for (uint32_t lane = 0; lane < lanes_.size(); ++lane)
        if (lanes_[lane].request->id == requestId)
          return constrained(lane);
      return false;
    }

    void abandonMask(uint64_t requestId) noexcept override {
      if (stage_ == Stage::Done)
        return;
      for (uint32_t lane = 0; lane < lanes_.size(); ++lane) {
        if (lanes_[lane].request->id == requestId) {
          abandoned_[lane] = true;
          lanes_[lane].request->maskWords.clear();
          return;
        }
      }
    }

    bool ready() const noexcept override {
      return stage_ == Stage::Commit && command_.ready();
    }

    std::vector<ModelStepResult> wait() override {
      if (!ready())
        throw std::logic_error("constrained decode ticket is not complete");
      addTiming(command_.wait());
      stage_ = Stage::Done;
      ModelTelemetry &counters = impl_.counters;
      ++counters.constrainedMaskOverlapBatches;
      for (uint32_t lane = 0; lane < lanes_.size(); ++lane)
        counters.constrainedMaskOverlapRequests += constrained(lane);
      counters.lastConstrainedTargetForwardGpuSeconds =
          targetForwardGpuSeconds_;
      counters.totalConstrainedTargetForwardGpuSeconds +=
          targetForwardGpuSeconds_;
      counters.lastConstrainedMaskWaitSeconds = maskWaitSeconds_;
      counters.totalConstrainedMaskWaitSeconds += maskWaitSeconds_;
      std::vector<ModelStepResult> results =
          impl_.finalizeDecode(lanes_, items_, timing_, *reads_, step_, planned_, true);
      // The page sources of the items and the reads go with the command,
      // before the engine applies its results (DeferredMetalTicket::wait).
      items_.clear();
      reads_.reset();
      work_ = count_.realize();
      return results;
    }

    CommandSample sample() const noexcept override {
      return {.work = work_, .wallMilliseconds = timing_.wallSeconds * 1000.0};
    }

  private:
    enum class Stage : uint8_t {
      Draft,
      TargetForward,
      WaitingMask,
      Commit,
      Done
    };

    void submit(const CommandGraph &graph) {
      command_ = impl_.backend.submitCommandAsync(graph.command(), wake_);
    }

    // Whether the lane's selections read a mask from the host.
    bool constrained(uint32_t lane) const noexcept {
      return lanes_[lane].request->constraint == ConstraintMode::TokenMask;
    }

    void addTiming(CommandTiming value) noexcept {
      timing_.gpuSeconds += value.gpuSeconds;
      timing_.wallSeconds += value.wallSeconds;
    }

    Impl &impl_;
    std::vector<DecodeLaneResult> lanes_;
    std::vector<ModelBatchItem> items_;
    // Before the command, which goes first and waits for the GPU.
    std::shared_ptr<SpilledKvReads> reads_;
    // The cycle's rows (ops::StepRows), which its commands lay out alike.
    ops::StepRows step_;
    const bool drafted_;
    WorkCount count_;
    std::optional<AwakeClock::time_point> planned_;
    CommandWork work_;
    Stage stage_ = Stage::Draft;
    CommandTicket command_;
    CommandTiming timing_;
    // The mask requests of the draft's lanes, until takeMaskRequests().
    std::vector<ModelMaskRequest> requests_;
    std::array<bool, kLaneCount> abandoned_{};
    double targetForwardGpuSeconds_ = 0.0;
    double maskWaitSeconds_ = 0.0;
    std::optional<AwakeClock::time_point> maskWaitStarted_;
    std::function<void()> wake_;
  };
};

Runtime::Runtime(RuntimeContext context)
    : impl_(std::make_unique<Impl>(context)) {}

Runtime::~Runtime() {
  if (const HeadDraftCounts &totals = impl_->headTotals; totals.requests)
    logLine("MTP summary · requests ", totals.requests, totals.describe(impl_->targetModel->headDraftDepth()));
}

void HeadDraftCounts::add(const HeadDraftCounts &other) {
  requests += other.requests;
  drafted += other.drafted;
  narrow += other.narrow;
  verified += other.verified;
  for (size_t at = 0; at < skipped.size(); ++at) skipped[at] += other.skipped[at];
  for (size_t at = 0; at < accepted.size(); ++at) accepted[at] += other.accepted[at];
  judged += other.judged;
  overruled += other.overruled;
}

std::string HeadDraftCounts::describe(uint32_t depth) const {
  std::ostringstream text;
  uint64_t total = 0;
  std::string depths;
  for (uint32_t at = 0; at < std::min<size_t>(depth, accepted.size()); ++at) {
    total += accepted[at];
    depths += (at ? "/" : "") + std::to_string(accepted[at]);
  }
  text << " · drafted " << drafted << " (narrow head " << narrow << ", full " << drafted - narrow << ") · verified "
       << verified << " · accepted " << total << " (by depth "
       << depths << ") · not drafted " << std::accumulate(skipped.begin(), skipped.end(), uint64_t{0})
       << " (lookup chain " << skipped[Lookup] << ", no rows " << skipped[NoRows] << ", constrained prefill "
       << skipped[ConstrainedPrefill] << ", first cycle " << skipped[FirstCycle] << ", other " << skipped[Other]
       << ")";
  if (judged)
    text << " · judged " << judged << " · overruled " << overruled;
  return text.str();
}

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
  // Its lookup index goes with its lane, up to kLookupIndexTokenBytes a
  // token, which a resume's replay indexes again (Request::lookup).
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
  entry.imageMerge = impl_->model.descriptor.vision.spatialMerge;
  entry.imageRowsAdvance = impl_->model.descriptor.vision.tower == ops::VisionTower::Gemma4;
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
  impl_->openMtpDump(entry, request);
  entry.stateLane = stateLane;
  entry.resident = true;
  entry.images = std::move(images);
  entry.restoredTokens = request.restoredTokens;
  impl_->bindPenalties(entry, request.prompt);
  if (impl_->organs) {
    entry.organStart = impl_->organs->counts();
    entry.organBegin = ++impl_->organBegins;
    entry.organOverlapped = !impl_->requests.empty();
  }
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
  // Activation left out the images ModelRequest::restoredTokens covers; a
  // restore further in releases the rest here: warmup and direct callers
  // activate with 0, as does an engine start that let its cache lease go and
  // found a state when it looked up again. Their spans stay because rotary
  // positions after them depend on their grids.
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

std::vector<ModelStepResult>
Runtime::prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items) {
  return prefillAsync(plan, items, {})->wait();
}

std::unique_ptr<ModelBatchTicket>
Runtime::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                std::function<void()> completion) {
  // The staging of a request that left while another command ran.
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
  // Each request's draws before the chunk, which a rerun of it restores.
  std::vector<uint64_t> draws(items.size());
  // A command's first pass forgets what the passes of one given up before
  // could not read.
  for (uint32_t lane = 0; begins && lane < items.size(); ++lane)
    impl_->request(items[lane].requestId).unreadableBlocks.clear();
  CommandGraph graph = impl_->newGraph(Impl::GraphSite::Prefill);
  for (uint32_t lane = 0; lane < items.size(); ++lane)
    draws[lane] = impl_->request(items[lane].requestId).rngCounter;
  impl_->beginSplits(items);
  const std::shared_ptr<SpilledKvReads> reads = impl_->prefillReads(items, layers);
  CommandGraph encodes;
  auto outputs = impl_->encodePrefillGraph(graph, encodes, items, entries, *reads, layers);
  impl_->recordGraph(Impl::GraphSite::Prefill, graph);
  // A state captured inside the command starts from the lane's context
  // window as the command finds it, whose older rows the command's own rows
  // overwrite. It is copied once, before the command's first pass runs: a
  // rerun (below) would find the window the failed run wrote.
  for (uint32_t lane = 0; begins && lane < items.size(); ++lane)
    for (const Impl::PrefillStateCapture &capture : outputs[lane].stateCaptures)
      if (!capture.atEnd)
        impl_->states.copyWindow(entries[lane]->stateLane, *capture.reservation);
  // The completion's items hold the states' reservations until the ticket
  // has waited for every run of the command.
  std::vector<ModelBatchItem> copiedItems(items.begin(), items.end());
  Impl *impl = impl_.get();
  auto finish = [impl, entries, outputs, draws, reads, layers, ends,
                 items = std::move(copiedItems)](CommandTiming &timing) mutable {
    // A chunk whose Neural Engine work failed holds no usable outputs, and
    // the split has stopped: the GPU runs the chunk again alone, which
    // computes what it would have the first time. Nothing of the chunk is
    // committed before the code below: state parity, lengths, the selected
    // token, the states it captures and the image rows' state. The rerun
    // writes the same KV and draft rows, and the same cells and window rows of
    // the states it captures, whose older window rows were copied before the
    // first run; a restored lane's rebuild may read window slots the failed
    // run filled with its own rows, but each belongs to a position the rerun
    // captures again, and that capture overwrites the ring slot after the
    // rebuild; clearForColdStart clears the current state again, which
    // neither command writes; synchronizedTables writes nothing at the
    // same revision; image rows encoded ahead of the first run are still
    // `encoding` and are copied, not encoded again; the requests' draws
    // restored, a sampled first token draws the same uniform; and the reads
    // of spilled history end before the rerun reads it again, keeping what
    // the first run could not read. The first ticket was released before
    // this completion runs (DeferredMetalTicket::wait), so the backend takes
    // the rerun's command, whose time counts in the chunk's.
    // The Neural Engine's share of the attention (ops::AneAttention) fails
    // and stops the same way, apart from the FFN's: a rerun after either
    // still runs the other's, and each stops at most once.
    ops::AneAttention *const attention = impl->targetModel->aneAttention();
    CommandTiming ran = timing;
    while (true) {
      const bool ffn = !impl->aneFfn || impl->aneFfn->finish(ran), attended = !attention || attention->finish();
      if (ffn && attended) break;
      for (uint32_t lane = 0; lane < items.size(); ++lane)
        entries[lane]->rngCounter = draws[lane];
      reads->end();
      CommandGraph again, encodes;
      impl->beginSplits(items);
      // A GPU-only rerun can partition the rows differently. Its final
      // row and capture spans replace the split's along with the values.
      outputs = impl->encodePrefillGraph(again, encodes, items, entries, *reads, layers);
      ran = impl->submitSplits(again, {}).wait();
      timing.gpuSeconds += ran.gpuSeconds;
      timing.wallSeconds += ran.wallSeconds;
      if (!ffn) ++impl->counters.aneFfnReruns;
    }
    reads->end();
    std::vector<std::vector<uint64_t>> unreadable = Impl::unreadableBlocks(*reads, items.size());
    // A pass before the last commits nothing: the rows go on in the next,
    // and the blocks its reads could not read fail them at the last.
    if (!ends) {
      impl->counters.totalPrefillWallSeconds += timing.wallSeconds;
      impl->counters.totalPrefillGpuSeconds += timing.gpuSeconds;
      std::vector<ModelStepResult> results(items.size());
      for (uint32_t lane = 0; lane < items.size(); ++lane) {
        results[lane].requestId = entries[lane]->id;
        std::ranges::copy(unreadable[lane], std::back_inserter(entries[lane]->unreadableBlocks));
      }
      return results;
    }
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      std::vector<uint64_t> &blocks = unreadable[lane];
      std::ranges::copy(std::exchange(entries[lane]->unreadableBlocks, {}), std::back_inserter(blocks));
      std::ranges::sort(blocks);
      blocks.erase(std::ranges::unique(blocks).begin(), blocks.end());
    }
    // A row that is not finite, of the chunk or of the state it computed
    // from, reaches the lane's last row through the recurrent state, and
    // through attention on a GPU whose tile weighs non-finite keys and values
    // (some families' tiles give them zero weight, for every reader). Such a
    // lane commits nothing of the chunk.
    std::array<bool, kLaneCount> finite{};
    for (uint32_t lane = 0; lane < items.size(); ++lane)
      finite[lane] = impl->finiteRow(outputs[lane].lastRow);

    std::vector<ModelStepResult> results;
    results.reserve(items.size());
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      Impl::Request &entry = *entries[lane];
      const ModelBatchItem &item = items[lane];
      const uint64_t nextLength = item.logicalPosition + item.tokenCount;
      if (!unreadable[lane].empty()) {
        // The chunk attended history whose K/V could not be read: nothing
        // of it is committed, and the engine ends the request, which may run
        // again.
        results.push_back({.requestId = entry.id,
                           .consumedPromptTokens = item.tokenCount,
                           .unreadableKvBlocks = std::move(unreadable[lane])});
        continue;
      }
      if (!finite[lane]) {
        // The chunk's state is not committed; the engine ends the request.
        entry.resultInvalid = true;
        results.push_back({.requestId = entry.id,
                           .consumedPromptTokens = item.tokenCount,
                           .failure = "target prefill row is not finite"});
        continue;
      }
      // The anchor this chunk selects when it completes a generation prompt.
      std::optional<uint32_t> selected;
      if (nextLength == entry.promptTokens && !entry.replayingGeneration &&
          entry.scoreTokens.empty() && entry.constraint == ConstraintMode::None) {
        selected = impl->initialToken(lane);
        if (std::string failure = impl->invalidSelection({&*selected, 1}, lane, 1);
            !failure.empty()) {
          // The chunk's state is not committed; the engine ends the
          // request.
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
          // Score-only: read the raw fp32 logits at the final prompt position
          // (the lane's row) in requested order.
          const float *row =
              contents<float>(impl->decodeArena->rows(DecodeTensor::Logits, {lane, 1}), "score logits");
          result.scoreLogits.reserve(entry.scoreTokens.size());
          for (uint32_t token : entry.scoreTokens) {
            const float logit = row[token];
            if (!std::isfinite(logit)) {
              // A numerical outcome for this request, not a broken invariant:
              // report it as a lane failure so the engine drops this request
              // before cache publication or output and the batch survives.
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
          impl->captureHeadHidden(entry, lane);
          // Unless it ends the request, the first token waits for the first
          // decode cycle; the engine sends it to the client now.
          if (!impl->emitTerminalAnchor(entry, result))
            result.firstToken = entry.pendingToken;
        } else {
          // The first token waits for the request's first mask. A replay
          // never gets here: it keeps its stage, and a request that holds
          // its mask asks for none.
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

    // The images of the lanes whose rows are finite are encoded, and an
    // image whose last row is injected goes to the cache, after the states
    // above took the rows they hold.
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      if (!finite[lane])
        continue;
      const uint64_t chunkEnd = items[lane].logicalPosition + items[lane].tokenCount;
      for (Impl::ImageState &image : entries[lane]->images) {
        if (!image.rows)
          continue;
        Impl::ImageRows &rows = *image.rows;
        if (rows.encoding) {
          rows.encoding = false;
          rows.encoded = true;
          rows.pixels = MetalBuffer{};
        }
        // Its last row is injected: the cache owns the rows from now on, so
        // reclaim can free them while the request decodes.
        if (image.span.end() <= chunkEnd) {
          impl->retain(image.rows);
          image.rows.reset();
        }
      }
    }
    // The images the command encoded for those lanes alone stay to be
    // encoded again by their next use.
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      if (finite[lane])
        continue;
      for (Impl::ImageState &image : entries[lane]->images)
        if (image.rows && image.rows->encoding)
          image.rows->encoding = false;
    }
    impl->counters.lastPrefillWallSeconds = timing.wallSeconds;
    impl->counters.totalPrefillWallSeconds += timing.wallSeconds;
    impl->counters.lastPrefillGpuSeconds = timing.gpuSeconds;
    impl->counters.totalPrefillGpuSeconds += timing.gpuSeconds;
    return results;
  };
  const auto submit = [impl, graph = std::make_shared<CommandGraph>(std::move(graph)),
                       completion](const CommandTiming &) {
    return impl->submitSplits(*graph, completion);
  };
  std::array<PrefillLane, kLaneCount> lanes{};
  for (uint32_t lane = 0; lane < items.size(); ++lane)
    lanes[lane] = {static_cast<uint32_t>(items[lane].logicalPosition), items[lane].tokenCount};
  WorkCount count(prefillCommandWork(impl_->geometry.target, std::span(lanes).first(items.size()), plan.layer,
                                     plan.passes - plan.pass),
                  impl_->model.expertStore(), reads);
  std::unique_ptr<ModelBatchTicket> ticket;
  if (encodes.empty()) {
    ticket = std::make_unique<DeferredMetalTicket>(submit({}), std::move(finish), std::move(count));
  } else {
    // The images' encodes, seconds of GPU work on a small GPU, run as a
    // command of their own, and the command is submitted once they have
    // completed. So they are timed apart, and the scheduler leaves their time
    // out of the time it sizes later prefill commands by
    // (Scheduler::complete); and they hold up no Neural Engine wait: Metal
    // fails an event wait unmet 5 s after its queue reached it, which it
    // does for the command's first wait, if no host step comes before it, as
    // the command is submitted, whatever work runs ahead of it
    // (MetalBackend.hpp, EventStep).
    ticket = std::make_unique<DeferredMetalTicket>(impl_->backend.submitCommandAsync(encodes.command(), completion),
                                                   submit, std::move(finish), std::move(count));
  }
  // While the GPU runs it, each lane's lookup index takes its chunk's tokens.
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
  auto planned = AwakeClock::now();
  impl_->requireCommand(plan, items);
  validatePlan(plan, items, WorkKind::Decode);
  if (plan.decodeStage != DecodeStage::Regular) {
    impl_->dropDraftAhead();
    return impl_->submitInitialSelection(items, std::move(completion));
  }
  // A cycle that continues the last one's tail finds its draft layers run
  // (encodeDraftAhead); any other waits for that tail before it writes what
  // the tail reads.
  const Impl::DraftLayers layers =
      impl_->continuesDraftAhead(items) ? Impl::DraftLayers::RanAhead : Impl::DraftLayers::Run;
  if (layers == Impl::DraftLayers::Run)
    impl_->backend.settleTail();

  const uint32_t width = static_cast<uint32_t>(items.size());
  std::vector<Impl::DecodeLaneResult> lanes(width);
  std::array<Impl::Request *, kLaneCount> requests{};
  std::array<uint64_t, kLaneCount> logicalPositions{};
  std::array<uint32_t, kLaneCount> maximumRetained{}, depths{}, holds{};
  std::vector<Impl::LaneProposals> proposals(width);
  std::vector<std::vector<float>> curves(width);
  // A cycle with a constrained lane waits for the host's masks between its
  // commands (ConstrainedDecodeTicket).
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
    if (Impl::samplingEnabled(entry)) {
      Impl::stageSamplingCycle(entry);
      impl_->uploadSamplingUniforms(entry, lane);
    }
    // Its tree and host chain, as deep as the rows past its anchor it could
    // retain whatever the step's rows (its output left, at most a verify
    // block), so that the tree's estimates size the next cycle's
    // (keepChances), and no more of its rows, nor of its chances of the
    // cycle's rows, than that depth past its anchor. Under --verify-rows all
    // its output left sizes nothing, as in 1.6.2: a cycle runs as it would
    // with more output left and retains no more than is left, so that an
    // answer under a lower output limit starts one under a higher, bit for
    // bit. Under a thinking budget whose end is not due, no deeper than the
    // thinking it has left: the cutoff's row selects the end whatever its
    // rows below propose.
    const ops::SamplingPolicy policy = Impl::samplingPolicy(entry);
    const std::optional<ops::ThinkingCutoff> &cutoff = policy.thinkingCutoff;
    const uint32_t left = impl_->verifyBudget ? remaining : kDecodeRows;
    depths[lane] = std::min({left, kDecodeRows, cutoff && cutoff->row ? cutoff->row + 1 : kDecodeRows}) - 1;
    proposals[lane] = impl_->proposeChain(entry, item, lane, policy, depths[lane], width == 1);
    // A cycle's sample is of its rows, not of the wait that chose their chain.
    planned += proposals[lane].waited;
    curves[lane] = impl_->laneCurve(entry, proposals[lane], depths[lane]);
    // The rows the lane holds: its anchor and its tree to its depth, or, for
    // a forced chain, which grows no tree beside it, and for any host chain
    // of a model loaded without a draft, the chain.
    holds[lane] = 1 + (proposals[lane].forced || impl_->noDraft ? std::min(proposals[lane].chain, depths[lane])
                                                                : depths[lane]);
    requests[lane] = &entry;
    logicalPositions[lane] = item.logicalPosition;
  }
  // The cycle's rows, which every one of its commands lays out alike.
  const StepCosts::Choice choice = impl_->chooseStep(curves, std::span(holds).first(width),
                                                     std::span(logicalPositions).first(width), constrained,
                                                     plan.cycleBoundMilliseconds);
  ops::StepRows step = choice.step;
  const std::span<Impl::Request *const> entries(requests.data(), width);
  // A plain step runs no draft: the host lays its rows out, and the step is
  // the rows it laid (a floor leaves a lane's chain short of them).
  if (impl_->plainRows) {
    step.rows = impl_->layOutPlainRows(entries, std::span(proposals).first(width), std::span(depths).first(width),
                                       step, choice.floor);
  }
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
                                  .floor = choice.floor});
  }
#endif
  for (uint32_t lane = 0; lane < width; ++lane) {
    const ModelBatchItem &item = items[lane];
    Impl::Request &entry = *requests[lane];
    const uint32_t remaining = entry.maxNewTokens - entry.generatedTokens;
    Impl::DecodeLaneResult &laneResult = lanes[lane];
    laneResult.request = &entry;
    laneResult.currentAnchor = *entry.pendingToken;
    // At most the rows the step may give the lane: its cap, and the step's
    // rows past a row of each other lane.
    laneResult.maximumRetained = std::min({remaining, step.laneCap, step.rows - (width - 1)});
    laneResult.forcedChain = proposals[lane].forced;
    if (const auto cutoff = Impl::samplingPolicy(entry).thinkingCutoff) {
      laneResult.endDrafts = cutoff->replacedProposals();
      laneResult.ownSelections = std::min(cutoff->row, ExecutionLimits::targetVerifyRows);
    }

    // Its verify path's tokens the CPU knows: its anchor, then its host
    // chain as far as the step's rows may reach along it, but a proposal
    // head's, which the GPU drafts.
    std::array<uint32_t, kDecodeRows> path{*entry.pendingToken};
    const uint32_t chain =
        proposals[lane].head ? 0 : std::min({proposals[lane].chain, depths[lane], step.laneCap - 1});
    std::copy_n(contents<uint32_t>(impl_->decodeArena->get(lane, DecodeTensor::ChainTokens), "chain tokens"), chain,
                path.begin() + 1);
    impl_->prepareDecodeLane(entry, item, lane, std::span(path).first(1 + chain), layers);
    if (!impl_->plainRows || impl_->noDraft)
      impl_->prepareDecodeCapture(entry, item, laneResult);
    maximumRetained[lane] = laneResult.maximumRetained;
  }

  // The draft's part, or a proposal head's chains, none on a plain step
  // without a head lane.
  CommandGraph draft = impl_->newGraph(Impl::GraphSite::DecodeDraft);
  if (!impl_->plainRows)
    impl_->encodeDraftBatchGraph(draft, entries, {logicalPositions.data(), width}, {depths.data(), width},
                                 proposals, step, choice.floor, layers);
  else if (impl_->noDraft)
    impl_->encodeHeadChains(draft, entries, items, proposals);
  if (!draft.dispatches().empty())
    impl_->recordGraph(Impl::GraphSite::DecodeDraft, draft);
  std::shared_ptr<SpilledKvReads> reads = impl_->decodeReads(items);
  // The weights it reads on demand and the spilled K/V its reads bring.
  WorkCount count({}, impl_->model.expertStore(), reads);
  if (constrained) {
    // A constrained cycle a streamed-expert target's line sized gives its
    // constrained line a sample (finalizeDecode).
    return std::make_unique<Impl::ConstrainedDecodeTicket>(
        *impl_, std::move(lanes), items, std::move(reads), draft, step, std::move(count),
        impl_->costLine && !impl_->forcedStep ? std::optional(planned) : std::nullopt, std::move(completion));
  }
  // The cycle is one command in two parts (MetalBackend::submitCommandPartsAsync):
  // the draft's goes to the GPU as it is, and the target's, its forward and
  // the verify's commit, is built, validated and encoded while the GPU runs
  // the draft: Qwen3.6-35B-A3B's one-lane draft takes 2.35 ms of GPU and its
  // target's part 0.29 ms of host (its graph 0.12, its preparation 0.03, its
  // encoding 0.14; M5 Max, 2K), which a command built whole spent before the
  // GPU started: 0.28 ms a cycle, 1.7% of a one-lane cycle and 0.9% of a
  // four-lane one, and 1.0% to 0.4% of Qwen3.8-27B's. The target's part
  // writes no buffer the draft's part reads as it is built: every input the
  // CPU makes is written above (prepareDecodeLane), before the draft's part
  // goes, but its selection's thinking cutoff tokens, which the selection
  // writes as it is encoded (ops::SamplingBuffers::cutoffTokens). Where it
  // cannot be built the draft's part has run alone, which wrote the cycle's
  // own rows of the decode arena and nothing a lane keeps.
  CommandGraph target = impl_->newGraph(Impl::GraphSite::DecodeTarget);
  const auto targetPart = [&] {
    impl_->targetModel->startVerifyReads();
    impl_->encodeBatchVerifyInput(target, step, impl_->anchorPositions(entries, items));
    impl_->encodeBatchEmbedding(target, DecodeTensor::InputTokens,
                                impl_->decodeArena->lanesRows(TargetTensor::Hidden0, width), width, step.rows);
    impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);
    impl_->encodeVerifyCommit(target, entries, items, {maximumRetained.data(), width}, step);
    impl_->recordGraph(Impl::GraphSite::DecodeTarget, target);
    return target.command();
  };

  std::vector<ModelBatchItem> copiedItems(items.begin(), items.end());
  Impl *impl = impl_.get();
  // A cycle the costs chose, with no constrained lane, gives the cost of
  // passes over history a sample, and one a streamed-expert target's line
  // sized its line, constrained or not (finalizeDecode).
  const bool samples = !impl_->forcedStep && (impl_->costLine || (impl_->stepCosts && !constrained));
  auto finish = [impl, lanes = std::move(lanes), reads, items = std::move(copiedItems), step,
                 planned = samples ? std::optional(planned) : std::nullopt,
                 constrained](CommandTiming timing) mutable {
    return impl->finalizeDecode(lanes, items, timing, *reads, step, planned, constrained);
  };
  // A plain step's command is the target's alone, after its head chains
  // where it drafts any, and has no tail.
  if (impl_->plainRows) {
    CommandTicket command =
        draft.dispatches().empty()
            ? impl_->backend.submitCommandAsync(targetPart(), std::move(completion))
            : impl_->backend.submitCommandPartsAsync(draft.command(), targetPart, std::move(completion));
    return std::make_unique<DeferredMetalTicket>(std::move(command), std::move(finish), std::move(count));
  }
  // Its tail: the next cycle's draft layers, which the GPU runs while the
  // host takes this cycle's results and plans the next (encodeDraftAhead).
  // A cycle of the same lanes continues it: on the 48 GB M5 Pro the GPU
  // otherwise stood 0.25-0.27 ms a cycle between a verify's end and the next
  // draft's start, and on an M5 Max 0.31-0.34 ms (Qwen4-35B-A3B, one lane).
  CommandGraph tail = impl_->newGraph(Impl::GraphSite::DecodeAhead);
  const auto tailPart = [&] {
    impl_->encodeDraftAhead(tail, entries, std::span(logicalPositions).first(width));
    impl_->recordGraph(Impl::GraphSite::DecodeAhead, tail);
    return tail.command();
  };
  CommandTicket command =
      impl_->backend.submitCommandPartsAsync(draft.command(), targetPart, std::move(completion), tailPart,
                                             layers == Impl::DraftLayers::RanAhead);
  if (const uint64_t follows = impl_->backend.tailFollows()) {
    Impl::DraftAhead next{.follows = follows};
    for (const Impl::Request *entry : entries)
      next.lanes.push_back({.request = entry->id, .stateLane = entry->stateLane});
    impl_->draftAhead = std::move(next);
  }
  return std::make_unique<DeferredMetalTicket>(std::move(command), std::move(finish), std::move(count));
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
  if (!cell || cell > layout.target.runningCellBytes())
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
Runtime::finishReply(uint64_t requestId, const std::function<void(uint64_t)> &fund) {
  if (!stagedReply(requestId))
    return {};
  // The decode ticket has drained, but a speculative next draft may
  // still read the departing lane's rings.
  impl_->dropDraftAhead();
  auto draft = std::exchange(impl_->replyDraft, {});
  auto &entry = impl_->request(requestId);
  impl_->releaseLane(entry);
  entry.resident = false;
  return impl_->states.saveReply(draft->cell.stateBase, draft->window, draft->lengths, fund);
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
  if (impl_->aneFfn && !impl_->aneFfn->splits(limits.minimumUnitRows))
    limits.minimumUnitRows = 1;
  return limits;
}

CommandWork Runtime::prefillWork(std::span<const PrefillLane> lanes, uint32_t first, uint32_t passesLeft) const {
  return impl_->prefillWork(lanes, first, passesLeft);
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

// The staging is the prompts', whichever request holds it, so also for a
// request the runtime has not begun, as the engine places a fresh start
// before it begins it.
uint64_t Runtime::stagingShortfall(uint64_t, uint32_t pages) const {
  return impl_->historyStream ? impl_->historyStream->shortfallBytes(pages) : 0;
}

uint64_t Runtime::hotFloorBytes(uint32_t lanes) const {
  return impl_->blockCache ? impl_->blockCache->floorBytes(lanes) : 0;
}

// A request the runtime has not begun waits for its floor too, as the
// engine places a fresh start before it begins it.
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

// A prompt reads its spilled history through the staging, a decode through
// the hot block cache: the floor a decoding lane takes replaces the staging
// once no prompt holds it, so a lane never holds both (the memory plan
// counts the larger of the two). The staging holds nothing between
// prompts, and a next prompt allocates it again as it streams; the hot
// block cache keeps its blocks. The staging is the prompt's from its
// reservation on, also when its growth is refused: the reclaim that funds a
// retry spares it (Impl::stagingHeld). It stays the other prompts' it was
// reserved for, whose commands between their passes stream into it.
ModelMemoryAdmission Runtime::reserveSpilledReads(uint64_t requestId, SpilledReadNeed need) {
  const uint32_t lane = residentLane(requestId);
  if (need.kind == WorkKind::Prefill)
    return impl_->historyStream ? impl_->reserveStaging(requestId, need.pages) : ModelMemoryAdmission{.ok = true};
  if (!impl_->blockCache) return {.ok = true};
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
  // Initial-mask replies can race resource preemption. They belong to the
  // host continuation, not the released device state.
  if (entry.constraint != ConstraintMode::TokenMask || !acceptsMask ||
      !entry.maskWords.empty()) {
    throw std::logic_error("request is not waiting for a token mask");
  }
  const uint32_t maskWords = impl_->geometry.maskWords();
  // A verify mask's rows are those its request asked for; an initial mask
  // has one.
  const uint64_t expected = uint64_t{std::max(entry.verifyMaskRows, 1U)} * maskWords;
  // The native loop matches each response's word count to its request.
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
  // Its grammar's forced tokens: pairs of a mask row and a vocabulary token,
  // the rows ascending.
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
  if (HeadDraftCounts &counts = found->second.headCounts; (counts.drafted || counts.judged) && !found->second.warmup) {
    counts.requests = 1;
    impl_->headTotals.add(counts);
    logLine("MTP · request ", requestId, counts.describe(impl_->targetModel->headDraftDepth()));
  }
  if (const Impl::Request &entry = found->second; impl_->organs && !entry.warmup && !entry.organStart.empty())
    impl_->endOrganRequest(requestId, entry);
  impl_->releaseImages(found->second);
  if (found->second.resident)
    impl_->releaseLane(found->second);
  impl_->requests.erase(found);
  impl_->releaseLeftStaging();
}

namespace {

// The warmups whose lanes take request ids, each a range of its own: the
// most lanes' ids, a lane's each, from the top of the id space down, past
// those the server gives (it numbers its requests from 1). No range overlaps
// another, so that no warmup's lane takes another warmup's id, whichever
// lanes outlive the warmup that began them.
enum class WarmupRequests : uint64_t { Prefill = 1, DecodeBatch, DecodeSteps, DecodePreparation, StateRestore };
constexpr uint64_t kWarmupRange = ExecutionLimits::maximumBatchWidth;

// The request id of a warmup's lane `lane`.
constexpr uint64_t warmupId(WarmupRequests requests, uint32_t lane = 0) noexcept {
  return std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(requests) * kWarmupRange + lane;
}
static_assert(warmupId(WarmupRequests::Prefill, kWarmupRange - 1) < std::numeric_limits<uint64_t>::max() &&
                  warmupId(WarmupRequests::DecodeBatch, kWarmupRange - 1) < warmupId(WarmupRequests::Prefill),
              "each warmup's range lies below the one before it");

// A warmup step whose lane failed (a row or logit that is not finite) fails
// the warmup there, with the lane's reason.
void requireLanesSucceeded(std::span<const ModelStepResult> results) {
  for (const ModelStepResult &result : results)
    if (!result.failure.empty())
      throw std::runtime_error(result.failure);
}

// A warmup request's pages, block by block: block b takes the runway's pages
// from b x blockPages (ExecutionLimits::runwayPages), its base page and then
// its window unit's.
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

// The pages of a decode warmup's or a step measurement's lane `lane`, its
// `laneBlocks` blocks after the lanes' before it from the decode warmup block
// (ExecutionLimits::decodeWarmupBlock).
WarmupPages decodeLanePages(uint32_t lane, uint32_t laneBlocks, uint32_t blockPages) {
  WarmupPages pages;
  for (uint32_t block = 0; block < laneBlocks; ++block)
    pages.add(ExecutionLimits::decodeWarmupBlock + lane * laneBlocks + block, blockPages);
  return pages;
}

// Warmup runs on the startup runway the engine's KV pool allocated for a
// runtime of `lanes` lanes (ExecutionLimits::runwayPages), whose pages its
// caller holds while it runs (engine::KvPool::RunwayHold); it never
// allocates KV.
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

// A warmup request's batch item. Each warmup residency keeps one page list,
// so its revision stays 1.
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
  // Teacher-force a valid input so EOS selected by synthetic prefill cannot
  // prevent the warmup from exercising the real draft/verify/commit graph.
  while (anchor < impl_->geometry.target.vocabularySize &&
         isStopToken(impl_->geometry, anchor))
    ++anchor;
  if (anchor >= impl_->geometry.target.vocabularySize)
    throw std::logic_error("decode warmup has no non-terminal input token");
  auto &entry = impl_->request(requestId);
  entry.warmup = true;
  entry.pendingToken = anchor;
  entry.generatedTokens = 0;
  // In its lookup index too, the forced anchor replaces the one its prompt
  // selected.
  entry.lookup = LookupIndex();
  entry.lookup.append(entry.tokens);
  entry.lookup.append({&anchor, 1});
}

void Runtime::beginWarmupLanes(ModelRequest request, std::span<const ModelBatchItem> items) {
  const auto width = static_cast<uint32_t>(items.size());
  // The prompts, and the items that read them, live as long as each other.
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
  // The target layout's relative attention variants, where it has them, else
  // each attention layer's variant of paged attention.
  const std::vector<ops::RelativeAttentionVariant> relative = std::visit(
      [](const auto &layout) {
        const auto variants = layout.relativeAttention();
        return std::vector<ops::RelativeAttentionVariant>(variants.begin(), variants.end());
      },
      impl_->geometry.layout);
  std::vector<ops::AttentionVariant> paged;
  const QwenTargetGeometry &target = impl_->geometry.target;
  for (uint32_t layer = 0; relative.empty() && layer < target.kvLayout.attentionLayers; ++layer)
    if (std::find(paged.begin(), paged.end(), target.attentionVariant(layer)) == paged.end())
      paged.push_back(target.attentionVariant(layer));
  return impl_->operators.activationsDescription(target.kvLayout, target.attentionQueryHeads, contextTokens, paged,
                                                 relative);
}

WarmupStepResult Runtime::warmupPrefill(uint32_t rows) {
  if (!rows || rows > kPrefillRows)
    throw std::invalid_argument("invalid prefill warmup row count");
  // No warmup encodes an image, as a prompt with one does: a model's first
  // image created its tower's pipelines while serving. So the first prefill
  // warmup of a model with vision also creates, encoding none, those an
  // image of any size encodes with (ops::ImageEncoder::preparePipelines):
  // once for the runtime, and before the warmup's lane allocates its state,
  // by when the encoder and the buffers the preparation makes are freed.
  if (!impl_->preparedVision && impl_->model.descriptor.hasVision()) {
    ops::ImageEncoder::preparePipelines(impl_->backend, impl_->model.vision.tensors);
    impl_->preparedVision = true;
  }
  constexpr uint64_t id = warmupId(WarmupRequests::Prefill);
  double wallSeconds = 0.0;
  std::vector<WarmupLaneResult> lanes;
  std::vector<uint32_t> warmupPrompt(rows, 0);
  ModelRequest request;
  request.id = id;
  request.prompt = warmupPrompt;
  request.maxNewTokens = 16;
  beginColdRequest(request, 0);
  try {
    WarmupPages pages;
    for (uint32_t block = 0; block < (rows + kv::kPageTokens - 1) / kv::kPageTokens; ++block)
      pages.add(block, impl_->kvPages.layout().blockPages());
    requireRunwayPages(impl_->kvPages, pages, impl_->geometry.target.lanes);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{id, rows}},
                   .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = warmupItem(id, 0, rows, pages);
    item.inputTokens = request.prompt;
    const auto phaseStart = AwakeClock::now();
    const std::unique_ptr<ModelBatchTicket> ticket = prefillAsync(plan, std::span<const ModelBatchItem>(&item, 1), {});
    auto result = ticket->wait();
    wallSeconds = std::chrono::duration<double>(AwakeClock::now() - phaseStart).count();
    requireLanesSucceeded(result);
    if (result.size() != 1 || result[0].consumedPromptTokens != rows) {
      throw std::runtime_error("prefill warmup result mismatch");
    }
    lanes.push_back({std::move(result[0]), impl_->request(id).pendingToken,
                     impl_->states.metadata(0).lengths.targetTokens});
    // A restored lane's first chunk begins with its draft rebuild, which no
    // other command runs, and a start's restore warmup may be memory-limited,
    // as a 16 GB Mac's is: so each prefill warmup creates the rebuild's
    // pipelines on its lane. Without them the 35B's first cached prefix on
    // the 10-core M4 created two, 15 ms cold.
    impl_->prepareDraftRebuild(0, std::min(rows, ExecutionLimits::draftContextTokens));
    // No warmup captures a state inside its chunk, as a prompt does at a
    // cached boundary inside one: Flash-Next's first such request created
    // ngram_embedding_history while serving (0.6 ms warm on the 48 GB
    // M5 Pro), and a restore after the other warmups the codec's
    // state_quantize and state_dequantize (0.13 and 0.11 ms). So each prefill
    // warmup also creates, without running them, what such a capture runs
    // on its lane and the codec.
    impl_->prepareInsideCapture(0);
    // A chunk's kernels follow its history, as a verify's do, and this one's
    // has none: past 2,048 tokens Flash-Next's indexer selects a prompt's
    // blocks by kernels a verify does not run (its rows select by their
    // paths'), and its first longer prompt created block_indexer_score and
    // block_indexer_select while serving (0.14 ms each on the 64 GB M5 Pro).
    // So each prefill warmup also creates the pipelines of its chunk after the
    // longest history.
    impl_->prepareLongestPrefill(impl_->request(id), rows);
    end(id);
  } catch (...) {
    end(id);
    throw;
  }
  return {"real " + std::to_string(rows) +
              "-row KV target+draft prefill [M32]",
          wallSeconds, std::move(lanes)};
}

// Lanes of their own, which ignore the stop tokens and hold an answer of a
// verify block's rows a step, decode cycles of each of the step costs'
// points (StepCosts::steps), their rows forced and each verified, each timed
// from its plan to its results: a serving cycle's next waits for its tokens,
// so a cycle costs its host's work, its graph's and its results', and its
// GPU's. Each point's cost is the median of kReplays passes over every point,
// each from the lanes' prompts anew, a token each in one prefill command, and
// so over the same tokens and the experts they route, and each starting its
// points a pass's share further along, so that no point always runs first
// after the prompts: the first pass's first touch of a buffer or an expert's
// pages, and a cycle slowed by other work on the GPU (an app's rendering),
// move no point.
void Runtime::measureDecodeSteps(uint32_t width) {
  constexpr uint64_t firstId = warmupId(WarmupRequests::DecodeSteps);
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
    for (uint32_t lane = 0; lane < width; ++lane)
      if (impl_->requests.contains(firstId + lane))
        end(firstId + lane);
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

WarmupStepResult Runtime::warmupDecodeBatch(uint32_t width) {
  if (!std::ranges::binary_search(impl_->measuredLanes, width))
    throw std::invalid_argument("invalid decode warmup width");
  constexpr uint64_t firstId = warmupId(WarmupRequests::DecodeBatch);
  // Plan order is deliberately unrelated to state-lane order: DecodeArena
  // lanes follow the BatchPlan, while recurrent and KV state stay addressed
  // by each request's state lane, so plan lane k runs on state lane
  // lanes - 1 - k (QwenTargetGeometry::lanes) and batching never assumes lanes
  // 0..width-1.
  const auto stateLane = [&](uint32_t lane) { return impl_->geometry.target.lanes - 1 - lane; };
  // The kept tables are one start's, of the measured widths up to those it
  // warmed (Bootstrap: those its memory affords). A start that measures a lane
  // count, one it has no table for or every one where its check found the
  // tables stale, measures every width it warms and replaces the kept set,
  // remembered tables included (below). Its first decode warmup checks the
  // level of the tables it recalled: kReplays steps of its lane count's
  // largest after the warmup's own cycle (StepCosts::levelSteps), in its
  // lanes (StepCosts::kStale), which ignore the stop tokens as the
  // measurement's lanes do, so that no replay follows a lane's end.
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
    // The warmup's cycle and the check's replays, each at most a verify
    // block and its anchor.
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
    // A forced step of a draft's block a lane, within mostStepRows (a
    // streamed store's fewest whole rounds that hold an anchor a lane and a
    // draft's block): the cycle that creates the decode's kernels is the
    // run's coldest (a first cycle five times the next one tilted the costs'
    // lines below zero), and a forced step teaches nothing.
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
    // A verify's kernels follow its lanes' history, and these lanes' is
    // short: past 7.2K tokens Apple10's INT8 attention scores INT8 queries
    // (the 27B's first 10.7K-token request created attention_q8q_split
    // while serving, 97 ms on the 48 GB M5 Pro), and past 2,048 Flash-Next's
    // indexer selects blocks. Each choice has one threshold, so each decode
    // warmup also creates the pipelines of its verify after the longest
    // history.
    std::vector<Impl::Request *> entries;
    for (uint32_t lane = 0; lane < width; ++lane) entries.push_back(&impl_->request(firstId + lane));
    impl_->prepareLongestVerify(entries);
    // A reply's state is captured in decode at the page its retained rows
    // reach, by a fold no prompt or warmup cycle runs.
    impl_->prepareCapturePipelines(0, stateLane(0));
    std::vector<uint64_t> positions(width);
    for (uint32_t lane = 0; lane < width; ++lane) {
      positions[lane] = 1 + decoded[lane].outputTokens.size() - decoded[lane].outputTokensWithoutKv;
      lanes.push_back({std::move(decoded[lane]),
                       impl_->request(firstId + lane).pendingToken,
                       impl_->states.metadata(stateLane(lane)).lengths.targetTokens});
    }
    // Every other step of the width after the lanes' short history, which
    // the cycle above and the longest verify's do not create (a start that
    // measures no step, under --verify-rows all, or recalls its costs).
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
  if (stale)
    impl_->stepCosts->forget();
  // The steps' costs, which no earlier start of this model and build on this
  // Mac measured and remembered (or whose level a check found stale), for
  // later starts. The first a start measures replaces the kept set: every
  // table goes, and the widths it warmed before this one are measured too.
  const auto measure = [&](uint32_t lanes) {
    measureDecodeSteps(lanes);
    logLine("Decode step costs of ", lanes, lanes == 1 ? " lane" : " lanes", " measured: ",
            impl_->stepCosts->text(lanes));
    if (impl_->rememberStepCosts)
      impl_->rememberStepCosts(lanes, impl_->stepCosts->text(lanes));
  };
  if (impl_->stepCosts && !impl_->stepCosts->measured(width)) {
    if (!std::exchange(impl_->measuredSteps, true)) {
      impl_->stepCosts->forget();
      // Every width an earlier start of any lanes may have kept.
      for (uint32_t lanes = 1; lanes <= ExecutionLimits::maximumBatchWidth && impl_->forgetStepCosts; ++lanes)
        impl_->forgetStepCosts(lanes);
      for (const uint32_t lanes : impl_->measuredLanes)
        if (lanes < width)
          measure(lanes);
    }
    measure(width);
  }
  return {"real B" + std::to_string(width) + " draft/verify/commit decode",
          wallSeconds, std::move(lanes)};
}

// One cold request of a token on the last state lane, on the pages of a
// decode warmup's first lane (decodeLanePages), whose buffers every lane of
// `width` binds (Impl::prepareDecodeWidth): a lane's memory, whatever the
// width, and no step run.
WarmupStepResult Runtime::prepareDecodeBatch(uint32_t width) {
  if (!width || width > impl_->geometry.target.lanes)
    throw std::invalid_argument("invalid decode preparation width");
  constexpr uint64_t id = warmupId(WarmupRequests::DecodePreparation);
  const auto started = AwakeClock::now();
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
    impl_->prepareDecodeWidth(impl_->request(id), warmupItem(id, 1, 0, pages), width);
    impl_->prepareCapturePipelines(0, impl_->geometry.target.lanes - 1);
    const double seconds = std::chrono::duration<double>(AwakeClock::now() - started).count();
    logLine("Decode pipelines of ", width, width == 1 ? " lane" : " lanes", " created without a warmup step, in ",
            seconds, " s");
    end(id);
    return {"B" + std::to_string(width) + " decode pipelines, no step run", seconds, {}};
  } catch (...) {
    end(id);
    throw;
  }
}

WarmupStepResult Runtime::warmupCompositeStateRestore() {
  constexpr uint64_t id = warmupId(WarmupRequests::StateRestore);
  constexpr uint32_t prefixTokens = 2 * kv::kPageTokens;
  constexpr uint32_t suffixTokens = kDecodeRows;
  constexpr uint32_t promptTokens = prefixTokens + suffixTokens;
  std::vector<uint32_t> warmupPrompt(promptTokens, 2);
  ModelRequest request;
  request.id = id;
  request.prompt = warmupPrompt;
  request.maxNewTokens = 8;
  std::shared_ptr<const CompositeState> cachedState;
  // The restore moves the state to another state lane, where the runtime has
  // more than one.
  const uint32_t restoredLane = std::min<uint32_t>(1, impl_->geometry.target.lanes - 1);
  double wallSeconds = 0.0;
  beginColdRequest(request, 0);
  try {
    // Deliberately non-contiguous physical ids exercise page-table lookup.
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

    // Continue from committed KV history. This prefill teacher-forces the
    // suffix's kDecodeRows tokens, then the real speculative cycle overwrites
    // its speculative page suffix and advances only the accepted commit length.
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
  return {impl_->states.actualAllocatedBytes(), impl_->prefillArena->bytes() + target.prefill,
          impl_->decodeArena->bytes() + target.decode, impl_->states.stagingBytes()};
}

void Runtime::setAneFfn(ops::AneFfn *split) {
  impl_->aneFfn = split;
  impl_->limits = splash::model::commandLimits(impl_->geometry, split ? split->minimumRows() : 0);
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
  if (impl_->organs) {
    try {
      result.organs = impl_->organTelemetry();
    } catch (...) {
      // A status without its organs, rather than none.
    }
  }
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
  // A prefill arena holds no state cell, so either state format sizes it.
  const PrefillArena arena(backend, RuntimeGeometry::from(model, format, ops::GdnStateFormat::Float32),
                           operators);
  const QwenTargetPrefillBuffers buffers = prefillBuffers(arena, 0);
  use(buffers.ffn(), buffers.hidden);
}

namespace {

// The lane state of a model of `descriptor` in `stateFormat` and the arenas
// of its geometry `without` sharded selection's scratch or `with` it, as
// `sharded`, and the bytes that scratch adds to the arenas without it.
ModelMemoryPlan memoryPlanOf(const ModelDescriptor &descriptor, ops::GdnStateFormat stateFormat,
                             const RuntimeGeometry &without, const RuntimeGeometry &with, bool sharded,
                             const ops::ExecutionPlans &operators) {
  CompositeStateLayout states = descriptor.stateLayout;
  states.target.format = stateFormat;
  const RuntimeGeometry &geometry = sharded ? with : without;
  const uint64_t tables = decodePageTableBytes(geometry, 1);
  return {states.laneBytes(),
          plannedPrefillBytes(geometry, operators),
          plannedDecodeBytes(geometry, operators),
          geometry.target.lanes,
          tables,
          decodePageTableBytes(geometry, geometry.target.kvLayout.blockPages()) - tables,
          geometry.target.shardedSelection,
          plannedDecodeBytes(with, operators) - plannedDecodeBytes(without, operators)};
}

} // namespace

ModelMemoryPlan plannedRuntimeMemory(const LoadedModel &model,
                                     const ops::ExecutionPlans &operators,
                                     kv::Format kvFormat,
                                     ops::GdnStateFormat stateFormat, StreamedParts parts, uint32_t lanes,
                                     bool shardedSelection) {
  requireCompatibleModel(model);
  const auto geometry = [&](bool sharded) {
    return RuntimeGeometry::from(model, kvFormat, stateFormat, parts, lanes, sharded);
  };
  return memoryPlanOf(model.descriptor, stateFormat, geometry(false), geometry(true), shardedSelection, operators);
}

ModelMemoryPlan plannedRuntimeMemory(const ModelDescriptor &descriptor, const QwenTargetGeometry &target,
                                     const ops::ExecutionPlans &operators, kv::Format kvFormat,
                                     ops::GdnStateFormat stateFormat, StreamedParts parts, uint32_t lanes,
                                     bool shardedSelection) {
  const auto geometry = [&](bool sharded) {
    return RuntimeGeometry::from(descriptor, descriptor.draft, target, kvFormat, stateFormat, parts, lanes, sharded);
  };
  return memoryPlanOf(descriptor, stateFormat, geometry(false), geometry(true), shardedSelection, operators);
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

std::span<const uint16_t> RuntimeInstrumentation::lastCapturedRows(const Runtime &runtime, uint32_t chunk) {
  const MetalBuffer captured = runtime.impl_->prefillArena->get(PrefillTensor::Captured, chunk);
  return {contents<uint16_t>(captured, "captured target rows"), captured.sizeBytes() / sizeof(uint16_t)};
}

std::span<const uint32_t> RuntimeInstrumentation::lastTargetPositions(const Runtime &runtime, uint32_t chunk) {
  const MetalBuffer positions = runtime.impl_->prefillArena->get(PrefillTensor::TargetPositions, chunk);
  return {contents<uint32_t>(positions, "target RoPE positions"), positions.sizeBytes() / sizeof(uint32_t)};
}

// The selector's buffers (Impl::encodeDraftBatchGraph): its candidates and
// unary scores a lane's positions after another's, its edge tables after room
// for the most shard partials (draft_select_edges), its trees a verify block a
// lane.
RuntimeInstrumentation::DraftLattice RuntimeInstrumentation::lastDraftLattice(const Runtime &runtime, uint32_t lane,
                                                                              uint32_t lanes) {
  constexpr uint64_t positions = SPLASH_DRAFT_PROPOSAL_TOKENS, candidates = SPLASH_DRAFT_CANDIDATES;
  if (!lanes || lane >= lanes || lanes > kLaneCount) throw std::invalid_argument("invalid draft lattice lane");
  const DecodeArena &arena = *runtime.impl_->decodeArena;
  const uint64_t cells = positions * candidates, table = cells * candidates;
  const auto *ids = contents<uint32_t>(arena.all(DecodeTensor::Candidates), "draft candidates") + lane * cells;
  const auto *unary = contents<float>(arena.all(DecodeTensor::Unary), "draft unary scores") + lane * cells;
  const auto *edges = contents<float>(arena.all(DecodeTensor::TopPartialValues), "draft edges") +
                      lanes * positions * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * candidates + lane * table;
  const auto *next = contents<float>(arena.all(DecodeTensor::DraftTreeNext), "draft tree next") +
                     uint64_t{lane} * SPLASH_TARGET_VERIFY_ROWS * candidates;
  return {{ids, ids + cells}, {unary, unary + cells}, {edges, edges + table}, {next, next + candidates}};
}

uint32_t RuntimeInstrumentation::lastVerifyRows(const Runtime &runtime, uint32_t lane) {
  return runtime.impl_->laneRows(lane).rows;
}

uint32_t RuntimeInstrumentation::lastRetainedRows(const Runtime &runtime, uint32_t lane) {
  return *contents<uint32_t>(runtime.impl_->decodeArena->get(lane, DecodeTensor::RetainedRows), "retained rows");
}

uint32_t RuntimeInstrumentation::mostStepRows(const Runtime &runtime) { return runtime.impl_->mostStepRows; }

void RuntimeInstrumentation::forceStepRows(Runtime &runtime, std::optional<uint32_t> rows, float floor) {
  Runtime::Impl &impl = *runtime.impl_;
  if (rows && *rows > impl.geometry.target.stepRows())
    throw std::invalid_argument("a forced step holds at most a step's rows");
  impl.forcedStep.reset();
  // A model loaded without a draft takes a forced step of a row a lane, its
  // anchor's: the step no host chain reaches.
  if (rows)
    impl.forcedStep = Runtime::Impl::ForcedStep{
        .rows = *rows, .laneCap = impl.noDraft ? std::optional(1U) : std::nullopt, .floor = floor};
}

void RuntimeInstrumentation::skipDraft(Runtime &runtime, std::optional<uint32_t> laneRows) {
  Runtime::Impl &impl = *runtime.impl_;
  const uint32_t lanes = impl.geometry.target.lanes;
  if (laneRows && (!*laneRows || uint64_t{*laneRows} * lanes > impl.geometry.target.stepRows()))
    throw std::invalid_argument("a plain step takes 1 to a verify block's rows a lane, within a step's rows");
  // A model loaded without a draft runs plain steps whatever its rows.
  if (!impl.noDraft)
    impl.plainRows = laneRows;
  impl.forcedStep.reset();
  if (laneRows) impl.forcedStep = Runtime::Impl::ForcedStep{.rows = *laneRows * lanes, .laneCap = *laneRows};
}

void RuntimeInstrumentation::replaceTreeTokens(Runtime &runtime, uint64_t requestId,
                                               std::vector<std::pair<uint32_t, uint32_t>> tokens) {
  runtime.impl_->treeTokens[requestId] = std::move(tokens);
}

void RuntimeInstrumentation::redrawTree(Runtime &runtime, uint64_t requestId, float temperature, uint64_t noise) {
  if (!(temperature > 0.0F) || !std::isfinite(temperature))
    throw std::invalid_argument("a redrawn tree's temperature is not positive");
  runtime.impl_->treeDraws[requestId] = {temperature, noise};
}

void RuntimeInstrumentation::proposeHead(
    Runtime &runtime, std::function<std::vector<uint32_t>(std::span<const uint32_t>, uint32_t)> head) {
  runtime.impl_->syntheticHead = std::move(head);
}

HeadDraftCounts RuntimeInstrumentation::headTotals(const Runtime &runtime) { return runtime.impl_->headTotals; }

ops::CpuPrefill *RuntimeInstrumentation::cpuPrefill(const Runtime &runtime) {
  return runtime.impl_->targetModel->cpuPrefill();
}

ops::AneAttention *RuntimeInstrumentation::aneAttention(const Runtime &runtime) {
  return runtime.impl_->targetModel->aneAttention();
}

void RuntimeInstrumentation::planBlocks(Runtime &runtime, bool enabled) { runtime.impl_->blockPlans = enabled; }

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

std::vector<MetalBuffer> RuntimeInstrumentation::lanePageTables(const Runtime &runtime, uint64_t requestId) {
  const Runtime::Impl &impl = *runtime.impl_;
  const Runtime::Impl::LaneTables tables = impl.laneTables(impl.requests.at(requestId).stateLane);
  return {tables.pages.begin(), tables.pages.end()};
}

size_t RuntimeInstrumentation::imageEntries(const Runtime &runtime) {
  return runtime.impl_->imageRows.size();
}
#endif

} // namespace splash::model
