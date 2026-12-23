#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Vision.hpp"
#include "model/CommandCost.hpp"
#include "model/ElasticPool.hpp"
#include "model/StateTransfer.hpp"
#include "model/WeightMemory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash {
namespace metal {
class MetalBuffer;
} // namespace metal
namespace ops {
class AneFfn;
struct PrefillFfnBuffers;
} // namespace ops

namespace model {
class KvPageSources;
} // namespace model

enum class WorkKind : uint8_t { Prefill, Decode };

enum class DecodeStage : uint8_t {
  // Drafts and verifies.
  Regular,
  // A constrained request's prompt is done; it waits for, or holds, the mask
  // its first token is selected under.
  ApplyInitialMask,
};

[[nodiscard]] constexpr bool waitsForMask(DecodeStage stage) noexcept {
  return stage == DecodeStage::ApplyInitialMask;
}

// Values are the native request frame's constraint byte.
enum class ConstraintMode : uint8_t { None = 0, TokenMask = 1 };

// Request options, one bit each, as the native request frame's flags word
// carries them; a request with any other bit set is a request error.
enum RequestFlag : uint32_t {
  // Never select the model's stop tokens, so generation runs to its output
  // limit. Only unconstrained generation can carry it.
  RequestIgnoreEndOfSequence = 1U << 0,
  // While its thinking is open, never select the model's stop tokens: the
  // thinking ends only at its thinking budget's close or alsoEnds. A step
  // whose path selects either retains none of its rows past it, so no row
  // selected without the stop tokens after the thinking ended is kept. Only
  // unconstrained generation with a thinking budget can carry it (the native
  // protocol's bit 1 is kReturnProgressFlag).
  RequestStrictThinking = 1U << 2,
  // The model opens its thinking again after text: its thinking budget counts
  // every block it opens (ThinkingBudget::start). Only a request whose
  // thinking budget has a start can carry it.
  RequestThinkingReturns = 1U << 3,
  // The model's opening of its thinking is a message's header, which names
  // the message's recipient in its token before the last, a close every
  // header ends with (ThinkingBudget::start). Only a request that carries
  // RequestThinkingReturns and whose start holds 2 tokens or more can carry
  // it.
  RequestThinkingHeader = 1U << 4,
  // The request writes MTP-drafter training data of its prompt to the file
  // its frame names (ModelRequest::mtpDumpPath, model/MtpDump.hpp), and
  // neither reads nor writes the cache. Only a text request that is not a
  // score request can carry it (the native protocol's bit 5 is
  // kSpanFramesFlag).
  RequestMtpDump = 1U << 6,
};

inline constexpr uint32_t kRequestFlagBits = RequestIgnoreEndOfSequence | RequestStrictThinking |
                                             RequestThinkingReturns | RequestThinkingHeader | RequestMtpDump;
// The longest ec_dump path a request frame carries, in bytes.
inline constexpr uint32_t kMaximumMtpDumpPathBytes = 4096;
// The most prompt positions an ec_dump request may list (its hidden-only mode,
// ModelRequest::mtpDumpPositions).
inline constexpr uint32_t kMaximumMtpDumpPositions = 1U << 16;

// A request's token selection, its fields in the native request frame's
// order. The defaults are greedy selection with nothing changing the logits.
struct SamplingParameters final {
  // Zero selects greedily; sampling divides the logits by it.
  float temperature = 0.0F;
  float topP = 1.0F;
  // Sampling keeps the topK most likely tokens; 0 keeps every token, as does
  // a topK past the vocabulary.
  uint32_t topK = 0;
  // The sampling penalties, applied before greedy and sampled selection alike:
  // repetition scales the logits of prompt and output tokens, presence and
  // frequency lower those of output tokens. The defaults change nothing.
  float presencePenalty = 0.0F;
  float frequencyPenalty = 0.0F;
  float repetitionPenalty = 1.0F;
  // Sampling drops the tokens less likely than minP times the most likely
  // one, before top-k and top-p; 0 drops none.
  float minP = 0.0F;
  uint64_t seed = 0;

  bool operator==(const SamplingParameters &) const = default;

  // The first rule the parameters break, or none. A sampling temperature is
  // at least FLT_MIN: the kernels divide by it, and Metal flushes a subnormal
  // one to zero.
  [[nodiscard]] std::optional<std::string_view>
  validationError() const noexcept {
    const bool temperatureValid =
        temperature == 0.0F ||
        (std::isfinite(temperature) &&
         temperature >= std::numeric_limits<float>::min());
    if (!temperatureValid || !(topP > 0.0F && topP <= 1.0F) ||
        !(minP >= 0.0F) || minP > 1.0F) {
      return "sampling requires temperature 0 or at least FLT_MIN, top_p in "
             "(0,1] and min_p in [0,1]";
    }
    if (!(std::fabs(presencePenalty) <= 2.0F) ||
        !(std::fabs(frequencyPenalty) <= 2.0F) ||
        !std::isfinite(repetitionPenalty) || repetitionPenalty <= 0.0F) {
      return "sampling requires presence and frequency penalties in [-2,2] "
             "and a positive repetition penalty";
    }
    return std::nullopt;
  }

  // Greedy selection with nothing changing the logits, whatever the seed.
  [[nodiscard]] bool isNeutral() const noexcept {
    SamplingParameters neutral;
    neutral.seed = seed;
    return *this == neutral;
  }
};

// A request that generates inside a thinking block may select at most
// `tokens` thinking tokens, and a constrained one more until its grammar
// admits the end; the target then selects the `end` tokens in order, the
// last of which closes the block. Thinking also ends where the request
// selects that close or `alsoEnds` first, such as a tool call's opening that
// follows thinking directly; no other end token is either. Where `start` is
// not empty, the model opens its thinking itself with those tokens: a block
// is open from the output's start where the prompt ends with the last of
// them, and otherwise opens where the output begins with them all, and the
// budget ends with it. A model that opens its thinking again after text
// (RequestThinkingReturns) opens a block wherever the request selects their
// last, the block's kind, which may follow a name the model gives its
// message, and `tokens` counts the thinking of every block together. Once
// none is left and no block is open, the request never selects that token,
// so the model opens no other block. Where the opening is a message's header
// (RequestThinkingHeader), which every message opens with, recipient and
// all, a block opens only where the request's tokens, its prompt's then its
// output's, come to end with the whole header, and once none is left, the
// request never selects the header's recipient after the header's tokens
// before it: the model writes to another recipient, and its other messages
// open as before.
struct ThinkingBudget final {
  ThinkingBudget() = default;
  ThinkingBudget(uint32_t tokens, std::vector<uint32_t> end, uint32_t alsoEnds,
                 std::vector<uint32_t> start = {})
      : tokens(tokens), end(std::move(end)), alsoEnds(alsoEnds),
        start(std::move(start)) {}

  uint32_t tokens = 0;
  std::vector<uint32_t> end;
  uint32_t alsoEnds = 0;
  std::vector<uint32_t> start;

  // Why the target cannot end thinking with this budget: no end tokens, or
  // one before the last that would end thinking itself. Null when it can.
  [[nodiscard]] const char *unusable() const noexcept {
    if (end.empty())
      return "a thinking budget needs end tokens";
    if (std::any_of(end.begin(), end.end() - 1,
                    [&](uint32_t token) { return token == end.back() || token == alsoEnds; }))
      return "only the last thinking end token may end thinking";
    return nullptr;
  }

  bool operator==(const ThinkingBudget &) const = default;
};

// Immutable view of the fields a model needs to activate a sequence.  Engine
// priority and deadline policy deliberately do not cross this boundary.
struct ModelRequest final {
  uint64_t id = 0;
  std::span<const uint32_t> prompt;
  std::span<const struct ImageSpan> images;
  std::span<const uint8_t> imagePixels;
  uint32_t maxNewTokens = 0;
  SamplingParameters sampling;
  ConstraintMode constraint = ConstraintMode::None;
  // Nonempty selects score-only mode: prefill runs to completion, no token is
  // generated, and the raw final-position logits at these ids are returned in
  // ModelStepResult::scoreLogits. maxNewTokens must be zero.
  std::span<const uint32_t> scoreTokens{};
  // RequestFlag bits.
  uint32_t flags = 0;
  // The engine request's thinking budget; null for a request without one.
  const ThinkingBudget *thinkingBudget = nullptr;
  // Prompt tokens the lane takes from a cached state. Images that end at or
  // before it are neither staged nor encoded; their spans still place
  // rotary positions. Every image whose pixels the request omits ends there
  // (Engine::admit).
  uint32_t restoredTokens = 0;
  // Where a RequestMtpDump request writes its shard; empty without one.
  std::string_view mtpDumpPath{};
  // The prompt positions, ascending, whose final-normed hidden rows alone its
  // shard holds (model/MtpDump.hpp, version 2); none: every position's whole
  // record.
  std::span<const uint32_t> mtpDumpPositions{};
};

// One image in the prompt: the run of placeholder tokens it occupies (one per
// merged 2x2 patch group, row-major over the merged grid), the patch grid of
// the image's prepared pixels, in patches of the model's tower's side
// (ModelCapabilities::imagePatchPixels), the image's own pixels at its top
// left, before the padding to that grid (zero: the whole grid), and a 128-bit
// digest of that content. Placeholder token ids are identical for every
// image, so cache identity keys on the digest as well as the tokens. A span
// holds one frame, an image, or two, a video's temporal group, whose tower
// embeds each patch across both and pools its grid (ops::ImageGrid): its
// pixels are then both frames back to back, each the grid's, its tokens
// those of the pooled grid, and its digest that of both frames.
struct ImageSpan final {
  uint32_t offset = 0;
  uint32_t tokens = 0;
  uint32_t gridHeight = 0;
  uint32_t gridWidth = 0;
  uint64_t digestLo = 0;
  uint64_t digestHi = 0;
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;
  // The request holds none of the image's pixels: the prefix the model
  // restores must hold the image's rows. The engine asks for the pixels of
  // such an image past it before the request starts (Engine::awaitsPixels).
  bool pixelsOmitted = false;
  // The frames its pixels hold, and the pool of a video's group, its tower's
  // (ModelCapabilities::videoPool; 1 for an image).
  uint32_t frames = 1;
  uint32_t pool = 1;

  [[nodiscard]] uint32_t end() const noexcept { return offset + tokens; }
  [[nodiscard]] ops::ImageGrid grid() const noexcept {
    return {gridHeight, gridWidth, contentHeight, contentWidth, frames, pool};
  }
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return grid().pixelBytes(patchPixels);
  }
  // The pixel bytes the request carries for the image.
  [[nodiscard]] uint64_t carriedPixelBytes(uint32_t patchPixels) const noexcept {
    return pixelsOmitted ? 0 : pixelBytes(patchPixels);
  }
  // The same image in the same place, its pixels carried or not.
  [[nodiscard]] bool sameImage(const ImageSpan &other) const noexcept {
    return offset == other.offset && tokens == other.tokens && gridHeight == other.gridHeight &&
           gridWidth == other.gridWidth && digestLo == other.digestLo && digestHi == other.digestHi &&
           contentHeight == other.contentHeight && contentWidth == other.contentWidth && frames == other.frames &&
           pool == other.pool;
  }
  bool operator==(const ImageSpan &) const = default;
};

// The first rule a request's image spans break, or none: each covers a valid
// grid within the patch limit with one token per merged patch group, holds
// one frame or, where the model's tower pools a video's groups by
// `videoPool` (0 for a tower of images alone), two pooled by it, the runs
// are sorted, disjoint and inside the prompt, and the pixels are the
// grids' own of the images the request carries, in patches of
// `patchPixels` a side.
[[nodiscard]] inline std::optional<std::string_view>
imageSpansValidationError(std::span<const ImageSpan> spans, size_t promptTokens,
                          uint64_t pixelBytes, uint32_t patchPixels, uint32_t videoPool,
                          uint32_t merge = 2) noexcept {
  uint64_t previousEnd = 0;
  uint64_t gridPixelBytes = 0;
  for (const ImageSpan &span : spans) {
    const ops::ImageGrid grid = span.grid();
    if (span.frames != 1 && (!videoPool || span.frames != 2 || span.pool != videoPool))
      return "image span holds frames the model's tower does not take";
    if (span.frames == 1 && span.pool != 1)
      return "an image span of one frame is not pooled";
    if (!grid.valid(merge) || grid.patches() > ops::kMaximumImagePatches)
      return "image grid must span whole merged tokens a side and stay within the patch limit";
    if (span.tokens != grid.mergedTokens(merge))
      return "image span tokens must equal the merged grid size";
    if (uint64_t{span.contentHeight} > uint64_t{span.gridHeight} * patchPixels ||
        uint64_t{span.contentWidth} > uint64_t{span.gridWidth} * patchPixels)
      return "image content must lie inside its grid";
    const uint64_t end = uint64_t{span.offset} + span.tokens;
    if (span.offset < previousEnd || end > promptTokens) {
      return "image spans must be sorted, non-overlapping runs inside the "
             "prompt";
    }
    previousEnd = end;
    gridPixelBytes += span.carriedPixelBytes(patchPixels);
  }
  if (pixelBytes != gridPixelBytes)
    return "image pixels do not match the image grids";
  return std::nullopt;
}

// Immutable target-recurrent plus draft-context state.  Concrete model
// implementations own its buffers; the engine only pins and accounts it.
class CompositeState {
public:
  virtual ~CompositeState() = default;
  // Footprint retained by the cache. A cached state owns a private copy of
  // the lane's state; dropping the reference returns its buffers to the
  // model's pool, and idle-state reclaim frees them.
  [[nodiscard]] virtual uint64_t bytes() const noexcept = 0;
  [[nodiscard]] virtual uint64_t residentBytes() const noexcept { return bytes(); }
  // A RAM copy, not the disk tier's: what tells them apart where a state has
  // no bytes (CompositeStateLayout::slotPayloadBytes).
  [[nodiscard]] virtual bool resident() const noexcept { return residentBytes() == bytes(); }
  // Whether the disk tier can take this state's write at all: a RAM copy of
  // a model with a state tier.
  [[nodiscard]] virtual bool writable() const noexcept { return false; }
  // Whether the disk tier takes this state's write now: a writable copy, the
  // tier's state file takes writes, its limit holds a state's slot, and the
  // write budget admits a cache write (model::SlotFile::takesWrite), and for
  // offload() the tier holds the staging buffer its copy goes through. Of a
  // writable copy each depends on the tier alone, the same for every such
  // copy, so the cache asks one for all (StateCache::takesWrite).
  [[nodiscard]] virtual bool canOffload() const noexcept { return false; }
  [[nodiscard]] virtual bool canPersist() const noexcept { return canOffload(); }
  // Starts writing this state to the disk tier and returns the ticket that
  // carries its disk copy; the source is free as soon as the call returns.
  // A null ticket means that the disk quota cannot admit another state.
  [[nodiscard]] virtual std::unique_ptr<StateOffload>
  offload(std::function<void()>) const { return {}; }
  // Starts writing this state to the disk tier from its own buffers, for a
  // copy ahead of need of a state that stays in RAM: the buffers must stay
  // as they are until the ticket is ready. Null as for offload().
  [[nodiscard]] virtual std::unique_ptr<StateOffload>
  persist(std::function<void()>) const { return {}; }
  // On a disk copy in a persistent tier, keeps the label with its slot once
  // the write started before has landed (SlotFile::label). Nothing
  // otherwise.
  virtual void label(std::vector<std::byte>) const {}
};

enum class DraftBoundaryPurpose : uint8_t { Active, Materialization };

struct DraftCaptureSpan final {
  uint32_t begin = 0;
  uint32_t end = 0;
  bool resetDraftState = false;
};

struct DraftBoundaryPlan final {
  uint32_t boundary = 0;
  DraftBoundaryPurpose purpose = DraftBoundaryPurpose::Active;
  uint32_t captureBegin = 0;
};

struct DraftContextPlan final {
  uint32_t replayBegin = 0;
  uint32_t replayEnd = 0;
  std::vector<DraftCaptureSpan> captureSpans;
  std::vector<DraftBoundaryPlan> boundaries;
  // The first capture continues the restored draft ring: a non-zero replay
  // whose first boundary is within one draft window of it. Otherwise the
  // restore skips the ring.
  bool restoresDraftState = false;
};

struct DispatchDraftCaptureSpan final {
  uint32_t absoluteBegin = 0;
  uint32_t absoluteEnd = 0;
  uint32_t compactDestinationRow = 0;
  bool resetDraftState = false;
  uint32_t activeRows = 0;
  uint32_t materializationRows = 0;
};

struct DispatchDraftCapturePlan final {
  std::array<DispatchDraftCaptureSpan, 2> values{};
  uint32_t count = 0;

  [[nodiscard]] uint32_t size() const noexcept { return count; }
  [[nodiscard]] const DispatchDraftCaptureSpan &
  operator[](uint32_t index) const {
    return values.at(index);
  }
  [[nodiscard]] auto begin() const noexcept { return values.begin(); }
  [[nodiscard]] auto end() const noexcept { return values.begin() + count; }
};

// A replay from a non-zero boundary starts from the composite state restored
// there.
[[nodiscard]] DraftContextPlan
planDraftContext(uint32_t replayBegin, uint32_t replayEnd,
                 std::span<const uint32_t> materializationBoundaries);

[[nodiscard]] DispatchDraftCapturePlan
draftCaptureSpansForDispatch(const DraftContextPlan &plan,
                             uint32_t dispatchBegin, uint32_t dispatchEnd);

struct BatchItem final {
  uint64_t requestId = 0;
  uint32_t tokenCount = 0;
  uint32_t promptOffset = 0;

  bool operator==(const BatchItem &) const = default;
};

struct BatchPlan final {
  WorkKind kind = WorkKind::Decode;
  std::vector<BatchItem> items;
  DecodeStage decodeStage = DecodeStage::Regular;
  // A prefill command may run in passes over the target's layers
  // (CommandLimits::layers, maximumPasses), every one of the same items: this
  // command is pass `pass` of `passes` and runs from layer `layer`, 0 for
  // its first pass, an even share of the layers left over the passes left
  // (model::passLayers). The passes left may be planned again after a pass
  // (Scheduler::nextPass). The first pass begins the rows, the last ends
  // them and commits; the rows' work between lives in the model's prefill
  // memory, which no other prefill touches meanwhile, while other lanes'
  // decode commands run between passes. A command abandoned between its
  // passes commits nothing of its rows (PassCommand::yield,
  // Scheduler::abandoned).
  uint32_t pass = 0;
  uint32_t passes = 1;
  uint32_t layer = 0;
  // The most a decode command's cycle may take by its step's predicted cost
  // (StepCosts::choose): G while a prefill of the cycle's priority waits
  // (Scheduler::next, engine::SchedulerConfig::decodeGapMilliseconds); with
  // none waiting, none, and the cycle takes the rows its costs choose: a
  // prefill of another priority runs before the cycle or after it.
  double cycleBoundMilliseconds = std::numeric_limits<double>::infinity();

  [[nodiscard]] bool empty() const noexcept { return items.empty(); }
  [[nodiscard]] uint32_t width() const noexcept {
    return static_cast<uint32_t>(items.size());
  }
};

// The pass after `plan`, a pass before its command's last, with the passes
// left as planned: it runs from the layer `plan` ends at, of the target's
// `layers`.
[[nodiscard]] inline BatchPlan followingPass(BatchPlan plan, uint32_t layers) noexcept {
  plan.layer = model::passLayers(plan.layer, plan.passes - plan.pass, layers).end;
  ++plan.pass;
  return plan;
}

enum class StateFailure : uint8_t { None, ConcurrencyLimit, MemoryPressure };

struct StateAdmission final {
  std::optional<uint32_t> lane;
  StateFailure failure = StateFailure::None;
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;
  // On a refused start: what the attempt matched (cached image rows, the
  // encoder it would use). The caller keeps it while it reclaims and
  // retries, so the retry finds them.
  std::shared_ptr<const void> held{};

  [[nodiscard]] bool granted() const noexcept { return lane.has_value(); }
};

// The buffers of one cached state, taken for a state boundary that a command
// reaches (Model::reserveState). The command's completion seals them into
// the state of that boundary; whatever it still holds goes back to the
// model's pool when the last handle goes, which the command's ticket keeps
// until the GPU is done with them.
class StateReservation {
public:
  virtual ~StateReservation() = default;
};

// A state a command captures: the request's composite state after `tokens`
// tokens, in `reservation`'s buffers. A prefill command writes the state of
// a boundary inside it as a command ending there would store it, and its
// completion copies the state of a boundary at its end. A decode cycle
// folds the rows it retained before the boundary into the state before
// them, as the lane's next cycle would, and its completion seals the state
// only if the lane retained them.
struct StateCapture final {
  uint32_t tokens = 0;
  std::shared_ptr<StateReservation> reservation;
};

struct ModelBatchItem final {
  uint64_t requestId = 0;
  uint64_t logicalPosition = 0;
  uint32_t tokenCount = 0;
  std::span<const uint32_t> pageTable;
  // pageTableRevision names the page lists, pageTable and windowTables, and
  // is nonzero; each list equals its own at revision - 1 below
  // pageTableFirstChanged.
  uint64_t pageTableRevision = 0;
  uint32_t pageTableFirstChanged = 0;
  // Where each page of the list reads its K/V from, cut with the list
  // (engine::Cache::cutPageTable); null while no page holds only its index.
  // The command keeps it until it completes, and lets it go before its
  // ticket's wait() returns.
  std::shared_ptr<const model::KvPageSources> pageSources{};
  std::span<const uint32_t> inputTokens{};
  // A prefill chunk's states to capture, ascending: page-aligned boundaries in
  // (logicalPosition, logicalPosition + tokenCount], each one where the
  // request's draft context plan leaves a whole draft window. A decode
  // cycle's: at most one, the page boundary past logicalPosition that the
  // rows the lane may retain reach (Model::capturesInDecode).
  std::vector<StateCapture> stateCaptures{};
  // With a window, a table per page of a block's window unit
  // (kv::Layout::windowUnitPages), each as long as pageTable: table j holds,
  // by logical page, the j-th page of each block's window unit. Empty
  // without a window.
  std::span<const std::vector<uint32_t>> windowTables{};

  // A physical chunk attends before the next chunk fills the rest of
  // its page. Even a masked BF16 value there can contribute 0 x NaN.
  // Clear only a block this chunk starts and the command will fill.
  void clearSplitTail(kv::ExtentStorage &storage, uint64_t commandEnd) const {
    const uint64_t end = logicalPosition + tokenCount;
    const uint64_t block = end / kv::kPageTokens, tail = end % kv::kPageTokens;
    if (!tail || tail > tokenCount || block >= commandEnd / kv::kPageTokens)
      return;
    storage.clearPages(pageTable.subspan(block, 1));
    for (const auto &window : windowTables)
      storage.clearPages(std::span(window).subspan(block, 1));
  }
};

struct ModelStepResult final {
  uint64_t requestId = 0;
  // A prefill's rows, which only its last pass consumes (BatchPlan::passes):
  // an earlier pass's result is the request's id and nothing else.
  uint32_t consumedPromptTokens = 0;
  std::vector<uint32_t> outputTokens;
  // True after a stop token or the final score-only prefill chunk.
  // Generation budget exhaustion is the engine's decision.
  bool finished = false;
  DecodeStage nextDecodeStage = DecodeStage::Regular;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
  // Trailing output tokens that have no target KV row: a stop token or the
  // last budgeted token is emitted as soon as it is selected instead of
  // spending one more verify cycle on it. They never enter a cached block.
  uint32_t outputTokensWithoutKv = 0;
  // Raw final-prompt-position logits at the request's scoreTokens, in
  // requested order. Empty for generation and for cancelled/failed scoring.
  std::vector<float> scoreLogits{};
  // The states of the chunk's stateCaptures, in order, when the chunk
  // commits; empty when it does not. A decode cycle's, only when the lane
  // retained the rows before its boundary.
  std::vector<std::shared_ptr<const CompositeState>> capturedStates{};
  // Set when the model computed an unusable result for this lane alone: a
  // prefill chunk whose last row is not finite, a non-finite score logit or
  // a selection outside the vocabulary (the sampling kernels' sentinel for a
  // logit row with no selectable token). Every step that publishes cache
  // state is checked so, which lets the engine keep what earlier steps
  // published. The engine fails that one request before it publishes cache
  // state or emits output, and the rest of the batch stands. Broken
  // invariants and GPU faults stay exceptions and remain engine-fatal.
  std::string failure{};
  // Set when the tier copies of blocks this lane read could not be read
  // (model::KvPageSource::block), on a host step or anywhere else: a failed
  // read is the lanes' that needed it, never an exception the engine dies
  // of. The engine ends that one request as retryable
  // (engine::LaneOutcome::KvUnreadable) before it publishes cache state or
  // emits output, keeps the state it restored, which the failure says
  // nothing of, and gives the copies up (engine::Cache::poisonCopy).
  std::vector<uint64_t> unreadableKvBlocks{};
  // The request's first output token, which the step that completes its
  // prompt selected and left pending: the first decode cycle writes its KV row
  // and emits it first. Reported so that the engine can send it to the client
  // now rather than with that cycle.
  std::optional<uint32_t> firstToken{};

  bool operator==(const ModelStepResult &) const = default;
};

// The parent of a mask request's first simulation token, its tree's root.
inline constexpr uint32_t kNoMaskParent = UINT32_MAX;

// The tokens whose grammar masks a request needs: none for its first token,
// whose one mask is its grammar's state; for a decode cycle, its verify rows
// as a tree, each token with its parent's index (kNoMaskParent for the
// anchor), whose masks are the one before the anchor and one after each
// token's path.
struct ModelMaskRequest final {
  uint64_t requestId = 0;
  std::vector<uint32_t> simulationTokens;
  std::vector<uint32_t> parents;
};

class ModelBatchTicket {
public:
  virtual ~ModelBatchTicket() = default;
  // Runs on the engine thread at each of its wakes while the ticket is in
  // flight: a ticket of several Metal commands submits each once the one
  // before it has completed, and gathers the mask requests they raise.
  virtual void advance() {}
  // The mask requests advance() gathered since the last call.
  [[nodiscard]] virtual std::vector<ModelMaskRequest> takeMaskRequests() {
    return {};
  }
  [[nodiscard]] virtual bool ownsMaskWait(uint64_t) const noexcept {
    return false;
  }
  virtual void abandonMask(uint64_t) noexcept {}
  [[nodiscard]] virtual bool ready() const noexcept = 0;
  // The results once the ticket's commands have completed. A command that
  // waits only for the one before it is submitted here if advance() has not
  // yet; one that waits for the engine's input, such as a mask, must have
  // been.
  [[nodiscard]] virtual std::vector<ModelStepResult> wait() = 0;
  // What the command did and how long it took, valid once wait() returned.
  [[nodiscard]] virtual model::CommandSample sample() const noexcept = 0;
};

namespace model {

// The attention of a block-sparse target, which lets its committed K/V leave
// memory while each page keeps its blocks' index (kv::PageForm::Index): each
// verify row of a lane attends at most selectedBlocks blocks of blockTokens
// tokens. A row with at most denseHistoryTokens of history reads the whole
// of its page table instead, only Full pages, which the cache keeps for it.
struct SparseKvShape final {
  uint32_t blockTokens = 0;
  uint32_t selectedBlocks = 0;
  uint32_t verifyRows = 0;
  uint32_t denseHistoryTokens = 0;

  // The hot block cache of spilled K/V (KvBlockCache) in slots a layer. One
  // decoding lane's rows select at most laneSlots() blocks, each of which a
  // resolve must place (KvBlockCache::addResolve throws past the free
  // slots), so while `lanes` lanes decode over Index pages it holds
  // requiredSlots(lanes): every lane's laneSlots(), and kSpareRows rows'
  // blocks more, which keep the lanes' selections from evicting each
  // other's. Eight rows' 4,096 slots on Qwen3.8-Flash-Next hold a whole
  // step's: over prompts of 16K to 64K tokens, every lane, attention layer
  // and cycle, a lane's selections took at most 2,631 slots at 8 rows and
  // 3,794 at 16, of the 8,192 its 16 rows may select.
  static constexpr uint32_t kSpareRows = 8;
  [[nodiscard]] constexpr uint64_t laneSlots() const noexcept { return uint64_t{verifyRows} * selectedBlocks; }
  [[nodiscard]] constexpr uint64_t requiredSlots(uint32_t lanes) const noexcept {
    return lanes ? uint64_t{lanes} * laneSlots() + uint64_t{kSpareRows} * selectedBlocks : 0;
  }
  bool operator==(const SparseKvShape &) const = default;
};

// Startup capabilities used for protocol sizing and admission independently
// of target-specific headers.
struct ModelCapabilities final {
  uint32_t vocabularySize = 0;
  uint32_t maximumContextTokens = 0;
  // Set for a block-sparse target.
  std::optional<SparseKvShape> sparseKv;
  // The side of the square pixel patches of an image's grid (ImageSpan): its
  // vision tower's (ops::VisionLayout::patchSize).
  uint32_t imagePatchPixels = ops::kImagePatchPixels;
  // The side of the patch units one image token covers (spatialMerge).
  uint32_t imageMerge = 2;
  // The pool of a video's temporal group, a span of two frames, its tower's
  // (ops::VisionLayout::videoPool); 0 for a tower that takes no video.
  uint32_t videoPool = 0;
};

// A tier copy of one block's page, as reads of spilled K/V reach it on any
// thread: engine::KvPageTier's slots, or a test's bytes.
class KvCopy {
public:
  virtual ~KvCopy() = default;
  // Unique in the process: the copy's one write (model::SlotFile::Slot::id).
  [[nodiscard]] virtual uint64_t id() const noexcept = 0;
  // `bytes` at `offset` of the copy, read into `buffer` (SlotFile::readAt
  // says what it must hold), or nothing when they cannot be read.
  [[nodiscard]] virtual std::optional<std::span<const std::byte>>
  readAt(uint64_t offset, uint64_t bytes, std::span<std::byte> buffer) const noexcept = 0;
};

// Where a request's page reads its K/V: {} for a page that holds it
// (kv::PageForm::Full), else the block on a page that holds only its index
// (kv::PageForm::Index) and the tier copy that holds its K/V.
struct KvPageSource final {
  uint64_t block = 0;
  std::shared_ptr<const KvCopy> copy;

  [[nodiscard]] bool indexed() const noexcept { return block != 0; }
};

// A request's page sources at one page-table revision, immutable, in chunks
// of kChunkPages pages that snapshots share: a cut copies only the chunks
// from its first changed page on. Chunk c holds pages [c kChunkPages,
// (c + 1) kChunkPages), the last chunk the rest, and counts its Index pages.
class KvPageSources final {
public:
  static constexpr uint32_t kChunkPages = 256;
  struct Chunk final {
    std::array<KvPageSource, kChunkPages> pages{};
    uint32_t indexPages = 0;
  };

  KvPageSources() = default;
  // std::invalid_argument unless the chunks, none null, hold `pages` pages.
  KvPageSources(std::vector<std::shared_ptr<const Chunk>> chunks, uint32_t pages)
      : chunks_(std::move(chunks)), pages_(pages) {
    if (chunks_.size() != (uint64_t{pages} + kChunkPages - 1) / kChunkPages)
      throw std::invalid_argument("KV page sources do not hold their pages");
    for (const std::shared_ptr<const Chunk> &chunk : chunks_) {
      if (!chunk) throw std::invalid_argument("KV page sources hold a null chunk");
      indexPages_ += chunk->indexPages;
    }
  }

  [[nodiscard]] uint32_t size() const noexcept { return pages_; }
  [[nodiscard]] uint32_t indexPages() const noexcept { return indexPages_; }
  // A page past them reads its own K/V: one the command writes.
  [[nodiscard]] const KvPageSource &operator[](uint32_t page) const noexcept {
    static const KvPageSource own{};
    return page < pages_ ? chunks_[page / kChunkPages]->pages[page % kChunkPages] : own;
  }
  [[nodiscard]] std::span<const std::shared_ptr<const Chunk>> chunks() const noexcept { return chunks_; }

private:
  std::vector<std::shared_ptr<const Chunk>> chunks_;
  uint32_t pages_ = 0;
  uint32_t indexPages_ = 0;
};

// Memory the model takes for a request between commands through the
// engine's ordinary allocation loop (Engine::allocate): granted, or the
// cause of the refusal, after which the engine reclaims and retries.
struct ModelMemoryAdmission final {
  bool ok = false;
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;

  [[nodiscard]] bool granted() const noexcept { return ok; }
};

// What a request's reads of spilled K/V need before its next command: a
// decode, its lane's floor of the hot block cache; a prefill, staging for
// the `pages` pages of its history up to the command's end.
struct SpilledReadNeed final {
  WorkKind kind = WorkKind::Decode;
  uint32_t pages = 0;
};

// A token mask row holds one bit per vocabulary token in 32-bit words.
[[nodiscard]] constexpr uint32_t
maskWordsPerToken(uint32_t vocabularySize) noexcept {
  return static_cast<uint32_t>((uint64_t{vocabularySize} + 31) / 32);
}

// The tokens a mask's grammar forces after mask row `row`'s path, from the
// pairs of a row and a token that came with it (Model::provideMask), past
// `selection`, which begins them; none where the row forces nothing or the
// selection is another token.
[[nodiscard]] inline std::vector<uint32_t> forcedAfter(std::span<const uint32_t> forced, uint32_t row,
                                                       uint32_t selection) {
  std::vector<uint32_t> tokens;
  for (size_t at = 0; at + 1 < forced.size(); at += 2)
    if (forced[at] == row)
      tokens.push_back(forced[at + 1]);
  if (tokens.empty() || tokens.front() != selection)
    return {};
  tokens.erase(tokens.begin());
  return tokens;
}

// Compile-time ceiling of the one native DFlash execution contract: the
// kernels' ABI values (metal/abi/ExecutionGeometry.h) under the runtime's
// names, and limits of the runtime's own. A draft must have been trained for
// blocks of draftQueryRows rows over draftContextTokens context tokens, which
// inspectModelRoot checks a DFlash2 checkpoint's config for. Cache-page and
// attention-kernel geometry live with their operators.
struct ExecutionLimits final {
  static constexpr uint32_t maximumBatchWidth = SPLASH_MAXIMUM_BATCH_WIDTH;
  // The rows of a prefill chunk. A prefill command's lanes fill its chunks
  // one after another, and the runtime lets at most one lane's rows run past
  // a chunk: a prefill group has one scratch GDN cell for the state between
  // a lane's parts. So every lane but a command's last lies within its first
  // chunk, and a command holds at most its group's rows
  // (CommandLimits::commandRows; a chunk's where it runs no groups). The
  // rows the engine cuts, or a lane it drops, before the command runs keep
  // both: the lanes before the last still lie within the first chunk.
  static constexpr uint32_t prefillTokenBudget = SPLASH_PREFILL_TOKEN_BUDGET;
  // KV pages startup warmup runs on, from page 0: the runway the engine's KV
  // pool allocates when it is built, whose pages warmup holds while it runs
  // (engine::KvPool::RunwayHold).
  static constexpr uint32_t warmupKvPages =
      (prefillTokenBudget + kv::kPageTokens - 1) / kv::kPageTokens;
  // The lanes a runtime runs unless its start asks for others
  // (RuntimeResourcesConfig::lanes).
  static constexpr uint32_t defaultLanes = SPLASH_DEFAULT_LANES;
  // The runway's block where the lanes of a decode warmup and of a step
  // measurement begin, each lane's blocks after the lane's before
  // (Runtime::warmupDecodeBatch, measureDecodeSteps), and where a decode
  // width's preparation runs its lane (Runtime::prepareDecodeBatch). Warmups
  // run one at a time, each ending its requests before the next begins, so
  // they share the runway's blocks; StepCosts::requireRunway checks that
  // each measured width's lanes fit the runway from this block. Nothing
  // needs the five blocks before it: while these run nothing else holds
  // them (the prefill warmup, which begins at block 0, has ended), so a
  // lower block would serve as well and only leave the lanes more of the
  // runway. It stays at 5, where decode warmup has always begun, so that a
  // start lays its lanes, and checks its tables against the runway, as
  // every start before it did.
  static constexpr uint32_t decodeWarmupBlock = 5;
  // The startup runway of a runtime of `lanes` lanes in extents of
  // `extentPages` pages, in blocks of `blockPages` pages
  // (kv::Layout::blockPages): the whole extents that hold warmupKvPages
  // blocks, and 16 blocks a lane past the default's four. A start measures
  // each measured width's decode steps on it from decodeWarmupBlock, a lane
  // taking StepCosts::laneBlocks of the rows its table's steps write of it,
  // a lane cap's each: a table of 14 points takes at most 8 blocks, so four
  // lanes take at most 37 of the 64 blocks and eight 69 of 128. 16 blocks a
  // lane hold tables of up to 28 points at the wide cap and more at the
  // narrow one (StepCosts::requireRunway refuses more), and keep eight
  // lanes' runway of single-page blocks to 128 pages: one extent where
  // extents are 128 pages or more. Warmup's block b takes the runway's pages
  // from b x blockPages, its base page and then its window unit's.
  [[nodiscard]] static constexpr uint32_t runwayPages(uint32_t extentPages, uint32_t lanes,
                                                      uint32_t blockPages) noexcept {
    const uint32_t pages =
        warmupKvPages * (lanes > defaultLanes ? lanes : defaultLanes) / defaultLanes * blockPages;
    return (pages + extentPages - 1) / extentPages * extentPages;
  }
  // The most rows of a decode step of `lanes` lanes: a verify block a lane,
  // 64 at four lanes and 128 at eight, up to maximumStepRows, so that up to
  // 32 lanes take a verify block each and the most lanes a draft's block,
  // whose --verify-rows all steps (StepCosts::block) every lane count holds.
  // A step of 64 rows bound five to eight lanes of predictable text (2K-token
  // code prompts on a 64 GB M5 Pro: 53-100% of the steps of Qwen3.6-35B-A3B and
  // Qwen3.8-27B took all 64, chat at most 48). Past 64 rows a step's
  // projections run row groups of the matrix or the prefill tile
  // (ops::prefillTakes), Apple9's of the staged tile (ops::stagedRowGroups) and
  // past its rows of the prefill tile, a rotated PQ2_0 unit's of the int8
  // decode tiles, and a head on the staged tile passes of 64 rows up to 128
  // (ops::headPassRows), every one on a decode step's plans (ops::StepKind),
  // which take no int8 prefill path at any rows: a lane's logits keep their
  // precision whatever the other lanes' load, but where a rotated PQ2_0 unit's
  // plan stores fewer than 16 rows (one or two rows on the column tile, three
  // to eight split: a lone lane's short step, a head's short last pass), which
  // keeps bf16 activations.
  static constexpr uint32_t maximumStepRows = SPLASH_MAXIMUM_STEP_ROWS;
  [[nodiscard]] static constexpr uint32_t stepRows(uint32_t lanes) noexcept {
    return std::min(lanes * targetVerifyRows, maximumStepRows);
  }
  // The widths a start of `lanes` lanes warms and whose decode steps it
  // measures (StepCosts): each up to eight, then 16, 32 and so on below
  // `lanes`, and `lanes`. A width between two of them is priced from both
  // (StepCosts::choose), and the start creates its pipelines without a step
  // (Runtime::prepareDecodeBatch): measuring every width up to 64 would
  // take 64 widths' warmups at each first start.
  [[nodiscard]] static std::vector<uint32_t> measuredLanes(uint32_t lanes) {
    std::vector<uint32_t> widths;
    for (uint32_t width = 1; width < lanes; width = width < 8 ? width + 1 : 2 * width)
      widths.push_back(width);
    widths.push_back(lanes);
    return widths;
  }
  static constexpr uint32_t draftQueryRows = SPLASH_DRAFT_QUERY_ROWS;
  static constexpr uint32_t draftProposalTokens = SPLASH_DRAFT_PROPOSAL_TOKENS;
  // The most rows of a lane's verify block, which every target kernel takes.
  static constexpr uint32_t targetVerifyRows = SPLASH_TARGET_VERIFY_ROWS;
  static constexpr uint32_t draftContextTokens = SPLASH_DRAFT_SLIDING_WINDOW;
  // The most target layers a DFlash2 draft reads (its target_layer_ids).
  static constexpr uint32_t maximumDraftTargetLayers = 8;
  static constexpr uint32_t speculativeScratchTokens = SPLASH_SPECULATIVE_SCRATCH_TOKENS;
  // One step emits at most its retained verify rows plus a terminal anchor
  // (a stop token or the last budgeted token) that never receives a KV row.
  static constexpr uint32_t maximumStepTokens = targetVerifyRows + 1;
  // Direct finite-option scoring (SemIf/Jev): a score-only request carries
  // 2..255 distinct token ids and returns their raw final-position logits.
  static constexpr uint32_t minimumScoreOptions = 2;
  static constexpr uint32_t maximumScoreOptions = 255;
};

static_assert(ExecutionLimits::draftQueryRows ==
              ExecutionLimits::draftProposalTokens + 1);
static_assert(ExecutionLimits::draftQueryRows <= ExecutionLimits::targetVerifyRows);
static_assert(ExecutionLimits::maximumStepRows >= ExecutionLimits::maximumBatchWidth * ExecutionLimits::draftQueryRows,
              "a decode step holds a draft's block of each of the most lanes");

// The rows of a lane's `rows` left that a prefill chunk with `room` rows
// left holds: all of them where they fit, else the whole attention tiles of
// them that do, after which the chunk ends, the rest of its rows, fewer than
// a tile's, empty. Attention tiles each lane's part of a chunk from its first
// row, and a sparse tile walks its rows' blocks together, so a lane's rows
// keep the tiles they have alone, whatever shares its chunks.
[[nodiscard]] constexpr uint32_t chunkPartRows(uint32_t room, uint32_t rows) noexcept {
  return rows <= room ? rows : room / SPLASH_ATTENTION_TILE_ROWS * SPLASH_ATTENTION_TILE_ROWS;
}

// How a prefill command's lanes fill its chunks of prefillTokenBudget rows,
// one after another (chunkPartRows): the chunks' rows they take, those a
// chunk ends with empty included, and the lanes whose rows run past a chunk.
struct ChunkFill final {
  uint64_t rows = 0;
  uint32_t lanesPastChunk = 0;
  void add(uint32_t laneRows) noexcept {
    constexpr uint64_t chunk = ExecutionLimits::prefillTokenBudget;
    if (!laneRows)
      return;
    const auto room = static_cast<uint32_t>(chunk - rows % chunk);
    if (laneRows > room)
      rows += room - chunkPartRows(room, laneRows);
    lanesPastChunk += rows / chunk != (rows + laneRows - 1) / chunk;
    rows += laneRows;
  }
};

// The first rule a command breaks, or none: at most the runtime's
// lanes; and for a prefill, pass `pass` of at most maximumPasses passes,
// from layer 0 for the first and past it for a later one, with no more
// passes left than layers left of the target's `layers`, at most
// commandRows rows of its chunks and at most lanesPastChunk lanes whose rows
// run past a chunk as the lanes fill them (ChunkFill), and at most
// indexPageLanes lanes whose history holds Index pages. Any lane of a decode
// may hold Index pages: each reads its spilled K/V through the hot block
// cache. CommandLimits::attentionPairs, which bounds planning, and
// minimumUnitRows, which splits its cost lines and floors its contended
// units, are not checked here. Neither the runtime nor the engine tests'
// model runs a command that breaks one.
[[nodiscard]] inline std::optional<std::string_view>
commandViolation(const CommandLimits &limits, const BatchPlan &plan,
                 std::span<const ModelBatchItem> items) noexcept {
  if (items.size() > limits.lanes)
    return "a command's lanes exceed the batch width";
  if (plan.kind != WorkKind::Prefill)
    return std::nullopt;
  if (plan.pass >= plan.passes || plan.passes > limits.maximumPasses || !plan.pass != !plan.layer ||
      plan.layer + (plan.passes - plan.pass) > limits.layers)
    return "a prefill command's passes are not ones the runtime runs";
  ChunkFill fill;
  uint32_t indexed = 0;
  for (const ModelBatchItem &item : items) {
    fill.add(item.tokenCount);
    indexed += item.pageSources && item.pageSources->indexPages();
  }
  if (fill.rows > limits.commandRows)
    return "a prefill command's rows exceed its chunks";
  if (fill.lanesPastChunk > limits.lanesPastChunk)
    return "several lanes' rows run past a prefill chunk";
  if (indexed > limits.indexPageLanes)
    return "a prefill command streams the history of more lanes than the runtime reads";
  return std::nullopt;
}

// Shared accounting for model-owned state allocations.  Target and draft
// implementations may allocate from separate physical pools while the engine
// observes one byte total through ModelMemoryActual::stateActualAllocatedBytes.
struct StateAllocationTracker final {
  std::atomic<uint64_t> bytes{0};
};

// Startup sizing and observability are part of the concrete model runtime,
// not cache or scheduler state. The engine consumes these values without
// knowing the target or draft architecture that produced them.
struct ModelMemoryPlan final {
  uint64_t laneStatePlannedAllocatedBytes = 0;
  uint64_t sharedPrefillPlannedAllocatedBytes = 0;
  uint64_t sharedDecodePlannedAllocatedBytes = 0;
  // The lanes the arenas hold (QwenTargetGeometry::lanes).
  uint32_t lanes = ExecutionLimits::defaultLanes;
  // The decode arena's page tables of one page a lane, as a layout without a
  // window holds them, and what a windowed layout's tables of its window
  // unit's pages add to them, in sharedDecodePlannedAllocatedBytes
  // (DecodeTensor::PageTable holds one a page of a block).
  uint64_t pageTableBytes = 0;
  uint64_t windowTableBytes = 0;
  // Whether the decode arena holds sharded selection's scratch
  // (QwenTargetGeometry::shardedSelection), and the bytes that scratch adds
  // to the arenas without it, none where the target has none.
  bool shardedSelection = true;
  uint64_t shardedSelectionBytes = 0;
  // The most context the arenas serve: 128K once they gave that scratch
  // back, which memory bounds, not the model's window (engine::ContextBounds).
  uint32_t contextCapTokens = std::numeric_limits<uint32_t>::max();

  // Fits the arenas to the context a plan of them holds, `heldTokens`, or
  // the one asked for where that is less (`askedTokens`, zero: none asked
  // for), and says whether they changed, for the plan to be made again:
  // selection shards once a lane's anchor has more than 32,768 complete
  // blocks, past 128K tokens (ops::BlockIndexer::shardsSelection). They take
  // the scratch where that context reaches it, and give it back where the
  // plan with it no longer does, planned with it or not (a relaunch of
  // --max-context past 128K whose budget now holds less), capping the
  // context at 128K (contextCapTokens): a start never holds the scratch
  // without a context that needs it, nor a context that needs it without
  // the scratch.
  bool holdShardedSelection(uint32_t askedTokens, uint32_t heldTokens);
  // Whether the arenas of a start asked for `requestedTokens` (--max-context,
  // zero: the automatic context) are planned with that scratch from the
  // first: where that context reaches it, as the streamed stores are sized
  // beside the arenas and the KV of that context alone, which the scratch
  // would come out of were it taken in later.
  [[nodiscard]] static bool plannedWithShardedSelection(uint32_t requestedTokens);
};

// Fixed reserves the memory plan carries beside the planned arenas: Metal
// pipeline objects and encoder scratch, and the process's own runtime
// overhead. Startup counts them before a model loads.
inline constexpr uint64_t kPipelineReserveBytes = 256ULL << 20;
inline constexpr uint64_t kRuntimeOverheadReserveBytes = 512ULL << 20;
// What a resident request's lookup index (LookupIndex) holds on the host a
// token, at most, beside its table's first 2 KB: the token itself, 4 bytes,
// and one 24-byte node or one 8-byte slot of a table at least 37.5% full;
// 56 bytes with every vector up to twice what it holds, and 80 while the
// nodes reallocate. Of the inputs measured, tokens drawn at random from four
// held the most: 36 bytes, 48 at peak. The plan counts 89, above that bound,
// with the tokens of the KV pages it prices.
inline constexpr uint64_t kLookupIndexTokenBytes = 89;

struct ModelMemoryActual final {
  uint64_t stateActualAllocatedBytes = 0;
  uint64_t sharedPrefillActualAllocatedBytes = 0;
  uint64_t sharedDecodeActualAllocatedBytes = 0;
  // The buffer a state's write to the disk tier stages through; zero without
  // a tier.
  uint64_t stateStagingBytes = 0;
};

struct OrganTelemetry;

struct ModelTelemetry final {
  uint64_t stateAllocatedBytes = 0;
  // Pooled state buffers no lane holds: GDN parity cells, the cached cells
  // states take, draft rings and context windows.
  uint32_t idleGdnCells = 0;
  uint32_t idleCachedCells = 0;
  uint32_t idleDraftRings = 0;
  uint32_t idleContextWindows = 0;
  uint64_t targetPrefillRows = 0;
  uint64_t draftContextRowsActive = 0;
  uint64_t draftContextRowsMaterialization = 0;
  uint64_t draftContextRowsAvoided = 0;
  uint64_t draftStateRestoreSkipped = 0;
  uint64_t draftStateResets = 0;
  uint64_t imageEncodes = 0;
  uint64_t imageEmbeddingReuses = 0;
  // Entries the embedding cache let go of, past its bytes or to a reclaim:
  // the image of one is encoded again where it is placed next, unless
  // something else still holds its rows.
  uint64_t imageEmbeddingEvictions = 0;
  // The vision encoder's scratch while it exists, the encoded rows the
  // embedding cache keeps for reuse, those states in RAM hold to resume
  // inside an image, and every image's rows anything holds, each counted
  // once.
  uint64_t visionArenaBytes = 0;
  uint64_t embeddingCacheBytes = 0;
  uint64_t stateHeldImageBytes = 0;
  uint64_t imageRowsBytes = 0;
  uint64_t constrainedMaskOverlapBatches = 0;
  uint64_t constrainedMaskOverlapRequests = 0;
  // Prefill chunks the GPU ran again alone once the Neural Engine split's
  // work for them failed (Runtime::prefillAsync).
  uint64_t aneFfnReruns = 0;
  // Whether decode cycles' rows follow the step costs and the verify
  // budget's acceptance (--verify-rows auto): the rows of the steps they
  // choose, rather than every row of a draft's block a lane.
  bool verifyBudget = false;
  // By lane count, each measured one's decode cycles' walls less their
  // predicted costs (StepCosts::residual): none before such a cycle.
  std::array<std::optional<double>, ExecutionLimits::maximumBatchWidth> stepResidualMilliseconds{};
  double lastConstrainedTargetForwardGpuSeconds = 0.0;
  double totalConstrainedTargetForwardGpuSeconds = 0.0;
  double lastConstrainedMaskWaitSeconds = 0.0;
  double totalConstrainedMaskWaitSeconds = 0.0;
  double lastPrefillGpuSeconds = 0.0;
  double lastDecodeGpuSeconds = 0.0;
  double totalPrefillGpuSeconds = 0.0;
  double totalDecodeGpuSeconds = 0.0;
  double lastPrefillWallSeconds = 0.0;
  double lastDecodeWallSeconds = 0.0;
  double totalPrefillWallSeconds = 0.0;
  double totalDecodeWallSeconds = 0.0;
  // The organs a target's head rows pass (--organs), none without: the status writes them.
  std::shared_ptr<const OrganTelemetry> organs;
};

// The organs loaded and what they did (status "organs"). Positions are head rows the target computed: decode and
// verify rows (rejected drafts too) and each prompt's first selection, every lane's row of a batch included.
// A request's counts are those of every row computed while it ran; `overlapped` requests ran beside another.
struct OrganTelemetry final {
  struct Organ final {
    std::string path, run;
    uint32_t rank = 0;
    uint64_t parameters = 0;
    bool standardized = false, observe = false, tokenGate = false;
    uint64_t positionsFired = 0, requestsWithFire = 0;
  };
  struct Request final {
    uint64_t id = 0;
    int64_t endedUnixMs = 0;
    uint64_t positions = 0, fired = 0;
    bool overlapped = false;
  };
  int64_t sinceUnixMs = 0;
  // Since the load, the start's warmup included.
  uint64_t positionsSeen = 0, positionsFired = 0;
  // The requests that ended, warmup's not.
  uint64_t requests = 0, requestsWithFire = 0, requestsOverlapped = 0, requestPositions = 0, requestFired = 0;
  std::vector<Organ> organs;
  // The latest requests that ended, oldest first.
  std::vector<Request> recent;
};

// One warmup lane's observable outcome: its step result, the anchor the step
// left pending and the tokens it committed. The runtime oracle checks the
// warmups' tokens and their repeatability by it; the decode warmup's anchor
// is set inside the runtime, so no public request reproduces that lane.
struct WarmupLaneResult final {
  ModelStepResult step;
  std::optional<uint32_t> pendingToken;
  uint64_t committedTokens = 0;

  bool operator==(const WarmupLaneResult &) const = default;
};

struct WarmupStepResult final {
  std::string detail;
  // For prefill/decode-batch warmup, the synchronous production phase
  // including graph construction and result finalization, but not setup,
  // observation capture or teardown.
  double wallSeconds = 0.0;
  // Those two warmups return one observation per lane in batch-plan order.
  std::vector<WarmupLaneResult> lanes;
};

class Model : public PrefillWorkSource {
public:
  virtual ~Model() = default;
  virtual void checkHealth() {}
  [[nodiscard]] virtual StateAdmission begin(const ModelRequest &request) = 0;
  // Safe-point preemption returns the request's state buffers, retaining
  // only its host-side sampling/constraint continuation. Resume replays the
  // supplied committed history through the ordinary prefill path, and takes
  // the output limit it is given (maxNewTokens), which the engine sets anew
  // at each start of a request (the SSD cache's quota may bound it). That
  // limit must leave output past the anchor the request holds once its
  // first token is selected, which the suspension keeps: the model emits a
  // last budgeted anchor as it selects it, and decodes no lane left only
  // that anchor.
  virtual void suspend(uint64_t requestId) = 0;
  [[nodiscard]] virtual StateAdmission resume(const ModelRequest &request) = 0;
  // Restores a cached state into the request's lane at `boundary`. A RAM
  // state is copied now and the call returns null; a disk state returns the
  // read, whose finish() commits it. `completion` only wakes the engine.
  [[nodiscard]] virtual std::unique_ptr<StateRestore>
  beginRestore(uint64_t requestId, uint32_t boundary,
               std::shared_ptr<const CompositeState> state, bool restoreDraft,
               std::function<void()> completion) = 0;
  virtual void setDraftContextPlan(uint64_t requestId,
                                   DraftContextPlan plan) = 0;
  // Optional async wake hook; an immediately ready ticket need not call it.
  [[nodiscard]] virtual std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
         std::function<void()> completion) = 0;
  // Takes the buffers of one cached state for the request's state boundary
  // at `tokens`, which the command reaching it fills
  // (ModelBatchItem::stateCaptures): from the pool, or one admission for
  // what the pool lacks. Null when the governor refuses, which sets
  // `refusal` to the cause; the caller may release a cached state and retry.
  [[nodiscard]] virtual std::shared_ptr<StateReservation>
  reserveState(uint64_t requestId, uint32_t tokens, metal::AllocationFailure &refusal) = 0;
  // Whether a decode cycle captures the state of the page its retained rows
  // reach (ModelBatchItem::stateCaptures), which keeps its lanes' draft
  // context windows current for those states to take.
  [[nodiscard]] virtual bool capturesInDecode() const noexcept { return false; }
  // A solitary decode can borrow otherwise unused prefill workspace for
  // a reply that could not reserve a cache slot. The latest complete page
  // stays private to the model until the next prefill, suspension or end.
  // finishReply returns the lane first and uses what it actually released
  // to copy that page into independent cache storage. Called immediately
  // before end(), once the request has completed successfully.
  [[nodiscard]] virtual std::shared_ptr<StateReservation> borrowReply(uint64_t) { return {}; }
  [[nodiscard]] virtual uint32_t stagedReply(uint64_t) const noexcept { return 0; }
  [[nodiscard]] virtual std::shared_ptr<const CompositeState>
  finishReply(uint64_t, const std::function<void(uint64_t)> &) { return {}; }
  // Copies the request's committed state at its current page-aligned
  // boundary into the buffers of a cached state, taken as reserveState()
  // takes them: the state of a boundary its prefill command ended at without
  // buffers. Null when the governor refuses; the caller may release a cached
  // state and retry.
  [[nodiscard]] virtual std::shared_ptr<const CompositeState> snapshot(uint64_t requestId) = 0;
  // The bytes a prefill's staging of `pages` pages of history would
  // allocate now (reserveSpilledReads(requestId, {Prefill, pages})): zero
  // when the staging holds them or the model reads no spilled K/V, and by
  // default.
  [[nodiscard]] virtual uint64_t stagingShortfall(uint64_t, uint32_t) const { return 0; }
  // The hot block cache's floor for `lanes` lanes decoding over Index pages,
  // in its whole extents (model::KvBlockCache::floorBytes): zero for none,
  // and for a model that reads no spilled K/V, as by default.
  [[nodiscard]] virtual uint64_t hotFloorBytes(uint32_t) const { return 0; }
  // The bytes the hot block cache's floors lack for every request of
  // `requestIds` whose lane holds none, counted once for them all
  // (model::KvBlockCache::lanesShortfallBytes): the decode side of
  // reserveSpilledReads, where extents no lane reads count for none, as a
  // start may take them. Zero by default.
  [[nodiscard]] virtual uint64_t hotFloorShortfall(std::span<const uint64_t>) const { return 0; }
  // Memory for the reads of a request's spilled K/V that `need` names, taken
  // between commands and held until it ends or is suspended; a model that
  // reads none grants it at once, taking nothing, as by default. A decode's
  // floor of the hot block cache for the request's lane, which decodes over
  // Index pages (model::KvBlockCache::reserveLane), in place of the staging
  // once no prompt holds it; a prefill's staging of its history of
  // need.pages pages, which holds Index pages, the request's while its
  // prompt goes on, also once refused (model::KvHistoryStream::reserve).
  [[nodiscard]] virtual ModelMemoryAdmission reserveSpilledReads(uint64_t, SpilledReadNeed) { return {.ok = true}; }
  // Whether the disk tier takes a state written from a lane now, as
  // CompositeState::canOffload. Room in the quota is the write's own
  // concern.
  [[nodiscard]] virtual bool canSnapshotToDisk() const noexcept { return false; }
  // Writes the request's committed state at its current page-aligned
  // boundary to the disk tier from the lane's own buffers, for a state no
  // cached state's buffers could be reserved for; the ticket carries its disk
  // copy.
  // Null when the quota cannot admit another state: the caller may free quota
  // and retry.
  [[nodiscard]] virtual std::unique_ptr<StateOffload>
  snapshotToDisk(uint64_t, std::function<void()>) { return {}; }
  // The cached states whose eviction would return to the pool what a lane's
  // activation still has to allocate: zero when the pool holds a lane's
  // buffers, and no value when no number of states does (a buffer no cached
  // state holds, such as Qwen's draft rings).
  [[nodiscard]] virtual std::optional<uint32_t> statesToActivate() const noexcept { return 0; }
  // The bytes releaseIdleBuffer(keepLane), called until it gives none,
  // releases once the cache has let go of `evictedStates` more cached states,
  // whose buffers return to the pool: the pooled buffers, beyond those the
  // next lane starts from with keepLane (none beside a lane in service, whose
  // own it takes once that ends), at the sizes their layout declares,
  // which no allocation falls short of. With `afterStart`, of the pool a
  // lane's start leaves (startStateBytes): the evicted states refill the
  // buffers it took from it before any of theirs frees memory. Zero where
  // the model does not describe its pool, which counts on no more than it
  // releases.
  [[nodiscard]] virtual uint64_t idleBufferBytes(uint32_t evictedStates, bool afterStart,
                                                 bool keepLane) const noexcept {
    static_cast<void>(evictedStates);
    static_cast<void>(afterStart);
    static_cast<void>(keepLane);
    return 0;
  }
  // The state bytes a lane's start allocates: the buffers the idle pool
  // lacks for its lane. Zero by default.
  [[nodiscard]] virtual uint64_t startStateBytes() const noexcept { return 0; }
  // What a start of `request` builds for its images at most, as though none
  // were held or encoded yet: the vision scratch of its largest image past
  // its restored prefix and each such image's pixel and embedding buffers.
  // Zero without images, and by default.
  [[nodiscard]] virtual uint64_t imageStartBytes(const ModelRequest &request) const {
    static_cast<void>(request);
    return 0;
  }
  // What one prefill command may hold (commandViolation): by default a
  // chunk's rows in one pass over one layer, one lane past a chunk and no
  // lane whose history holds Index pages, as a model without readers of
  // spilled K/V keeps its K/V in memory; at one rate a row from one row.
  [[nodiscard]] virtual CommandLimits commandLimits() const noexcept {
    return {.commandRows = ExecutionLimits::prefillTokenBudget, .lanesPastChunk = 1};
  }
  // By default the attention pairs of one layer, each row attending to every
  // key up to its own (model::denseAttentionPairs, which engine code does not
  // include), in any of its passes, with nothing read.
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t,
                                        uint32_t) const override {
    CommandWork work;
    for (const PrefillLane &lane : lanes)
      work.attentionPairs += lane.rows * uint64_t{lane.position} + uint64_t{lane.rows} * (lane.rows + 1) / 2;
    work.layerAttentionPairs = work.attentionPairs;
    return work;
  }
  // Releases one pooled state buffer no lane holds (keepLane keeps those the
  // next lane starts from) and returns its bytes; zero when none is idle. One
  // buffer a call, so a denied allocation that retries between calls frees
  // only what it needs. The model's other idle memory goes through pools().
  [[nodiscard]] virtual uint64_t releaseIdleBuffer(bool keepLane) noexcept = 0;
  // Releases every pooled state buffer releaseIdleBuffer(keepLane) gives, a
  // call each until it gives none, and returns their bytes.
  [[nodiscard]] uint64_t releaseIdleBuffers(bool keepLane) noexcept {
    uint64_t bytes = 0;
    while (const uint64_t buffer = releaseIdleBuffer(keepLane))
      bytes += buffer;
    return bytes;
  }
  // The model's elastic memories, stable for its lifetime; none by default.
  [[nodiscard]] virtual std::span<ElasticPool *const> pools() noexcept { return {}; }
  // The scratch its steps compute in, which holds nothing between requests:
  // the engine gives it back with the weights while it holds no request and
  // takes it again before the next one runs (WeightMemory); null for a model
  // that keeps its own.
  [[nodiscard]] virtual WeightMemory *stepScratch() noexcept { return nullptr; }
  // Why this request's mask is unusable, or nothing when the model took it:
  // its rows' words, and pairs of a mask row and a token its grammar forces
  // after the row's path, the rows ascending and each row's tokens in order.
  [[nodiscard]] virtual std::optional<std::string>
  provideMask(uint64_t requestId, std::span<const uint32_t> words, std::span<const uint32_t> forced) = 0;
  virtual void end(uint64_t requestId) = 0;
};

// Adds startup warmup and observability to the model interface.
class RuntimeModel : public Model {
public:
  ~RuntimeModel() override = default;

  // The fewest rows of each class of prefill chunk whose kernels the start
  // warms (ops::ExecutionPlans::prefillRowClasses, of the target's MoE
  // blocks and hyper-connection norms).
  [[nodiscard]] virtual std::vector<uint32_t> prefillRowClasses() const = 0;
  // What the target's plans round to int8 activations so far, at a context
  // of `contextTokens` (ops::ExecutionPlans::activationsDescription).
  [[nodiscard]] virtual std::string activationsDescription(uint32_t contextTokens) const = 0;
  // Actual rows, not padded dispatch rows; valid range is 1..prefillTokenBudget.
  virtual WarmupStepResult warmupPrefill(uint32_t rows) = 0;
  virtual WarmupStepResult warmupDecodeBatch(uint32_t width) = 0;
  // Creates the pipelines of every decode cycle of `width` lanes without
  // running one and without the lanes' state (Runtime::prepareDecodeBatch):
  // a width whose warmup the start's memory does not afford, which the
  // engine may still admit, so its first cycle creates none while serving.
  virtual WarmupStepResult prepareDecodeBatch(uint32_t width) = 0;
  virtual WarmupStepResult warmupCompositeStateRestore() = 0;
  [[nodiscard]] virtual ModelMemoryActual actualRuntimeMemory() const = 0;
  [[nodiscard]] virtual ModelTelemetry telemetry() const noexcept = 0;
  // The prefill FFN's Neural Engine split the runtime's next commands take,
  // set between commands, and the command limits that follow from it
  // (commandLimits()); none for the GPU alone. A runtime without a dense
  // target's prefill ignores it.
  virtual void setAneFfn(ops::AneFfn *split) { static_cast<void>(split); }
  // Runs `use` between commands on the runtime's own prefill buffers of a
  // dense FFN and the hidden rows its layers alternate between, which `use`
  // may overwrite: the split's set-up. Throws for a runtime without them.
  using PrefillFfnUse =
      std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  virtual void withPrefillFfn(const PrefillFfnUse &use) {
    static_cast<void>(use);
    throw std::logic_error("the runtime has no prefill buffers of a dense FFN");
  }
};

} // namespace model
} // namespace splash
