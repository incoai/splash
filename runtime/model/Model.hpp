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
#include <filesystem>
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
class PreparedLoraAdapter;
using AdapterReuse = std::function<std::shared_ptr<const PreparedLoraAdapter>(std::string_view)>;
// The registration worker may pack private buffers but not call the engine
// or Metal backend. These callbacks run a step on the engine's owning thread.
struct AdapterOwner final {
  using Action = std::function<void()>;
  struct Commit {
    virtual ~Commit() = default;
    virtual void apply() noexcept = 0;
  };
  std::function<void(const Action &, bool needsIdleBackend)> run;
  // Called on the idle owner thread. Destruction without apply rolls back.
  std::function<void(std::unique_ptr<Commit>)> stage;
  std::function<void(const Action &start, const std::function<bool()> &ready, const Action &settle)> gpu;
  Action notify;
  // Called on the registration worker; throws when the job must stop.
  Action checkCancelled;
};
} // namespace model

enum class WorkKind : uint8_t { Prefill, Decode };

enum class DecodeStage : uint8_t {
  Regular,
  // A constrained request's prompt is done and its first token waits for its mask, or holds it.
  ApplyInitialMask,
};

[[nodiscard]] constexpr bool waitsForMask(DecodeStage stage) noexcept {
  return stage == DecodeStage::ApplyInitialMask;
}

// The native request frame's constraint byte.
enum class ConstraintMode : uint8_t { None = 0, TokenMask = 1 };

// One bit each in the native request frame's flags word. Any other bit set is a request error.
enum RequestFlag : uint32_t {
  // Never select a stop token. Only unconstrained generation can carry it.
  RequestIgnoreEndOfSequence = 1U << 0,
  // Never select a stop token while thinking is open. Only unconstrained generation with a thinking budget can carry
  // it. Bit 1 is the native protocol's kReturnProgressFlag.
  RequestStrictThinking = 1U << 2,
  // The budget counts every thinking block the model opens. Needs a thinking budget with a start.
  RequestThinkingReturns = 1U << 3,
  // The start is a message header whose token before the last names the recipient. Needs RequestThinkingReturns and a
  // start of at least 2 tokens.
  RequestThinkingHeader = 1U << 4,
};

inline constexpr uint32_t kRequestFlagBits =
    RequestIgnoreEndOfSequence | RequestStrictThinking | RequestThinkingReturns | RequestThinkingHeader;

// In the native request frame's order. The defaults select greedily and change no logits.
struct SamplingParameters final {
  // Zero selects greedily.
  float temperature = 0.0F;
  float topP = 1.0F;
  // 0 keeps every token.
  uint32_t topK = 0;
  // Applied before greedy selection too. Repetition covers prompt and output tokens, the other two only the output.
  float presencePenalty = 0.0F;
  float frequencyPenalty = 0.0F;
  float repetitionPenalty = 1.0F;
  // Drops tokens less likely than minP times the most likely one, before top-k and top-p.
  float minP = 0.0F;
  uint64_t seed = 0;

  bool operator==(const SamplingParameters &) const = default;

  // A sampling temperature is at least FLT_MIN: the kernels divide by it, and Metal flushes a subnormal to zero.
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

  [[nodiscard]] bool isNeutral() const noexcept {
    SamplingParameters neutral;
    neutral.seed = seed;
    return *this == neutral;
  }
};

// Caps a request's thinking: past `tokens` the target selects the `end` tokens in order, the last of which closes the
// block. A constrained request may think on until its grammar admits the end.
struct ThinkingBudget final {
  ThinkingBudget() = default;
  ThinkingBudget(uint32_t tokens, std::vector<uint32_t> end, uint32_t alsoEnds,
                 std::vector<uint32_t> start = {})
      : tokens(tokens), end(std::move(end)), alsoEnds(alsoEnds),
        start(std::move(start)) {}

  // Thinking tokens over all blocks. Once none is left, the request opens no other block.
  uint32_t tokens = 0;
  std::vector<uint32_t> end;
  // Another token that ends thinking, such as the opening of a tool call.
  uint32_t alsoEnds = 0;
  // The tokens with which the model opens its thinking itself; empty where the prompt opens it.
  std::vector<uint32_t> start;

  // Null when the target can end thinking with this budget.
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

using RequestAdapter = std::optional<std::shared_ptr<const model::PreparedLoraAdapter>>;

namespace model {
// Invocation metadata belongs to the prepared version, not the alias that
// selected it. The returned view lives as long as the request's handle.
[[nodiscard]] std::span<const uint32_t> adapterInvocationTokens(
    const RequestAdapter &adapter, std::span<const uint32_t> startup) noexcept;

// One registry per loaded model. The owner thread publishes immutable versions,
// manages leases, and services the preparation worker between model commands.
class AdapterRegistry final {
public:
  using Prepare = std::function<std::shared_ptr<const PreparedLoraAdapter>(
      const std::filesystem::path &, const AdapterReuse &, const AdapterOwner &)>;
  struct Startup {
    std::vector<std::string> addedTokens;
    uint32_t firstAddedToken = 0;
    std::string version;
  };
  struct Selection {
    RequestAdapter adapter;
    std::array<uint64_t, 2> key{};
    uint32_t tokenizerSize = 0; // zero uses the model vocabulary
  };
  struct Metadata {
    std::span<const std::string> tokens;
    uint32_t firstToken;
    std::optional<std::string_view> version;
  };
  // The caller must be able to accept the metadata before a lease or a new
  // version can be published. Throwing leaves the previous binding untouched.
  using Accept = std::function<void(const Metadata &)>;
  struct Progress {
    bool worked = false;
    std::string name, version; // nonempty name only on publication
    bool needsValidation = false;
  };

  AdapterRegistry(Prepare prepare, std::function<void()> releaseWorkspace,
                  std::optional<Startup> startup, std::function<uint64_t()> unixMicros,
                  uint64_t aliasLimit);
  ~AdapterRegistry();
  [[nodiscard]] Selection select(const std::string &name, uint64_t lease) const;
  // Views into the registry, valid until the next mutation.
  [[nodiscard]] std::vector<std::pair<std::string_view, std::string_view>> list() const;
  void pin(const std::string &name, uint64_t lease, uint64_t expiry, uint64_t deadline, const Accept &accept);
  void release(uint64_t lease, uint64_t deadline);
  [[nodiscard]] std::string unload(const std::string &name, uint64_t deadline);
  void start(const std::string &name, const std::filesystem::path &path, uint64_t deadline,
             const std::function<void()> &notify, uint64_t validation = 0);
  // A serving frontend confirms the exact prepared tokenizer before publication.
  void resolveTokenizer(uint64_t validation, bool commit, uint64_t deadline);
  [[nodiscard]] Progress poll(bool idle, const Accept &accept);
  void expire(uint64_t now);
  void releaseUnusedWorkspace();
  [[nodiscard]] std::optional<uint64_t> nextDeadline() const;
  [[nodiscard]] bool preparing() const noexcept;
  [[nodiscard]] bool gpuBusy() const noexcept;

private:
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace model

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
  // Not empty: score only. Prefill returns the raw final logits at these ids; maxNewTokens must be zero.
  std::span<const uint32_t> scoreTokens{};
  // RequestFlag bits.
  uint32_t flags = 0;
  const ThinkingBudget *thinkingBudget = nullptr;
  // Prompt tokens taken from a cached state. Every image whose pixels the request omits must end within them.
  uint32_t restoredTokens = 0;
  // Omitted selects the startup default. An explicit null pin selects base.
  RequestAdapter adapter{};
  std::optional<uint32_t> adapterActivation{};
};

// An image, or a video's group of two frames, as the run of tokens it fills: a placeholder per merged patch group, and
// for a tower with row breaks the text token between two rows of them.
// Cache identity needs the digest, because every image has the same placeholder ids.
struct ImageSpan final {
  uint32_t offset = 0;
  uint32_t tokens = 0;
  // In patches of the vision tower.
  uint32_t gridHeight = 0;
  uint32_t gridWidth = 0;
  uint64_t digestLo = 0;
  uint64_t digestHi = 0;
  // In pixels, before the padding to the grid; zero: the whole grid.
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;
  // The prefix that the model restores must then hold the image's rows.
  bool pixelsOmitted = false;
  // Two frames lie back to back in the pixels. `pool` is 1 for an image, else the tower's videoPool.
  uint32_t frames = 1;
  uint32_t pool = 1;

  [[nodiscard]] uint32_t end() const noexcept { return offset + tokens; }
  [[nodiscard]] ops::ImageGrid grid() const noexcept {
    return {gridHeight, gridWidth, contentHeight, contentWidth, frames, pool};
  }
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return grid().pixelBytes(patchPixels);
  }
  [[nodiscard]] uint64_t carriedPixelBytes(uint32_t patchPixels) const noexcept {
    return pixelsOmitted ? 0 : pixelBytes(patchPixels);
  }
  // Equal but for pixelsOmitted.
  [[nodiscard]] bool sameImage(ImageSpan other) const noexcept {
    other.pixelsOmitted = pixelsOmitted;
    return *this == other;
  }
  bool operator==(const ImageSpan &) const = default;
};

// Rows of an image's embeddings that stand side by side in the prompt from token `token` on.
struct ImageRun final {
  uint64_t token = 0;
  uint32_t row = 0;
  uint32_t rows = 0;
  bool operator==(const ImageRun &) const = default;
};

// The image's runs in prompt tokens [begin, end): one, or with `rowBreaks` one a row of its merged tokens.
[[nodiscard]] inline std::vector<ImageRun> imageRuns(const ImageSpan &span, bool rowBreaks, uint64_t begin,
                                                     uint64_t end) {
  const uint32_t line = rowBreaks ? span.grid().mergedWidth() : span.tokens;
  std::vector<ImageRun> runs;
  end = std::min<uint64_t>(end, span.end());
  for (uint64_t token = std::max<uint64_t>(begin, span.offset); token < end;) {
    const auto local = static_cast<uint32_t>(token - span.offset);
    const uint32_t column = local % (line + rowBreaks);
    const auto rows = static_cast<uint32_t>(std::min<uint64_t>(line - column, end - token));
    if (rows)
      runs.push_back({token, local / (line + rowBreaks) * line + column, rows});
    token += rows + rowBreaks;
  }
  return runs;
}

// The first rule the spans break, or none. `videoPool` is 0 for a tower that takes no video; `rowBreaks` is its
// layout's.
[[nodiscard]] inline std::optional<std::string_view>
imageSpansValidationError(std::span<const ImageSpan> spans, size_t promptTokens,
                          uint32_t patchPixels, uint32_t videoPool, bool rowBreaks) noexcept {
  uint64_t previousEnd = 0;
  for (const ImageSpan &span : spans) {
    const ops::ImageGrid grid = span.grid();
    if (span.frames != 1 && (!videoPool || span.frames != 2 || span.pool != videoPool))
      return "image span holds frames the model's tower does not take";
    if (span.frames == 1 && span.pool != 1)
      return "an image span of one frame is not pooled";
    if (!grid.valid() || grid.patches() > ops::kMaximumImagePatches)
      return "image grid must span whole merged tokens a side and stay within the patch limit";
    if (span.tokens != grid.promptTokens(rowBreaks))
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
  }
  return std::nullopt;
}

// A lane's recurrent state and draft context, immutable. The engine only pins it and counts its bytes.
class CompositeState {
public:
  virtual ~CompositeState() = default;
  [[nodiscard]] virtual uint64_t bytes() const noexcept = 0;
  [[nodiscard]] virtual uint64_t residentBytes() const noexcept { return bytes(); }
  // Whether the disk tier can ever take this state.
  [[nodiscard]] virtual bool writable() const noexcept { return false; }
  // Whether the disk tier takes the state now. The cache asks one writable state for all, so all must answer alike.
  [[nodiscard]] virtual bool canOffload() const noexcept { return false; }
  [[nodiscard]] virtual bool canPersist() const noexcept { return canOffload(); }
  // Writes the state to disk; the source is free as soon as the call returns. Null when the quota is full.
  [[nodiscard]] virtual std::unique_ptr<StateOffload>
  offload(std::function<void()>) const { return {}; }
  // As offload(), but from the state's own buffers, which must stay as they are until the ticket is ready.
  [[nodiscard]] virtual std::unique_ptr<StateOffload>
  persist(std::function<void()>) const { return {}; }
  // Keeps the label with a persistent disk copy once its write has landed.
  virtual void label(std::vector<std::byte>) const {}
};

struct DraftCaptureSpan final {
  uint32_t begin = 0;
  uint32_t end = 0;
  bool resetDraftState = false;
};

struct DraftBoundaryPlan final {
  uint32_t boundary = 0;
  uint32_t captureBegin = 0;
};

struct DraftContextPlan final {
  uint32_t replayBegin = 0;
  uint32_t replayEnd = 0;
  std::vector<DraftCaptureSpan> captureSpans;
  // Those of the cached states, then the prompt's end.
  std::vector<DraftBoundaryPlan> boundaries;
  // Whether the first capture continues the restored draft ring; if not, the restore skips the ring.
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

[[nodiscard]] DraftContextPlan
planDraftContext(uint32_t replayBegin, uint32_t replayEnd,
                 std::span<const uint32_t> materializationBoundaries);

[[nodiscard]] std::vector<DispatchDraftCaptureSpan>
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
  // Pass `pass` of `passes` over the target's layers, from layer `layer`; no other prefill between, the last commits.
  uint32_t pass = 0;
  uint32_t passes = 1;
  uint32_t layer = 0;
  model::PrefillLead lead{};
  // The most a decode cycle may take by its predicted cost; infinite while no prefill of its priority waits.
  double cycleBoundMilliseconds = std::numeric_limits<double>::infinity();
  // A prefill's image unit (Model::encodeImages) in the plan's place: it runs none of its rows, which are planned anew.
  bool images = false;

  // Whether a prefill's rows commit as it ends.
  [[nodiscard]] bool commitsRows() const noexcept { return !images && pass + 1 == passes; }
  [[nodiscard]] bool empty() const noexcept { return items.empty(); }
  [[nodiscard]] uint32_t width() const noexcept {
    return static_cast<uint32_t>(items.size());
  }
};

[[nodiscard]] inline BatchPlan followingPass(BatchPlan plan, uint32_t layers) noexcept {
  plan.layer = model::passLayers(plan.layer, plan.passes - plan.pass, layers).end;
  ++plan.pass;
  plan.lead = {};
  return plan;
}

enum class StateFailure : uint8_t { None, ConcurrencyLimit, MemoryPressure, VisionUnreadable };

struct StateAdmission final {
  std::optional<uint32_t> lane;
  StateFailure failure = StateFailure::None;
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;
  // What a refused start had matched. The caller keeps it while it reclaims, so that the retry finds it.
  std::shared_ptr<const void> held{};

  [[nodiscard]] bool granted() const noexcept { return lane.has_value(); }
};

// Buffers for one cached state that a command will fill. The ticket holds them until the GPU is done.
class StateReservation {
public:
  virtual ~StateReservation() = default;
};

// A state to capture after `tokens` tokens. A decode cycle seals it only if the lane kept the rows before it.
struct StateCapture final {
  uint32_t tokens = 0;
  std::shared_ptr<StateReservation> reservation;
};

struct ModelBatchItem final {
  uint64_t requestId = 0;
  uint64_t logicalPosition = 0;
  uint32_t tokenCount = 0;
  std::span<const uint32_t> pageTable;
  // Nonzero. Each page list equals its own at revision - 1 below pageTableFirstChanged.
  uint64_t pageTableRevision = 0;
  uint32_t pageTableFirstChanged = 0;
  // Null while no page holds only its index. The command lets it go before its ticket's wait() returns.
  std::shared_ptr<const model::KvPageSources> pageSources{};
  std::span<const uint32_t> inputTokens{};
  // Ascending page boundaries in (logicalPosition, logicalPosition + tokenCount]; at most one for a decode cycle.
  std::vector<StateCapture> stateCaptures{};
  // Table j holds, by logical page, the j-th page of each block's window unit. Empty without a window.
  std::span<const std::vector<uint32_t>> windowTables{};

  // A chunk attends before the next one fills its last page, and even a masked BF16 value there can add 0 x NaN. Clears
  // that page only if this chunk starts it and the command will fill it.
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
  // Zero from every pass but the last.
  uint32_t consumedPromptTokens = 0;
  std::vector<uint32_t> outputTokens;
  // Set by a stop token or the last score-only chunk, never by the output limit, which is the engine's.
  bool finished = false;
  DecodeStage nextDecodeStage = DecodeStage::Regular;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
  // Trailing output tokens without a KV row: a stop token or the last budgeted one. Never cache a block with them.
  uint32_t outputTokensWithoutKv = 0;
  // Raw final logits at the request's scoreTokens, in their order.
  std::vector<float> scoreLogits{};
  // The states of stateCaptures, in order; empty when the chunk did not commit or the lane did not keep the rows.
  std::vector<std::shared_ptr<const CompositeState>> capturedStates{};
  // This lane's own result is unusable, such as non-finite logits: only its request fails. A GPU fault is an exception.
  std::string failure{};
  // Blocks whose disk copies this lane could not read. Only this request ends, as retryable; never an exception.
  std::vector<uint64_t> unreadableKvBlocks{};
  // The first output token, reported before the decode cycle that writes its KV row, so that the client gets it now.
  std::optional<uint32_t> firstToken{};

  bool operator==(const ModelStepResult &) const = default;
};

// The parent of the root of a mask request's tree.
inline constexpr uint32_t kNoMaskParent = UINT32_MAX;

// Verify rows as a tree, each token with its parent's index; no tokens for the request's first token.
struct ModelMaskRequest final {
  uint64_t requestId = 0;
  std::vector<uint32_t> simulationTokens;
  std::vector<uint32_t> parents;
};

class ModelBatchTicket {
public:
  virtual ~ModelBatchTicket() = default;
  // Engine thread, at each of its wakes: asks for masks and lets a held selection go once they came.
  virtual void advance() {}
  [[nodiscard]] virtual std::vector<ModelMaskRequest> takeMaskRequests() {
    return {};
  }
  [[nodiscard]] virtual bool ownsMaskWait(uint64_t) const noexcept {
    return false;
  }
  virtual void abandonMask(uint64_t) noexcept {}
  [[nodiscard]] virtual bool ready() const noexcept = 0;
  // A ticket that waits for masks must be ready().
  [[nodiscard]] virtual std::vector<ModelStepResult> wait() = 0;
  // Valid once wait() has returned.
  [[nodiscard]] virtual model::CommandSample sample() const noexcept = 0;
};

namespace model {

// The attention of a block-sparse target: a verify row attends at most selectedBlocks blocks of blockTokens tokens. Up
// to denseHistoryTokens of history it reads the whole page table, which then holds only Full pages.
struct SparseKvShape final {
  uint32_t blockTokens = 0;
  uint32_t selectedBlocks = 0;
  uint32_t verifyRows = 0;
  uint32_t denseHistoryTokens = 0;

  // Rows' worth of spare slots, so that the lanes' selections do not evict each other's blocks.
  static constexpr uint32_t kSpareRows = 8;
  // Slots a layer of the hot block cache; with fewer free, a lane's resolve throws.
  [[nodiscard]] constexpr uint64_t laneSlots() const noexcept { return uint64_t{verifyRows} * selectedBlocks; }
  [[nodiscard]] constexpr uint64_t requiredSlots(uint32_t lanes) const noexcept {
    return lanes ? uint64_t{lanes} * laneSlots() + uint64_t{kSpareRows} * selectedBlocks : 0;
  }
  bool operator==(const SparseKvShape &) const = default;
};

struct ModelCapabilities final {
  uint32_t vocabularySize = 0;
  uint32_t maximumContextTokens = 0;
  // Set for a block-sparse target.
  std::optional<SparseKvShape> sparseKv;
  // The side of a square image patch.
  uint32_t imagePatchPixels = ops::kImagePatchPixels;
  // The pool of a video's two frames; 0 for a tower that takes no video.
  uint32_t videoPool = 0;
  // Whether a text token stands between two rows of an image's.
  bool imageRowBreaks = false;
};

// A disk copy of one block's page. Reads may come from any thread.
class KvCopy {
public:
  virtual ~KvCopy() = default;
  // Unique in the process.
  [[nodiscard]] virtual uint64_t id() const noexcept = 0;
  // Nothing when the bytes cannot be read.
  [[nodiscard]] virtual std::optional<std::span<const std::byte>>
  readAt(uint64_t offset, uint64_t bytes, std::span<std::byte> buffer) const noexcept = 0;
};

// Where a page reads its K/V: empty for a page that holds it, else the block and its disk copy.
struct KvPageSource final {
  uint64_t block = 0;
  std::shared_ptr<const KvCopy> copy;

  [[nodiscard]] bool indexed() const noexcept { return block != 0; }
};

// A request's page sources, immutable. Snapshots share chunks, so a cut copies only those from its first change on.
class KvPageSources final {
public:
  static constexpr uint32_t kChunkPages = 256;
  struct Chunk final {
    std::array<KvPageSource, kChunkPages> pages{};
    uint32_t indexPages = 0;
  };

  KvPageSources() = default;
  // Throws std::invalid_argument unless the chunks hold `pages` pages.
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
  // A page past the end reads its own K/V.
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

struct ModelMemoryAdmission final {
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;

  [[nodiscard]] bool granted() const noexcept { return allocationFailure == metal::AllocationFailure::None; }
};

// For its reads of spilled K/V a decode needs the hot block cache, a prefill staging for `pages` pages.
struct SpilledReadNeed final {
  WorkKind kind = WorkKind::Decode;
  uint32_t pages = 0;
};

// One bit per vocabulary token.
[[nodiscard]] constexpr uint32_t
maskWordsPerToken(uint32_t vocabularySize) noexcept {
  return static_cast<uint32_t>((uint64_t{vocabularySize} + 31) / 32);
}

// The tokens forced after `row`, past `selection`, or none; `forced` holds pairs of a row and a token.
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

struct ExecutionLimits final {
  static constexpr uint32_t maximumBatchWidth = SPLASH_MAXIMUM_BATCH_WIDTH;
  // A prefill chunk's rows.
  static constexpr uint32_t prefillTokenBudget = SPLASH_PREFILL_TOKEN_BUDGET;
  // KV pages from page 0 that startup warmup runs on.
  static constexpr uint32_t warmupKvPages = kv::pagesOf(prefillTokenBudget);
  static constexpr uint32_t defaultLanes = SPLASH_DEFAULT_LANES;
  // The decode warmups run one at a time, so they share these runway blocks. A lower one would serve as well.
  static constexpr uint32_t decodeWarmupBlock = 5;
  // Pages of the startup runway, in whole extents. Each lane's measured decode steps must fit in its share.
  [[nodiscard]] static constexpr uint32_t runwayPages(uint32_t extentPages, uint32_t lanes,
                                                      uint32_t blockPages) noexcept {
    const uint32_t pages =
        warmupKvPages * (lanes > defaultLanes ? lanes : defaultLanes) / defaultLanes * blockPages;
    return (pages + extentPages - 1) / extentPages * extentPages;
  }
  static constexpr uint32_t maximumStepRows = SPLASH_MAXIMUM_STEP_ROWS;
  [[nodiscard]] static constexpr uint32_t stepRows(uint32_t lanes) noexcept {
    return std::min(lanes * targetVerifyRows, maximumStepRows);
  }
  // The widths whose step costs a start measures; those between are priced from both neighbours.
  [[nodiscard]] static std::vector<uint32_t> measuredLanes(uint32_t lanes) {
    std::vector<uint32_t> widths;
    for (uint32_t width = 1; width < lanes; width = width < 8 ? width + 1 : 2 * width)
      widths.push_back(width);
    widths.push_back(lanes);
    return widths;
  }
  static constexpr uint32_t draftQueryRows = SPLASH_DRAFT_QUERY_ROWS;
  static constexpr uint32_t draftProposalTokens = SPLASH_DRAFT_PROPOSAL_TOKENS;
  static constexpr uint32_t targetVerifyRows = SPLASH_TARGET_VERIFY_ROWS;
  static constexpr uint32_t draftContextTokens = SPLASH_DRAFT_SLIDING_WINDOW;
  static constexpr uint32_t maximumDraftTargetLayers = 8;
  static constexpr uint32_t speculativeScratchTokens = SPLASH_SPECULATIVE_SCRATCH_TOKENS;
  // The retained verify rows, and a last token that never receives a KV row.
  static constexpr uint32_t maximumStepTokens = targetVerifyRows + 1;
  static constexpr uint32_t minimumScoreOptions = 2;
  static constexpr uint32_t maximumScoreOptions = 255;
};

static_assert(ExecutionLimits::draftQueryRows ==
              ExecutionLimits::draftProposalTokens + 1);
static_assert(ExecutionLimits::draftQueryRows <= ExecutionLimits::targetVerifyRows);
static_assert(ExecutionLimits::maximumStepRows >= ExecutionLimits::maximumBatchWidth * ExecutionLimits::draftQueryRows,
              "a decode step holds eight rows of each of the most lanes");

// The rows of a lane that fit in `room`: all, or whole attention tiles, so that a lane keeps the tiles it has alone.
[[nodiscard]] constexpr uint32_t chunkPartRows(uint32_t room, uint32_t rows) noexcept {
  return rows <= room ? rows : room / SPLASH_ATTENTION_TILE_ROWS * SPLASH_ATTENTION_TILE_ROWS;
}

// How a prefill command's lanes fill its chunks one after another; `rows` includes those a chunk leaves empty.
struct ChunkFill final {
  uint64_t rows = 0;
  uint32_t lanesPastChunk = 0;  // one at most: a group has one scratch cell for the state between a lane's parts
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

// The first limit a command breaks, or none. Any lane of a decode may hold Index pages.
[[nodiscard]] inline std::optional<std::string_view>
commandViolation(const CommandLimits &limits, const BatchPlan &plan,
                 std::span<const ModelBatchItem> items) noexcept {
  if (items.size() > limits.lanes)
    return "a command's lanes exceed the batch width";
  if (plan.kind != WorkKind::Prefill)
    return std::nullopt;
  if (plan.pass >= plan.passes || !plan.pass != !plan.layer ||
      plan.layer + (plan.passes - plan.pass) > limits.layers)
    return "a prefill command's passes are not ones the runtime runs";
  if (const PrefillLead &lead = plan.lead;
      lead && (items.size() != 1 || plan.pass || !limits.tableLayer || lead.end <= limits.tableLayer ||
               lead.end > model::leadLayers(plan.passes, limits, items.front().tokenCount) ||
               lead.rows % kv::kPageTokens || lead.rows <= lead.kFewRows ||
               lead.rows + lead.kFewRows >= std::min(items.front().tokenCount, ExecutionLimits::prefillTokenBudget)))
    return "a prefill command's lead is not one the runtime runs";
  ChunkFill fill;
  uint32_t indexed = 0;
  for (const ModelBatchItem &item : items) {
    fill.add(item.tokenCount);
    indexed += item.pageSources && item.pageSources->indexPages();
  }
  if (fill.rows > limits.commandRows)
    return "a prefill command's rows exceed its chunks";
  if (fill.lanesPastChunk > 1)
    return "several lanes' rows run past a prefill chunk";
  if (indexed > limits.indexPageLanes)
    return "a prefill command streams the history of more lanes than the runtime reads";
  return std::nullopt;
}

struct StateAllocationTracker final {
  std::atomic<uint64_t> bytes{0};
};

struct ModelMemoryPlan final {
  uint64_t laneStatePlannedAllocatedBytes = 0;
  uint64_t sharedPrefillPlannedAllocatedBytes = 0;
  uint64_t sharedDecodePlannedAllocatedBytes = 0;
  uint32_t lanes = ExecutionLimits::defaultLanes;
  // Included in sharedDecodePlannedAllocatedBytes: the page tables, and what a window adds to them.
  uint64_t pageTableBytes = 0;
  uint64_t windowTableBytes = 0;
  // Whether the decode arena holds the scratch of sharded selection, and its size.
  bool shardedSelection = true;
  uint64_t shardedSelectionBytes = 0;
  // The most context the arenas serve without that scratch.
  uint32_t contextCapTokens = std::numeric_limits<uint32_t>::max();
  // Whether a group's chunks run their experts in pairs, and the prefill scratch for it; zero where none can.
  bool joinsExperts = false;
  uint64_t joinedExpertBytes = 0;
  // The part of the plan's bytes for states and K/V that the scratch may take: one in this many.
  uint32_t joinedPart = 32;

  // Takes or gives back the scratch to fit the context a plan holds; true means that the plan must be made again.
  // `askedTokens` is zero for the automatic context.
  bool holdShardedSelection(uint32_t askedTokens, uint32_t heldTokens);
  // Of `kvBytes`, the plan's for states and K/V. True means that the plan must be made again.
  bool joinExperts(uint64_t kvBytes);
  // `requestedTokens` is zero for the automatic context.
  [[nodiscard]] static bool plannedWithShardedSelection(uint32_t requestedTokens);
};

// Counted before a model loads.
inline constexpr uint64_t kPipelineReserveBytes = 256ULL << 20;
inline constexpr uint64_t kRuntimeOverheadReserveBytes = 512ULL << 20;
// An upper bound of the lookup index's host bytes per token, with room for its vectors to reallocate.
inline constexpr uint64_t kLookupIndexTokenBytes = 89;

struct ModelMemoryActual final {
  uint64_t stateActualAllocatedBytes = 0;
  uint64_t sharedPrefillActualAllocatedBytes = 0;
  uint64_t sharedDecodeActualAllocatedBytes = 0;
  // The buffer through which a state goes to disk; zero without a disk tier.
  uint64_t stateStagingBytes = 0;
};

struct ModelTelemetry final {
  uint64_t stateAllocatedBytes = 0;
  // Pooled state buffers that no lane holds.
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
  // Entries dropped for space or by a reclaim.
  uint64_t imageEmbeddingEvictions = 0;
  // The encoder's scratch, the image rows kept for reuse, those that states in RAM hold, and all rows held.
  uint64_t visionArenaBytes = 0;
  uint64_t embeddingCacheBytes = 0;
  uint64_t stateHeldImageBytes = 0;
  uint64_t imageRowsBytes = 0;
  uint64_t constrainedMaskOverlapBatches = 0;
  uint64_t constrainedMaskOverlapRequests = 0;
  // Prefill chunks run again on the GPU because the Neural Engine's work failed.
  uint64_t aneFfnReruns = 0;
  // Whether decode cycles choose their rows by cost and acceptance.
  bool verifyBudget = false;
  // By lane count, the measured less the predicted time of a decode cycle.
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
};

// What the runtime's tests check of a warmup lane, which no public request can reproduce.
struct WarmupLaneResult final {
  ModelStepResult step;
  std::optional<uint32_t> pendingToken;

  bool operator==(const WarmupLaneResult &) const = default;
};

struct WarmupStepResult final {
  std::string detail;
  // Includes graph construction and the results, but not setup or teardown.
  double wallSeconds = 0.0;
  // In batch-plan order.
  std::vector<WarmupLaneResult> lanes;
};

// The SSD's reads for the chunk of a prompt that runs from a token; callable while a command runs.
class PromptReads {
public:
  virtual ~PromptReads() = default;
  [[nodiscard]] virtual uint64_t tokensAhead() const = 0;
  virtual void start(std::span<const uint32_t> prompt, uint32_t from) = 0;
  [[nodiscard]] virtual double milliseconds(std::span<const uint32_t> prompt, uint32_t from) = 0;
};

class Model : public PrefillWorkSource {
public:
  virtual ~Model() = default;
  virtual void checkHealth() {}
  [[nodiscard]] virtual StateAdmission begin(const ModelRequest &request) = 0;
  // suspend returns the state buffers and keeps only the host-side sampling state; resume replays the history. A
  // resume's maxNewTokens must leave output past the token already selected.
  virtual void suspend(uint64_t requestId) = 0;
  [[nodiscard]] virtual StateAdmission resume(const ModelRequest &request) = 0;
  // Null when a RAM state was copied at once; finish() commits a disk read. `completion` may only wake the engine.
  [[nodiscard]] virtual std::unique_ptr<StateRestore>
  beginRestore(uint64_t requestId, uint32_t boundary,
               std::shared_ptr<const CompositeState> state, bool restoreDraft,
               std::function<void()> completion) = 0;
  virtual void setDraftContextPlan(uint64_t requestId,
                                   DraftContextPlan plan) = 0;
  [[nodiscard]] virtual PromptReads *promptReads() const noexcept { return nullptr; }
  // A ticket that is ready at once need not call `completion`.
  [[nodiscard]] virtual std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
         std::function<void()> completion) = 0;
  // Whether the prefill item's rows reach an image that is not encoded.
  [[nodiscard]] virtual bool awaitsImages(const BatchItem &item) const {
    static_cast<void>(item);
    return false;
  }
  // Whether an image of the request's is encoded in part, which encoding another one would undo.
  [[nodiscard]] virtual bool encodesImage(uint64_t requestId) const {
    static_cast<void>(requestId);
    return false;
  }
  // Encodes the next part, of about `milliseconds`, of the images whose rows the prefill items reach. Null where none is
  // left, as submit() needs.
  [[nodiscard]] virtual std::unique_ptr<ModelBatchTicket>
  encodeImages(std::span<const BatchItem> items, double milliseconds, std::function<void()> completion) {
    static_cast<void>(items);
    static_cast<void>(milliseconds);
    static_cast<void>(completion);
    return nullptr;
  }
  // Buffers for the state at `tokens`. Null when the governor refuses; the caller may then free memory and retry.
  [[nodiscard]] virtual std::shared_ptr<StateReservation>
  reserveState(uint64_t requestId, uint32_t tokens, metal::AllocationFailure &refusal) = 0;
  // Whether decode cycles capture states, for which their lanes keep the draft windows current.
  [[nodiscard]] virtual bool capturesInDecode() const noexcept { return false; }
  // A lone decode may keep its reply's last page in unused prefill memory until the next prefill, suspension or end.
  // finishReply frees the lane first, and must be called just before end().
  [[nodiscard]] virtual std::shared_ptr<StateReservation> borrowReply(uint64_t) { return {}; }
  [[nodiscard]] virtual uint32_t stagedReply(uint64_t) const noexcept { return 0; }
  [[nodiscard]] virtual std::shared_ptr<const CompositeState>
  finishReply(uint64_t) { return {}; }
  // Copies the state at the request's current page boundary. Null when the governor refuses; the caller may retry.
  [[nodiscard]] virtual std::shared_ptr<const CompositeState> snapshot(uint64_t requestId) = 0;
  // Bytes that staging `pages` pages of history would allocate now.
  [[nodiscard]] virtual uint64_t stagingShortfall(uint64_t, uint32_t) const { return 0; }
  // The hot block cache's floor for `lanes` lanes that decode over Index pages.
  [[nodiscard]] virtual uint64_t hotFloorBytes(uint32_t) const { return 0; }
  // Bytes the hot block cache's floors lack for these requests, counted once for them all.
  [[nodiscard]] virtual uint64_t hotFloorShortfall(std::span<const uint64_t>) const { return 0; }
  // Memory for the request's reads of spilled K/V, held until it ends or is suspended.
  [[nodiscard]] virtual ModelMemoryAdmission reserveSpilledReads(uint64_t, SpilledReadNeed) { return {}; }
  // Whether the disk tier takes a state from a lane now; the quota is checked only by the write.
  [[nodiscard]] virtual bool canSnapshotToDisk() const noexcept { return false; }
  // Writes the state at the current page boundary from the lane's own buffers. Null when the quota is full.
  [[nodiscard]] virtual std::unique_ptr<StateOffload>
  snapshotToDisk(uint64_t, std::function<void()>) { return {}; }
  // How many cached states must go before a lane can start; no value if no number of them is enough.
  [[nodiscard]] virtual std::optional<uint32_t> statesToActivate() const noexcept { return 0; }
  // Bytes releaseIdleBuffer(keepLane) would free in all after `evictedStates` more evictions and, with `afterStart`, a
  // new lane's start. Must never be more than it frees.
  [[nodiscard]] virtual uint64_t idleBufferBytes(uint32_t evictedStates, bool afterStart,
                                                 bool keepLane) const noexcept {
    static_cast<void>(evictedStates);
    static_cast<void>(afterStart);
    static_cast<void>(keepLane);
    return 0;
  }
  // State bytes that a lane's start allocates because the idle pool lacks them.
  [[nodiscard]] virtual uint64_t startStateBytes() const noexcept { return 0; }
  // The most a start allocates for its images past the restored prefix, as though none were encoded yet.
  [[nodiscard]] virtual uint64_t imageStartBytes(const ModelRequest &request) const {
    static_cast<void>(request);
    return 0;
  }
  // The default fits a model that reads no spilled K/V.
  [[nodiscard]] virtual CommandLimits commandLimits() const noexcept {
    return {.commandRows = ExecutionLimits::prefillTokenBudget};
  }
  // Non-null identity for owners that change resident int8 MoE prefill.
  [[nodiscard]] virtual const void *routedPrefillAdapter(const RequestAdapter &) const noexcept { return nullptr; }
  // By default dense attention in one layer, with nothing read.
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes) const override {
    CommandWork work;
    for (const PrefillLane &lane : lanes)
      work.attentionPairs += lane.rows * uint64_t{lane.position} + uint64_t{lane.rows} * (lane.rows + 1) / 2;
    work.layerAttentionPairs = work.attentionPairs;
    return work;
  }
  // One buffer a call, so that a denied allocation frees only what it needs. Zero when none is idle; keepLane keeps
  // those the next lane starts from.
  [[nodiscard]] virtual uint64_t releaseIdleBuffer(bool keepLane) noexcept = 0;
  [[nodiscard]] uint64_t releaseIdleBuffers(bool keepLane) noexcept {
    uint64_t bytes = 0;
    while (const uint64_t buffer = releaseIdleBuffer(keepLane))
      bytes += buffer;
    return bytes;
  }
  // Reads a little for later requests; false once nothing is left to read.
  [[nodiscard]] virtual bool readIdle() { return false; }
  // Stable for the model's lifetime.
  [[nodiscard]] virtual std::span<ElasticPool *const> pools() noexcept { return {}; }
  // Holds nothing between requests, so the engine may release it while idle. Null if the model keeps its own.
  [[nodiscard]] virtual WeightMemory *stepScratch() noexcept { return nullptr; }
  // Why the mask is unusable, or nothing. `forced` holds pairs of a mask row and a token, the rows ascending.
  [[nodiscard]] virtual std::optional<std::string>
  provideMask(uint64_t requestId, std::span<const uint32_t> words, std::span<const uint32_t> forced) = 0;
  virtual void end(uint64_t requestId) = 0;
};

enum class PrefillWarmup : uint8_t { Run, RunFirstLayers, PipelinesOnly };

class RuntimeModel : public Model {
public:
  ~RuntimeModel() override = default;

  [[nodiscard]] virtual std::shared_ptr<const PreparedLoraAdapter>
  prepareRequestAdapter(const std::filesystem::path &, const metal::AllocationAdmission &, const AdapterReuse &,
                        bool /*baseResident*/, const AdapterOwner &) {
    throw std::invalid_argument("the running model does not support native LoRA registration");
  }
  virtual void releaseAdapterWorkspace() noexcept {}

  // The fewest rows of each class of prefill chunk whose kernels the start
  // warms (ops::ExecutionPlans::prefillRowClasses, of the target's MoE
  // blocks and hyper-connection norms).
  [[nodiscard]] virtual std::vector<uint32_t> prefillRowClasses() const = 0;
  [[nodiscard]] virtual std::string activationsDescription(uint32_t contextTokens) const = 0;
  // Actual rows, 1..prefillTokenBudget, not padded ones.
  virtual WarmupStepResult warmupPrefill(uint32_t rows, PrefillWarmup warmup = PrefillWarmup::Run) = 0;
  [[nodiscard]] virtual bool runsDecodeWarmup(uint32_t width) const = 0;
  virtual WarmupStepResult warmupDecodeBatch(uint32_t width) = 0;
  // Creates the pipelines of widths that run no warmup; `prepared` takes each as it is done.
  virtual void prepareDecodeBatches(std::span<const uint32_t> widths,
                                    const std::function<void(uint32_t width)> &prepared) = 0;
  virtual WarmupStepResult warmupCompositeStateRestore() = 0;
  [[nodiscard]] virtual ModelMemoryActual actualRuntimeMemory() const = 0;
  [[nodiscard]] virtual ModelTelemetry telemetry() const noexcept = 0;
  // Set between commands only; it changes commandLimits(). Null for the GPU alone.
  virtual void setAneFfn(ops::AneFfn *split) { static_cast<void>(split); }
  // Runs `use` between commands on prefill buffers it may overwrite. Throws if the runtime has none.
  using PrefillFfnUse =
      std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  virtual void withPrefillFfn(const PrefillFfnUse &use) {
    static_cast<void>(use);
    throw std::logic_error("the runtime has no prefill buffers of a dense FFN");
  }
};

} // namespace model
} // namespace splash
