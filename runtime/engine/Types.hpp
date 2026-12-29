#pragma once

#include "model/Model.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace splash::engine {

// The protocol's priority byte.
enum class RequestPriority : uint8_t {
  Foreground = 0,
  Normal = 1,
  Background = 2,
};

struct StepResult final {
  uint64_t requestId = 0;
  uint32_t consumedPromptTokens = 0;
  bool finished = false;
  DecodeStage nextDecodeStage = DecodeStage::Regular;
  // A resumed prefill that reached only rows completed before suspension.
  bool replayOnly = false;
};

// A Resident request may turn to Spill, which keeps only a landed page's index in memory, its K/V in the SSD cache.
enum class KvMode : uint8_t { Resident, Spill };

// The protocol's reason byte in Done.
enum class EngineFinishReason : uint8_t {
  Stop = 0,
  Length = 1,
  Cancelled = 2,
};

// `cycles` counts the decode steps that verified a draft.
struct SpeculativeCounts final {
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
  uint32_t cycles = 0;

  bool operator==(const SpeculativeCounts &) const = default;
};

// The API's cache_salt, hashed; zero without one. KV and states are shared only within a salt.
struct CacheSalt final {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const CacheSalt &) const = default;
};

// A tool call opens with `tag`, which may open another message too; `mark` ends what only a call holds next, kAnyToken
// before fewer tokens. All kAnyToken where no call may open.
inline constexpr uint32_t kAnyToken = 0xFFFFFFFFU;
struct CallOpening final {
  uint32_t tag = kAnyToken;
  std::array<uint32_t, 4> mark{kAnyToken, kAnyToken, kAnyToken, kAnyToken};
  bool operator==(const CallOpening &) const = default;
};

struct EngineRequest final {
  uint64_t id = 0;
  RequestPriority priority = RequestPriority::Normal;
  std::vector<uint32_t> prompt;
  // Trailing prompt tokens the next turn may render differently: states go before them. Zero when unknown.
  uint32_t generationPromptTokens = 0;
  // Where the system prompt and tools end, which other conversations may share. Zero when there is none.
  uint32_t headTokens = 0;
  CallOpening callOpening;
  std::vector<ImageSpan> images;
  // Of the images whose pixels are not omitted, in span order.
  std::vector<uint8_t> imagePixels;
  uint32_t maxNewTokens = 0;
  SamplingParameters sampling;
  ConstraintMode constraint = ConstraintMode::None;
  double deadlineMilliseconds = 0.0;
  bool returnProgress = false;
  // Scoring: returns the raw logits of these ids at the last position. maxNewTokens must be zero.
  std::vector<uint32_t> scoreTokens{};
  // RequestFlag bits.
  uint32_t flags = 0;
  // Set only where a budget caps the thinking.
  std::optional<ThinkingBudget> thinkingBudget;
  CacheSalt cacheSalt;

  [[nodiscard]] ModelRequest modelView() const noexcept {
    return {id,           prompt,   images,     imagePixels,
            maxNewTokens, sampling, constraint, scoreTokens,
            flags,        thinkingBudget ? &*thinkingBudget : nullptr};
  }
};

// One request's engine work, handed to EngineEventSink::completed. Fixed size, so the engine adds into it per command
// without allocating.
struct EngineRequestTiming final {
  // Cached depth the first admission restored; 0 for a cold request.
  uint32_t prefillStartTokens = 0;
  // Rows computed, replayed ones included.
  uint32_t prefilledTokens = 0;
  // The full wall of every command and pass the lane rode in, not a per-lane share; image units are left out.
  uint64_t prefillWallMicros = 0;
  uint64_t decodeWallMicros = 0;
  uint32_t decodeSteps = 0;
  // For memory or a higher priority, and those taken in the Decode or WaitingMask phase.
  uint32_t suspensions = 0;
  uint32_t decodeSuspensions = 0;
  // Prefill rows that recomputed tokens processed before a suspension.
  uint32_t replayTokens = 0;

  bool operator==(const EngineRequestTiming &) const = default;
};
static_assert(std::is_trivially_copyable_v<EngineRequestTiming>);

// How the engine ends a request other than by its own output. Cancelled and Stopped finish it; the rest fail it.
enum class LaneOutcome : uint8_t {
  Cancelled,
  // The client matched a stop condition in the output, so it counts as completed.
  Stopped,
  DeadlineExceeded,
  ResourceTimeout,
  // Does not fit even alone with an empty cache, so a retry fails the same way.
  CapacityExhausted,
  ModelResultInvalid,
  InvalidMask,
  // The server left a token-mask request unanswered.
  MaskTimeout,
  // The SSD cache could not read the request's KV back. Its copies are given up, so a retry recomputes it.
  KvUnreadable,
  // The vision tower could not be read at the image; the next image tries again.
  VisionUnreadable,
  // Its KV must go to the SSD cache, whose daily write budget is spent.
  KvWriteBudget,
  // The SSD cache cannot hold its KV even alone, so a retry fails the same way.
  KvDiskQuota,
  // The pixels sent are of no image it awaits, or not of its grid's size.
  InvalidPixels,
  PixelLimit,
  PixelStagingBusy,
};

struct LaneOutcomeWire final {
  std::string_view code;
  bool retryable;
};

[[nodiscard]] constexpr LaneOutcomeWire
laneOutcomeWire(LaneOutcome outcome) noexcept {
  switch (outcome) {
  case LaneOutcome::Cancelled:
    return {"cancelled", false};
  case LaneOutcome::Stopped:
    return {"stopped", false};
  case LaneOutcome::DeadlineExceeded:
    return {"deadline_exceeded", false};
  case LaneOutcome::ResourceTimeout:
    return {"resource_timeout", true};
  case LaneOutcome::CapacityExhausted:
    return {"capacity_exhausted", false};
  case LaneOutcome::ModelResultInvalid:
    return {"model_result_invalid", false};
  case LaneOutcome::InvalidMask:
    return {"invalid_mask_response", false};
  case LaneOutcome::MaskTimeout:
    return {"mask_timeout", true};
  case LaneOutcome::KvUnreadable:
    return {"kv_unreadable", true};
  case LaneOutcome::VisionUnreadable:
    return {"vision_unreadable", false};
  case LaneOutcome::KvWriteBudget:
    return {"kv_write_budget", true};
  case LaneOutcome::KvDiskQuota:
    return {"kv_disk_quota", false};
  case LaneOutcome::InvalidPixels:
    return {"invalid_image_pixels", false};
  case LaneOutcome::PixelLimit:
    return {"limit_exceeded", false};
  case LaneOutcome::PixelStagingBusy:
    return {"image_staging_busy", true};
  }
}

// What a request that does not fit even alone lacked. The values are on the wire.
enum class CapacityLimit : uint8_t { None = 0, Memory = 1, ImageMemory = 2, ClosedDisk = 3, DiskQuota = 4, DiskSpace = 5 };

// The most prompt tokens the limit holds for this request alone, with its first output token; 0 where unknown.
struct CapacityShortfall {
  CapacityLimit limit = CapacityLimit::None;
  uint32_t fitsTokens = 0;

  bool operator==(const CapacityShortfall &) const = default;
};

inline constexpr std::string_view kDeadlineExceededMessage =
    "request deadline exceeded";

// In percent: at 50 each command waits as long as it ran.
inline constexpr uint32_t kLeastGpuSharePercent = 50;

// Each interval counts once, for the first that applies; UnitWait: for a decoder whose memory lands.
enum class TtftPart : uint8_t { OwnPrefill, ClaimWait, Decode, OtherPrefill, UnitWait, Rest };
inline constexpr size_t kTtftParts = 6;
using TtftParts = std::array<double, kTtftParts>;

// Where the state a request resumes from was; Disk only when memory held no copy. The values are on the wire.
enum class StateSource : uint8_t { None = 0, Memory = 1, Disk = 2 };

// KvWithoutState: KV past the resumed state, read again. DiskReadFailed: less after a failed read. On the wire.
enum class ReuseEnd : uint8_t { NothingMatched = 0, PrefixEnd = 1, KvWithoutState = 2, DiskReadFailed = 3 };
inline constexpr size_t kReuseEnds = 4;

struct StartFound {
  // The tokens of the state it resumes from, zero for a cold start.
  uint32_t matchedPromptTokens = 0;
  // The tokens whose KV the cache matched, the resumed state's included.
  uint32_t prefixTokens = 0;
  StateSource stateSource = StateSource::None;
  // A matched block past the state once held a state that is gone from both tiers.
  bool lostState = false;
  ReuseEnd reuseEnd = ReuseEnd::NothingMatched;
  // The end of the matched KV, the tokens read again or those the failed read would have restored, by reuseEnd.
  uint32_t reuseEndTokens = 0;
};

// A completed command, one pass of a prefill command, or an image unit, which has no input tokens.
struct CompletedBatch {
  WorkKind kind = WorkKind::Decode;
  uint32_t width = 0;
  uint32_t inputTokens = 0;
  uint32_t outputTokens = 0;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
  double wallMilliseconds = 0.0;
  // From the previous one's retirement, or its own plan after idleness, to its retirement.
  double cycleMilliseconds = 0.0;
};

class EngineEventSink {
public:
  virtual ~EngineEventSink() = default;
  virtual void batchCompleted(const CompletedBatch &batch) = 0;
  virtual void started(uint64_t requestId, const StartFound &found,
                       uint32_t lane) = 0;
  virtual void promptProgress(uint64_t, uint32_t) {}
  // Called before the request's first tokens; TtftPart::Rest is 0.
  virtual void firstTokenParts(uint64_t, const TtftParts &) {}
  virtual void tokens(uint64_t requestId, std::span<const uint32_t> tokens) = 0;
  virtual void maskRequested(const ModelMaskRequest &request) = 0;
  // Asks for the pixels of these image spans (ascending indexes); the request starts once they are there.
  virtual void pixelsRequested(uint64_t requestId, std::span<const uint32_t> spans) = 0;
  // bounded: ended at the engine's own limit. deduplicatedTokens: past the resumed prefix, from cached blocks.
  virtual void completed(uint64_t requestId, EngineFinishReason reason, bool bounded,
                         uint32_t promptTokens, uint32_t completionTokens,
                         uint32_t deduplicatedTokens,
                         std::span<const float> optionLogits,
                         const SpeculativeCounts &speculation,
                         const EngineRequestTiming &timing) = 0;
  // retryAfterSeconds is 0 for at once. capacity is set for a request that does not fit even alone.
  virtual void failed(uint64_t requestId, LaneOutcome outcome,
                      std::string message, uint32_t retryAfterSeconds,
                      CapacityShortfall capacity) = 0;
};

} // namespace splash::engine
