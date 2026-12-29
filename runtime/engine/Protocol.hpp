#pragma once

#include "engine/Types.hpp"
#include "model/Model.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// server/protocol.py does the reverse; both must agree on every byte.
namespace splash::protocol {

inline constexpr uint16_t kProtocolVersion = 22;
// A frame is its header, the magic "SPLH", the u16 protocol version, the
// u16 FrameType and the u64 payload length, then the payload.
inline constexpr size_t kFrameHeaderBytes = 16;
inline constexpr uint32_t kStatusSchemaVersion = 9;
// The largest payload is one image's pixels, which stay far below this.
inline constexpr uint64_t kAbsoluteMaxFramePayloadBytes =
    256ULL * 1024 * 1024;

// Every integer is little-endian on the wire, prompt and token words included.
enum class FrameType : uint16_t {
  Request = 0x0001,
  Cancel = 0x0002,
  MaskResponse = 0x0003,
  StatusRequest = 0x0004,
  ReleaseRequest = 0x0005,
  Stop = 0x0006,
  GpuShare = 0x0007,
  ImagePixels = 0x0008,

  Ready = 0x0100,
  Start = 0x0101,
  Tokens = 0x0102,
  MaskRequest = 0x0103,
  Done = 0x0104,
  Error = 0x0105,
  StatusJson = 0x0107,
  PromptProgress = 0x0108,
  StartFailed = 0x0109,
  Warming = 0x010A,
  PixelsRequest = 0x010B,
};

enum class FailureClass : uint8_t {
  // Rejects one request; the stream goes on.
  RequestError = 1,
  // The supervisor must replace the engine.
  EngineUnhealthy = 2,
  // Framing is no longer trusted, or a client frame failed without naming its request: the stream must close.
  ProtocolFatal = 3,
};

[[nodiscard]] bool connectionMustClose(FailureClass failureClass);

enum class IssueCode : uint16_t {
  None = 0,
  BadMagic,
  UnsupportedVersion,
  UnknownFrameType,
  FrameTooLarge,
  InvalidPayloadLength,
  TruncatedFrame,
  InvalidRequestId,
  InvalidEnumValue,
  InvalidDeadline,
  InvalidSampling,
  InvalidCount,
  InvalidConstraint,
  InvalidErrorClassification,
  LimitExceeded,
  IntegerOverflow,
  AllocationFailure,
};

[[nodiscard]] std::string_view issueCodeName(IssueCode code);

struct ProtocolIssue {
  FailureClass failureClass = FailureClass::ProtocolFatal;
  IssueCode code = IssueCode::None;
  uint64_t requestId = 0;
  std::string message;

  [[nodiscard]] std::string describe() const;
  bool operator==(const ProtocolIssue &) const = default;
};

template <typename T> struct ProtocolResult {
  std::optional<T> value;
  std::optional<ProtocolIssue> issue;

  [[nodiscard]] explicit operator bool() const noexcept {
    return value.has_value() && !issue.has_value();
  }
};

// Must pass validateLimits before use: the codec and the frame parser do not check them again.
struct ProtocolLimits {
  uint64_t maxFramePayloadBytes = kAbsoluteMaxFramePayloadBytes;
  uint64_t maxStatusJsonBytes = 32ULL * 1024 * 1024;
  uint64_t maxErrorStringBytes = 1ULL * 1024 * 1024;
  uint32_t maxPromptTokens = 1U << 20;
  uint32_t maxLogicalOutputTokens = 1U << 20;
  uint32_t maxTokenBatch = 4096;
  uint32_t maxSimulationTokens = 32;
  uint32_t maxMaskWords = 1U << 20;
  uint32_t maxImageSpans = 1024; // must equal server/protocol.py's MAX_IMAGE_SPANS
  uint32_t imagePatchPixels = ops::kImagePatchPixels; // the side of a grid's patch
  // The pool the served tower gives a span of two frames; 0 refuses such spans.
  uint32_t videoPool = 0;
  // Whether a span holds a text token between two rows of an image's.
  bool imageRowBreaks = false;
};

[[nodiscard]] std::optional<ProtocolIssue>
validateLimits(const ProtocolLimits &limits);

// A request payload starts with these fields, at these byte offsets:
//    0 u64 requestId
//    8 u8  priority
//    9 u8  constraint
//   10 u64 absoluteDeadlineUnixMicros
//   18 u64 remainingDeadlineMicros
//   26 u32 logicalMaxOutputTokens
//   30 u32 prompt token count
//   34 u32 image span count
//   38 sampling: f32 temperature, f32 topP, u32 topK, f32 presencePenalty,
//      f32 frequencyPenalty, f32 repetitionPenalty, f32 minP, u64 seed
//   74 u32 score token count
//   78 u32 generationPromptTokens
//   82 u32 flags
//   86 u64 cacheSalt.lo, u64 cacheSalt.hi
//  102 u32 thinkingBudget.tokens, kNoThinkingBudget for none
//  106 u32 thinking end token count, u32 thinkingBudget.alsoEnds, zero
//      without a budget
//  114 u32 headTokens
//  118 u32 thinking start token count, zero without a self-opening budget
//  122 callOpening: u32 tag, 4 u32 mark
//  142 u32 lookup word count, zero without alternative prompt views
// then the prompt tokens, the 40-byte image spans (u32 offset, tokens, grid
// height and width in patches, content height and width in pixels, u64 digest
// low and high halves), the score tokens, the thinking end tokens, the
// thinking start tokens, lookup words (UINT32_MAX separates views)
// and, with kSpanFramesFlag, a u32 frame count for each
// image span (ImageSpan::frames; without it, each span holds one frame). A
// request carries no pixels: the engine asks for the pixels of the images its
// start encodes (PixelsRequestEvent), which the client sends one image a
// frame (ImagePixelsFrame), a video group's two frames in one.
inline constexpr uint64_t kRequestFixedBytes = 146;
inline constexpr uint32_t kNoThinkingBudget = 0xFFFFFFFFU;
// An end holds at least one token. Only a model that opens its thinking itself has a start.
inline constexpr uint32_t kMaximumThinkingEndTokens = 64;
inline constexpr uint32_t kMaximumThinkingStartTokens = 8;
// A spent budget excludes the recipient after these tokens, so they must fit the sampling kernel's context.
static_assert(kMaximumThinkingStartTokens - 2 <= SPLASH_EXCLUSION_CONTEXT_TOKENS);

// These share the request flags word with the RequestFlag bits, to which bit 4 is left.
// Asks for PromptProgressEvents.
inline constexpr uint32_t kReturnProgressFlag = 1U << 1;
inline constexpr uint32_t kMaxLookupWords = 8192;
// The request ends with its image spans' frame counts.
inline constexpr uint32_t kSpanFramesFlag = 1U << 5;
static_assert(!((kReturnProgressFlag | kSpanFramesFlag) & kRequestFlagBits));

struct RequestFrame {
  uint64_t requestId = 0;
  engine::RequestPriority priority = engine::RequestPriority::Normal;

  // Wall-clock UTC, and what the sender had left of it; admission honors the earlier.
  uint64_t absoluteDeadlineUnixMicros = 0;
  uint64_t remainingDeadlineMicros = 0;

  uint32_t logicalMaxOutputTokens = 0;
  std::vector<uint32_t> promptTokens;
  // Sorted and non-overlapping. Their pixels follow when the engine asks for them.
  std::vector<ImageSpan> imageSpans;
  // Score requests require the defaults, seed aside.
  SamplingParameters sampling;
  ConstraintMode constraint = ConstraintMode::None;
  // Score-only mode: 2..255 distinct ids, no output tokens, text-only, unconstrained and greedy.
  std::vector<uint32_t> scoreTokens{};
  std::vector<uint32_t> lookupTokens{};
  // Trailing prompt tokens of the chat template's generation prompt, fewer than the prompt's; zero when unknown.
  uint32_t generationPromptTokens = 0;
  // Where the prompt's head (a system prompt and tools) ends, before the prompt's end; zero without one.
  uint32_t headTokens = 0;
  engine::CallOpening callOpening;
  // RequestFlag bits and kReturnProgressFlag.
  uint32_t flags = 0;
  // The request's cache_salt as the server hashed it; zero without one.
  engine::CacheSalt cacheSalt;
  // Only where a budget caps the thinking; never on a score request.
  std::optional<ThinkingBudget> thinkingBudget;

  bool operator==(const RequestFrame &) const = default;
};

// The other payloads, in wire order; counts precede what they count, and
// the variable parts come last:
//   Cancel         u64 requestId
//   MaskResponse   u64 requestId, u64 maskRequestId, u32 count, u32 forced
//                  count, u32 words, u32 forced tokens
//   StatusRequest  u64 correlationId
//   ReleaseRequest u64 correlationId
//   Stop           u64 requestId
//   GpuShare       u64 correlationId, u32 percent
//   ImagePixels    u64 requestId, u32 span index, the image's pixels
//   Ready          u32 maxConcurrentRequests, u32 maxContextTokens, u8 vision,
//                  u32 vocabularySize, u32 maskRows, u32 stop token count,
//                  u32 stop tokens, the replies file's path
//   Start          u64 requestId, u32 lane, u32 matchedPromptTokens,
//                  u32 prefixTokens, u8 stateSource, u8 lostState, u8 reuseEnd,
//                  u32 reuseEndTokens
//   PromptProgress u64 requestId, u32 processedTokens, u64 elapsedMicros
//   Tokens         u64 requestId, u32 sequenceOffset, u32 count, u32 tokens
//   MaskRequest    u64 requestId, u64 maskRequestId, u32 wordsPerMask,
//                  u32 count, u32 simulation tokens, u32 their parents
//   PixelsRequest  u64 requestId, u32 count, u32 span indices
//   Done           u64 requestId, u8 reason, u8 bounded, u32 promptTokens,
//                  u32 completionTokens, u64 prefillMicros, u64 decodeMicros,
//                  u64 wallMicros, u32 deduplicatedTokens, u32 draftedTokens,
//                  u32 acceptedDraftTokens, u32 speculative cycles, u32 count,
//                  f32 option logits
//   Error          u8 failureClass, u8 retryable, u32 retryAfterSeconds,
//                  u64 requestId, u8 capacityLimit, u32 fitsTokens, u32 code
//                  bytes, u32 message bytes, the code, the message
//   StatusJson     u64 correlationId, the JSON
//   StartFailed    u8 kind, u8 bound, u64 requiredBytes, u64 budgetBytes,
//                  u32 planContextTokens, u32 message bytes, the message
//   Warming        u32 stepsDone, u32 steps
struct CancelFrame {
  uint64_t requestId = 0;

  bool operator==(const CancelFrame &) const = default;
};

struct MaskResponseFrame {
  uint64_t requestId = 0;
  uint64_t maskRequestId = 0;
  std::vector<uint32_t> maskWords;
  // Pairs of a mask row and a token forced after its path, the rows ascending and each row's tokens in order.
  std::vector<uint32_t> forcedTokens;

  bool operator==(const MaskResponseFrame &) const = default;
};

struct StatusRequestFrame {
  uint64_t correlationId = 0;

  bool operator==(const StatusRequestFrame &) const = default;
};

// Gives the weights back if the engine holds no request; the answering StatusJson's `weights` says so.
struct ReleaseRequestFrame {
  uint64_t correlationId = 0;

  bool operator==(const ReleaseRequestFrame &) const = default;
};

// Finishes the request as Stop, or cancels it before its first token. A Done event still follows.
struct StopFrame {
  uint64_t requestId = 0;

  bool operator==(const StopFrame &) const = default;
};

// Percent of the time the GPU works, from kLeastGpuSharePercent. Answered by a StatusJson.
struct GpuShareFrame {
  uint64_t correlationId = 0;
  uint32_t percent = 100;

  bool operator==(const GpuShareFrame &) const = default;
};

// The uint8 RGB pixels the engine asked for, of one span's grid of imagePatchPixels patches, its frames back to back.
struct ImagePixelsFrame {
  uint64_t requestId = 0;
  uint32_t span = 0;
  std::vector<uint8_t> pixels;

  bool operator==(const ImagePixelsFrame &) const = default;
};

// Sent before Ready, as the warm-up begins and as each of its steps ends.
struct WarmingEvent {
  // Counts the steps that memory kept from running too.
  uint32_t stepsDone = 0;
  uint32_t steps = 0;

  bool operator==(const WarmingEvent &) const = default;
};

struct ReadyEvent {
  uint32_t maxConcurrentRequests = 0;
  // The context this start serves, which can be less than was asked for or than an earlier start served.
  uint32_t maxContextTokens = 0;
  // Without vision each request with an image span is rejected with a request error.
  bool vision = false;
  // The tokens a mask covers, and those that end generation.
  uint32_t vocabularySize = 0;
  std::vector<uint32_t> stopTokens{};
  // The rows of one mask request: one before the anchor and one after each row of a verify block.
  uint32_t maskRows = 0;
  // Where the server keeps its replies' tokens for this engine's persistent cache; empty without one.
  std::string repliesFile{};

  bool operator==(const ReadyEvent &) const = default;
};

struct StartEvent {
  uint64_t requestId = 0;
  uint32_t lane = 0;
  uint32_t matchedPromptTokens = 0;
  uint32_t prefixTokens = 0;
  engine::StateSource stateSource = engine::StateSource::None;
  bool lostState = false;
  engine::ReuseEnd reuseEnd = engine::ReuseEnd::NothingMatched;
  uint32_t reuseEndTokens = 0;

  bool operator==(const StartEvent &) const = default;
};

struct PromptProgressEvent {
  uint64_t requestId = 0;
  uint32_t processedTokens = 0;
  uint64_t elapsedMicros = 0;

  bool operator==(const PromptProgressEvent &) const = default;
};

struct TokensEvent {
  uint64_t requestId = 0;
  uint32_t sequenceOffset = 0;
  std::vector<uint32_t> tokens;

  bool operator==(const TokensEvent &) const = default;
};

struct MaskRequestEvent {
  uint64_t requestId = 0;
  uint64_t maskRequestId = 0;
  uint32_t wordsPerMask = 0;
  std::vector<uint32_t> simulationTokens;
  // Each token's parent among them, kNoMaskParent for the first.
  std::vector<uint32_t> parents;

  // For the state before the first token and after each token's path, one more than the tokens.
  bool operator==(const MaskRequestEvent &) const = default;
};

// Asks for the images' pixels the engine lacks, by span index, ascending. The request starts once all are there.
struct PixelsRequestEvent {
  uint64_t requestId = 0;
  std::vector<uint32_t> spans;

  bool operator==(const PixelsRequestEvent &) const = default;
};

struct DoneEvent {
  uint64_t requestId = 0;
  engine::EngineFinishReason reason = engine::EngineFinishReason::Length;
  uint32_t promptTokens = 0;
  uint32_t completionTokens = 0;
  uint64_t prefillMicros = 0;
  uint64_t decodeMicros = 0;
  uint64_t wallMicros = 0;
  // Raw logits at the request's scoreTokens, in their order. Empty for generation and for cancelled or failed scoring.
  std::vector<float> optionLogits{};
  // Tokens past the cached prefix whose K/V came from cached blocks that another request computed.
  uint32_t deduplicatedTokens = 0;
  // Its speculative decoding; zero without a draft and for scoring.
  engine::SpeculativeCounts speculation{};
  // A Length end at a bound of the engine's own, short of the request's maximum.
  bool bounded = false;

  bool operator==(const DoneEvent &) const = default;
};

struct ErrorEvent {
  FailureClass failureClass = FailureClass::RequestError;
  uint64_t requestId = 0;
  bool retryable = false;
  std::string code;
  std::string message;
  // Seconds after which a retry of a retryable request error may succeed; 0 for at once.
  uint32_t retryAfterSeconds = 0;
  // What a request that cannot fit even alone lacked, and the prompt tokens that fit; none otherwise.
  engine::CapacityShortfall capacity{};

  bool operator==(const ErrorEvent &) const = default;
};

// The transport does not look into the JSON, which carries its own schema_version.
struct StatusJsonEvent {
  uint64_t correlationId = 0;
  std::string json;

  bool operator==(const StatusJsonEvent &) const = default;
};

// Why a start failed. The values must match server/protocol.py's StartFailureKind.
enum class StartFailureKind : uint8_t {
  // A defect, or a failure the engine does not class.
  Internal = 0,
  // The host had too little free memory.
  HostMemory = 1,
  // Metal refused an allocation the budget allowed.
  DriverAllocation = 2,
  // The plan's floors exceed the Metal memory budget.
  MemoryBudget = 3,
  // --max-context exceeds the context the plan holds.
  ContextBudget = 4,
  // A setting the engine refuses.
  Configuration = 5,
  // The model's files are missing, or the loader refuses them.
  Model = 6,
  // This Mac cannot run Splash.
  Device = 7,
  // A start command failed for want of GPU memory that another process holds; a retry would take it from that process.
  CommandMemory = 8,
};

// The Metal budget this Mac gives, the one --max-memory set, or the SSD cache's room for spilled K/V.
enum class ShortfallBound : uint8_t {
  DeviceMemory = 0,
  MaxMemory = 1,
  Disk = 2,
};

// MemoryBudget sets the bytes, ContextBudget the context the plan holds, then at least one token.
struct StartShortfall {
  ShortfallBound bound = ShortfallBound::DeviceMemory;
  uint64_t requiredBytes = 0;
  uint64_t budgetBytes = 0;
  uint32_t planContextTokens = 0;

  bool operator==(const StartShortfall &) const = default;
};

// Sent in place of Ready; the process then exits.
struct StartFailedEvent {
  StartFailureKind kind = StartFailureKind::Internal;
  // All zero but for MemoryBudget and ContextBudget.
  StartShortfall shortfall;
  std::string message;

  bool operator==(const StartFailedEvent &) const = default;
};

using ClientMessage = std::variant<RequestFrame, CancelFrame, MaskResponseFrame,
                                   StatusRequestFrame, ReleaseRequestFrame,
                                   StopFrame, GpuShareFrame, ImagePixelsFrame>;
using EngineEvent =
    std::variant<ReadyEvent, StartEvent, PromptProgressEvent, TokensEvent,
                 MaskRequestEvent, DoneEvent, ErrorEvent, StatusJsonEvent,
                 StartFailedEvent, WarmingEvent, PixelsRequestEvent>;

struct Frame {
  FrameType type = FrameType::Request;
  std::vector<uint8_t> payload;

  bool operator==(const Frame &) const = default;
};

// Takes the frame, because an image's pixels stay in its payload's buffer.
[[nodiscard]] ProtocolResult<ClientMessage>
decodeFrame(Frame &&frame, const ProtocolLimits &limits);
// The whole frame, header included. An invalid event is the engine's own defect, so its issue is EngineUnhealthy.
[[nodiscard]] ProtocolResult<std::vector<uint8_t>>
serializeEvent(const EngineEvent &event, const ProtocolLimits &limits);

struct ParseStep {
  size_t consumedBytes = 0;
  std::optional<Frame> frame;
  std::optional<ProtocolIssue> issue;
};

// consume() stops after one complete frame. Call finish() at EOF, or a partial frame goes unreported.
class FrameParser {
public:
  explicit FrameParser(ProtocolLimits limits);

  [[nodiscard]] ParseStep consume(std::span<const uint8_t> bytes);
  [[nodiscard]] std::optional<ProtocolIssue> finish();

private:
  [[nodiscard]] std::optional<ProtocolIssue> parseHeader();
  [[nodiscard]] ParseStep fail(size_t consumed, ProtocolIssue issue);
  void resetCurrentFrame();

  ProtocolLimits limits_;
  std::array<uint8_t, kFrameHeaderBytes> header_{};
  size_t headerBytes_ = 0;
  bool readingPayload_ = false;
  FrameType currentType_ = FrameType::Request;
  uint64_t expectedPayloadBytes_ = 0;
  std::vector<uint8_t> payload_;
  std::optional<ProtocolIssue> terminalIssue_;
};

} // namespace splash::protocol
