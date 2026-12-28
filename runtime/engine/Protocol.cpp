#include "engine/Protocol.hpp"
#include "Checked.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace splash::protocol {
namespace {

using engine::EngineFinishReason;
using engine::RequestPriority;
using model::ExecutionLimits;

std::string_view frameTypeName(FrameType type);
std::string_view failureClassName(FailureClass failureClass);

constexpr std::array<uint8_t, 4> kMagic{'S', 'P', 'L', 'H'};
// Cancel and Stop: one u64 request id.
constexpr uint64_t kRequestEndFixedBytes = 8;
constexpr uint64_t kMaskResponseFixedBytes = 24;
constexpr uint64_t kStatusRequestFixedBytes = 8;
constexpr uint64_t kReleaseRequestFixedBytes = 8;
constexpr uint64_t kGpuShareFixedBytes = 12;
constexpr uint64_t kImagePixelsFixedBytes = 12;
constexpr uint64_t kReadyFixedBytes = 21;
constexpr uint64_t kStartFixedBytes = 27;
constexpr uint64_t kPromptProgressFixedBytes = 20;
constexpr uint64_t kTokensFixedBytes = 16;
constexpr uint64_t kMaskRequestFixedBytes = 24;
constexpr uint64_t kPixelsRequestFixedBytes = 12;
constexpr uint64_t kDoneFixedBytes = 62;
constexpr uint64_t kErrorFixedBytes = 27;
constexpr uint64_t kStatusJsonFixedBytes = 8;
constexpr uint64_t kStartFailedFixedBytes = 26;
// The most words of a mask response's forced tokens, each a row and a token.
uint64_t forcedWords(const ProtocolLimits &limits) {
  return 2 * (uint64_t{limits.maxSimulationTokens} + 1) * limits.maxSimulationTokens;
}
constexpr uint64_t kWarmingFixedBytes = 8;

struct PayloadBounds {
  uint64_t minimum = 0;
  uint64_t maximum = 0;
};

ProtocolIssue makeIssue(FailureClass failureClass, IssueCode code,
                        uint64_t requestId, std::string message) {
  return {failureClass, code, requestId, std::move(message)};
}

// A failure that names a request rejects it; any other closes the stream.
ProtocolIssue requestIssue(IssueCode code, uint64_t requestId,
                           std::string message) {
  return makeIssue(requestId ? FailureClass::RequestError
                             : FailureClass::ProtocolFatal,
                   code, requestId, std::move(message));
}

template <typename T> ProtocolResult<T> success(T value) {
  return {std::move(value), std::nullopt};
}

template <typename T> ProtocolResult<T> failure(ProtocolIssue issue) {
  return {std::nullopt, std::move(issue)};
}

std::optional<PayloadBounds> payloadBounds(FrameType type,
                                           const ProtocolLimits &limits) {
  uint64_t variable = 0;
  uint64_t maximum = 0;
  auto bounded =
      [&](uint64_t minimum,
          uint64_t requestedMaximum) -> std::optional<PayloadBounds> {
    return PayloadBounds{
        minimum, std::min(requestedMaximum, limits.maxFramePayloadBytes)};
  };
  switch (type) {
  case FrameType::Request:
    return bounded(kRequestFixedBytes, limits.maxFramePayloadBytes);
  case FrameType::Cancel:
  case FrameType::Stop:
    return bounded(kRequestEndFixedBytes, kRequestEndFixedBytes);
  case FrameType::MaskResponse:
    if (!checkedMultiply(limits.maxMaskWords + forcedWords(limits), sizeof(uint32_t), variable) ||
        !checkedAdd(kMaskResponseFixedBytes, variable, maximum)) {
      return std::nullopt;
    }
    return bounded(kMaskResponseFixedBytes, maximum);
  case FrameType::StatusRequest:
    return bounded(kStatusRequestFixedBytes, kStatusRequestFixedBytes);
  case FrameType::ReleaseRequest:
    return bounded(kReleaseRequestFixedBytes, kReleaseRequestFixedBytes);
  case FrameType::GpuShare:
    return bounded(kGpuShareFixedBytes, kGpuShareFixedBytes);
  case FrameType::ImagePixels:
    // At most the largest image, or a video's group of such frames.
    return bounded(kImagePixelsFixedBytes + 1,
                   kImagePixelsFixedBytes + ops::imagePixelBytes(ops::kMaximumImagePatches, 1,
                                                                 limits.imagePatchPixels) *
                                                (limits.videoPool ? ops::kVideoGroupFrames : 1));
  default:
    // The engine never receives an event.
    return std::nullopt;
  }
}

std::optional<ProtocolIssue>
validatePayloadLength(FrameType type, uint64_t payloadBytes,
                      const ProtocolLimits &limits) {
  auto bounds = payloadBounds(type, limits);
  if (!bounds) {
    return makeIssue(
        FailureClass::ProtocolFatal, IssueCode::UnknownFrameType, 0,
        "frame type is not a native protocol client frame, or its bounds overflow");
  }
  if (payloadBytes > bounds->maximum) {
    std::ostringstream message;
    message << frameTypeName(type) << " payload length " << payloadBytes
            << " exceeds its safe limit " << bounds->maximum;
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::FrameTooLarge, 0,
                     message.str());
  }
  if (payloadBytes < bounds->minimum) {
    std::ostringstream message;
    message << frameTypeName(type) << " payload length " << payloadBytes
            << " is below its required minimum " << bounds->minimum;
    return makeIssue(FailureClass::ProtocolFatal,
                     IssueCode::InvalidPayloadLength, 0, message.str());
  }
  return std::nullopt;
}

// Little-endian, as all on the wire.
template <typename Number> Number load(const uint8_t *bytes) {
  Number result = 0;
  for (size_t index = 0; index < sizeof(Number); ++index)
    result |= static_cast<Number>(Number{bytes[index]} << (index * 8));
  return result;
}

class Writer {
public:
  explicit Writer(size_t reserveBytes) { bytes_.reserve(reserveBytes); }

  void u8(uint8_t value) { bytes_.push_back(value); }

  void u16(uint16_t value) { number(value); }

  void u32(uint32_t value) { number(value); }

  void u64(uint64_t value) { number(value); }

  void f32(float value) { u32(std::bit_cast<uint32_t>(value)); }

  void raw(std::span<const uint8_t> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }

  void text(std::string_view value) {
    raw(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t *>(value.data()), value.size()));
  }

  [[nodiscard]] std::vector<uint8_t> take() { return std::move(bytes_); }

private:
  template <typename Number> void number(Number value) {
    for (size_t index = 0; index < sizeof(Number); ++index)
      u8(static_cast<uint8_t>(value >> (index * 8)));
  }

  std::vector<uint8_t> bytes_;
};

// A frame's header, in a buffer sized for the payload the caller writes next.
Writer frameWriter(FrameType type, uint64_t payloadBytes) {
  Writer writer(kFrameHeaderBytes + payloadBytes);
  writer.raw(kMagic);
  writer.u16(kProtocolVersion);
  writer.u16(static_cast<uint16_t>(type));
  writer.u64(payloadBytes);
  return writer;
}

class Reader {
public:
  explicit Reader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  bool u8(uint8_t &value) { return number(value); }

  bool u32(uint32_t &value) { return number(value); }

  bool u64(uint64_t &value) { return number(value); }

  bool f32(float &value) {
    uint32_t bits = 0;
    if (!u32(bits))
      return false;
    value = std::bit_cast<float>(bits);
    return true;
  }

  bool words(uint32_t count, std::vector<uint32_t> &values) {
    uint64_t bytes = 0;
    if (!checkedMultiply(count, sizeof(uint32_t), bytes) ||
        bytes > remaining()) {
      return false;
    }
    values.resize(count);
    for (uint32_t &value : values) {
      if (!u32(value))
        return false;
    }
    return true;
  }

  [[nodiscard]] size_t remaining() const { return bytes_.size() - offset_; }

private:
  template <typename Number> bool number(Number &value) {
    if (remaining() < sizeof(Number))
      return false;
    value = load<Number>(bytes_.data() + offset_);
    offset_ += sizeof(Number);
    return true;
  }

  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

template <typename Enum>
bool validEnum(uint8_t raw, std::initializer_list<Enum> values) {
  return std::any_of(values.begin(), values.end(), [raw](Enum candidate) {
    return raw == static_cast<uint8_t>(candidate);
  });
}

std::optional<ProtocolIssue> validateRequest(const RequestFrame &request,
                                             const ProtocolLimits &limits) {
  auto invalid = [&](IssueCode code, std::string message) {
    return std::optional<ProtocolIssue>(
        requestIssue(code, request.requestId, std::move(message)));
  };
  if (!request.requestId) {
    return invalid(IssueCode::InvalidRequestId, "request id must be non-zero");
  }
  if (!validEnum(static_cast<uint8_t>(request.priority),
                 {RequestPriority::Foreground, RequestPriority::Normal,
                  RequestPriority::Background})) {
    return invalid(IssueCode::InvalidEnumValue,
                   "request priority is not defined by native protocol");
  }
  if (!validEnum(static_cast<uint8_t>(request.constraint),
                 {ConstraintMode::None, ConstraintMode::TokenMask})) {
    return invalid(IssueCode::InvalidEnumValue,
                   "constraint mode is not defined by native protocol");
  }
  if (request.flags & ~(kRequestFlagBits | kReturnProgressFlag | kSpanFramesFlag)) {
    return invalid(IssueCode::InvalidEnumValue,
                   "request flags are not defined by native protocol");
  }
  if (!request.absoluteDeadlineUnixMicros || !request.remainingDeadlineMicros) {
    return invalid(IssueCode::InvalidDeadline,
                   "absolute and remaining deadlines must be non-zero");
  }
  const bool scoring = !request.scoreTokens.empty(), reading = request.flags & RequestReadPrompt;
  if (scoring || reading) {
    if (request.logicalMaxOutputTokens != 0 || (scoring && reading)) {
      return invalid(IssueCode::InvalidCount,
                     "score requests and reads produce no output tokens, and a read scores nothing");
    }
  } else if (!request.logicalMaxOutputTokens ||
             request.logicalMaxOutputTokens > limits.maxLogicalOutputTokens) {
    return invalid(IssueCode::LimitExceeded,
                   "logical max output token count exceeds its limit");
  }
  if (request.promptTokens.empty()) {
    return invalid(IssueCode::LimitExceeded,
                   "prompt token count exceeds its limit");
  }
  if (auto error = imageSpansValidationError(request.imageSpans, request.promptTokens.size(),
                                             limits.imagePatchPixels, limits.videoPool, limits.imageRowBreaks)) {
    return invalid(IssueCode::InvalidCount, std::string(*error));
  }
  if (request.generationPromptTokens >= request.promptTokens.size()) {
    return invalid(IssueCode::InvalidCount,
                   "generation prompt must leave a prompt token");
  }
  if (request.headTokens >= request.promptTokens.size()) {
    return invalid(IssueCode::InvalidCount, "head must leave a prompt token");
  }
  if (scoring) {
    // Score requests may carry images: only the final position's readout differs from generation.
    if (request.scoreTokens.size() < ExecutionLimits::minimumScoreOptions ||
        request.scoreTokens.size() > ExecutionLimits::maximumScoreOptions) {
      return invalid(IssueCode::InvalidCount,
                     "score option count must be in [2, 255]");
    }
    std::vector<uint32_t> distinct(request.scoreTokens.begin(),
                                   request.scoreTokens.end());
    std::sort(distinct.begin(), distinct.end());
    if (std::adjacent_find(distinct.begin(), distinct.end()) !=
        distinct.end()) {
      return invalid(IssueCode::InvalidCount,
                     "score option token ids must be distinct");
    }
  }
  if (auto error = request.sampling.validationError()) {
    return invalid(IssueCode::InvalidSampling, std::string(*error));
  }
  if (scoring) {
    if (request.constraint != ConstraintMode::None) {
      return invalid(IssueCode::InvalidConstraint,
                     "score requests cannot carry a constraint");
    }
    if (!request.sampling.isNeutral()) {
      return invalid(IssueCode::InvalidSampling,
                     "score requests require greedy default sampling");
    }
    if (request.thinkingBudget) {
      return invalid(IssueCode::InvalidCount,
                     "score requests take no thinking budget");
    }
  }
  if (request.thinkingBudget) {
    if (const char *reason = request.thinkingBudget->unusable())
      return invalid(IssueCode::InvalidCount, reason);
  }
  // A grammar decides where constrained output ends.
  if ((request.flags & RequestIgnoreEndOfSequence) &&
      (scoring || request.constraint != ConstraintMode::None)) {
    return invalid(IssueCode::InvalidConstraint,
                   "only unconstrained generation can ignore end-of-sequence");
  }
  // Strict thinking ends where the thinking budget's end does.
  if ((request.flags & RequestStrictThinking) &&
      (scoring || request.constraint != ConstraintMode::None || !request.thinkingBudget)) {
    return invalid(IssueCode::InvalidConstraint,
                   "only unconstrained generation with a thinking budget can think strictly");
  }
  // Thinking opens again where the budget's start does.
  if ((request.flags & RequestThinkingReturns) &&
      (!request.thinkingBudget || request.thinkingBudget->start.empty())) {
    return invalid(IssueCode::InvalidCount,
                   "only a thinking budget with a start can open thinking again");
  }
  // A header's recipient is the start's token before its close.
  if ((request.flags & RequestThinkingHeader) &&
      (!(request.flags & RequestThinkingReturns) || request.thinkingBudget->start.size() < 2)) {
    return invalid(IssueCode::InvalidCount,
                   "only thinking that opens again can open at a header of 2 tokens or more");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validateMaskResponse(const MaskResponseFrame &response) {
  if (!response.requestId || !response.maskRequestId) {
    return requestIssue(IssueCode::InvalidRequestId, response.requestId,
                        "mask response request ids must be non-zero");
  }
  if (response.maskWords.empty()) {
    return requestIssue(IssueCode::LimitExceeded, response.requestId,
                        "mask response word count exceeds its limit");
  }
  return std::nullopt;
}

ProtocolIssue invalidEvent(IssueCode code, uint64_t requestId,
                           std::string message) {
  return makeIssue(FailureClass::EngineUnhealthy, code, requestId,
                   std::move(message));
}

std::optional<ProtocolIssue> validate(const WarmingEvent &event, const ProtocolLimits &) {
  if (!event.steps || event.stepsDone > event.steps)
    return invalidEvent(IssueCode::InvalidCount, 0, "warming steps are invalid");
  return std::nullopt;
}

std::optional<ProtocolIssue> validate(const ReadyEvent &event, const ProtocolLimits &) {
  if (!event.maxConcurrentRequests || !event.maxContextTokens ||
      !event.vocabularySize || !event.maskRows || event.stopTokens.empty())
    return invalidEvent(IssueCode::InvalidCount, 0,
                        "ready event capacities and stop tokens must be "
                        "non-zero");
  for (uint32_t token : event.stopTokens)
    if (token >= event.vocabularySize)
      return invalidEvent(IssueCode::InvalidCount, 0,
                          "ready event stop token is outside the vocabulary");
  return std::nullopt;
}

std::optional<ProtocolIssue> validate(const StartEvent &event, const ProtocolLimits &) {
  if (!event.requestId) {
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "start event request id must be non-zero");
  }
  if (event.lane >= ExecutionLimits::maximumBatchWidth) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "start event lane is invalid");
  }
  if (static_cast<size_t>(event.reuseEnd) >= engine::kReuseEnds) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "start event reuse end is invalid");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const PromptProgressEvent &event, const ProtocolLimits &limits) {
  if (!event.requestId || event.processedTokens > limits.maxPromptTokens)
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "prompt progress id or token count is invalid");
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const TokensEvent &event, const ProtocolLimits &limits) {
  if (!event.requestId) {
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "tokens event request id must be non-zero");
  }
  if (event.tokens.empty() || event.tokens.size() > limits.maxTokenBatch) {
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "tokens event batch size exceeds its limit");
  }
  uint64_t end = 0;
  if (!checkedAdd(event.sequenceOffset, event.tokens.size(), end) ||
      end > std::numeric_limits<uint32_t>::max()) {
    return invalidEvent(IssueCode::IntegerOverflow, event.requestId,
                        "tokens event sequence range overflows uint32");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const MaskRequestEvent &event, const ProtocolLimits &limits) {
  if (!event.requestId || !event.maskRequestId) {
    return invalidEvent(IssueCode::InvalidRequestId, event.requestId,
                        "mask request ids must be non-zero");
  }
  // One row before the anchor and one after each token's path.
  if (!event.wordsPerMask ||
      event.simulationTokens.size() > limits.maxSimulationTokens ||
      event.parents.size() != event.simulationTokens.size()) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "mask request dimensions are invalid");
  }
  // The first token is the tree's root, and every other follows one before it.
  for (size_t row = 0; row < event.parents.size(); ++row) {
    if (row ? event.parents[row] >= row : event.parents[row] != kNoMaskParent)
      return invalidEvent(IssueCode::InvalidConstraint, event.requestId,
                          "mask request tokens are not a tree whose parents come first");
  }
  uint64_t maskRows = 0;
  uint64_t totalWords = 0;
  if (!checkedAdd(event.simulationTokens.size(), 1, maskRows) ||
      !checkedMultiply(event.wordsPerMask, maskRows, totalWords) ||
      totalWords > limits.maxMaskWords) {
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "mask request output would exceed the mask limit");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const PixelsRequestEvent &event, const ProtocolLimits &limits) {
  if (!event.requestId)
    return invalidEvent(IssueCode::InvalidRequestId, 0, "pixels request id must be non-zero");
  if (event.spans.empty() || event.spans.size() > limits.maxImageSpans ||
      std::ranges::adjacent_find(event.spans, std::ranges::greater_equal{}) != event.spans.end())
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "pixels request spans must be ascending, distinct and within the span limit");
  return std::nullopt;
}

std::optional<ProtocolIssue> validate(const DoneEvent &event, const ProtocolLimits &) {
  if (!event.requestId) {
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "done event request id must be non-zero");
  }
  if (!validEnum(static_cast<uint8_t>(event.reason),
                 {EngineFinishReason::Stop, EngineFinishReason::Length,
                  EngineFinishReason::Cancelled})) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "done finish reason is invalid");
  }
  if (event.bounded && event.reason != EngineFinishReason::Length) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "only a length-finished done event is bounded");
  }
  const engine::SpeculativeCounts &speculation = event.speculation;
  // Each cycle verified at least one drafted token and accepted at most all.
  if (speculation.acceptedDraftTokens > speculation.draftedTokens ||
      speculation.cycles > speculation.draftedTokens ||
      (speculation.draftedTokens != 0 && speculation.cycles == 0)) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "done speculative counts are inconsistent");
  }
  if (!event.score.optionLogits.empty()) {
    if (event.score.optionLogits.size() < ExecutionLimits::minimumScoreOptions ||
        event.score.optionLogits.size() > ExecutionLimits::maximumScoreOptions) {
      return invalidEvent(IssueCode::InvalidCount, event.requestId, "done option logit count must be in [2, 255]");
    }
    if (event.reason != EngineFinishReason::Stop ||
        event.completionTokens != 0 || event.decodeMicros != 0 ||
        speculation.draftedTokens != 0) {
      return invalidEvent(IssueCode::InvalidCount, event.requestId,
                          "scored done events must stop and carry no completion or decode activity");
    }
    const auto finite = [](float logit) { return std::isfinite(logit); };
    if (!std::ranges::all_of(event.score.optionLogits, finite) || !std::ranges::all_of(event.score.topLogits, finite) ||
        !std::isfinite(event.score.logNormalizer) || event.score.topIds.size() != event.score.topLogits.size() ||
        event.score.topIds.size() > ExecutionLimits::scoreTopTokens) {
      return invalidEvent(IssueCode::InvalidCount, event.requestId, "done score readout is not finite or bounded");
    }
  } else if (event.score != ScoreReadout{}) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId, "only scored done events carry a readout");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const ErrorEvent &event, const ProtocolLimits &limits) {
  if (!validEnum(static_cast<uint8_t>(event.failureClass),
                 {FailureClass::RequestError, FailureClass::EngineUnhealthy,
                  FailureClass::ProtocolFatal})) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "error event classification is invalid");
  }
  if ((event.failureClass == FailureClass::RequestError && !event.requestId) ||
      (event.failureClass != FailureClass::RequestError && event.requestId)) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "only request errors may carry a non-zero request id");
  }
  if (event.code.empty() || event.code.size() > limits.maxErrorStringBytes ||
      event.message.size() > limits.maxErrorStringBytes) {
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "error code or message exceeds its safe limit");
  }
  if (event.retryAfterSeconds && !event.retryable) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "only a retryable error says when to retry");
  }
  using Limit = engine::CapacityLimit;
  if (!validEnum(static_cast<uint8_t>(event.capacity.limit),
                 {Limit::None, Limit::Memory, Limit::ImageMemory,
                  Limit::ClosedDisk, Limit::DiskQuota, Limit::DiskSpace})) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "error event capacity limit is invalid");
  }
  if ((event.capacity.limit != Limit::None &&
       event.failureClass != FailureClass::RequestError) ||
      (event.capacity.fitsTokens && event.capacity.limit == Limit::None)) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "only a request's capacity failure says what fits");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const StartFailedEvent &event, const ProtocolLimits &limits) {
  using Kind = StartFailureKind;
  using Bound = ShortfallBound;
  if (!validEnum(static_cast<uint8_t>(event.kind),
                 {Kind::Internal, Kind::HostMemory, Kind::DriverAllocation,
                  Kind::MemoryBudget, Kind::ContextBudget, Kind::Configuration,
                  Kind::Model, Kind::Device, Kind::CommandMemory}) ||
      !validEnum(static_cast<uint8_t>(event.shortfall.bound),
                 {Bound::DeviceMemory, Bound::MaxMemory, Bound::Disk})) {
    return invalidEvent(IssueCode::InvalidEnumValue, 0,
                        "start failure kind or bound is invalid");
  }
  if (event.message.size() > limits.maxErrorStringBytes) {
    return invalidEvent(IssueCode::LimitExceeded, 0,
                        "start failure message exceeds its safe limit");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validate(const StatusJsonEvent &event, const ProtocolLimits &limits) {
  if (event.json.empty() || event.json.size() > limits.maxStatusJsonBytes) {
    return invalidEvent(IssueCode::LimitExceeded, 0,
                        "status JSON byte count exceeds its safe limit");
  }
  return std::nullopt;
}

Writer encode(const WarmingEvent &event) {
  Writer writer = frameWriter(FrameType::Warming, kWarmingFixedBytes);
  writer.u32(event.stepsDone);
  writer.u32(event.steps);
  return writer;
}

Writer encode(const ReadyEvent &event) {
  Writer writer =
      frameWriter(FrameType::Ready,
                  kReadyFixedBytes + event.stopTokens.size() * sizeof(uint32_t) + event.repliesFile.size());
  writer.u32(event.maxConcurrentRequests);
  writer.u32(event.maxContextTokens);
  writer.u8(event.vision);
  writer.u32(event.vocabularySize);
  writer.u32(event.maskRows);
  writer.u32(static_cast<uint32_t>(event.stopTokens.size()));
  for (uint32_t token : event.stopTokens)
    writer.u32(token);
  writer.text(event.repliesFile);
  return writer;
}

Writer encode(const StartEvent &event) {
  Writer writer = frameWriter(FrameType::Start, kStartFixedBytes);
  writer.u64(event.requestId);
  writer.u32(event.lane);
  writer.u32(event.matchedPromptTokens);
  writer.u32(event.prefixTokens);
  writer.u8(static_cast<uint8_t>(event.stateSource));
  writer.u8(event.lostState);
  writer.u8(static_cast<uint8_t>(event.reuseEnd));
  writer.u32(event.reuseEndTokens);
  return writer;
}

Writer encode(const PromptProgressEvent &event) {
  Writer writer =
      frameWriter(FrameType::PromptProgress, kPromptProgressFixedBytes);
  writer.u64(event.requestId);
  writer.u32(event.processedTokens);
  writer.u64(event.elapsedMicros);
  return writer;
}

Writer encode(const TokensEvent &event) {
  Writer writer =
      frameWriter(FrameType::Tokens,
                  kTokensFixedBytes + event.tokens.size() * sizeof(uint32_t));
  writer.u64(event.requestId);
  writer.u32(event.sequenceOffset);
  writer.u32(static_cast<uint32_t>(event.tokens.size()));
  for (uint32_t token : event.tokens)
    writer.u32(token);
  return writer;
}

Writer encode(const MaskRequestEvent &event) {
  Writer writer =
      frameWriter(FrameType::MaskRequest,
                  kMaskRequestFixedBytes +
                      event.simulationTokens.size() * 2 * sizeof(uint32_t));
  writer.u64(event.requestId);
  writer.u64(event.maskRequestId);
  writer.u32(event.wordsPerMask);
  writer.u32(static_cast<uint32_t>(event.simulationTokens.size()));
  for (uint32_t token : event.simulationTokens)
    writer.u32(token);
  for (uint32_t parent : event.parents)
    writer.u32(parent);
  return writer;
}

Writer encode(const PixelsRequestEvent &event) {
  Writer writer = frameWriter(FrameType::PixelsRequest,
                              kPixelsRequestFixedBytes + event.spans.size() * sizeof(uint32_t));
  writer.u64(event.requestId);
  writer.u32(static_cast<uint32_t>(event.spans.size()));
  for (uint32_t span : event.spans)
    writer.u32(span);
  return writer;
}

Writer encode(const DoneEvent &event) {
  const uint64_t readoutBytes = event.score.optionLogits.empty() ? 0 : 12 + uint64_t{8} * event.score.topIds.size();
  Writer writer =
      frameWriter(FrameType::Done,
                  kDoneFixedBytes + event.score.optionLogits.size() * sizeof(float) + readoutBytes);
  writer.u64(event.requestId);
  writer.u8(static_cast<uint8_t>(event.reason));
  writer.u8(event.bounded);
  writer.u32(event.promptTokens);
  writer.u32(event.completionTokens);
  writer.u64(event.prefillMicros);
  writer.u64(event.decodeMicros);
  writer.u64(event.wallMicros);
  writer.u32(event.deduplicatedTokens);
  writer.u32(event.speculation.draftedTokens);
  writer.u32(event.speculation.acceptedDraftTokens);
  writer.u32(event.speculation.cycles);
  writer.u32(static_cast<uint32_t>(event.score.optionLogits.size()));
  for (float logit : event.score.optionLogits)
    writer.f32(logit);
  if (!event.score.optionLogits.empty()) { // its readout: the f64 normalizer, the top count, ids and logits
    writer.u64(std::bit_cast<uint64_t>(event.score.logNormalizer));
    writer.u32(static_cast<uint32_t>(event.score.topIds.size()));
    for (uint32_t token : event.score.topIds) writer.u32(token);
    for (float logit : event.score.topLogits) writer.f32(logit);
  }
  return writer;
}

Writer encode(const ErrorEvent &event) {
  Writer writer =
      frameWriter(FrameType::Error,
                  kErrorFixedBytes + event.code.size() + event.message.size());
  writer.u8(static_cast<uint8_t>(event.failureClass));
  writer.u8(event.retryable ? 1 : 0);
  writer.u32(event.retryAfterSeconds);
  writer.u64(event.requestId);
  writer.u8(static_cast<uint8_t>(event.capacity.limit));
  writer.u32(event.capacity.fitsTokens);
  writer.u32(static_cast<uint32_t>(event.code.size()));
  writer.u32(static_cast<uint32_t>(event.message.size()));
  writer.text(event.code);
  writer.text(event.message);
  return writer;
}

Writer encode(const StartFailedEvent &event) {
  Writer writer = frameWriter(FrameType::StartFailed,
                              kStartFailedFixedBytes + event.message.size());
  writer.u8(static_cast<uint8_t>(event.kind));
  writer.u8(static_cast<uint8_t>(event.shortfall.bound));
  writer.u64(event.shortfall.requiredBytes);
  writer.u64(event.shortfall.budgetBytes);
  writer.u32(event.shortfall.planContextTokens);
  writer.u32(static_cast<uint32_t>(event.message.size()));
  writer.text(event.message);
  return writer;
}

Writer encode(const StatusJsonEvent &event) {
  Writer writer = frameWriter(FrameType::StatusJson,
                              kStatusJsonFixedBytes + event.json.size());
  writer.u64(event.correlationId);
  writer.text(event.json);
  return writer;
}

ProtocolResult<ClientMessage> decodeRequest(std::vector<uint8_t> &&payload,
                                            const ProtocolLimits &limits) {
  Reader reader(payload);
  RequestFrame request;
  uint8_t priority = 0;
  uint8_t constraint = 0;
  uint32_t promptCount = 0;
  uint32_t imageSpanCount = 0;
  uint32_t scoreCount = 0;
  uint32_t thinkingEndCount = 0;
  uint32_t thinkingStartCount = 0;
  ThinkingBudget thinking;
  if (!reader.u64(request.requestId) || !reader.u8(priority) ||
      !reader.u8(constraint) ||
      !reader.u64(request.absoluteDeadlineUnixMicros) ||
      !reader.u64(request.remainingDeadlineMicros) ||
      !reader.u32(request.logicalMaxOutputTokens) || !reader.u32(promptCount) ||
      !reader.u32(imageSpanCount) ||
      !reader.f32(request.sampling.temperature) ||
      !reader.f32(request.sampling.topP) ||
      !reader.u32(request.sampling.topK) ||
      !reader.f32(request.sampling.presencePenalty) ||
      !reader.f32(request.sampling.frequencyPenalty) ||
      !reader.f32(request.sampling.repetitionPenalty) ||
      !reader.f32(request.sampling.minP) ||
      !reader.u64(request.sampling.seed) || !reader.u32(scoreCount) ||
      !reader.u32(request.generationPromptTokens) ||
      !reader.u32(request.flags) || !reader.u64(request.cacheSalt.lo) ||
      !reader.u64(request.cacheSalt.hi) || !reader.u32(thinking.tokens) ||
      !reader.u32(thinkingEndCount) || !reader.u32(thinking.alsoEnds) ||
      !reader.u32(request.headTokens) ||
      !reader.u32(thinkingStartCount) || !reader.u32(request.callOpening.tag) ||
      !std::ranges::all_of(request.callOpening.mark, [&](uint32_t &token) { return reader.u32(token); })) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "request fixed payload is truncated"));
  }
  request.priority = static_cast<RequestPriority>(priority);
  request.constraint = static_cast<ConstraintMode>(constraint);
  if (thinking.tokens == kNoThinkingBudget &&
      (thinkingEndCount || thinking.alsoEnds || thinkingStartCount))
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "thinking start and end tokens need a thinking budget"));
  if (thinkingEndCount > kMaximumThinkingEndTokens) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "thinking end token count exceeds its limit"));
  }
  if (thinkingStartCount > kMaximumThinkingStartTokens) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "thinking start token count exceeds its limit"));
  }
  if (scoreCount > ExecutionLimits::maximumScoreOptions) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "score option count exceeds its limit"));
  }
  if (promptCount > limits.maxPromptTokens) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::LimitExceeded, request.requestId,
                     "prompt token count exceeds its limit"));
  }
  if (imageSpanCount > limits.maxImageSpans) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::LimitExceeded, request.requestId,
                     "image span count exceeds its limit"));
  }
  if (!reader.words(promptCount, request.promptTokens)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidPayloadLength, request.requestId,
                     "prompt count does not match the binary token payload"));
  }
  request.imageSpans.resize(imageSpanCount);
  for (ImageSpan &span : request.imageSpans) {
    if (!reader.u32(span.offset) || !reader.u32(span.tokens) ||
        !reader.u32(span.gridHeight) || !reader.u32(span.gridWidth) ||
        !reader.u32(span.contentHeight) || !reader.u32(span.contentWidth) ||
        !reader.u64(span.digestLo) || !reader.u64(span.digestHi)) {
      return failure<ClientMessage>(
          requestIssue(IssueCode::InvalidPayloadLength, request.requestId,
                       "image span payload is malformed"));
    }
    // Its pixels come later, as the engine asks for them.
    span.pixelsOmitted = true;
  }
  const bool spanFrames = request.flags & kSpanFramesFlag;
  const uint64_t wordBytes =
      (uint64_t{scoreCount} + thinkingEndCount + thinkingStartCount + (spanFrames ? imageSpanCount : 0)) *
      sizeof(uint32_t);
  if (reader.remaining() != wordBytes ||
      !reader.words(scoreCount, request.scoreTokens) ||
      !reader.words(thinkingEndCount, thinking.end) ||
      !reader.words(thinkingStartCount, thinking.start)) {
    return failure<ClientMessage>(requestIssue(
        IssueCode::InvalidPayloadLength, request.requestId,
        spanFrames ? "score, thinking or image span frame count payload does not match its counts"
                   : "score or thinking token payload does not match its counts"));
  }
  // A span of more than one frame is a video's group; validation refuses one that the tower cannot take.
  for (ImageSpan &span : request.imageSpans) {
    if (spanFrames) static_cast<void>(reader.u32(span.frames));
    span.pool = span.frames > 1 ? limits.videoPool : 1;
  }
  if (thinking.tokens != kNoThinkingBudget)
    request.thinkingBudget = std::move(thinking);
  if (auto issue = validateRequest(request, limits)) {
    return failure<ClientMessage>(std::move(*issue));
  }
  return success(ClientMessage{std::move(request)});
}

template <typename RequestEnd>
ProtocolResult<ClientMessage> decodeRequestEnd(const Frame &frame) {
  const std::string name(frameTypeName(frame.type));
  Reader reader(frame.payload);
  RequestEnd end;
  if (!reader.u64(end.requestId) || reader.remaining()) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, name + " payload has an invalid length"));
  }
  if (!end.requestId) {
    return failure<ClientMessage>(requestIssue(
        IssueCode::InvalidRequestId, 0, name + " request id must be non-zero"));
  }
  return success(ClientMessage{end});
}

ProtocolResult<ClientMessage> decodeMaskResponse(const Frame &frame,
                                                 const ProtocolLimits &limits) {
  Reader reader(frame.payload);
  MaskResponseFrame response;
  uint32_t wordCount = 0, forcedCount = 0;
  if (!reader.u64(response.requestId) || !reader.u64(response.maskRequestId) ||
      !reader.u32(wordCount) || !reader.u32(forcedCount)) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "mask response fixed payload is truncated"));
  }
  if (wordCount > limits.maxMaskWords || forcedCount > forcedWords(limits)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::LimitExceeded, response.requestId,
                     "mask response word count exceeds its limit"));
  }
  uint64_t expectedBytes = 0;
  if (!checkedMultiply(uint64_t{wordCount} + forcedCount, sizeof(uint32_t), expectedBytes) ||
      reader.remaining() != expectedBytes ||
      !reader.words(wordCount, response.maskWords) || !reader.words(forcedCount, response.forcedTokens)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidPayloadLength, response.requestId,
                     "mask word count does not match the binary payload"));
  }
  if (auto issue = validateMaskResponse(response)) {
    return failure<ClientMessage>(std::move(*issue));
  }
  return success(ClientMessage{std::move(response)});
}

ProtocolResult<ClientMessage> decodeImagePixels(std::vector<uint8_t> &&payload) {
  Reader reader(payload);
  ImagePixelsFrame pixels;
  if (!reader.u64(pixels.requestId) || !reader.u32(pixels.span)) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "image pixels fixed payload is truncated"));
  }
  if (!pixels.requestId) {
    return failure<ClientMessage>(requestIssue(
        IssueCode::InvalidRequestId, 0, "image pixels request id must be non-zero"));
  }
  // The pixels are the frame, so they stay in its buffer.
  payload.erase(payload.begin(), payload.begin() + kImagePixelsFixedBytes);
  pixels.pixels = std::move(payload);
  return success(ClientMessage{std::move(pixels)});
}

// Status and Release carry only a correlation id. Zero is valid.
template <typename Request>
ProtocolResult<ClientMessage> decodeControl(const Frame &frame, const char *name) {
  Reader reader(frame.payload);
  Request request;
  if (!reader.u64(request.correlationId) || reader.remaining()) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, std::string(name) + " request payload has an invalid length"));
  }
  return success(ClientMessage{request});
}

ProtocolResult<ClientMessage> decodeGpuShare(const Frame &frame) {
  Reader reader(frame.payload);
  GpuShareFrame share;
  if (!reader.u64(share.correlationId) || !reader.u32(share.percent) || reader.remaining()) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "GPU share payload has an invalid length"));
  }
  if (share.percent < engine::kLeastGpuSharePercent || share.percent > 100) {
    return failure<ClientMessage>(makeIssue(
        FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
        "GPU share must be from " + std::to_string(engine::kLeastGpuSharePercent) + " to 100 percent"));
  }
  return success(ClientMessage{share});
}

std::string_view frameTypeName(FrameType type) {
  switch (type) {
  case FrameType::Request:
    return "request";
  case FrameType::Cancel:
    return "cancel";
  case FrameType::MaskResponse:
    return "mask_response";
  case FrameType::StatusRequest:
    return "status_request";
  case FrameType::ReleaseRequest:
    return "release_request";
  case FrameType::Stop:
    return "stop";
  case FrameType::GpuShare:
    return "gpu_share";
  case FrameType::ImagePixels:
    return "image_pixels";
  case FrameType::Ready:
    return "ready";
  case FrameType::PromptProgress:
    return "prompt_progress";
  case FrameType::Start:
    return "start";
  case FrameType::Tokens:
    return "tokens";
  case FrameType::MaskRequest:
    return "mask_request";
  case FrameType::Done:
    return "done";
  case FrameType::Error:
    return "error";
  case FrameType::StatusJson:
    return "status_json";
  case FrameType::StartFailed:
    return "start_failed";
  case FrameType::Warming:
    return "warming";
  case FrameType::PixelsRequest:
    return "pixels_request";
  }
  return "unknown";
}

std::string_view failureClassName(FailureClass failureClass) {
  switch (failureClass) {
  case FailureClass::RequestError:
    return "request_error";
  case FailureClass::EngineUnhealthy:
    return "engine_unhealthy";
  case FailureClass::ProtocolFatal:
    return "protocol_fatal";
  }
  return "unknown";
}

} // namespace

std::optional<ProtocolIssue> validateLimits(const ProtocolLimits &limits) {
  if (limits.maxFramePayloadBytes < kRequestFixedBytes ||
      limits.maxFramePayloadBytes > kAbsoluteMaxFramePayloadBytes) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
                     "maxFramePayloadBytes must be in [" +
                         std::to_string(kRequestFixedBytes) + ", 256 MiB]");
  }
  if (limits.maxStatusJsonBytes >
      limits.maxFramePayloadBytes - kStatusJsonFixedBytes) {
    return makeIssue(
        FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
        "status JSON limit does not fit the configured frame limit");
  }
  if (limits.maxErrorStringBytes > limits.maxFramePayloadBytes) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
                     "error string limit exceeds the configured frame limit");
  }
  if (!limits.maxPromptTokens || !limits.maxLogicalOutputTokens ||
      !limits.maxTokenBatch || !limits.maxSimulationTokens ||
      !limits.maxMaskWords || !limits.maxImageSpans || !limits.imagePatchPixels) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
                     "all configured token, mask, and image limits must be "
                     "non-zero");
  }
  return std::nullopt;
}

bool connectionMustClose(FailureClass failureClass) {
  return failureClass != FailureClass::RequestError;
}

std::string_view issueCodeName(IssueCode code) {
  switch (code) {
  case IssueCode::None:
    return "none";
  case IssueCode::BadMagic:
    return "bad_magic";
  case IssueCode::UnsupportedVersion:
    return "unsupported_version";
  case IssueCode::UnknownFrameType:
    return "unknown_frame_type";
  case IssueCode::FrameTooLarge:
    return "frame_too_large";
  case IssueCode::InvalidPayloadLength:
    return "invalid_payload_length";
  case IssueCode::TruncatedFrame:
    return "truncated_frame";
  case IssueCode::InvalidRequestId:
    return "invalid_request_id";
  case IssueCode::InvalidEnumValue:
    return "invalid_enum_value";
  case IssueCode::InvalidDeadline:
    return "invalid_deadline";
  case IssueCode::InvalidSampling:
    return "invalid_sampling";
  case IssueCode::InvalidCount:
    return "invalid_count";
  case IssueCode::InvalidConstraint:
    return "invalid_constraint";
  case IssueCode::InvalidErrorClassification:
    return "invalid_error_classification";
  case IssueCode::LimitExceeded:
    return "limit_exceeded";
  case IssueCode::IntegerOverflow:
    return "integer_overflow";
  case IssueCode::AllocationFailure:
    return "allocation_failure";
  }
  return "unknown";
}

std::string ProtocolIssue::describe() const {
  std::ostringstream out;
  out << failureClassName(failureClass) << ':' << issueCodeName(code);
  if (requestId)
    out << " request=" << requestId;
  if (!message.empty())
    out << ": " << message;
  return out.str();
}

ProtocolResult<ClientMessage> decodeFrame(Frame &&frame,
                                          const ProtocolLimits &limits) {
  if (auto issue =
          validatePayloadLength(frame.type, frame.payload.size(), limits)) {
    return failure<ClientMessage>(std::move(*issue));
  }
  try {
    switch (frame.type) {
    case FrameType::Request:
      return decodeRequest(std::move(frame.payload), limits);
    case FrameType::Cancel:
      return decodeRequestEnd<CancelFrame>(frame);
    case FrameType::MaskResponse:
      return decodeMaskResponse(frame, limits);
    case FrameType::StatusRequest:
      return decodeControl<StatusRequestFrame>(frame, "status");
    case FrameType::ReleaseRequest:
      return decodeControl<ReleaseRequestFrame>(frame, "release");
    case FrameType::Stop:
      return decodeRequestEnd<StopFrame>(frame);
    case FrameType::GpuShare:
      return decodeGpuShare(frame);
    case FrameType::ImagePixels:
      return decodeImagePixels(std::move(frame.payload));
    default:
      break;
    }
  } catch (const std::bad_alloc &) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::EngineUnhealthy, IssueCode::AllocationFailure,
                  0, "allocation failed while decoding protocol message"));
  }
  return failure<ClientMessage>(
      makeIssue(FailureClass::ProtocolFatal, IssueCode::UnknownFrameType, 0,
                "frame type is not a native protocol client frame"));
}

ProtocolResult<std::vector<uint8_t>>
serializeEvent(const EngineEvent &event, const ProtocolLimits &limits) {
  try {
    return std::visit(
        [&](const auto &value) -> ProtocolResult<std::vector<uint8_t>> {
          if (auto issue = validate(value, limits))
            return failure<std::vector<uint8_t>>(std::move(*issue));
          return success(encode(value).take());
        },
        event);
  } catch (const std::bad_alloc &) {
    return failure<std::vector<uint8_t>>(
        makeIssue(FailureClass::EngineUnhealthy, IssueCode::AllocationFailure,
                  0, "allocation failed while serializing protocol frame"));
  }
}

FrameParser::FrameParser(ProtocolLimits limits) : limits_(limits) {}

std::optional<ProtocolIssue> FrameParser::parseHeader() {
  if (!std::equal(kMagic.begin(), kMagic.end(), header_.begin())) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::BadMagic, 0,
                     "frame magic is not SPLH");
  }
  uint16_t version = load<uint16_t>(header_.data() + 4);
  if (version != kProtocolVersion) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::UnsupportedVersion,
                     0, "unsupported native protocol version");
  }
  currentType_ = static_cast<FrameType>(load<uint16_t>(header_.data() + 6));
  expectedPayloadBytes_ = load<uint64_t>(header_.data() + 8);
  if (auto issue =
          validatePayloadLength(currentType_, expectedPayloadBytes_, limits_)) {
    return issue;
  }
  payload_.clear();
  readingPayload_ = true;
  return std::nullopt;
}

ParseStep FrameParser::fail(size_t consumed, ProtocolIssue issue) {
  terminalIssue_ = std::move(issue);
  return {consumed, std::nullopt, terminalIssue_};
}

void FrameParser::resetCurrentFrame() {
  header_.fill(0);
  headerBytes_ = 0;
  readingPayload_ = false;
  expectedPayloadBytes_ = 0;
  payload_.clear();
}

ParseStep FrameParser::consume(std::span<const uint8_t> bytes) {
  if (terminalIssue_)
    throw std::logic_error("native frame parser used after it failed");

  size_t consumed = 0;
  while (consumed < bytes.size()) {
    if (!readingPayload_) {
      size_t count =
          std::min(kFrameHeaderBytes - headerBytes_, bytes.size() - consumed);
      std::memcpy(header_.data() + headerBytes_, bytes.data() + consumed,
                  count);
      headerBytes_ += count;
      consumed += count;
      if (headerBytes_ < kFrameHeaderBytes) {
        return {consumed, std::nullopt, std::nullopt};
      }
      if (auto issue = parseHeader()) {
        return fail(consumed, std::move(*issue));
      }
    }

    size_t needed =
        static_cast<size_t>(expectedPayloadBytes_) - payload_.size();
    size_t count = std::min(needed, bytes.size() - consumed);
    try {
      // The frame length is validated, so reserve it once to avoid growth copies.
      if (payload_.capacity() < expectedPayloadBytes_)
        payload_.reserve(static_cast<size_t>(expectedPayloadBytes_));
      const auto received = bytes.subspan(consumed, count);
      payload_.insert(payload_.end(), received.begin(), received.end());
    } catch (const std::bad_alloc &) {
      return fail(consumed,
                  makeIssue(FailureClass::EngineUnhealthy,
                            IssueCode::AllocationFailure, 0,
                            "allocation failed while receiving frame payload"));
    }
    consumed += count;
    if (payload_.size() == expectedPayloadBytes_) {
      Frame frame{currentType_, std::move(payload_)};
      resetCurrentFrame();
      return {consumed, std::move(frame), std::nullopt};
    }
  }
  return {consumed, std::nullopt, std::nullopt};
}

std::optional<ProtocolIssue> FrameParser::finish() {
  if (terminalIssue_)
    throw std::logic_error("native frame parser used after it failed");
  if (!headerBytes_ && !readingPayload_)
    return std::nullopt;

  std::ostringstream message;
  if (!readingPayload_) {
    message << "stream ended after " << headerBytes_ << " of "
            << kFrameHeaderBytes << " frame-header bytes";
  } else {
    message << "stream ended after " << payload_.size() << " of "
            << expectedPayloadBytes_ << ' ' << frameTypeName(currentType_)
            << " payload bytes";
  }
  terminalIssue_ = makeIssue(FailureClass::ProtocolFatal,
                             IssueCode::TruncatedFrame, 0, message.str());
  return terminalIssue_;
}

} // namespace splash::protocol
