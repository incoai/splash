#include "ProtocolPeer.hpp"
#include "TestChecks.hpp"
#include "Supervision.hpp"
#include "engine/Protocol.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace splash::protocol;
using splash::ConstraintMode;
using splash::ImageSpan;
using splash::kNoMaskParent;
using splash::kMaximumMtpDumpPathBytes;
using splash::RequestIgnoreEndOfSequence;
using splash::RequestMtpDump;
using splash::RequestStrictThinking;
using splash::RequestThinkingHeader;
using splash::RequestThinkingReturns;
using splash::SamplingParameters;
using splash::ThinkingBudget;
using splash::engine::EngineFinishReason;
using splash::engine::RequestPriority;
using splash::model::ExecutionLimits;
using splash::test::rejects;

int failures = 0;

void check(bool condition, std::string_view expression, std::string_view test,
           int line) {
  if (condition)
    return;
  ++failures;
  std::cerr << "FAIL " << test << ':' << line << ": " << expression << '\n';
}

#define CHECK(testName, expression)                                            \
  check(static_cast<bool>(expression), #expression, testName, __LINE__)

const ProtocolLimits kLimits{};
// A server whose tower takes video: Muse Glimmer's 14-pixel patches and its
// groups' 2x2 pool.
const ProtocolLimits kVideoLimits = [] {
  ProtocolLimits limits;
  limits.imagePatchPixels = 14;
  limits.videoPool = 2;
  return limits;
}();

// Payload offsets of the request's fixed fields, each the previous field's
// offset plus that field's size.
namespace request_offset {
constexpr size_t priority = 8;
constexpr size_t constraint = priority + 1;
constexpr size_t absoluteDeadline = constraint + 1;
constexpr size_t remainingDeadline = absoluteDeadline + 8;
constexpr size_t logicalMaxOutput = remainingDeadline + 8;
constexpr size_t promptCount = logicalMaxOutput + 4;
constexpr size_t imageSpanCount = promptCount + 4;
constexpr size_t temperature = imageSpanCount + 4;
constexpr size_t topP = temperature + 4;
constexpr size_t topK = topP + 4;
constexpr size_t presencePenalty = topK + 4;
constexpr size_t frequencyPenalty = presencePenalty + 4;
constexpr size_t repetitionPenalty = frequencyPenalty + 4;
constexpr size_t minP = repetitionPenalty + 4;
constexpr size_t seed = minP + 4;
constexpr size_t scoreCount = seed + 8;
constexpr size_t generationPrompt = scoreCount + 4;
constexpr size_t flags = generationPrompt + 4;
constexpr size_t cacheSalt = flags + 4;
constexpr size_t thinkingBudget = cacheSalt + 16;
constexpr size_t headTokens = thinkingBudget + 12;
constexpr size_t thinkingStart = headTokens + 4;
static_assert(thinkingStart + 4 == kRequestFixedBytes);
} // namespace request_offset

uint32_t loadU32(const std::vector<uint8_t> &bytes, size_t offset) {
  uint32_t result = 0;
  for (uint32_t index = 0; index < 4; ++index) {
    result |= static_cast<uint32_t>(bytes.at(offset + index)) << (index * 8);
  }
  return result;
}

uint64_t loadU64(const std::vector<uint8_t> &bytes, size_t offset) {
  uint64_t result = 0;
  for (uint32_t index = 0; index < 8; ++index) {
    result |= static_cast<uint64_t>(bytes.at(offset + index)) << (index * 8);
  }
  return result;
}

void storeU16(std::vector<uint8_t> &bytes, size_t offset, uint16_t value) {
  for (uint32_t index = 0; index < 2; ++index) {
    bytes.at(offset + index) = static_cast<uint8_t>(value >> (index * 8));
  }
}

void storeU32(std::vector<uint8_t> &bytes, size_t offset, uint32_t value) {
  for (uint32_t index = 0; index < 4; ++index) {
    bytes.at(offset + index) = static_cast<uint8_t>(value >> (index * 8));
  }
}

void storeU64(std::vector<uint8_t> &bytes, size_t offset, uint64_t value) {
  for (uint32_t index = 0; index < 8; ++index) {
    bytes.at(offset + index) = static_cast<uint8_t>(value >> (index * 8));
  }
}

std::vector<Frame> parseAll(const std::vector<uint8_t> &bytes,
                            const ProtocolLimits &limits) {
  FrameParser parser(limits);
  std::vector<Frame> frames;
  size_t offset = 0;
  while (offset < bytes.size()) {
    ParseStep step =
        parser.consume(std::span<const uint8_t>(bytes).subspan(offset));
    if (step.issue)
      throw std::runtime_error(step.issue->describe());
    if (!step.consumedBytes) {
      throw std::runtime_error("parser made no progress");
    }
    offset += step.consumedBytes;
    if (step.frame)
      frames.push_back(std::move(*step.frame));
  }
  if (auto issue = parser.finish()) {
    throw std::runtime_error(issue->describe());
  }
  return frames;
}

Frame singleFrame(const std::vector<uint8_t> &wire,
                  const ProtocolLimits &limits) {
  std::vector<Frame> frames = parseAll(wire, limits);
  if (frames.size() != 1) {
    throw std::runtime_error("expected one frame");
  }
  return std::move(frames.front());
}

// The engine's view of one frame the server wrote.
ProtocolResult<ClientMessage> decodeClient(const std::vector<uint8_t> &wire,
                                           const ProtocolLimits &limits) {
  return decodeFrame(singleFrame(wire, limits), limits);
}

template <typename T> T roundTrip(const T &message, const ProtocolLimits &limits = kLimits) {
  auto decoded = decodeClient(peer::serialize(message), limits);
  if (!decoded)
    throw std::runtime_error(decoded.issue->describe());
  return std::get<T>(std::move(*decoded.value));
}

template <typename T> T roundTripEvent(const T &event) {
  auto bytes = serializeEvent(event, kLimits);
  if (!bytes)
    throw std::runtime_error(bytes.issue->describe());
  std::vector<EngineEvent> events = peer::decodeEvents(*bytes.value);
  if (events.size() != 1)
    throw std::runtime_error("round trip did not produce one event");
  return std::get<T>(std::move(events.front()));
}

RequestFrame exampleRequest() {
  RequestFrame request;
  request.requestId = 0x0123456789abcdefULL;
  request.priority = RequestPriority::Foreground;
  request.absoluteDeadlineUnixMicros = 1'800'000'000'000'000ULL;
  request.remainingDeadlineMicros = 45'000'000;
  request.logicalMaxOutputTokens = 32'768;
  request.promptTokens = {0, 1, 42, 0x80000000U, 0xffffffffU};
  request.sampling = {0.8f, 0.95f, 32, 1.5f, -0.25f, 1.1f, 0.05f};
  request.sampling.seed = 0xfedcba9876543210ULL;
  request.constraint = ConstraintMode::TokenMask;
  request.generationPromptTokens = 2;
  request.headTokens = 2;
  request.cacheSalt = {0x8899aabbccddeeffULL, 0x0011223344556677ULL};
  request.thinkingBudget =
      ThinkingBudget{4096, {198, 248069}, 248058, {200001, 200008}};
  return request;
}

// An image of the request's span, as a decoded request holds it: without its
// pixels, which the engine asks for.
ImageSpan exampleSpan(uint32_t offset, uint64_t digestLo, uint64_t digestHi, uint32_t contentHeight = 0,
                      uint32_t contentWidth = 0) {
  ImageSpan span{offset, 1, 2, 2, digestLo, digestHi, contentHeight, contentWidth};
  span.pixelsOmitted = true;
  return span;
}

RequestFrame exampleImageRequest() {
  RequestFrame request = exampleRequest();
  request.promptTokens = {7, 3, 9};
  // Its own pixels 30 x 28 of the grid's 32 x 32, as test_protocol_python.py's.
  request.imageSpans = {exampleSpan(1, 0x1111222233334444ULL, 0x5555666677778888ULL, 30, 28)};
  return request;
}

// The pixels of exampleImageRequest's image, as test_protocol_python.py's.
ImagePixelsFrame exampleImagePixels() {
  ImagePixelsFrame pixels{0x0123456789abcdefULL, 0, {}};
  pixels.pixels.resize(exampleImageRequest().imageSpans[0].pixelBytes(splash::ops::kImagePatchPixels));
  for (size_t index = 0; index < pixels.pixels.size(); ++index)
    pixels.pixels[index] = static_cast<uint8_t>(index * 7 + 1);
  return pixels;
}

RequestFrame exampleScoreRequest() {
  RequestFrame request = exampleRequest();
  request.logicalMaxOutputTokens = 0;
  request.promptTokens = {5, 6, 7};
  request.sampling = {.seed = request.sampling.seed};
  request.constraint = ConstraintMode::None;
  request.scoreTokens = {101, 202, 303};
  request.thinkingBudget.reset();
  return request;
}

RequestFrame exampleIgnoreEosRequest() {
  RequestFrame request = exampleRequest();
  request.constraint = ConstraintMode::None;
  request.flags = RequestIgnoreEndOfSequence;
  return request;
}

RequestFrame exampleProgressRequest() {
  RequestFrame request = exampleRequest();
  request.flags = kReturnProgressFlag;
  return request;
}

// An image, then a video's two groups of two frames, 4x8 patches pooled into
// two tokens each, as test_protocol_python.py's; the frame counts follow the
// thinking tokens (kSpanFramesFlag).
RequestFrame exampleVideoRequest() {
  RequestFrame request = exampleRequest();
  request.promptTokens = {7, 3, 9, 4, 4, 8, 4, 4, 6};
  ImageSpan image = exampleSpan(1, 0x1111222233334444ULL, 0x5555666677778888ULL);
  ImageSpan first{3, 2, 4, 8, 0x0102030405060708ULL, 0x1112131415161718ULL};
  first.frames = 2;
  first.pool = 2;
  first.pixelsOmitted = true;
  ImageSpan second = first;
  second.offset = 6;
  second.digestLo = 0x2122232425262728ULL;
  request.imageSpans = {image, first, second};
  request.flags = kSpanFramesFlag;
  return request;
}

// The messages decoded with a video tower's limits.
const ProtocolLimits &limitsOf(std::string_view name) {
  return name == "request_video" ? kVideoLimits : kLimits;
}

const std::vector<std::pair<std::string, ClientMessage>> &clientMessages() {
  static const std::vector<std::pair<std::string, ClientMessage>> messages{
      {"request", exampleRequest()},
      {"request_image", exampleImageRequest()},
      {"image_pixels", exampleImagePixels()},
      {"request_score", exampleScoreRequest()},
      {"request_ignore_eos", exampleIgnoreEosRequest()},
      {"request_progress", exampleProgressRequest()},
      {"request_video", exampleVideoRequest()},
      {"cancel", CancelFrame{91}},
      // Mask row 1 forces two tokens after its path, row 2 one.
      {"mask_response",
       MaskResponseFrame{91, 7, {0xffffffffU, 0, 0xa5a5a5a5U}, {1, 40, 1, 41, 2, 50}}},
      {"status_request", StatusRequestFrame{808}},
      {"release_request", ReleaseRequestFrame{808}},
      {"stop", StopFrame{91}},
      {"gpu_share", GpuShareFrame{808, 60}},
  };
  return messages;
}

const std::vector<std::pair<std::string, EngineEvent>> &engineEvents() {
  static const std::vector<std::pair<std::string, EngineEvent>> events{
      {"ready",
       ReadyEvent{4, 524'288, false, 248'320, {248'044, 248'046}, 9}},
      {"ready_vision", ReadyEvent{4, 524'288, true, 150'144,
                                  {150'001, 150'003, 150'005, 150'018}, 9}},
      {"start_failed_memory",
       StartFailedEvent{StartFailureKind::MemoryBudget,
                        {ShortfallBound::MaxMemory, 10'858'659'840ULL,
                         1'073'741'824ULL, 0},
                        "the plan's floors require 10858659840 bytes but the "
                        "Metal memory budget is 1073741824 bytes"}},
      {"start_failed_context",
       StartFailedEvent{StartFailureKind::ContextBudget,
                        {ShortfallBound::Disk, 0, 0, 73'721},
                        "--max-context 262144 exceeds the 73721 tokens the "
                        "model and the SSD cache's room for its KV allow"}},
      {"start_failed_host",
       StartFailedEvent{StartFailureKind::HostMemory,
                        {},
                        "the host has too little free memory to start"}},
      {"start_failed_command_memory",
       StartFailedEvent{StartFailureKind::CommandMemory,
                        {},
                        "a start command ran out of GPU memory"}},
      {"warming", WarmingEvent{3, 9}},
      {"start", StartEvent{91, 2, 4096, 4160, splash::engine::StateSource::Disk, true,
                           splash::engine::ReuseEnd::KvWithoutState, 64}},
      {"prompt_progress", PromptProgressEvent{91, 2048, 123456}},
      {"tokens", TokensEvent{91, 17, {10, 11, 12}}},
      {"mask_request_initial", MaskRequestEvent{91, 6, 4, {}, {}}},
      // A verify block's tree: the anchor, and two rows that follow it.
      {"mask_request_verify", MaskRequestEvent{91, 7, 4, {101, 102, 103}, {kNoMaskParent, 0, 0}}},
      {"pixels_request", PixelsRequestEvent{91, {0, 2, 3}}},
      {"done", DoneEvent{91, EngineFinishReason::Stop, 4096, 512, 1000, 2000,
                         3500, {}, 64, {350, 280, 50}}},
      {"done_scored", DoneEvent{91, EngineFinishReason::Stop, 4096, 0, 1000, 0,
                                3500, {1.5f, -2.25f, 0.5f}, 32}},
      {"done_bounded", DoneEvent{91, EngineFinishReason::Length, 4096, 63, 1000,
                                 2000, 3500, {}, 0, {}, true}},
      {"error_request",
       ErrorEvent{FailureClass::RequestError, 91, true, "deadline_exceeded",
                  "request deadline expired"}},
      {"error_retry_after",
       ErrorEvent{FailureClass::RequestError, 91, true, "kv_write_budget",
                  "the SSD cache's write budget is spent", 21'600}},
      {"error_capacity",
       ErrorEvent{FailureClass::RequestError, 91, false, "kv_disk_quota",
                  "this request's KV needs more of the SSD cache", 0,
                  {splash::engine::CapacityLimit::DiskQuota, 8191}}},
      {"error_engine", ErrorEvent{FailureClass::EngineUnhealthy, 0, false,
                                  "gpu_fault", "Metal command buffer failed"}},
      {"error_protocol",
       ErrorEvent{FailureClass::ProtocolFatal, 0, false, "bad_frame",
                  "stream framing cannot be trusted"}},
      {"status_json",
       StatusJsonEvent{808, "{\n  \"schema_version\": 6, \"ready\": true\n}"}},
  };
  return events;
}

std::map<std::string, std::vector<uint8_t>> readGolden(const char *path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error(std::string("cannot read ") + path);
  std::map<std::string, std::vector<uint8_t>> golden;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line.front() == '#')
      continue;
    std::istringstream fields(line);
    std::string name;
    std::string hex;
    fields >> name >> hex;
    std::vector<uint8_t> bytes;
    for (size_t index = 0; index + 1 < hex.size(); index += 2)
      bytes.push_back(
          static_cast<uint8_t>(std::stoul(hex.substr(index, 2), nullptr, 16)));
    golden.emplace(std::move(name), std::move(bytes));
  }
  return golden;
}

// The supervision budgets the server and the engine time each other by, as
// the golden's "supervision" line holds them: little-endian u32 milliseconds.
std::vector<uint8_t> supervisionBudgets() {
  std::vector<uint8_t> bytes;
  for (std::chrono::milliseconds budget :
       {splash::supervision::kCommandTimeout, splash::supervision::kLoopStall,
        splash::supervision::kStop, splash::supervision::kProbation,
        splash::supervision::kStartRetryWindow, splash::supervision::kMaskWait}) {
    const auto value = static_cast<uint32_t>(budget.count());
    for (uint32_t shift = 0; shift < 32; shift += 8)
      bytes.push_back(static_cast<uint8_t>(value >> shift));
  }
  return bytes;
}

// Each client frame the server writes decodes to its message, each event
// serializes to exactly the bytes the server decodes, the server times the
// engine by the engine's own budgets, and it sends at most the images the
// engine takes.
void testGoldenVectors(const char *path) {
  constexpr std::string_view test = "golden vectors";
  const auto golden = readGolden(path);
  CHECK(test, golden.size() ==
                  clientMessages().size() + engineEvents().size() + 2);
  const auto supervision = golden.find("supervision");
  CHECK(test, supervision != golden.end() &&
                  supervision->second == supervisionBudgets());
  const auto imageSpans = golden.find("image_spans");
  std::vector<uint8_t> maxImageSpans;
  for (uint32_t shift = 0; shift < 32; shift += 8)
    maxImageSpans.push_back(static_cast<uint8_t>(kLimits.maxImageSpans >> shift));
  CHECK(test, imageSpans != golden.end() && imageSpans->second == maxImageSpans);
  for (const auto &[name, expected] : clientMessages()) {
    const auto found = golden.find(name);
    const auto decoded = found == golden.end()
                             ? ProtocolResult<ClientMessage>{}
                             : decodeClient(found->second, limitsOf(name));
    check(decoded && *decoded.value == expected, name, test, __LINE__);
  }
  for (const auto &[name, expected] : engineEvents()) {
    const auto found = golden.find(name);
    const auto serialized = serializeEvent(expected, kLimits);
    check(found != golden.end() && serialized &&
              *serialized.value == found->second,
          name, test, __LINE__);
  }
}

void testRequestRoundTrip() {
  constexpr std::string_view test = "request round trip";
  RequestFrame request = exampleRequest();
  CHECK(test, roundTrip(request) == request);
  RequestFrame withImage = exampleImageRequest();
  CHECK(test, roundTrip(withImage) == withImage);
  RequestFrame progress = exampleProgressRequest();
  CHECK(test, roundTrip(progress) == progress);
  RequestFrame video = exampleVideoRequest();
  CHECK(test, roundTrip(video, kVideoLimits) == video);
  for (uint64_t id : {uint64_t{0}, uint64_t{1} << 32, std::numeric_limits<uint64_t>::max()}) {
    CHECK(test, roundTrip(StatusRequestFrame{id}) == StatusRequestFrame{id});
    CHECK(test, roundTrip(ReleaseRequestFrame{id}) == ReleaseRequestFrame{id});
  }
}

// A request's error carries its id, so the stream survives it.
void expectRequestIssue(std::string_view test, const RequestFrame &invalid,
                        IssueCode code,
                        const ProtocolLimits &limits = kLimits) {
  auto decoded = decodeClient(peer::serialize(invalid), limits);
  CHECK(test, !decoded);
  if (decoded.issue) {
    CHECK(test, decoded.issue->failureClass == FailureClass::RequestError);
    CHECK(test, decoded.issue->code == code);
    CHECK(test, decoded.issue->requestId == invalid.requestId);
  }
}

// An event that breaks its rules is the engine's defect.
void expectEventIssue(std::string_view test, const EngineEvent &invalid,
                      IssueCode code, const ProtocolLimits &limits = kLimits) {
  auto serialized = serializeEvent(invalid, limits);
  CHECK(test, !serialized);
  if (serialized.issue) {
    CHECK(test,
          serialized.issue->failureClass == FailureClass::EngineUnhealthy);
    CHECK(test, serialized.issue->code == code);
  }
}

// A span of two frames is a video's group, which only a tower that pools
// them takes, pooled by its pool: its tokens a sixteenth of its patches, its
// sides multiples of four; the frame counts are a word a span, after the
// thinking tokens, with the flag alone; one frame needs none.
void testVideoSpans() {
  constexpr std::string_view test = "video spans";
  const RequestFrame video = exampleVideoRequest();
  CHECK(test, video.imageSpans[1].pixelBytes(14) == 2 * 4 * 14 * 8 * 14 * 3);
  expectRequestIssue(test, video, IssueCode::InvalidCount, kLimits);
  auto withGroup = [&](auto change) {
    RequestFrame result = video;
    change(result.imageSpans[1]);
    return result;
  };
  expectRequestIssue(test, withGroup([](ImageSpan &span) { span.frames = 3; }), IssueCode::InvalidCount,
                     kVideoLimits);
  expectRequestIssue(test, withGroup([](ImageSpan &span) { span.tokens = 8; }), IssueCode::InvalidCount,
                     kVideoLimits);
  expectRequestIssue(test, withGroup([](ImageSpan &span) { span.gridWidth = 6; }), IssueCode::InvalidCount,
                     kVideoLimits);
  // The flag without counts, or counts without the flag, is a length error.
  RequestFrame unflagged = video;
  unflagged.flags = 0;
  std::vector<uint8_t> counts = peer::serialize(video);
  std::vector<uint8_t> missing = peer::serialize(unflagged);
  CHECK(test, counts.size() == missing.size() + 4 * video.imageSpans.size());
  // Of the flagged frame, the counts cut off.
  counts.resize(counts.size() - 4);
  const uint64_t shorter = counts.size() - kFrameHeaderBytes;
  std::memcpy(counts.data() + kFrameHeaderBytes - 8, &shorter, 8);
  const auto cut = decodeClient(counts, kVideoLimits);
  CHECK(test, !cut && cut.issue->code == IssueCode::InvalidPayloadLength &&
                  cut.issue->message.find("frame count") != std::string::npos);
  // Without the flag the decoded spans are one frame each: the groups'
  // tokens no longer match their grids.
  expectRequestIssue(test, unflagged, IssueCode::InvalidCount, kVideoLimits);
  // A group's grid is pooled by any side its tower gives (the protocol holds
  // it to the tower's), never by none; an image's never. A grid of no sides
  // is never valid, under a pool of none or one whose unit, 2 * pool, wraps
  // to 0.
  CHECK(test, (splash::ops::ImageGrid{12, 12, 0, 0, 2, 3}.valid()) &&
                  !(splash::ops::ImageGrid{0, 0, 0, 0, 2, 0}.valid()) &&
                  !(splash::ops::ImageGrid{0, 0, 0, 0, 2, 1U << 31}.valid()) &&
                  !(splash::ops::ImageGrid{4, 4, 0, 0, 2, 0}.valid()) &&
                  !(splash::ops::ImageGrid{4, 4, 0, 0, 1, 2}.valid()) &&
                  !(splash::ops::ImageGrid{4, 4, 0, 0, 3, 2}.valid()));
  // A request of an image alone with the flag and its count of one is the
  // same.
  RequestFrame image = video;
  image.imageSpans.resize(1);
  CHECK(test, roundTrip(image, kVideoLimits) == image);
}

void testScoreRequestAndDoneLogits() {
  constexpr std::string_view test = "score request and done logits";
  RequestFrame request = exampleScoreRequest();
  CHECK(test, roundTrip(request) == request);

  RequestFrame emptyScores = request;
  emptyScores.scoreTokens.clear();
  emptyScores.logicalMaxOutputTokens = 16;
  CHECK(test, roundTrip(emptyScores) == emptyScores);

  RequestFrame tooFew = request;
  tooFew.scoreTokens = {32};
  expectRequestIssue(test, tooFew, IssueCode::InvalidCount);

  RequestFrame tooMany = request;
  tooMany.scoreTokens.resize(ExecutionLimits::maximumScoreOptions + 1);
  for (uint32_t index = 0; index < tooMany.scoreTokens.size(); ++index)
    tooMany.scoreTokens[index] = index;
  expectRequestIssue(test, tooMany, IssueCode::InvalidCount);

  RequestFrame duplicates = request;
  duplicates.scoreTokens = {32, 65, 32};
  expectRequestIssue(test, duplicates, IssueCode::InvalidCount);

  RequestFrame withOutput = request;
  withOutput.logicalMaxOutputTokens = 8;
  expectRequestIssue(test, withOutput, IssueCode::InvalidCount);

  RequestFrame withImage = request;
  withImage.imageSpans = {exampleSpan(0, 0x1111222233334444ULL, 0x5555666677778888ULL)};
  expectRequestIssue(test, withImage, IssueCode::InvalidCount);

  RequestFrame constrained = request;
  constrained.constraint = ConstraintMode::TokenMask;
  expectRequestIssue(test, constrained, IssueCode::InvalidConstraint);

  RequestFrame sampling = request;
  sampling.sampling = {0.8f, 0.95f, 32};
  expectRequestIssue(test, sampling, IssueCode::InvalidSampling);

  // A score request reads raw logits: it may carry any seed, and no other
  // sampling option.
  RequestFrame seeded = request;
  seeded.sampling.seed = 99;
  CHECK(test, roundTrip(seeded) == seeded);
  RequestFrame topK = request;
  topK.sampling.topK = 5;
  expectRequestIssue(test, topK, IssueCode::InvalidSampling);
  RequestFrame topP = request;
  topP.sampling.topP = 0.9f;
  expectRequestIssue(test, topP, IssueCode::InvalidSampling);

  DoneEvent scored{91, EngineFinishReason::Stop, 4096, 0, 1000, 0, 3500,
                   {1.5f, -2.0f, 0.25f}, 96};
  CHECK(test, roundTripEvent(scored) == scored);
  auto encodedDone = serializeEvent(scored, kLimits);
  CHECK(test, encodedDone);
  if (encodedDone) {
    CHECK(test, encodedDone.value->size() == kFrameHeaderBytes + 62 + 12);
    CHECK(test, loadU32(*encodedDone.value, kFrameHeaderBytes + 42) == 96);
    CHECK(test, loadU32(*encodedDone.value, kFrameHeaderBytes + 58) == 3);
  }

  DoneEvent generation{91, EngineFinishReason::Length, 10, 4, 1, 2, 3, {}};
  CHECK(test, roundTripEvent(generation) == generation);
  // Only a Length end is bounded.
  DoneEvent bounded = generation;
  bounded.bounded = true;
  CHECK(test, roundTripEvent(bounded) == bounded);
  DoneEvent boundedStop = bounded;
  boundedStop.reason = EngineFinishReason::Stop;
  expectEventIssue(test, boundedStop, IssueCode::InvalidEnumValue);
  for (const auto counts : {splash::engine::SpeculativeCounts{7, 8, 1},
                             splash::engine::SpeculativeCounts{7, 0, 0},
                             splash::engine::SpeculativeCounts{0, 0, 1},
                             splash::engine::SpeculativeCounts{7, 0, 8}}) {
    DoneEvent invalid = generation;
    invalid.speculation = counts;
    expectEventIssue(test, invalid, IssueCode::InvalidCount);
  }

  DoneEvent cancelled{91, EngineFinishReason::Cancelled, 10, 0, 1, 0, 3, {}};
  CHECK(test, roundTripEvent(cancelled) == cancelled);

  DoneEvent oneLogit = scored;
  oneLogit.optionLogits = {1.0f};
  expectEventIssue(test, oneLogit, IssueCode::InvalidCount);

  DoneEvent nanLogit = scored;
  nanLogit.optionLogits = {1.0f, std::numeric_limits<float>::quiet_NaN()};
  expectEventIssue(test, nanLogit, IssueCode::InvalidCount);

  DoneEvent infLogit = scored;
  infLogit.optionLogits = {1.0f, std::numeric_limits<float>::infinity()};
  expectEventIssue(test, infLogit, IssueCode::InvalidCount);

  DoneEvent withCompletion = scored;
  withCompletion.completionTokens = 1;
  expectEventIssue(test, withCompletion, IssueCode::InvalidCount);

  DoneEvent withDecode = scored;
  withDecode.decodeMicros = 5;
  expectEventIssue(test, withDecode, IssueCode::InvalidCount);

  DoneEvent cancelledScored = scored;
  cancelledScored.reason = EngineFinishReason::Cancelled;
  expectEventIssue(test, cancelledScored, IssueCode::InvalidCount);

  DoneEvent lengthScored = scored;
  lengthScored.reason = EngineFinishReason::Length;
  expectEventIssue(test, lengthScored, IssueCode::InvalidCount);
}

// Client frames arrive one after another on one stream; the engine's events
// leave the same way.
void testClientAndEventStreams() {
  constexpr std::string_view test = "client and event streams";
  std::vector<uint8_t> clients;
  for (const auto &[name, message] : clientMessages()) {
    const auto wire = peer::serialize(message);
    clients.insert(clients.end(), wire.begin(), wire.end());
  }
  std::vector<Frame> frames = parseAll(clients, kLimits);
  CHECK(test, frames.size() == clientMessages().size());
  for (size_t index = 0;
       index < std::min(frames.size(), clientMessages().size()); ++index) {
    auto decoded = decodeFrame(std::move(frames[index]), limitsOf(clientMessages()[index].first));
    CHECK(test, decoded && *decoded.value == clientMessages()[index].second);
  }

  std::vector<uint8_t> events;
  for (const auto &[name, event] : engineEvents()) {
    auto wire = serializeEvent(event, kLimits);
    CHECK(test, wire);
    if (wire)
      events.insert(events.end(), wire.value->begin(), wire.value->end());
  }
  std::vector<EngineEvent> decoded = peer::decodeEvents(events);
  CHECK(test, decoded.size() == engineEvents().size());
  for (size_t index = 0;
       index < std::min(decoded.size(), engineEvents().size()); ++index)
    CHECK(test, decoded[index] == engineEvents()[index].second);
}

void testOneByteIncrementalParsing() {
  constexpr std::string_view test = "one-byte incremental parser";
  RequestFrame request = exampleRequest();
  FrameParser parser(kLimits);
  std::optional<Frame> frame;
  for (uint8_t byte : peer::serialize(request)) {
    std::array<uint8_t, 1> input{byte};
    ParseStep step = parser.consume(input);
    CHECK(test, !step.issue);
    CHECK(test, step.consumedBytes == 1);
    if (step.frame) {
      CHECK(test, !frame);
      frame = std::move(step.frame);
    }
  }
  CHECK(test, frame.has_value());
  CHECK(test, !parser.finish());
  if (!frame)
    return;
  auto decoded = decodeFrame(std::move(*frame), kLimits);
  CHECK(test, decoded);
  if (decoded)
    CHECK(test, std::get<RequestFrame>(*decoded.value) == request);
}

ProtocolIssue parserIssue(const std::vector<uint8_t> &wire,
                          const ProtocolLimits &limits) {
  FrameParser parser(limits);
  size_t offset = 0;
  while (offset < wire.size()) {
    ParseStep step =
        parser.consume(std::span<const uint8_t>(wire).subspan(offset));
    offset += step.consumedBytes;
    if (step.issue)
      return *step.issue;
    if (!step.consumedBytes)
      break;
  }
  if (auto issue = parser.finish())
    return *issue;
  throw std::runtime_error("expected a parser issue");
}

void testLargeIncrementalFrameHasNoGeometricCapacitySlack() {
  constexpr std::string_view test = "large incremental frame storage";
  RequestFrame expected = exampleRequest();
  expected.promptTokens.assign(256 * 1024 + 7, 11);
  const std::vector<uint8_t> wire = peer::serialize(expected);
  FrameParser parser(kLimits);
  size_t offset = 0;
  std::optional<Frame> frame;
  while (offset < wire.size()) {
    const size_t count = std::min<size_t>(64 * 1024, wire.size() - offset);
    auto step =
        parser.consume(std::span<const uint8_t>(wire).subspan(offset, count));
    CHECK(test, !step.issue);
    CHECK(test, step.consumedBytes == count);
    if (!step.consumedBytes)
      return;
    offset += step.consumedBytes;
    if (step.frame)
      frame = std::move(step.frame);
  }
  CHECK(test, frame);
  CHECK(test, !parser.finish());
  if (!frame)
    return;
  CHECK(test, frame->payload.capacity() == frame->payload.size());
  auto decoded = decodeFrame(std::move(*frame), kLimits);
  CHECK(test, decoded);
  if (decoded)
    CHECK(test, std::get<RequestFrame>(*decoded.value) == expected);
  auto step = parser.consume(peer::serialize(StatusRequestFrame{2}));
  CHECK(test, !step.issue && step.frame);
  if (step.frame)
    CHECK(test, step.frame->payload.size() == 8);
}

// An image's pixels are its frame: decoding keeps them in the frame's buffer
// instead of copying them out. A frame holds one image's at most, of the
// most patches in the tower's patches, and names a request; the engine checks
// the rest against the span (Engine::providePixels).
void testImagePixelsFrame() {
  constexpr std::string_view test = "image pixels frame";
  ImagePixelsFrame expected{91, 3, {}};
  expected.pixels.resize(ImageSpan{0, 512, 64, 32}.pixelBytes(splash::ops::kImagePatchPixels));
  for (size_t index = 0; index < expected.pixels.size(); ++index)
    expected.pixels[index] = static_cast<uint8_t>(index * 13 + 5);
  CHECK(test, expected.pixels.size() >= 1024 * 1024);
  Frame frame = singleFrame(peer::serialize(expected), kLimits);
  const uint8_t *buffer = frame.payload.data();
  auto decoded = decodeFrame(std::move(frame), kLimits);
  CHECK(test, decoded);
  if (!decoded)
    return;
  const auto &pixels = std::get<ImagePixelsFrame>(*decoded.value);
  CHECK(test, pixels.pixels.data() == buffer);
  CHECK(test, pixels == expected);

  // The largest image of 20-pixel patches (Inkling's) fits its frame, and
  // not one of 16-pixel ones; no frame holds a byte more, or no pixels.
  ProtocolLimits inkling;
  inkling.imagePatchPixels = 20;
  ImagePixelsFrame largest{91, 0, std::vector<uint8_t>(splash::ops::kMaximumImagePatches * 20 * 20 * 3, 1)};
  const auto wide = decodeClient(peer::serialize(largest), inkling);
  CHECK(test, wide && std::get<ImagePixelsFrame>(*wide.value).pixels.size() == largest.pixels.size());
  CHECK(test, parserIssue(peer::serialize(largest), kLimits).code == IssueCode::FrameTooLarge);
  largest.pixels.push_back(1);
  CHECK(test, parserIssue(peer::serialize(largest), inkling).code == IssueCode::FrameTooLarge);
  const ProtocolIssue empty = parserIssue(peer::serialize(ImagePixelsFrame{91, 0, {}}), kLimits);
  CHECK(test, empty.failureClass == FailureClass::ProtocolFatal && empty.code == IssueCode::InvalidPayloadLength);
  const auto unnamed = decodeClient(peer::serialize(ImagePixelsFrame{0, 0, {1, 2, 3}}), kLimits);
  CHECK(test, !unnamed && unnamed.issue->failureClass == FailureClass::ProtocolFatal &&
                  unnamed.issue->code == IssueCode::InvalidRequestId);

  // The engine asks for distinct spans, ascending, of a named request.
  expectEventIssue(test, PixelsRequestEvent{91, {}}, IssueCode::InvalidCount);
  expectEventIssue(test, PixelsRequestEvent{91, {2, 2}}, IssueCode::InvalidCount);
  expectEventIssue(test, PixelsRequestEvent{91, {3, 1}}, IssueCode::InvalidCount);
  expectEventIssue(test, PixelsRequestEvent{0, {0}}, IssueCode::InvalidRequestId);
}

void testHeaderFailures() {
  constexpr std::string_view test = "fatal header validation";
  const std::vector<uint8_t> valid = peer::serialize(exampleRequest());

  auto expect = [&](std::vector<uint8_t> wire, IssueCode code) {
    ProtocolIssue issue = parserIssue(wire, kLimits);
    CHECK(test, issue.failureClass == FailureClass::ProtocolFatal);
    CHECK(test, issue.code == code);
  };

  auto badMagic = valid;
  badMagic[0] = 'X';
  expect(std::move(badMagic), IssueCode::BadMagic);

  auto version = valid;
  storeU16(version, 4, 1);
  expect(std::move(version), IssueCode::UnsupportedVersion);

  auto unknownType = valid;
  storeU16(unknownType, 6, 0x7777);
  expect(std::move(unknownType), IssueCode::UnknownFrameType);

  // The engine never receives the frames it sends.
  for (const auto &[name, event] : engineEvents()) {
    auto wire = serializeEvent(event, kLimits);
    CHECK(test, wire);
    if (wire)
      expect(std::move(*wire.value), IssueCode::UnknownFrameType);
  }

  auto enormous = valid;
  storeU64(enormous, 8, std::numeric_limits<uint64_t>::max());
  expect(std::move(enormous), IssueCode::FrameTooLarge);

  auto tooShort = valid;
  storeU64(tooShort, 8, 54);
  expect(std::move(tooShort), IssueCode::InvalidPayloadLength);

  std::vector<uint8_t> invalidMagic(kFrameHeaderBytes, 'r');
  expect(std::move(invalidMagic), IssueCode::BadMagic);

  // A caller that keeps feeding a failed parser is a bug.
  FrameParser sticky(kLimits);
  auto corrupted = valid;
  corrupted[0] = 0;
  ParseStep first = sticky.consume(corrupted);
  CHECK(test, first.issue);
  rejects([&] { static_cast<void>(sticky.consume(valid)); },
          "native frame parser used after it failed", "a failed parser consumed more bytes");
}

void testTruncationAtEveryBoundary() {
  constexpr std::string_view test = "truncation boundaries";
  const std::vector<uint8_t> wire = peer::serialize(exampleRequest());
  for (size_t cut = 1; cut < wire.size(); ++cut) {
    FrameParser parser(kLimits);
    size_t offset = 0;
    while (offset < cut) {
      ParseStep step = parser.consume(
          std::span<const uint8_t>(wire.data() + offset, cut - offset));
      CHECK(test, !step.issue);
      CHECK(test, step.consumedBytes > 0);
      offset += step.consumedBytes;
    }
    auto issue = parser.finish();
    CHECK(test, issue);
    if (issue) {
      CHECK(test, issue->failureClass == FailureClass::ProtocolFatal);
      CHECK(test, issue->code == IssueCode::TruncatedFrame);
    }
  }

  FrameParser empty(kLimits);
  CHECK(test, !empty.finish());
}

void testMalformedPayloadClassification() {
  constexpr std::string_view test = "malformed payload classification";
  const std::vector<uint8_t> valid = peer::serialize(exampleRequest());
  auto expect = [&](const std::vector<uint8_t> &wire, IssueCode code) {
    auto decoded = decodeClient(wire, kLimits);
    CHECK(test, !decoded);
    if (decoded.issue) {
      CHECK(test, decoded.issue->failureClass == FailureClass::RequestError);
      CHECK(test, decoded.issue->code == code);
    }
  };

  auto invalidPriority = valid;
  invalidPriority[kFrameHeaderBytes + request_offset::priority] = 0xff;
  expect(invalidPriority, IssueCode::InvalidEnumValue);

  // A request error leaves the stream aligned on the next frame.
  std::vector<uint8_t> recoverableStream = invalidPriority;
  recoverableStream.insert(recoverableStream.end(), valid.begin(), valid.end());
  std::vector<Frame> recoverableFrames = parseAll(recoverableStream, kLimits);
  CHECK(test, recoverableFrames.size() == 2);
  if (recoverableFrames.size() == 2) {
    auto rejected = decodeFrame(std::move(recoverableFrames[0]), kLimits);
    auto accepted = decodeFrame(std::move(recoverableFrames[1]), kLimits);
    CHECK(test, rejected.issue &&
                    rejected.issue->failureClass == FailureClass::RequestError);
    CHECK(test, accepted);
  }

  auto hugePromptCount = valid;
  storeU32(hugePromptCount, kFrameHeaderBytes + request_offset::promptCount,
           std::numeric_limits<uint32_t>::max());
  expect(hugePromptCount, IssueCode::LimitExceeded);

  // A wrong count desynchronizes the tail and fails the request.
  auto shortScores = peer::serialize(exampleScoreRequest());
  storeU32(shortScores, kFrameHeaderBytes + request_offset::scoreCount, 2);
  expect(shortScores, IssueCode::InvalidPayloadLength);

  auto zeroDeadline = valid;
  storeU64(zeroDeadline, kFrameHeaderBytes + request_offset::absoluteDeadline,
           0);
  expect(zeroDeadline, IssueCode::InvalidDeadline);

  auto nanSampling = valid;
  storeU32(nanSampling, kFrameHeaderBytes + request_offset::temperature,
           0x7fc00000U);
  expect(nanSampling, IssueCode::InvalidSampling);

  auto undefinedConstraint = valid;
  undefinedConstraint[kFrameHeaderBytes + request_offset::constraint] = 2;
  expect(undefinedConstraint, IssueCode::InvalidEnumValue);
}

// Every rejection of a request's prompt or image spans is that request's own
// error.
void testPromptAndImageSpanRejections() {
  constexpr std::string_view test = "prompt and image span rejections";
  RequestFrame empty = exampleRequest();
  empty.promptTokens.clear();
  expectRequestIssue(test, empty, IssueCode::LimitExceeded);
  ProtocolLimits fourTokens;
  fourTokens.maxPromptTokens = 4;
  expectRequestIssue(test, exampleRequest(), IssueCode::LimitExceeded,
                     fourTokens);
  RequestFrame wholePrompt = exampleRequest();
  wholePrompt.generationPromptTokens = wholePrompt.promptTokens.size();
  expectRequestIssue(test, wholePrompt, IssueCode::InvalidCount);
  RequestFrame wholeHead = exampleRequest();
  wholeHead.headTokens = wholeHead.promptTokens.size();
  expectRequestIssue(test, wholeHead, IssueCode::InvalidCount);

  const RequestFrame image = exampleImageRequest();
  auto withSpan = [&](auto change) {
    RequestFrame result = image;
    change(result.imageSpans[0]);
    return result;
  };
  expectRequestIssue(test,
                     withSpan([](ImageSpan &span) { span.gridHeight = 3; }),
                     IssueCode::InvalidCount);
  expectRequestIssue(test, withSpan([](ImageSpan &span) {
                       span.gridHeight = span.gridWidth = span.tokens = 0;
                     }),
                     IssueCode::InvalidCount);
  // A grid at the patch limit, and the smallest even-sided one past it, in
  // prompts that hold their tokens.
  auto withGrid = [&](uint32_t gridWidth) {
    RequestFrame result = withSpan([&](ImageSpan &span) {
      span.gridHeight = 2;
      span.gridWidth = gridWidth;
      span.tokens = gridWidth / 2;
    });
    result.promptTokens.resize(1 + result.imageSpans[0].tokens, 7);
    return result;
  };
  const RequestFrame largest = withGrid(splash::ops::kMaximumImagePatches / 2);
  CHECK(test, roundTrip(largest) == largest);
  expectRequestIssue(test, withGrid(splash::ops::kMaximumImagePatches / 2 + 2),
                     IssueCode::InvalidCount);
  // A grid whose patch count would wrap to zero in 32 bits, as its pixel
  // bytes do in 64, with no tokens.
  const RequestFrame wrapped = withSpan([](ImageSpan &span) {
    span.gridHeight = span.gridWidth = 1U << 28;
    span.tokens = 0;
  });
  CHECK(test, wrapped.imageSpans[0].pixelBytes(splash::ops::kImagePatchPixels) == 0);
  expectRequestIssue(test, wrapped, IssueCode::InvalidCount);
  expectRequestIssue(test, withSpan([](ImageSpan &span) { span.tokens = 2; }),
                     IssueCode::InvalidCount);
  // Content past the grid's pixels; at them, the whole grid.
  expectRequestIssue(test, withSpan([](ImageSpan &span) { span.contentHeight = 33; }),
                     IssueCode::InvalidCount);
  const RequestFrame whole = withSpan([](ImageSpan &span) { span.contentHeight = span.contentWidth = 32; });
  CHECK(test, roundTrip(whole) == whole);
  expectRequestIssue(test, withSpan([](ImageSpan &span) { span.offset = 3; }),
                     IssueCode::InvalidCount);
  RequestFrame overlapping = image;
  overlapping.imageSpans.push_back(image.imageSpans[0]);
  expectRequestIssue(test, overlapping, IssueCode::InvalidCount);
  RequestFrame twoImages = overlapping;
  twoImages.imageSpans[0].offset = 0;
  CHECK(test, roundTrip(twoImages) == twoImages);
  ProtocolLimits oneImage;
  oneImage.maxImageSpans = 1;
  expectRequestIssue(test, twoImages, IssueCode::LimitExceeded, oneImage);
  // A request carries 1,024 images, a token each here, and no more.
  const auto images = [&](uint32_t count) {
    RequestFrame result = image;
    result.promptTokens.assign(count + 1, 7);
    result.imageSpans.assign(count, image.imageSpans[0]);
    for (uint32_t index = 0; index < count; ++index)
      result.imageSpans[index].offset = index;
    return result;
  };
  const RequestFrame most = images(1024);
  CHECK(test, roundTrip(most) == most);
  expectRequestIssue(test, images(1025), IssueCode::LimitExceeded);
  // A span is its 40 bytes: no flags, and no pixels after the spans.
  std::vector<uint8_t> trailing = peer::serialize(image);
  trailing.insert(trailing.begin() + kFrameHeaderBytes + kRequestFixedBytes + 4 * image.promptTokens.size() + 40,
                  {0, 0, 0, 0});
  trailing[8] += 4;
  const auto refused = decodeClient(trailing, kLimits);
  CHECK(test, !refused && refused.issue && refused.issue->failureClass == FailureClass::RequestError &&
                  refused.issue->code == IssueCode::InvalidPayloadLength && refused.issue->requestId == image.requestId);
  // A tower of 20-pixel patches (Inkling's) bounds its images' content by
  // them.
  ProtocolLimits inkling;
  inkling.imagePatchPixels = 20;
  const RequestFrame wide = withSpan([](ImageSpan &span) { span.contentHeight = 40; });
  expectRequestIssue(test, wide, IssueCode::InvalidCount);
  auto decoded = decodeClient(peer::serialize(wide), inkling);
  CHECK(test, decoded && std::get<RequestFrame>(std::move(*decoded.value)) == wide);
  ProtocolLimits none = inkling;
  none.imagePatchPixels = 0;
  CHECK(test, validateLimits(none).has_value());
  // A tower that pools 3x3 patches into a token (Gemma 4's) takes a grid of
  // whole 3x3 units, a token each, which a 2x2 tower refuses, and refuses a
  // 2x2 grid.
  ProtocolLimits gemma4;
  gemma4.imageMerge = 3;
  const RequestFrame pooled = withSpan([](ImageSpan &span) { span.gridHeight = span.gridWidth = 3; });
  auto pooledDecoded = decodeClient(peer::serialize(pooled), gemma4);
  CHECK(test, pooledDecoded && std::get<RequestFrame>(std::move(*pooledDecoded.value)) == pooled);
  expectRequestIssue(test, pooled, IssueCode::InvalidCount);
  expectRequestIssue(test, image, IssueCode::InvalidCount, gemma4);
  ProtocolLimits unmerged = gemma4;
  unmerged.imageMerge = 0;
  CHECK(test, validateLimits(unmerged).has_value());
}

// The sampling parameters are one block after the image span count:
// temperature, top_p, top_k, the presence, frequency and repetition
// penalties, min_p and the seed. A request takes any top_k and is refused a
// subnormal temperature, a penalty or a min_p outside its range, and as a
// score request anything but the defaults.
void testSamplingBlock() {
  constexpr std::string_view test = "sampling block";
  RequestFrame request = exampleRequest();
  CHECK(test, roundTrip(request) == request);

  auto expectInvalid = [&](const RequestFrame &invalid) {
    expectRequestIssue(test, invalid, IssueCode::InvalidSampling);
  };
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float normalMinimum = std::numeric_limits<float>::min();
  // The kernels divide by a sampling temperature, and Metal flushes a
  // subnormal one to zero.
  for (const float temperature :
       {std::numeric_limits<float>::denorm_min(), 1e-40f,
        std::nextafter(normalMinimum, 0.0f), -1.0f, nan, inf}) {
    RequestFrame invalid = request;
    invalid.sampling.temperature = temperature;
    expectInvalid(invalid);
  }
  for (const float temperature : {normalMinimum, 0.0f, -0.0f}) {
    RequestFrame valid = request;
    valid.sampling.temperature = temperature;
    CHECK(test, roundTrip(valid) == valid);
  }
  for (const float penalty : {-2.01f, 2.01f, nan, -inf}) {
    RequestFrame presence = request;
    presence.sampling.presencePenalty = penalty;
    expectInvalid(presence);
    RequestFrame frequency = request;
    frequency.sampling.frequencyPenalty = penalty;
    expectInvalid(frequency);
  }
  for (const float repetition : {0.0f, -0.0f, -1.0f, nan, inf}) {
    RequestFrame invalid = request;
    invalid.sampling.repetitionPenalty = repetition;
    expectInvalid(invalid);
  }
  for (const float minP : {-0.01f, 1.01f, nan, inf, -inf}) {
    RequestFrame invalid = request;
    invalid.sampling.minP = minP;
    expectInvalid(invalid);
  }
  // The limits themselves, the smallest and largest repetition, min_p's 0
  // and 1, and any top_k, 0 keeping every token.
  for (const SamplingParameters limit :
       {SamplingParameters{0.8f, 0.95f, 32, -2.0f, 2.0f,
                           std::numeric_limits<float>::denorm_min(), 0.0f},
        SamplingParameters{0.8f, 0.95f, 32, 2.0f, -2.0f,
                           std::numeric_limits<float>::max(), 1.0f},
        SamplingParameters{0.8f, 0.95f, 0}, SamplingParameters{0.8f, 1.0f, 1000},
        SamplingParameters{1.0f, 0.9f, 0xffffffffU}}) {
    RequestFrame valid = request;
    valid.sampling = limit;
    CHECK(test, roundTrip(valid) == valid);
  }

  // Greedy requests carry penalties and min_p too; score requests carry
  // none.
  RequestFrame greedy = exampleScoreRequest();
  greedy.scoreTokens.clear();
  greedy.logicalMaxOutputTokens = 16;
  greedy.sampling.presencePenalty = 1.5f;
  greedy.sampling.minP = 0.1f;
  CHECK(test, roundTrip(greedy) == greedy);
  for (size_t field = 0; field < 4; ++field) {
    RequestFrame score = exampleScoreRequest();
    float *values[] = {&score.sampling.presencePenalty,
                       &score.sampling.frequencyPenalty,
                       &score.sampling.repetitionPenalty,
                       &score.sampling.minP};
    *values[field] += 0.5f;
    expectInvalid(score);
  }
}

// The flags word follows the generation prompt count. Any request can ask
// for its prompt's progress, unconstrained generation can ignore
// end-of-sequence; an undefined bit, or that flag on a constrained or score
// request, is the request's own error. Thinking that opens again at a header
// needs to open again and a start of 2 tokens or more.
void testRequestFlags() {
  constexpr std::string_view test = "request flags";
  RequestFrame request = exampleIgnoreEosRequest();
  CHECK(test, roundTrip(request) == request);
  RequestFrame progress = request;
  progress.flags |= kReturnProgressFlag;
  CHECK(test, roundTrip(progress) == progress);
  // Unconstrained generation with a thinking budget thinks strictly.
  RequestFrame strict = request;
  strict.flags = RequestStrictThinking;
  CHECK(test, roundTrip(strict) == strict);
  // A thinking budget with a start opens thinking again after text.
  RequestFrame returns = request;
  returns.flags = RequestThinkingReturns;
  CHECK(test, roundTrip(returns) == returns);
  // ... at a header, whose recipient is the start's token before its last.
  RequestFrame header = request;
  header.flags = RequestThinkingReturns | RequestThinkingHeader;
  CHECK(test, roundTrip(header) == header);
  for (const uint32_t flags : {1U << 7, 1U << 31, 0xffffffffU}) {
    RequestFrame undefined = request;
    undefined.flags = flags;
    expectRequestIssue(test, undefined, IssueCode::InvalidEnumValue);
  }
  // An ec_dump request carries its shard's absolute path after its words,
  // and only a text generation request does.
  RequestFrame dump = request;
  dump.flags = RequestMtpDump;
  dump.mtpDumpPath = "/tmp/a shard.mtpd";
  CHECK(test, roundTrip(dump) == dump);
  for (const std::string &path : {std::string(), std::string("relative.mtpd"),
                                  "/" + std::string(kMaximumMtpDumpPathBytes, 'x')}) {
    RequestFrame bad = dump;
    bad.mtpDumpPath = path;
    expectRequestIssue(test, bad, IssueCode::InvalidCount);
  }
  // A zero byte ends the path and starts the hidden-only positions: bytes after it that are not whole u32 words
  // are refused.
  RequestFrame stray = dump;
  stray.mtpDumpPath = std::string("/a\0b", 4);
  expectRequestIssue(test, stray, IssueCode::InvalidPayloadLength);
  RequestFrame unflagged = request;
  unflagged.mtpDumpPath = dump.mtpDumpPath;
  expectRequestIssue(test, unflagged, IssueCode::InvalidPayloadLength);
  // Its hidden-only mode lists ascending prompt positions after the path.
  RequestFrame listed = dump;
  listed.mtpDumpPositions = {0, 1, static_cast<uint32_t>(request.promptTokens.size() - 1)};
  CHECK(test, roundTrip(listed) == listed);
  for (const std::vector<uint32_t> &at :
       {std::vector<uint32_t>{1, 1}, std::vector<uint32_t>{1, 0},
        std::vector<uint32_t>{static_cast<uint32_t>(request.promptTokens.size())}}) {
    RequestFrame bad = listed;
    bad.mtpDumpPositions = at;
    expectRequestIssue(test, bad, IssueCode::InvalidCount);
  }
  RequestFrame scoreDump = exampleScoreRequest();
  scoreDump.flags = RequestMtpDump;
  scoreDump.mtpDumpPath = dump.mtpDumpPath;
  expectRequestIssue(test, scoreDump, IssueCode::InvalidCount);
  for (const uint32_t flag : {uint32_t{RequestIgnoreEndOfSequence}, uint32_t{RequestStrictThinking}}) {
    RequestFrame constrained = exampleRequest();
    constrained.flags = flag;
    expectRequestIssue(test, constrained, IssueCode::InvalidConstraint);
    RequestFrame score = exampleScoreRequest();
    score.flags = flag;
    expectRequestIssue(test, score, IssueCode::InvalidConstraint);
  }
  strict.thinkingBudget.reset();
  expectRequestIssue(test, strict, IssueCode::InvalidConstraint);
  returns.thinkingBudget->start.clear();
  expectRequestIssue(test, returns, IssueCode::InvalidCount);
  returns.thinkingBudget.reset();
  expectRequestIssue(test, returns, IssueCode::InvalidCount);
  RequestFrame alone = header;
  alone.flags = RequestThinkingHeader;
  expectRequestIssue(test, alone, IssueCode::InvalidCount);
  header.thinkingBudget->start.pop_back();
  expectRequestIssue(test, header, IssueCode::InvalidCount);
  header.thinkingBudget.reset();
  expectRequestIssue(test, header, IssueCode::InvalidCount);
}

// A thinking budget's tokens, end and start token counts and alsoEnds follow
// the cache salt and its start tokens after its end tokens end the frame;
// without one, the tokens word is kNoThinkingBudget, the others are zero and
// no token follows. Its end holds 1 to kMaximumThinkingEndTokens tokens and
// only the last may end thinking; its start holds at most
// kMaximumThinkingStartTokens.
void testThinkingBudget() {
  constexpr std::string_view test = "thinking budget";
  const size_t at = kFrameHeaderBytes + request_offset::thinkingBudget;
  const std::vector<uint8_t> wire = peer::serialize(exampleRequest());
  CHECK(test, loadU32(wire, at) == 4096 && loadU32(wire, at + 4) == 2 &&
                  loadU32(wire, at + 8) == 248058);
  CHECK(test, loadU32(wire, at + 16) == 2);
  CHECK(test, loadU32(wire, wire.size() - 16) == 198 &&
                  loadU32(wire, wire.size() - 12) == 248069 &&
                  loadU32(wire, wire.size() - 8) == 200001 &&
                  loadU32(wire, wire.size() - 4) == 200008);

  RequestFrame none = exampleRequest();
  none.thinkingBudget.reset();
  const std::vector<uint8_t> noneWire = peer::serialize(none);
  CHECK(test, loadU32(noneWire, at) == kNoThinkingBudget &&
                  loadU32(noneWire, at + 4) == 0 &&
                  loadU32(noneWire, at + 8) == 0 &&
                  loadU32(noneWire, at + 16) == 0);
  CHECK(test, noneWire.size() + 16 == wire.size());
  CHECK(test, roundTrip(none) == none);
  RequestFrame zero = exampleRequest();
  zero.thinkingBudget->tokens = 0;
  CHECK(test, roundTrip(zero) == zero);
  RequestFrame longest = exampleRequest();
  longest.thinkingBudget->end.assign(kMaximumThinkingEndTokens, 198);
  longest.thinkingBudget->end.back() = 248069;
  longest.thinkingBudget->start.assign(kMaximumThinkingStartTokens, 42);
  CHECK(test, roundTrip(longest) == longest);

  const auto expectInvalidCount = [&](const std::vector<uint8_t> &bytes) {
    const auto decoded = decodeClient(bytes, kLimits);
    CHECK(test, !decoded && decoded.issue &&
                    decoded.issue->failureClass == FailureClass::RequestError &&
                    decoded.issue->code == IssueCode::InvalidCount);
  };
  for (const size_t word : {at + 4, at + 8, at + 16}) {
    std::vector<uint8_t> stray = noneWire;
    storeU32(stray, word, 1);
    expectInvalidCount(stray);
  }
  // The counts are checked before the tokens are read.
  std::vector<uint8_t> overlong = wire;
  storeU32(overlong, at + 4, kMaximumThinkingEndTokens + 1);
  expectInvalidCount(overlong);
  std::vector<uint8_t> overlongStart = wire;
  storeU32(overlongStart, at + 16, kMaximumThinkingStartTokens + 1);
  expectInvalidCount(overlongStart);
  std::vector<uint8_t> uncounted = wire;
  storeU32(uncounted, at + 4, 3);
  const auto decoded = decodeClient(uncounted, kLimits);
  CHECK(test, !decoded && decoded.issue &&
                  decoded.issue->code == IssueCode::InvalidPayloadLength);

  for (const std::vector<uint32_t> &end :
       {std::vector<uint32_t>{}, std::vector<uint32_t>(kMaximumThinkingEndTokens + 1, 198),
        std::vector<uint32_t>{248069, 248069}, std::vector<uint32_t>{248058, 248069}}) {
    RequestFrame invalid = exampleRequest();
    invalid.thinkingBudget->end = end;
    if (!end.empty())
      invalid.thinkingBudget->end.back() = 248069;
    expectRequestIssue(test, invalid, IssueCode::InvalidCount);
  }
  RequestFrame invalidStart = exampleRequest();
  invalidStart.thinkingBudget->start.assign(kMaximumThinkingStartTokens + 1, 42);
  expectRequestIssue(test, invalidStart, IssueCode::InvalidCount);
  RequestFrame score = exampleScoreRequest();
  score.thinkingBudget = ThinkingBudget{0, {248069}, 248069};
  expectRequestIssue(test, score, IssueCode::InvalidCount);
}

std::string jsonOfExactSize(size_t bytes) {
  if (bytes < 8)
    throw std::invalid_argument("JSON size is too small");
  return "{\"x\":\"" + std::string(bytes - 8, 'a') + "\"}";
}

// The status JSON is opaque and only its size is bounded; a client frame over
// the frame limit is refused at its header.
void testBoundedArbitraryStatusJsonAndFrames() {
  constexpr std::string_view test = "bounded status JSON and frames";
  ProtocolLimits limits;
  limits.maxFramePayloadBytes = 128 * 1024;
  limits.maxStatusJsonBytes = limits.maxFramePayloadBytes - 8;
  limits.maxErrorStringBytes = 1024;
  StatusJsonEvent maximum{
      99, jsonOfExactSize(static_cast<size_t>(limits.maxStatusJsonBytes))};
  auto encoded = serializeEvent(maximum, limits);
  CHECK(test, encoded);
  if (encoded) {
    std::vector<EngineEvent> decoded = peer::decodeEvents(*encoded.value);
    CHECK(test, decoded.size() == 1 && decoded.front() == EngineEvent{maximum});
  }

  StatusJsonEvent tooLarge = maximum;
  tooLarge.json.push_back(' ');
  expectEventIssue(test, tooLarge, IssueCode::LimitExceeded, limits);
  expectEventIssue(test, StatusJsonEvent{1, ""}, IssueCode::LimitExceeded,
                   limits);
  expectEventIssue(test,
                   StartFailedEvent{StartFailureKind::Internal, {},
                                    std::string(limits.maxErrorStringBytes + 1,
                                                'x')},
                   IssueCode::LimitExceeded, limits);

  RequestFrame oversized = exampleRequest();
  oversized.promptTokens.assign(limits.maxFramePayloadBytes / 4, 7);
  ProtocolIssue issue = parserIssue(peer::serialize(oversized), limits);
  CHECK(test, issue.failureClass == FailureClass::ProtocolFatal);
  CHECK(test, issue.code == IssueCode::FrameTooLarge);
}

void testFailureTaxonomy() {
  constexpr std::string_view test = "failure taxonomy";
  for (ErrorEvent expected : {
           ErrorEvent{FailureClass::RequestError, 5, true, "busy",
                      "retry this request"},
           ErrorEvent{FailureClass::RequestError, 5, false, "capacity_exhausted",
                      "does not fit alone", 0,
                      {splash::engine::CapacityLimit::Memory, 4080}},
           ErrorEvent{FailureClass::EngineUnhealthy, 0, false, "metal_error",
                      "replace engine"},
           ErrorEvent{FailureClass::ProtocolFatal, 0, false, "framing_error",
                      "close stream"},
       }) {
    CHECK(test, roundTripEvent(expected) == expected);
  }

  CHECK(test, !connectionMustClose(FailureClass::RequestError));
  CHECK(test, connectionMustClose(FailureClass::EngineUnhealthy));
  CHECK(test, connectionMustClose(FailureClass::ProtocolFatal));

  RequestFrame invalid = exampleRequest();
  invalid.sampling.topP = 0.0f;
  expectRequestIssue(test, invalid, IssueCode::InvalidSampling);

  // A warm-up has steps, and no more of them done than it has.
  expectEventIssue(test, WarmingEvent{0, 0}, IssueCode::InvalidCount);
  expectEventIssue(test, WarmingEvent{10, 9}, IssueCode::InvalidCount);
  expectEventIssue(test, ReadyEvent{0, 4096, false, 64, {1}, 9},
                   IssueCode::InvalidCount);
  // Ready names the tokens that end generation, each inside the vocabulary.
  expectEventIssue(test, ReadyEvent{4, 4096, false, 64, {}, 9},
                   IssueCode::InvalidCount);
  expectEventIssue(test, ReadyEvent{4, 4096, false, 64, {1, 64}, 9},
                   IssueCode::InvalidCount);
  expectEventIssue(test, ReadyEvent{4, 4096, false, 64, {1}, 0},
                   IssueCode::InvalidCount);
  StartFailedEvent unknownKind;
  unknownKind.kind = static_cast<StartFailureKind>(9);
  expectEventIssue(test, unknownKind, IssueCode::InvalidEnumValue);
  StartFailedEvent unknownBound;
  unknownBound.shortfall.bound = static_cast<ShortfallBound>(3);
  expectEventIssue(test, unknownBound, IssueCode::InvalidEnumValue);
  expectEventIssue(test, StartEvent{8, ExecutionLimits::maximumBatchWidth, 0},
                   IssueCode::InvalidCount);
  StartEvent unknownEnd{8, 0, 0};
  unknownEnd.reuseEnd = static_cast<splash::engine::ReuseEnd>(splash::engine::kReuseEnds);
  expectEventIssue(test, unknownEnd, IssueCode::InvalidEnumValue);
  expectEventIssue(test,
                   TokensEvent{8, std::numeric_limits<uint32_t>::max(), {1}},
                   IssueCode::IntegerOverflow);
  // A mask request's tokens are a tree: a parent each, the first the root,
  // and every other one's before it.
  expectEventIssue(test, MaskRequestEvent{8, 1, 4, {101, 102}, {kNoMaskParent}}, IssueCode::InvalidCount);
  expectEventIssue(test, MaskRequestEvent{8, 1, 4, {101, 102}, {0, 0}}, IssueCode::InvalidConstraint);
  expectEventIssue(test, MaskRequestEvent{8, 1, 4, {101, 102, 103}, {kNoMaskParent, 0, 2}},
                   IssueCode::InvalidConstraint);
  expectEventIssue(test,
                   ErrorEvent{FailureClass::RequestError, 0, false, "bad", ""},
                   IssueCode::InvalidErrorClassification);
  // Only a retryable error says when to retry.
  expectEventIssue(test,
                   ErrorEvent{FailureClass::RequestError, 5, false, "bad", "", 60},
                   IssueCode::InvalidErrorClassification);
  // Only a request's capacity failure says what it lacked, and what fits
  // only with what it lacked.
  using splash::engine::CapacityLimit;
  expectEventIssue(test,
                   ErrorEvent{FailureClass::RequestError, 5, false, "bad", "", 0,
                              {static_cast<CapacityLimit>(5), 0}},
                   IssueCode::InvalidEnumValue);
  expectEventIssue(test,
                   ErrorEvent{FailureClass::EngineUnhealthy, 0, false, "bad", "", 0,
                              {CapacityLimit::Memory, 0}},
                   IssueCode::InvalidErrorClassification);
  expectEventIssue(test,
                   ErrorEvent{FailureClass::RequestError, 5, false, "bad", "", 0,
                              {CapacityLimit::None, 64}},
                   IssueCode::InvalidErrorClassification);
}

// A client frame's failure is its request's error only when the frame names
// the request; with request id 0 it closes the stream, however else the
// frame is malformed.
void testUnnamedRequestFailuresAreFatal() {
  constexpr std::string_view test = "unnamed request failures";
  auto expect = [&](const ClientMessage &message, IssueCode code,
                    FailureClass failureClass,
                    const ProtocolLimits &limits = kLimits) {
    auto decoded = decodeClient(peer::serialize(message), limits);
    CHECK(test, !decoded && decoded.issue);
    if (decoded.issue) {
      CHECK(test, decoded.issue->failureClass == failureClass);
      CHECK(test, decoded.issue->code == code);
    }
  };
  RequestFrame unnamed = exampleRequest();
  unnamed.requestId = 0;
  expect(unnamed, IssueCode::InvalidRequestId, FailureClass::ProtocolFatal);
  ProtocolLimits fourTokens;
  fourTokens.maxPromptTokens = 4;
  expect(unnamed, IssueCode::LimitExceeded, FailureClass::ProtocolFatal,
         fourTokens);
  expect(CancelFrame{0}, IssueCode::InvalidRequestId,
         FailureClass::ProtocolFatal);
  expect(StopFrame{0}, IssueCode::InvalidRequestId,
         FailureClass::ProtocolFatal);
  expect(MaskResponseFrame{0, 7, {1}, {}}, IssueCode::InvalidRequestId,
         FailureClass::ProtocolFatal);
  expect(MaskResponseFrame{91, 0, {1}, {}}, IssueCode::InvalidRequestId,
         FailureClass::RequestError);
  // A mask response's forced tokens hold at most a row and a token for each
  // token of the largest request, after each of its rows: four words where a
  // request simulates one token.
  ProtocolLimits oneToken;
  oneToken.maxSimulationTokens = 1;
  expect(MaskResponseFrame{91, 7, {1}, {0, 5, 1, 6, 1, 7}}, IssueCode::LimitExceeded,
         FailureClass::RequestError, oneToken);
  const auto fits = decodeClient(peer::serialize(MaskResponseFrame{91, 7, {1}, {0, 5, 1, 6}}), oneToken);
  const std::vector<uint32_t> forced{0, 5, 1, 6};
  CHECK(test, fits && std::get<MaskResponseFrame>(*fits.value).forcedTokens == forced);
  // A GPU share outside 50 to 100 percent names no request.
  for (const uint32_t percent : {49U, 10U, 101U})
    expect(GpuShareFrame{808, percent}, IssueCode::LimitExceeded, FailureClass::ProtocolFatal);
  for (const uint32_t percent : {50U, 75U, 100U}) {
    const auto share = decodeClient(peer::serialize(GpuShareFrame{808, percent}), kLimits);
    CHECK(test, share && std::get<GpuShareFrame>(*share.value).percent == percent);
  }
}

void testInvalidLimitsAndOuterTruncation() {
  constexpr std::string_view test = "invalid limits and outer truncation";
  ProtocolLimits invalid;
  invalid.maxFramePayloadBytes = std::numeric_limits<uint64_t>::max();
  const std::optional<ProtocolIssue> refused = validateLimits(invalid);
  CHECK(test, refused);
  if (refused) {
    CHECK(test, refused->failureClass == FailureClass::ProtocolFatal);
    CHECK(test, refused->code == IssueCode::LimitExceeded);
  }

  auto claimsOneMore = peer::serialize(exampleRequest());
  storeU64(claimsOneMore, 8, loadU64(claimsOneMore, 8) + 1);
  ProtocolIssue issue = parserIssue(claimsOneMore, kLimits);
  CHECK(test, issue.code == IssueCode::TruncatedFrame);
  CHECK(test, issue.failureClass == FailureClass::ProtocolFatal);
}

void testFuzzLikeInputsAndMutations() {
  constexpr std::string_view test = "fuzz-like malformed inputs";
  std::mt19937_64 random(0x5eed1234ULL);

  for (uint32_t iteration = 0; iteration < 3000; ++iteration) {
    size_t length = static_cast<size_t>(random() % 257);
    std::vector<uint8_t> bytes(length);
    for (uint8_t &byte : bytes)
      byte = static_cast<uint8_t>(random());

    FrameParser parser(kLimits);
    size_t offset = 0;
    uint32_t steps = 0;
    bool failed = false;
    while (offset < bytes.size() && !failed) {
      size_t chunk = std::min<size_t>(1 + random() % 31, bytes.size() - offset);
      ParseStep step = parser.consume(
          std::span<const uint8_t>(bytes.data() + offset, chunk));
      CHECK(test, step.consumedBytes <= chunk);
      failed = step.issue.has_value();
      if (!step.consumedBytes && !failed) {
        CHECK(test, false);
        break;
      }
      offset += step.consumedBytes;
      if (step.frame) {
        static_cast<void>(decodeFrame(std::move(*step.frame), kLimits));
      }
      if (++steps > 1024) {
        CHECK(test, false);
        break;
      }
    }
    if (!failed)
      static_cast<void>(parser.finish());
  }

  const std::vector<uint8_t> valid = peer::serialize(exampleRequest());
  for (uint32_t iteration = 0; iteration < 2000; ++iteration) {
    std::vector<uint8_t> mutated = valid;
    size_t mutations = 1 + random() % 4;
    for (size_t count = 0; count < mutations; ++count) {
      mutated[random() % mutated.size()] = static_cast<uint8_t>(random());
    }
    FrameParser parser(kLimits);
    size_t offset = 0;
    bool failed = false;
    while (offset < mutated.size() && !failed) {
      ParseStep step =
          parser.consume(std::span<const uint8_t>(mutated).subspan(offset));
      failed = step.issue.has_value();
      if (!step.consumedBytes && !failed) {
        CHECK(test, false);
        break;
      }
      offset += step.consumedBytes;
      if (step.frame) {
        static_cast<void>(decodeFrame(std::move(*step.frame), kLimits));
      }
    }
    if (!failed)
      static_cast<void>(parser.finish());
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " protocol_golden.txt\n";
    return 2;
  }
  try {
    testGoldenVectors(argv[1]);
    testRequestRoundTrip();
    testVideoSpans();
    testScoreRequestAndDoneLogits();
    testClientAndEventStreams();
    testOneByteIncrementalParsing();
    testLargeIncrementalFrameHasNoGeometricCapacitySlack();
    testImagePixelsFrame();
    testHeaderFailures();
    testTruncationAtEveryBoundary();
    testMalformedPayloadClassification();
    testPromptAndImageSpanRejections();
    testSamplingBlock();
    testRequestFlags();
    testThinkingBudget();
    testBoundedArbitraryStatusJsonAndFrames();
    testFailureTaxonomy();
    testUnnamedRequestFailuresAreFatal();
    testInvalidLimitsAndOuterTruncation();
    testFuzzLikeInputsAndMutations();
  } catch (const std::exception &error) {
    ++failures;
    std::cerr << "UNCAUGHT EXCEPTION: " << error.what() << '\n';
  }

  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "native protocol tests passed\n";
  return 0;
}
