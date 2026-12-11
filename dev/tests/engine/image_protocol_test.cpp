#include "engine/Protocol.hpp"
#include "video/protocol/ImageProtocol.hpp"
#include "video/protocol/VideoProtocol.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

// The image engine's stream (video/protocol/ImageProtocol.hpp): the golden
// bytes the server's image codec writes and reads, each frame's rules, the
// parser's failures, the refusals between the image and the video streams,
// and the frames it carries through the video codec as that codec encodes
// them.
namespace {

using namespace splash::video::wire;
namespace protocol = splash::protocol;
using protocol::CancelFrame;
using protocol::ErrorEvent;
using protocol::FailureClass;
using protocol::IssueCode;
using protocol::kFrameHeaderBytes;
using protocol::ProtocolIssue;
using protocol::ProtocolResult;
using protocol::StartFailedEvent;
using protocol::StartFailureKind;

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

const ImageLimits kLimits{};

uint16_t loadU16(const std::vector<uint8_t> &bytes, size_t offset) {
  return static_cast<uint16_t>(bytes.at(offset) | (bytes.at(offset + 1) << 8));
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

void storeU64(std::vector<uint8_t> &bytes, size_t offset, uint64_t value) {
  for (uint32_t index = 0; index < 8; ++index) {
    bytes.at(offset + index) = static_cast<uint8_t>(value >> (index * 8));
  }
}

// The server's side of the stream, written apart from the engine's codec.
class Writer {
public:
  void u8(uint8_t value) { bytes_.push_back(value); }
  void u16(uint16_t value) {
    for (uint32_t shift = 0; shift < 16; shift += 8)
      u8(static_cast<uint8_t>(value >> shift));
  }
  void u32(uint32_t value) {
    for (uint32_t shift = 0; shift < 32; shift += 8)
      u8(static_cast<uint8_t>(value >> shift));
  }
  void u64(uint64_t value) {
    for (uint32_t shift = 0; shift < 64; shift += 8)
      u8(static_cast<uint8_t>(value >> shift));
  }
  void raw(std::span<const uint8_t> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }
  void words(const std::vector<uint32_t> &values) {
    for (uint32_t value : values)
      u32(value);
  }
  [[nodiscard]] std::vector<uint8_t> take() { return std::move(bytes_); }

private:
  std::vector<uint8_t> bytes_;
};

std::vector<uint8_t> frameBytes(ImageFrameType type,
                                const std::vector<uint8_t> &payload) {
  Writer out;
  out.raw(kVideoMagic);
  out.u16(kVideoProtocolVersion);
  out.u16(static_cast<uint16_t>(type));
  out.u64(payload.size());
  out.raw(payload);
  return out.take();
}

std::vector<uint8_t> clientFrame(const ImageRequestFrame &request) {
  Writer out;
  out.u64(request.requestId);
  out.u8(static_cast<uint8_t>(request.dit.size()));
  out.u8(request.flags);
  out.u32(request.width);
  out.u32(request.height);
  out.u32(request.steps);
  out.u64(request.seed);
  out.u32(static_cast<uint32_t>(request.promptTokens.size()));
  out.u32(0);  // references
  out.raw(std::span(reinterpret_cast<const uint8_t *>(request.dit.data()), request.dit.size()));
  out.words(request.promptTokens);
  return frameBytes(ImageFrameType::ImageRequest, out.take());
}

std::vector<uint8_t> clientFrame(const CancelFrame &cancel) {
  Writer out;
  out.u64(cancel.requestId);
  return frameBytes(ImageFrameType::Cancel, out.take());
}

std::vector<uint8_t> clientFrame(const ImageClientMessage &message) {
  return std::visit([](const auto &each) { return clientFrame(each); },
                    message);
}

// The server's reading of the image events of one frame.
class Reader {
public:
  explicit Reader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  uint64_t take(size_t count) {
    if (bytes_.size() - offset_ < count)
      throw std::runtime_error("the event is truncated");
    uint64_t value = 0;
    for (size_t index = 0; index < count; ++index)
      value |= static_cast<uint64_t>(bytes_[offset_ + index]) << (index * 8);
    offset_ += count;
    return value;
  }
  uint8_t u8() { return static_cast<uint8_t>(take(1)); }
  uint32_t u32() { return static_cast<uint32_t>(take(4)); }
  uint64_t u64() { return take(8); }
  std::vector<uint8_t> rest() {
    std::vector<uint8_t> result(bytes_.begin() + static_cast<std::ptrdiff_t>(offset_), bytes_.end());
    offset_ = bytes_.size();
    return result;
  }
  [[nodiscard]] bool done() const { return offset_ == bytes_.size(); }

private:
  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

ImageEvent decodeEvent(const std::vector<uint8_t> &frame) {
  if (frame.size() < kFrameHeaderBytes ||
      !std::equal(kVideoMagic.begin(), kVideoMagic.end(), frame.begin()) ||
      loadU16(frame, 4) != kVideoProtocolVersion ||
      loadU64(frame, 8) != frame.size() - kFrameHeaderBytes)
    throw std::runtime_error("the event's header is not the image stream's");
  Reader in(std::span<const uint8_t>(frame).subspan(kFrameHeaderBytes));
  ImageEvent event;
  switch (static_cast<ImageFrameType>(loadU16(frame, 6))) {
  case ImageFrameType::ImageReady: {
    ImageReadyEvent ready;
    ready.maxConcurrentRequests = in.u32();
    ready.maxPromptTokens = in.u32();
    ready.maxCanvasSide = in.u32();
    ready.maxReferences = in.u32();
    ready.maxCanvasPixels = in.u64();
    event = ready;
    break;
  }
  case ImageFrameType::VideoProgress: {
    VideoProgressEvent progress;
    progress.requestId = in.u64();
    progress.phase = static_cast<VideoPhase>(in.u8());
    progress.step = in.u32();
    progress.steps = in.u32();
    progress.elapsedMicros = in.u64();
    progress.peakFootprintBytes = in.u64();
    event = progress;
    break;
  }
  case ImageFrameType::ImageOutput: {
    ImageOutputEvent output;
    output.requestId = in.u64();
    output.width = in.u32();
    output.height = in.u32();
    output.wallMicros = in.u64();
    output.format = static_cast<ImageOutputFormat>(in.u8());
    output.pixels = in.rest();
    event = std::move(output);
    break;
  }
  default:
    throw std::runtime_error("the frame is not an image event this test reads");
  }
  if (!in.done())
    throw std::runtime_error("the event has bytes past its fields");
  return event;
}

const ImageRequestFrame kImageRequest{92, "image-int8-6", 0, 2048, 2048, 0, 42, {5, 6, 7}};

const std::vector<std::pair<std::string, ImageClientMessage>> &clientMessages() {
  static const std::vector<std::pair<std::string, ImageClientMessage>> messages{
      // The default 2048 x 2048 canvas at the DiT's steps.
      {"image_request", kImageRequest},
  };
  return messages;
}

const std::vector<std::pair<std::string, ImageEvent>> &imageEvents() {
  static const std::vector<std::pair<std::string, ImageEvent>> events{
      {"image_ready", ImageReadyEvent{1, 32768, 8192, 16, 20'000'000}},
      {"image_output",
       ImageOutputEvent{92, 2, 1, 1'234'567, ImageOutputFormat::Rgb8, {0, 1, 2, 3, 4, 5}}},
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

std::vector<ImageFrame> parseAll(const std::vector<uint8_t> &bytes,
                                 const ImageLimits &limits) {
  ImageFrameParser parser(limits);
  std::vector<ImageFrame> frames;
  size_t offset = 0;
  while (offset < bytes.size()) {
    ImageParseStep step =
        parser.consume(std::span<const uint8_t>(bytes).subspan(offset));
    if (step.issue)
      throw std::runtime_error(step.issue->describe());
    if (!step.consumedBytes)
      throw std::runtime_error("parser made no progress");
    offset += step.consumedBytes;
    if (step.frame)
      frames.push_back(std::move(*step.frame));
  }
  if (auto issue = parser.finish())
    throw std::runtime_error(issue->describe());
  return frames;
}

// The engine's view of one frame the server wrote.
ProtocolResult<ImageClientMessage> decodeClient(const std::vector<uint8_t> &bytes,
                                                const ImageLimits &limits) {
  std::vector<ImageFrame> frames = parseAll(bytes, limits);
  if (frames.size() != 1)
    throw std::runtime_error("expected one frame");
  return decodeImageFrame(std::move(frames.front()), limits);
}

ProtocolIssue parserIssue(const std::vector<uint8_t> &bytes,
                          const ImageLimits &limits) {
  ImageFrameParser parser(limits);
  size_t offset = 0;
  while (offset < bytes.size()) {
    ImageParseStep step =
        parser.consume(std::span<const uint8_t>(bytes).subspan(offset));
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

// The issue of the video stream's parser at a frame.
ProtocolIssue videoParserIssue(const std::vector<uint8_t> &bytes) {
  VideoFrameParser parser(VideoLimits{});
  VideoParseStep step = parser.consume(bytes);
  if (step.issue)
    return *step.issue;
  if (auto issue = parser.finish())
    return *issue;
  throw std::runtime_error("expected a video parser issue");
}

// Each client frame the server writes decodes to its message and is what this
// test's writer writes, and each event serializes to exactly the bytes the
// server decodes.
void testGoldenVectors(const std::map<std::string, std::vector<uint8_t>> &golden) {
  constexpr std::string_view test = "golden vectors";
  CHECK(test, golden.size() == clientMessages().size() + imageEvents().size());
  for (const auto &[name, expected] : clientMessages()) {
    const auto found = golden.find(name);
    const auto decoded = found == golden.end()
                             ? ProtocolResult<ImageClientMessage>{}
                             : decodeClient(found->second, kLimits);
    check(decoded && *decoded.value == expected, name, test, __LINE__);
    check(found != golden.end() && clientFrame(expected) == found->second,
          name, test, __LINE__);
  }
  for (const auto &[name, expected] : imageEvents()) {
    const auto found = golden.find(name);
    const auto serialized = serializeImageEvent(expected, kLimits);
    check(found != golden.end() && serialized &&
              *serialized.value == found->second,
          name, test, __LINE__);
    check(found != golden.end() && decodeEvent(found->second) == expected, name,
          test, __LINE__);
  }
}

// A video engine refuses every image frame at its header, and the image
// engine every video request and event: both are protocol-fatal unknown frame
// types. Cancel is the same frame on both streams.
void testCrossRefusals(const std::map<std::string, std::vector<uint8_t>> &golden,
                       const std::map<std::string, std::vector<uint8_t>> &videoGolden) {
  constexpr std::string_view test = "cross refusals";
  for (const auto &[name, bytes] : golden) {
    const ProtocolIssue issue = videoParserIssue(bytes);
    check(issue.failureClass == FailureClass::ProtocolFatal &&
              issue.code == IssueCode::UnknownFrameType,
          name, test, __LINE__);
  }
  size_t refused = 0;
  for (const auto &[name, bytes] : videoGolden) {
    if (name == "cancel") {
      const auto decoded = decodeClient(bytes, kLimits);
      check(decoded && std::get<CancelFrame>(*decoded.value) == CancelFrame{92},
            name, test, __LINE__);
      continue;
    }
    const ProtocolIssue issue = parserIssue(bytes, kLimits);
    check(issue.failureClass == FailureClass::ProtocolFatal &&
              issue.code == IssueCode::UnknownFrameType,
          name, test, __LINE__);
    ++refused;
  }
  // The video golden file's four requests and six events.
  CHECK(test, videoGolden.contains("video_request") && refused == videoGolden.size() - 1);
}

// Client frames arrive one after another on one stream.
void testClientStream() {
  constexpr std::string_view test = "client stream";
  std::vector<uint8_t> clients;
  std::vector<ImageClientMessage> sent;
  for (const auto &[name, message] : clientMessages())
    sent.push_back(message);
  sent.push_back(CancelFrame{92});
  for (const ImageClientMessage &message : sent) {
    const auto bytes = clientFrame(message);
    clients.insert(clients.end(), bytes.begin(), bytes.end());
  }
  std::vector<ImageFrame> frames = parseAll(clients, kLimits);
  CHECK(test, frames.size() == sent.size());
  for (size_t index = 0; index < std::min(frames.size(), sent.size()); ++index) {
    auto decoded = decodeImageFrame(std::move(frames[index]), kLimits);
    CHECK(test, decoded && *decoded.value == sent[index]);
  }
}

// One byte at a time, the parser yields the frame once, at its last byte.
void testOneByteIncrementalParsing() {
  constexpr std::string_view test = "one-byte incremental parser";
  const ImageRequestFrame request = kImageRequest;
  ImageFrameParser parser(kLimits);
  std::optional<ImageFrame> frame;
  for (uint8_t byte : clientFrame(request)) {
    std::array<uint8_t, 1> input{byte};
    ImageParseStep step = parser.consume(input);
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
  auto decoded = decodeImageFrame(std::move(*frame), kLimits);
  CHECK(test, decoded && std::get<ImageRequestFrame>(*decoded.value) == request);
}

// Progress, Error and StartFailed are the video stream's frames, byte for
// byte as the video codec writes them.
void testVideoStreamPayloads() {
  constexpr std::string_view test = "video stream payloads";
  const VideoLimits videoLimits{};
  const std::vector<std::pair<ImageEvent, VideoEvent>> carried{
      {VideoProgressEvent{92, VideoPhase::Denoise, 3, 6, 312'000'000, 15'200'000'000},
       VideoProgressEvent{92, VideoPhase::Denoise, 3, 6, 312'000'000, 15'200'000'000}},
      {ErrorEvent{FailureClass::RequestError, 92, false, "cancelled", "the image request was cancelled"},
       ErrorEvent{FailureClass::RequestError, 92, false, "cancelled", "the image request was cancelled"}},
      {ErrorEvent{FailureClass::EngineUnhealthy, 0, false, "image_engine_failed", "the image VAE failed"},
       ErrorEvent{FailureClass::EngineUnhealthy, 0, false, "image_engine_failed", "the image VAE failed"}},
      {StartFailedEvent{StartFailureKind::Device, {}, "the image engine runs on an Apple10 GPU (M5) or later"},
       StartFailedEvent{StartFailureKind::Device, {}, "the image engine runs on an Apple10 GPU (M5) or later"}},
  };
  for (const auto &[image, video] : carried) {
    const auto ours = serializeImageEvent(image, kLimits);
    const auto theirs = serializeVideoEvent(video, videoLimits);
    CHECK(test, ours && theirs && *ours.value == *theirs.value);
  }
  // The engine protocol's rules hold for them in the image stream too.
  const auto unnamed = serializeImageEvent(
      ImageEvent{ErrorEvent{FailureClass::RequestError, 0, false, "bad", ""}}, kLimits);
  CHECK(test, !unnamed && unnamed.issue &&
                  unnamed.issue->code == IssueCode::InvalidErrorClassification &&
                  unnamed.issue->failureClass == FailureClass::EngineUnhealthy);
  // A Cancel names its request: without one the stream closes.
  const auto anonymous = decodeClient(clientFrame(CancelFrame{0}), kLimits);
  CHECK(test, !anonymous && anonymous.issue &&
                  anonymous.issue->failureClass == FailureClass::ProtocolFatal &&
                  anonymous.issue->code == IssueCode::InvalidRequestId);
}

// A request's error carries its id, so the stream survives it.
void expectRequestIssue(std::string_view test, const ImageRequestFrame &invalid,
                        IssueCode code) {
  auto decoded = decodeClient(clientFrame(invalid), kLimits);
  CHECK(test, !decoded);
  if (decoded.issue) {
    CHECK(test, decoded.issue->failureClass == FailureClass::RequestError);
    CHECK(test, decoded.issue->code == code);
    CHECK(test, decoded.issue->requestId == invalid.requestId);
  }
}

// An event that breaks its rules is the engine's defect.
void expectEventIssue(std::string_view test, const ImageEvent &invalid,
                      IssueCode code) {
  auto serialized = serializeImageEvent(invalid, kLimits);
  CHECK(test, !serialized);
  if (serialized.issue) {
    CHECK(test, serialized.issue->failureClass == FailureClass::EngineUnhealthy);
    CHECK(test, serialized.issue->code == code);
  }
}

// An image request needs a prompt, a canvas, a DiT name and no flags. Ready
// needs its capacities, progress an image's phase, the output its pixels.
void testImageFrameRejections() {
  constexpr std::string_view test = "image frame rejections";
  ImageRequestFrame empty = kImageRequest, noWidth = empty, unnamed = empty, parent = empty,
                    upper = empty, flagged = empty;
  empty.promptTokens.clear();
  noWidth.width = 0;
  unnamed.dit.clear();
  parent.dit = "..";
  upper.dit = "Image-int8-6";
  flagged.flags = 1;
  expectRequestIssue(test, empty, IssueCode::LimitExceeded);
  expectRequestIssue(test, noWidth, IssueCode::InvalidCount);
  for (const ImageRequestFrame &name : {unnamed, parent, upper, flagged})
    expectRequestIssue(test, name, IssueCode::InvalidEnumValue);
  // Without its id, a request's failure closes the stream.
  ImageRequestFrame anonymous = kImageRequest;
  anonymous.requestId = 0;
  const auto closed = decodeClient(clientFrame(anonymous), kLimits);
  CHECK(test, !closed && closed.issue &&
                  closed.issue->failureClass == FailureClass::ProtocolFatal &&
                  closed.issue->code == IssueCode::InvalidRequestId);

  expectEventIssue(test, ImageReadyEvent{0, 32768, 8192, 0, 20'000'000}, IssueCode::InvalidCount);
  expectEventIssue(test, ImageReadyEvent{1, 32768, 0, 0, 20'000'000}, IssueCode::InvalidCount);
  expectEventIssue(test, ImageReadyEvent{1, 32768, 8192, 0, 0}, IssueCode::InvalidCount);
  expectEventIssue(test, ImageReadyEvent{1, 32768, 8192, kMaxImageReferences + 1, 20'000'000},
                   IssueCode::LimitExceeded);
  // The largest canvas's ImageOutput, 25 + 3 x maxCanvasPixels bytes, fits one frame.
  const uint64_t fittingPixels = (kLimits.shared.maxFramePayloadBytes - 25) / 3;
  CHECK(test, serializeImageEvent(ImageReadyEvent{1, 32768, 8192, 0, fittingPixels}, kLimits));
  expectEventIssue(test, ImageReadyEvent{1, 32768, 8192, 0, fittingPixels + 1},
                   IssueCode::LimitExceeded);
  for (VideoPhase phase : {VideoPhase::Preview, VideoPhase::Audio, VideoPhase::Mux})
    expectEventIssue(test, VideoProgressEvent{92, phase, 0, 1, 0, 0}, IssueCode::InvalidEnumValue);
  // The video stream's rules of progress hold too.
  expectEventIssue(test, VideoProgressEvent{92, VideoPhase::Denoise, 7, 6, 0, 0},
                   IssueCode::InvalidCount);
  expectEventIssue(test, ImageOutputEvent{92, 2, 1, 0, ImageOutputFormat::Rgb8, {1, 2, 3}},
                   IssueCode::LimitExceeded);
  expectEventIssue(test, ImageOutputEvent{92, 0, 1, 0, ImageOutputFormat::Rgb8, {}},
                   IssueCode::LimitExceeded);
  expectEventIssue(test, ImageOutputEvent{0, 1, 1, 0, ImageOutputFormat::Rgb8, {1, 2, 3}},
                   IssueCode::InvalidRequestId);
  expectEventIssue(test,
                   ImageOutputEvent{92, 1, 1, 0, static_cast<ImageOutputFormat>(1), {1, 2, 3}},
                   IssueCode::InvalidEnumValue);
}

// What the engine refuses against what it announced: a canvas off the 32 px
// grid or beyond its bounds, steps the DiT does not take, a prompt beyond its
// bound.
void testAnnouncedBounds() {
  constexpr std::string_view test = "announced bounds";
  const ImageReadyEvent ready{1, 32768, 8192, 0, 20'000'000};
  auto expect = [&](const ImageRequestFrame &request, std::optional<IssueCode> code) {
    const auto issue = checkImageRequest(request, ready, 6);
    CHECK(test, issue.has_value() == code.has_value());
    if (issue && code) {
      CHECK(test, issue->failureClass == FailureClass::RequestError);
      CHECK(test, issue->code == *code);
      CHECK(test, issue->requestId == request.requestId);
    }
  };
  ImageRequestFrame request = kImageRequest;
  expect(request, std::nullopt);
  request.steps = 6;
  expect(request, std::nullopt);
  request.steps = 8;
  expect(request, IssueCode::InvalidCount);
  request = kImageRequest;
  request.width = 2040;
  expect(request, IssueCode::InvalidCount);
  // 20 MP: 8192 x 2432 is within, 8192 x 2464 beyond; 8224 is beyond a side.
  request = kImageRequest;
  request.width = 8192;
  request.height = 2432;
  expect(request, std::nullopt);
  request.height = 2464;
  expect(request, IssueCode::LimitExceeded);
  request.width = 8224;
  request.height = 32;
  expect(request, IssueCode::LimitExceeded);
  request = kImageRequest;
  request.promptTokens.assign(32769, 5);
  expect(request, IssueCode::LimitExceeded);
}

// A request's DiT name, flags and references, as their bytes say them: the
// name's length (payload byte 8) past the bytes that follow, a byte outside
// validDitName's (the name at byte 38), a flag the protocol does not define
// (byte 9), or a reference (the count at byte 34), which the engine takes
// none of.
void testMalformedPayloadClassification() {
  constexpr std::string_view test = "malformed payload classification";
  auto expect = [&](const std::vector<uint8_t> &bytes, IssueCode code) {
    auto decoded = decodeClient(bytes, kLimits);
    CHECK(test, !decoded && decoded.issue);
    if (decoded.issue) {
      CHECK(test, decoded.issue->failureClass == FailureClass::RequestError);
      CHECK(test, decoded.issue->code == code);
    }
  };
  auto longName = clientFrame(kImageRequest);
  longName[kFrameHeaderBytes + 8] = 0xff;
  expect(longName, IssueCode::InvalidPayloadLength);
  auto highName = clientFrame(kImageRequest);
  highName[kFrameHeaderBytes + 38] = 0x80;
  expect(highName, IssueCode::InvalidEnumValue);
  auto flags = clientFrame(kImageRequest);
  flags[kFrameHeaderBytes + 9] = 2;
  expect(flags, IssueCode::InvalidEnumValue);
  auto references = clientFrame(kImageRequest);
  references[kFrameHeaderBytes + 34] = 1;
  expect(references, IssueCode::LimitExceeded);
}

void testHeaderFailures() {
  constexpr std::string_view test = "fatal header validation";
  const std::vector<uint8_t> valid = clientFrame(kImageRequest);

  auto expect = [&](std::vector<uint8_t> bytes, IssueCode code) {
    ProtocolIssue issue = parserIssue(bytes, kLimits);
    CHECK(test, issue.failureClass == FailureClass::ProtocolFatal);
    CHECK(test, issue.code == code);
  };

  auto badMagic = valid;
  badMagic[0] = 'X';
  expect(std::move(badMagic), IssueCode::BadMagic);

  auto version = valid;
  storeU16(version, 4, 2);
  expect(std::move(version), IssueCode::UnsupportedVersion);

  auto unknownType = valid;
  storeU16(unknownType, 6, 0x7777);
  expect(std::move(unknownType), IssueCode::UnknownFrameType);

  // The engine never receives the frames it sends.
  for (const auto &[name, event] : imageEvents()) {
    auto bytes = serializeImageEvent(event, kLimits);
    CHECK(test, bytes);
    if (bytes)
      expect(std::move(*bytes.value), IssueCode::UnknownFrameType);
  }

  auto enormous = valid;
  storeU64(enormous, 8, std::numeric_limits<uint64_t>::max());
  expect(std::move(enormous), IssueCode::FrameTooLarge);

  auto tooShort = valid;
  storeU64(tooShort, 8, 37);
  expect(std::move(tooShort), IssueCode::InvalidPayloadLength);

  auto longCancel = clientFrame(CancelFrame{92});
  longCancel.push_back(0);
  storeU64(longCancel, 8, 9);
  expect(std::move(longCancel), IssueCode::FrameTooLarge);

  // A frame of the engine protocol fails at its magic.
  const auto native = protocol::serializeEvent(
      ErrorEvent{FailureClass::RequestError, 92, false, "cancelled", ""},
      kLimits.shared);
  CHECK(test, native);
  if (native)
    expect(*native.value, IssueCode::BadMagic);

  // A caller that keeps feeding a failed parser is a bug.
  ImageFrameParser sticky(kLimits);
  auto corrupted = valid;
  corrupted[0] = 0;
  ImageParseStep first = sticky.consume(corrupted);
  CHECK(test, first.issue);
  bool refused = false;
  try {
    static_cast<void>(sticky.consume(valid));
  } catch (const std::logic_error &) {
    refused = true;
  }
  CHECK(test, refused);
}

void testTruncationAtEveryBoundary() {
  constexpr std::string_view test = "truncation boundaries";
  const std::vector<uint8_t> bytes = clientFrame(kImageRequest);
  for (size_t cut = 1; cut < bytes.size(); ++cut) {
    ImageFrameParser parser(kLimits);
    size_t offset = 0;
    while (offset < cut) {
      ImageParseStep step = parser.consume(
          std::span<const uint8_t>(bytes.data() + offset, cut - offset));
      CHECK(test, !step.issue);
      CHECK(test, step.consumedBytes > 0);
      if (step.issue || !step.consumedBytes)
        break;
      offset += step.consumedBytes;
    }
    auto issue = parser.finish();
    CHECK(test, issue);
    if (issue) {
      CHECK(test, issue->failureClass == FailureClass::ProtocolFatal);
      CHECK(test, issue->code == IssueCode::TruncatedFrame);
    }
  }
  // A payload one byte short of its prompt tokens is the request's error.
  auto shortTokens = clientFrame(kImageRequest);
  shortTokens.pop_back();
  storeU64(shortTokens, 8, loadU64(shortTokens, 8) - 1);
  const auto decoded = decodeClient(shortTokens, kLimits);
  CHECK(test, !decoded && decoded.issue &&
                  decoded.issue->failureClass == FailureClass::RequestError &&
                  decoded.issue->code == IssueCode::InvalidPayloadLength);

  ImageFrameParser empty(kLimits);
  CHECK(test, !empty.finish());
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0]
              << " image_protocol_golden.txt video_protocol_golden.txt\n";
    return 2;
  }
  try {
    const auto golden = readGolden(argv[1]);
    const auto videoGolden = readGolden(argv[2]);
    testGoldenVectors(golden);
    testCrossRefusals(golden, videoGolden);
    testClientStream();
    testOneByteIncrementalParsing();
    testVideoStreamPayloads();
    testImageFrameRejections();
    testAnnouncedBounds();
    testMalformedPayloadClassification();
    testHeaderFailures();
    testTruncationAtEveryBoundary();
  } catch (const std::exception &error) {
    ++failures;
    std::cerr << "UNCAUGHT EXCEPTION: " << error.what() << '\n';
  }

  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "image protocol tests passed\n";
  return 0;
}
