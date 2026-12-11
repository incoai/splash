#include "video/protocol/ImageProtocol.hpp"
#include "Checked.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace splash::video::wire {
namespace {

using protocol::FailureClass;
using protocol::IssueCode;
using protocol::ProtocolIssue;
using protocol::ProtocolResult;

// Cancel: one u64 request id, as the engine protocol's.
constexpr uint64_t kRequestEndFixedBytes = 8;
constexpr uint64_t kImageRequestFixedBytes = 38;
constexpr uint64_t kImageReadyFixedBytes = 24;
constexpr uint64_t kImageOutputFixedBytes = 25;
// The canvas side the image DiT's grid takes: 16 px per latent, 2 x 2
// latents per row.
constexpr uint32_t kImageCanvasStep = 32;

struct PayloadBounds {
  uint64_t minimum = 0;
  uint64_t maximum = 0;
};

ProtocolIssue makeIssue(FailureClass failureClass, IssueCode code,
                        uint64_t requestId, std::string message) {
  return {failureClass, code, requestId, std::move(message)};
}

// A client frame's failure rejects the request it names. One that names none
// cannot be answered as a request's error: the stream closes.
ProtocolIssue requestIssue(IssueCode code, uint64_t requestId,
                           std::string message) {
  return makeIssue(requestId ? FailureClass::RequestError
                             : FailureClass::ProtocolFatal,
                   code, requestId, std::move(message));
}

ProtocolIssue invalidEvent(IssueCode code, uint64_t requestId,
                           std::string message) {
  return makeIssue(FailureClass::EngineUnhealthy, code, requestId,
                   std::move(message));
}

template <typename T> ProtocolResult<T> success(T value) {
  return {std::move(value), std::nullopt};
}

template <typename T> ProtocolResult<T> failure(ProtocolIssue issue) {
  return {std::nullopt, std::move(issue)};
}

std::string_view frameTypeName(ImageFrameType type) {
  switch (type) {
  case ImageFrameType::Cancel:
    return "cancel";
  case ImageFrameType::ImageRequest:
    return "image_request";
  case ImageFrameType::Error:
    return "error";
  case ImageFrameType::StartFailed:
    return "start_failed";
  case ImageFrameType::VideoProgress:
    return "video_progress";
  case ImageFrameType::ImageReady:
    return "image_ready";
  case ImageFrameType::ImageOutput:
    return "image_output";
  }
  return "unknown";
}

std::optional<PayloadBounds> payloadBounds(ImageFrameType type,
                                           const ImageLimits &limits) {
  switch (type) {
  case ImageFrameType::ImageRequest:
    // Its prompt count is checked as a request's own.
    return PayloadBounds{kImageRequestFixedBytes,
                         limits.shared.maxFramePayloadBytes};
  case ImageFrameType::Cancel:
    return PayloadBounds{kRequestEndFixedBytes, kRequestEndFixedBytes};
  default:
    // The engine never receives an event.
    return std::nullopt;
  }
}

std::optional<ProtocolIssue> validatePayloadLength(ImageFrameType type,
                                                   uint64_t payloadBytes,
                                                   const ImageLimits &limits) {
  auto bounds = payloadBounds(type, limits);
  if (!bounds) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::UnknownFrameType,
                     0, "frame type is not an image protocol client frame");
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

bool clientFrameType(uint16_t raw, ImageFrameType &type) {
  switch (static_cast<ImageFrameType>(raw)) {
  case ImageFrameType::ImageRequest:
  case ImageFrameType::Cancel:
    type = static_cast<ImageFrameType>(raw);
    return true;
  default:
    return false;
  }
}

uint16_t loadU16(const uint8_t *bytes) {
  return static_cast<uint16_t>(bytes[0]) |
         (static_cast<uint16_t>(bytes[1]) << 8);
}

uint32_t loadU32(const uint8_t *bytes) {
  return static_cast<uint32_t>(bytes[0]) |
         (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) |
         (static_cast<uint32_t>(bytes[3]) << 24);
}

uint64_t loadU64(const uint8_t *bytes) {
  uint64_t result = 0;
  for (uint32_t index = 0; index < 8; ++index) {
    result |= static_cast<uint64_t>(bytes[index]) << (index * 8);
  }
  return result;
}

// The video codec's byte writer and reader (VideoProtocol.cpp), which it
// keeps to itself.
class Writer {
public:
  explicit Writer(size_t reserveBytes) { bytes_.reserve(reserveBytes); }

  void u8(uint8_t value) { bytes_.push_back(value); }

  void u16(uint16_t value) {
    for (uint32_t index = 0; index < 2; ++index) {
      u8(static_cast<uint8_t>(value >> (index * 8)));
    }
  }

  void u32(uint32_t value) {
    for (uint32_t index = 0; index < 4; ++index) {
      u8(static_cast<uint8_t>(value >> (index * 8)));
    }
  }

  void u64(uint64_t value) {
    for (uint32_t index = 0; index < 8; ++index) {
      u8(static_cast<uint8_t>(value >> (index * 8)));
    }
  }

  void raw(std::span<const uint8_t> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }

  [[nodiscard]] std::vector<uint8_t> take() { return std::move(bytes_); }

private:
  std::vector<uint8_t> bytes_;
};

// A frame's header, in a buffer sized for the payload the caller writes next.
Writer frameWriter(ImageFrameType type, uint64_t payloadBytes) {
  Writer writer(protocol::kFrameHeaderBytes + payloadBytes);
  writer.raw(kVideoMagic);
  writer.u16(kVideoProtocolVersion);
  writer.u16(static_cast<uint16_t>(type));
  writer.u64(payloadBytes);
  return writer;
}

class Reader {
public:
  explicit Reader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  bool u8(uint8_t &value) {
    if (remaining() < 1)
      return false;
    value = bytes_[offset_++];
    return true;
  }

  bool u32(uint32_t &value) {
    if (remaining() < 4)
      return false;
    value = loadU32(bytes_.data() + offset_);
    offset_ += 4;
    return true;
  }

  bool u64(uint64_t &value) {
    if (remaining() < 8)
      return false;
    value = loadU64(bytes_.data() + offset_);
    offset_ += 8;
    return true;
  }

  bool skip(uint64_t count) {
    if (count > remaining())
      return false;
    offset_ += static_cast<size_t>(count);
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
  [[nodiscard]] size_t offset() const { return offset_; }

private:
  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

template <typename Enum>
bool validEnum(uint8_t raw, std::initializer_list<Enum> values) {
  return std::any_of(values.begin(), values.end(), [raw](Enum candidate) {
    return raw == static_cast<uint8_t>(candidate);
  });
}

// The bytes of an RGB image, height x width x 3; zero when they overflow.
uint64_t rgbBytes(uint32_t width, uint32_t height) {
  uint64_t pixels = 0, bytes = 0;
  if (!checkedMultiply(width, height, pixels) ||
      !checkedMultiply(pixels, 3, bytes))
    return 0;
  return bytes;
}

// The video stream's limits that carry the engine protocol's: the codec the
// shared frames go through.
VideoLimits videoLimitsOf(const ImageLimits &limits) {
  VideoLimits video;
  video.shared = limits.shared;
  return video;
}

std::optional<ProtocolIssue> validateImageRequest(const ImageRequestFrame &request,
                                                  const ImageLimits &limits) {
  if (!request.requestId)
    return requestIssue(IssueCode::InvalidRequestId, 0,
                        "image request id must be non-zero");
  if (!validDitName(request.dit) || request.flags)
    return requestIssue(IssueCode::InvalidEnumValue, request.requestId,
                        "image DiT name or flags are not defined");
  if (!request.width || !request.height)
    return requestIssue(IssueCode::InvalidCount, request.requestId,
                        "an image request needs a width and a height");
  if (request.promptTokens.empty() ||
      request.promptTokens.size() > limits.shared.maxPromptTokens)
    return requestIssue(IssueCode::LimitExceeded, request.requestId,
                        "an image prompt holds 1 token or more, within the prompt limit");
  return std::nullopt;
}

std::optional<ProtocolIssue> validateImageReady(const ImageReadyEvent &event,
                                               const ImageLimits &limits) {
  if (!event.maxConcurrentRequests || !event.maxPromptTokens ||
      !event.maxCanvasSide || !event.maxCanvasPixels)
    return invalidEvent(IssueCode::InvalidCount, 0,
                        "image ready capacities must be non-zero");
  if (event.maxReferences > kMaxImageReferences)
    return invalidEvent(IssueCode::LimitExceeded, 0,
                        "image ready references are at most 16");
  // The largest canvas's ImageOutput must fit one frame.
  uint64_t outputBytes = 0;
  if (!checkedMultiply(event.maxCanvasPixels, 3, outputBytes) ||
      limits.shared.maxFramePayloadBytes < kImageOutputFixedBytes ||
      outputBytes > limits.shared.maxFramePayloadBytes - kImageOutputFixedBytes)
    return invalidEvent(IssueCode::LimitExceeded, 0,
                        "image ready canvas pixels must fit an image output frame");
  return std::nullopt;
}

std::optional<ProtocolIssue> validateImageProgress(const VideoProgressEvent &event) {
  if (!validEnum(static_cast<uint8_t>(event.phase),
                 {VideoPhase::Encode, VideoPhase::Prepare, VideoPhase::Denoise,
                  VideoPhase::Decode}))
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "image phase is not defined");
  return std::nullopt;
}

std::optional<ProtocolIssue> validateImageOutput(const ImageOutputEvent &event,
                                                 const ImageLimits &limits) {
  if (!event.requestId)
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "image output request id must be non-zero");
  if (!validEnum(static_cast<uint8_t>(event.format), {ImageOutputFormat::Rgb8}))
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "image output format is not defined");
  const uint64_t bytes = rgbBytes(event.width, event.height);
  if (!bytes || event.pixels.size() != bytes ||
      limits.shared.maxFramePayloadBytes < kImageOutputFixedBytes ||
      bytes > limits.shared.maxFramePayloadBytes - kImageOutputFixedBytes)
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "image output must hold height x width x 3 bytes within the frame limit");
  return std::nullopt;
}

using EncodedEvent = ProtocolResult<std::vector<uint8_t>>;

EncodedEvent encodeImageReady(const ImageReadyEvent &event,
                              const ImageLimits &limits) {
  if (auto issue = validateImageReady(event, limits))
    return failure<std::vector<uint8_t>>(std::move(*issue));
  Writer writer = frameWriter(ImageFrameType::ImageReady, kImageReadyFixedBytes);
  writer.u32(event.maxConcurrentRequests);
  writer.u32(event.maxPromptTokens);
  writer.u32(event.maxCanvasSide);
  writer.u32(event.maxReferences);
  writer.u64(event.maxCanvasPixels);
  return success(writer.take());
}

EncodedEvent encodeImageOutput(const ImageOutputEvent &event,
                               const ImageLimits &limits) {
  if (auto issue = validateImageOutput(event, limits))
    return failure<std::vector<uint8_t>>(std::move(*issue));
  Writer writer = frameWriter(ImageFrameType::ImageOutput,
                              kImageOutputFixedBytes + event.pixels.size());
  writer.u64(event.requestId);
  writer.u32(event.width);
  writer.u32(event.height);
  writer.u64(event.wallMicros);
  writer.u8(static_cast<uint8_t>(event.format));
  writer.raw(event.pixels);
  return success(writer.take());
}

ProtocolResult<ImageClientMessage> decodeImageRequest(const ImageFrame &frame,
                                                      const ImageLimits &limits) {
  Reader reader(frame.payload);
  ImageRequestFrame request;
  uint8_t nameBytes = 0;
  uint32_t promptCount = 0, referenceCount = 0;
  if (!reader.u64(request.requestId) || !reader.u8(nameBytes) ||
      !reader.u8(request.flags) || !reader.u32(request.width) ||
      !reader.u32(request.height) || !reader.u32(request.steps) ||
      !reader.u64(request.seed) || !reader.u32(promptCount) ||
      !reader.u32(referenceCount)) {
    return failure<ImageClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "image request fixed payload is truncated"));
  }
  if (request.flags) {
    return failure<ImageClientMessage>(
        requestIssue(IssueCode::InvalidEnumValue, request.requestId,
                     "image request flags are not defined"));
  }
  // The engine announces maxReferences 0.
  if (referenceCount) {
    return failure<ImageClientMessage>(
        requestIssue(IssueCode::LimitExceeded, request.requestId,
                     "the image engine takes no references"));
  }
  auto mismatch = [&] {
    return failure<ImageClientMessage>(requestIssue(
        IssueCode::InvalidPayloadLength, request.requestId,
        "image DiT name or prompt count do not match the payload"));
  };
  const size_t nameAt = reader.offset();
  if (!reader.skip(nameBytes))
    return mismatch();
  request.dit.assign(
      reinterpret_cast<const char *>(frame.payload.data()) + nameAt, nameBytes);
  if (!reader.words(promptCount, request.promptTokens) || reader.remaining())
    return mismatch();
  if (auto issue = validateImageRequest(request, limits)) {
    return failure<ImageClientMessage>(std::move(*issue));
  }
  return success(ImageClientMessage{std::move(request)});
}

// The engine protocol's Cancel, decoded by its codec.
ProtocolResult<ImageClientMessage> decodeCancel(ImageFrame &&frame,
                                                const ImageLimits &limits) {
  auto decoded = protocol::decodeFrame(
      protocol::Frame{protocol::FrameType::Cancel, std::move(frame.payload)},
      limits.shared);
  if (!decoded)
    return failure<ImageClientMessage>(std::move(*decoded.issue));
  return success(
      ImageClientMessage{std::get<protocol::CancelFrame>(*decoded.value)});
}

} // namespace

ProtocolResult<ImageClientMessage> decodeImageFrame(ImageFrame &&frame,
                                                    const ImageLimits &limits) {
  if (auto issue =
          validatePayloadLength(frame.type, frame.payload.size(), limits)) {
    return failure<ImageClientMessage>(std::move(*issue));
  }
  try {
    switch (frame.type) {
    case ImageFrameType::ImageRequest:
      return decodeImageRequest(frame, limits);
    case ImageFrameType::Cancel:
      return decodeCancel(std::move(frame), limits);
    default:
      break;
    }
  } catch (const std::bad_alloc &) {
    return failure<ImageClientMessage>(
        makeIssue(FailureClass::EngineUnhealthy, IssueCode::AllocationFailure,
                  0, "allocation failed while decoding protocol message"));
  } catch (const std::length_error &) {
    return failure<ImageClientMessage>(makeIssue(
        FailureClass::EngineUnhealthy, IssueCode::AllocationFailure, 0,
        "container length failed while decoding protocol message"));
  }
  return failure<ImageClientMessage>(
      makeIssue(FailureClass::ProtocolFatal, IssueCode::UnknownFrameType, 0,
                "frame type is not an image protocol client frame"));
}

ProtocolResult<std::vector<uint8_t>>
serializeImageEvent(const ImageEvent &event, const ImageLimits &limits) {
  try {
    return std::visit(
        [&](const auto &value) -> EncodedEvent {
          using T = std::decay_t<decltype(value)>;
          if constexpr (std::is_same_v<T, ImageReadyEvent>) {
            return encodeImageReady(value, limits);
          } else if constexpr (std::is_same_v<T, ImageOutputEvent>) {
            return encodeImageOutput(value, limits);
          } else if constexpr (std::is_same_v<T, VideoProgressEvent>) {
            if (auto issue = validateImageProgress(value))
              return failure<std::vector<uint8_t>>(std::move(*issue));
            return serializeVideoEvent(VideoEvent{value}, videoLimitsOf(limits));
          } else {
            // Error and StartFailed, under the video stream's header.
            return serializeVideoEvent(VideoEvent{value}, videoLimitsOf(limits));
          }
        },
        event);
  } catch (const std::bad_alloc &) {
    return failure<std::vector<uint8_t>>(
        makeIssue(FailureClass::EngineUnhealthy, IssueCode::AllocationFailure,
                  0, "allocation failed while serializing protocol frame"));
  } catch (const std::length_error &) {
    return failure<std::vector<uint8_t>>(makeIssue(
        FailureClass::EngineUnhealthy, IssueCode::AllocationFailure, 0,
        "container length failed while serializing protocol frame"));
  }
}

std::optional<ProtocolIssue> checkImageRequest(const ImageRequestFrame &request,
                                               const ImageReadyEvent &announced,
                                               uint32_t ditSteps) {
  if (request.width % kImageCanvasStep || request.height % kImageCanvasStep)
    return requestIssue(IssueCode::InvalidCount, request.requestId,
                        "an image canvas's width and height are multiples of 32");
  uint64_t pixels = 0;
  if (request.width > announced.maxCanvasSide ||
      request.height > announced.maxCanvasSide ||
      !checkedMultiply(request.width, request.height, pixels) ||
      pixels > announced.maxCanvasPixels)
    return requestIssue(IssueCode::LimitExceeded, request.requestId,
                        "the image canvas is beyond the engine's side or area bound");
  if (request.steps && request.steps != ditSteps)
    return requestIssue(IssueCode::InvalidCount, request.requestId,
                        "an image request takes the DiT's steps (0 or " +
                            std::to_string(ditSteps) + ")");
  if (request.promptTokens.size() > announced.maxPromptTokens)
    return requestIssue(IssueCode::LimitExceeded, request.requestId,
                        "the image prompt is beyond the engine's token bound");
  return std::nullopt;
}

ImageFrameParser::ImageFrameParser(ImageLimits limits) : limits_(limits) {}

std::optional<ProtocolIssue> ImageFrameParser::parseHeader() {
  if (!std::equal(kVideoMagic.begin(), kVideoMagic.end(), header_.begin())) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::BadMagic, 0,
                     "frame magic is not SPLV");
  }
  uint16_t version = loadU16(header_.data() + 4);
  if (version != kVideoProtocolVersion) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::UnsupportedVersion,
                     0, "unsupported image protocol version");
  }
  uint16_t rawType = loadU16(header_.data() + 6);
  if (!clientFrameType(rawType, currentType_)) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::UnknownFrameType,
                     0, "frame type is not an image protocol client frame");
  }
  expectedPayloadBytes_ = loadU64(header_.data() + 8);
  if (auto issue =
          validatePayloadLength(currentType_, expectedPayloadBytes_, limits_)) {
    return issue;
  }
  payload_.clear();
  readingPayload_ = true;
  return std::nullopt;
}

ImageParseStep ImageFrameParser::fail(size_t consumed, ProtocolIssue issue) {
  terminalIssue_ = std::move(issue);
  return {consumed, std::nullopt, terminalIssue_};
}

void ImageFrameParser::resetCurrentFrame() {
  header_.fill(0);
  headerBytes_ = 0;
  readingPayload_ = false;
  expectedPayloadBytes_ = 0;
  payload_.clear();
}

ImageParseStep ImageFrameParser::consume(std::span<const uint8_t> bytes) {
  if (terminalIssue_)
    throw std::logic_error("image frame parser used after it failed");

  size_t consumed = 0;
  while (consumed < bytes.size()) {
    if (!readingPayload_) {
      size_t count = std::min(protocol::kFrameHeaderBytes - headerBytes_,
                              bytes.size() - consumed);
      std::memcpy(header_.data() + headerBytes_, bytes.data() + consumed,
                  count);
      headerBytes_ += count;
      consumed += count;
      if (headerBytes_ < protocol::kFrameHeaderBytes) {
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
      // The validated frame length is known. Reserve it once to avoid
      // geometric growth copies; each received byte is copied in once.
      if (payload_.capacity() < expectedPayloadBytes_)
        payload_.reserve(static_cast<size_t>(expectedPayloadBytes_));
      const auto received = bytes.subspan(consumed, count);
      payload_.insert(payload_.end(), received.begin(), received.end());
    } catch (const std::bad_alloc &) {
      return fail(consumed,
                  makeIssue(FailureClass::EngineUnhealthy,
                            IssueCode::AllocationFailure, 0,
                            "allocation failed while receiving frame payload"));
    } catch (const std::length_error &) {
      return fail(consumed,
                  makeIssue(FailureClass::EngineUnhealthy,
                            IssueCode::AllocationFailure, 0,
                            "frame payload length is not allocatable"));
    }
    consumed += count;
    if (payload_.size() == expectedPayloadBytes_) {
      ImageFrame frame{currentType_, std::move(payload_)};
      resetCurrentFrame();
      return {consumed, std::move(frame), std::nullopt};
    }
  }
  return {consumed, std::nullopt, std::nullopt};
}

std::optional<ProtocolIssue> ImageFrameParser::finish() {
  if (terminalIssue_)
    throw std::logic_error("image frame parser used after it failed");
  if (!headerBytes_ && !readingPayload_)
    return std::nullopt;

  std::ostringstream message;
  if (!readingPayload_) {
    message << "stream ended after " << headerBytes_ << " of "
            << protocol::kFrameHeaderBytes << " frame-header bytes";
  } else {
    message << "stream ended after " << payload_.size() << " of "
            << expectedPayloadBytes_ << ' ' << frameTypeName(currentType_)
            << " payload bytes";
  }
  terminalIssue_ = makeIssue(FailureClass::ProtocolFatal,
                             IssueCode::TruncatedFrame, 0, message.str());
  return terminalIssue_;
}

} // namespace splash::video::wire
