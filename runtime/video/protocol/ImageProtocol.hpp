#pragma once

#include "engine/Protocol.hpp"
#include "video/protocol/VideoProtocol.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

// The image engine's stream on its stdin and stdout: the video stream's
// header (magic "SPLV", version 1) with frame types of its own, so a video
// engine refuses an image frame at its header (UnknownFrameType) and the
// image engine a video frame. VideoProgress, Cancel, Error and StartFailed
// keep their ids and payloads, through the video codec. The image engine
// decodes client frames and encodes events; the server's image codec does the
// reverse. dev/tests/engine/image_protocol_golden.txt pins the bytes both
// sides agree on.
namespace splash::video::wire {

// Every integer is little-endian on the wire.
enum class ImageFrameType : uint16_t {
  Cancel = 0x0002,
  ImageRequest = 0x0008,

  Error = 0x0105,
  StartFailed = 0x0109,
  VideoProgress = 0x010B,
  ImageReady = 0x010E,
  ImageOutput = 0x010F,
};
static_assert(static_cast<uint16_t>(ImageFrameType::Cancel) ==
              static_cast<uint16_t>(VideoFrameType::Cancel));
static_assert(static_cast<uint16_t>(ImageFrameType::Error) ==
              static_cast<uint16_t>(VideoFrameType::Error));
static_assert(static_cast<uint16_t>(ImageFrameType::StartFailed) ==
              static_cast<uint16_t>(VideoFrameType::StartFailed));
static_assert(static_cast<uint16_t>(ImageFrameType::VideoProgress) ==
              static_cast<uint16_t>(VideoFrameType::VideoProgress));

struct ImageLimits {
  // The engine protocol's, valid as protocol::validateLimits checks them:
  // an ImageRequest's prompt tokens and frame, an ImageOutput's frame, and
  // Cancel's, Error's and StartFailed's own.
  protocol::ProtocolLimits shared;
};

// The payloads, in wire order; counts precede what they count, and the
// variable parts come last:
//   ImageRequest   u64 requestId, u8 DiT name bytes, u8 flags (0), u32
//                  width, u32 height (the canvas), u32 steps (0: the DiT's),
//                  u64 seed, u32 prompt token count, u32 reference count
//                  (0: the engine takes no references), the DiT name
//                  (validDitName), the prompt tokens
//   Cancel         the engine protocol's
//   ImageReady     u32 maxConcurrentRequests, u32 maxPromptTokens, u32
//                  maxCanvasSide, u32 maxReferences, u64 maxCanvasPixels
//   VideoProgress  the video stream's
//   ImageOutput    u64 requestId, u32 width, u32 height, u64 wallMicros, u8
//                  format (ImageOutputFormat), the pixels (height x width x 3
//                  bytes)
//   Error          the engine protocol's
//   StartFailed    the engine protocol's

// The references an ImageReady may announce at most (the official
// pipeline's 16).
inline constexpr uint32_t kMaxImageReferences = 16;

// One image of a prompt of the text encoder's token ids, on a canvas the
// server chose (width and height multiples of 32). Answered by VideoProgress
// events, then the image's ImageOutput, or an Error. It names the DiT it runs
// on, as a video request does (validDitName).
struct ImageRequestFrame {
  uint64_t requestId = 0;
  std::string dit;
  // No flag is defined: 0.
  uint8_t flags = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  // Denoising steps: 0 for the DiT's.
  uint32_t steps = 0;
  uint64_t seed = 0;
  std::vector<uint32_t> promptTokens;

  bool operator==(const ImageRequestFrame &) const = default;
};

// Sent once the engine can take requests, in place of the language model
// engine's Ready; a start that fails sends StartFailed instead.
struct ImageReadyEvent {
  uint32_t maxConcurrentRequests = 0;
  // A presentation's tokens at most, its vision blocks' included.
  uint32_t maxPromptTokens = 0;
  // The canvas the engine renders: each side and the area at most these.
  uint32_t maxCanvasSide = 0;
  // References per request; 0 while the engine edits none.
  uint32_t maxReferences = 0;
  uint64_t maxCanvasPixels = 0;

  bool operator==(const ImageReadyEvent &) const = default;
};

enum class ImageOutputFormat : uint8_t { Rgb8 = 0 };

// The image of a request, on its canvas, which ends the request.
struct ImageOutputEvent {
  uint64_t requestId = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  // From the request's arrival.
  uint64_t wallMicros = 0;
  ImageOutputFormat format = ImageOutputFormat::Rgb8;
  // uint8 RGB [height][width][3].
  std::vector<uint8_t> pixels;

  bool operator==(const ImageOutputEvent &) const = default;
};

using ImageClientMessage = std::variant<ImageRequestFrame, protocol::CancelFrame>;
// Progress is the video stream's event, in the phases an image has: Encode,
// Prepare, Denoise and Decode.
using ImageEvent =
    std::variant<ImageReadyEvent, VideoProgressEvent, ImageOutputEvent,
                 protocol::ErrorEvent, protocol::StartFailedEvent>;

struct ImageFrame {
  ImageFrameType type = ImageFrameType::ImageRequest;
  std::vector<uint8_t> payload;

  bool operator==(const ImageFrame &) const = default;
};

// A client frame's issues are the engine protocol's: a request's error
// rejects that request, any other closes the stream.
[[nodiscard]] protocol::ProtocolResult<ImageClientMessage>
decodeImageFrame(ImageFrame &&frame, const ImageLimits &limits);
// The whole frame, header included. An event that breaks its rules is the
// engine's defect: the issue is EngineUnhealthy.
[[nodiscard]] protocol::ProtocolResult<std::vector<uint8_t>>
serializeImageEvent(const ImageEvent &event, const ImageLimits &limits);

// A decoded request against what the engine announced: a canvas of
// multiples of 32 within the side and area bounds, 0 or `ditSteps` steps,
// the prompt within its bound. The issue rejects the request
// (RequestError).
[[nodiscard]] std::optional<protocol::ProtocolIssue>
checkImageRequest(const ImageRequestFrame &request, const ImageReadyEvent &announced,
                  uint32_t ditSteps);

struct ImageParseStep {
  size_t consumedBytes = 0;
  std::optional<ImageFrame> frame;
  std::optional<protocol::ProtocolIssue> issue;
};

// Incremental one-frame-at-a-time parser of client frames, as
// VideoFrameParser is: consume() stops at each complete frame, an event type
// or a video request is an unknown frame type, a frame of the engine protocol
// has bad magic, and finish() at EOF turns a partial frame into a
// protocol-fatal truncation.
class ImageFrameParser {
public:
  explicit ImageFrameParser(ImageLimits limits);

  [[nodiscard]] ImageParseStep consume(std::span<const uint8_t> bytes);
  [[nodiscard]] std::optional<protocol::ProtocolIssue> finish();

private:
  [[nodiscard]] std::optional<protocol::ProtocolIssue> parseHeader();
  [[nodiscard]] ImageParseStep fail(size_t consumed, protocol::ProtocolIssue issue);
  void resetCurrentFrame();

  ImageLimits limits_;
  std::array<uint8_t, protocol::kFrameHeaderBytes> header_{};
  size_t headerBytes_ = 0;
  bool readingPayload_ = false;
  ImageFrameType currentType_ = ImageFrameType::ImageRequest;
  uint64_t expectedPayloadBytes_ = 0;
  std::vector<uint8_t> payload_;
  std::optional<protocol::ProtocolIssue> terminalIssue_;
};

} // namespace splash::video::wire
