#include "Wire.hpp"

#include <algorithm>
#include <initializer_list>
#include <sstream>

namespace splash::protocol {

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

// A frame's header, in a buffer sized for the payload the caller writes next.
Writer frameWriter(FrameType type, uint64_t payloadBytes) {
  Writer writer(kFrameHeaderBytes + payloadBytes);
  writer.raw(kMagic);
  writer.u16(kProtocolVersion);
  writer.u16(static_cast<uint16_t>(type));
  writer.u64(payloadBytes);
  return writer;
}

bool validUtf8(std::string_view text) {
  for (size_t i = 0; i < text.size();) {
    const auto c = static_cast<uint8_t>(text[i++]);
    if (c < 0x80) continue;
    unsigned n = c >= 0xC2 && c <= 0xDF ? 1 :
                 c >= 0xE0 && c <= 0xEF ? 2 :
                 c >= 0xF0 && c <= 0xF4 ? 3 : 0;
    if (!n || i + n > text.size()) return false;
    const auto first = static_cast<uint8_t>(text[i]);
    if ((c == 0xE0 && first < 0xA0) || (c == 0xED && first >= 0xA0) ||
        (c == 0xF0 && first < 0x90) || (c == 0xF4 && first >= 0x90))
      return false;
    while (n--) if ((static_cast<uint8_t>(text[i++]) & 0xC0) != 0x80) return false;
  }
  return true;
}

namespace {
template <typename Enum>
bool validEnum(uint8_t raw, std::initializer_list<Enum> values) {
  return std::any_of(values.begin(), values.end(), [raw](Enum candidate) {
    return raw == static_cast<uint8_t>(candidate);
  });
}

} // namespace

ProtocolResult<AdapterCommandFrame> decodeAdapterCommand(const Frame &frame) {
  Reader reader(frame.payload);
  AdapterCommandFrame command;
  uint8_t operation = 0;
  uint32_t nameBytes = 0, pathBytes = 0;
  auto invalid = [](IssueCode code, const char *message) {
    return ProtocolResult<AdapterCommandFrame>{std::nullopt, ProtocolIssue{FailureClass::ProtocolFatal, code, 0, message}};
  };
  if (!reader.u64(command.correlationId) || !reader.u8(operation) ||
      !reader.u32(nameBytes) || !reader.u32(pathBytes) || !reader.u64(command.lease) ||
      !reader.u64(command.expiryUnixMicros) || !reader.u64(command.deadlineUnixMicros))
    return invalid(IssueCode::InvalidPayloadLength, "adapter command is truncated");
  if (!validEnum(operation, {AdapterCommandKind::List, AdapterCommandKind::Register,
                             AdapterCommandKind::Unload, AdapterCommandKind::Pin,
                             AdapterCommandKind::Release, AdapterCommandKind::Commit, AdapterCommandKind::Abort}))
    return invalid(IssueCode::InvalidEnumValue, "invalid adapter operation");
  if (nameBytes > kMaxAdapterNameBytes || pathBytes > kMaxAdapterPathBytes)
    return invalid(IssueCode::LimitExceeded, "adapter command string exceeds its limit");
  if (reader.remaining() != uint64_t{nameBytes} + pathBytes ||
      !reader.text(nameBytes, command.name) || !reader.text(pathBytes, command.path))
    return invalid(IssueCode::InvalidPayloadLength, "adapter command lengths do not match");
  command.operation = static_cast<AdapterCommandKind>(operation);
  if (!validUtf8(command.name) || !validUtf8(command.path) ||
      (command.operation == AdapterCommandKind::List ? command.deadlineUnixMicros != 0 : command.deadlineUnixMicros == 0) ||
      (command.operation == AdapterCommandKind::List && (nameBytes || pathBytes || command.lease || command.expiryUnixMicros)) ||
      (command.operation == AdapterCommandKind::Unload && (!nameBytes || pathBytes || command.lease || command.expiryUnixMicros)) ||
      (command.operation == AdapterCommandKind::Register && (!nameBytes || !pathBytes || command.expiryUnixMicros)) ||
      (command.operation == AdapterCommandKind::Pin && (pathBytes || !command.lease || !command.expiryUnixMicros)) ||
      ((command.operation == AdapterCommandKind::Release || command.operation == AdapterCommandKind::Commit ||
        command.operation == AdapterCommandKind::Abort) && (nameBytes || pathBytes || !command.lease || command.expiryUnixMicros)))
    return invalid(IssueCode::InvalidCount, "invalid adapter command strings");
  return {std::move(command), std::nullopt};
}

std::string_view frameTypeName(FrameType type) {
  switch (type) {
  case FrameType::Request:
    return "request";
  case FrameType::AdapterCommand:
    return "adapter_command";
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

} // namespace splash::protocol
