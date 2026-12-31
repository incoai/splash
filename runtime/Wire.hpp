#pragma once

#include "Checked.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::protocol {

inline constexpr uint16_t kProtocolVersion = 22;
inline constexpr uint32_t kMaxAdapterNameBytes = 128;
inline constexpr uint32_t kMaxAdapterPathBytes = 4096;
// A frame is its header, the magic "SPLH", the u16 protocol version, the
// u16 FrameType and the u64 payload length, then the payload.
inline constexpr size_t kFrameHeaderBytes = 16;

// Every integer, including binary prompt/token words, is little-endian on the
// wire.
enum class FrameType : uint16_t {
  Request = 0x0001,
  Cancel = 0x0002,
  MaskResponse = 0x0003,
  StatusRequest = 0x0004,
  ReleaseRequest = 0x0005,
  Stop = 0x0006,
  GpuShare = 0x0007,
  ImagePixels = 0x0008,
  AdapterCommand = 0x0009,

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

// Request errors reject one request while preserving the stream.  An
// engine-unhealthy error asks the supervisor to replace the engine.  A
// protocol-fatal error means framing is no longer trusted, or a client frame
// failed without naming its request, so the stream must close.
enum class FailureClass : uint8_t {
  RequestError = 1,
  EngineUnhealthy = 2,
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

// AdapterCommand: u64 correlationId, u8 operation, u32 name bytes,
// u32 path bytes, u64 lease, u64 lease expiry Unix micros, u64 command
// deadline Unix micros, then UTF-8 name and path. List has no deadline;
// every mutation expires before publication at its command deadline.
// Register with a nonzero lease requests validation of any added tokens.
// Such a reply awaits Commit or Abort with the same ID before its deadline.
enum class AdapterCommandKind : uint8_t {
  List = 0, Register = 1, Unload = 2, Pin = 3, Release = 4, Commit = 5, Abort = 6
};
struct AdapterCommandFrame {
  uint64_t correlationId = 0;
  AdapterCommandKind operation = AdapterCommandKind::List;
  std::string name;
  std::string path;
  uint64_t lease = 0;
  uint64_t expiryUnixMicros = 0;
  uint64_t deadlineUnixMicros = 0;
  bool operator==(const AdapterCommandFrame &) const = default;
};

struct Frame {
  FrameType type = FrameType::Request;
  std::vector<uint8_t> payload;

  bool operator==(const Frame &) const = default;
};

inline constexpr uint64_t kAdapterCommandFixedBytes = 41;
inline constexpr std::array<uint8_t, 4> kMagic{'S', 'P', 'L', 'H'};

[[nodiscard]] std::string_view frameTypeName(FrameType type);
[[nodiscard]] std::string_view failureClassName(FailureClass failureClass);
[[nodiscard]] bool validUtf8(std::string_view text);
[[nodiscard]] uint16_t loadU16(const uint8_t *bytes);
[[nodiscard]] uint32_t loadU32(const uint8_t *bytes);
[[nodiscard]] uint64_t loadU64(const uint8_t *bytes);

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
  std::vector<uint8_t> bytes_;
};

[[nodiscard]] Writer frameWriter(FrameType type, uint64_t payloadBytes);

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

  bool f32(float &value) {
    uint32_t bits = 0;
    if (!u32(bits))
      return false;
    value = std::bit_cast<float>(bits);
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

  bool text(uint32_t count, std::string &value) {
    if (count > remaining()) return false;
    if (count == 0) { value.clear(); return true; }
    value.assign(reinterpret_cast<const char *>(bytes_.data() + offset_), count);
    offset_ += count;
    return true;
  }

  [[nodiscard]] size_t remaining() const { return bytes_.size() - offset_; }

private:
  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

[[nodiscard]] ProtocolResult<AdapterCommandFrame> decodeAdapterCommand(const Frame &frame);

} // namespace splash::protocol
