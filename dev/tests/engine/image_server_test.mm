// The image engine's serve loop (video/image/ImageServer.mm) on a fake client, without a GPU or weights: the loop
// runs stub stages (FakeStages) on pipes, and the test speaks the image stream to it as the server does. It checks
// ImageReady first; a request's events in order (Encode, Prepare, Denoise of 6 steps, Decode, each announced at step 0
// and at its last step, then ImageOutput of the canvas); the refusals at admission (a canvas not of multiples of 32,
// references while the engine announces none, an unknown DiT, steps other than the DiT's, undefined flags); the error
// codes of the stages' failures (invalid_image_request, a refusal's own code, image_engine_failed); one request at a
// time (engine_busy, retryable) and a Cancel that stops the running request (cancelled), after which the engine
// serves again; an engine idle once a request's answer is on the stream, so the next request, sent as soon as the
// answer arrives, runs; a clean end of input (EX_OK); and protocol-fatal frames (bad magic, a video request's type),
// which end the stream (EX_PROTOCOL).
#include "engine/Protocol.hpp"
#include "video/image/ImageRuntime.hpp"
#include "video/protocol/ImageProtocol.hpp"
#include "video/protocol/VideoProtocol.hpp"

#include <poll.h>
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace splash::video;
using namespace splash::video::image;
namespace protocol = splash::protocol;
using wire::VideoPhase;

int failures = 0;

void check(bool condition, std::string_view what, int line) {
  if (condition) return;
  ++failures;
  std::cerr << "FAIL image_server_test.mm:" << line << ": " << what << '\n';
}
#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

constexpr uint64_t kSeedInvalid = 1001, kSeedRefused = 1002, kSeedFailed = 1003, kSeedHold = 1004;
constexpr uint32_t kSteps = 6;
const std::string kDit = "image-int8-6";

// Stages that answer by the request's seed, without a GPU.
class FakeStages final : public ImageStages {
public:
  [[nodiscard]] wire::ImageReadyEvent ready() const override { return {1, 32768, 8192, 0, 20000000}; }
  // Called by the engine's reader as it admits a request.
  [[nodiscard]] std::optional<uint32_t> ditSteps(std::string_view dit) const override {
    admissions.fetch_add(1);
    return dit == kDit ? std::optional<uint32_t>(kSteps) : std::nullopt;
  }
  [[nodiscard]] std::vector<uint8_t> generate(const wire::ImageRequestFrame &request, ImageEvents &events) override {
    events.start(VideoPhase::Encode, 1);
    if (request.seed == kSeedInvalid) throw std::invalid_argument("the fake refuses this canvas");
    if (request.seed == kSeedFailed) throw std::runtime_error("the fake VAE failed");
    events.complete();
    events.start(VideoPhase::Prepare, 1);
    if (request.seed == kSeedRefused) throw ImageRefused("image_memory_exceeded", "the fake image does not fit");
    events.complete();
    events.start(VideoPhase::Denoise, kSteps);
    if (request.seed == kSeedHold) {
      holding.store(true);
      for (int waited = 0; !events.cancelled(); ++waited) {
        if (waited > 10000) throw std::runtime_error("the held request saw no Cancel");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      throw ImageCancelled{};
    }
    for (uint32_t step = 0; step < kSteps; ++step) {
      events.progress(step + 1);
      if (events.cancelled()) throw ImageCancelled{};
    }
    events.complete();
    events.start(VideoPhase::Decode, 1);
    std::vector<uint8_t> rgb(size_t(request.width) * request.height * 3, static_cast<uint8_t>(request.seed));
    events.complete();
    return rgb;
  }

  std::atomic<bool> holding{false};
  mutable std::atomic<int> admissions{0};
};

// The server's side of the stream: client frames.
class Writer {
public:
  void u8(uint8_t value) { bytes_.push_back(value); }
  void u16(uint16_t value) {
    for (uint32_t shift = 0; shift < 16; shift += 8) u8(static_cast<uint8_t>(value >> shift));
  }
  void u32(uint32_t value) {
    for (uint32_t shift = 0; shift < 32; shift += 8) u8(static_cast<uint8_t>(value >> shift));
  }
  void u64(uint64_t value) {
    for (uint32_t shift = 0; shift < 64; shift += 8) u8(static_cast<uint8_t>(value >> shift));
  }
  void raw(std::span<const uint8_t> bytes) { bytes_.insert(bytes_.end(), bytes.begin(), bytes.end()); }
  [[nodiscard]] std::vector<uint8_t> take() { return std::move(bytes_); }

private:
  std::vector<uint8_t> bytes_;
};

std::vector<uint8_t> frame(uint16_t type, const std::vector<uint8_t> &payload,
                           std::span<const uint8_t> magic = wire::kVideoMagic) {
  Writer out;
  out.raw(magic);
  out.u16(wire::kVideoProtocolVersion);
  out.u16(type);
  out.u64(payload.size());
  out.raw(payload);
  return out.take();
}

std::vector<uint8_t> requestFrame(const wire::ImageRequestFrame &request) {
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
  for (uint32_t token : request.promptTokens) out.u32(token);
  return frame(static_cast<uint16_t>(wire::ImageFrameType::ImageRequest), out.take());
}

std::vector<uint8_t> cancelFrame(uint64_t requestId) {
  Writer out;
  out.u64(requestId);
  return frame(static_cast<uint16_t>(wire::ImageFrameType::Cancel), out.take());
}

wire::ImageRequestFrame request(uint64_t id, uint64_t seed, uint32_t width = 64, uint32_t height = 32) {
  wire::ImageRequestFrame r;
  r.requestId = id;
  r.dit = kDit;
  r.width = width;
  r.height = height;
  r.steps = 0;
  r.seed = seed;
  r.promptTokens = {5, 6, 7};
  return r;
}

// An event as the server reads it.
struct Event {
  uint16_t type = 0;
  wire::ImageReadyEvent ready;
  wire::VideoProgressEvent progress;
  wire::ImageOutputEvent output;
  protocol::ErrorEvent error;
};

class Reader {
public:
  explicit Reader(std::span<const uint8_t> bytes) : bytes_(bytes) {}
  uint64_t take(size_t count) {
    if (bytes_.size() - offset_ < count) throw std::runtime_error("the event is truncated");
    uint64_t value = 0;
    for (size_t i = 0; i < count; ++i) value |= static_cast<uint64_t>(bytes_[offset_ + i]) << (i * 8);
    offset_ += count;
    return value;
  }
  std::string text(size_t count) {
    if (bytes_.size() - offset_ < count) throw std::runtime_error("the event is truncated");
    std::string value(reinterpret_cast<const char *>(bytes_.data() + offset_), count);
    offset_ += count;
    return value;
  }
  std::vector<uint8_t> rest() {
    std::vector<uint8_t> value(bytes_.begin() + static_cast<std::ptrdiff_t>(offset_), bytes_.end());
    offset_ = bytes_.size();
    return value;
  }
  [[nodiscard]] bool done() const { return offset_ == bytes_.size(); }

private:
  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

class Client {
public:
  Client() {
    if (::pipe(toEngine_) != 0 || ::pipe(fromEngine_) != 0) throw std::runtime_error("pipe");
  }
  ~Client() {
    for (int fd : {toEngine_[0], toEngine_[1], fromEngine_[0], fromEngine_[1]})
      if (fd >= 0) ::close(fd);
  }
  [[nodiscard]] int engineInput() const { return toEngine_[0]; }
  [[nodiscard]] int engineOutput() const { return fromEngine_[1]; }

  void send(const std::vector<uint8_t> &bytes) {
    for (size_t written = 0; written < bytes.size();) {
      const ssize_t count = ::write(toEngine_[1], bytes.data() + written, bytes.size() - written);
      if (count <= 0) throw std::runtime_error("write to the engine");
      written += static_cast<size_t>(count);
    }
  }
  void endInput() {
    ::close(toEngine_[1]);
    toEngine_[1] = -1;
  }

  // The engine's next event, within 10 s.
  Event next() {
    const std::vector<uint8_t> header = bytes(protocol::kFrameHeaderBytes);
    if (!std::equal(wire::kVideoMagic.begin(), wire::kVideoMagic.end(), header.begin()))
      throw std::runtime_error("an event without the SPLV magic");
    Reader h(header);
    (void)h.take(4);
    if (h.take(2) != wire::kVideoProtocolVersion) throw std::runtime_error("an event of another version");
    Event event;
    event.type = static_cast<uint16_t>(h.take(2));
    const std::vector<uint8_t> payload = bytes(static_cast<size_t>(h.take(8)));
    Reader in(payload);
    switch (static_cast<wire::ImageFrameType>(event.type)) {
    case wire::ImageFrameType::ImageReady:
      event.ready.maxConcurrentRequests = static_cast<uint32_t>(in.take(4));
      event.ready.maxPromptTokens = static_cast<uint32_t>(in.take(4));
      event.ready.maxCanvasSide = static_cast<uint32_t>(in.take(4));
      event.ready.maxReferences = static_cast<uint32_t>(in.take(4));
      event.ready.maxCanvasPixels = in.take(8);
      break;
    case wire::ImageFrameType::VideoProgress:
      event.progress.requestId = in.take(8);
      event.progress.phase = static_cast<VideoPhase>(in.take(1));
      event.progress.step = static_cast<uint32_t>(in.take(4));
      event.progress.steps = static_cast<uint32_t>(in.take(4));
      event.progress.elapsedMicros = in.take(8);
      event.progress.peakFootprintBytes = in.take(8);
      break;
    case wire::ImageFrameType::ImageOutput:
      event.output.requestId = in.take(8);
      event.output.width = static_cast<uint32_t>(in.take(4));
      event.output.height = static_cast<uint32_t>(in.take(4));
      event.output.wallMicros = in.take(8);
      event.output.format = static_cast<wire::ImageOutputFormat>(in.take(1));
      event.output.pixels = in.rest();
      break;
    case wire::ImageFrameType::Error: {
      event.error.failureClass = static_cast<protocol::FailureClass>(in.take(1));
      event.error.retryable = in.take(1) != 0;
      event.error.retryAfterSeconds = static_cast<uint32_t>(in.take(4));
      event.error.requestId = in.take(8);
      event.error.capacity.limit = static_cast<splash::engine::CapacityLimit>(in.take(1));
      event.error.capacity.fitsTokens = static_cast<uint32_t>(in.take(4));
      const auto codeBytes = static_cast<size_t>(in.take(4));
      const auto messageBytes = static_cast<size_t>(in.take(4));
      event.error.code = in.text(codeBytes);
      event.error.message = in.text(messageBytes);
      break;
    }
    default:
      throw std::runtime_error("an event of type " + std::to_string(event.type) + " this test does not read");
    }
    if (!in.done()) throw std::runtime_error("an event with bytes past its fields");
    return event;
  }

  // Whether the engine has written more, within 10 s.
  [[nodiscard]] bool readable() const {
    pollfd p{fromEngine_[0], POLLIN, 0};
    return ::poll(&p, 1, 10000) == 1;
  }

  // Whether the engine wrote nothing more before it closed or within 100 ms.
  [[nodiscard]] bool quiet() const {
    pollfd p{fromEngine_[0], POLLIN, 0};
    return ::poll(&p, 1, 100) == 0;
  }

private:
  std::vector<uint8_t> bytes(size_t count) {
    std::vector<uint8_t> out(count);
    for (size_t got = 0; got < count;) {
      pollfd p{fromEngine_[0], POLLIN, 0};
      if (::poll(&p, 1, 10000) != 1) throw std::runtime_error("no event from the engine within 10 s");
      const ssize_t n = ::read(fromEngine_[0], out.data() + got, count - got);
      if (n <= 0) throw std::runtime_error("the engine's stream ended");
      got += static_cast<size_t>(n);
    }
    return out;
  }

  int toEngine_[2] = {-1, -1};
  int fromEngine_[2] = {-1, -1};
};

std::string codeOf(protocol::IssueCode code) { return std::string(protocol::issueCodeName(code)); }

// A request error of `id` with `code`.
void expectRequestError(Client &client, uint64_t id, const std::string &code, bool retryable = false) {
  const Event e = client.next();
  CHECK(e.type == static_cast<uint16_t>(wire::ImageFrameType::Error));
  CHECK(e.error.failureClass == protocol::FailureClass::RequestError);
  CHECK(e.error.requestId == id);
  CHECK(e.error.retryable == retryable);
  check(e.error.code == code, ("error code " + e.error.code + ", expected " + code).c_str(), __LINE__);
}

void expectProgress(Client &client, uint64_t id, VideoPhase phase, uint32_t step, uint32_t steps) {
  const Event e = client.next();
  CHECK(e.type == static_cast<uint16_t>(wire::ImageFrameType::VideoProgress));
  CHECK(e.progress.requestId == id);
  check(e.progress.phase == phase && e.progress.step == step && e.progress.steps == steps,
        ("progress phase " + std::to_string(int(e.progress.phase)) + " step " + std::to_string(e.progress.step) + "/" +
         std::to_string(e.progress.steps) + ", expected phase " + std::to_string(int(phase)) + " step " +
         std::to_string(step) + "/" + std::to_string(steps))
            .c_str(),
        __LINE__);
}

// A whole request's phases in order.
void expectPhases(Client &client, const wire::ImageRequestFrame &r) {
  expectProgress(client, r.requestId, VideoPhase::Encode, 0, 1);
  expectProgress(client, r.requestId, VideoPhase::Encode, 1, 1);
  expectProgress(client, r.requestId, VideoPhase::Prepare, 0, 1);
  expectProgress(client, r.requestId, VideoPhase::Prepare, 1, 1);
  for (uint32_t step = 0; step <= kSteps; ++step)
    expectProgress(client, r.requestId, VideoPhase::Denoise, step, kSteps);
  expectProgress(client, r.requestId, VideoPhase::Decode, 0, 1);
  expectProgress(client, r.requestId, VideoPhase::Decode, 1, 1);
}

// A request's canvas.
void expectOutput(Client &client, const wire::ImageRequestFrame &r) {
  const Event e = client.next();
  CHECK(e.type == static_cast<uint16_t>(wire::ImageFrameType::ImageOutput));
  CHECK(e.output.requestId == r.requestId);
  CHECK(e.output.width == r.width && e.output.height == r.height);
  CHECK(e.output.format == wire::ImageOutputFormat::Rgb8);
  CHECK(e.output.pixels == std::vector<uint8_t>(size_t(r.width) * r.height * 3, static_cast<uint8_t>(r.seed)));
}

// A whole request: its phases in order, then its canvas.
void expectImage(Client &client, const wire::ImageRequestFrame &r) {
  expectPhases(client, r);
  expectOutput(client, r);
}

void testRequests() {
  FakeStages stages;
  Client client;
  int status = -1;
  std::thread engine([&] { status = serveImageStream(stages, client.engineInput(), client.engineOutput()); });

  const Event ready = client.next();
  CHECK(ready.type == static_cast<uint16_t>(wire::ImageFrameType::ImageReady));
  CHECK(ready.ready == stages.ready());

  const wire::ImageRequestFrame first = request(1, 7);
  client.send(requestFrame(first));
  expectImage(client, first);

  // refusals at admission, before any stage runs
  client.send(requestFrame(request(2, 7, 48, 32)));
  expectRequestError(client, 2, codeOf(protocol::IssueCode::InvalidCount));
  std::vector<uint8_t> edit = requestFrame(request(3, 7));
  edit[protocol::kFrameHeaderBytes + 34] = 1;  // one reference
  client.send(edit);
  expectRequestError(client, 3, codeOf(protocol::IssueCode::LimitExceeded));
  wire::ImageRequestFrame other = request(4, 7);
  other.dit = "image-int8-9";
  client.send(requestFrame(other));
  expectRequestError(client, 4, "invalid_image_request");
  wire::ImageRequestFrame steps = request(5, 7);
  steps.steps = 3;
  client.send(requestFrame(steps));
  expectRequestError(client, 5, codeOf(protocol::IssueCode::InvalidCount));
  wire::ImageRequestFrame flagged = request(6, 7);
  flagged.flags = 1;
  client.send(requestFrame(flagged));
  expectRequestError(client, 6, codeOf(protocol::IssueCode::InvalidEnumValue));
  client.send(requestFrame(request(13, 7, 8192 + 32, 32)));
  expectRequestError(client, 13, codeOf(protocol::IssueCode::LimitExceeded));

  // the stages' failures, after the events they sent
  client.send(requestFrame(request(7, kSeedInvalid)));
  expectProgress(client, 7, VideoPhase::Encode, 0, 1);
  expectRequestError(client, 7, "invalid_image_request");
  client.send(requestFrame(request(8, kSeedRefused)));
  expectProgress(client, 8, VideoPhase::Encode, 0, 1);
  expectProgress(client, 8, VideoPhase::Encode, 1, 1);
  expectProgress(client, 8, VideoPhase::Prepare, 0, 1);
  expectRequestError(client, 8, "image_memory_exceeded");
  client.send(requestFrame(request(9, kSeedFailed)));
  expectProgress(client, 9, VideoPhase::Encode, 0, 1);
  expectRequestError(client, 9, "image_engine_failed");

  // one request at a time; a Cancel stops the running one
  client.send(requestFrame(request(10, kSeedHold)));
  expectProgress(client, 10, VideoPhase::Encode, 0, 1);
  expectProgress(client, 10, VideoPhase::Encode, 1, 1);
  expectProgress(client, 10, VideoPhase::Prepare, 0, 1);
  expectProgress(client, 10, VideoPhase::Prepare, 1, 1);
  expectProgress(client, 10, VideoPhase::Denoise, 0, kSteps);
  CHECK(stages.holding.load());
  client.send(requestFrame(request(11, 7)));
  expectRequestError(client, 11, "engine_busy", true);
  client.send(cancelFrame(99));  // another request's Cancel changes nothing
  CHECK(client.quiet());
  client.send(cancelFrame(10));
  expectRequestError(client, 10, "cancelled");

  const wire::ImageRequestFrame after = request(12, 9, 96, 64);
  client.send(requestFrame(after));
  expectImage(client, after);

  client.endInput();
  engine.join();
  CHECK(status == EX_OK);
  CHECK(client.quiet());
}

// The engine is idle once a request's answer is on the stream. The first answer, a 1024x512 canvas (1.5 MB), is more
// than the pipe holds, so the engine is still writing it while the test sends the next request and waits for the
// engine to admit it; that request runs. An engine that cleared its running request only after the answer was
// written would answer it engine_busy. Then requests with every kind of answer, each sent as soon as the last answer
// is read.
void testIdleAfterAnswer() {
  FakeStages stages;
  Client client;
  int status = -1;
  std::thread engine([&] { status = serveImageStream(stages, client.engineInput(), client.engineOutput()); });
  CHECK(client.next().type == static_cast<uint16_t>(wire::ImageFrameType::ImageReady));

  const wire::ImageRequestFrame large = request(1, 7, 1024, 512);
  client.send(requestFrame(large));
  expectPhases(client, large);
  CHECK(client.readable());  // the answer's first bytes: the engine is writing it
  const int admitted = stages.admissions.load();
  const wire::ImageRequestFrame next = request(2, 9);
  client.send(requestFrame(next));
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (stages.admissions.load() == admitted && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  CHECK(stages.admissions.load() > admitted);
  expectOutput(client, large);
  expectImage(client, next);

  uint64_t id = 3;
  const wire::ImageRequestFrame image = request(id++, 7, 32, 32);
  client.send(requestFrame(image));
  expectImage(client, image);
  client.send(requestFrame(request(id, kSeedInvalid, 32, 32)));
  expectProgress(client, id, VideoPhase::Encode, 0, 1);
  expectRequestError(client, id++, "invalid_image_request");
  client.send(requestFrame(request(id, kSeedRefused, 32, 32)));
  expectProgress(client, id, VideoPhase::Encode, 0, 1);
  expectProgress(client, id, VideoPhase::Encode, 1, 1);
  expectProgress(client, id, VideoPhase::Prepare, 0, 1);
  expectRequestError(client, id++, "image_memory_exceeded");
  client.send(requestFrame(request(id, kSeedFailed, 32, 32)));
  expectProgress(client, id, VideoPhase::Encode, 0, 1);
  expectRequestError(client, id++, "image_engine_failed");

  client.endInput();
  engine.join();
  CHECK(status == EX_OK);
}

// A frame that is not an image client frame ends the stream with a protocol-fatal Error.
void testFatal(const std::vector<uint8_t> &bytes, protocol::IssueCode code, const char *what) {
  FakeStages stages;
  Client client;
  int status = -1;
  std::thread engine([&] { status = serveImageStream(stages, client.engineInput(), client.engineOutput()); });
  CHECK(client.next().type == static_cast<uint16_t>(wire::ImageFrameType::ImageReady));
  client.send(bytes);
  const Event e = client.next();
  check(e.type == static_cast<uint16_t>(wire::ImageFrameType::Error) &&
            e.error.failureClass == protocol::FailureClass::ProtocolFatal && e.error.code == codeOf(code),
        what, __LINE__);
  engine.join();
  CHECK(status == EX_PROTOCOL);
}

} // namespace

int main() {
  try {
    testRequests();
    testIdleAfterAnswer();
    constexpr std::array<uint8_t, 4> kBadMagic{'S', 'P', 'L', 'X'};
    testFatal(frame(static_cast<uint16_t>(wire::ImageFrameType::Cancel), std::vector<uint8_t>(8, 1), kBadMagic),
              protocol::IssueCode::BadMagic, "bad magic ends the stream");
    testFatal(frame(static_cast<uint16_t>(wire::VideoFrameType::VideoRequest), {}),
              protocol::IssueCode::UnknownFrameType, "a video request ends the stream");
  } catch (const std::exception &error) {
    std::cerr << "FAIL image_server_test.mm: " << error.what() << '\n';
    return 1;
  }
  if (failures) {
    std::cerr << failures << " image server check(s) failed\n";
    return 1;
  }
  std::cout << "image server: ok\n";
  return 0;
}
