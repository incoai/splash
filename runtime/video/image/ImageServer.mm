// The image engine's serve loop (video/image/ImageRuntime.hpp): the video engine's (video/VideoRuntime.mm) on the
// image stream. The reader thread decodes client frames and admits one request at a time; the worker runs it on the
// ImageStages and answers it with its ImageOutput or an Error once it is idle again, so the client's next request,
// sent as soon as it reads that answer, is admitted.
#include "video/image/ImageRuntime.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#import <Foundation/Foundation.h>

#include <mach/mach.h>
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace splash::video::image {
namespace {

using wire::VideoPhase;

std::atomic<bool> gStopping{false};

void requestStop(int) { gStopping.store(true, std::memory_order_relaxed); }

// The process's peak physical footprint, Metal allocations included (the video engine's).
uint64_t peakFootprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return 0;
  return std::max<uint64_t>(info.phys_footprint, info.ledger_phys_footprint_peak);
}

protocol::ErrorEvent requestErrorEvent(uint64_t requestId, std::string code, std::string message,
                                       bool retryable = false) {
  return protocol::ErrorEvent{protocol::FailureClass::RequestError, requestId, retryable, std::move(code),
                              std::move(message)};
}

uint64_t microsSince(AwakeClock::time_point start) {
  return static_cast<uint64_t>(millisecondsSince(start) * 1000.0);
}

// Whole event frames on the image stream's descriptor, from either thread.
class EventWriter final {
public:
  explicit EventWriter(int fd) : fd_(fd) {}

  void send(const wire::ImageEvent &event) {
    const auto frame = wire::serializeImageEvent(event, limits_);
    if (!frame) throw std::logic_error("image event breaks the image protocol: " + frame.issue->describe());
    std::lock_guard lock(mutex_);
    for (size_t written = 0; written < frame.value->size();) {
      const ssize_t count = ::write(fd_, frame.value->data() + written, frame.value->size() - written);
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) throw std::system_error(errno, std::generic_category(), "image event write");
      written += static_cast<size_t>(count);
    }
  }

  void requestError(uint64_t requestId, std::string code, std::string message, bool retryable = false) {
    send(requestErrorEvent(requestId, std::move(code), std::move(message), retryable));
  }

private:
  int fd_;
  std::mutex mutex_;
  wire::ImageLimits limits_;
};

// One request: its frame, and its stages' events.
class Request final : public ImageEvents {
public:
  Request(wire::ImageRequestFrame frame, EventWriter &events)
      : frame(std::move(frame)), arrived(AwakeClock::now()), events_(events) {}

  void start(VideoPhase phase, uint32_t steps) override {
    phase_ = phase;
    steps_ = steps;
    phaseStarted_ = AwakeClock::now();
    progress(0);
  }
  void progress(uint32_t step) override {
    step_ = step;
    events_.send(wire::VideoProgressEvent{frame.requestId, phase_, step, steps_, microsSince(phaseStarted_),
                                          peakFootprint()});
  }
  // The phase's last step, unless the stage reported it.
  void complete() override {
    if (step_ != steps_) progress(steps_);
  }
  [[nodiscard]] bool cancelled() const override { return cancel.load(std::memory_order_relaxed); }

  const wire::ImageRequestFrame frame;
  const AwakeClock::time_point arrived;
  std::atomic<bool> cancel{false};

private:
  EventWriter &events_;
  VideoPhase phase_ = VideoPhase::Encode;
  uint32_t steps_ = 1, step_ = 0;
  AwakeClock::time_point phaseStarted_;
};

class ImageServer final {
public:
  ImageServer(ImageStages &stages, EventWriter &events) : stages_(stages), events_(events), ready_(stages.ready()) {}

  // Reads client frames from `input` until it ends or a stop signal; a request runs on the worker meanwhile.
  int run(int input) {
    events_.send(ready_);
    std::thread worker([this] { work(); });
    const int status = read(input);
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      if (pending_) pending_->cancel.store(true, std::memory_order_relaxed);
      if (running_) running_->cancel.store(true, std::memory_order_relaxed);
    }
    wake_.notify_all();
    worker.join();
    return status;
  }

private:
  int read(int input) {
    wire::ImageFrameParser parser(limits_);
    std::array<uint8_t, 1 << 16> buffer;
    while (!gStopping.load(std::memory_order_relaxed)) {
      const ssize_t count = ::read(input, buffer.data(), buffer.size());
      if (count < 0 && errno == EINTR) continue;
      if (count < 0) return EX_IOERR;
      if (count == 0) return parser.finish() ? EX_PROTOCOL : EX_OK;
      for (std::span<const uint8_t> bytes(buffer.data(), static_cast<size_t>(count)); !bytes.empty();) {
        wire::ImageParseStep step = parser.consume(bytes);
        bytes = bytes.subspan(step.consumedBytes);
        if (step.issue) return fatal(*step.issue);
        if (!step.frame) continue;
        auto message = wire::decodeImageFrame(std::move(*step.frame), limits_);
        if (!message && message.issue->failureClass == protocol::FailureClass::RequestError)
          events_.requestError(message.issue->requestId, std::string(protocol::issueCodeName(message.issue->code)),
                               message.issue->message);
        else if (!message)
          return fatal(*message.issue);
        else if (auto *request = std::get_if<wire::ImageRequestFrame>(&*message.value))
          admit(std::move(*request));
        else
          this->cancel(std::get<protocol::CancelFrame>(*message.value).requestId);
      }
    }
    return EX_OK;
  }

  int fatal(const protocol::ProtocolIssue &issue) {
    events_.send(protocol::ErrorEvent{issue.failureClass, 0, false, std::string(protocol::issueCodeName(issue.code)),
                                      issue.message});
    return EX_PROTOCOL;
  }

  // A request the engine can render, against what it announced; one at a time (the server queues the others).
  void admit(wire::ImageRequestFrame frame) {
    const std::optional<uint32_t> steps = stages_.ditSteps(frame.dit);
    if (!steps) {
      events_.requestError(frame.requestId, "invalid_image_request", "the image engine serves no DiT " + frame.dit);
      return;
    }
    if (const std::optional<protocol::ProtocolIssue> issue = wire::checkImageRequest(frame, ready_, *steps)) {
      events_.requestError(issue->requestId, std::string(protocol::issueCodeName(issue->code)), issue->message);
      return;
    }
    std::lock_guard lock(mutex_);
    if (pending_ || running_) {
      events_.requestError(frame.requestId, "engine_busy", "the image engine runs one request at a time", true);
      return;
    }
    pending_ = std::make_unique<Request>(std::move(frame), events_);
    wake_.notify_all();
  }

  void cancel(uint64_t requestId) {
    std::lock_guard lock(mutex_);
    for (Request *request : {pending_.get(), running_.get()})
      if (request && request->frame.requestId == requestId) request->cancel.store(true, std::memory_order_relaxed);
  }

  void work() {
    while (true) {
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [this] { return stopping_ || pending_; });
        if (stopping_) return;
        running_ = std::move(pending_);
      }
      wire::ImageEvent answer = generate(*running_);
      {
        // idle before the answer is on the stream
        std::lock_guard lock(mutex_);
        running_.reset();
      }
      try {
        events_.send(answer);
      } catch (const std::exception &error) {
        fail(error.what());
      }
    }
  }

  // Runs the request; its answer, its ImageOutput or an Error. A failure the engine cannot serve on after ends the
  // process.
  wire::ImageEvent generate(Request &request) {
    const uint64_t id = request.frame.requestId;
    wire::ImageEvent answer;
    try {
      try {
        std::vector<uint8_t> rgb;
        inAutoreleasePool([&] {
          if (request.cancelled()) throw ImageCancelled{};
          rgb = stages_.generate(request.frame, request);
        });
        if (rgb.size() != static_cast<size_t>(request.frame.width) * request.frame.height * 3)
          throw ImageEngineFault("the image stages answered with " + std::to_string(rgb.size()) +
                                 " bytes, not the canvas's");
        answer = wire::ImageOutputEvent{id, request.frame.width, request.frame.height, microsSince(request.arrived),
                                        wire::ImageOutputFormat::Rgb8, std::move(rgb)};
      } catch (const ImageCancelled &) {
        answer = requestErrorEvent(id, "cancelled", "the image request was cancelled");
      } catch (const ImageEngineFault &error) {
        fail(error.what());
      } catch (const ImageRefused &error) {
        logLine("image request refused: ", error.what());
        answer = requestErrorEvent(id, error.code(), error.what());
      } catch (const std::invalid_argument &error) {
        logLine("image request failed: ", error.what());
        answer = requestErrorEvent(id, "invalid_image_request", error.what());
      } catch (const std::exception &error) {
        logLine("image request failed: ", error.what());
        answer = requestErrorEvent(id, "image_engine_failed", error.what());
      }
    } catch (const std::exception &error) {
      fail(error.what());
    }
    return answer;
  }

  // Reports the failure as the engine's, when the stream still takes it, and exits: the server starts another
  // engine.
  [[noreturn]] void fail(const std::string &message) {
    writeStderrLine("error: the image engine failed: " + message);
    try {
      events_.send(protocol::ErrorEvent{protocol::FailureClass::EngineUnhealthy, 0, false, "image_engine_failed",
                                        message});
    } catch (const std::exception &) {
    }
    _exit(EX_SOFTWARE);
  }

  ImageStages &stages_;
  EventWriter &events_;
  const wire::ImageReadyEvent ready_;
  wire::ImageLimits limits_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::unique_ptr<Request> pending_, running_;
  bool stopping_ = false;
};

} // namespace

void installImageStopHandlers() {
  struct sigaction action {};
  action.sa_handler = requestStop;
  sigemptyset(&action.sa_mask);
  for (const int number : {SIGTERM, SIGINT, SIGHUP}) sigaction(number, &action, nullptr);
  std::signal(SIGPIPE, SIG_IGN);
}

void announceImageStartFailure(int output, protocol::StartFailureKind kind, const std::string &message) {
  EventWriter writer(output);
  writer.send(protocol::StartFailedEvent{.kind = kind, .message = message});
}

int serveImageStream(ImageStages &stages, int input, int output) {
  EventWriter writer(output);
  ImageServer server(stages, writer);
  return server.run(input);
}

} // namespace splash::video::image
