#pragma once

#include "engine/NativeRuntime.hpp"
#include "engine/Protocol.hpp"

#include <sysexits.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace splash::engine {

// Statuses from sysexits(3).
enum class NativeProcessExit : int {
  CleanEof = EX_OK,
  ProtocolFailure = EX_PROTOCOL,
  EngineFailure = EX_SOFTWARE,
  IoFailure = EX_IOERR,
};

// A thread drains the input fd from construction on; until run(), the input's end is a shutdown request.
class FdTransport final {
public:
  // The input that may wait for the loop: one frame of the largest size.
  static constexpr size_t kInputQueueBytes =
      protocol::kFrameHeaderBytes + protocol::kAbsoluteMaxFramePayloadBytes;

  explicit FdTransport(int inputFd, int outputFd,
                       size_t inputQueueBytes = kInputQueueBytes);
  ~FdTransport();
  FdTransport(const FdTransport &) = delete;
  FdTransport &operator=(const FdTransport &) = delete;

  [[nodiscard]] NativeRuntime::ByteSink outputSink();
  // Runs between commands after a notification; true asks for another run once the loop wakes.
  using ControlHandler = std::function<bool()>;
  [[nodiscard]] std::function<void()> controlNotifier();
  void setControlHandler(ControlHandler handler);
  [[nodiscard]] NativeProcessExit run(NativeRuntime &loop);
  // Makes the newest restore points durable without taking input; true once none is left within `budget`.
  [[nodiscard]] bool runFlush(NativeRuntime &loop, std::chrono::milliseconds budget);
  // Async-signal-safe: run() returns CleanEof at its next iteration, without waiting for GPU work in flight.
  void requestShutdown() noexcept;
  [[nodiscard]] bool shutdownRequested() const noexcept;
  // The longest iteration of run(); loop thread only.
  [[nodiscard]] double maxTickMilliseconds() const noexcept;
  // Why run() failed; empty when the loop chose the exit.
  [[nodiscard]] const std::string &failure() const noexcept;

private:
  struct LoopWake;
  class InputReader;
  [[nodiscard]] NativeProcessExit loopEnded(const NativeRuntime &loop);
  void writeAll(std::span<const uint8_t> bytes);
  [[noreturn]] void outputFailed(int error);

  int inputFd_ = -1;
  int outputFd_ = -1;
  int inputFlags_ = 0;
  std::shared_ptr<LoopWake> wake_;
  std::unique_ptr<InputReader> reader_;
  ControlHandler controlHandler_;
  double maxTickMilliseconds_ = 0.0;
  std::string failure_;
  int outputError_ = 0;
};

// SIGTERM, SIGINT and SIGHUP shut the transport down; a server's engine takes the first two from that server alone.
class StopSignals final {
public:
  explicit StopSignals(FdTransport &transport);
  ~StopSignals();
  StopSignals(const StopSignals &) = delete;
  StopSignals &operator=(const StopSignals &) = delete;
};

} // namespace splash::engine
