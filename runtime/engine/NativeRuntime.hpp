#pragma once

#include "AwakeClock.hpp"
#include "engine/Engine.hpp"
#include "engine/Protocol.hpp"
#include "engine/RuntimeMetrics.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::engine {

// Unix microseconds, the clock of a request's absolute deadline.
[[nodiscard]] uint64_t systemUnixMicros() noexcept;

// The loop's constructor refuses a config without the engine's weights or its clocks.
struct NativeLoopConfig {
  engine::EngineConfig engine;
  // From Ready on, until a GpuShare frame sets another; the warmup runs at the whole share.
  uint32_t gpuSharePercent = 100;
  // Told true at the first request held, false at the last one's end. Must not throw; may be empty.
  std::function<void(bool)> holdingRequests;
  // Validates and reserves the adapter's actual allocation before returning it.
  model::AdapterRegistry::Prepare prepareAdapter;
  std::function<void()> releaseAdapterWorkspace;
  // Present only when the model has an implicit startup adapter.
  using StartupAdapter = model::AdapterRegistry::Startup;
  std::optional<StartupAdapter> startupAdapter;
  std::function<uint64_t()> unixMicros = systemUnixMicros;
  std::function<double()> monotonicMilliseconds = awakeMilliseconds;
};

// The Engine's failure boundary: an exception is one EngineUnhealthy event and closes the connection.
class NativeRuntime final : private EngineEventSink {
public:
  using ByteSink = std::function<void(std::span<const uint8_t>)>;
  using StatusProvider = std::function<std::string()>;

  NativeRuntime(NativeLoopConfig config, engine::Cache &cache, model::Model &model,
                ByteSink output, protocol::ProtocolLimits limits);

  // To be called before any frame arrives: a status request without a source fails the engine.
  void serveStatus(StatusProvider provider);

  // False means the connection must close; request-scoped errors return true.
  bool receive(std::span<const uint8_t> bytes);
  bool finishInput();

  // Executes at most one GPU BatchPlan, or takes back one part of the released weights.
  bool tick();
  // Command-free work under the same failure boundary.
  bool runControl(const std::function<bool()> &control);
  // False until no restore point is left, and once the engine has failed.
  bool flushRestorePoints();
  // Runs between commands, in the control pass.
  void releaseIdleWeights();
  void setCompletionNotifier(std::function<void()> notifier);

  // Before announceReady, once the engine holds its weights.
  void announceWarming(const protocol::WarmingEvent &progress);
  // Sent once; starts the idle release's count.
  void announceReady(const protocol::ReadyEvent &ready);

  [[nodiscard]] bool connectionMustClose() const noexcept {
    return closeConnection_;
  }
  [[nodiscard]] bool engineHealthy() const noexcept { return engineHealthy_; }
  [[nodiscard]] const std::string &engineFailure() const noexcept {
    return engineFailure_;
  }
  [[nodiscard]] bool commandInFlight() const noexcept {
    return adapters_.gpuBusy() || core_.commandInFlight();
  }
  // How long FdTransport may block in poll(2); without a limit when empty.
  [[nodiscard]] std::optional<double> millisecondsUntilNextWakeup() const;
  [[nodiscard]] engine::EngineSnapshot statusSnapshot() const;
  [[nodiscard]] WeightsSnapshot weightsSnapshot() const { return core_.weightsSnapshot(); }
  [[nodiscard]] RuntimeMetricsSnapshot metricsSnapshot() const { return metrics_.snapshot(); }
  [[nodiscard]] engine::ResourceWaitSnapshot resourceWaitSnapshot() const {
    return core_.resourceWaitSnapshot(config_.monotonicMilliseconds());
  }
  [[nodiscard]] double monotonicMilliseconds() const {
    return config_.monotonicMilliseconds();
  }
  // In the control pass, between commands.
  void collectLandings(double nowMilliseconds) { core_.collectLandings(nowMilliseconds); }

private:
  struct RequestTelemetry {
    double arrivedMilliseconds = 0.0;
    std::optional<double> startedMilliseconds;
    std::optional<double> firstTokenMilliseconds;
    std::optional<double> lastTokenMilliseconds;
    uint32_t emittedTokens = 0;
    TtftParts ttftParts{};
  };

  struct PendingMask {
    uint64_t maskRequestId = 0;
    uint64_t expectedWords = 0;
  };

  bool handle(protocol::ClientMessage &message);
  bool handleRequest(protocol::RequestFrame &request);
  bool handleCancel(const protocol::CancelFrame &cancel);
  bool handleStop(const protocol::StopFrame &stop);
  bool handleMask(const protocol::MaskResponseFrame &mask);
  bool handleStatus(const protocol::StatusRequestFrame &status);
  bool handleAdapterCommand(const protocol::AdapterCommandFrame &command);
  bool serviceAdapter();
  std::string adapterMetadata(const model::AdapterRegistry::Metadata &metadata) const;
  bool handleRelease(const protocol::ReleaseRequestFrame &release);
  bool handleGpuShare(const protocol::GpuShareFrame &share);
  bool handlePixels(protocol::ImagePixelsFrame &pixels);
  // A frame that names a request but breaks its rules fails that request only.
  bool handleResponseIssue(protocol::ProtocolIssue issue, LaneOutcome outcome);
  bool handleIssue(protocol::ProtocolIssue issue);
  void requestError(uint64_t requestId, std::string code, std::string message,
                    bool retryable = false, uint32_t retryAfterSeconds = 0,
                    CapacityShortfall capacity = {});
  void engineError(std::string code, std::string message);
  void executionFailed(std::exception_ptr error);
  bool send(const protocol::EngineEvent &event);
  // After a request's terminal event.
  void ended(uint64_t requestId);

  void started(uint64_t requestId, const engine::StartFound &found,
               uint32_t lane) override;
  void batchCompleted(const CompletedBatch &batch) override { metrics_.batchCompleted(batch); }
  void promptProgress(uint64_t requestId, uint32_t processedTokens) override;
  void firstTokenParts(uint64_t requestId, const TtftParts &parts) override;
  void tokens(uint64_t requestId, std::span<const uint32_t> values) override;
  void maskRequested(const ModelMaskRequest &request) override;
  void pixelsRequested(uint64_t requestId, std::span<const uint32_t> spans) override;
  void completed(uint64_t requestId, EngineFinishReason reason, bool bounded,
                 uint32_t promptTokens, uint32_t completionTokens,
                 uint32_t deduplicatedTokens,
                 std::span<const float> optionLogits,
                 const SpeculativeCounts &speculation) override;
  void failed(uint64_t requestId, LaneOutcome outcome,
              std::string message, uint32_t retryAfterSeconds,
              CapacityShortfall capacity) override;

  static uint64_t durationMicros(double startMilliseconds,
                                 double endMilliseconds);

  NativeLoopConfig config_;
  ByteSink output_;
  StatusProvider statusProvider_;
  protocol::ProtocolLimits limits_;
  protocol::FrameParser parser_;
  // Before core_, which reports to it through this loop's EngineEventSink.
  RuntimeMetrics metrics_;
  engine::Engine core_;
  std::unordered_map<uint64_t, RequestTelemetry> telemetry_;
  std::unordered_map<uint64_t, PendingMask> pendingMasks_;
  std::function<void()> completionNotifier_;
  uint64_t registrationId_ = 0;
  model::AdapterRegistry adapters_;
  uint64_t nextMaskRequestId_ = 1;
  bool ready_ = false;
  bool closeConnection_ = false;
  bool engineHealthy_ = true;
  std::string engineFailure_;
};

} // namespace splash::engine
