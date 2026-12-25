#pragma once

#include "metal/MetalBackend.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace splash::metal {

struct DispatchTiming {
  std::string pipelineName;
  double gpuSeconds = 0.0;
};

// A dispatch's first parameter bytes and the view at the chosen binding (snapshotEvery).
struct DispatchSnapshot {
  std::string pipelineName;
  std::vector<uint8_t> parameters;
  std::vector<uint8_t> buffer;
};

// A command whose dispatches can be submitted again while their buffers live. Move-only:
// its bytes bindings point into `payloads`.
struct CapturedCommand {
  std::vector<ComputeDispatch> dispatches;
  std::vector<std::vector<uint8_t>> payloads;

  CapturedCommand() = default;
  CapturedCommand(CapturedCommand &&) noexcept = default;
  CapturedCommand &operator=(CapturedCommand &&) noexcept = default;
  CapturedCommand(const CapturedCommand &) = delete;
  CapturedCommand &operator=(const CapturedCommand &) = delete;
};

// What tests and benchmarks observe of a MetalBackend; only SPLASH_BACKEND_INSTRUMENTATION builds define it.
class BackendInstrumentation final {
public:
  [[nodiscard]] static uint64_t submittedCommands(const MetalBackend &backend);
  [[nodiscard]] static size_t cachedPipelines(const MetalBackend &backend);
  // Looked up without compiling anything.
  [[nodiscard]] static bool hasFunction(const MetalBackend &backend, std::string_view name);
  // One, and one more per buffer its event steps add; the queue holds 512.
  [[nodiscard]] static uint64_t lastCommandBuffers(const MetalBackend &backend);
  // Runs every dispatch as its own command, synchronously; refuses event steps other than host steps.
  static void setDispatchProfiling(MetalBackend &backend, bool enabled);
  [[nodiscard]] static std::vector<DispatchTiming>
  takeDispatchProfile(MetalBackend &backend);
  // Sends both parts of a command in one buffer, so that the GPU starts once both are encoded.
  static void submitPartsWhole(MetalBackend &backend, bool enabled);
  // A command in two parts is captured as one.
  static void captureCommands(MetalBackend &backend, bool enabled);
  [[nodiscard]] static std::vector<CapturedCommand> takeCapturedCommands(MetalBackend &backend);
  // Whether a GPU spin sees the CPU end it, checked now unless decided; nothing while the GPU is too busy to tell.
  [[nodiscard]] static std::optional<bool> awakeHostStepsSpin(MetalBackend &backend);
  // The same without running a check.
  [[nodiscard]] static std::optional<bool> hostStepSpinDecision(const MetalBackend &backend);
  // Pipelines created from now on run no expert tile on the column tile, as a score request's chunk does
  // (ops::MoeConfig::stagedTiles), so that a route's output depends on its row alone. Throws once a pipeline exists.
  static void stageExpertTiles(MetalBackend &backend);
  // Copies the views bound at `bindings` after the first dispatch of `pipeline` in the next command
  // that has one, looking only in the second of a command's two parts; takeSnapshot() also disarms it.
  static void snapshotAfter(MetalBackend &backend, std::string pipeline, std::vector<uint32_t> bindings);
  [[nodiscard]] static std::vector<std::vector<uint8_t>> takeSnapshot(MetalBackend &backend);
  // After each dispatch of a pipeline named `prefix`..., copies its first parameter bytes and
  // the host-visible view `fromLast` bindings before its last.
  static void snapshotEvery(MetalBackend &backend, std::string prefix, uint32_t fromLast);
  [[nodiscard]] static std::vector<DispatchSnapshot> takeSnapshots(MetalBackend &backend);
};

} // namespace splash::metal
