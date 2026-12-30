#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

namespace splash::ane {

// Faults that tests inject into Programs; only the build with SPLASH_ANE_INSTRUMENTATION defines them.
class ProgramInstrumentation final {
public:
  // Evaluations are numbered by their enqueue() call, from 1; 0 names none.
  struct Faults final {
    uint32_t after = 0;
    // The method whose expected type encoding is changed, as "-[_ANEClient loadModel:options:qos:error:]".
    std::string changedMethod;
    // The step of guarded() that raises an NSException, as "load".
    std::string raiseAt;
    bool failingLoad = false;
    // Counts later loads whose first attempt fails, as when the service loses a compilation it just named.
    uint32_t lostLoads = 0;
    uint64_t throwingEnqueue = 0;
    // A stalled evaluation neither calls `done` nor raises its event; a delayed one runs `delay` late.
    uint64_t failingEvaluation = 0, stalledEvaluation = 0, delayedEvaluation = 0;
    std::chrono::milliseconds delay{0};
    // Every evaluation starts this long after its event reaches its wait.
    std::chrono::milliseconds lag{0};
    // Writes an fp16 infinity as its output's first value and reports success.
    uint64_t poisonedEvaluation = 0;
    // bind() of the first function binds the second's procedure.
    std::pair<std::string, std::string> swappedBinding;
  };
  // Applies to the next Program constructed, and to it alone.
  static void arm(Faults faults);
  // Reports queued counts by function across all programs, then resets the counts.
  [[nodiscard]] static std::map<std::string, uint64_t> takeQueued();
};

} // namespace splash::ane
