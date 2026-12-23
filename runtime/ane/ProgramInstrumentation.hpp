#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

namespace splash::ane {

// Faults tests inject into Programs, to check how their users meet the
// service's failures, and what tells them that a user ran on the Neural
// Engine and what it kept. Only the instrumented build of Program.mm
// (SPLASH_ANE_INSTRUMENTATION) defines this; production binaries never link
// it.
class ProgramInstrumentation final {
public:
  // A program's faults. Its enqueue() calls count from 1, and an evaluation
  // takes the count of the call that queues it; 0 names none.
  struct Faults final {
    // Construction throws Refused from the service's queue, as a failed
    // compilation does.
    bool construction = false;
    // Construction checks the framework again with the expected type encoding
    // of this method, as "-[_ANEClient loadModel:options:qos:error:]", made
    // one no method has.
    std::string changedMethod;
    // guarded() raises an NSException at the step of this name, as "load" or
    // "evaluation" (Program.mm names its steps).
    std::string raiseAt;
    // load() throws std::runtime_error from the service's queue, as it does
    // when the service no longer holds the compilation.
    bool failingLoad = false;
    // The enqueue() call that throws.
    uint64_t throwingEnqueue = 0;
    // The evaluation that reports failure without running, the one that
    // never runs nor reports (`done` is never called and its event never
    // raised), and the one that runs `delay` late.
    uint64_t failingEvaluation = 0, stalledEvaluation = 0, delayedEvaluation = 0;
    std::chrono::milliseconds delay{0};
    // Every evaluation starts this long after its event reaches its wait, as
    // on a Neural Engine slower by as much.
    std::chrono::milliseconds lag{0};
    // The evaluation that does not run but, once its event reaches its wait,
    // writes an fp16 infinity as the first value of each output, raises the
    // event and reports success, as one whose outputs overflowed would.
    uint64_t poisonedEvaluation = 0;
    // bind() of the function named first binds the procedure of the function
    // named second in its place, as a client that confused the two would.
    std::pair<std::string, std::string> swappedBinding;
  };
  // The faults of the next Program this process constructs, for its life.
  // Programs constructed after it take none until faults are armed again.
  static void arm(Faults faults);

  // The Programs that this process has asked macOS for so far.
  [[nodiscard]] static uint64_t programs() noexcept;
  // The evaluations of all Programs that have succeeded so far.
  [[nodiscard]] static uint64_t evaluations() noexcept;
  // Has cacheDirectory() name `directory` from now on, or the user's again if
  // it is empty.
  static void keepIn(std::filesystem::path directory);
};

} // namespace splash::ane
