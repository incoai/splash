#pragma once

#include "ane/Awake.hpp"
#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/AneFfnCalibration.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ops {

class AneFfn;
class AneMixers;

// A prefill command's work shared with the Neural Engine. Any failure of its part stops the split for the life of the
// process, and the caller reruns the command on the GPU alone; a loss to the GPU alone pauses it.
class AneSplit {
public:
  // The queue depth of the ANE's client: a program with more evaluations in flight stalls on the next and fails.
  static constexpr uint32_t kMostInFlight = 127;

  AneSplit(const AneSplit &) = delete;
  AneSplit &operator=(const AneSplit &) = delete;
  virtual ~AneSplit();

  // For a split that serves, before keepAwake(). Compiles two tiny programs; without them the engine may sleep.
  void startKeepingAwake() noexcept;
  // Keeps the Neural Engine on for the next prompt, on the thread that commits the commands, and returns the time until
  // the next call is due; none while the programs are unloaded and once the split stopped.
  std::optional<AwakeClock::duration> keepAwake() noexcept;

  // The split as the kind it is, or null.
  [[nodiscard]] virtual AneFfn *ffn() noexcept { return nullptr; }
  [[nodiscard]] virtual AneMixers *mixers() noexcept { return nullptr; }

  // The largest share of its work that it gives the Neural Engine.
  [[nodiscard]] virtual double largestShare() const noexcept = 0;
  // The least and the most rows of a command it takes.
  [[nodiscard]] virtual uint32_t minimumRows() const noexcept = 0;
  [[nodiscard]] virtual uint32_t mostRows() const noexcept = 0;
  // The rows of the first of the chunks a command runs in; all of them for a command of one.
  [[nodiscard]] virtual uint32_t firstStepRows(uint32_t rows) const = 0;
  // Call before a command of `rows` rows is encoded. False once the split stopped.
  virtual bool begin(uint32_t rows) = 0;

  // False while the split pauses and once it stopped.
  [[nodiscard]] bool splits(uint32_t rows) const;
  [[nodiscard]] bool retired() const { return handoff_->retired(); }
  [[nodiscard]] std::string reason() const { return handoff_->reason(); }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  // What giveBack() returns; 0 for a split that keeps its memory.
  [[nodiscard]] uint64_t elasticBytes() const noexcept { return elasticBytes_; }
  // From giveBack() until takeBack(): the GPU runs the split's work alone.
  [[nodiscard]] bool gaveBack() const noexcept { return gaveBack_; }
  // Between commands. False too while a stopped split's evaluations may still use its memory.
  [[nodiscard]] bool canGiveBack() const { return elasticBytes_ && !gaveBack_ && (!handoff_->retired() || handoff_->idle()); }
  // Until this is called, losing to the GPU alone neither pauses nor stops the split.
  void setBreaker(ane_ffn::Breaker breaker, AwakeClock::duration pause = ane_ffn::Pause::kLength) noexcept;

  // Over the commands finish() found split; the milliseconds are the Neural Engine's.
  struct Served final {
    uint64_t commands = 0, evaluations = 0;
    double milliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // Submits the command, then starts its evaluations; a submission that throws stops the split.
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  // After the command committed last completed: false if its ANE work failed, so that its outputs are unusable.
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

  // Between commands: unloads the programs, not the split's memory. True once unloaded; a failure stops the split.
  [[nodiscard]] bool release();
  // Loads the programs release() unloaded; one that does not load stops the split.
  void restore() noexcept;

  // Between commands: frees the elastic memory for a request that needs it more. Returns the bytes; 0 where it cannot.
  [[nodiscard]] uint64_t giveBack();
  // Allocates it again. A refusal changes nothing; any other failure stops the split.
  [[nodiscard]] metal::AllocationResult takeBack(const metal::AllocationAdmission &admit);

protected:
  // `work` names in the log what the split shares and `alone` what the GPU then runs alone.
  AneSplit(metal::MetalBackend &backend, std::string_view work, std::string_view alone);

  // Starts once the lane's event reaches `ready`, and raises it to `done`. `rows` are its function's, or the part of
  // them that its share of their work makes: a layer's jobs add up to the rows the GPU alone would take.
  struct Job final {
    ane::Program *program;
    ane::Program::Binding binding;
    uint32_t lane, rows;
    uint64_t ready, done;
  };
  // begin()'s shared part: forgets the jobs encoded, and stops the split if the command before never finished.
  bool restart();
  // Throws if the encoded command leaves work of the ANE unread.
  virtual void requireJoined() const = 0;
  // Frees and allocates the elasticBytes_, which no command keeps anything in. A split without any overrides neither.
  virtual void freeElastic() noexcept {}
  virtual void allocateElastic() {}
  // finish() without its log line and judgment; none if the command failed, which stops the split.
  [[nodiscard]] std::optional<ane::Handoff::Ran> completed();
  void warnStopped();
  // A derived class calls this first in its destructor: it waits for the evaluations the ANE has not reported.
  void settle() noexcept { handoff_.reset(); }

  metal::MetalBackend &backend_;
  // A join that reads a value that is not finite sets it. The derived class allocates it.
  metal::MetalBuffer status_;
  std::vector<std::unique_ptr<ane::Program>> programs_;
  // elasticBytes_ is a part of allocatedBytes_ but for a split that gave it back.
  uint64_t allocatedBytes_ = 0, elasticBytes_ = 0;
  // Of the command being encoded.
  std::vector<Job> jobs_;
  uint32_t layersAdded_ = 0;
  std::optional<ane::Handoff> handoff_;

private:
  // Throws while a command it encoded is unfinished.
  void requireBetweenCommands(std::string_view what) const;
  // False if a program did not unload, or load, which stops the split.
  bool unloadPrograms() noexcept;
  bool loadPrograms() noexcept;

  const std::string work_, alone_;
  // Of the command committed last; the rows are its evaluations' function rows over a layer.
  uint32_t committedLayers_ = 0, committedEvaluations_ = 0, committedRows_ = 0;
  ane_ffn::Breaker breaker_;
  ane_ffn::Pause pause_;
  Served served_;
  std::optional<ane::Awake> awake_;
  // A command committed jobs that finish() has not judged.
  bool unfinished_ = false;
  // From a release() that unloaded the programs until restore().
  bool released_ = false;
  bool gaveBack_ = false;
  bool warned_ = false;
};

} // namespace splash::ops
