#pragma once

#include "ane/Feed.hpp"
#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "cpu/MatrixFfn.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneLayerSteps.hpp"
#include "ops/AneFfnCalibration.hpp"
#include "ops/HistoryShare.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

namespace ane_ffn {
class Measurement;
} // namespace ane_ffn

// A prefill command's dense FFN split by intermediate channel between the GPU and the Neural Engine. Any failure of
// the ANE's work stops the split for the life of the process, and the caller reruns the command on the GPU alone.
class AneFfn final {
public:
  // The program has a function every kProgramStep rows; a step runs on the smallest that holds it.
  static constexpr uint32_t kProgramStep = 128, kMinimumRows = 512, kMaximumRows = 2048;
  static_assert(kMaximumRows <= SPLASH_PREFILL_TOKEN_BUDGET);
  static_assert(kMaximumRows >= kMinimumRows && (kMaximumRows - kMinimumRows) % kProgramStep == 0,
                "the functions cover the chunks the split takes");
  // Splits with more than two steps use kShortStep rows per function; on an M4 Pro, 1,024 rows took 28.9 ms versus 35.8
  // ms whole. Commands start at kLeastCommandRows, where GPU-only work is as fast; excess function rows are not read.
  static constexpr uint32_t kShortStep = 256, kLeastCommandRows = 65;
  // Minimum rows in a step after the first.
  static constexpr uint32_t kLeastStepRows = kMaximumStagedRows + 1;
  static_assert(kMaximumRows / 2 % kShortStep == 0 && kLeastCommandRows <= kShortStep && 2 * kShortStep > kLeastStepRows);
  // The least rows of a command run in two steps, so that each half fills the least function.
  static constexpr uint32_t kTwoStepRows = 2 * kMinimumRows;
  static_assert(kTwoStepRows <= kMaximumRows && (kTwoStepRows - kMinimumRows) / kProgramStep +
                                                        (kMaximumRows / 2 - kMinimumRows) / kProgramStep + 2 <=
                                                    15,
                "a program of both kinds holds at most the 15 functions Apple9 compiles");
  // The GPU down projection views leading inputs; only prefill residual tiles use this view, and Linear::plan supplies
  // one at any row count.

  // A command runs as one step, or as two pipelined halves of its rows.
  enum class Steps : uint8_t { One, Two };
  static constexpr uint32_t kStepRows = kMaximumRows / 2, kMostSteps = 8;
  // A post norm is nonlinear in the whole output, so it runs once join() has added the ANE's part.
  enum class End : uint8_t { Residual, PostNorm };
  // The queue depth of the ANE's client: a command of more evaluations stalls on it and fails.
  static constexpr uint32_t kMostInFlight = 127;
  // The client holds at most kMostSteps + 2 evaluations; giveUp() waits for them, leaving room for the GPU's handed-off
  // steps.
  static constexpr uint32_t kFed = kMostSteps + 2;
  // The command leads the GPU by 4 steps, about 0.13 s of work.
  static constexpr uint32_t kStepsAhead = 4;
  // A command's last layer runs on the GPU alone.
  [[nodiscard]] static constexpr bool fits(uint32_t layers, Steps steps) noexcept {
    return layers && uint64_t{layers - 1} * (steps == Steps::Two ? 2 : 1) <= kMostInFlight;
  }
  // Units are intermediate channels in ANE arithmetic. CPU units cover channels between GPU and ANE.
  // `gate` counts whole ANE_FFN_INTERMEDIATE_BLOCKs of CPU-computed gate outputs. `stages` split short commands.
  struct Stage final {
    uint32_t rows = 0, units = 0; // the ANE's units in a command of at most `rows` rows
    uint32_t quarters = 4;        // that fill at most so many quarters of its steps' functions
  };
  static constexpr size_t kMostStages = 2;
  // The first stage covers two steps with 512 and 256 function rows.
  static constexpr uint32_t kShortRows = 768;
  // A staged two-step command needs kLeastStepRows per step. The first step rounds up to GGUF_FRAGMENT_ROWS.
  static constexpr uint32_t kLeastStagedRows =
      (kLeastStepRows + GGUF_FRAGMENT_ROWS - 1) / GGUF_FRAGMENT_ROWS * GGUF_FRAGMENT_ROWS + kLeastStepRows;
  // The ANE's units for each kind of command; 0 for a kind the split takes none of.
  struct Shares final {
    // `steps` is the maximum command length; a two-step command uses the full share.
    uint32_t oneStep = 0, twoSteps = 0, cpu = 0, gate = 0, steps = 2;
    std::array<Stage, kMostStages> stages{};
    [[nodiscard]] uint32_t most() const noexcept {
      uint32_t units = oneStep > twoSteps ? oneStep : twoSteps;
      for (const Stage &stage : stages) units = stage.units > units ? stage.units : units;
      return units;
    }
  };
  // Adds short-command stages when the GPU has no long-command FFN units and commands use more than two steps.
  [[nodiscard]] static Shares withStages(Shares shares, uint32_t units, End end) noexcept;
  // The least rows of a command taken in one step, and in two; 0 for a kind the split takes none of.
  struct Rows final {
    uint32_t oneStep = 0, twoSteps = 0;
  };

  // Compiles and loads until `interrupted` (ane::Interrupted). `blocks` overrides whether gate and up run in blocks.
  AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
         Shares shares, Rows rows, std::function<bool()> interrupted, std::optional<bool> blocks = std::nullopt,
         End end = End::Residual, std::vector<metal::MetalBuffer> loan = {},
         std::span<const AttentionGate> gates = {});
  ~AneFfn();
  AneFfn(const AneFfn &) = delete;
  AneFfn &operator=(const AneFfn &) = delete;

  // Why the split does not take `layers`, or null when it does.
  [[nodiscard]] static const char *unsupported(std::span<const SwiGluProjections> layers);
  // A simdgroup per run of whole input blocks of a row; 0 for a hidden size the split does not take.
  [[nodiscard]] static uint32_t rotateThreads(uint32_t hidden) noexcept;
  // The ANE takes from one to all but one of these units.
  [[nodiscard]] static uint32_t units(std::span<const SwiGluProjections> layers);
  // Some Neural Engine compilers refuse a dimension past 16,384; the channels are the only one the share sets.
  static constexpr uint32_t kMostAneChannels = 16384;
  // The most of `units` the ANE takes within kMostAneChannels, all but one at most.
  [[nodiscard]] static uint32_t limitedUnits(uint32_t units) noexcept;
  [[nodiscard]] static uint64_t plannedBytes(std::span<const SwiGluProjections> layers, Shares shares,
                                             End end = End::Residual);
  // Bytes retained while parked: row scales, status, and CPU job memory.
  [[nodiscard]] static uint64_t keptBytes(std::span<const SwiGluProjections> layers, Shares shares);
  // Returns whether each loan buffer can hold its share of the remaining memory.
  [[nodiscard]] static bool holds(std::span<const uint64_t> loan, std::span<const SwiGluProjections> layers,
                                  Shares shares, End end = End::Residual);
  // The functions' rows, ascending, by kind of command; splits of the same shares run the same program.
  [[nodiscard]] static std::array<std::vector<uint32_t>, 2> programRows(Shares shares);
  // Tells calibrations apart by the layers' shapes and formats and by the Int8Activations of `linear`.
  [[nodiscard]] static std::string calibrationKey(std::span<const SwiGluProjections> layers, const Linear &linear);

  // The fraction of intermediate channels the ANE takes; 0 for a kind the split takes none of.
  [[nodiscard]] double share(Steps steps) const noexcept;
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept;
  [[nodiscard]] const Rows &rows() const noexcept { return rows_; }
  // Throws std::invalid_argument for rows its shares and functions do not hold.
  void setRows(Rows rows);
  // Until this is called, losing to the GPU alone neither pauses nor stops the split.
  void setBreaker(ane_ffn::Breaker breaker, AwakeClock::duration pause = ane_ffn::Pause::kLength) noexcept {
    breaker_ = std::move(breaker);
    pause_ = ane_ffn::Pause(pause);
  }

  // Over the commands finish() found split; the milliseconds are the Neural Engine's.
  struct Served final {
    uint64_t commands = 0, evaluations = 0;
    double milliseconds = 0.0, cpuMilliseconds = 0.0, gateMilliseconds = 0.0, historyMilliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // Checks every function against the GPU alone, overwriting `ffn` and `hidden`, and returns the largest error.
  // Throws ane::Refused, which stops the split, if that passes its bound or the ANE's work fails.
  [[nodiscard]] double verify(std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                              const std::array<metal::MetalBuffer, 2> &hidden);

  // While an Alone guard lives, the split accepts no commands. Use it while the GPU runs a failed command.
  // takeLayers() resumes the split afterward.
  class Alone final {
  public:
    explicit Alone(AneFfn &split) : split_(split) { ++split_.alone_; }
    ~Alone() { --split_.alone_; }
    Alone(const Alone &) = delete;
    Alone &operator=(const Alone &) = delete;

  private:
    AneFfn &split_;
  };
  // False while the split pauses and once it stopped.
  [[nodiscard]] bool splits(uint32_t rows) const;
  [[nodiscard]] Steps steps(uint32_t rows) const noexcept;
  // Uses one step up to kMaximumRows, then enough kStepRows steps to cover the command.
  [[nodiscard]] uint32_t stepCount(uint32_t rows) const noexcept;
  // The maximum rows accepted in one command.
  [[nodiscard]] uint32_t mostCommandRows() const noexcept;
  [[nodiscard]] uint32_t firstStepRows(uint32_t rows) const;
  // Rounds step rows up to kShortStep, capped to leave kLeastStepRows for the last step and align GPU tiles to 16 rows.
  // 777-row steps from 3,105 rows take as long as 1,024-row functions from 4,096 rows.
  [[nodiscard]] static constexpr uint32_t stepRows(uint32_t rows, uint32_t count) noexcept {
    if (count <= 1) return rows;
    const uint32_t even = ((rows + count - 1) / count + kShortStep - 1) / kShortStep * kShortStep;
    const uint32_t most = (rows - kLeastStepRows) / (count - 1) / GGUF_FRAGMENT_ROWS * GGUF_FRAGMENT_ROWS;
    return even < most ? even : most;
  }
  // Function rows held by all steps, rounded to kShortStep; the last step holds the remainder.
  [[nodiscard]] static constexpr uint32_t heldRows(uint32_t rows, uint32_t count) noexcept {
    const auto whole = [](uint32_t step) { return (step + kShortStep - 1) / kShortStep * kShortStep; };
    const uint32_t others = count > 1 ? count - 1 : 0, step = stepRows(rows, count);
    return others * whole(step) + whole(rows - others * step);
  }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const;

  // Begins encoding a command; returns false while parked or stopped. `count` is 1 or 2, at most Shares::steps.
  // `followed` means another command follows immediately. `rows` selects a staged share; 0 fits `count` steps.
  // An unsupported command kind throws std::logic_error.
  bool begin(Steps steps, uint32_t count = 2, bool followed = false, uint32_t rows = 0);
  // ANE units in the most recently begun command.
  [[nodiscard]] uint32_t commandUnits() const;
  // Each step adds its layers in order from layer 0, the steps of a layer in turn, and joins each before its next.
  // output = residual + FFN, or with `postNorm` residual += postNorm(FFN) in place.
  void add(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
           metal::MetalBuffer output, uint32_t rows, const PostNorm *postNorm = nullptr);
  // Joins the last added step: waits for its ANE evaluation and adds its output to the residual.
  // Applies post norm in place when present.
  void join(metal::CommandGraph &graph);
  // On M4 Pro, 52 Muse Glimmer layers took 4.5–4.7 s at 722–2,262 rows.
  // At 3,669 rows they took 5.0 s, versus about 1.65 s per fed step.
  static constexpr uint32_t kLayerSteps = 4;
  // Loads programs with constant ANE weights for commands of at least `leastSteps`, `ahead` layers at a time.
  // On failure, commands use fed weights again; shorter commands always use fed weights.
  // Throws std::invalid_argument for invalid layers or a share with no CPU units.
  void takeLayers(std::span<const SwiGluProjections> layers, std::unique_ptr<AneLayers> programs, uint32_t ahead = 2,
                  uint32_t leastSteps = kLayerSteps);
  // Whether `rows` uses loaded layer programs; determines how many layers the preceding command loads.
  [[nodiscard]] bool layersTake(uint32_t rows) const noexcept;
  // Additional allocated bytes for these layer programs beside the staging sets for `shares`.
  [[nodiscard]] static uint64_t layersBytes(std::span<const SwiGluProjections> layers, const ane_products::Source &programs, const Shares &shares);
  // Whether the command being encoded uses loaded layer programs.
  [[nodiscard]] bool throughLayers() const noexcept { return share_ == kLayerShare; }
  // Whether layer programs project attention outputs too. Each step hands off attention rows.
  // It joins output and adds the layer after the next mixer.
  // Each add joins the oldest step before its next mixer reads them.
  [[nodiscard]] bool rolls() const noexcept;
  void addOutput(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &attention, uint32_t rows);
  void joinOutput(metal::CommandGraph &graph, const metal::MetalBuffer &output);
  // Number of layer programs loaded; zero while parked, released, or idle.
  [[nodiscard]] uint32_t loadedLayers() const { return layerSteps_ ? layerSteps_->loaded() : 0; }
  // Sets the CPU attention share for long histories; applies from the next begin() and between commands.
  void setHistory(std::unique_ptr<HistoryShare> history);
  // The CPU attention share, or null.
  [[nodiscard]] HistoryShare *history() const noexcept { return history_.get(); }
  // Whether the CPU computes the target's attention gates (Shares::gate).
  [[nodiscard]] bool takesGates() const noexcept { return gateOutputs_ != 0; }
  // Runs layer `layer`'s attention gate on normalized bf16 rows. Returns the remaining input projection for the GPU.
  // Writes the bf16 gate output into its `packed` rows before they are read.
  [[nodiscard]] const Projection &addGate(metal::CommandGraph &graph, uint32_t layer,
                                          const metal::MetalBuffer &normalized, uint32_t rows);
  void joinGate(metal::CommandGraph &graph, const metal::MetalBuffer &packed);
  // Submits the command, then starts its evaluations; a submission that throws stops the split.
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  // After the command committed last completed: false if its ANE work failed, so that its outputs are unusable.
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});
  // Stops handing remaining work to the GPU, ANE, and CPU. Returns false for a single-step or nearly done command.
  // After success, remaining rows are unused; finish() returns true without judgment and gaveUp() is true.
  bool giveUp();
  [[nodiscard]] bool gaveUp() const noexcept { return gaveUp_; }

  // Between commands: unloads the program, not the split's memory. True once unloaded; a failure stops the split.
  [[nodiscard]] bool release();
  // Loads the program release() unloaded; one that does not load stops the split.
  void restore() noexcept;

  // Parks between commands and releases reusable surfaces, bindings, and rows; row scales and loaded program stay.
  // Accepts no commands until unpark(). Returns false if parked, stopped, or outstanding work may use the memory.
  // Throws std::logic_error during an uncommitted or unfinished command.
  [[nodiscard]] bool park();
  // Restores parked memory from the loan buffers and rebinds the program. Returns false if stopped or unable to run.
  [[nodiscard]] bool unpark() noexcept;
  [[nodiscard]] bool parked() const noexcept { return parked_; }
  // Number of buffer acquisitions, including construction. Loan holders rewrite retained data when this changes.
  [[nodiscard]] uint64_t turns() const noexcept { return turns_; }
  // Bytes park() returns to the system and unpark() reacquires outside the loan.
  [[nodiscard]] uint64_t memoryBytes() const noexcept { return madeBytes_; }

private:
  friend class ane_ffn::Measurement;

  // Channels, and the segments of the hidden inputs and of down's inputs the ANE takes.
  struct Shape final {
    uint32_t hidden = 0, intermediate = 0, layers = 0, gpu = 0, cpu = 0, ane = 0;
    std::vector<uint32_t> inputSegments, downSegments;
  };
  // The ANE's int8 weight rows by input segment, and their per-row scales.
  struct Weights final {
    std::vector<ane::Surface> gateUp, down;
    ane::Surface gateScale, upScale, downScale;
  };
  // Per-step rotated input rows as int8 segments, per-token scales, and partial down-projection output.
  struct StepRows final {
    std::vector<ane::Surface> inputs;
    ane::Surface tokenScale, partial;
  };
  // CPU int8 weights and per-step rows and partial down projection, in cpu::MatrixFfn order.
  struct CpuWeights final {
    metal::MetalBuffer gate, up, down, gateScale, upScale, downScale;
  };
  struct CpuRows final {
    metal::MetalBuffer input, partial;
  };
  // Each command rewrites step rows, optional post-norm zeros, and CPU gate inputs, scales, output, and weights.
  // Functions use their declared row stride. Four steps share storage for two steps.
  struct CpuGate final {
    metal::MetalBuffer weights, scale, input, tokenScale, output;
  };
  struct Memory final {
    metal::MetalBuffer signs, codes, zeros;
    // GPU partial FFN output stays per step until join. Steps share post-norm rows.
    // The next attention step writes those rows first. None for at most two steps or when the GPU has no share.
    std::vector<metal::MetalBuffer> parts;
    CpuGate gate;
    std::vector<StepRows> steps;
    uint32_t rows = 0; // the most of a step
    std::array<Weights, 2> sets;
    // For the CPU share, `cpuRows` values per channel row.
    std::vector<CpuRows> cpuSteps;
    std::array<CpuWeights, 2> cpuSets;
    uint32_t cpuRows = 0;
  };
  // An image tensor's plane0, plane1 and meta, as the ane_ffn kernels bind them, in groups of 32 inputs.
  struct Planes final {
    // Throws unless the planes hold all of the projection's weights.
    explicit Planes(const Projection &projection);
    std::array<metal::MetalBuffer, 3> buffers;
    uint32_t groups = 0, format = 0;
  };
  // In the order of a layer's planes.
  enum class Matrix : uint8_t { Gate, Up, Down };
  // Identifies whether the row scale belongs to ANE or CPU int8 rows.
  enum class Agent : uint8_t { Ane, Cpu };
  // Views of gate's and up's leading rows and of down's leading inputs.
  struct GpuPart final {
    Projection gate, up, down;
  };
  // What the functions read of the surface each step binds, of a width of 0 and the chunk's rows, or each weight set.
  struct Input final {
    std::string name;
    std::vector<const ane::Surface *> surfaces;
    uint32_t rows = 0, width = 0;
  };
  // The GPU's work alone, or with the ANE's evaluation between its packing and its join.
  enum class Parts : uint8_t { Gpu, Both };
  // Binding index for layer step `step` and weight set `set`.
  [[nodiscard]] static constexpr uint32_t bindingOf(uint32_t step, uint32_t set) noexcept { return 2 * step + set; }
  // By weight set and step.
  struct Evaluation final {
    uint32_t rows = 0;
    std::vector<ane::Program::Binding> bindings;
  };
  // Starts once the event reaches `ready`, and raises it to `done`.
  struct Job final {
    uint32_t evaluation, binding;
    uint64_t ready, done;
    uint32_t rows = 0;
    uint64_t cpuReady = 0, cpuDone = 0;
  };
  // `done` is none for the GPU's part alone; `residual` is the post norm's, where there is one.
  struct Join final {
    metal::MetalBuffer output;
    metal::MetalBuffer base; // what the ANE's part joins: `output`, or the residual where the GPU has no part
    uint32_t rows = 0, step = 0;
    uint64_t done = 0, cpuDone = 0;
    metal::MetalBuffer residual{};
    std::optional<NormWeights> postNorm{};
    std::optional<NextNorm> next{};
    // Layer whose loaded program product this joins; `done` is that layer's step completion event.
    std::optional<uint32_t> program{};
  };

  // What one kind of command uses, its functions ascending by rows.
  struct Share final {
    Shape shape;
    std::vector<GpuPart> layers;
    metal::MetalBuffer rowScales;
    std::vector<Evaluation> evaluations;
  };

  // Takes commands of any function's rows until setRows().
  AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
         Shares shares, std::function<bool()> interrupted, const std::array<std::vector<uint32_t>, 2> &functionRows,
         std::optional<bool> blocks = std::nullopt, End end = End::Residual,
         std::vector<metal::MetalBuffer> loan = {}, std::span<const AttentionGate> gates = {});
  [[nodiscard]] static Shape shapeOf(std::span<const SwiGluProjections> layers, uint32_t aneUnits, uint32_t cpuUnits);
  // Maximum step rows for `shares`.
  [[nodiscard]] static uint32_t mostStepRows(Shares shares) noexcept;
  // Steps with separately stored GPU rows in Memory::parts.
  [[nodiscard]] static uint32_t partSteps(const Shape &shape, Shares shares) noexcept;
  // plannedBytes() counts these allocations, and the constructor makes them.
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(const Shape &shape, Shares shares, End end, MakeBuffer &&buffer,
                                       MakeSurface &&surface);
  [[nodiscard]] static uint64_t rowScaleBytes(const Shape &shape);
  // Int8 row scales for every layer's attention gate, plus one layer's scales.
  [[nodiscard]] static uint64_t gateScaleBytes(const Shape &shape, uint32_t outputs);
  [[nodiscard]] metal::MetalBuffer gateScales(uint32_t layer) const;
  // Allocates memory for `shares`, writes constants, and binds every program evaluation to it.
  void allocateMemory(Shares shares);
  void bindMemory();
  void dropMemory();
  // Layer program steps use staging sets that no command through those programs reads or writes.
  void lendToLayers(AneLayerSteps &steps);
  // Whether stopped layer work may still write staging sets; while it can, the sets cannot take weights.
  [[nodiscard]] bool layersLinger() const { return layerSteps_ && !unfinished_ && !layerSteps_->settled(); }
  [[nodiscard]] static std::vector<Input> programInputs(const Shape &shape, const Memory &memory);
  [[nodiscard]] static std::string function(const Shape &shape, std::span<const Input> inputs,
                                            const ane::Surface &output, uint32_t rows, uint32_t rowBlock, uint32_t outputBlock,
                                            uint32_t outputGroups);
  [[nodiscard]] const Share &share() const;
  // The same values each time, of a normalized row's magnitude.
  static void fillNormalized(const metal::MetalBuffer &normalized);
  void encode(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
               metal::MetalBuffer output, uint32_t rows, Parts parts);
  // All int8 weights of a layer, or one half.
  enum class WeightPart : uint8_t { All, First, Second };
  void addWeights(metal::CommandGraph &graph, uint32_t layer, uint32_t set, WeightPart part) const;
  [[nodiscard]] metal::MetalBuffer rowScales(const Share &share, uint32_t layer, Matrix matrix, Agent agent) const;
  // Int8 row scales for every layer's weights assigned to `agent` in this share.
  void addRowScales(metal::CommandGraph &graph, const Share &share, Agent agent) const;
  // Starts `job` on the ANE and CPU through their handoffs; used for a gate job in the encoded command.
  struct GateJob final {
    uint64_t ready = 0, done = 0;
    uint32_t rows = 0;
  };
  void stageGate(metal::CommandGraph &graph, uint32_t layer);
  // Whether an evaluation or gate has been added but not committed.
  [[nodiscard]] bool encoding() const noexcept {
    return !jobs_.empty() || !pending_.empty() || !gateJobs_.empty() || pendingGate_.has_value();
  }
  // Largest relative error between computed attention gate outputs and their reference outputs.
  [[nodiscard]] double verifyGates(const PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden);
  void queue(const GateJob &job);
  // Whether the job's evaluations are given to the client immediately or held for feed_ to start.
  void queue(const Job &job, bool fed);
  // Drops evaluations still held by feed_ without starting them.
  void dropFeed() noexcept;
  // Cancels both handoffs' current command and stops the split.
  void cancel(const std::string &reason);
  // finish() without its log line and judgment; none if the command failed, which stops the split.
  [[nodiscard]] std::optional<ane::Handoff::Ran> completed();
  void warnStopped();
  void warnLayers();

  metal::MetalBackend &backend_;
  const Linear linear_;
  End end_;
  std::vector<metal::MetalBuffer> loan_;
  // Of the most units of the shares.
  Shape shape_;
  uint32_t stepRows_;
  Rows rows_;
  std::vector<std::array<Planes, 3>> planes_;
  Memory memory_;
  // Non-finite partial values or token scales read by ane_ffn_join set the status word.
  metal::MetalBuffer status_;
  // Current bytes charged to allocatedBytes_ and bytes charged after memory is made.
  uint64_t memoryBytes_ = 0, madeBytes_ = 0;
  uint64_t turns_ = 0;
  Shares memoryShares_;
  bool parked_ = false;
  uint32_t alone_ = 0; // the living Alone
  std::unique_ptr<ane::Program> program_;
  // Shares indexed by command kind, then by two-step stage; absent for unsupported kinds.
  std::array<std::optional<Share>, 3 + kMostStages> shares_;
  // Index and step state for the share whose ANE weights are loaded as constants.
  static constexpr size_t kLayerShare = 2 + kMostStages;
  std::unique_ptr<AneLayerSteps> layerSteps_;
  uint32_t leastLayerSteps_ = 2;
  Steps steps_ = Steps::One;
  size_t share_ = 0;
  // Of the command being encoded; `pending_` holds each step's add until join() encodes it.
  std::vector<Job> jobs_;
  uint32_t layersAdded_ = 0;
  uint32_t commandSteps_ = 1; // the steps of the command being encoded
  bool followed_ = false;     // by another, as begin() was told
  uint32_t stepsAdded_ = 0;   // the steps the layer added last has
  bool weightsLeft_ = false; // whether the second half of the next layer's weights is still to write
  // Unjoined steps in oldest-first order. Keep at most one pending so each joins before its next mixer reads its rows.
  std::deque<Join> pending_;
  // Evaluations beyond kMostInFlight for the last committed command; earlier completions start them.
  struct Fed; // an evaluation feed_ starts
  using Feed = ane::Feed<Fed>;
  std::shared_ptr<Feed> feed_;
  // GPU pacing for the last multi-step command, whether it was given up, and whether its last step finished.
  std::optional<metal::CommandPace> pace_;
  std::shared_ptr<std::atomic<bool>> unread_;
  bool gaveUp_ = false;
  // Of the command committed last; the rows are its evaluations' function rows over a layer.
  uint32_t committedLayers_ = 0, committedEvaluations_ = 0, committedRows_ = 0;
  ane_ffn::Breaker breaker_;
  ane_ffn::Pause pause_;
  Served served_;
  // A command committed jobs that finish() has not judged.
  bool unfinished_ = false;
  // From a release() that unloaded the program until restore().
  bool released_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  // CPU share and handoff. Retire the handoff first to release worker jobs before their buffers.
  // Matrix job memory outlives matrix_; handoff failure stops the split.
  std::vector<metal::MetalBuffer> matrixMemory_;
  std::unique_ptr<cpu::MatrixFfn> matrix_;
  std::optional<ane::Handoff> cpuHandoff_;
  // Per-layer attention gate planes and int8 row scales, staged layer weights, and jobs for the encoded command.
  uint32_t gateOutputs_ = 0;
  std::vector<AttentionGate> gates_;
  std::vector<Planes> gatePlanes_;
  metal::MetalBuffer gateScales_;
  std::optional<uint32_t> gateStaged_;
  std::optional<GateJob> pendingGate_;
  std::vector<GateJob> gateJobs_;
  // Separate event for gates requested inside an FFN job, so gate completion cannot pass the FFN job's done() event.
  std::optional<ane::Handoff> gateHandoff_;
  std::unique_ptr<HistoryShare> history_;
  // Destroyed first: it waits for the evaluations the ANE has not reported.
  ane::Handoff handoff_;
};

} // namespace splash::ops
