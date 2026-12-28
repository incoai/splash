#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneFfnCalibration.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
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
  static constexpr uint32_t kProgramStep = 128, kMinimumRows = 512, kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  static_assert(kMaximumRows >= kMinimumRows && (kMaximumRows - kMinimumRows) % kProgramStep == 0,
                "the functions cover the chunks the split takes");
  // The least rows of a command run in two steps, so that each half fills the least function.
  static constexpr uint32_t kTwoStepRows = 2 * kMinimumRows;
  static_assert(kTwoStepRows <= kMaximumRows && (kTwoStepRows - kMinimumRows) / kProgramStep +
                                                        (kMaximumRows / 2 - kMinimumRows) / kProgramStep + 2 <=
                                                    15,
                "a program of both kinds holds at most the 15 functions Apple9 compiles");
  // The GPU part's down projection views leading inputs, which only the prefill residual tiles run.
  static_assert(kMinimumRows > kMaximumStagedRows, "the split's chunks run the prefill residual tiles");

  // A command runs as one step, or as two pipelined halves of its rows.
  enum class Steps : uint8_t { One, Two };
  // A post norm is nonlinear in the whole output, so it runs once join() has added the ANE's part.
  enum class End : uint8_t { Residual, PostNorm };
  // The queue depth of the ANE's client: a program with more evaluations in flight stalls on the next and fails.
  static constexpr uint32_t kMostInFlight = 127;
  // A command's last layer runs on the GPU alone.
  [[nodiscard]] static constexpr bool fits(uint32_t layers, Steps steps) noexcept {
    return layers && uint64_t{layers - 1} * (steps == Steps::Two ? 2 : 1) <= kMostInFlight;
  }
  // The ANE's units for each kind of command; 0 for a kind the split takes none of. Each of `programs` runs a part of
  // a step's units: two at once on the two Neural Engines of an Ultra, where one program would leave an engine idle.
  static constexpr uint32_t kMostPrograms = 2;
  static_assert(2 * kMostPrograms <= ane::Handoff::kLanes, "each program of each step has a lane");
  struct Shares final {
    uint32_t oneStep = 0, twoSteps = 0, programs = 1;
    [[nodiscard]] uint32_t most() const noexcept { return oneStep > twoSteps ? oneStep : twoSteps; }
    [[nodiscard]] uint32_t steps() const noexcept { return twoSteps ? 2 : 1; }
    [[nodiscard]] uint32_t stepRows() const noexcept { return twoSteps ? kMaximumRows / 2 : kMaximumRows; }
  };
  // The least rows of a command taken in one step, and in two; 0 for a kind the split takes none of.
  struct Rows final {
    uint32_t oneStep = 0, twoSteps = 0;
  };

  // Compiles and loads until `interrupted` (ane::Interrupted). `blocks` overrides whether gate and up run in blocks.
  AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
         Shares shares, Rows rows, std::function<bool()> interrupted, std::optional<bool> blocks = std::nullopt,
         End end = End::Residual);
  AneFfn(const AneFfn &) = delete;
  AneFfn &operator=(const AneFfn &) = delete;

  // Why the split does not take `layers`, or null when it does.
  [[nodiscard]] static const char *unsupported(std::span<const SwiGluProjections> layers);
  // A simdgroup per run of whole input blocks of a row; 0 for a hidden size the split does not take.
  [[nodiscard]] static uint32_t rotateThreads(uint32_t hidden) noexcept;
  // The ANE takes from one to all but one of these units.
  [[nodiscard]] static uint32_t units(std::span<const SwiGluProjections> layers);
  // Some Neural Engine compilers refuse a dimension past 16,384; a program's channels are the only one the share sets.
  static constexpr uint32_t kMostAneChannels = 16384;
  // The most of `units` the ANE takes within kMostAneChannels a program, all but one at most.
  [[nodiscard]] static uint32_t limitedUnits(uint32_t units, uint32_t programs = 1) noexcept;
  [[nodiscard]] static uint64_t plannedBytes(std::span<const SwiGluProjections> layers, Shares shares,
                                             End end = End::Residual);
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
    double milliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // The functions' largest error, and the milliseconds they took the Neural Engine.
  struct Verified final {
    double error = 0.0, milliseconds = 0.0;
  };
  // Checks every function against the GPU alone, overwriting `ffn` and `hidden`.
  // Throws ane::Refused, which stops the split, if an error passes its bound or the ANE's work fails.
  [[nodiscard]] Verified verify(std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                                const std::array<metal::MetalBuffer, 2> &hidden);

  // False while the split pauses and once it stopped.
  [[nodiscard]] bool splits(uint32_t rows) const;
  [[nodiscard]] Steps steps(uint32_t rows) const noexcept;
  [[nodiscard]] uint32_t firstStepRows(uint32_t rows) const;
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  // False once the split stopped.
  bool begin(Steps steps);
  // Each step adds its layers in order from layer 0, the steps of a layer in turn, and joins each before its next.
  // output = residual + FFN, or with `postNorm` residual += postNorm(FFN) in place.
  void add(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
           metal::MetalBuffer output, uint32_t rows, const PostNorm *postNorm = nullptr);
  // Joins a step of the command, if not joined: waits for its ANE evaluation and adds its part to the output.
  void join(metal::CommandGraph &graph, uint32_t step = 0);
  // Submits the command, then starts its evaluations; a submission that throws stops the split.
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  // After the command committed last completed: false if its ANE work failed, so that its outputs are unusable.
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

  // Between commands: unloads the program, not the split's memory. True once unloaded; a failure stops the split.
  [[nodiscard]] bool release();
  // Loads the program release() unloaded; one that does not load stops the split.
  void restore() noexcept;

private:
  friend class ane_ffn::Measurement;

  // Channels, and the segments of the hidden inputs and of down's inputs the ANE takes. Its channels are the FFN's
  // [gpu, intermediate), or a program's part of them.
  struct Shape final {
    uint32_t hidden = 0, intermediate = 0, layers = 0, gpu = 0, ane = 0;
    std::vector<uint32_t> inputSegments, downSegments;
  };
  // The ANE's int8 weight rows by input segment, and their per-row scales.
  struct Weights final {
    std::vector<ane::Surface> gate, up, down;
    ane::Surface gateScale, upScale, downScale;
  };
  // The programs read the same inputs, and each writes a partial of its own.
  struct StepSurfaces final {
    std::vector<ane::Surface> inputs;
    ane::Surface tokenScale;
    std::vector<ane::Surface> partials;
  };
  // A join that reads a value that is not finite sets `status`. The GPU's part adds to `zeros` where a post norm
  // follows. Each step has surfaces of its own, as its evaluation overlaps the other's join.
  struct Memory final {
    metal::MetalBuffer signs, codes, status, zeros;
    std::vector<StepSurfaces> steps;
    // By program.
    std::vector<std::array<Weights, 2>> sets;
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
  // Views of gate's and up's leading rows and of down's leading inputs.
  struct GpuPart final {
    Projection gate, up, down;
  };
  // What the functions read of the surface each step binds, of a width of 0 and the chunk's rows, or each weight set.
  struct Input final {
    std::string name;
    std::array<const ane::Surface *, 2> surfaces;
    uint32_t rows = 0, width = 0;
  };
  // The GPU's work alone, or with the ANE's evaluation between its packing and its join.
  enum class Parts : uint8_t { Gpu, Both };
  // By weight set and step.
  struct Evaluation final {
    uint32_t rows = 0;
    std::array<std::vector<ane::Program::Binding>, 2> bindings;
  };
  // Starts once its lane's event reaches `ready`, and raises it to `done`.
  struct Job final {
    uint32_t program, evaluation, set, step;
    uint64_t ready, done;
  };
  // `done` holds a value a program, none for the GPU's part alone; `residual` is the post norm's, where there is one.
  struct Join final {
    metal::MetalBuffer output;
    uint32_t rows = 0;
    std::vector<uint64_t> done;
    metal::MetalBuffer residual{};
    std::optional<NormWeights> postNorm{};
  };

  // A program's part of a share, its functions ascending by rows.
  struct Part final {
    Shape shape;
    metal::MetalBuffer rowScales;
    std::vector<Evaluation> evaluations;
  };
  // What one kind of command uses.
  struct Share final {
    Shape shape;
    std::vector<GpuPart> layers;
    std::vector<Part> parts;
  };

  // Takes commands of any function's rows until setRows().
  AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
         Shares shares, std::function<bool()> interrupted, const std::array<std::vector<uint32_t>, 2> &functionRows,
         std::optional<bool> blocks = std::nullopt, End end = End::Residual);
  [[nodiscard]] static Shape shapeOf(std::span<const SwiGluProjections> layers, uint32_t aneUnits);
  // The share's channels divided among the programs, the last channels first as ane_ffn_descending orders them; a share
  // of fewer units than programs leaves the last programs none.
  [[nodiscard]] static std::vector<Shape> partsOf(const Shape &shape, uint32_t programs);
  // plannedBytes() counts these allocations, and the constructor makes them.
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(std::span<const Shape> parts, End end, uint32_t steps, uint32_t stepRows,
                                       MakeBuffer &&buffer, MakeSurface &&surface);
  [[nodiscard]] static uint64_t rowScaleBytes(const Shape &shape);
  [[nodiscard]] static std::vector<Input> programInputs(const Shape &shape, const Memory &memory, uint32_t program);
  [[nodiscard]] static std::string function(const Shape &shape, std::span<const Input> inputs,
                                            const ane::Surface &output, uint32_t rows, bool blocks);
  [[nodiscard]] const Share &share() const;
  // The same values each time, of a normalized row's magnitude.
  static void fillNormalized(const metal::MetalBuffer &normalized);
  Join &encode(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
               metal::MetalBuffer output, uint32_t rows, Parts parts);
  void addPack(metal::CommandGraph &graph, const metal::MetalBuffer &normalized, uint32_t rows, uint32_t step) const;
  void addWeights(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const;
  [[nodiscard]] metal::MetalBuffer rowScales(const Part &part, uint32_t layer, Matrix matrix) const;
  // Each program of each step has a lane of the handoff.
  [[nodiscard]] static constexpr uint32_t lane(uint32_t step, uint32_t program) noexcept {
    return step * kMostPrograms + program;
  }
  void queue(const Job &job);
  // finish() without its log line and judgment; none if the command failed, which stops the split.
  [[nodiscard]] std::optional<ane::Handoff::Ran> completed();
  void warnStopped();

  metal::MetalBackend &backend_;
  const Linear linear_;
  End end_;
  // Of the most units of the shares.
  Shape shape_;
  uint32_t stepRows_;
  Rows rows_;
  std::vector<std::array<Planes, 3>> planes_;
  Memory memory_;
  std::vector<std::unique_ptr<ane::Program>> programs_;
  // None for a kind the split takes none of.
  std::array<std::optional<Share>, 2> shares_;
  Steps steps_ = Steps::One;
  // Of the command being encoded; `pending_` holds each step's add until join() encodes it.
  std::vector<Job> jobs_;
  uint32_t layersAdded_ = 0, layersStaged_ = 0;
  std::array<std::optional<Join>, 2> pending_;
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
  // Destroyed first: it waits for the evaluations the ANE has not reported.
  ane::Handoff handoff_;
};

} // namespace splash::ops
