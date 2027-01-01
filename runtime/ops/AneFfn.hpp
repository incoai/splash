#pragma once

#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneSplit.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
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

// A prefill command's dense FFN split by intermediate channel between the GPU and the Neural Engine.
class AneFfn final : public AneSplit {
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
  // A command's last layer runs on the GPU alone.
  [[nodiscard]] static constexpr bool fits(uint32_t layers, Steps steps) noexcept {
    return layers && uint64_t{layers - 1} * (steps == Steps::Two ? 2 : 1) <= kMostInFlight;
  }
  // The ANE's units for each kind of command; 0 for a kind the split takes none of.
  struct Shares final {
    uint32_t oneStep = 0, twoSteps = 0;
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
  ~AneFfn() override { settle(); }
  [[nodiscard]] AneFfn *ffn() noexcept override { return this; }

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
  // The functions' rows, ascending, by kind of command; splits of the same shares run the same program.
  [[nodiscard]] static std::array<std::vector<uint32_t>, 2> programRows(Shares shares);
  // Tells calibrations apart by the layers' shapes and formats and by the Int8Activations of `linear`.
  [[nodiscard]] static std::string calibrationKey(std::span<const SwiGluProjections> layers, const Linear &linear);

  // The fraction of intermediate channels the ANE takes; 0 for a kind the split takes none of.
  [[nodiscard]] double share(Steps steps) const noexcept;
  [[nodiscard]] double largestShare() const noexcept override { return std::max(share(Steps::One), share(Steps::Two)); }
  [[nodiscard]] uint32_t minimumRows() const noexcept override;
  [[nodiscard]] uint32_t mostRows() const noexcept override { return kMaximumRows; }
  [[nodiscard]] const Rows &rows() const noexcept { return rows_; }
  // Throws std::invalid_argument for rows its shares and functions do not hold.
  void setRows(Rows rows);

  // The functions' largest error, and the milliseconds they took the Neural Engine.
  struct Verified final {
    double error = 0.0, milliseconds = 0.0;
  };
  // Checks every function against the GPU alone, overwriting `ffn` and `hidden`.
  // Throws ane::Refused, which stops the split, if an error passes its bound or the ANE's work fails.
  [[nodiscard]] Verified verify(std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                                const std::array<metal::MetalBuffer, 2> &hidden);

  [[nodiscard]] Steps steps(uint32_t rows) const noexcept;
  [[nodiscard]] uint32_t firstStepRows(uint32_t rows) const override;

  bool begin(uint32_t rows) override { return begin(steps(rows)); }
  bool begin(Steps steps);
  // Each step adds its layers in order from layer 0, the steps of a layer in turn, and joins each before its next.
  // output = residual + FFN, or with `postNorm` residual += postNorm(FFN) in place.
  void add(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
           metal::MetalBuffer output, uint32_t rows, const PostNorm *postNorm = nullptr);
  // Joins a step of the command, if not joined: waits for its ANE evaluation and adds its part to the output.
  void join(metal::CommandGraph &graph, uint32_t step = 0);

private:
  friend class ane_ffn::Measurement;

  // Channels, and the segments of the hidden inputs and of down's inputs the ANE takes.
  struct Shape final {
    uint32_t hidden = 0, intermediate = 0, layers = 0, gpu = 0, ane = 0;
    std::vector<uint32_t> inputSegments, downSegments;
  };
  // The ANE's int8 weight rows by input segment, and their per-row scales.
  struct Weights final {
    std::vector<ane::Surface> gate, up, down;
    ane::Surface gateScale, upScale, downScale;
  };
  struct StepSurfaces final {
    std::vector<ane::Surface> inputs;
    ane::Surface tokenScale, partial;
  };
  // A join that reads a value that is not finite sets `status`. The GPU's part adds to `zeros` where a post norm
  // follows. Each step has surfaces of its own, as its evaluation overlaps the other's join.
  struct Memory final {
    metal::MetalBuffer signs, codes, status, zeros;
    std::vector<StepSurfaces> steps;
    std::array<Weights, 2> sets;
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
  // `done` is none for the GPU's part alone; `residual` is the post norm's, where there is one.
  struct Join final {
    metal::MetalBuffer output;
    uint32_t rows = 0;
    uint64_t done = 0;
    metal::MetalBuffer residual{};
    std::optional<NormWeights> postNorm{};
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
         std::optional<bool> blocks = std::nullopt, End end = End::Residual);
  [[nodiscard]] static Shape shapeOf(std::span<const SwiGluProjections> layers, uint32_t aneUnits);
  // plannedBytes() counts these allocations, and the constructor makes them.
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(const Shape &shape, End end, uint32_t steps, uint32_t stepRows,
                                       MakeBuffer &&buffer, MakeSurface &&surface);
  [[nodiscard]] static uint64_t rowScaleBytes(const Shape &shape);
  [[nodiscard]] static std::vector<Input> programInputs(const Shape &shape, const Memory &memory);
  [[nodiscard]] static std::string function(const Shape &shape, std::span<const Input> inputs,
                                            const ane::Surface &output, uint32_t rows, bool blocks);
  [[nodiscard]] const Share &share() const;
  // The same values each time, of a normalized row's magnitude.
  static void fillNormalized(const metal::MetalBuffer &normalized);
  Join &encode(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
               metal::MetalBuffer output, uint32_t rows, Parts parts);
  void addPack(metal::CommandGraph &graph, const metal::MetalBuffer &normalized, uint32_t rows, uint32_t step) const;
  void addWeights(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const;
  [[nodiscard]] metal::MetalBuffer rowScales(const Share &share, uint32_t layer, Matrix matrix) const;
  void requireJoined() const override;

  const Linear linear_;
  End end_;
  // Of the most units of the shares.
  Shape shape_;
  uint32_t stepRows_;
  Rows rows_;
  std::vector<std::array<Planes, 3>> planes_;
  Memory memory_;
  // None for a kind the split takes none of.
  std::array<std::optional<Share>, 2> shares_;
  Steps steps_ = Steps::One;
  // Of the command being encoded; `pending_` holds each step's add until join() encodes it.
  uint32_t layersStaged_ = 0;
  std::array<std::optional<Join>, ane::Handoff::kLanes> pending_;
};

} // namespace splash::ops
