#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "ane/Window.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/AneLayers.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// Runs each layer's Neural Engine programs beside GPU work. The Neural Engine computes gate and up products, then the
// down product; the GPU turns and joins rows between them. Each step owns a reusable input, partial, and intermediate
// buffer. Steps use separate places so a later step can run while an earlier down product is in flight. The attention
// output projection uses its own input and partial buffers and joins in submission order. A window loads programs ahead
// of the command. The command must keep borrowed buffers alive until its work completes.
class AneLayerSteps final {
public:
  struct Options final {
    // Maximum steps in one command; each step has an input and partial surface.
    uint32_t steps = 0;
    // Steps reuse place `step % places`; a place is reused only after its previous down product finishes.
    uint32_t places = 2;
    uint32_t ahead = 2;
  };
  AneLayerSteps(metal::MetalBackend &backend, std::unique_ptr<AneLayers> layers, Options options,
                std::chrono::nanoseconds bound);
  // Returns planned program memory for `source`, using `loan` bytes per buffer where available.
  [[nodiscard]] static uint64_t plannedBytes(const ane_products::Source &source, uint32_t layers, const Options &options,
                                             std::span<const uint64_t> loan = {});
  // Uses whole pages of `loan` for step buffers when available. No command may use those pages concurrently. Remaining
  // buffers use owned memory. Call before starting a command.
  void take(std::span<const metal::MetalBuffer> loan);
  // Returns borrowed buffers between commands, at rest() or settled(). No layer stays loaded until the next take().
  void drop();
  ~AneLayerSteps();

  [[nodiscard]] const AneLayers &layers() const noexcept { return *layers_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] const ane::Surface &input(uint32_t step) const { return memory_.steps.at(step).input; }
  [[nodiscard]] const ane::Surface &partial(uint32_t step) const { return memory_.steps.at(step).partial; }
  [[nodiscard]] const metal::MetalBuffer &middle(uint32_t step) const { return memory_.steps.at(step).middle; }
  [[nodiscard]] metal::MetalBuffer downScale(uint32_t layer) { return layers_->scales(layer, AneLayers::Matrix::Down); }

  [[nodiscard]] bool retired() const { return products_.retired() || down_.retired() || outputs_.retired(); }
  [[nodiscard]] std::string reason() const;
  // Loads programs for the first `ahead` layers.
  void wake() {
    if (!memory_.steps.empty()) window_->wake();
  }
  // Begins a command; steps must be added in layer order.
  void begin();
  // Adds a step after the command writes its input and per-row `tokenScale`. Returns the down-product event; join()
  // waits for it before `partial()` or `middle()` is read.
  [[nodiscard]] uint64_t add(metal::CommandGraph &graph, uint32_t layer, uint32_t step, uint32_t rows,
                             metal::MetalBuffer tokenScale);
  void join(metal::CommandGraph &graph, uint64_t done) const { graph.wait(down_.done(), done); }

  // Returns the source row count for the smallest function that holds `rows`.
  [[nodiscard]] uint32_t functionRows(uint32_t rows) const { return layers_->source().rows()[functionOf(rows)]; }

  [[nodiscard]] bool outputs() const noexcept { return outputInputs_ != 0; }
  // Adds `rows` bf16 attention rows, rotated into int8 `codes`. At most kOutputPlaces may be pending; joins consume
  // them in submission order.
  static constexpr uint32_t kOutputPlaces = 2;
  void addOutput(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &attention,
                 const metal::MetalBuffer &codes, uint32_t rows);
  // Waits for the oldest output projection and writes bf16 rows. Sets `status` if a result is not finite.
  void joinOutput(metal::CommandGraph &graph, metal::MetalBuffer output, metal::MetalBuffer status);
  // Starts queued work after command submission. Does not throw for Neural Engine or GPU faults. `followed` starts
  // loading the next command's first layers while this command's last layers run.
  void start(bool followed);
  // After command completion, returns Neural Engine run time, or no value if work failed. With `discard`, also handles
  // work no longer needed. On return, work has stopped unless idle() is false because the Neural Engine was given up
  // on.
  [[nodiscard]] std::optional<ane::Handoff::Ran> finish(bool discard = false);
  void giveUp();
  // Retires this object after the current command finishes; it accepts no further commands.
  void retire(const std::string &reason);
  // Cancels a command that has not been submitted.
  void cancel(const std::string &reason);
  [[nodiscard]] uint32_t loaded() const { return window_->loadedPrograms(); }
  [[nodiscard]] bool idle() const { return products_.idle() && down_.idle() && outputs_.idle(); }
  // True when every Neural Engine job has reported completion.
  [[nodiscard]] bool settled() const { return idle() && !turnsLost_; }
  // True when the Neural Engine is idle and every GPU turn has completed.
  void rest();

private:
  struct Step final {
    ane::Surface input, partial;
    metal::MetalBuffer middle;
  };
  struct Place final {
    ane::Surface products;
    metal::MetalBuffer gate, up, peaks;
    std::vector<ane::Surface> turned;
  };
  struct Bound final {
    std::vector<ane::Program::Binding> products, down, outputs;
  };
  struct Job final {
    uint32_t layer, step, rows;
    uint64_t packed, turned, done;
    metal::MetalBuffer tokenScale;
  };
  struct OutputPlace final {
    ane::Surface input, partial;
    metal::MetalBuffer tokenScale;
  };
  struct OutputJob final {
    uint32_t layer, place, rows;
    uint64_t packed, done;
  };
  struct Memory final {
    std::vector<Step> steps;
    std::vector<Place> places;
    std::vector<OutputPlace> outputs; // none without the projection
    metal::MetalBuffer outputCodes;
  };
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(const ane_products::Source &source, const Options &options, MakeBuffer &&buffer,
                                       MakeSurface &&surface);
  [[nodiscard]] uint32_t functionOf(uint32_t rows) const;
  struct Fed;
  struct Pass;
  void bind(uint32_t layer);
  void queue(const Job &job, bool products, uint64_t ready, uint64_t done, uint32_t turns);
  void queue(const OutputJob &job);
  [[nodiscard]] ane::Handoff::Report reporting(uint32_t layer, bool output, ane::Handoff::Report report);
  void clearJobs() noexcept;
  void submitTurn(const Job &job, uint64_t product, uint64_t freed);

  metal::MetalBackend &backend_;
  const Options options_;
  std::unique_ptr<AneLayers> layers_;
  uint32_t channels_ = 0;
  uint64_t allocatedBytes_ = 0, memoryBytes_ = 0; // memoryBytes_ of them memory_'s
  metal::MetalBuffer signs_;
  Memory memory_;
  std::vector<uint32_t> downWidths_;
  std::vector<Bound> bound_;
  ane::Handoff products_, down_;
  std::vector<Job> jobs_;
  metal::MetalBuffer outputSigns_;
  uint32_t outputInputs_ = 0, outputRows_ = 0; // its shape
  ane::Handoff outputs_;
  std::vector<OutputJob> outputJobs_;
  size_t outputsJoined_ = 0; // of outputJobs_
  std::shared_ptr<Pass> pass_;
  std::string failure_;
  bool turnsLost_ = false; // a turn of the GPU's did not end in time
  std::shared_ptr<ane::Window> window_;
};

} // namespace splash::ops
