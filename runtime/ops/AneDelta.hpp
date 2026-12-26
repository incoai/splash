#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/HybridText.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// NemoChonk's delta input projection (WIDE_WIDTH -> GDP_PACKED_WIDTH) of a
// prompt chunk on the Neural Engine, while the GPU runs the router and routed
// experts of the same layer (--ane-delta, off by default).
//
// Per command: start(); per layer and chunk, begin() (the GPU stages the
// layer's weights in fp16, one of two sets, and the chunk's input, and signals
// the Neural Engine), the experts' work, join() (the GPU waits and lays the
// result into packed()); commit(); after the command completed, finish(). Any
// failure of the Neural Engine's work retires the split for the process: the
// GPU's waits pass, finish() says the results are unusable, and the caller
// runs the command again on the GPU.
class AneDelta final {
public:
  // What its Metal buffers take for chunks of `rows` rows.
  [[nodiscard]] static uint64_t plannedBytes(uint32_t rows) noexcept;
  // Whether the staging kernels read this projection: Q4_K or Q5_K rows, or
  // Q8_0 with bf16 scales, whole or in parts.
  [[nodiscard]] static bool supports(const TextMatrix &matrix) noexcept;

  // `layers` are the projections it takes, in the order a command runs them,
  // which outlive it. Chunks of exactly `rows` rows (a multiple of 32). Throws
  // if the Neural Engine does not take the program.
  AneDelta(metal::MetalBackend &backend, std::vector<const TextMatrix *> layers, uint32_t rows);
  AneDelta(const AneDelta &) = delete;
  AneDelta &operator=(const AneDelta &) = delete;

  // Whether the command being encoded takes one more chunk of `rows` rows.
  [[nodiscard]] bool takes(uint32_t rows) const;
  void start();
  // `ordinal` indexes the constructor's layers; `input` is [rows][WIDE_WIDTH] bf16.
  void begin(metal::CommandGraph &graph, uint32_t ordinal, const metal::MetalBuffer &input);
  void join(metal::CommandGraph &graph);
  // Encodes every layer's staging and both transposes, for a graph that only
  // prepares pipelines.
  void prepare(metal::CommandGraph &graph);
  // [rows][GDP_PACKED_WIDTH] bf16, where join() leaves the projection.
  [[nodiscard]] metal::MetalBuffer &packed() noexcept { return packed_; }
  // The experts' output while the split runs: the mixer and the shared FFN
  // after them would overwrite it where it usually lies.
  [[nodiscard]] metal::MetalBuffer &expertOut() noexcept { return expertOut_; }

  // Whether the graph being encoded holds evaluations, for commit() to start.
  [[nodiscard]] bool encoded() const noexcept { return !jobs_.empty(); }
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  // Whether a committed command's evaluations are not judged yet.
  [[nodiscard]] bool pending() const noexcept { return static_cast<bool>(completed_); }
  // Waits for the command to complete; false if its results are unusable.
  [[nodiscard]] bool finish();

  // The evaluations of commands finish() found sound.
  [[nodiscard]] uint64_t served() const noexcept { return served_; }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  // Test seam: the next evaluation fails to start.
  void failNext() noexcept { failNext_ = true; }

private:
  static constexpr uint32_t kBlocks = 2;
  // AneFfn::kMostInFlight: what the Neural Engine's client holds.
  static constexpr size_t kMostJobs = 126;
  // A job: evaluation `block` of weight set `set`, between two event values.
  struct Job final {
    uint32_t set, block;
    uint64_t ready, done;
  };
  void stage(metal::CommandGraph &graph, uint32_t ordinal);
  void transposeIn(metal::CommandGraph &graph, const metal::MetalBuffer &input) const;
  void transposeOut(metal::CommandGraph &graph) const;

  metal::MetalBackend &backend_;
  std::vector<const TextMatrix *> layers_;
  uint32_t rows_;
  ane::Surface input_;
  std::array<std::array<ane::Surface, kBlocks>, 2> weights_;
  std::array<ane::Surface, kBlocks> outputs_;
  metal::MetalBuffer packed_, expertOut_;
  std::unique_ptr<ane::Program> program_;
  std::array<std::array<std::unique_ptr<ane::Program::Binding>, kBlocks>, 2> bindings_;
  // The layer each weight set holds in the command being encoded.
  std::array<uint32_t, 2> staged_{};
  std::vector<Job> jobs_;
  uint64_t joinValue_ = 0, committed_ = 0, served_ = 0;
  std::shared_ptr<std::atomic<bool>> completed_;
  bool failNext_ = false;
  // Destroyed first: it waits for the evaluations the ANE has not reported.
  ane::Handoff handoff_;
};

} // namespace splash::ops
