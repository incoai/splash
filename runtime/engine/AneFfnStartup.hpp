#pragma once

#include "engine/MemoryPlan.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneFfnCalibration.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace splash::engine {

// Whether the prefill FFN's Neural Engine split may run, and the split a dev tool gives instead of calibrating one.
struct AneFfnSetting final {
  // Channel units multiplied by a layer program and the maximum command steps that run them.
  static constexpr uint32_t kLayerUnits = 36, kCommandSteps = 6;
  // The ANE takes the channel units nearest `share`, over chunks of `minimumRows` rows or more.
  struct Given final {
    double share = 0.0;
    uint32_t minimumRows = ops::AneFfn::kMinimumRows;
    // Share for a one-step command, which cannot overlap two steps; use `share` when there is no separate short-command
    // share.
    std::optional<double> shortShare = {};
  };
  bool enabled = true;
  std::optional<Given> given;
  bool recalibrate = false;
  // Channel units assigned to the CPU matrix units beside the ANE.
  uint32_t cpuUnits = 0;
  // Directory containing one model program per layer, each with `layerUnits` channel units; commands can run several
  // steps. Empty means unset.
  std::filesystem::path layers;
  uint32_t layerUnits = kLayerUnits;
  // Fraction of long-prompt history attended by the CPU in layers that see the full history.
  double history = 0.0;

  // Choose the fastest split through `directory`'s programs for Muse Glimmer 1.5 30B prompts: 39 units per layer on a
  // 20-GPU-core M4 Pro.
  [[nodiscard]] static AneFfnSetting throughLayers(std::filesystem::path directory,
                                                   bool matrixSupported = cpu::MatrixFfn::supported());

  // Throws for least rows without a share; a share of 0 runs the GPU alone.
  [[nodiscard]] static AneFfnSetting fromGiven(std::optional<double> share, std::optional<uint32_t> minimumRows);
};

// `error` is what AneFfn::verify returned.
struct AneFfnPrepared final {
  std::unique_ptr<ops::AneFfn> split;
  ops::ane_ffn::ChunkTimings chunks;
  double error = 0.0;
};

// The model's side of the split, as functions so that a test can stand in for it.
struct AneFfnModel final {
  bool dense = false;
  // Why the split does not take the model's FFN layers; empty when it does.
  std::string unsupported;
  // Why this Mac cannot run the split; none when it can.
  std::function<std::optional<std::string>()> unavailable;
  uint32_t units = 0, layers = 0;
  // Channel units assigned to the CPU matrix units.
  uint32_t cpuUnits = 0;
  // Maximum ANE units in memory lent by the draft; zero means none is lent.
  uint32_t lentUnits = 0;
  // Reserve one unit for the CPU, or for the GPU when no CPU units are assigned.
  [[nodiscard]] uint32_t mostAneUnits() const {
    const uint32_t most = units - std::max(cpuUnits, 1U);
    return lentUnits ? std::min(lentUnits, most) : most;
  }
  // Attention gate outputs assigned to the CPU beside the ANE; zero when the target has none.
  uint32_t cpuGate = 0;
  // Maximum command steps used by the split; more than two applies only to a given share, calibrated against two-step
  // commands.
  uint32_t steps = 2;
  uint32_t prefillRows = ops::AneFfn::kMaximumRows;
  // Whether short commands use their own shares.
  ops::AneFfn::End end = ops::AneFfn::End::Residual;
  std::function<uint64_t(uint32_t aneUnits)> plannedBytes;
  // Inclusive range of draft weight images lent to the split while it is timed or prepared, including when parked.
  // plannedBytes covers other memory.
  std::optional<std::pair<size_t, size_t>> lent;
  // Split chunk arena buffers backed by the lent images.
  std::vector<metal::MetalBuffer> splitArena;
  std::function<ops::ane_ffn::Timings(uint32_t most)> time;
  std::function<ops::ane_ffn::Timing(uint32_t aneUnits)> timeAt;
  std::function<AneFfnPrepared(ops::AneFfn::Shares shares, ops::AneFfn::Rows rows, bool timeChunks)> prepare;
  // This Mac's calibration of the split within `maxAneUnits` units; remember() is true once it is kept.
  std::function<std::optional<ops::ane_ffn::Calibration>(uint32_t maxAneUnits)> recall;
  std::function<bool(uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration)> remember;
  std::function<bool()> healthy;
};

// The context a start asks the split to leave: the user's, or the one a relaunched engine served. 0 tokens: none.
struct RequestedContext final {
  uint32_t tokens = 0;
  bool relaunch = false;
};

// How a start's split came out and why. Pending: finishAneFfn sets it up after the runtime's first full chunk.
struct AneFfnOutcome final {
  enum class Kind : uint8_t { Off, Unsupported, Refused, NoGain, Unavailable, Split, Pending };
  Kind kind = Kind::Off;
  std::string reason;
  // Served, and without the split. For a refused context, `context` is the most a split leaves.
  uint32_t context = 0, contextWithout = 0;
};

struct AneFfnSnapshot {
  // Stopped: the split stopped while serving, and the GPU runs alone until the engine restarts.
  enum class State : uint8_t { Off, Split, Stopped };
  State state = State::Off;
  std::string reason;
  double share = 0.0;
  uint32_t minimumRows = 0;
  uint64_t commands = 0, evaluations = 0;
  double aneMilliseconds = 0.0;
};

// The split and its memory plan, both none without one. A Pending start's plan holds `maxAneUnits` units.
struct AneFfnStart final {
  std::unique_ptr<ops::AneFfn> split;
  std::optional<EngineMemoryPlan> plan;
  AneFfnOutcome outcome;
  uint32_t maxAneUnits = 0;
  std::optional<ops::ane_ffn::Calibration> calibration;
  RequestedContext requested;
};

// Sets up a given split, else leaves it Pending for finishAneFfn. A failure leaves the GPU alone unless the start ends.
[[nodiscard]] AneFfnStart
startAneFfn(const AneFfnModel &model, const AneFfnSetting &setting, RequestedContext requested,
            const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory,
            const std::function<bool()> &cancelled);

// From the recalled calibration, or a new one where that was taken on a busier Mac. Fails as startAneFfn does.
struct AneFfnFinished final {
  std::unique_ptr<ops::AneFfn> split;
  AneFfnOutcome outcome;
};
[[nodiscard]] AneFfnFinished finishAneFfn(const AneFfnModel &model, const AneFfnStart &start,
                                          double prefillMilliseconds, const std::function<bool()> &cancelled,
                                          uint32_t prefillRows = ops::AneFfn::kMaximumRows);

template <class TargetVariant>
void applyAneLayers(const AneFfnSetting &setting, TargetVariant &target, uint32_t &prefillCheckpointTokens) {
  if (setting.layers.empty()) return;
  std::visit(
      [&](auto &layout) {
        if constexpr (requires { layout.splitPrefillSteps; }) {
          layout.splitPrefillSteps = AneFfnSetting::kCommandSteps;
          prefillCheckpointTokens =
              std::max(prefillCheckpointTokens, layout.splitPrefillSteps * layout.splitPrefillRows);
        }
      },
      target);
}

// Whether startAneFfn would find the split refused by the memory plan; times, sets up and logs nothing.
[[nodiscard]] bool aneFfnRefused(const AneFfnModel &model, const AneFfnSetting &setting,
                                 uint32_t requestedContextTokens,
                                 const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory);

} // namespace splash::engine
