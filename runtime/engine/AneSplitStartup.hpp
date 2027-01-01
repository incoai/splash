#pragma once

#include "engine/MemoryPlan.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneFfnCalibration.hpp"
#include "ops/AneMixers.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace splash::engine {

// Whether the prefill's Neural Engine split may run, and the FFN's split a dev tool gives instead of calibrating one.
struct AneSplitSetting final {
  // The ANE takes the channel units nearest `share`, over chunks of `minimumRows` rows or more; of a MoE target's mixers
  // all, whatever the share, untimed.
  struct Given final {
    double share = 0.0;
    uint32_t minimumRows = ops::AneFfn::kMinimumRows;
  };
  bool enabled = true;
  std::optional<Given> given;
  bool recalibrate = false;

  // Throws for least rows without a share; a share of 0 runs the GPU alone.
  [[nodiscard]] static AneSplitSetting fromGiven(std::optional<double> share, std::optional<uint32_t> minimumRows);
};

struct AneFfnPrepared final {
  std::unique_ptr<ops::AneFfn> split;
  ops::ane_ffn::ChunkTimings chunks;
  ops::AneFfn::Verified verified;
};

// The model's side of the split, as functions so that a test can stand in for it.
struct AneFfnModel final {
  bool dense = false;
  // Why the split does not take the model's FFN layers; empty when it does.
  std::string unsupported;
  // Why this Mac cannot run the split; none when it can.
  std::function<std::optional<std::string>()> unavailable;
  uint32_t units = 0, layers = 0;
  std::function<uint64_t(uint32_t aneUnits)> plannedBytes;
  std::function<ops::ane_ffn::Timings(uint32_t most)> time;
  // The full chunk's milliseconds a layer on the GPU alone, as time() has it.
  std::function<double()> timeAlone;
  std::function<ops::ane_ffn::Timing(uint32_t aneUnits)> timeAt;
  std::function<AneFfnPrepared(ops::AneFfn::Shares shares, ops::AneFfn::Rows rows, bool timeChunks)> prepare;
  // This Mac's calibration of the split within `maxAneUnits` units; remember() is true once it is kept.
  std::function<std::optional<ops::ane_ffn::Calibration>(uint32_t maxAneUnits)> recall;
  std::function<bool(uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration)> remember;
  std::function<bool()> healthy;
};

struct AneMixersPrepared final {
  std::unique_ptr<ops::AneMixers> split;
  double error = 0.0;
  // Whether it takes the mixers' output projections too.
  bool outputs = false;
};
// Who projects a timed command's mixers' inputs and outputs: the GPU, or the Neural Engine the inputs alone, or both.
enum class AneMixersForm : uint8_t { Alone, Inputs, Outputs };

// The same of the mixers' split, of a target whose layers may take turns.
struct AneMixersModel final {
  // The input projections of its mixers; 0 for a target without the split.
  uint32_t layers = 0;
  std::string unsupported;
  std::function<std::optional<std::string>()> unavailable;
  uint64_t plannedBytes = 0;
  // With `share` of each input projection's columns, and the output projections too where asked and supported.
  std::function<AneMixersPrepared(double share, bool outputs)> prepare;
  // The GPU's milliseconds over a command of `rows` rows in the first `layers` layers.
  std::function<double(uint32_t rows, uint32_t layers, ops::AneMixers *split, AneMixersForm form)> time;
  // Leaves the split `share` of each input projection's columns, and the GPU the rest.
  // With `trial` layers, only for timing the pair of chunks in that many first ones; 0 serves, checked as prepare()
  // checks, and returns its error.
  std::function<double(ops::AneMixers *split, double share, uint32_t trial)> give;
  std::function<std::optional<ops::ane_ffn::Calibration>()> recall;
  std::function<bool(const ops::ane_ffn::Calibration &calibration)> remember;
  std::function<bool()> healthy;
};

// The context a start asks the split to leave: the user's, or the one a relaunched engine served. 0 tokens: none.
struct RequestedContext final {
  uint32_t tokens = 0;
  bool relaunch = false;
};

// How a start's split came out and why. Pending: finishAneFfn sets it up after the runtime's first full chunk.
struct AneSplitOutcome final {
  enum class Kind : uint8_t { Off, Unsupported, Refused, NoGain, Unavailable, Split, Pending };
  Kind kind = Kind::Off;
  std::string reason;
  // Served, and without the split. For a refused context, `context` is the most a split leaves.
  uint32_t context = 0, contextWithout = 0;
};

struct AneSplitSnapshot {
  // Stopped: the split stopped while serving, and the GPU runs alone until the engine restarts.
  enum class State : uint8_t { Off, Split, Stopped };
  State state = State::Off;
  std::string reason;
  double share = 0.0;
  uint32_t minimumRows = 0;
  uint64_t commands = 0, evaluations = 0;
  double aneMilliseconds = 0.0;
  // What the split shares: "ffn" or "mixers", empty without one.
  std::string_view work{};
};

// The split and its memory plan, both none without one. A Pending start's plan holds `maxAneUnits` units.
struct AneSplitStart final {
  std::unique_ptr<ops::AneSplit> split;
  std::optional<EngineMemoryPlan> plan;
  AneSplitOutcome outcome;
  uint32_t maxAneUnits = 0;
  std::optional<ops::ane_ffn::Calibration> calibration;
  RequestedContext requested;
  // The least rows given with a share, for a split of the mixers.
  std::optional<uint32_t> givenRows;
};

// Sets up a given split, else leaves it Pending for finishAneFfn. A failure leaves the GPU alone unless the start ends.
[[nodiscard]] AneSplitStart
startAneFfn(const AneFfnModel &model, const AneSplitSetting &setting, RequestedContext requested,
            const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory,
            const std::function<bool()> &cancelled);

// From the recalled calibration, or a new one where that was taken on a busier Mac. Fails as startAneFfn does.
struct AneSplitFinished final {
  std::unique_ptr<ops::AneSplit> split;
  AneSplitOutcome outcome;
};
[[nodiscard]] AneSplitFinished finishAneFfn(const AneFfnModel &model, const AneSplitStart &start,
                                          double prefillMilliseconds, const std::function<bool()> &cancelled);

// Leaves the mixers' split Pending for finishAneMixers where the plan with it runs as many requests at once, and holds
// the context asked for. Two starts in a row without a gain, or refused, leave the GPU alone.
[[nodiscard]] AneSplitStart
startAneMixers(const AneMixersModel &model, const AneSplitSetting &setting, RequestedContext requested,
               const std::function<EngineMemoryPlanResult(uint64_t splitBytes)> &planMemory);
// As remembered, or timed: real commands of a prompt's first layers, with the split and on the GPU alone.
// `prefillMilliseconds` are a full chunk's on the GPU alone. Fails as startAneFfn does.
[[nodiscard]] AneSplitFinished finishAneMixers(const AneMixersModel &model, const AneSplitStart &start,
                                               double prefillMilliseconds, const std::function<bool()> &cancelled);

// Whether startAneFfn would find the split refused by the memory plan; times, sets up and logs nothing.
[[nodiscard]] bool aneFfnRefused(const AneFfnModel &model, const AneSplitSetting &setting,
                                 uint32_t requestedContextTokens,
                                 const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory);

} // namespace splash::engine
