#include "engine/AneFfnStartup.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "ane/Program.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::engine {
namespace {

namespace ane_ffn = ops::ane_ffn;
using Calibration = ane_ffn::Calibration;
using Kind = AneFfnOutcome::Kind;

// How much longer a recalled calibration's mixer may read than this start's before the start calibrates again.
constexpr double kBusier = 0.1;
// The least units a calibrated split may take, as calibration times two shares.
constexpr uint32_t kCalibratedUnits = 2;

std::string grouped(uint32_t tokens) {
  std::string digits = std::to_string(tokens);
  for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
  return digits;
}

uint32_t contextOf(const EngineMemoryPlanResult &result) {
  return result.plan ? result.plan->maximumContextTokens() : 0;
}

// Why the split does not run on `model`, whatever the memory plan holds; none when it may run.
std::optional<std::pair<Kind, std::string>> notRunning(const AneFfnModel &model, const AneFfnSetting &setting) {
  if (!model.dense) return std::pair{Kind::Unsupported, std::string("the target's FFN layers are not all dense")};
  if (!setting.enabled) return std::pair{Kind::Off, std::string("as given")};
  if (!model.unsupported.empty()) return std::pair{Kind::Unsupported, model.unsupported};
  if (!setting.given && model.units <= kCalibratedUnits)
    return std::pair{Kind::Unsupported, std::string("its FFN has too few channels to calibrate a split")};
  if (std::optional<std::string> reason = model.unavailable()) return std::pair{Kind::Unsupported, std::move(*reason)};
  return std::nullopt;
}

// Asked for neither a share nor a context: half of the units, as few gain nothing, and half the GPU alone's context.
struct Least final {
  uint32_t units, context;
};
Least leastOf(const AneFfnModel &model, const AneFfnSetting &setting, uint32_t requestedTokens, uint32_t without) {
  if (setting.given)
    return {std::min(ane_ffn::nearestUnits(setting.given->share, model.units), model.mostAneUnits()),
            std::max<uint32_t>(requestedTokens, 1)};
  if (requestedTokens) return {kCalibratedUnits, requestedTokens};
  return {std::min(std::max(kCalibratedUnits, model.units / 2), model.mostAneUnits()),
          std::max<uint32_t>((without + 1) / 2, 1)};
}

// Logs nothing for a model not all dense, or for a context refused the GPU alone too, which the start reports.
void logOutcome(const AneFfnOutcome &outcome, const AneFfnModel &model, const AneFfnSetting &setting,
                RequestedContext requested) {
  const std::string context = !requested.tokens && outcome.context != outcome.contextWithout
                                  ? "; context " + grouped(outcome.context) + " tokens (" +
                                        grouped(outcome.contextWithout) + " with --disable-ane)"
                                  : "";
  switch (outcome.kind) {
  case Kind::Off:
    if (model.dense && model.unsupported.empty()) logLine("The GPU runs the prefill FFN alone, ", outcome.reason, ".");
    return;
  case Kind::Unsupported:
    if (model.dense) logLine("The GPU runs the prefill FFN alone: ", outcome.reason, ".");
    return;
  case Kind::NoGain:
    logLine("The GPU runs the prefill FFN alone: ", outcome.reason, context, ".");
    return;
  case Kind::Refused:
    if (requested.tokens > outcome.contextWithout) return;
    if (requested.relaunch)
      logLine("Neural Engine FFN split off: ", outcome.reason, ".");
    else if (requested.tokens && outcome.context)
      logWarning("Neural Engine FFN split off: ", outcome.reason, ", and ",
                 setting.given ? "the given share" : "any split", " leaves at most ", grouped(outcome.context),
                 " tokens; pass --max-context ", outcome.context,
                 " or less to run it, or --disable-ane, which also silences this line.");
    else
      logWarning("Neural Engine FFN split off: ", outcome.reason, "; --disable-ane silences this line.");
    return;
  case Kind::Unavailable:
    logWarning("Neural Engine FFN split unavailable (", outcome.reason, "); the GPU runs the prefill FFN alone",
               context, ". --disable-ane silences this line.");
    return;
  case Kind::Split:
    logLine("Neural Engine FFN split ", outcome.reason, context, ".");
    return;
  case Kind::Pending:
    return;
  }
}

std::string fixed(double value) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(1) << value;
  return text.str();
}

std::string secondsSince(AwakeClock::time_point started) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(1) << std::chrono::duration<double>(AwakeClock::now() - started).count()
       << " s";
  return text.str();
}

// "at share ... (how in seconds)".
std::string splitReason(const AneFfnPrepared &prepared, ops::AneFfn::Shares shares, ops::AneFfn::Rows rows,
                        uint32_t units, bool given, const std::string &timed, const std::string &how) {
  std::ostringstream reason;
  reason << std::fixed << std::setprecision(2) << "at " << (given ? "the given share " : "share ");
  if (rows.oneStep)
    reason << static_cast<double>(shares.oneStep) / units << " for chunks of " << rows.oneStep << " rows or more";
  if (rows.oneStep && rows.twoSteps) reason << " and ";
  if (rows.twoSteps)
    reason << static_cast<double>(shares.twoSteps) / units << " in two steps from " << rows.twoSteps << " rows";
  if (shares.cpu) reason << ", " << static_cast<double>(shares.cpu) / units << " on the CPU's matrix units";
  reason << timed << ", " << fixed(100.0 * prepared.error) << "% from the GPU alone on the Neural Engine's part ("
         << how << ")";
  return reason.str();
}

// Why `step` failed, or none; rethrows a cancelled start, an interrupted wait for the ANE and a stopped backend.
std::optional<std::string> failed(const AneFfnModel &model, const std::function<bool()> &cancelled,
                                  const std::function<void()> &step, bool &refused) {
  try {
    step();
    return std::nullopt;
  } catch (const ane::Interrupted &) {
    throw;
  } catch (const std::exception &error) {
    if ((cancelled && cancelled()) || !model.healthy()) throw;
    refused = dynamic_cast<const ane::Refused *>(&error);
    return error.what();
  }
}

// Runs `step` again with `most` lowered where the ANE refuses more: larger functions compile on some Macs only.
template <class Step> auto withinLimit(const AneFfnModel &model, uint32_t &most, uint32_t aneUnits, const Step &step) {
  try {
    return step();
  } catch (const ane::Refused &) {
    if (std::min(aneUnits, most) <= ops::AneFfn::limitedUnits(model.units)) throw;
  }
  most = ops::AneFfn::limitedUnits(model.units);
  logLine("The Neural Engine refused the FFN split's functions of more than ", grouped(ops::AneFfn::kMostAneChannels),
          " channels; the split takes ", most, " of its ", model.units, " units at most.");
  return step();
}

// Whether a start can take the record: units the plan holds, and least rows its functions hold.
bool takeable(const Calibration &record, uint32_t maxAneUnits) {
  const ops::AneFfn::Shares shares{record.aneUnits, record.twoStepUnits};
  return shares.most() <= maxAneUnits &&
         (!record.aneUnits || (!record.minimumRows && record.twoStepUnits) ||
          (record.minimumRows >= ops::AneFfn::kMinimumRows &&
           record.minimumRows < (record.twoStepUnits ? ops::AneFfn::kTwoStepRows : ops::AneFfn::kMaximumRows + 1)));
}

AneFfnStart decide(const AneFfnModel &model, const AneFfnSetting &setting, RequestedContext requested,
                   const std::function<EngineMemoryPlanResult(uint64_t)> &planMemory,
                   const std::function<bool()> &cancelled) {
  const uint32_t without = contextOf(planMemory(0));
  const auto gpuAlone = [&](Kind kind, std::string reason, uint32_t context) {
    AneFfnStart start;
    start.outcome = {kind, std::move(reason), context, without};
    start.requested = requested;
    return start;
  };
  if (std::optional<std::pair<Kind, std::string>> off = notRunning(model, setting))
    return gpuAlone(off->first, std::move(off->second), without);
  const std::optional<uint32_t> given =
      setting.given ? std::optional(leastOf(model, setting, 0, 0).units) : std::nullopt;
  // Whether a command of two steps queues no more evaluations than the Neural Engine holds in flight.
  const bool twoSteps = ops::AneFfn::fits(model.layers, ops::AneFfn::Steps::Two);
  if (model.steps > 2 && (!setting.given || !twoSteps))
    throw std::invalid_argument("ANE FFN commands of more than two steps need a given share, and a target that takes two");
  if (!setting.layers.empty() && model.steps < ops::AneFfn::kLayerSteps)
    throw std::invalid_argument("ANE layer programs need commands of at least " +
                                std::to_string(ops::AneFfn::kLayerSteps) + " steps");
  const uint32_t leastRows = model.steps > 2 ? ops::AneFfn::kLeastCommandRows : ops::AneFfn::kMinimumRows;
  if (setting.given && (setting.given->minimumRows < leastRows ||
                        setting.given->minimumRows >= (twoSteps ? ops::AneFfn::kTwoStepRows : ops::AneFfn::kMaximumRows + 1)))
    throw std::invalid_argument("ANE FFN split has no function of " + std::to_string(setting.given->minimumRows) +
                                " rows");

  // The split's memory comes out of the KV cache.
  const Least least = leastOf(model, setting, requested.tokens, without);
  const auto planWith = [&](uint32_t aneUnits) { return planMemory(model.plannedBytes(aneUnits)); };
  const auto contextWith = [&](uint32_t aneUnits) { return contextOf(planWith(aneUnits)); };
  // The most units in [low, high] whose plan holds the least context; low's must.
  const auto most = [&](uint32_t low, uint32_t high) {
    while (low < high) {
      const uint32_t middle = low + (high - low + 1) / 2;
      if (contextWith(middle) >= least.context)
        low = middle;
      else
        high = middle - 1;
    }
    return low;
  };
  if (const uint32_t leaves = contextWith(least.units); leaves < least.context) {
    if (!requested.tokens)
      return gpuAlone(Kind::Refused, given ? "it leaves no memory for context" : "it leaves less than half of the context",
                      without);
    const std::string asked = requested.relaunch
                                  ? "the first engine's context of " + grouped(requested.tokens) + " tokens"
                                  : "--max-context " + std::to_string(requested.tokens);
    return gpuAlone(Kind::Refused,
                    requested.tokens > without ? "the GPU alone does not hold " + asked + " either"
                                               : asked + " cannot be held with it",
                    leaves);
  }
  const uint32_t maxAneUnits = given ? least.units : most(least.units, model.mostAneUnits());
  const auto planned = [&](uint32_t aneUnits, Kind kind, std::string reason) {
    EngineMemoryPlanResult plan = planWith(aneUnits);
    if (!plan.plan) throw std::logic_error("the memory plan does not hold the split it chose");
    AneFfnStart start;
    start.outcome = {kind, std::move(reason), contextOf(plan), without};
    start.plan = std::move(plan.plan);
    start.requested = requested;
    return start;
  };

  // Use one step for the given rows, two at the same share from kTwoStepRows, or from kLeastStagedRows when short
  // commands get their own share.
  if (given) {
    logLine("Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).");
    const auto started = AwakeClock::now();
    uint32_t units = *given;
    const uint32_t shortUnits = setting.given->shortShare
                                    ? ane_ffn::nearestUnits(*setting.given->shortShare, model.units)
                                    : units;
    const auto shares = [&] {
      return ops::AneFfn::Shares{std::min(shortUnits, units), twoSteps ? units : 0, model.cpuUnits, model.cpuGate,
                                 model.steps};
    };
    const auto rows = [&] {
      const uint32_t least = setting.given->minimumRows;
      if (!twoSteps) return ops::AneFfn::Rows{least, 0};
      const bool staged = ops::AneFfn::withStages(shares(), model.units, model.end).stages[0].units;
      return ops::AneFfn::Rows{least, staged ? std::max(ops::AneFfn::kLeastStagedRows, least + 1) : ops::AneFfn::kTwoStepRows};
    };
    AneFfnPrepared prepared;
    bool refused = false;
    const auto prepare = [&] { return model.prepare(shares(), rows(), false); };
    if (const std::optional<std::string> reason =
            failed(model, cancelled, [&] { prepared = withinLimit(model, units, units, prepare); }, refused))
      return gpuAlone(Kind::Unavailable, *reason, contextWith(*given));
    AneFfnStart start = planned(*given, Kind::Split,
                                splitReason(prepared, shares(), rows(), model.units, true, "",
                                            "set up in " + secondsSince(started)));
    start.split = std::move(prepared.split);
    return start;
  }
  // One refusal calibrates again; two in a row keep the FFN on the GPU (ane_ffn::Calibration).
  std::optional<Calibration> calibration = setting.recalibrate ? std::nullopt : model.recall(maxAneUnits);
  if (calibration && !takeable(*calibration, maxAneUnits)) calibration.reset();
  if (calibration && !calibration->aneUnits && calibration->refusals != 1)
    return gpuAlone(Kind::Unavailable, calibration->withoutSplit(), without);
  AneFfnStart start = planned(maxAneUnits, Kind::Pending, "set up once the engine has prefilled a full chunk");
  start.maxAneUnits = maxAneUnits;
  start.calibration = std::move(calibration);
  return start;
}

} // namespace

AneFfnSetting AneFfnSetting::throughLayers(std::filesystem::path directory) {
  constexpr double kUnits = 39;
  return {.given = Given{.share = kLayerUnits / kUnits,
                         .minimumRows = ops::AneFfn::kLeastCommandRows,
                         .shortShare = 21 / kUnits},
          .cpuUnits = 3,
          .layers = std::move(directory),
          .history = 0.24};
}

AneFfnSetting AneFfnSetting::fromGiven(std::optional<double> share, std::optional<uint32_t> minimumRows) {
  if (!share) {
    if (minimumRows) throw std::invalid_argument("ANE FFN least chunk rows given without a share");
    return {};
  }
  if (*share == 0.0) return {.enabled = false};
  return {.given = Given{*share, minimumRows.value_or(Given{}.minimumRows)}};
}

AneFfnStart startAneFfn(const AneFfnModel &model, const AneFfnSetting &setting, RequestedContext requested,
                        const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory,
                        const std::function<bool()> &cancelled) {
  AneFfnStart start = decide(model, setting, requested, planMemory, cancelled);
  logOutcome(start.outcome, model, setting, requested);
  return start;
}

AneFfnFinished finishAneFfn(const AneFfnModel &model, const AneFfnStart &start, double prefillMilliseconds,
                            const std::function<bool()> &cancelled, uint32_t prefillRows) {
  if (start.outcome.kind != Kind::Pending) throw std::logic_error("the Neural Engine split was not left to set up");
  if (!prefillRows || prefillRows > ops::AneFfn::kMaximumRows)
    throw std::invalid_argument("ANE FFN prefill warmup row count is out of range");
  if (model.prefillRows != prefillRows)
    throw std::invalid_argument("ANE FFN measurement and warmup row counts differ");
  const uint32_t maxAneUnits = start.maxAneUnits;
  const std::optional<Calibration> &calibration = start.calibration;
  logLine("Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).");
  const auto started = AwakeClock::now();
  const auto finished = [&](Kind kind, std::string reason, std::unique_ptr<ops::AneFfn> split = {}) {
    AneFfnFinished result{std::move(split), start.outcome};
    result.outcome.kind = kind;
    result.outcome.reason = std::move(reason);
    logOutcome(result.outcome, model, {}, start.requested);
    return result;
  };
  // What the next start does once this one tried to remember `record`.
  const auto keep = [&](const Calibration &record) {
    return Calibration::nextStart(model.remember(maxAneUnits, record) ? record : calibration);
  };
  const auto sharesOf = [](const Calibration &record) {
    return ops::AneFfn::Shares{record.aneUnits, record.twoStepUnits};
  };
  const auto rowsOf = [](const Calibration &record) {
    return ops::AneFfn::Rows{record.minimumRows, record.twoStepUnits ? ops::AneFfn::kTwoStepRows : 0};
  };
  const auto take = [&](AneFfnPrepared &prepared, const Calibration &record) {
    if (!prepared.split) return;
    prepared.split->setRows(rowsOf(record));
    prepared.split->setBreaker(ane_ffn::Breaker(record.gpu, record.mixer));
  };
  const auto serve = [&](AneFfnPrepared prepared, const Calibration &record, const std::string &timed,
                         const std::string &how) {
    std::string reason = splitReason(prepared, sharesOf(record), rowsOf(record), model.units, false, timed,
                                     how + " in " + secondsSince(started));
    return finished(Kind::Split, std::move(reason), std::move(prepared.split));
  };
  bool refusal = false;
  const auto failure = [&](const std::function<void()> &step) { return failed(model, cancelled, step, refusal); };
  try {
    const auto mixerBeside = [&](double gpuAlone) {
      return std::max(0.0, prefillMilliseconds / model.layers - gpuAlone) *
             (static_cast<double>(ops::AneFfn::kMaximumRows) / prefillRows);
    };
    if (calibration && calibration->aneUnits) {
      if (calibration->prefillGpu.rows == prefillRows) {
        const double now = mixerBeside(calibration->prefillGpu.milliseconds);
        const std::string mixers = "its mixer " + fixed(calibration->mixer) + " ms a full chunk's layer, " +
                                   fixed(now) + " now";
        if (calibration->mixer <= (1.0 + kBusier) * now) {
          AneFfnPrepared prepared;
          if (const auto reason =
                  failure([&] { prepared = model.prepare(sharesOf(*calibration), rowsOf(*calibration), false); }))
            return finished(Kind::Unavailable, "its remembered share's split was not prepared: " + *reason + "; " +
                                                   keep(refusal ? ane_ffn::refused(calibration) : *calibration));
          if (Calibration served = *calibration; std::exchange(served.refusals, 0)) model.remember(maxAneUnits, served);
          take(prepared, *calibration);
          return serve(std::move(prepared), *calibration, "", "set up as calibrated before, " + mixers);
        }
        logLine("The Neural Engine FFN split's calibration was taken on a busier Mac (", mixers,
                "); the start calibrates it again.");
      } else {
        logLine("The Neural Engine FFN split's calibration measured its mixer at ", calibration->prefillGpu.rows,
                " rows, not ", prefillRows, "; the start calibrates it again.");
      }
    }

    ane_ffn::Timings timings = model.time(maxAneUnits);
    if (timings.prefillRows != prefillRows)
      throw std::logic_error("the split's timing did not measure the warmup's rows");
    timings.mixer = mixerBeside(ane_ffn::usable(timings.prefillGpuAlone));
    // Lowered where the Neural Engine refuses more (withinLimit).
    uint32_t most = maxAneUnits;
    const auto within = [&](uint32_t aneUnits) { return std::min(aneUnits, most); };
    const auto choice = [&](const ane_ffn::Model &fitted, double alone) {
      return ane_ffn::choose(fitted, alone, model.units, most);
    };
    const std::string layer = " ms per " + std::to_string(ops::AneFfn::kMaximumRows) + "-row FFN layer";
    const auto noGain = [&](std::string reason) {
      return finished(Kind::NoGain, std::move(reason) + " (calibrated in " + secondsSince(started) +
                                        "; the next start calibrates again)");
    };
    const ane_ffn::Model fitted = ane_ffn::fit(timings.low, timings.high);
    const std::optional<uint32_t> first = choice(fitted, timings.gpuAlone);
    // Two steps overlap one half's evaluation with the other's mixer, so they compare with a whole layer.
    const ane_ffn::Model pipelined = ane_ffn::twoSteps(fitted, timings);
    const std::optional<uint32_t> two = ops::AneFfn::fits(model.layers, ops::AneFfn::Steps::Two)
                                            ? choice(pipelined, timings.gpuAlone + timings.mixer)
                                            : std::nullopt;
    if (!first && !two)
      return noGain("no Neural Engine split beats its " + fixed(timings.gpuAlone) + layer + " by enough");
    // The one-step functions serve where their chunks gain even if only two steps' fit chose the units.
    const uint32_t units = first ? *first : *two;
    const auto sharesAt = [&](uint32_t aneUnits) {
      return ops::AneFfn::Shares{within(aneUnits), within(two.value_or(0))};
    };
    const ops::AneFfn::Rows anyRows{ops::AneFfn::kMinimumRows, two ? 2 * ops::AneFfn::kMinimumRows : 0};
    const auto timedSplit = [&](uint32_t aneUnits) {
      AneFfnPrepared split = withinLimit(model, most, std::max(aneUnits, two.value_or(0)),
                                         [&] { return model.prepare(sharesAt(aneUnits), anyRows, true); });
      if (split.chunks.functions.empty()) throw std::logic_error("the split's chunks were not timed");
      return split;
    };
    // A refit that fails or slows any chunk keeps the first units. Timed first, so that no two splits are held.
    const auto refitting = [&](const char *failed, const auto &step) {
      if (const std::optional<std::string> reason = failure(step))
        logLine("The Neural Engine FFN split's refitted share was not ", failed, " (", *reason,
                "); its first share serves.");
    };
    std::optional<uint32_t> refitted;
    if (first)
      refitting("found", [&] {
        const ane_ffn::Timing at = withinLimit(model, most, units, [&] { return model.timeAt(within(units)); });
        refitted = choice(ane_ffn::refit(fitted, at.share, at.split), at.alone);
      });
    AneFfnPrepared prepared = timedSplit(units);
    uint32_t chosen = units;
    std::optional<std::string> unprepared;
    if (refitted && within(*refitted) != within(units)) {
      const ane_ffn::ChunkTimings firstChunks = std::move(prepared.chunks);
      prepared.split.reset();
      std::optional<AneFfnPrepared> candidate;
      refitting("prepared", [&] { candidate = timedSplit(*refitted); });
      if (candidate && ane_ffn::slowerNowhere(candidate->chunks, firstChunks)) {
        prepared = std::move(*candidate);
        chosen = *refitted;
      } else {
        candidate.reset();
        unprepared = failure([&] { prepared = model.prepare(sharesAt(units), anyRows, false); });
        prepared.chunks = firstChunks;
      }
    }
    const ane_ffn::ChunkTimings &chunks = prepared.chunks;
    const ane_ffn::ChunkTimings::Function &largest = chunks.functions.front();
    const std::string timed = fixed(largest.split) + " ms per " + std::to_string(largest.rows) +
                              "-row FFN layer against " + fixed(ane_ffn::gpuAlone(chunks.gpu)(largest.rows)) +
                              " on the GPU alone";
    // Each kind serves only where it gains; one step only below the commands two steps take.
    std::optional<uint32_t> least = ane_ffn::minimumRows(chunks);
    if (two && least && *least >= ops::AneFfn::kTwoStepRows) least.reset();
    if (!least && !two) return noGain("no chunk of the Neural Engine split beats it by enough, " + timed);
    if (chunks.prefillGpu.rows != prefillRows)
      throw std::logic_error("the split's chunks did not measure the warmup's rows");
    const double prefillGpuMilliseconds = ane_ffn::usable(chunks.prefillGpu.milliseconds);
    Calibration made{within(chosen), least.value_or(0), chunks.gpu, calibration ? calibration->refusals : 0,
                     within(two.value_or(0)), mixerBeside(prefillGpuMilliseconds), chunks.prefillGpu};
    if (unprepared)
      return finished(Kind::Unavailable, "its calibrated share's split was not prepared again: " + *unprepared + "; " +
                                             keep(refusal ? ane_ffn::refused(calibration, made) : made));
    take(prepared, made);
    const std::string pipelinedTimed =
        two ? "; two steps " + fixed(pipelined(static_cast<double>(within(*two)) / model.units)) + " ms per " +
                  std::to_string(ops::AneFfn::kMaximumRows) + "-row layer by the fit against " +
                  fixed(timings.gpuAlone + timings.mixer)
            : std::string();
    AneFfnFinished result = serve(std::move(prepared), made, ": " + timed + pipelinedTimed, "calibrated");
    made.refusals = 0;
    model.remember(maxAneUnits, made);
    return result;
  } catch (const ane::Interrupted &) {
    throw;
  } catch (const std::exception &error) {
    if ((cancelled && cancelled()) || !model.healthy()) throw;
    if (!dynamic_cast<const ane::Refused *>(&error)) return finished(Kind::Unavailable, error.what());
    return finished(Kind::Unavailable, error.what() + ("; " + keep(ane_ffn::refused(calibration))));
  }
}

bool aneFfnRefused(const AneFfnModel &model, const AneFfnSetting &setting, uint32_t requestedContextTokens,
                   const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory) {
  if (notRunning(model, setting)) return false;
  const Least least = leastOf(model, setting, requestedContextTokens, contextOf(planMemory(0)));
  return contextOf(planMemory(model.plannedBytes(least.units))) < least.context;
}

} // namespace splash::engine
