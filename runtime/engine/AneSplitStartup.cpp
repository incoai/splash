#include "engine/AneSplitStartup.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "ane/Program.hpp"

#include <algorithm>
#include <array>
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
using Kind = AneSplitOutcome::Kind;

// How much longer than this start's a recalled calibration's timings may read before the start calibrates again.
constexpr double kBusier = 0.1;
// The least units a calibrated split may take, as calibration times two shares.
constexpr uint32_t kCalibratedUnits = 2;
// The layers of a timed prefill: enough for a mixer of each kind, few enough for a slow Mac's start.
constexpr uint32_t kTimedLayers = 5;
// The least part of the GPU alone's time that the mixers' split must save.
constexpr double kMinimumMixersGain = 0.05;
// The most shares a start tries past each of its first two, each of which macOS compiles.
constexpr uint32_t kTriedShares = 4;
// Of which the middle one counts: near the best share a command's time varies by up to 2.5%, as much as shares differ,
// and one that a Mac's other work slows by half may not decide.
constexpr uint32_t kTimings = 5;

// A form's middle timing and its least. As other work only ever lengthens one, the two tell how far they vary.
struct Middle {
  double milliseconds = 0.0, least = 0.0;
  // Whether it is quicker by more than either's timings vary.
  [[nodiscard]] bool beats(const Middle &other) const noexcept {
    return other.milliseconds - milliseconds > std::max(milliseconds - least, other.milliseconds - other.least);
  }
};

std::string grouped(uint32_t tokens) {
  std::string digits = std::to_string(tokens);
  for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
  return digits;
}

uint32_t contextOf(const EngineMemoryPlanResult &result) {
  return result.plan ? result.plan->maximumContextTokens() : 0;
}

// Why the split does not run on `model`, whatever the memory plan holds; none when it may run.
std::optional<std::pair<Kind, std::string>> notRunning(const AneFfnModel &model, const AneSplitSetting &setting) {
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
Least leastOf(const AneFfnModel &model, const AneSplitSetting &setting, uint32_t requestedTokens, uint32_t without) {
  if (setting.given)
    return {ane_ffn::nearestUnits(setting.given->share, model.units), std::max<uint32_t>(requestedTokens, 1)};
  if (requestedTokens) return {kCalibratedUnits, requestedTokens};
  return {std::max(kCalibratedUnits, model.units / 2), std::max<uint32_t>((without + 1) / 2, 1)};
}

// What a split is called in the log, what the GPU runs alone without it, and whether the model's layers take one at all.
struct Words final {
  const char *split, *alone;
  bool taken, supported;
};
Words wordsOf(const AneFfnModel &model) {
  return {"FFN split", "the prefill FFN", model.dense, model.unsupported.empty()};
}
Words wordsOf(const AneMixersModel &model) {
  return {"mixers split", "the prefill's mixers", model.layers != 0, model.unsupported.empty()};
}

// Logs nothing for a model whose layers take no split, or for a context refused the GPU alone too, which the start
// reports.
void logOutcome(const AneSplitOutcome &outcome, const Words &words, const AneSplitSetting &setting,
                RequestedContext requested) {
  const std::string context = !requested.tokens && outcome.context != outcome.contextWithout
                                  ? "; context " + grouped(outcome.context) + " tokens (" +
                                        grouped(outcome.contextWithout) + " with --disable-ane)"
                                  : "";
  switch (outcome.kind) {
  case Kind::Off:
    if (words.taken && words.supported) logLine("The GPU runs ", words.alone, " alone, ", outcome.reason, ".");
    return;
  case Kind::Unsupported:
    if (words.taken) logLine("The GPU runs ", words.alone, " alone: ", outcome.reason, ".");
    return;
  case Kind::NoGain:
    logLine("The GPU runs ", words.alone, " alone: ", outcome.reason, context, ".");
    return;
  case Kind::Refused:
    if (requested.tokens > outcome.contextWithout) return;
    if (requested.relaunch)
      logLine("Neural Engine ", words.split, " off: ", outcome.reason, ".");
    else if (requested.tokens && outcome.context)
      logWarning("Neural Engine ", words.split, " off: ", outcome.reason, ", and ",
                 setting.given ? "the given share" : "any split", " leaves at most ", grouped(outcome.context),
                 " tokens; pass --max-context ", outcome.context,
                 " or less to run it, or --disable-ane, which also silences this line.");
    else
      logWarning("Neural Engine ", words.split, " off: ", outcome.reason, "; --disable-ane silences this line.");
    return;
  case Kind::Unavailable:
    logWarning("Neural Engine ", words.split, " unavailable (", outcome.reason, "); the GPU runs ", words.alone,
               " alone", context, ". --disable-ane silences this line.");
    return;
  case Kind::Split:
    logLine("Neural Engine ", words.split, " ", outcome.reason, context, ".");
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

std::string percent(double part) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(2) << 100.0 * part;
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
  reason << timed << ", " << fixed(100.0 * prepared.verified.error)
         << "% from the GPU alone on the Neural Engine's part (" << how << ")";
  return reason.str();
}

// Why `step` failed, or none; rethrows a cancelled start, an interrupted wait for the ANE and a stopped backend.
std::optional<std::string> failed(const std::function<bool()> &healthy, const std::function<bool()> &cancelled,
                                  const std::function<void()> &step, bool &refused) {
  try {
    step();
    return std::nullopt;
  } catch (const ane::Interrupted &) {
    throw;
  } catch (const std::exception &error) {
    if ((cancelled && cancelled()) || !healthy()) throw;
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

AneSplitStart decide(const AneFfnModel &model, const AneSplitSetting &setting, RequestedContext requested,
                   const std::function<EngineMemoryPlanResult(uint64_t)> &planMemory,
                   const std::function<bool()> &cancelled) {
  const uint32_t without = contextOf(planMemory(0));
  const auto gpuAlone = [&](Kind kind, std::string reason, uint32_t context) {
    AneSplitStart start;
    start.outcome = {kind, std::move(reason), context, without};
    start.requested = requested;
    return start;
  };
  if (std::optional<std::pair<Kind, std::string>> off = notRunning(model, setting))
    return gpuAlone(off->first, std::move(off->second), without);
  const std::optional<uint32_t> given =
      setting.given ? std::optional(ane_ffn::nearestUnits(setting.given->share, model.units)) : std::nullopt;
  // Whether a command of two steps queues no more evaluations than the Neural Engine holds in flight.
  const bool twoSteps = ops::AneFfn::fits(model.layers, ops::AneFfn::Steps::Two);
  if (setting.given && setting.given->share >= 1.0)
    throw std::invalid_argument("ANE FFN split leaves the GPU a part of the channels: its share is below 1");
  if (setting.given && (setting.given->minimumRows < ops::AneFfn::kMinimumRows ||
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
  const uint32_t maxAneUnits = given ? least.units : most(least.units, model.units - 1);
  const auto planned = [&](uint32_t aneUnits, Kind kind, std::string reason) {
    EngineMemoryPlanResult plan = planWith(aneUnits);
    if (!plan.plan) throw std::logic_error("the memory plan does not hold the split it chose");
    AneSplitStart start;
    start.outcome = {kind, std::move(reason), contextOf(plan), without};
    start.plan = std::move(plan.plan);
    start.requested = requested;
    return start;
  };

  // One step from the given rows, two at the same share from kTwoStepRows.
  if (given) {
    logLine("Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).");
    const auto started = AwakeClock::now();
    const ops::AneFfn::Rows rows{setting.given->minimumRows, twoSteps ? ops::AneFfn::kTwoStepRows : 0};
    uint32_t units = *given;
    const auto shares = [&] { return ops::AneFfn::Shares{units, twoSteps ? units : 0}; };
    AneFfnPrepared prepared;
    bool refused = false;
    const auto prepare = [&] { return model.prepare(shares(), rows, false); };
    if (const std::optional<std::string> reason =
            failed(model.healthy, cancelled, [&] { prepared = withinLimit(model, units, units, prepare); }, refused))
      return gpuAlone(Kind::Unavailable, *reason, contextWith(*given));
    AneSplitStart start = planned(*given, Kind::Split,
                                splitReason(prepared, shares(), rows, model.units, true, "",
                                            "set up in " + secondsSince(started)));
    start.split = std::move(prepared.split);
    return start;
  }
  // One refusal calibrates again; two in a row keep the FFN on the GPU (ane_ffn::Calibration).
  std::optional<Calibration> calibration = setting.recalibrate ? std::nullopt : model.recall(maxAneUnits);
  if (calibration && !takeable(*calibration, maxAneUnits)) calibration.reset();
  if (calibration && !calibration->aneUnits && calibration->refusals != 1)
    return gpuAlone(Kind::Unavailable, calibration->withoutSplit(), without);
  AneSplitStart start = planned(maxAneUnits, Kind::Pending, "set up once the engine has prefilled a full chunk");
  start.maxAneUnits = maxAneUnits;
  start.calibration = std::move(calibration);
  return start;
}

} // namespace

AneSplitSetting AneSplitSetting::fromGiven(std::optional<double> share, std::optional<uint32_t> minimumRows) {
  if (!share) {
    if (minimumRows) throw std::invalid_argument("ANE FFN least chunk rows given without a share");
    return {};
  }
  if (*share == 0.0) return {.enabled = false};
  return {.given = Given{*share, minimumRows.value_or(Given{}.minimumRows)}};
}

AneSplitStart startAneFfn(const AneFfnModel &model, const AneSplitSetting &setting, RequestedContext requested,
                        const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory,
                        const std::function<bool()> &cancelled) {
  AneSplitStart start = decide(model, setting, requested, planMemory, cancelled);
  logOutcome(start.outcome, wordsOf(model), setting, requested);
  return start;
}

AneSplitFinished finishAneFfn(const AneFfnModel &model, const AneSplitStart &start, double prefillMilliseconds,
                            const std::function<bool()> &cancelled) {
  if (start.outcome.kind != Kind::Pending) throw std::logic_error("the Neural Engine split was not left to set up");
  const uint32_t maxAneUnits = start.maxAneUnits;
  const std::optional<Calibration> &calibration = start.calibration;
  logLine("Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).");
  const auto started = AwakeClock::now();
  const auto finished = [&](Kind kind, std::string reason, std::unique_ptr<ops::AneFfn> split = {}) {
    AneSplitFinished result{std::move(split), start.outcome};
    result.outcome.kind = kind;
    result.outcome.reason = std::move(reason);
    logOutcome(result.outcome, wordsOf(model), {}, start.requested);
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
  const auto failure = [&](const std::function<void()> &step) { return failed(model.healthy, cancelled, step, refusal); };
  try {
    // The rest of the prefill's layer of a full chunk on the GPU alone, beside its FFN layer.
    const double layerNow = prefillMilliseconds / model.layers;
    const auto mixerBeside = [&](double gpuAlone) { return std::max(0.0, layerNow - gpuAlone); };
    // A calibration taken on a busier Mac than this one is now does not serve. Load only lengthens a timing, so one
    // shorter than now is a quieter Mac's and serves; but load on the FFN alone shortens the mixer beside it.
    std::string readings;
    const auto quiet = [&](const std::string &what, double then, double now, double pace = 1.0) {
      const std::string reading = "its " + what + ' ' + fixed(then) + " ms, " + fixed(now) + " now";
      readings += ", " + reading;
      if (then <= (1.0 + kBusier) * pace * now) return true;
      logLine("The Neural Engine FFN split's calibration was taken on a busier Mac (", reading,
              "); the start calibrates it again.");
      return false;
    };
    const auto quietGpu = [&] {
      const double then = calibration->alone, now = model.timeAlone();
      const double layerThen = calibration->gpu[1].milliseconds + calibration->mixer;
      // The GPU's clock falls with its heat, for the prefill and the FFN alike.
      return quiet("FFN on the GPU alone", then, now, std::max(1.0, layerThen / layerNow)) &&
             quiet("mixer", layerThen - then, mixerBeside(std::min(then, now)));
    };
    if (calibration && calibration->aneUnits && quietGpu()) {
      // Refusals count in a row: a split that serves clears them, another failure keeps the calibration.
      AneFfnPrepared prepared;
      if (const auto reason =
              failure([&] { prepared = model.prepare(sharesOf(*calibration), rowsOf(*calibration), false); }))
        return finished(Kind::Unavailable, "its remembered share's split was not prepared: " + *reason + "; " +
                                               keep(refusal ? ane_ffn::refused(calibration) : *calibration));
      if (quiet("check on the Neural Engine", calibration->verified, prepared.verified.milliseconds)) {
        if (Calibration served = *calibration; std::exchange(served.refusals, 0)) model.remember(maxAneUnits, served);
        take(prepared, *calibration);
        return serve(std::move(prepared), *calibration, "", "set up as calibrated before" + readings);
      }
    }

    ane_ffn::Timings timings = model.time(maxAneUnits);
    timings.mixer = mixerBeside(timings.gpuAlone);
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
    // The refusals recalled stay in the record until its split serves.
    Calibration made{within(chosen), least.value_or(0), chunks.gpu, calibration ? calibration->refusals : 0,
                     within(two.value_or(0)), mixerBeside(chunks.gpu[1].milliseconds),
                     std::max(timings.low.alone, timings.gpuAlone),
                     prepared.verified.milliseconds};
    if (unprepared)
      return finished(Kind::Unavailable, "its calibrated share's split was not prepared again: " + *unprepared + "; " +
                                             keep(refusal ? ane_ffn::refused(calibration, made) : made));
    take(prepared, made);
    const std::string pipelinedTimed =
        two ? "; two steps " + fixed(pipelined(static_cast<double>(within(*two)) / model.units)) + " ms per " +
                  std::to_string(ops::AneFfn::kMaximumRows) + "-row layer by the fit against " +
                  fixed(timings.gpuAlone + timings.mixer)
            : std::string();
    AneSplitFinished result = serve(std::move(prepared), made, ": " + timed + pipelinedTimed, "calibrated");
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

AneSplitStart startAneMixers(const AneMixersModel &model, const AneSplitSetting &setting, RequestedContext requested,
                             const std::function<EngineMemoryPlanResult(uint64_t splitBytes)> &planMemory) {
  EngineMemoryPlanResult alone = planMemory(0);
  AneSplitStart start;
  start.requested = requested;
  start.outcome.context = start.outcome.contextWithout = contextOf(alone);
  const auto without = [&](Kind kind, std::string reason) {
    start.outcome.kind = kind;
    start.outcome.reason = std::move(reason);
    logOutcome(start.outcome, wordsOf(model), setting, requested);
    return std::move(start);
  };
  if (!model.layers) return without(Kind::Unsupported, "the Neural Engine takes no part of the target's prefill");
  if (!setting.enabled) return without(Kind::Off, "as given");
  if (!model.unsupported.empty()) return without(Kind::Unsupported, model.unsupported);
  if (std::optional<std::string> reason = model.unavailable()) return without(Kind::Unsupported, std::move(*reason));
  if (setting.given) start.givenRows = setting.given->minimumRows;
  start.calibration = setting.recalibrate || setting.given ? std::nullopt : model.recall();
  if (start.calibration && start.calibration->refusals == Calibration::kRefusals)
    // A Mac whose GPU is quicker alone has nothing to be warned of; a start the Neural Engine refused has said so.
    return without(Kind::NoGain, "two starts in a row found no gain or no split; " +
                                     Calibration::nextStart(start.calibration));
  // The split's memory comes out of the KV cache, but not out of the requests that run at once.
  EngineMemoryPlanResult beside = planMemory(model.plannedBytes);
  const uint32_t asked = std::min(requested.tokens, start.outcome.contextWithout);
  if (asked && contextOf(beside) < asked) {
    start.outcome.context = contextOf(beside);
    return without(Kind::Refused, "the plan with it does not hold the context asked for");
  }
  if (alone.plan && (!contextOf(beside) || !beside.plan->runsAsMany(*alone.plan))) {
    // No smaller context to advise.
    if (asked) start.outcome.context = 0;
    return without(Kind::Refused, "the plan with it runs fewer requests at once");
  }
  start.outcome.context = contextOf(beside);
  start.outcome.kind = Kind::Pending;
  start.outcome.reason = "set up once the engine has prefilled a full chunk";
  start.plan = std::move(beside.plan);
  return start;
}

// The share of a job at which a command is quickest, of a Neural Engine that the whole job keeps the GPU waiting for.
// `gpu` and `whole` are its times without the job and with all of it there, `time` gives that of another share. The
// whole job stays where no share beats it, so that starts agree: an M1 Max chose 98% in five of nine, within 0.6% of it.
//
// Two lines bound a command: the GPU's own work, which shrinks with the share, and the Neural Engine's, which grows.
// They meet at the best share. Half a job is timed for the first line. The second is not straight, as the kinds of
// layers wait from different shares on, so it is drawn through the last two shares until one is no quicker. Where none
// far past the half is quicker than it, the GPU may wait there too, and the search goes on below, from the least share.
double quickestShare(double gpu, const Middle &whole, const std::function<Middle(double share)> &time) {
  constexpr double half = 0.5, nearby = 1.2;
  struct Point final : Middle {
    double share;
  };
  Point last{whole, 1.0}, best = last;
  for (const double least : {half, ops::AneMixers::kLeastShare}) {
    const Point low{time(least), least};
    if (low.milliseconds < best.milliseconds) best = low;
    const double saved = (gpu - low.milliseconds) / least;
    // As if all of the last share's time were the Neural Engine's.
    double share = saved > 0.0 ? gpu / (last.milliseconds / last.share + saved) : 0.0;
    for (uint32_t tried = 0; tried < kTriedShares && share > least && share < last.share; ++tried) {
      const Point next{time(share), share};
      if (next.milliseconds < best.milliseconds) best = next;
      if (next.milliseconds >= last.milliseconds) break;
      const double waits = (last.milliseconds - next.milliseconds) / (last.share - next.share);
      share = (gpu - next.milliseconds + waits * next.share) / (waits + saved);
      last = next;
    }
    if (best.share > nearby * least) break;
    last = low;
  }
  return best.beats(whole) ? best.share : 1.0;
}

AneSplitFinished finishAneMixers(const AneMixersModel &model, const AneSplitStart &start, double prefillMilliseconds,
                                 const std::function<bool()> &cancelled) {
  if (start.outcome.kind != Kind::Pending) throw std::logic_error("the Neural Engine split was not left to set up");
  logLine("Setting up the Neural Engine mixers split (splash serve --disable-ane keeps the mixers on the GPU).");
  const auto started = AwakeClock::now();
  std::optional<Calibration> record = start.calibration;
  const auto finished = [&](Kind kind, std::string reason, std::unique_ptr<ops::AneSplit> split = {}) {
    AneSplitFinished result{std::move(split), start.outcome};
    result.outcome.kind = kind;
    result.outcome.reason = std::move(reason);
    logOutcome(result.outcome, wordsOf(model), {}, start.requested);
    return result;
  };
  // Counts a start without the split, and says what the next one does.
  const auto miss = [&] {
    const Calibration missed = ane_ffn::refused(start.calibration);
    return Calibration::nextStart(model.remember(missed) ? missed : start.calibration);
  };
  // A full chunk's layer on the GPU alone: a calibration taken on a busier Mac than this one is now does not serve.
  const double layer = prefillMilliseconds / model.layers;
  if (record && record->aneUnits && record->mixer > (1.0 + kBusier) * layer) {
    logLine("The Neural Engine mixers split's calibration was taken on a busier Mac (", fixed(record->mixer),
            " ms a full chunk's layer, ", fixed(layer), " now); the start calibrates it again.");
    record.reset();
  }
  AneMixersPrepared prepared;
  bool refused = false;
  const auto errorOf = [&] { return percent(prepared.error) + "% from the GPU's projections"; };
  if (start.givenRows) {
    if (const std::optional<std::string> reason =
            failed(model.healthy, cancelled, [&] { prepared = model.prepare(1.0, true); }, refused))
      return finished(Kind::Unavailable, *reason);
    if (prepared.split) prepared.split->setMinimumRows(*start.givenRows);
    return finished(Kind::Split, "for commands of " + std::to_string(*start.givenRows) + " rows or more, as given: " +
                                     errorOf(),
                    std::move(prepared.split));
  }
  std::string timed;
  const uint32_t layers = std::min(kTimedLayers, model.layers);
  using Form = AneMixersForm;
  constexpr uint32_t pair = ops::AneMixers::kPairRows, longest = ops::AneMixers::kMaximumRows;
  const auto time = [&](uint32_t rows, Form form) {
    return ane_ffn::usable(model.time(rows, layers, prepared.split.get(), form));
  };
  // The middle of kTimings of each form, in turns there and back, so that a Mac that slows down meanwhile favors none.
  // A form's first command wakes the Neural Engine and touches surfaces no other has, so it is not timed.
  const auto middle = [&](uint32_t rows, std::initializer_list<Form> forms) {
    std::vector<std::array<double, kTimings>> timings(forms.size());
    for (const Form form : forms) static_cast<void>(time(rows, form));
    for (uint32_t turn = 0; turn < kTimings; ++turn)
      for (size_t i = 0; i < forms.size(); ++i) {
        const size_t form = turn % 2 ? forms.size() - 1 - i : i;
        timings[form][turn] = time(rows, forms.begin()[form]);
      }
    std::vector<Middle> middles;
    for (std::array<double, kTimings> &of : timings) {
      std::ranges::sort(of);
      middles.push_back({of[kTimings / 2], of.front()});
    }
    return middles;
  };
  const auto calibrate = [&] {
    // The milliseconds of `rows` rows on the GPU alone, with the inputs on the Neural Engine and with the outputs too.
    struct Timed final {
      uint32_t rows = 0;
      double gpu = 0.0;
      Middle inputs;
      double outputs = 0.0;
    };
    // Whether the outputs go there too at the sizes looked at so far, longest first.
    bool both = prepared.outputs;
    const auto measure = [&](uint32_t rows) {
      both = both && rows >= ops::AneMixers::kLeastOutputRows;
      const std::vector<Middle> took = both ? middle(rows, {Form::Alone, Form::Inputs, Form::Outputs})
                                            : middle(rows, {Form::Alone, Form::Inputs});
      return Timed{rows, took[0].milliseconds, took[1], both ? took[2].milliseconds : 0.0};
    };
    // What the inputs alone save when they serve. The first layer's stay on the GPU, as no layer runs before it: one of
    // the few timed, but of all the target's then.
    const auto inputsSave = [&](double gpu, double inputs) {
      const double timedPart = (layers - 1.0) / layers, servedPart = (model.layers - 1.0) / model.layers;
      return (layers == 1 ? 1.0 : servedPart / timedPart) * (gpu - inputs);
    };
    const auto saves = [&](double gpu, double split, bool outputs) {
      return (outputs ? gpu - split : inputsSave(gpu, split)) >= kMinimumMixersGain * gpu;
    };
    // Whether the outputs save at least as much more as the inputs alone do. By the timed layers as they are, an M3 Ultra
    // took the outputs of Qwen3.6-35B-A3B's prompts of 3,300 tokens, which then ran 6 to 16% longer.
    const auto outputsGain = [&](const Timed &at) {
      return at.gpu - at.outputs >= inputsSave(at.gpu, at.inputs.milliseconds);
    };
    Timed half = measure(pair);
    // Where a third chunk costs that size more than the outputs save, they may pay in the longest command, which
    // without them is two of half its rows and takes as long.
    Timed top = half;
    if (both && !outputsGain(half))
      top = {longest, 2.0 * half.gpu, {2.0 * half.inputs.milliseconds, 2.0 * half.inputs.least},
             middle(longest, {Form::Outputs})[0].milliseconds};
    // Outputs that gain nothing show a Neural Engine without time left. It may be short of it for the inputs too.
    double share = 1.0;
    if (!both || !outputsGain(top) || !saves(top.gpu, top.outputs, true)) {
      both = false;
      top = half;
      if (prepared.split) prepared.split->dropOutputs();
      share = quickestShare(half.gpu, half.inputs, [&](double tried) {
        static_cast<void>(model.give(prepared.split.get(), tried, layers));
        return middle(pair, {Form::Inputs})[0];
      });
      prepared.error = model.give(prepared.split.get(), share, 0);
      // Timed again, as the quickest of several is also the luckiest.
      if (share < 1.0) top.inputs = half.inputs = middle(pair, {Form::Inputs})[0];
    }
    // The least rows from which every longer command gains, and those from which it gains most with the outputs.
    uint32_t least = 0, outputs = 0;
    const auto gains = [&](const Timed &at) {
      both = both && outputsGain(at);
      if (!saves(at.gpu, both ? at.outputs : at.inputs.milliseconds, both)) return false;
      least = at.rows;
      if (both) outputs = std::min(at.rows, pair + 1);
      return true;
    };
    timed = fixed((both ? std::min(top.inputs.milliseconds, top.outputs) : top.inputs.milliseconds) / layers) + " ms per " +
            std::to_string(top.rows) + "-row layer against " + fixed(top.gpu / layers) + " on the GPU alone";
    Timed last = top;
    while (gains(last) && last.rows > ops::AneMixers::kMinimumRows)
      last = last.rows > pair ? half : measure(last.rows / 2);
    if (!least) return;
    record = Calibration{.aneUnits = 1,
                         .minimumRows = least,
                         .gpu = {{{last.rows, last.gpu / layers}, {top.rows, top.gpu / layers}}},
                         .refusals = 0,
                         .mixer = layer,
                         .alone = top.gpu / layers,
                         .verified = top.inputs.milliseconds / layers,
                         .outputRows = outputs,
                         .share = share};
  };
  const bool recalled = record && record->aneUnits;
  if (const std::optional<std::string> reason = failed(
          model.healthy, cancelled,
          [&] {
            prepared = recalled ? model.prepare(record->share, record->outputRows > 0) : model.prepare(1.0, true);
            if (!recalled) {
              record.reset();
              calibrate();
            } else {
              // The start's last warmup runs a chunk, which this split may run in another form or not at all: the
              // pipelines of its longest command are created here.
              static_cast<void>(record->outputRows ? time(longest, Form::Outputs) : time(pair, Form::Inputs));
            }
          },
          refused))
    return finished(Kind::Unavailable, *reason + (refused ? "; " + miss() : ""));
  if (!record)
    return finished(Kind::NoGain, "no Neural Engine split beats it by enough, " + timed + " (calibrated in " +
                                      secondsSince(started) + "; " + miss() + ")");
  record->refusals = 0;
  model.remember(*record);
  if (prepared.split) {
    prepared.split->setMinimumRows(record->minimumRows);
    if (record->outputRows)
      prepared.split->setOutputRows(record->outputRows);
    else
      prepared.split->dropOutputs();
    prepared.split->setBreaker(ane_ffn::Breaker(record->gpu, 0.0));
  }
  return finished(Kind::Split, "for commands of " + std::to_string(record->minimumRows) + " rows or more" +
                                   (record->share < 1.0
                                        ? ", with " + fixed(100.0 * record->share) + "% of their inputs' columns"
                                        : "") +
                                   (record->outputRows
                                        ? ", with their outputs from " + std::to_string(record->outputRows)
                                        : "") +
                                   (timed.empty() ? "" : ": " + timed) + ", " + errorOf() + " (" +
                                   (recalled ? "set up as calibrated before in " : "calibrated in ") +
                                   secondsSince(started) + ")",
                  std::move(prepared.split));
}

bool aneFfnRefused(const AneFfnModel &model, const AneSplitSetting &setting, uint32_t requestedContextTokens,
                   const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory) {
  if (notRunning(model, setting)) return false;
  const Least least = leastOf(model, setting, requestedContextTokens, contextOf(planMemory(0)));
  return contextOf(planMemory(model.plannedBytes(least.units))) < least.context;
}

} // namespace splash::engine
