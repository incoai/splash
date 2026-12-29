#include "engine/AneFfnModel.hpp"
#include "ops/AneFfnMeasurement.hpp"

#import <Foundation/Foundation.h>

#include <variant>

namespace splash::engine {

AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                        const ops::ExecutionPlans &operators, kv::Format format, std::string_view buildId,
                        AneFfnTiming timing) {
  auto layers = std::make_shared<const std::vector<ops::SwiGluProjections>>(model::aneFfnLayers(loaded));
  AneFfnModel model;
  model.dense = !layers->empty();
  if (!model.dense) return model;
  if (const char *reason = ops::AneFfn::unsupported(*layers)) {
    model.unsupported = reason;
    return model;
  }
  model.unavailable = [] { return ane::unavailable(); };
  model.units = ops::AneFfn::units(*layers);
  model.layers = static_cast<uint32_t>(layers->size());
  model.eligibleLayers = static_cast<uint32_t>(ops::AneFfn::eligibleLayers(*layers).size());
  model.lastLayerEligible = ops::AneFfn::layerSupported(layers->back());
  const ops::AneFfn::End end =
      std::visit([](const auto &layout) { return layout.ffnEndsOnResidual; }, loaded.descriptor.target)
          ? ops::AneFfn::End::Residual
          : ops::AneFfn::End::PostNorm;
  model.plannedBytes = [layers, end](uint32_t aneUnits) {
    // Commands of one step alone hold twice the rows a step, of one step's surfaces.
    return std::max(ops::AneFfn::plannedBytes(*layers, {aneUnits, aneUnits}, end),
                    ops::AneFfn::plannedBytes(*layers, {aneUnits, 0}, end));
  };
  const auto on = [&backend, &loaded, &operators, format, buffers = timing.buffers](const AneFfnTiming::Use &use) {
    if (buffers)
      buffers(use);
    else
      model::withPrefillArena(backend, loaded, operators, format, use);
  };
  const ops::Linear &linear = operators.linear();
  const std::function<bool()> cancelled = timing.cancelled;
  const auto measured = [&backend, &linear, layers, cancelled, on](const auto &measure) {
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      ops::ane_ffn::Measurement measurement(backend, linear, *layers, ffn, hidden, cancelled);
      measure(measurement);
    });
  };
  model.time = [measured](uint32_t most) {
    ops::ane_ffn::Timings timings;
    measured([&](ops::ane_ffn::Measurement &measurement) { timings = measurement.timeWithin(most); });
    return timings;
  };
  model.timeAlone = [measured] {
    double milliseconds = 0.0;
    measured([&](ops::ane_ffn::Measurement &measurement) { milliseconds = measurement.alone(); });
    return milliseconds;
  };
  model.timeAt = [measured](uint32_t aneUnits) {
    ops::ane_ffn::Timing timing;
    measured([&](ops::ane_ffn::Measurement &measurement) { timing = measurement.time(aneUnits); });
    return timing;
  };
  if (model.eligibleLayers < model.layers)
    model.skippedFfnLayerMs = [&backend, &linear, layers, on] {
      double ms = 0.0;
      on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
        ms = ops::ane_ffn::Measurement::skippedLayer(backend, linear, *layers, ffn, hidden);
      });
      return ms;
    };
  model.prepare = [&backend, &linear, layers, cancelled, on, end](ops::AneFfn::Shares shares, ops::AneFfn::Rows rows,
                                                                  bool timeChunks) {
    AneFfnPrepared prepared;
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      // Timed on a split of its own before this one is made, so that no two splits are held at once.
      if (timeChunks)
        prepared.chunks = ops::ane_ffn::Measurement(backend, linear, *layers, ffn, hidden, cancelled).chunks(shares);
      prepared.split =
          std::make_unique<ops::AneFfn>(backend, linear, *layers, shares, rows, cancelled, std::nullopt, end);
      prepared.verified = prepared.split->verify(*layers, ffn, hidden);
    });
    return prepared;
  };
  const std::string key = ops::AneFfn::calibrationKey(*layers, linear) + " device " +
                          backend.capabilities().deviceName + " macos " +
                          [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String + " build " +
                          std::string(buildId) + " most ";
  model.recall = [key](uint32_t maxAneUnits) -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key + std::to_string(maxAneUnits));
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key + std::to_string(maxAneUnits), calibration.text());
  };
  model.healthy = [&backend] { return backend.healthy(); };
  return model;
}

} // namespace splash::engine
