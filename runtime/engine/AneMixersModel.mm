#include "engine/AneMixersModel.hpp"
#include "ops/AneMixers.hpp"

#import <Foundation/Foundation.h>

namespace splash::engine {

AneMixersModel aneMixersModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                              const ops::ExecutionPlans &operators, std::string_view buildId,
                              std::function<bool()> cancelled, model::RuntimeModel *runtime) {
  const std::vector<const ops::Projection *> layers = model::aneMixerInputs(loaded);
  AneMixersModel model;
  model.layers = static_cast<uint32_t>(layers.size());
  if (layers.empty()) return model;
  if (const char *reason = ops::AneMixers::unsupported(layers)) {
    model.unsupported = reason;
    return model;
  }
  if (loaded.expertStore()) {
    model.unsupported = "its experts stream from the SSD, whose reads the layers wait for";
    return model;
  }
  model.unavailable = [] { return ane::unavailable(); };
  const std::vector<const ops::Projection *> outputs = model::aneMixerOutputs(loaded);
  model.plannedBytes = ops::AneMixers::plannedBytes(layers, outputs);
  // Checks every program of the split against the GPU, and returns the largest error.
  const auto check = [&operators, runtime](ops::AneMixers &split) {
    double error = 0.0;
    runtime->withPrefillMixer([&](const metal::MetalBuffer &normalized, const metal::MetalBuffer &projected,
                                  const ops::LinearScratch &scratch) {
      error = split.verify(operators.linear(), normalized, projected, scratch);
      // An output projection's rows go the other way.
      if (split.takesOutputs())
        error = std::max(error, split.verify(operators.linear(), projected, normalized, scratch,
                                             ops::AneMixers::Side::Output));
    });
    return error;
  };
  model.prepare = [&backend, layers, outputs, cancelled, check](double share, bool withOutputs) {
    AneMixersPrepared prepared{std::make_unique<ops::AneMixers>(
        backend, layers, ops::AneMixers::kMinimumRows, cancelled,
        withOutputs ? std::span(outputs) : std::span<const ops::Projection *const>{}, ops::AneMixers::Shares{share})};
    prepared.error = check(*prepared.split);
    prepared.outputs = prepared.split->takesOutputs();
    return prepared;
  };
  model.time = [runtime](uint32_t rows, uint32_t timed, ops::AneMixers *split, AneMixersForm form) {
    if (form == AneMixersForm::Alone) return runtime->timePrefill(rows, timed, nullptr);
    const uint32_t outputRows = split->outputRows();
    split->setOutputRows(form == AneMixersForm::Outputs ? 0 : ops::AneMixers::kMaximumRows + 1);
    const double milliseconds = runtime->timePrefill(rows, timed, split);
    split->setOutputRows(outputRows);
    return milliseconds;
  };
  model.give = [cancelled = std::move(cancelled), check](ops::AneMixers *split, double share, uint32_t trial) {
    const ops::AneMixers::Shares shares{.inputs = share, .outputs = split->shares().outputs};
    if (trial) {
      split->tryShares(shares, trial, cancelled);
      return 0.0;
    }
    split->setShares(shares, cancelled);
    return check(*split);
  };
  const std::string key = ops::AneMixers::calibrationKey(layers, operators.linear(), outputs) + " device " +
                          backend.capabilities().deviceName +
                          " macos " + [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String +
                          " build " + std::string(buildId);
  model.recall = [key]() -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key);
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key, calibration.text());
  };
  model.healthy = [&backend] { return backend.healthy(); };
  return model;
}

} // namespace splash::engine
