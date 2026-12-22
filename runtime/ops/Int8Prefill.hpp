#pragma once

#include <cstdlib>
#include <string_view>

namespace splash::ops {

// The int8 prefill walks of GGUF and NVFP4 projections (Projection::enableGlimmerFormats), read once a load.
// SPLASH_INT8_PREFILL=1 takes them on every family, SPLASH_GLIMMER_INT8_PREFILL=1 on Muse Glimmer alone; unset, every
// plan is the stock one, since their row bounds (ProjectionCalibration) are measured on one device. The formats
// with no exact walk run on weights rounded to 8 bits a 64-input group (GlimmerLossy), unless SPLASH_INT8_LOSSY=0, or
// on Muse Glimmer SPLASH_GLIMMER_INT8_LOSSY=0, keeps them on the stock plans.
struct Int8Prefill {
  bool enabled = false, lossy = false;

  [[nodiscard]] static Int8Prefill fromEnvironment(bool museGlimmer) {
    const auto is = [](const char *name, std::string_view value) {
      const char *set = std::getenv(name);
      return set && set == value;
    };
    return {.enabled = is("SPLASH_INT8_PREFILL", "1") || (museGlimmer && is("SPLASH_GLIMMER_INT8_PREFILL", "1")),
            .lossy = !is("SPLASH_INT8_LOSSY", "0") && !(museGlimmer && is("SPLASH_GLIMMER_INT8_LOSSY", "0"))};
  }
};

} // namespace splash::ops
