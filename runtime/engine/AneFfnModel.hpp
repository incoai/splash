#pragma once

#include "engine/AneSplitStartup.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <functional>
#include <string_view>

namespace splash::engine {

// In the engine's own prefill buffers, lent by `buffers`, else in an arena a call. `cancelled` ends the wait.
struct AneFfnTiming final {
  using Use = std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  std::function<bool()> cancelled;
  std::function<void(const Use &)> buffers;
};

// Valid while `backend`, `loaded` and `operators` are. Calibrations are cached by shape, device, macOS and `buildId`.
[[nodiscard]] AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                                      const ops::ExecutionPlans &operators, kv::Format format,
                                      std::string_view buildId, AneFfnTiming timing);

} // namespace splash::engine
