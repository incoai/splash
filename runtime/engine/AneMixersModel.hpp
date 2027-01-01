#pragma once

#include "engine/AneSplitStartup.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/Runtime.hpp"
#include "ops/ExecutionPlans.hpp"

#include <functional>
#include <string_view>

namespace splash::engine {

// Valid while `backend`, `loaded` and `operators` are. Timed on `runtime`, which only finishAneMixers needs.
[[nodiscard]] AneMixersModel aneMixersModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                                            const ops::ExecutionPlans &operators, std::string_view buildId,
                                            std::function<bool()> cancelled, model::RuntimeModel *runtime = nullptr);

} // namespace splash::engine
