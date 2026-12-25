#pragma once

#include <functional>
#include <variant>

namespace splash::model {

// Forward declarations, so a family's header needs no loader header.
class GgufTargetLoader;
class SafetensorsTargetLoader;

using QwenTargetFiles =
    std::variant<std::reference_wrapper<GgufTargetLoader>, std::reference_wrapper<SafetensorsTargetLoader>>;

} // namespace splash::model
