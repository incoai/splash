#pragma once

// The sections of Inkling-2-Mini's images, shared by its GGUF and safetensors plans.

#include "model/GgufImage.hpp"
#include "model/Inkling2Loop.hpp"

#include <cstdint>
#include <vector>

namespace splash::model::inkling2 {

// In the order the loader reads them (model/Inkling2Loop.cpp readLayer).
[[nodiscard]] std::vector<gguf::Section> layerSections(const Inkling2LoopLayout &layout, uint32_t index);
// The image before the head itself (output.weight).
[[nodiscard]] std::vector<gguf::Section> headSections(const Inkling2LoopLayout &layout);

} // namespace splash::model::inkling2
