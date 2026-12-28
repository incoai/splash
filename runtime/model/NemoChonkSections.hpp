#pragma once

// NemoChonk's images as sections by its GGUFs' names, shared by its GGUF and safetensors plans.

#include "model/GgufImage.hpp"
#include "model/NemoChonk.hpp"

#include <cstdint>
#include <vector>

namespace splash::model::nemochonk {

// How a source keeps the rows of a head's updates: side by side, as the images do, or all heads of one update together.
enum class Updates : uint8_t { ByHead, ByUpdate };

[[nodiscard]] std::vector<gguf::Section> layerSections(const NemoChonkLayout &layout, uint32_t block, Updates stored);
// The head's image without the head itself (output.weight).
[[nodiscard]] std::vector<gguf::Section> headSections(const NemoChonkLayout &layout);

} // namespace splash::model::nemochonk
