#pragma once

// Muse Glimmer's images as sections by its GGUFs' names, shared by its GGUF and safetensors plans.

#include "model/GgufImage.hpp"
#include "model/MuseGlimmer.hpp"

#include <cstdint>
#include <vector>

namespace splash::model::muse_glimmer {

// `queryKeyOrder` is how the source stores each head's rows: RoPE pairs adjacent in a GGUF, half-split in a checkpoint.
[[nodiscard]] std::vector<gguf::Section> layerSections(const MuseGlimmerLayout &layout, uint32_t index,
                                                       gguf::RowOrder queryKeyOrder);
// The head's image without the head itself (output.weight).
[[nodiscard]] std::vector<gguf::Section> headSections(const MuseGlimmerLayout &layout);

} // namespace splash::model::muse_glimmer
