#pragma once

// Muse Glimmer's images as the sections each holds (gguf::Section, by the
// names of its GGUFs), which its GGUF plan (model/MuseGlimmerGguf.cpp) and its
// safetensors plan (model/MuseGlimmerSafetensors.cpp) lay out alike.

#include "model/GgufImage.hpp"
#include "model/MuseGlimmer.hpp"

#include <cstdint>
#include <vector>

namespace splash::model::muse_glimmer {

// Layer `index`'s image, in the order its loader reads it
// (model/MuseGlimmer.cpp), its queries' and keys' rows, and the weights of
// the q and k norms that scale them, read in `queryKeyOrder`, the order its
// source stores each head's in: its GGUFs' converter stores their RoPE pairs
// adjacent, a checkpoint half-split, as the image holds them (none).
[[nodiscard]] std::vector<gguf::Section> layerSections(const MuseGlimmerLayout &layout, uint32_t index,
                                                       gguf::RowOrder queryKeyOrder);
// The head's image before the head itself (output.weight).
[[nodiscard]] std::vector<gguf::Section> headSections(const MuseGlimmerLayout &layout);

} // namespace splash::model::muse_glimmer
