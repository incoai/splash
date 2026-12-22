#pragma once

// Nemotron-H image sections by GGUF tensor names (llama.cpp nemotron_h_moe),
// shared by the GGUF planner (model/NemotronHGguf.cpp) and the safetensors
// planner (model/NemotronHSafetensors.cpp).

#include "model/GgufImage.hpp"
#include "model/NemotronH.hpp"

#include <cstdint>
#include <vector>

namespace splash::model::nemotron {

[[nodiscard]] std::vector<gguf::Section> layerSections(const NemotronHLayout &layout, uint32_t index);
[[nodiscard]] std::vector<gguf::Section> headSections(const NemotronHLayout &layout);
// Block `block` of the MTP head (kNemotronMtpBlocks): its attention or MoE
// layer's sections, under mtp.layers.<block>. in place of blk.<layer>., then
// the norms and the fusion around it.
[[nodiscard]] std::vector<gguf::Section> mtpSections(const NemotronHLayout &layout, uint32_t block);

} // namespace splash::model::nemotron
