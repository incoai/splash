#pragma once

// Hy4-flash's vision tower (ops::kHy4VisionLayout), from a clip hy_v4_flash mmproj alone, as llama.cpp's converter or
// dev/tools/hy4_mmproj_gguf.py writes it.

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

[[nodiscard]] vision::Plan hy4VisionPlan(const ops::VisionLayout &layout);

void bindHy4Mmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

[[nodiscard]] ops::VisionWeights readHy4Vision(WeightFile &file, const ops::VisionLayout &layout,
                                               const vision::Plan &plan);

} // namespace splash::model
