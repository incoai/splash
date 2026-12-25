#pragma once

// Hy4-flash's vision tower (ops::kHy4VisionLayout) from a clip hy_v4_flash
// mmproj, as llama.cpp's converter or dev/tools/hy4_mmproj_gguf.py writes it:
// its image's plan, the mmproj's binding to that plan, and its weights read
// back from the image. The image (vision/model.bin, every tensor BF16) holds
// Qwen's sections in Qwen's order (model/QwenVision.hpp reads them), with the
// patch embedding of one frame, q, k and v stacked into each block's qkv, the
// merger's RMSNorm beside a zero bias and its 2x2 conv as its up projection,
// and the newline embedding last.

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan hy4VisionPlan(const ops::VisionLayout &layout);

// Binds every section of plan to its tensors in gguf, a hy_v4_flash mmproj
// of the layout's tower, whose every tensor the tower uses.
void bindHy4Mmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

// The tower's weights as views of its image.
[[nodiscard]] ops::VisionWeights readHy4Vision(WeightFile &file, const ops::VisionLayout &layout, const vision::Plan &plan);

} // namespace splash::model
