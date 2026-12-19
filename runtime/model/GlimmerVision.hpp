#pragma once

// Muse Glimmer 1.5's vision tower (ops::kGlimmerVisionLayout) from a clip
// muse-glimmer-1.5 mmproj (GGUF, Meta's release): its image's plan, the
// mmproj's binding to that plan, and its weights read back from the image.
// The mmproj's matrices are Q4_1 (q, k, the attention output, up) and Q8_0
// (v, down), its projector BF16 and the rest F32; the image holds every
// tensor as BF16, dequantized or rounded to the nearest
// (vision::Section::rounded), in order:
//  - the patch embedding [1536][588], the mmproj's two frame kernels summed
//    (a still image is both frames) in its [channel, patch-row, patch-col]
//    order, stored with zero columns to 640, and its zero bias;
//  - the 32x32 position table, one row of 1536 per cell;
//  - ln_pre's weight and bias;
//  - per block: ln1, q/k/v stacked [4608][1536] and their biases, the
//    attention output and its bias, ln2, up [8960][1536] and down
//    [1536][8960] with their biases;
//  - ln_post; the projector's three matrices with zero biases, the first's
//    columns permuted from the reference's dimension-major 2x2 interleave
//    (column 4k + j is patch j's value k) to four whole patch rows (column
//    1536 j + k), as the tower's encoder reads them.
#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan glimmerVisionPlan(const ops::VisionLayout &layout);
// Binds every section of plan to its tensors in gguf, a muse-glimmer-1.5
// mmproj of the layout's tower, whose every tensor the tower uses.
void bindGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);
// The tower's weights as views of its image, the projector's output norm of
// the text model's epsilon.
[[nodiscard]] ops::VisionWeights readGlimmerVision(WeightFile &file, const ops::VisionLayout &layout,
                                                   float textEpsilon);

} // namespace splash::model
