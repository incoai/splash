#pragma once

// Muse Glimmer's vision tower (ops::kMuseGlimmerVisionLayout) from a clip
// muse-glimmer mmproj (GGUF) or an MLX checkpoint's vision_tower.*,
// vision_adapter.* and vision_projection.* (the original's under model.):
// its image's plan, a source's binding to that plan, and its weights read
// back from the image. The image (vision/model.bin, every tensor BF16)
// holds, in order:
//  - the patch embedding [1536][1176] ([channel, frame, patch-row,
//    patch-col]), stored with zero columns to 1280, and its zero bias;
//  - the 32x32 position table, one row of 1536 per cell;
//  - the LayerNorm before the blocks (ln_pre), weight and bias;
//  - each block's LayerNorm, q, k and v stacked into one [4608][1536]
//    projection and their biases, the attention output and its bias, the
//    MLP's LayerNorm, up and down projections with their biases;
//  - the LayerNorm after the blocks (ln_post), the adapter's two matrices
//    (the first's columns [patch][channel]) and the projection into the text
//    width, each with a zero bias.
// An mmproj's Q8_0, Q4_K and Q6_K matrices and its F32 patch embedding are
// rounded to BF16 (vision::Section::rounds); a quantized MLX tower is
// refused, as every family's is.

#include "model/GgufFile.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan museGlimmerVisionPlan(const ops::VisionLayout &layout);

// Binds every section of plan to its tensors in a safetensors checkpoint:
// MLX's names (vision_tower.*, ...) or the original's (model.vision_tower.*,
// ...).
void bindMuseGlimmerCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                               vision::Plan &plan);

// Binds every section of plan to its tensors in gguf, a muse-glimmer mmproj
// of the layout's tower, whose every tensor the tower uses.
void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

// The tower's weights as views of its image, of the plan it was written
// from (its Q8_0 planes).
[[nodiscard]] ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout,
                                                       const vision::Plan &plan);

} // namespace splash::model
