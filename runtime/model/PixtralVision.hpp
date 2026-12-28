#pragma once

// The Pixtral vision tower, read from a checkpoint or a GGUF mmproj into one image. q, k and v are stacked into one
// projection, each q and k head's rotation pairs adjacent; the biases it does not have are stored as zeros.

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The quantized types its mmproj's projections may have.
inline constexpr uint32_t kPixtralVisionFormats[] = {GGUF_FMT_Q80};

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan pixtralVisionPlan(const ops::VisionLayout &layout);

// Takes a floating-point or MLX affine checkpoint, with or without the "model." prefix.
void bindPixtralCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                           vision::Plan &plan);

// Binds every section of plan to its tensors in gguf; throws if the tower leaves a tensor unused.
void bindPixtralMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

[[nodiscard]] ops::VisionWeights readPixtralVision(WeightFile &file, const ops::VisionLayout &layout,
                                                   const vision::Plan &plan);

} // namespace splash::model
