#pragma once

// Inkling 2's vision tower, read from a GGUF mmproj or a safetensors checkpoint into one image.
// q, k and v are stacked into one projection, and missing biases are stored as zeros.

#include "model/GgufFile.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The quantized types its mmproj's projections may have.
inline constexpr uint32_t kInklingVisionFormats[] = {GGUF_FMT_Q80};

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan inklingVisionPlan(const ops::VisionLayout &layout);

// Binds every section of plan to its tensors in gguf, an inkling2v mmproj; throws if the tower leaves a tensor unused.
void bindInklingMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

// The same from a checkpoint, unquantized or MLX affine, under any of the known tensor name prefixes.
void bindInklingCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                           vision::Plan &plan);

// The tower's weights as views of its image, written from `plan`.
[[nodiscard]] ops::VisionWeights readInklingVision(WeightFile &file, const ops::VisionLayout &layout,
                                                   const vision::Plan &plan);

} // namespace splash::model
