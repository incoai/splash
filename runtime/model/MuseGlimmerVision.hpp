#pragma once

// Muse Glimmer 1.5's vision tower (ops::kMuseGlimmerVisionLayout) from a
// checkpoint or a clip muse-glimmer-1.5 mmproj: its plan, the source
// binding to that plan, and its weights read back from the
// image. The image (vision/model.bin) holds, in order:
//  - the patch embedding [1536][1176], a patch's values [channel, frame,
//    patch-row, patch-col] over the mmproj's two frame tensors, stored with
//    zero columns to 1280, and its zero bias;
//  - the 32x32 position table, one row of 1536 per cell, row-major;
//  - the LayerNorm before the blocks, weight and bias;
//  - each block's LayerNorm, q and k stacked into one [3072][1536]
//    projection and their biases, v and its bias, the attention output and
//    its bias, the MLP's LayerNorm, up and down projections with their
//    biases;
//  - the LayerNorm after the blocks, and the projector's three matrices,
//    each with a zero bias.
// The mmproj's q, k, attention output and MLP up are Q4_1, its v and MLP down
// Q8_0: each is its blocks as a GGUF image's planes
// (vision::placeQuantizedMatrices).
// Every other tensor is BF16 or F32 that BF16 holds exactly, as the release
// converted its BF16 checkpoint. q's and k's rows are as the mmproj stores
// them, each head's rotation pairs adjacent, which the tower's rotation reads
// so (shared/muse_glimmer_vision.metal).

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The quantized types its mmproj's projections are read in, as the planes of
// these formats (vision::bindPlannedSections): Q8_0 and Q4_1.
inline constexpr uint32_t kMuseGlimmerVisionFormats[] = {GGUF_FMT_Q80, GGUF_FMT_Q41};

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan museGlimmerVisionPlan(const ops::VisionLayout &layout);

// Bind a floating-point or Meta INT4 checkpoint, with or without model.
void bindMuseGlimmerCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                               vision::Plan &plan);

// Binds every section of plan to its tensors in gguf, a muse-glimmer-1.5
// mmproj of the layout's tower, whose every tensor the tower uses
// (vision::bindPlannedSections, of kMuseGlimmerVisionFormats).
void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

// The tower's weights as views of its image, written from `plan`.
[[nodiscard]] ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout,
                                                       const vision::Plan &plan);

} // namespace splash::model
