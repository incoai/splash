#pragma once

// Gemma 4's vision tower (ops::kGemma4VisionLayout) from an mlx-vlm
// conversion's safetensors (vision_tower.* and its projector,
// embed_vision.embedding_projection): its image's plan, the checkpoint's
// binding to that plan, and its weights read back from the image. The image
// (vision/model.bin, every tensor BF16) holds, in order:
//  - the patch embedding [1152][768] as stored (a patch's values [patch-row,
//    patch-col, channel]) and its zero bias;
//  - the two position tables [2 x 10240][1152], the columns' then the rows';
//  - each block's input norm, q, k and v stacked into one [3456][1152]
//    projection with its zero bias, the q and k norms [72], the attention
//    output and its zero bias, the post-attention and pre-feed-forward
//    norms, the gate and up projections (rows padded with zeros to 4352)
//    with zero biases, the down projection (columns padded to 4352) with its
//    zero bias, and the post-feed-forward norm;
//  - the standardization's bias and scale;
//  - the projector [text width][1152] and its zero bias: BF16 values of a
//    BF16, F16 or F32 tensor exactly, or of MLX affine codes dequantized
//    (scale x code + bias in fp32) and rounded to the nearest BF16.

#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan gemma4VisionPlan(const ops::VisionLayout &layout);

// Binds every section of plan to its tensors in a safetensors checkpoint of
// the model, every one of whose vision_tower.* and embed_vision.* tensors the
// tower uses.
void bindGemma4Checkpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                          vision::Plan &plan);

// The tower's weights as views of its image.
[[nodiscard]] ops::VisionWeights readGemma4Vision(WeightFile &file, const ops::VisionLayout &layout);

} // namespace splash::model
