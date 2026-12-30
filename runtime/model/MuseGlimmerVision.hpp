#pragma once

// Muse Glimmer 1.5's vision tower, read from a checkpoint or a GGUF mmproj into one image. q and k are stacked into
// one projection, each head's rotation pairs adjacent; missing biases are stored as zeros.

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

#include <optional>
#include <vector>

namespace splash::model {

// The quantized types its mmproj's projections may have.
inline constexpr uint32_t kMuseGlimmerVisionFormats[] = {GGUF_FMT_Q80, GGUF_FMT_Q41};

// The image's sections, bound to no source.
[[nodiscard]] vision::Plan museGlimmerVisionPlan(const ops::VisionLayout &layout);

// Takes a floating-point, MLX affine or Meta INT4 checkpoint, with or without the "model." prefix.
void bindMuseGlimmerCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout,
                               vision::Plan &plan);

// Binds every section of plan to its tensors in gguf; throws if the tower leaves a tensor unused.
void bindMuseGlimmerMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

[[nodiscard]] ops::VisionWeights readMuseGlimmerVision(WeightFile &file, const ops::VisionLayout &layout,
                                                       const vision::Plan &plan);

// The bound plan puts non-block sections first and one section layout per block. Block layouts must match so any block
// image fits every block's views; return none if stored formats differ.
struct MuseGlimmerVisionParts final {
  vision::Plan ends;
  std::vector<vision::Plan> blocks;
};
[[nodiscard]] std::optional<MuseGlimmerVisionParts> splitMuseGlimmerVision(const vision::Plan &plan);
// Read non-block weights from the ends image and each block's weights from its own image.
void readMuseGlimmerEnds(WeightFile &file, const ops::VisionLayout &layout, const vision::Plan &ends,
                         ops::VisionWeights &result);
[[nodiscard]] ops::VisionBlock readMuseGlimmerBlock(WeightFile &file, const ops::VisionLayout &layout,
                                                    const vision::Plan &block, uint32_t index);

} // namespace splash::model
