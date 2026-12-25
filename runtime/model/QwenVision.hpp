#pragma once

#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

// The quantized types of an mmproj's matrices. Of its blocks' MLP down, rows of 4304 values are not whole blocks of 32:
// a quantized mmproj keeps it BF16, F16 or F32.
inline constexpr uint32_t kQwenVisionFormats[] = {GGUF_FMT_Q80, GGUF_FMT_Q41};

// The Qwen targets share one vision-tower architecture. Its language
// projection width belongs to VisionLayout, so its image is independent of a
// particular text model; the loader validated the width the family's layout
// states. Its weights as views of the image, written from `plan`
// (VisionLoader.cpp), in the image's order.
[[nodiscard]] ops::VisionWeights readQwenVision(WeightFile &file, const ops::VisionLayout &layout,
                                                const vision::Plan &plan);

} // namespace splash::model
