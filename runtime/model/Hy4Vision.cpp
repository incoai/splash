#include "model/Hy4Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "model/QwenVision.hpp"
#include "model/WeightLayout.hpp"

#include <span>
#include <string>
#include <tuple>
#include <utility>

namespace splash::model {

using vision::Plan;

// In file order: Qwen's sections, with the merger's RMS norm beside a zero bias, then the newline row.
Plan hy4VisionPlan(const ops::VisionLayout &l) {
  vision::PlannedSections result;
  const auto affine = [&](const std::string &name, uint32_t rows, uint32_t columns, uint32_t paddedColumns = 0) {
    result.add({name + ".weight"}, name + ".weight", rows, columns, paddedColumns);
    result.add({name + ".bias"}, name + ".bias", rows);
  };
  affine("v.patch_embd", l.hiddenSize, l.patchDimension);
  result.add({"v.position_embd.weight"}, "v.position_embd.weight", l.positionGridSide * l.positionGridSide,
             l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    result.norm(block + "ln1", l.hiddenSize);
    for (const auto &[part, columns] : {std::pair{".weight", l.hiddenSize}, std::pair{".bias", 1U}})
      result.add({block + "attn_q" + part, block + "attn_k" + part, block + "attn_v" + part},
                 block + "attn_qkv" + part, 3 * l.hiddenSize, columns);
    affine(block + "attn_out", l.hiddenSize, l.hiddenSize);
    result.norm(block + "ln2", l.hiddenSize);
    affine(block + "ffn_up", l.intermediateSize, l.hiddenSize);
    for (vision::Section &s : std::span(result.sections).last(2)) s.storedRows = l.paddedIntermediateSize;
    affine(block + "ffn_down", l.hiddenSize, l.intermediateSize, l.paddedIntermediateSize);
  }
  result.add({"mm.pre_norm.weight"}, "mm.pre_norm.weight", l.hiddenSize);
  result.add({}, "mm.pre_norm.bias", l.hiddenSize);
  for (const auto &[name, rows, kernel] : {std::tuple{"mm.0", l.mergedHiddenSize, l.spatialMerge},
                                           std::tuple{"mm.2", l.outputHiddenSize, 1U}}) {
    affine(name, rows, l.mergedHiddenSize);
    result.sections.end()[-2].kernel = kernel;
  }
  result.add({"v.image_newline"}, "v.image_newline", l.outputHiddenSize);
  return result.plan(l.depth, l.patchSize);
}

void bindHy4Mmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  vision::requireClipMetadata(gguf, "clip.projector_type", "hy_v4_flash", layout, SPLASH_HY4_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.use_gelu") != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_gelu");
  if (gguf.metadata().unsignedValue("clip.vision.image_size") != uint64_t{layout.positionGridSide} * layout.patchSize)
    throw WeightStoreError("vision metadata mismatch: clip.vision.image_size");
  vision::bindPlannedSections(gguf, {}, plan);
}

ops::VisionWeights readHy4Vision(WeightFile &file, const ops::VisionLayout &layout, const Plan &plan) {
  ops::VisionWeights result = readQwenVision(file, layout, plan);
  result.newline = file.section(
      checkedMultiply<WeightStoreError>(layout.outputHiddenSize, kBFloat16Bytes, "vision newline bytes"), "newline");
  return result;
}

} // namespace splash::model
